#!/usr/bin/env python3
"""Where a V3 arm differs, why: the cache layout or a fault (vision-v3-remote, 2026-12-21).

Runs in one boot of a config, in process, through the batched-vision probe's own
helpers (dev/batched_vision_mrope/probe.py: build_config, vision, overlap,
text_completion, first_difference). Every request at temperature 0, effort 0, the
same image and question; each answer is compared byte for byte with the reference
(the request alone on an idle engine, as V3 defines it):

  ref, ref_again           the reference, alone, twice
  beside_text, _again      the V3 arm, twice (does the arm repeat itself?)
  held_<N>                 ALONE in time (nothing decoding beside it), while another
                           seat HOLDS N text cells read onto it before the request:
                           the request's cells land after them and the KV view the
                           attention reads is longer; no co-batched rows
  empty_seats_<k>          alone, after k other seats were taken and held with no
                           cells of their own (the request takes another seq; the
                           cells it is given are the same free ones)
  beside_other_image       beside a decoding image request on ANOTHER page
                           (--other-image), to see any cross-talk between seats
  text_alone, _again,      a text-only control: the same engine, no image anywhere:
  text_beside_text         a text completion alone twice, then beside the V3 arm's
  text_held_<N>            text neighbour, then alone beside N held cells

Usage (from llmvp/, as the probe):
    PYTHONPATH=$PWD python diag.py --config <cfg> [--set k=v ...] --image P --question Q \
        [--other-image P2] [--held 150,1500] [--empty 2] --out out.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import logging
import os
import sys
import time
from pathlib import Path

LLMVP = Path.cwd()
sys.path.insert(0, str(LLMVP))
_spec = importlib.util.spec_from_file_location(
    "probe", LLMVP.parent / "dev" / "batched_vision_mrope" / "probe.py"
)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def sha(t: str | None) -> str | None:
    return None if t is None else hashlib.sha256(t.encode()).hexdigest()[:12]


async def hold(backend, n_cells: int):
    """A seat taken and given ``n_cells`` text cells (read by the control op the
    probe's install_text_only uses), then held with nothing decoding on it."""
    engine = backend._engine
    inst = await backend.acquire_instance(persona="vision")
    async with backend.generation_guard():
        await asyncio.wrap_future(
            engine.control(lambda: engine.prepare_seat(inst, "vision"))
        )
        if n_cells:
            base = backend.tokenize(probe.NEIGHBOUR_CONTROL + " ")
            tokens = (base * (n_cells // max(1, len(base)) + 1))[:n_cells]
            step = int(backend._primary_instance.n_batch)
            for i in range(0, len(tokens), step):
                part = tokens[i : i + step]
                await asyncio.wrap_future(
                    engine.control(
                        lambda part=part: engine.eval_tokens_on_slot(inst, part)
                    )
                )
    return inst


async def unhold(backend, inst) -> None:
    engine = backend._engine
    await asyncio.wrap_future(
        engine.control(lambda: engine.prepare_seat(inst, "vision"))
    )
    await backend.release_instance(inst)


async def main_async(a, record: dict) -> None:
    from core.inference import _get_backend

    t0 = time.monotonic()
    backend = await _get_backend()
    record["boot_s"] = round(time.monotonic() - t0, 1)
    engine = backend._engine
    seats = int(backend._pool_size)
    streams = int(backend.config.model.vision_batched_max_streams)
    record["seats"], record["vision_streams"] = seats, streams
    image = Path(a.image).read_bytes()
    other = Path(a.other_image).read_bytes() if a.other_image else None

    # which seq each vision request was given
    seqs: list = []
    orig_acquire = backend.acquire_instance

    async def acquire(persona=None):
        inst = await orig_acquire(persona=persona)
        seqs.append((persona, int(inst.seq)))
        return inst

    backend.acquire_instance = acquire

    await backend.vision_encoders()
    arms: dict = {}

    async def request():
        return await probe.vision(backend, image, a.question, a.max_tokens)

    def put(name, got, extra=None):
        got = dict(got)
        got["seq"] = seqs[-1][1] if seqs else None
        if extra:
            got.update(extra)
        arms[name] = got
        ref = arms.get("ref", {}).get("text")
        diff = (
            probe.first_difference(ref or "", got.get("text") or "")
            if ref is not None
            else None
        )
        print(
            f"[{name}] seq={got['seq']} sha={sha(got.get('text'))} "
            f"identical={diff is None} {('at char %d' % diff['char']) if diff else ''}",
            flush=True,
        )

    put("ref", await request())
    put("ref_again", await request())
    if seats >= 2:
        for name in ("beside_text", "beside_text_again"):
            theirs, got, ov = await probe.overlap(
                engine,
                lambda: probe.text_completion(probe.NEIGHBOUR_TEXT, a.beside_tokens),
                request,
                a.neighbour_at,
            )
            put(name, got, {**ov, "neighbour_sha": sha((theirs or {}).get("text"))})
        for n in a.held:
            inst = await hold(backend, n)
            try:
                kv = await probe.kv_end_of(engine, inst.seq)
                put(
                    f"held_{n}",
                    await request(),
                    {"held_seq": int(inst.seq), "held_kv_end": kv},
                )
            finally:
                await unhold(backend, inst)
        if a.empty and seats > a.empty:
            held = [await hold(backend, 0) for _ in range(a.empty)]
            try:
                put(
                    f"empty_seats_{a.empty}",
                    await request(),
                    {"held_seqs": [int(i.seq) for i in held]},
                )
            finally:
                for inst in held:
                    await unhold(backend, inst)
        if other is not None and streams >= 2:
            theirs, got, ov = await probe.overlap(
                engine,
                lambda: probe.vision(
                    backend, other, probe.BESIDE_QUESTION, a.beside_tokens
                ),
                request,
                a.neighbour_at,
            )
            put(
                "beside_other_image",
                got,
                {**ov, "neighbour_text_head": ((theirs or {}).get("text") or "")[:200]},
            )
    # the text-only control
    if a.text_control:
        tc: dict = {}

        async def text():
            return await probe.text_completion(probe.NEIGHBOUR_CONTROL, a.max_tokens)

        tc["text_alone"] = await text()
        tc["text_alone_again"] = await text()
        if seats >= 2:
            theirs, got, ov = await probe.overlap(
                engine,
                lambda: probe.text_completion(probe.NEIGHBOUR_TEXT, a.beside_tokens),
                text,
                a.neighbour_at,
            )
            tc["text_beside_text"] = {**got, **ov}
            for n in a.held:
                inst = await hold(backend, n)
                try:
                    tc[f"text_held_{n}"] = await text()
                finally:
                    await unhold(backend, inst)
        ref = tc["text_alone"].get("text") or ""
        for k, v in tc.items():
            d = probe.first_difference(ref, v.get("text") or "")
            v["identical_to_text_alone"] = d is None
            v["difference"] = d
            print(
                f"[{k}] sha={sha(v.get('text'))} identical={d is None} "
                f"{('at char %d' % d['char']) if d else ''} err={v.get('error')}",
                flush=True,
            )
        record["text_control"] = tc
    ref = arms["ref"].get("text") or ""
    for k, v in arms.items():
        v["difference"] = probe.first_difference(ref, v.get("text") or "")
        v["identical"] = v["difference"] is None
    record["arms"] = arms
    record["seqs"] = seqs
    record["batched_stats"] = dict(backend._vision_batched_stats or {})
    record["engine"] = probe.engine_counters(backend)
    await backend.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append")
    ap.add_argument("--image", required=True)
    ap.add_argument("--other-image")
    ap.add_argument("--question", required=True)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--beside-tokens", type=int, default=1024)
    ap.add_argument("--neighbour-at", type=int, default=24)
    ap.add_argument("--held", default="150,1500")
    ap.add_argument("--empty", type=int, default=2)
    ap.add_argument("--no-text-control", dest="text_control", action="store_false")
    ap.add_argument("--force-spares", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.held = [int(x) for x in a.held.split(",") if x.strip()]
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    watch = probe.Watch()
    logging.getLogger().addHandler(watch)
    if a.force_spares:
        import inference.backends.llama_cpp_backend as lcb

        lcb.drops_prior_reasoning = lambda model_cfg: True
    config, sets = probe.build_config(a)
    record: dict = {
        "config": a.config,
        "sets": sets,
        "image": a.image,
        "other_image": a.other_image,
        "question": a.question,
        "max_tokens": a.max_tokens,
        "host": os.uname().nodename,
        "force_spares": a.force_spares,
    }
    try:
        asyncio.run(main_async(a, record))
    finally:
        record["watch"] = watch.lines
        Path(a.out).write_text(json.dumps(record, indent=2, default=str))
    os._exit(0)


if __name__ == "__main__":
    main()
