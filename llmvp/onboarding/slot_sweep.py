#!/usr/bin/env python3
"""Expert slots against context and speed for MiMo-V2.6-Pro under LLMVP (2026-12-02; operator: "it looks like
there is some room with the lean configs to improve context size still can you measure speeds and avaliable context
incrementally down to 10 slots?").

Each run is ONE fresh process with LLMVP's real backend (configs/mimo-v2.6-pro: windowed batched, the persona head
pinned, the e16wd environment), overridden for slots, context and lean, so the VRAM read is what serving costs:

  boot      VRAM per card after the boot (weights resident, the slot cache, KV for the whole context, the head)
  warm-up   the document + a first question, 128 tokens (the loader's RAM cache and the slots start cold)
  measured  the document + a second question, 512 tokens (a long-answer prompt, so the cap is reached):
            prompt read = fresh prompt tokens / prefill time; generation = generated tokens / decode time
  peak      the per-card VRAM maximum, sampled every 2 s from boot to exit
  --trace   samples every 0.25 s instead: each card's total and THIS process's own share, with the phases' times
            (2026-12-02: whether card 0's spikes in the sweep were the model's; they were not)

    cd llmvp && .venv/bin/python llmvp.py --slot-sweep [--config mimo-v2.6-pro] --slots 12 --ctx 98304 --lean 1 \
        --out ~/tmp/slot_sweep

A MODEL WHOSE EXPERTS ARE IN TIERS (reference.yaml S5c; 2026-12-28) is swept over what its cards are shared between: --ubatch (n_batch with
it), --ctx, --slots (the card slots) and --host-gib; what is not named stays the config's. --leans 0,0.5 (or `config`: exact and the config's own lean) reads
one prompt and writes one long answer AT EACH LEAN INSIDE ONE LOAD, exact first (S11: two loads differ by 4 to 6 %), after a warm-up of 128 tokens. The prompt is
the same --prompt-tokens (4,096) at every point, the head beside it: one micro-batch of 4,096, two of 2,048, eight of 512. The leaned turn reads a prompt the exact one has just
read, so its store in memory is warm: compare points at one lean, not the leans' prompt speeds. Before the load the point is priced a card
(onboarding/card_fit.py), printed, and refused by name where it cannot fit; the operator, 2026-12-28: "better to stage a measurement than
rely on either of our best guesses". Kimi K3.1 Pro's three points on its 4-bit variant, all else equal
(they fit beside types/kimi_shared_iq4_xs.txt, 33.5 GB, and not beside kimi_attn_iq4_xs.txt, 38.4):

    for p in "512 114688 5" "2048 114688 2" "4096 32768 3"; do set -- $p; .venv/bin/python llmvp.py --slot-sweep --config <variant> \\
        --ubatch $1 --ctx $2 --slots $3 --leans 0,0.5 --effort 75 --gen-tokens 256 --out ~/tmp/kimi_batch_sweep; done

Results and reading: dev/llama_bindings/RESULTS.md, "M5: expert slots against context and speed".
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:  # run as a script: a worker, or by hand
    sys.path.insert(0, str(HERE.parent))
from onboarding._gate import LLMVP, PYTHON, run_worker, vram, worker_env  # noqa: E402

# The warm-up and measured prompts read a fixed, long technical text: the first 16,000 characters of
# dev/moe_stream/MIMO_1T_STREAMING.md as of a6ac187d (2026-12-09), FROZEN into assets/ on 2026-12-10. A FROZEN
# INPUT: it was read live from the write-up until then, so every edit to that record changed what the sweep
# measured; keep these bytes so sweeps stay comparable (a new text means new baselines).
DOC = (HERE / "assets" / "slot_sweep_document.txt").read_text()
Q_WARM = "In two sentences, what is the document above about?"
Q_MEASURE = (
    "Write a detailed, multi-section technical tutorial (at least 1,500 words) that teaches an engineer how to "
    "reproduce the setup described in the document above, step by step, with the reasoning behind each choice."
)


#: the tokens a paired point's warm-up writes, and the prompt every lean reads
WARM_TOKENS, PROMPT_TOKENS = 128, 4096


def point(raw: dict, a) -> dict:
    """``raw``, a resolved config, with the sweep's point in it; ``a.leans`` as numbers."""
    m = raw["model"]
    m.update({"moe_stream_slots": a.slots, "n_ctx": a.ctx, "seed": 12345})
    if a.ubatch is not None:
        m["n_batch"] = m["n_ubatch"] = a.ubatch
    if a.host_gib is not None:
        if m.get("moe_stream_host_gib") is None:
            sys.exit(
                f"--host-gib: {a.config} states no store in memory "
                "(model.moe_stream_host_gib) to make larger or smaller"
            )
        m["moe_stream_host_gib"] = a.host_gib
    if a.lean is not None:
        m["moe_stream_lean"] = a.lean
    if a.leans:
        if a.leans == "config":
            if not m.get("moe_stream_lean"):
                sys.exit(f"--leans config: {a.config} states no lean: name them")
            a.leans = [0.0, float(m["moe_stream_lean"])]
        elif isinstance(a.leans, str):
            a.leans = [float(x) for x in a.leans.split(",")]
        # it boots exact and each request states its own
        m.pop("moe_stream_lean", None)
        if max(a.leans):
            m["moe_stream_lean_max"] = max(a.leans)
    return raw


def cut(text: str, tokens: int, count) -> str:
    """The longest beginning of ``text``, by words, of at most ``tokens`` (``count``: its tokens); repeated first where it is short."""
    while count(text) < tokens:
        text += "\n\n" + text
    words = text.split(" ")
    low, high = 1, len(words)
    while low < high:
        mid = (low + high + 1) // 2
        if count(" ".join(words[:mid])) <= tokens:
            low = mid
        else:
            high = mid - 1
    return " ".join(words[:low])


def turns(a) -> list:
    """What a worker asks: (name, prompt, tokens to write, effort, lean)."""
    if not a.leans:
        return [
            ("warm", DOC + "\n\n" + Q_WARM, 128, None, None),
            ("measured", DOC + "\n\n" + Q_MEASURE, a.gen_tokens, a.effort, None),
        ]
    from inference.tokenizer import build_full_prompt, get_cached_tokenizer

    tokenizer = get_cached_tokenizer()

    def asked(text: str) -> str:
        return text + "\n\n" + Q_MEASURE

    text = cut(DOC, a.prompt_tokens, lambda t: len(build_full_prompt(asked(t), tokenizer, effort=a.effort)))  # fmt: skip
    # a config whose requests may state none is given none
    exact = 0.0 if max(a.leans) else None
    return [("warm", Q_MEASURE, WARM_TOKENS, a.effort, exact)] + [
        (
            f"lean_{lean:g}" if lean else "exact",
            asked(text),
            a.gen_tokens,
            a.effort,
            lean or exact,
        )
        for lean in a.leans
    ]


def speeds(r) -> dict:
    """A completion's reading and writing speeds, parted at the first token: the engine's own prefill span leaves out the prompt's last micro-batch
    (all of a prompt that is one). The first token comes with the prompt, so the writing is of the others. Records made before 2026-12-28 were parted at the prefill span.
    """
    fresh, gen = int(r.fresh_prefill_tokens or 0), int(r.generated_tokens or 0)
    pre = float(r.first_token_ms or 0) / 1000
    dec = max(0.0, float(r.prefill_ms + r.decode_ms) / 1000 - pre) if pre else 0.0
    return {
        "fresh_prompt_tokens": fresh,
        "prefill_s": round(pre, 2),
        "gen_tokens": gen,
        "decode_s": round(dec, 2),
        "read_tok_s": round(fresh / pre, 1) if pre else None,
        "gen_tok_s": round((gen - 1) / dec, 2) if dec and gen > 1 else None,
    }


def sample_cards(pid: int) -> dict:
    """Per-card totals and THIS process's own share (by GPU UUID): a spike in the total that the process does not
    share belongs to someone else on the card (card 0 also carries the desktop)."""
    try:
        g = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        c = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
    except Exception:  # noqa: BLE001
        return {}
    cards = [line.split(", ") for line in g.strip().splitlines()]
    uuid_index = {u: int(i) for i, u, _m in cards}
    total = [int(m) for _i, _u, m in cards][:2]
    proc = [0, 0]
    for line in c.strip().splitlines():
        u, p, m = line.split(", ")
        if int(p) == pid and uuid_index.get(u, 9) < 2:
            proc[uuid_index[u]] += int(m)
    return {"total": total, "proc": proc}


def worker(a) -> None:
    os.chdir(LLMVP)
    sys.path.insert(0, str(LLMVP))
    from core.config import (
        Config,
        _resolve_raw_config,
        keep_nothing,
        resolve_config_path,
        set_config,
    )

    raw, _b, _o = _resolve_raw_config(
        Path(resolve_config_path(a.config)).resolve(),
        logging.getLogger("sweep"),
    )
    set_config(Config(**keep_nothing(point(raw, a))))
    from core.inference import _get_backend, run_completion
    from inference.backends.factory import this_process_is_a_gate

    this_process_is_a_gate()
    peak = [0, 0]
    stop = threading.Event()
    trace: list = []
    phases: list = []
    t0 = time.monotonic()

    def sampler() -> None:
        while not stop.is_set():
            if a.trace:
                smp = sample_cards(os.getpid())
                if smp:
                    trace.append({"t": round(time.monotonic() - t0, 2), **smp})
                    v = smp["total"]
                else:
                    v = []
            else:
                v = vram()
            for i, x in enumerate(v[:2]):
                peak[i] = max(peak[i], x)
            stop.wait(0.25 if a.trace else 2.0)

    threading.Thread(target=sampler, daemon=True).start()
    out: dict = {
        "config": a.config,
        "slots": a.slots,
        "ctx": a.ctx,
        "lean": a.lean,
        "effort": a.effort,
        "gen_tokens_cap": a.gen_tokens,
        "ubatch": a.ubatch,
        "host_gib": a.host_gib,
        "leans": a.leans,
    }

    async def run() -> None:
        t = time.monotonic()
        try:
            backend = await _get_backend()
        except (
            Exception
        ) as exc:  # noqa: BLE001 — a context that does not fit is a result
            out["boot_error"] = f"{type(exc).__name__}: {exc}"[:400]
            return
        out["boot_s"] = round(time.monotonic() - t, 1)
        out["vram_after_boot"] = vram()
        if a.boot_only:
            await backend.shutdown()
            return
        phases.append({"phase": "boot_done", "t": round(time.monotonic() - t0, 2)})
        # --effort on the MEASURED turn only: a reasoning model at 75 (the legacy "high") runs to the cap, so
        # the generation figure covers the same token count on every point (a short answer is not a speed)
        for tag, prompt, n, effort, lean in turns(a):
            t_req = time.monotonic() - t0
            r = await run_completion(
                prompt, max_tokens=n, temperature=0.0, effort=effort, lean=lean
            )
            out[tag] = speeds(r)
            dec = out[tag]["decode_s"]
            print(tag, json.dumps(out[tag]), flush=True)
            t_end = time.monotonic() - t0
            phases.append(
                {
                    "phase": f"{tag}_read",
                    "start": round(t_req, 2),
                    "end": round(t_end - dec, 2),
                }
            )
            phases.append(
                {
                    "phase": f"{tag}_gen",
                    "start": round(t_end - dec, 2),
                    "end": round(t_end, 2),
                }
            )
        out["vram_after_run"] = vram()
        await backend.shutdown()

    asyncio.run(run())
    stop.set()
    out["vram_peak"] = peak
    if a.trace:
        out["trace"] = trace
        out["phases"] = phases
    Path(a.out_file).write_text(json.dumps(out, indent=1))
    print("RESULT", json.dumps(out), flush=True)
    os._exit(0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--config",
        default="mimo-v2.6-pro",
        help="the streamed model's LLMVP config (reference.yaml S6)",
    )
    ap.add_argument("--slots", type=int, required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--lean", type=float, default=None)
    ap.add_argument(
        "--leans",
        help="leans measured one after another in one load, exact first (0,0.5); `config`: exact and the config's own",
    )
    ap.add_argument(
        "--ubatch", type=int, help="micro-batch and batch (default: the config's)"
    )
    ap.add_argument(
        "--host-gib",
        type=float,
        help="the store in memory (model.moe_stream_host_gib; default: the config's)",
    )
    ap.add_argument(
        "--prompt-tokens",
        type=int,
        default=PROMPT_TOKENS,
        help="with --leans: the prompt each of them reads",
    )
    ap.add_argument(
        "--effort",
        type=int,
        default=None,
        help="reasoning effort 0-100 for the measured turn (e.g. 75)",
    )
    ap.add_argument(
        "--reasoning",
        default=None,
        help="DEPRECATED (2026-12-04, the effort line): a legacy level name, read as --effort by "
        "LEGACY_NAMES (high = 75); --effort wins",
    )
    ap.add_argument(
        "--gen-tokens", type=int, default=512, help="the measured turn's max tokens"
    )
    ap.add_argument(
        "--boot-only",
        action="store_true",
        help="boot, read VRAM, exit (the calibration loads)",
    )
    ap.add_argument("--out", default=str(Path.home() / "tmp" / "slot_sweep"))
    ap.add_argument("--worker", action="store_true")
    ap.add_argument(
        "--trace",
        action="store_true",
        help="0.25 s samples: card totals and this process's own share",
    )
    ap.add_argument("--out-file")
    return ap


def _refuse_what_cannot_fit(a) -> None:
    """The point's price a card, printed; a point over it is refused before anything is loaded."""
    from core import config as C
    from onboarding import card_fit

    raw = C._resolve_raw_config(
        Path(C.resolve_config_path(a.config)).resolve(), logging.getLogger("sweep")
    )[0]
    try:
        price = card_fit.of(C.keep_nothing(point(raw, a)))
    except card_fit.NoPrice as exc:
        print(f"cards not priced: {exc}", flush=True)
        return
    print(price.table(), flush=True)
    if over := price.over():
        m = raw["model"]
        sys.exit(
            f"{a.config} at slots {a.slots}, micro-batch {m['n_ubatch']:,}, window {a.ctx:,} cannot fit: "
            + "; ".join(over)
        )
    for line in price.tight():
        print(f"TIGHT: {line}", flush=True)


def main() -> None:
    a = build_parser().parse_args()
    if a.lean is not None and a.leans:
        sys.exit("--lean beside --leans: one of them")
    if a.effort is not None or a.reasoning:
        # one parse for both spellings: validated 0-100, a legacy name through formats.effort.LEGACY_NAMES
        sys.path.insert(0, str(LLMVP))
        from formats.effort import request_effort

        a.effort = request_effort(a.effort, a.reasoning)
    if a.worker:
        worker(a)
        return
    leans = a.leans  # as typed: the worker reads it again
    _refuse_what_cannot_fit(a)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tag = (
        f"s{a.slots}_c{a.ctx}_l{'x' if a.lean is None else a.lean:g}"
        if a.lean is not None
        else f"s{a.slots}_c{a.ctx}_exact"
    )
    tag += f"_e{a.effort}" if a.effort is not None else ""
    tag += f"_g{a.gen_tokens}" if a.gen_tokens != 512 else ""
    tag += f"_ub{a.ubatch}" if a.ubatch is not None else ""
    tag += f"_h{a.host_gib:g}" if a.host_gib is not None else ""
    tag += f"_leans{leans.replace(',', '-')}" if leans else ""
    tag += "_boot" if a.boot_only else ""
    tag += "_trace" if a.trace else ""
    rec = out / f"{tag}.json"
    cmd = (
        [
            PYTHON,
            "-u",
            __file__,
            "--worker",
            "--config",
            a.config,
            "--slots",
            str(a.slots),
            "--ctx",
            str(a.ctx),
            "--out-file",
            str(rec),
            "--gen-tokens",
            str(a.gen_tokens),
        ]
        + (["--lean", str(a.lean)] if a.lean is not None else [])
        + (["--effort", str(a.effort)] if a.effort is not None else [])
        + (["--leans", leans] if leans else [])
        + (["--prompt-tokens", str(a.prompt_tokens)] if leans else [])
        + (["--ubatch", str(a.ubatch)] if a.ubatch is not None else [])
        + (["--host-gib", str(a.host_gib)] if a.host_gib is not None else [])
        + (["--boot-only"] if a.boot_only else [])
        + (["--trace"] if a.trace else [])
    )
    env = worker_env()
    # A worker that dies before writing leaves the PREVIOUS run's record in place, and this would print it as
    # the new result (2026-12-07: a config validation error read as the earlier boot error, twice).
    rec.unlink(missing_ok=True)
    rc = run_worker(cmd, out / f"{tag}.log", LLMVP, env)
    print(
        rec.read_text()
        if rec.exists()
        else f"FAILED rc={rc}; see {out / (tag + '.log')}"
    )


if __name__ == "__main__":
    main()
