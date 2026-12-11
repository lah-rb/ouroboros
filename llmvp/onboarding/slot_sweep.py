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
LLMVP = HERE.parents[1] / "llmvp"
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


def vram() -> list[int]:
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        ).stdout
        return [int(x) for x in q.split()]
    except Exception:  # noqa: BLE001
        return []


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
    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    raw, _b, _o = _resolve_raw_config(
        Path(resolve_config_path(a.config)).resolve(),
        logging.getLogger("sweep"),
        apply_n_ctx=True,
    )
    raw["model"].update({"moe_stream_slots": a.slots, "n_ctx": a.ctx, "seed": 12345})
    if a.lean is not None:
        raw["model"]["moe_stream_lean"] = a.lean
    raw["logging"] = {"enabled": False}
    set_config(Config(**raw))
    from core.inference import _get_backend, run_completion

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
        for tag, q, n in (("warm", Q_WARM, 128), ("measured", Q_MEASURE, a.gen_tokens)):
            t_req = time.monotonic() - t0
            # --effort on the MEASURED turn only: a reasoning model at 75 (the legacy "high") runs to the cap, so
            # the generation figure covers the same token count on every point (a short answer is not a speed)
            effort = a.effort if tag == "measured" else None
            r = await run_completion(
                DOC + "\n\n" + q, max_tokens=n, temperature=0.0, effort=effort
            )
            fresh = int(getattr(r, "fresh_prefill_tokens", 0) or 0)
            pre, dec = float(r.prefill_ms or 0) / 1000, float(r.decode_ms or 0) / 1000
            gen = int(r.generated_tokens or 0)
            out[tag] = {
                "fresh_prompt_tokens": fresh,
                "prefill_s": round(pre, 1),
                "gen_tokens": gen,
                "decode_s": round(dec, 1),
                "read_tok_s": round(fresh / pre, 1) if pre else None,
                "gen_tok_s": round(gen / dec, 2) if dec else None,
            }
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


def main() -> None:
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
    a = ap.parse_args()
    if a.effort is not None or a.reasoning:
        # one parse for both spellings: validated 0-100, a legacy name through formats.effort.LEGACY_NAMES
        sys.path.insert(0, str(LLMVP))
        from formats.effort import request_effort

        a.effort = request_effort(a.effort, a.reasoning)
    if a.worker:
        worker(a)
        return
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tag = (
        f"s{a.slots}_c{a.ctx}_l{'x' if a.lean is None else a.lean:g}"
        if a.lean is not None
        else f"s{a.slots}_c{a.ctx}_exact"
    )
    tag += f"_e{a.effort}" if a.effort is not None else ""
    tag += f"_g{a.gen_tokens}" if a.gen_tokens != 512 else ""
    tag += "_boot" if a.boot_only else ""
    tag += "_trace" if a.trace else ""
    rec = out / f"{tag}.json"
    cmd = (
        [
            sys.executable,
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
        + (["--boot-only"] if a.boot_only else [])
        + (["--trace"] if a.trace else [])
    )
    env = dict(os.environ, LD_LIBRARY_PATH=str(Path.home() / "cuda-libs"))
    # A worker that dies before writing leaves the PREVIOUS run's record in place, and this would print it as
    # the new result (2026-12-07: a config validation error read as the earlier boot error, twice).
    rec.unlink(missing_ok=True)
    with open(out / f"{tag}.log", "w") as log:
        r = subprocess.run(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=str(LLMVP)
        )
    print(
        rec.read_text()
        if rec.exists()
        else f"FAILED rc={r.returncode}; see {out / (tag + '.log')}"
    )


if __name__ == "__main__":
    main()
