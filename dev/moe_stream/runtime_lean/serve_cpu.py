#!/usr/bin/env python3
"""LLMVP's own backend and engine on a small streamed model on the CPU, requests at several leans (2026-12-25): what the unit tests' doubles
stand in for. In process: no server, no port. About a minute and 3 GB.

    cd llmvp && CUDA_VISIBLE_DEVICES= .venv/bin/python ../dev/moe_stream/runtime_lean/serve_cpu.py --bundle <a CPU bundle's path> [--model M.gguf]
"""

import argparse
import asyncio
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "llmvp"))

BAD = []


def check(what: str, ok: bool, detail: object = "") -> None:
    print(f"[{'ok' if ok else 'FAILED'}] {what}" + (f": {detail}" if detail != "" else ""), flush=True)
    BAD.extend([] if ok else [what])


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--model", default=str(Path.home() / "models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf"))
    a = ap.parse_args()
    import core.config as C
    from core.errors import LeanRefused
    from core.routing_lean import RESIDENT, LeanRun
    from inference.generate_options import GenerateOptions
    from inference.token_record import read_record

    work = tempfile.mkdtemp()
    cfg = C.Config.model_validate({
        "cache_strategy": "batched",
        "app": {"host": "127.0.0.1", "port": 1, "log_level": "info"},
        "model": {"name": "olmoe", "family": "olmo", "path": a.model, "n_ctx": 4096, "n_batch": 64, "n_ubatch": 64, "n_gpu_layers": 0,
                  "split_mode": "none", "swa_full": True, "moe_stream": True, "moe_stream_slots": 24, "moe_stream_io_threads": 2,
                  "moe_stream_lean": 0.5, "moe_stream_lean_max": "resident", "ouro_bundle": a.bundle, "seed": 1, "verbose": False},
        "prompt": {"persona_file": "./knowledge/SOUL.md"}, "knowledge": {"tokens_bin": "./data/m.tokens.bin", "token_limit": 1024},
        "generation": {"token_record": True}, "logging": {"enabled": False, "directory": work},
        "resources": {"max_concurrent_requests": 2, "cpu_threads": 4},
    })  # fmt: skip
    C.set_config(cfg)
    import preprocessing.static_tokens as st
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    head = list(range(1000, 1040))  # any forty tokens
    st.get_static_tokens = lambda *a, **k: list(head)
    be = LlamaCppBackend(cfg, primary=True)
    await be.initialize()
    lean = be._routing_lean
    try:
        check("the head is written at the config's lean", lean.cells.runs(be._engine._persona_heads["default"].seq, 40) == [LeanRun(40, 0.5)])

        async def ask(seat, start, n, at, **more):
            out = await be.generate_async(instance=seat, prompt_tokens=list(range(start, start + 20)), max_tokens=n, temperature=0.0,
                                          options=GenerateOptions(static_in_prompt=False, session=True, lean=at, **more))  # fmt: skip
            return out, read_record(seat._last_token_record.path).header

        seat = await be.acquire_instance()
        spans = []
        for at in (1.0, 0.0, None, RESIDENT):
            before = lean.counters()
            _, h = await ask(seat, 2000 + 50 * len(spans), 12, at)
            after = lean.counters()
            spans.append((seat._last_lean, h["lean"], h["cached_leans"], h["prompt"]["cached"], after["misses"] - before["misses"]))
        check("each turn of one session ran at its own lean", [s[0] for s in spans] == [1.0, 0.0, 0.5, RESIDENT], [s[1] for s in spans])
        check("the records' cached cells add up", all(sum(r["tokens"] for r in s[2]) == s[3] for s in spans))
        check("and name the leans before them, in order", [r["lean"] for r in spans[3][2]] == [0.5, 1.0, 0.0, 0.5], spans[3][2])
        check("the resident turn, prompt and all, loaded nothing", spans[3][4] == 0 and spans[1][4] > 0, [s[4] for s in spans])
        try:
            lean.maximum = 1.0
            await ask(seat, 3000, 4, 2.0)
            check("a lean above the range is refused", False)
        except LeanRefused as e:
            check("a lean above the range is refused", True, e)
        finally:
            lean.maximum = RESIDENT
        other = await be.acquire_instance()
        changes = lean.changes
        both = await asyncio.gather(ask(seat, 4000, 24, 0.0), ask(other, 4100, 24, 1.0), return_exceptions=True)
        check("two seats at two leans both answer, one after the other", not any(isinstance(b, BaseException) for b in both) and lean.changes - changes == 2, both if any(isinstance(b, BaseException) for b in both) else lean.changes - changes)
        said = be.get_health_status()["routing_lean"]
        check("health says so", said["seats"][0]["cells"][-1].lean == 0.0 and said["seats"][1]["cells"][-1].lean == 1.0 and said["loads"] > 0, json.dumps({k: said[k] for k in ("now", "config", "changes", "loads", "waiting")}))
        cells = [r.tokens for r in said["seats"][0]["cells"]]
        check("the ledger covers every cell of the seat", sum(cells) == seat.n_tokens and None not in [r.lean for r in said["seats"][0]["cells"]], cells)
        await be.release_instance(other)
        await be.release_instance(seat)
        said = await be.refresh_context("test")
        check("a rebuilt context's head is the config's lean's again", said["status"] == "ok" and lean.cells.runs(be._engine._persona_heads["default"].seq, 40) == [LeanRun(40, 0.5)] and lean.now == 0.5)
    finally:
        await be.shutdown()
    print("PASS" if not BAD else f"FAIL: {len(BAD)}")
    return 1 if BAD else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
