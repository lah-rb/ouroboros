#!/usr/bin/env python3
"""Step 2a of the MoE-streaming experiment (2026-10-14): does llama.cpp PR #25294 (--moe-stream) work on this
machine's layout -- CUDA, two RTX 3090s, layer split -- and does it keep the output EXACT?

OLMoE-1B-7B Q4_K_M (64 experts, 8 used, the PR author's own validation model). Every arm is a fresh
llama-server from the PR build (~/build/moe_stream/llama.cpp) with the same 512-token prompt, greedy, 128 new
tokens; the baseline (all on GPU, no streaming) is the reference text. GPUs must be free (mission paused,
LLMVP stopped).

    python dev/moe_stream/validate_olmoe.py      # -> results/olmoe_<stamp>.json
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = Path(
    os.environ.get("MOE_STREAM_BIN")
    or Path.home() / "build/moe_stream/llama.cpp/build/bin"
)
MODEL = Path.home() / "models/moe_stream/olmoe/olmoe-1b-7b-0924-instruct-q4_k_m.gguf"
PORT = 8091
BASE = ["-m", str(MODEL), "-ngl", "99", "-sm", "layer", "-c", "4096", "--port", str(PORT),
        "-np", "1", "--no-webui", "-fa", "on"]  # fmt: skip
PROMPT = (
    (
        "The Raman spectrum of calcite shows a strong symmetric stretching band of the carbonate ion near "
        "1086 cm-1, lattice modes near 155 and 282 cm-1, and an in-plane bending mode near 712 cm-1. "
    )
    * 14
    + "\nSummarize what these bands say about the mineral's structure, in detail:\n"
)

ARMS = {
    # the PR refuses fewer than 3 * n_expert_used slots per layer (24 for OLMoE's top-8)
    "baseline": [],
    "baseline_ub1": [
        "-ub",
        "1",
    ],  # the reference for *_ub1 arms (ubatch size changes the float order)
    "stream_24s_io4": ["--moe-stream-cache", "24s", "--moe-stream-io-threads", "4"],
    "stream_32s_io4": ["--moe-stream-cache", "32s", "--moe-stream-io-threads", "4"],
    "stream_64s_io4": [
        "--moe-stream-cache",
        "64s",
        "--moe-stream-io-threads",
        "4",
    ],  # every expert
    "stream_24s_io1": ["--moe-stream-cache", "24s", "--moe-stream-io-threads", "1"],
    "stream_24s_io8": ["--moe-stream-cache", "24s", "--moe-stream-io-threads", "8"],
    "stream_24s_direct": [
        "--moe-stream-cache",
        "24s",
        "--moe-stream-io-threads",
        "4",
        "--moe-stream-direct",
    ],
    "stream_cpu_moe": [
        "--moe-stream-cache",
        "24s",
        "--moe-stream-io-threads",
        "4",
        "--cpu-moe",
    ],
    "stream_16s_ub1": [
        "--moe-stream-cache",
        "16s",
        "--moe-stream-io-threads",
        "4",
        "-ub",
        "1",
    ],
}


def _post(path: str, body: dict, timeout: float = 600) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})  # fmt: skip
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _wait_up(proc, log: Path, timeout: float = 300) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{PORT}/health", timeout=5
            ) as r:
                if r.status == 200:
                    return True
        except Exception:  # noqa: BLE001 -- not up yet
            pass
        time.sleep(2)
    return False


def run_arm(name: str, extra: list[str], out_dir: Path) -> dict:
    log = out_dir / f"server_{name}.log"
    env = dict(os.environ, LD_LIBRARY_PATH=str(BUILD))
    with open(log, "w") as fh:
        proc = subprocess.Popen([str(BUILD / "llama-server"), *BASE, *extra], stdout=fh,
                                stderr=subprocess.STDOUT, env=env, start_new_session=True)  # fmt: skip
    row: dict = {"arm": name, "args": extra}
    try:
        if not _wait_up(proc, log):
            row["error"] = (
                f"server did not come up (exit {proc.poll()}); see {log.name}"
            )
            return row
        body = {"prompt": PROMPT, "n_predict": 128, "temperature": 0, "top_k": 1, "seed": 1,
                "cache_prompt": False}  # fmt: skip
        _post("/completion", dict(body, n_predict=8))  # warm-up
        r = _post("/completion", body)
        t = r.get("timings") or {}
        row.update(text=r.get("content", ""), prompt_n=t.get("prompt_n"),
                   prompt_tps=round(t.get("prompt_per_second") or 0, 1),
                   gen_tps=round(t.get("predicted_per_second") or 0, 1))  # fmt: skip
    finally:
        if proc.poll() is None:  # a server that aborted on its own is already gone
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        time.sleep(3)
    return row


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ngl", default="99", help="0 = CPU only (runs beside the live GPU mission)"
    )
    ap.add_argument("--arms", default="", help="comma list of ARMS keys (default: all)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--threads", default="", help="-t for llama-server (CPU runs)")
    ap.add_argument("--sm", default="layer", help="split mode: layer | tensor")
    ap.add_argument("--model", default="", help="another MoE GGUF (default: OLMoE)")
    ap.add_argument(
        "--all-slots", type=int, default=0, help="slots = n_expert: the PR then switches streaming off -- a control arm"
    )
    ap.add_argument(
        "--few-slots", type=int, default=0, help="slots with misses, run at -ub 1"
    )
    a = ap.parse_args()
    BASE[BASE.index("-ngl") + 1] = a.ngl
    BASE[BASE.index("-sm") + 1] = a.sm
    if a.model:
        BASE[BASE.index("-m") + 1] = a.model
    if a.all_slots and a.few_slots:
        # model-generic gate arms: a control (slots = n_expert, streaming off) and real misses at -ub 1 vs a -ub 1 baseline
        ARMS.clear()
        ARMS.update({
            "baseline": [],
            "baseline_ub1": ["-ub", "1"],
            "stream_all": ["--moe-stream-cache", f"{a.all_slots}s", "--moe-stream-io-threads", "4"],
            "stream_few_ub1": ["--moe-stream-cache", f"{a.few_slots}s", "--moe-stream-io-threads", "4", "-ub", "1"],
        })  # fmt: skip
    if a.threads:
        BASE.extend(["-t", a.threads])
    arms = {k: v for k, v in ARMS.items() if not a.arms or k in a.arms.split(",")}
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = HERE / "results" / f"olmoe_{stamp}{('_' + a.tag) if a.tag else ''}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, extra in arms.items():
        row = run_arm(name, extra, out_dir)
        rows.append(row)
        # *_ub1 arms compare to baseline_ub1 when it ran: ubatch size changes accumulation order
        by = {r["arm"]: r for r in rows}
        ref_arm = (
            "baseline_ub1"
            if name.endswith("_ub1") and "baseline_ub1" in by
            else "baseline"
        )
        ref = by.get(ref_arm, rows[0]).get("text", "")
        row["reference"] = ref_arm
        same = row.get("text") == ref if ref and "text" in row else None
        prefix = 0
        if ref and row.get("text"):
            while (
                prefix < min(len(ref), len(row["text"]))
                and ref[prefix] == row["text"][prefix]
            ):
                prefix += 1
        row["matches_baseline"] = same
        row["common_prefix_chars"] = prefix
        print(f"{name:20} prompt {row.get('prompt_tps', '-'):>7} t/s  gen {row.get('gen_tps', '-'):>6} t/s  "
              f"same={same} prefix={prefix}/{len(ref)} {row.get('error', '')}", flush=True)  # fmt: skip
    (out_dir / "summary.json").write_text(json.dumps(rows, indent=1))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
