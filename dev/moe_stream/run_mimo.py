#!/usr/bin/env python3
"""Step 3 of the MoE-streaming experiment: MiMo-V2.6-Pro-RL (1.02T total, 42B active, 384 experts, top-8)
streamed from ONE NVMe drive on two RTX 3090s (layer split), with the merged PR build.

Model: ggml-org's MXFP4 GGUF as published -- already option (a): routed experts MXFP4 (531 GB), every
other weight Q8_0 (22.85 GB; router and norms F32), so no requantization. VRAM: ~22 GB of non-expert weights + slots x 69 layers x ~20 MB
of expert cache + KV, so `-ub 1` (8+ slots suffice; prompts go one token per pass) and a slot sweep.
Buffered reads (no O_DIRECT): the page cache is the free RAM tier. GPUs must be free.

    python dev/moe_stream/run_mimo.py --slots 8,12,16       # -> results/mimo_<stamp>/
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BIN = Path(
    os.environ.get("MOE_STREAM_BIN")
    or Path.home() / "build/moe_stream/llama.cpp/build/bin"
)
MODEL = (
    Path.home()
    / "models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf"
)
PORT = 8092
PROMPT = (
    "You are a mineralogist. A Raman spectrum of an unknown white mineral shows strong bands at 1086, 712, "
    "282 and 155 cm-1, and the sample effervesces in dilute HCl. Identify the mineral, explain which band "
    "belongs to which vibrational mode, and say how you would distinguish it from aragonite."
)


def _post(path: str, body: dict, timeout: float = 7200) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})  # fmt: skip
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _up(proc, timeout: float = 1800) -> bool:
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
        except Exception:  # noqa: BLE001 -- still loading
            pass
        time.sleep(5)
    return False


def _vram() -> list[int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout  # fmt: skip
    return [int(x) for x in out.split()]


def run(slots: int, io_threads: int, n_predict: int, out_dir: Path, ctx: int) -> dict:
    tag = f"s{slots}_io{io_threads}"
    log = out_dir / f"server_{tag}.log"
    args = [str(BIN / "llama-server"), "-m", str(MODEL), "-ngl", "99", "-sm", "layer", "-ts", "1,1",
            "-c", str(ctx), "-fa", "on", "-ub", "1", "-b", "512", "-np", "1", "--no-webui",
            "--port", str(PORT), "--moe-stream-cache", f"{slots}s",
            "--moe-stream-io-threads", str(io_threads), "--jinja"]  # fmt: skip
    row: dict = {"slots": slots, "io_threads": io_threads, "ctx": ctx}
    t0 = time.time()
    with open(log, "w") as fh:
        proc = subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, LD_LIBRARY_PATH=str(BIN)))  # fmt: skip
    try:
        if not _up(proc):
            row["error"] = (
                f"server did not come up (exit {proc.poll()}); see {log.name}"
            )
            return row
        row["load_s"] = round(time.time() - t0)
        row["vram_mib_loaded"] = _vram()
        r = _post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": n_predict, "temperature": 0, "top_k": 1, "seed": 1,
        })  # fmt: skip
        t = r.get("timings") or {}
        msg = (r.get("choices") or [{}])[0].get("message") or {}
        row.update(
            prompt_n=t.get("prompt_n"), prompt_tps=round(t.get("prompt_per_second") or 0, 3),
            gen_n=t.get("predicted_n"), gen_tps=round(t.get("predicted_per_second") or 0, 3),
            reasoning=(msg.get("reasoning_content") or "")[:2000], text=(msg.get("content") or "")[:2000],
            vram_mib_after=_vram(),
        )  # fmt: skip
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        time.sleep(5)
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", default="8,12")
    ap.add_argument("--io-threads", type=int, default=4)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=8192)
    a = ap.parse_args()
    out_dir = HERE / "results" / f"mimo_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in [int(x) for x in a.slots.split(",")]:
        row = run(s, a.io_threads, a.n_predict, out_dir, a.ctx)
        rows.append(row)
        (out_dir / "summary.json").write_text(json.dumps(rows, indent=1))
        print(f"slots {s:>3}: load {row.get('load_s', '-')}s  prompt {row.get('prompt_tps', '-')} t/s "
              f"({row.get('prompt_n', '-')})  gen {row.get('gen_tps', '-')} t/s ({row.get('gen_n', '-')})  "
              f"vram {row.get('vram_mib_after', row.get('vram_mib_loaded', '-'))} {row.get('error', '')}",
              flush=True)  # fmt: skip
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
