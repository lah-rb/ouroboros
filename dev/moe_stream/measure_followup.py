#!/usr/bin/env python3
"""How fast does the streamed model read a prompt hot? (2026-11-30, step 38) A conversation of three turns on one server.

measure_spec.py's prompt rate is a cold one: every run starts with empty slots and an empty RAM cache, and its prompt
is 89 tokens. Here one llama-server per arm takes the reference question (256 tokens of answer), then two follow-up
questions of about 300 tokens each, written for this (`followup_1.txt`, `followup_2.txt` in results/followup_texts/),
with the conversation so far in front of them. The server reuses what its KV cache already holds and reads the rest;
by then the slots and the RAM cache hold what the first turn used. Each turn's prompt tokens read (not reused), their
time and rate come from the server's timings; the loader's statistics cover the whole conversation.

    python -u dev/moe_stream/measure_followup.py --arms lean1_ub1,lean1_ub2,exact_ub1,exact_ub2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import signal
import subprocess
import time
from pathlib import Path

import measure_mimo as M
import measure_spec as S

HERE = Path(__file__).resolve().parent
TEXTS = HERE / "results" / "followup_texts"
BASE_ENV = {  # the best configuration of step 36: packing, read-ahead, upload-ahead, one copy, top-k, graph cache
    "LLAMA_MOE_STREAM_PACKED": "/mnt/stream/mimo-v2.6-pro-rl-pack3", "LLAMA_MOE_STREAM_PREFETCH": "2",
    "LLAMA_MOE_STREAM_UPLOAD_AHEAD": "1", "LLAMA_MOE_STREAM_HINT_ONECOPY": "1", "LLAMA_MOE_STREAM_HINT_TOPK": "1",
    "GGML_META_GRAPH_CACHE": "1",
}  # fmt: skip
LEAN1 = {"LLAMA_MOE_STREAM_ROUTE_LEAN": "1", "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN": "1"}
ARMS = {
    "lean1_ub1": {"slots": 17, "ub": 1, "env": LEAN1},  # the 8.42 tok/s configuration of step 37's DFlash window
    "lean1_ub2": {"slots": 17, "ub": 2, "env": LEAN1},  # two prompt tokens a pass
    "exact_ub1": {"slots": 17, "ub": 1, "env": {}},
    "exact_ub2": {"slots": 17, "ub": 2, "env": {}},
    # step 39: the prompt in batches of 512, run in waves that skip (patch_skip_waves.py); 16 slots leave the room
    #   the batch's compute buffers need
    "exact_ub512w": {"slots": 16, "ub": 512, "env": {"LLAMA_MOE_STREAM_SKIP_WAVES": "1"}},
    "lean1_ub512w": {"slots": 16, "ub": 512, "env": {"LLAMA_MOE_STREAM_SKIP_WAVES": "1", **LEAN1}},
    "exact_ub1_16": {"slots": 16, "ub": 1, "env": {}},
}
# step 41: the waves' reads (patch_wave_reads.py): 1 MiB chunks, reading 4 waves ahead, keeping out of the RAM cache
_W = {"LLAMA_MOE_STREAM_SKIP_WAVES": "1"}
_C = {"LLAMA_MOE_STREAM_WAVE_CHUNK_KB": "1024"}
_A = {"LLAMA_MOE_STREAM_WAVE_AHEAD": "4"}
_N = {"LLAMA_MOE_STREAM_WAVE_NOCACHE": "1"}
ARMS.update({
    "exact_w_c1m": {"slots": 16, "ub": 512, "env": {**_W, **_C}},
    "exact_w_c1m_a4": {"slots": 16, "ub": 512, "env": {**_W, **_C, **_A}},
    "exact_w_all": {"slots": 16, "ub": 512, "env": {**_W, **_C, **_A, **_N}},
    "lean1_w_all": {"slots": 16, "ub": 512, "env": {**_W, **_C, **_A, **_N, **LEAN1}},
})
# step 41: each wave weights and sums its pairs before the cards all-reduce (patch_wave_sumk.py)
_S = {"LLAMA_MOE_STREAM_WAVE_SUMK": "1"}
ARMS.update({
    "exact_w_sumk": {"slots": 16, "ub": 512, "env": {**_W, **_S}},
    "exact_w_all_sumk": {"slots": 16, "ub": 512, "env": {**_W, **_C, **_A, **_N, **_S}},
    "lean1_w_all_sumk": {"slots": 16, "ub": 512, "env": {**_W, **_C, **_A, **_N, **_S, **LEAN1}},
})
# step 42: the whole set together, and slots against batching. WB = the batched read's best (steps 39-41); G = the
#   guess slot (step 37), which needs 18 slots and so a context of 4,096
_WB = {**_W, **_C, **_A, **_N, **_S}
_G = {"LLAMA_MOE_STREAM_GUESS_SLOT": "1"}
ARMS.update({
    "e17": {"slots": 17, "ub": 1, "env": {}},
    "e16w": {"slots": 16, "ub": 512, "env": {**_WB}},
    "e17w256": {"slots": 17, "ub": 256, "env": {**_WB}},
    "e18g4k": {"slots": 18, "ub": 1, "ctx": 4096, "env": {**_G}},
    "l17": {"slots": 17, "ub": 1, "env": {**LEAN1}},
    "l16w": {"slots": 16, "ub": 512, "env": {**_WB, **LEAN1}},
    "l17w256": {"slots": 17, "ub": 256, "env": {**_WB, **LEAN1}},
    "l18g4k": {"slots": 18, "ub": 1, "ctx": 4096, "env": {**_G, **LEAN1}},
})
# step 43: a layer's batched output kept partial on each card, exchanged once a layer (patch_wave_defer.py)
_D = {"LLAMA_MOE_STREAM_WAVE_DEFER": "1"}
# step 44: the routing on the cards, through a mailbox a loader thread serves (patch_gpu_route.py)
# the routing needs eager loading, 32 hardware queues and no CUDA graphs (each a deadlock otherwise, step 44); its
#   references get the first two and keep their graphs
_E = {"CUDA_MODULE_LOADING": "EAGER", "CUDA_DEVICE_MAX_CONNECTIONS": "32"}
_R = {"LLAMA_MOE_STREAM_GPU_ROUTE": "1", "GGML_CUDA_DISABLE_GRAPHS": "1", **_E}
ARMS.update({
    "e16wd": {"slots": 16, "ub": 512, "env": {**_WB, **_D}},
    "l16wd": {"slots": 16, "ub": 512, "env": {**_WB, **_D, **LEAN1}},
    "e17w256d": {"slots": 17, "ub": 256, "env": {**_WB, **_D}},
    "l17w256d": {"slots": 17, "ub": 256, "env": {**_WB, **_D, **LEAN1}},
    "e17e": {"slots": 17, "ub": 1, "env": {**_E}},
    "l17e": {"slots": 17, "ub": 1, "env": {**_E, **LEAN1}},
    "e16wde": {"slots": 16, "ub": 512, "env": {**_WB, **_D, **_E}},
    "l16wde": {"slots": 16, "ub": 512, "env": {**_WB, **_D, **_E, **LEAN1}},
    "e17r": {"slots": 17, "ub": 1, "env": {**_R}},
    "l17r": {"slots": 17, "ub": 1, "env": {**_R, **LEAN1}},
    "e16wdr": {"slots": 16, "ub": 512, "env": {**_WB, **_D, **_R}},
    "l16wdr": {"slots": 16, "ub": 512, "env": {**_WB, **_D, **_R, **LEAN1}},
})
# step 45: the batched read's waves through the routing mailbox too (patch_gpu_waves.py)
_GW = {"LLAMA_MOE_STREAM_GPU_WAVES": "1"}
ARMS.update({
    "e16wdg": {"slots": 16, "ub": 512, "env": {**_WB, **_D, **_R, **_GW}},
    "l16wdg": {"slots": 16, "ub": 512, "env": {**_WB, **_D, **_R, **_GW, **LEAN1}},
})
# step 47: the long-document configuration of step 46 (12 slots, 4,096-token batches) in step 38's chat conversation
ARMS.update({
    "e12w4096d": {"slots": 12, "ub": 4096, "env": {**_WB, **_D}},
    "l12w4096d": {"slots": 12, "ub": 4096, "env": {**_WB, **_D, **LEAN1}},
})
# step 48: a lean of 0.5 (+0.3 % perplexity, level with harmless reordering, step 33) with the night's levers, context 8,192
LEAN05 = {"LLAMA_MOE_STREAM_ROUTE_LEAN": "0.5", "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN": "0.5"}
ARMS.update({
    "h16wd": {"slots": 16, "ub": 512, "env": {**_WB, **_D, **LEAN05}},
    "h17wd": {"slots": 17, "ub": 512, "env": {**_WB, **_D, **LEAN05}},
    "h17": {"slots": 17, "ub": 1, "env": {**LEAN05}},
})
# step 49: 17 slots batched with a RustDesk session open, GNOME's RDP server stopped; exact; and an 18-slot probe
ARMS.update({
    "e17wd": {"slots": 17, "ub": 512, "env": {**_WB, **_D}},
    "h18g": {"slots": 18, "ub": 1, "env": {**_G, **LEAN05}},
})


def run(name: str, n_first: int, n_follow: int) -> dict:
    arm = ARMS[name]
    out = HERE / "results" / f"mimo_followup_{time.strftime('%Y%m%d_%H%M%S')}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(M.BIN / "llama-server"), "-m", str(M.STRIPE), "-ngl", "99", "-sm", "tensor", "-ts", "1,1", "-c", str(arm.get("ctx", 8192)), "-fa", "on",
           "-ub", str(arm["ub"]), "-b", str(max(512, arm["ub"])), "--moe-stream-cache", f"{arm['slots']}s", "--moe-stream-io-threads", "8", "--moe-stream-direct",
           "--jinja", "--port", str(S.PORT), "-np", "1", "--no-webui", "-lv", "4"]  # fmt: skip
    for first in {p for p in (M.MODEL, M.SPLIT, M.STRIPE) if p.exists()}:
        M.evict(first)
    env = dict(os.environ, LD_LIBRARY_PATH=str(M.BIN), **S.ENV, **BASE_ENV, **arm["env"])
    row: dict = {"arm": name, "slots": arm["slots"], "ub": arm["ub"], "ctx": arm.get("ctx", 8192), "env": {**BASE_ENV, **arm["env"]}, "dir": out.name, "turns": []}
    with open(out / "server.log", "w") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY)),
                                env=env)  # fmt: skip
    try:
        if not S.up(proc):
            row["error"] = f"the server did not come up (exit {proc.poll()})"
        else:
            messages = [{"role": "user", "content": M.PROMPT}]
            for i, (text, n) in enumerate([(None, n_first), ((TEXTS / "followup_1.txt").read_text(), n_follow),
                                           ((TEXTS / "followup_2.txt").read_text(), n_follow)]):  # fmt: skip
                if text is not None:
                    messages.append({"role": "user", "content": text.strip()})
                body = {"messages": messages, "max_tokens": n, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": True, "stream": False}
                t0 = time.time()
                r = S.post("/v1/chat/completions", body)
                msg = r["choices"][0]["message"]
                t = r.get("timings", {})
                row["turns"].append({"turn": i, "wall_s": round(time.time() - t0, 1), "timings": t,
                                     "reasoning": msg.get("reasoning_content") or "", "content": msg.get("content") or ""})  # fmt: skip
                print(f"{time.strftime('%H:%M:%S')} {name} turn {i}: read {t.get('prompt_n')} tokens (reused {t.get('cache_n')}) in "
                      f"{t.get('prompt_ms', 0) / 1000:.1f} s = {t.get('prompt_per_second', 0):.2f} tok/s; generated {t.get('predicted_n')} at "
                      f"{t.get('predicted_per_second', 0):.2f} tok/s", flush=True)  # fmt: skip
                messages.append({"role": "assistant", "content": msg.get("content") or "", "reasoning_content": msg.get("reasoning_content") or ""})
    except Exception as e:  # noqa: BLE001 -- recorded, the server is stopped below
        row["error"] = f"{type(e).__name__}: {e}"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        row["exit"] = proc.returncode
        time.sleep(3)
    log = (out / "server.log").read_text(errors="replace")
    grab = lambda pat: (m.group(1) if (m := re.search(pat, log)) else None)  # noqa: E731
    row.update(stream_hits=grab(r"moe stream: (remap calls[^\n]*)"), stream_io=grab(r"moe stream: (io per load[^\n]*)"),
               stream_ram=grab(r"moe stream: (ram cache[^\n]*)"), aborted=grab(r"(GGML_ABORT[^\n]*|GGML_ASSERT[^\n]*|terminate called[^\n]*)"))  # fmt: skip
    (out / "summary.json").write_text(json.dumps(row, indent=1))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="lean1_ub1,lean1_ub2,exact_ub1,exact_ub2")
    ap.add_argument("--n-first", type=int, default=256)
    ap.add_argument("--n-follow", type=int, default=32)
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    for x in arms:
        if x not in ARMS:
            raise SystemExit(f"unknown arm {x!r}: one of {sorted(ARMS)}")
    used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
    if any(int(u) > 2000 for u in used):
        raise SystemExit(f"the GPUs are not free: {used} MiB in use")
    out = HERE / "results" / f"followup_window_{time.strftime('%Y%m%d_%H%M%S')}.json"
    rows = []
    for x in arms:
        rows.append(run(x, a.n_first, a.n_follow))
        out.write_text(json.dumps({"arms": arms, "runs": rows}, indent=1))
    print(f"wrote {out}\nWINDOW DONE", flush=True)


if __name__ == "__main__":
    main()
