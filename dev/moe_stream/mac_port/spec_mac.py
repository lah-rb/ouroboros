#!/usr/bin/env python3
"""Speculative decoding on the streamed MiMo-V2.6-Pro on the Mac (Metal): does the DFlash drafter change its speed?
2026-12-09. After the box's measure_spec.py (step 14): one llama-server per arm, the same single chat turn, greedy,
256 new tokens, then SIGTERM so the loader prints its stream statistics. 60 slots here, so a verify batch of up to
seven tokens runs in ONE pass (n_tokens * 8 <= slots); the box's 16-17 slots allowed two.

    python3 spec_mac.py --arms base,dflash1,dflash3,dflash6 [--lean 1]
"""
import argparse
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
BIN = HOME / "build/moe_stream_ds41/llama.cpp/build/bin"
MODEL = HOME / "models/moe_stream/mimo-v2.6-pro-rl/MiMo-V2.6-Pro-RL-MXFP4-00001-of-00007.gguf"
DFLASH = MODEL.parent / "dflash-MiMo-V2.6-Pro-RL-Q8_0.gguf"
OUT = HOME / "tmp/moe_stream_mac/spec"
PORT = 8093
PROMPT = ("You are a mineralogist. A Raman spectrum of an unknown white mineral shows strong bands at 1086, 712, "
          "282 and 155 cm-1, and the sample effervesces in dilute HCl. Identify the mineral, explain which band "
          "belongs to which vibrational mode, and say how you would distinguish it from aragonite.")
ENV = {"LLAMA_MOE_STREAM_READ_CHUNK_KB": "1024", "LLAMA_MOE_STREAM_READ_THREADS": "16", "LLAMA_MOE_STREAM_OVERLAP": "1",
       "LLAMA_MOE_STREAM_RAM_CACHE_GB": "4", "LLAMA_MOE_STREAM_PREFETCH": "2", "LLAMA_MOE_STREAM_UPLOAD_AHEAD": "1",
       "LLAMA_MOE_STREAM_HINT_ONECOPY": "1", "LLAMA_MOE_STREAM_STATS_AT_EXIT": "1"}
SLOTS = 60


def dflash(n, ngl=99):
    return {"ub": n + 1, "spec": ["--spec-type", "draft-dflash", "-md", str(DFLASH), "--spec-draft-n-max", str(n),
                                  "--spec-draft-ngl", str(ngl), "--spec-draft-n-ubatch", "8"]}


# ubN: no drafter, the pass size a drafter arm of N - 1 drafts runs with (the drafter's own baseline)
ARMS = {"base": {"ub": 1, "spec": []}, **{f"ub{n}": {"ub": n, "spec": []} for n in (2, 3, 4, 5, 7)}}
for n in (1, 2, 3, 4, 5, 6):
    ARMS[f"dflash{n}"] = dflash(n)
    ARMS[f"dflash{n}cpu"] = dflash(n, ngl=0)


def post(path, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def up(proc, timeout=600):
    end = time.time() + timeout
    while time.time() < end and proc.poll() is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:
            time.sleep(2)
    return False


def run(name, lean, n_predict):
    arm = ARMS[name]
    tag = (f"{name}_lean{lean}" if lean else name) + SUFFIX
    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **ENV)
    if lean:
        env.update(LLAMA_MOE_STREAM_ROUTE_LEAN=str(lean), LLAMA_MOE_STREAM_LOOKAHEAD_LEAN=str(lean))
    cmd = [str(BIN / "llama-server"), "-m", str(MODEL), "-ngl", "99", "-c", "8192", "-fa", "on", "-ub", str(arm["ub"]),
           "-b", "512", "--moe-stream-cache", f"{SLOTS}s", "--moe-stream-io-threads", "8", "--jinja", "--port", str(PORT),
           "-np", "1", "--no-webui", "-lv", "4", *arm["spec"]]
    row = {"arm": tag, "ub": arm["ub"], "spec": arm["spec"], "lean": lean, "slots": SLOTS}
    t0 = time.time()
    with open(d / "server.log", "w") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env=env)
    try:
        if not up(proc):
            row["error"] = f"the server did not come up (exit {proc.poll()})"
        else:
            row["load_s"] = round(time.time() - t0, 1)
            body = {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": n_predict, "temperature": 0,
                    "top_k": 1, "seed": 1, "cache_prompt": False, "stream": False}
            t1 = time.time()
            r = post("/v1/chat/completions", body)
            row["wall_s"] = round(time.time() - t1, 1)
            msg = r["choices"][0]["message"]
            row["text"] = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
            row["timings"] = r.get("timings", {})
    except Exception as e:  # recorded; the server is stopped below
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
    log = (d / "server.log").read_text(errors="replace")

    def grab(pat):
        m = re.search(pat, log)
        return m.group(1) if m else None

    row.update(stream_hits=grab(r"moe stream: (remap calls[^\n]*)"), stream_stall=grab(r"moe stream: (load stall[^\n]*)"),
               stream_io=grab(r"moe stream: (io per load[^\n]*)"),
               aborted=grab(r"(GGML_ABORT[^\n]*|GGML_ASSERT[^\n]*|terminate called[^\n]*)"),
               spec_stats=(lambda m: re.sub(r"\s+", " ", m[-1]) if m else None)(
                   re.findall(r"statistics\s+draft-[a-z0-9]+:[^\n]*", log)))
    (d / "summary.json").write_text(json.dumps(row, indent=1))
    t = row.get("timings", {})
    print(f"{time.strftime('%H:%M:%S')} {tag}: {t.get('predicted_n')} tokens at {t.get('predicted_per_second', 0):.3f} tok/s "
          f"({t.get('predicted_per_token_ms', 0):.1f} ms), prompt {t.get('prompt_per_second', 0):.2f} tok/s, "
          f"drafted {t.get('draft_n')} accepted {t.get('draft_n_accepted')}, exit {row.get('exit')} "
          f"{row.get('error') or ''} {row.get('aborted') or ''}", flush=True)
    return row


ap = argparse.ArgumentParser()
ap.add_argument("--arms", required=True)
ap.add_argument("--lean", type=float, default=0)
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--suffix", default="", help="appended to each arm's tag (repeats)")
ap.add_argument("--slots", type=int, default=SLOTS, help="expert slots a layer (LLMVP's drafter config has 56)")
a = ap.parse_args()
SUFFIX, SLOTS = a.suffix, a.slots
lean = int(a.lean) if a.lean == int(a.lean) else a.lean
rows = [run(x, lean, a.n) for x in a.arms.split(",")]
print("DONE", flush=True)
