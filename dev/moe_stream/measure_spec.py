#!/usr/bin/env python3
"""Speculative decoding on the streamed MiMo-V2.6-Pro: does a drafter speed it up or slow it down? (2026-11-28, step 14)

Speculation lives in llama-server, so this harness is server-based (measure_mimo.py drives llama-completion): one
llama-server per arm with step 13's best streaming configuration (three-member stripe, O_DIRECT chunked at 128 KiB,
overlap, pinned, both cards at once, a 96 GiB RAM cache), the same single chat turn as every other run here, greedy,
256 new tokens, then SIGTERM so the loader prints its stream statistics. Each arm starts cold: O_DIRECT reads, and
the RAM cache is empty at every start.

What the streamed target allows: a micro-batch runs in one pass when its tokens cannot need more distinct experts
than the cache has slots (n_tokens * 8 <= slots); above that it needs waves, and waves need 24 slots, which do not
fit. So with 16 or 17 slots the target can verify TWO tokens in a pass (-ub 2), and a longer draft is verified two
tokens at a time, one pass after another.

    python -u dev/moe_stream/measure_spec.py --arms base,ub2,dflash1            # see ARMS
    python dev/moe_stream/measure_spec.py --report results/spec_window_<stamp>.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import measure_mimo as M

HERE = Path(__file__).resolve().parent
PORT = 8093
DFLASH = M.MODEL.parent / "dflash-MiMo-V2.6-Pro-RL-Q8_0.gguf"
MTP = M.MODEL.parent / "mtp-MiMo-V2.6-Pro-RL-Q4_0.gguf"
# an independent drafter (step 15): Qwen3-0.6B shares MiMo's tokenizer below id 151,669, where MiMo's own special tokens
# begin. Qwen3.5-0.8B, the model first asked for, does not: its vocabulary is another one (248,320 tokens, ids apart from 280 on)
QWEN3 = Path.home() / "models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf"
SHARED_N = "151669"
ENV = {  # step 13's best streaming configuration
    "LLAMA_MOE_STREAM_READ_CHUNK_KB": "128", "LLAMA_MOE_STREAM_READ_THREADS": "32", "LLAMA_MOE_STREAM_OVERLAP": "1",
    "LLAMA_MOE_STREAM_PINNED": "1", "LLAMA_MOE_STREAM_DIRECT_CHUNKED": "1", "GGML_META_PARALLEL_SET": "1",
    "LLAMA_MOE_STREAM_RAM_CACHE_GB": "96", "LLAMA_MOE_STREAM_STATS_AT_EXIT": "1",
}  # fmt: skip
# an arm: slots, -ub, and the speculation arguments (empty = none)
ARMS = {
    "base": {"slots": 17, "ub": 1, "spec": []},  # step 13's best, through the server
    "base16": {"slots": 16, "ub": 1, "spec": []},
    "ub2": {"slots": 16, "ub": 2, "spec": []},  # two tokens may share a pass; nothing drafts, so none do
}


def dflash(n_max: int, ngl: int = 0, slots: int = 16, ub: int = 2, extra: tuple = ()) -> dict:
    # --spec-draft-n-ubatch: the drafter attends non-causally over its whole block (the anchor and the masks), so its own
    # micro-batch must hold the block; left at the target's -ub it aborts as soon as it drafts more than -ub - 1 tokens
    return {"slots": slots, "ub": ub, "spec": ["--spec-type", "draft-dflash", "-md", str(DFLASH), "--spec-draft-n-max", str(n_max),
                                               "--spec-draft-ngl", str(ngl), "--spec-draft-n-ubatch", "8", *extra]}  # fmt: skip


def simple(n_max: int, slots: int = 16, ub: int = 2, device: str = "CUDA1", extra: tuple = ()) -> dict:
    """A small language model of its own as the drafter (draft-simple), all of it on the cards."""
    return {"slots": slots, "ub": ub, "env": {"LLAMA_SPEC_VOCAB_SHARED_N": SHARED_N},
            "spec": ["--spec-type", "draft-simple", "-md", str(QWEN3), "--spec-draft-n-max", str(n_max), "--spec-draft-ngl", "99",
                     "--spec-draft-device", device, *extra]}  # fmt: skip


for n in (1, 3, 7):
    ARMS[f"simple{n}"] = simple(n)  # on the second card, which has the room (the desktop holds 1 GB of the first)
    ARMS[f"simple{n}split"] = simple(n, device="CUDA0,CUDA1")  # across both cards
    ARMS[f"simple{n}ub1"] = simple(n, ub=1)
    for p in (80, 90, 95):
        ARMS[f"simple{n}p{p}"] = simple(n, extra=("--spec-draft-p-min", f"0.{p}"))  # drafts only what it is that sure of

# step 37: 17 slots, the drafter on the CPU (two tokens a pass still fit: 2 x 8 <= 17); with --env for the streaming settings
ARMS["base17"] = {"slots": 17, "ub": 1, "spec": []}
ARMS["ub2_17"] = {"slots": 17, "ub": 2, "spec": []}
for n in (1, 3):
    ARMS[f"dflash{n}_17"] = dflash(n, slots=17)
# step 41: with waves that skip (patch_skip_waves.py, LLAMA_MOE_STREAM_SKIP_WAVES=1 in --env) a draft is verified in
#   one pass of up to 8 tokens; -ub must hold the draft and its anchor
for n in (3, 7):
    ARMS[f"dflash{n}_w17"] = dflash(n, slots=17, ub=n + 1)
ARMS["base17_ub8"] = {"slots": 17, "ub": 8, "spec": []}

for n in (1, 2, 3, 5, 7):  # the drafter's block is 8: its anchor and up to seven drafted tokens
    ARMS[f"dflash{n}"] = dflash(n)  # the drafter on the CPU: its 4.9 GB do not fit beside 16 slots (3.0 GB of VRAM free)
    ARMS[f"dflash{n}gpu"] = dflash(n, ngl=99)
    ARMS[f"dflash{n}g3"] = dflash(n, ngl=3, extra=("--spec-draft-device", "CUDA1"))  # three of its five blocks on the second card: 2.2 GB, does not fit
    ARMS[f"dflash{n}g2"] = dflash(n, ngl=2, extra=("--spec-draft-device", "CUDA1"))  # two blocks there
    ARMS[f"dflash{n}ub1"] = dflash(n, slots=16, ub=1)  # verified one token a pass


EXTRA_ENV: dict = {}  # --env, for every arm


def post(path: str, body: dict, timeout: int = 3600) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def up(proc: subprocess.Popen, seconds: int = 600) -> bool:
    t0 = time.time()
    while time.time() - t0 < seconds:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return True
        except Exception:  # noqa: BLE001 -- not up yet
            pass
        time.sleep(1)
    return False


def run(name: str, n_predict: int, extra: list[str]) -> dict:
    arm = ARMS[name]
    out = HERE / "results" / f"mimo_spec_{time.strftime('%Y%m%d_%H%M%S')}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(M.BIN / "llama-server"), "-m", str(M.STRIPE), "-ngl", "99", "-sm", "tensor", "-ts", "1,1", "-c", "8192", "-fa", "on",
           "-ub", str(arm["ub"]), "-b", "512", "--moe-stream-cache", f"{arm['slots']}s", "--moe-stream-io-threads", "8", "--moe-stream-direct",
           "--jinja", "--port", str(PORT), "-np", "1", "--no-webui", "-lv", "4", *arm["spec"], *extra]  # fmt: skip
    for first in {p for p in (M.MODEL, M.SPLIT, M.STRIPE) if p.exists()}:
        M.evict(first)
    row: dict = {"arm": name, "slots": arm["slots"], "ub": arm["ub"], "spec": arm["spec"], "n_predict": n_predict, "dir": out.name,
                 "env": dict(EXTRA_ENV)}
    t0 = time.time()
    with open(out / "server.log", "w") as fh:
        # The stack: with a drafter attached, the two-card (Meta) backend derives a tensor's split by recursing through
        # its sources when the target's graph is rebuilt, about 40 KB a level, and overflows the usual 8 MB.
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                                preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY)),
                                env=dict(os.environ, LD_LIBRARY_PATH=str(M.BIN), **ENV, **EXTRA_ENV, **arm.get("env", {})))  # fmt: skip
    try:
        if not up(proc):
            row["error"] = f"the server did not come up (exit {proc.poll()})"
        else:
            row["load_s"] = round(time.time() - t0, 1)
            body = {"messages": [{"role": "user", "content": M.PROMPT}], "max_tokens": n_predict, "temperature": 0, "top_k": 1, "seed": 1,
                    "cache_prompt": False, "stream": False}  # fmt: skip
            t1 = time.time()
            r = post("/v1/chat/completions", body)
            row["wall_s"] = round(time.time() - t1, 1)
            msg = r["choices"][0]["message"]
            row["text"] = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
            row["timings"] = r.get("timings", {})
            row["usage"] = r.get("usage", {})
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
    row.update(stream_hits=grab(r"moe stream: (remap calls[^\n]*)"), stream_stall=grab(r"moe stream: (load stall[^\n]*)"),
               stream_io=grab(r"moe stream: (io per load[^\n]*)"), stream_ram=grab(r"moe stream: (ram cache[^\n]*)"),
               aborted=grab(r"(GGML_ABORT[^\n]*|GGML_ASSERT[^\n]*|terminate called[^\n]*)"),
               spec_stats=(lambda m: re.sub(r"\s+", " ", m[-1]) if m else None)(re.findall(r"statistics\s+draft-[a-z0-9]+:[^\n]*", log)))  # fmt: skip
    (out / "summary.json").write_text(json.dumps(row, indent=1))
    t = row.get("timings", {})
    print(f"{time.strftime('%H:%M:%S')} {name}: {t.get('predicted_n')} tokens at {t.get('predicted_per_second', 0):.3f} tok/s, "
          f"drafted {t.get('draft_n')} accepted {t.get('draft_n_accepted')}, exit {row.get('exit')} {row.get('error') or ''}", flush=True)  # fmt: skip
    return row


def report(rows: list[dict]) -> str:
    base = next((r for r in rows if r["arm"] in ("base16", "ub2", "base") and r.get("text")), None)
    lines = ["| arm | slots | -ub | gen tok/s | ms a token | drafted | accepted | of drafted | stall a remap call | remap calls | misses | text against the first base |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        t = r.get("timings", {})
        if not t:
            lines.append(f"| {r['arm']} | {r['slots']} | {r['ub']} | FAILED: {r.get('error') or r.get('aborted')} | | | | | | | | |")
            continue
        dn, da = t.get("draft_n"), t.get("draft_n_accepted")
        stall = re.search(r"\(([\d.]+) ms per remap call", r.get("stream_stall") or "")
        calls = re.search(r"remap calls = (\d+)", r.get("stream_hits") or "")
        miss = re.search(r"misses = (\d+)", r.get("stream_hits") or "")
        same = "–"
        if base and r.get("text") is not None:
            a, b = r["text"], base["text"]
            k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            same = "same" if a == b else f"same for {k} of {len(b)} chars"
        lines.append(
            f"| {r['arm']} | {r['slots']} | {r['ub']} | **{t['predicted_per_second']:.3f}** | {t['predicted_per_token_ms']:.1f} | {dn if dn is not None else '–'} | {da if da is not None else '–'}"
            f" | {(f'{100 * da / dn:.0f} %' if dn else '–')} | {stall.group(1) + ' ms' if stall else '–'} | {calls.group(1) if calls else '–'} | {miss.group(1) if miss else '–'} | {same} |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="base,ub2,dflash1")
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="a further environment variable for every arm, e.g. the lean or the packing (step 37)")
    ap.add_argument("extra", nargs="*", help="further llama-server arguments for every arm (after --)")
    a = ap.parse_args()
    EXTRA_ENV.update(dict(kv.split("=", 1) for kv in a.env))
    if a.report:
        print(report(json.loads(a.report.read_text())["runs"]))
        return
    arms = [x for x in a.arms.split(",") if x]
    for x in arms:
        if x not in ARMS:
            raise SystemExit(f"unknown arm {x!r}: one of {sorted(ARMS)}")
    used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
    if any(int(u) > 2000 for u in used):
        raise SystemExit(f"the GPUs are not free: {used} MiB in use")
    out = HERE / "results" / f"spec_window_{time.strftime('%Y%m%d_%H%M%S')}.json"
    rows = []
    for x in arms:
        rows.append(run(x, a.n_predict, a.extra))
        out.write_text(json.dumps({"arms": arms, "env": EXTRA_ENV, "runs": rows}, indent=1))
    print(report(rows))
    print(f"wrote {out}\nWINDOW DONE", flush=True)


if __name__ == "__main__":
    main()
