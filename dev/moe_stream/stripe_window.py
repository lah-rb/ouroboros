#!/usr/bin/env python3
"""Step 11: MiMo-V2.6-Pro from the stripe, against one drive and against the two-drive split, in ONE GPU window.

Three places the same weights live:
  one     the original seven parts under ~/models (one drive; steps 3 - 9)
  split   the re-split set: every layer's ffn_down_exps on the boot drive, the rest under ~/models (step 10)
  stripe  the original seven parts copied to /mnt/stream, the md RAID0 (512 KiB chunks)
Step 11 (2026-11-28) ran with ~/models on the first 4 TB drive and a two-member stripe (the boot drive's partition 5
and the second 4 TB drive's partition 1). Since 17:57 that day ~/models is on the second 4 TB drive and the stripe
has a third member on the first one (step 12).

Every arm is step 10's best configuration (tensor split, 2 MiB chunked reads on 32 readers, upload overlap, pinned
staging, 16 slots, 8 I/O threads, -ub 1, 256 greedy tokens) and starts cold: measure_mimo.py --cold evicts every
set from the page cache first. Windows differ by about 5 %, so the arms are compared inside one window and each is
run twice, in the order A B C C B A.

    python -u dev/moe_stream/stripe_window.py                      # the registered window
    python -u dev/moe_stream/stripe_window.py --order stripe@readers=64,stripe@chunk=1024
    python dev/moe_stream/stripe_window.py --report results/stripe_window_<stamp>.json

An arm may carry settings after an @: chunk=<KiB>, readers=<n>, io=<n>, slots=<n>, n=<tokens>, sm=<layer|tensor>,
fadv=1 (no kernel read-ahead: patch_fadvise_random.py), direct=1 (--moe-stream-direct, the PR's O_DIRECT path),
dchunk=1 (O_DIRECT with the chunks, the overlap and the pinned staging: patch_direct_chunked.py),
pup=1 (a split slab uploaded to both GPUs at once: patch_parallel_upload.py),
ram=<GiB> (the loader's RAM cache of expert slabs: patch_ram_cache.py),
spin=<us> / uspin=<us> (the loader's threads / the upload helpers spin that long before sleeping: patch_spin_wait.py),
t=<n> (CPU threads), env.NAME=value (a further environment variable),
pf=<m> (read ahead of the routing, m guesses a layer: patch_prefetch.py), with pftop=<r> (from the lookahead's top r),
pfpool=<slots> (RAM slots for guesses not yet used) and pfread=<n> (their chunk reads in flight at most),
defer=1 (a load's copies to the cards launched and waited for once: patch_deferred_upload.py; with pup=0),
pack=1, 2 or 3 (the experts packed in format 1, 2 or 3, decoded on the cards: patch_packed.py, llmvp.py --pack-experts) and pverify=1 (every decoded slot
read back and compared with the model's file),
lean=<logits> (NOT EXACT: the router leans towards the experts already loaded: patch_route_lean.py),
lalean=<logits> (the read-ahead's and upload-ahead's guesses lean the same way; exact on its own: step 29),
ua=<n> (upload-ahead: n of the next layer's guessed experts loaded into its slots while the cards compute:
patch_upload_ahead.py; with pf) and uatop=<r> (from the lookahead's first r),
onecopy=1 / topk=1 (the routing and the lookahead's guesses fetched in one copy / the guesses by a one-warp top-k:
patch_hint_onecopy.py, patch_hint_topk.py), gcache=1 (the two-card backend keeps every split's subgraphs:
patch_meta_graph_cache.py), all three step 36, gslot=1 (one slot a layer for the upload-ahead's guess:
patch_guess_slot.py, step 37), ub=<n> (-ub; the prompt then runs in batches of n), skipw=1 (batches run in waves that
skip, not park: patch_skip_waves.py, step 39),
ctx=<tokens> (the context, 8192 when not set; its KV cache is 200 MiB a card at 8192: step 33),
build=<name> (the binaries of ~/build/moe_stream/llama.cpp/build-<name>, e.g. build=nccl),
uring=1 (chunk reads through io_uring, a ring per I/O thread: patch_uring.py) or uring=2 (one ring in place of the
reader pool, in queue order, readers=<n> in flight: patch_uring_fifo.py).
--free-cache drops what other work left in the page cache before every arm (measure_mimo.free_cache).
GPUs must be free.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import measure_mimo as M

HERE = Path(__file__).resolve().parent
PACK = Path("/mnt/stream/mimo-v2.6-pro-rl-pack")    # the packer's output (llmvp.py --pack-experts) for the stripe's copy, format 1 (pack=1);
# deleted 2026-11-29 as superseded: llmvp.py --pack-experts --format 1 --out <this> rebuilds it from the GGUF in about 7 minutes
PACK2 = Path("/mnt/stream/mimo-v2.6-pro-rl-pack2")  # ... format 2, chunks of 8 blocks (pack=2); deleted 2026-11-30 as
# superseded by format 3: llmvp.py --pack-experts --format 2 --out <this> rebuilds it from the GGUF in about 7 minutes
PACK3 = Path("/mnt/stream/mimo-v2.6-pro-rl-pack3")  # ... format 3, code tables by exponent, chunks bit by bit (pack=3)
ARMS = {"one": M.MODEL, "split": M.SPLIT, "stripe": M.STRIPE}
NAMES = {"one": "one drive", "split": "two drives, split by tensor", "stripe": "the stripe (RAID0)"}
ORDER = "one,split,stripe,stripe,split,one"
BEST = {"chunk": 2048, "readers": 32, "io": 8, "slots": 16, "n": 256, "sm": "tensor", "fadv": 0, "direct": 0, "dchunk": 0, "pup": 0, "ram": 0, "uring": 0, "spin": 0, "uspin": 0, "t": 0, "pf": 0, "pftop": 0, "pfpool": 0, "pfread": 0, "defer": 0, "build": "", "ua": 0, "uatop": 0, "lean": 0.0, "lalean": 0.0, "pack": 0, "pverify": 0, "ctx": 0, "onecopy": 0, "topk": 0, "gcache": 0, "gslot": 0, "ub": 1, "skipw": 0}
PROJECTED = 1.50  # tokens/s: step 10 projected about 1.6 for a true 50/50 split
FREE_MIB = 2000  # a card is free under this much memory in use (the desktop holds about 1 GB of card 0)
OCTOBER = HERE / "results" / "mimo_measure_20261014_214107" / "completion.log"  # step 10's control: the tensor-split text
MISSES = 119977  # every tensor-split run of this prompt at 16 slots and 256 tokens, since step 6


def spec(arm: str) -> tuple[str, dict]:
    """'stripe@readers=64@chunk=1024' -> ('stripe', the best configuration with those two changed)."""
    name, *sets = arm.split("@")
    if name not in ARMS:
        raise SystemExit(f"unknown arm {name!r}: one of {sorted(ARMS)}")
    cfg = dict(BEST, env={})
    for s in sets:
        k, _, v = s.partition("=")
        if k.startswith("env."):  # env.NAME=value: a further environment variable for the run
            cfg["env"][k[4:]] = v
            continue
        if k not in cfg:
            raise SystemExit(f"unknown setting {k!r} in {arm!r}: one of {sorted(cfg)}")
        cfg[k] = v if k in ("sm", "build") else float(v) if k in ("ram", "lean", "lalean") else int(v)
    return name, cfg


def gpus_free() -> list[int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout  # fmt: skip
    return [int(x) for x in out.split()]


def number(pattern: str, text: str | None) -> float | None:
    m = re.search(pattern, text or "")
    return float(m.group(1)) if m else None


def figures(s: dict) -> dict:
    """The numbers the table and the registered reads use, out of one run's summary."""
    ms = number(r"\(\s*([\d.]+) ms per token", s.get("eval"))
    return {
        "prompt": number(r"([\d.]+) tokens per second", s.get("prompt_eval")),
        "gen": round(1000 / ms, 3) if ms else None,  # the log's own tokens/s is rounded to two places
        "gen_ms": ms,
        "stall": number(r"\(([\d.]+) ms per remap call", s.get("stream_stall")),
        "misses": number(r"misses = (\d+)", s.get("stream_hits")),
        "read": number(r"read ([\d.]+) ms", s.get("stream_io")),
        "upload": number(r"upload ([\d.]+) ms", s.get("stream_io")),
        "total": number(r"total ([\d.]+) ms", s.get("stream_io")),
    }


def verdict(one: list[float], split: list[float], stripe: list[float]) -> tuple[str, float]:
    """The registered read S2, on generation tokens/s. The spread is the largest gap between an arm's two runs."""
    spread = max(max(x) - min(x) for x in (one, split, stripe))
    gain = statistics.mean(stripe) - statistics.mean(split)
    if statistics.mean(stripe) >= PROJECTED:
        return "AS PROJECTED", spread
    if gain > spread:
        return "IN PART", spread
    if gain >= -spread:
        return "LEVEL WITH THE SPLIT", spread
    return "BELOW THE SPLIT", spread


def report(runs: list[dict]) -> str:
    """The window's table and, when the three registered arms are there, the registered reads."""
    f = lambda x, n=2: "–" if x is None else f"{x:.{n}f}"  # noqa: E731
    first = M.answer(OCTOBER.read_text(errors="replace")) if OCTOBER.exists() else None
    roles = lambda m: {M.OLD_ROLES.get(k, k): v for k, v in (m or {}).items()}  # noqa: E731  (step 11's drive names)
    lines = ["| arm | prompt / gen tok/s | stall per layer-token | per load: read / upload / total | read from the first 4 TB / boot / second 4 TB (GB) | of the bytes asked, from the drives | mean while busy (GB/s) | drives busy at once | text and misses |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in runs:
        s, g = r["summary"], figures(r["summary"])
        d, b = roles(s.get("disk_read_gb")), roles(s.get("mean_mb_s_while_busy"))
        busy = f"3: {s['three_drives_busy_s']}, 2+: {s.get('two_drives_busy_s', 0)}" if "three_drives_busy_s" in s else f"2: {s.get('two_drives_busy_s', 0)}"
        text = "–" if first is None or s.get("answer") is None else ("October's" if s["answer"] == first else "TEXT DIFFERS")
        if g["misses"] is not None and g["misses"] != MISSES and r["config"].get("n", BEST["n"]) == BEST["n"]:
            text += f", MISSES {g['misses']:.0f}"
        share = s.get("process_disk_read_gb", 0) / s["process_rchar_gb"] * 100 if s.get("process_rchar_gb") else None
        lines.append(
            f"| {r['label']} | {f(g['prompt'])} / **{f(g['gen'])}** | {f(g['stall'])} ms | {f(g['read'])} / {f(g['upload'])} / {f(g['total'])} ms"
            f" | {' / '.join(f(d.get(k), 0) for k in M.SERIALS)} | {f(share, 0)} % | {' / '.join(f(b.get(k, 0) / 1e3) for k in M.SERIALS)}"
            f" | {busy} of {s.get('sampled_s', 0)} s | {text} |"
        )
    by = {a: [figures(r["summary"]) for r in runs if r["label"] == a and r["summary"].get("exit") == 0] for a in ARMS}
    if all(len(by[a]) >= 2 and all(x["gen"] for x in by[a]) for a in ARMS):
        gen = {a: [x["gen"] for x in by[a]] for a in ARMS}
        word, spread = verdict(gen["one"], gen["split"], gen["stripe"])
        mean = {a: statistics.mean(gen[a]) for a in ARMS}
        lines += ["", "| arm | gen tok/s, the two runs | mean | against one drive | stall, mean | read per load, mean |", "|---|---|---|---|---|---|"]
        for a in ARMS:
            lines.append(f"| {NAMES[a]} | {' · '.join(f(x, 3) for x in gen[a])} | **{f(mean[a], 3)}** | {(mean[a] / mean['one'] - 1) * 100:+.1f} %"
                         f" | {f(statistics.mean(x['stall'] for x in by[a]))} ms | {f(statistics.mean(x['read'] for x in by[a]))} ms |")  # fmt: skip
        lines += ["", f"S2: **{word}** (the stripe {f(mean['stripe'], 3)} tok/s against the split's {f(mean['split'], 3)}; the window's spread {f(spread, 3)}; projected {PROJECTED:.2f})."]
    return "\n".join(lines)


def run(arm: str, stamp: str, free_cache: bool = False) -> dict:
    name, cfg = spec(arm)
    cmd = [sys.executable, "-u", str(HERE / "measure_mimo.py"), "--model", str(ARMS[name]), "--slots", str(cfg["slots"]),
           "--io-threads", str(cfg["io"]), "--n-predict", str(cfg["n"]), "--sm", cfg["sm"], "--read-chunk-kb", str(cfg["chunk"]),
           "--read-threads", str(cfg["readers"]), "--overlap", "--pinned", "--cold", "--tag", re.sub(r"[^a-z0-9]+", "-", arm)]  # fmt: skip
    cmd += ["--fadv-random"] * bool(cfg["fadv"]) + ["--direct"] * bool(cfg["direct"]) + ["--direct-chunked"] * bool(cfg["dchunk"])
    cmd += ["--parallel-upload"] * bool(cfg["pup"])
    cmd += ["--ram-cache-gb", str(cfg["ram"])] * bool(cfg["ram"])
    cmd += ["--uring", str(cfg["uring"])] * bool(cfg["uring"])
    cmd += ["--spin-us", str(cfg["spin"])] * bool(cfg["spin"]) + ["--upload-spin-us", str(cfg["uspin"])] * bool(cfg["uspin"])
    cmd += ["--threads", str(cfg["t"])] * bool(cfg["t"])
    cmd += ["--packed", str({1: PACK, 2: PACK2, 3: PACK3}.get(cfg["pack"], PACK))] * bool(cfg["pack"]) + ["--packed-verify"] * bool(cfg["pverify"])
    cmd += ["--route-lean", str(cfg["lean"])] * bool(cfg["lean"]) + ["--lookahead-lean", str(cfg["lalean"])] * bool(cfg["lalean"])
    cmd += ["--upload-ahead", str(cfg["ua"])] * bool(cfg["ua"]) + ["--upload-ahead-top", str(cfg["uatop"])] * bool(cfg["uatop"])
    cmd += ["--defer-sync"] * bool(cfg["defer"]) + ["--build-dir", f"build-{cfg['build']}"] * bool(cfg["build"])
    cmd += ["--prefetch", str(cfg["pf"])] * bool(cfg["pf"]) + ["--prefetch-top", str(cfg["pftop"])] * bool(cfg["pftop"])
    cmd += ["--prefetch-pool", str(cfg["pfpool"])] * bool(cfg["pfpool"]) + ["--prefetch-readers", str(cfg["pfread"])] * bool(cfg["pfread"])
    for k, v in cfg["env"].items():
        cmd += ["--env", f"{k}={v}"]
    cmd += ["--ctx", str(cfg["ctx"])] * bool(cfg["ctx"])
    cmd += ["--ub", str(cfg["ub"])] * (cfg["ub"] != 1)
    # step 36: the routing and the guesses in one copy, the guesses by a one-warp top-k, the two-card graph cache
    for k, e in (("onecopy", "LLAMA_MOE_STREAM_HINT_ONECOPY"), ("topk", "LLAMA_MOE_STREAM_HINT_TOPK"), ("gcache", "GGML_META_GRAPH_CACHE"),
                 ("gslot", "LLAMA_MOE_STREAM_GUESS_SLOT"), ("skipw", "LLAMA_MOE_STREAM_SKIP_WAVES")):
        cmd += ["--env", f"{e}=1"] * bool(cfg[k])
    cmd += ["--free-cache"] * free_cache
    t0 = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    where = re.search(r"^wrote (.+)$", out, re.M)
    if not where:
        raise SystemExit(f"{arm}: measure_mimo.py wrote no summary\n{out[-2000:]}")
    summary = json.loads((Path(where.group(1)) / "summary.json").read_text())
    print(f"{time.strftime('%H:%M:%S')} {arm}: exit {summary['exit']}, {summary.get('eval')}, {round(time.time() - t0)} s", flush=True)
    return {"arm": name, "label": arm, "config": cfg, "dir": Path(where.group(1)).name, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default=ORDER, help="the arms, in the order run")
    ap.add_argument("--report", type=Path, help="print the table of a finished window and exit")
    ap.add_argument("--free-cache", action="store_true", help="drop other work's files from the page cache before every arm")
    a = ap.parse_args()
    if a.report:
        print(report(json.loads(a.report.read_text())["runs"]))
        return
    order = [x for x in a.order.split(",") if x]
    for arm in order:
        name, _ = spec(arm)
        if not ARMS[name].exists():
            raise SystemExit(f"{name}: {ARMS[name]} is not there")
    used = gpus_free()
    if any(x > FREE_MIB for x in used):
        raise SystemExit(f"the GPUs are not free: {used} MiB in use")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = HERE / "results" / f"stripe_window_{stamp}.json"
    runs = []
    for arm in order:
        runs.append(run(arm, stamp, a.free_cache))
        out.write_text(json.dumps({"order": order, "free_cache": a.free_cache, "runs": runs}, indent=1))
        if runs[-1]["summary"]["exit"] != 0:
            print(f"{arm} failed (exit {runs[-1]['summary']['exit']}): the window stops here", flush=True)
            break
    print(report(runs))
    print(f"wrote {out}\nWINDOW DONE", flush=True)


if __name__ == "__main__":
    main()
