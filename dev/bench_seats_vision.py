#!/usr/bin/env python3
"""How many seats, and how many vision streams, does muse want on the two linked 3090s? (operator, 2026-10-14)

WHY. Since the pool fix (96c924a) the KV pool (327,680 cells) is no longer the limit; the 8 seats are. Twelve
local lanes queue for them ("All inference instances are busy"). More seats only help if the batched engine
still gains AGGREGATE decode speed at that concurrency, so this measures the curve. The vision stream ramp
(4 -> 5 -> 6 streams, owed since 2026-10-06 for when the operator is on site) is measured on the same server:
only the single-3090 ceiling was ever measured, and a vision step can push GPU memory to the edge.

THE SERVER runs a bench config (llmvp/configs/muse-glimmer-30b-cuda-bench.yaml: 16 seats, 8 vision streams),
so concurrency is set CLIENT-SIDE and every level below the caps is reachable on one boot.

WORKLOADS (production-shaped):
  text   real accepted-paper excerpts (~1.5k tokens) with an extraction instruction, 512 generated tokens,
         temperature 0.4 -- decode-bound, as the lanes' long turns are.
  vision real tables from the corpus: the page rendered at the triage lane's 130 dpi and TRIAGE_PROMPT with the
         table's OCR HTML, reasoning "medium" -- byte for byte the table-triage lane's request.
  mixed  vision streams + 8 text streams together, as production runs them.

MEASURES per level: aggregate generated tokens / wall second, per-stream decode tok/s (server decode_ms),
prefill ms, the time to the last answer, tables per hour, errors, and peak VRAM per card (nvidia-smi every 2 s).

    .venv/bin/python dev/bench_seats_vision.py prepare
    .venv/bin/python dev/bench_seats_vision.py text   [--levels 1,2,4,6,8,10,12,14,16] [--rounds 2]
    .venv/bin/python dev/bench_seats_vision.py vision [--levels 1,2,4,5,6,8]
    .venv/bin/python dev/bench_seats_vision.py mixed  [--levels 4,5,6]
    .venv/bin/python dev/bench_seats_vision.py report
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
OUT = os.path.expanduser(os.environ.get("SEAT_BENCH_OUT", "~/tmp/seat_bench"))
WS = os.path.expanduser("~/corpora/ouroboros-spectra")
URL = os.environ.get("LLMVP_URL", "http://localhost:8008/graphql")

TEXT_Q = """query($p: String!, $n: Int!) { completion(request: {prompt: $p, maxTokens: $n, temperature: 0.4}) {
  generatedTokens tokensGenerated promptTokens prefillMs decodeMs truncated } }"""
# a MUTATION, as the agent sends it (agent/effects/inference.py VISION_MUTATION); image paths must sit under the
# server's vision_image_roots (~/corpora, ~/ouroboros-runs), hence PAGES below
VISION_Q = """mutation($r: VisionCompletionRequest!) { visionCompletion(request: $r) {
  generatedTokens promptTokens decodeMs text } }"""
PAGES = os.path.expanduser("~/corpora/_bench_pages/seat_bench")
INSTRUCTION = (
    "List every measured result in this excerpt: the quantity, its value with units, and the sample or "
    "material it belongs to, one per line, then a two-sentence summary of what the measurements show.\n\n"
)


# ── prepare ────────────────────────────────────────────────────────────


def prepare(n_text: int = 48, n_vision: int = 48) -> None:
    from agent.actions import table_triage_actions as TA
    from agent import table_triage as tt

    os.makedirs(PAGES, exist_ok=True)
    rng = random.Random(20261014)
    mds = sorted(glob.glob(os.path.join(WS, "databank/markdown/*.md")))
    mds = [m for m in mds if "/_" not in m and not m.endswith(".en.md")]
    rng.shuffle(mds)
    text, vision = [], []
    for m in mds:
        if len(text) >= n_text and len(vision) >= n_vision:
            break
        md = open(m, errors="ignore").read()
        key = os.path.basename(m)[:-3]
        if len(text) < n_text and len(md) > 12000 and md.isascii():
            s = len(md) // 3
            text.append({"key": key, "prompt": INSTRUCTION + md[s : s + 5200]})
        if len(vision) < n_vision:
            pdf = os.path.join(WS, "pdfs", f"{key}.pdf")
            if not os.path.exists(pdf):
                continue
            for t in TA.doc_tables(md)[:2]:
                if t["page"] < 1 or len(t["html"]) > 6000:
                    continue
                png = os.path.join(
                    PAGES, f"{key[:80].replace('/', '_')}_p{t['page']}.png"
                )
                if not (os.path.exists(png) or TA._render_page(pdf, t["page"], png)):
                    continue
                vision.append({"key": key, "page": t["page"], "image": png,
                               "prompt": tt.TRIAGE_PROMPT.format(table=tt.slim(t["html"]))})  # fmt: skip
                break
    for name, rows in (("text", text), ("vision", vision)):
        with open(os.path.join(OUT, f"prompts_{name}.jsonl"), "w") as fh:
            fh.write("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"prepared {len(text)} text prompts, {len(vision)} table pages under {OUT}")


# ── measuring ──────────────────────────────────────────────────────────


class VramSampler:
    def __init__(self):
        self.peak = [0, 0]
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout.split()  # fmt: skip
                self.peak = [max(a, int(b)) for a, b in zip(self.peak, out)]
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(2)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=15)


async def _post(
    client, query: str, variables: dict, timeout: float
) -> tuple[dict, float, str]:
    t0 = time.monotonic()
    try:
        r = await client.post(
            URL, json={"query": query, "variables": variables}, timeout=timeout
        )
        body = r.json()
        err = "; ".join(e.get("message", "") for e in body.get("errors") or [])[:300]
        data = next(iter((body.get("data") or {}).values()), None) or {}
        return data, time.monotonic() - t0, err
    except Exception as e:  # noqa: BLE001 -- a failure is a measurement
        return {}, time.monotonic() - t0, f"{type(e).__name__}: {e}"[:300]


async def _level(kind: str, n: int, items: list, offset: int, max_tokens: int, n_text_extra: int = 0,text_items: list | None = None) -> dict:  # fmt: skip
    import httpx

    async with httpx.AsyncClient(timeout=None) as client:
        jobs = []
        for i in range(n):
            it = items[(offset + i) % len(items)]
            if kind == "text":
                jobs.append(
                    (
                        "text",
                        _post(
                            client, TEXT_Q, {"p": it["prompt"], "n": max_tokens}, 1800
                        ),
                    )
                )
            else:
                req = {"prompt": it["prompt"], "images": [{"path": it["image"]}], "maxTokens": max_tokens,
                       "reasoning": "medium"}  # fmt: skip
                jobs.append(("vision", _post(client, VISION_Q, {"r": req}, 3600)))
        for i in range(n_text_extra):
            it = text_items[(offset + i) % len(text_items)]
            jobs.append(
                ("text", _post(client, TEXT_Q, {"p": it["prompt"], "n": 512}, 1800))
            )
        t0 = time.monotonic()
        with VramSampler() as vram:
            res = await asyncio.gather(*(j for _, j in jobs))
        wall = time.monotonic() - t0
    rows = [{"kind": k, "wall_s": round(w, 2), "error": e, "gen": int(d.get("generatedTokens") or d.get("tokensGenerated") or 0),
             "prompt": int(d.get("promptTokens") or 0), "prefill_ms": float(d.get("prefillMs") or 0),
             "decode_ms": float(d.get("decodeMs") or 0)} for (k, _), (d, w, e) in zip(jobs, res)]  # fmt: skip
    return {"kind": kind, "n": n, "text_extra": n_text_extra, "wall_s": round(wall, 2), "vram_peak_mib": vram.peak,
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": rows}  # fmt: skip


def _load(name: str) -> list:
    return [
        json.loads(x)
        for x in open(os.path.join(OUT, f"prompts_{name}.jsonl"))
        if x.strip()
    ]


def run(kind: str, levels: list[int], rounds: int, max_tokens: int) -> None:
    text = _load("text")
    vision = _load("vision") if kind in ("vision", "mixed") else []
    path = os.path.join(OUT, f"results_{kind}.jsonl")
    offset = 0
    for n in levels:
        for r in range(rounds):
            if kind == "text":
                res = asyncio.run(_level("text", n, text, offset, max_tokens))
            elif kind == "vision":
                res = asyncio.run(_level("vision", n, vision, offset, max_tokens))
            else:
                res = asyncio.run(
                    _level(
                        "vision",
                        n,
                        vision,
                        offset,
                        max_tokens,
                        n_text_extra=8,
                        text_items=text,
                    )
                )
            offset += n
            with open(path, "a") as fh:
                fh.write(json.dumps({**res, "round": r}) + "\n")
            s = summarize(res)
            print(f"{kind} n={n} r={r}: {s}", flush=True)


async def _pool_level(n_vision: int, jobs: int, vision: list, offset: int, max_tokens: int, text_workers: int,text: list) -> dict:  # fmt: skip
    """THROUGHPUT, as lanes see it: `jobs` tables drained by `n_vision` concurrent workers (each takes the next
    table when its last returns), with `text_workers` text streams looping beside them until the tables are done
    (production runs both). Wall = until the last table."""
    import httpx

    queue = asyncio.Queue()
    for i in range(jobs):
        queue.put_nowait(vision[(offset + i) % len(vision)])
    rows: list = []
    done = asyncio.Event()

    async def vworker(client):
        while not queue.empty():
            it = queue.get_nowait()
            req = {"prompt": it["prompt"], "images": [{"path": it["image"]}], "maxTokens": max_tokens,
                   "reasoning": "medium"}  # fmt: skip
            d, w, e = await _post(client, VISION_Q, {"r": req}, 3600)
            rows.append({"kind": "vision", "wall_s": round(w, 2), "error": e, "gen": int(d.get("generatedTokens") or 0),
                         "prompt": int(d.get("promptTokens") or 0), "prefill_ms": 0.0,
                         "decode_ms": float(d.get("decodeMs") or 0)})  # fmt: skip

    async def tworker(client, k):
        i = k
        while not done.is_set():
            it = text[(offset + i) % len(text)]
            i += text_workers
            d, w, e = await _post(client, TEXT_Q, {"p": it["prompt"], "n": 512}, 1800)
            if not done.is_set():  # a turn that outlives the tables is not counted
                rows.append({"kind": "text", "wall_s": round(w, 2), "error": e,
                             "gen": int(d.get("generatedTokens") or d.get("tokensGenerated") or 0),
                             "prompt": int(d.get("promptTokens") or 0), "prefill_ms": float(d.get("prefillMs") or 0),
                             "decode_ms": float(d.get("decodeMs") or 0)})  # fmt: skip

    async with httpx.AsyncClient(timeout=None) as client:
        t0 = time.monotonic()
        with VramSampler() as vram:
            texts = [
                asyncio.create_task(tworker(client, k)) for k in range(text_workers)
            ]
            await asyncio.gather(*(vworker(client) for _ in range(n_vision)))
            wall = time.monotonic() - t0
            done.set()
            await asyncio.gather(*texts)
    return {"kind": "pool", "mode": "pool", "n": n_vision, "jobs": jobs, "text_extra": text_workers,
            "wall_s": round(wall, 2), "vram_peak_mib": vram.peak,
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows": rows}  # fmt: skip


def run_pool(kind: str, levels: list[int], jobs: int, max_tokens: int) -> None:
    text, vision = _load("text"), _load("vision")
    path = os.path.join(OUT, f"results_{kind}.jsonl")
    for n in levels:
        res = asyncio.run(
            _pool_level(
                n, jobs, vision, 0, max_tokens, 8 if kind == "mpool" else 0, text
            )
        )
        with open(path, "a") as fh:
            fh.write(json.dumps(res) + "\n")
        print(f"{kind} n={n}: {summarize(res)}", flush=True)


def summarize(res: dict) -> str:
    rows = res["rows"]
    errs = sum(1 for x in rows if x["error"])
    out = []
    for kind in ("text", "vision"):
        rs = [x for x in rows if x["kind"] == kind and not x["error"]]
        if not rs:
            continue
        gen = sum(x["gen"] for x in rs)
        per = [
            x["gen"] / (x["decode_ms"] / 1000)
            for x in rs
            if x["decode_ms"] > 0 and x["gen"] > 0
        ]
        last = max(x["wall_s"] for x in rs)
        part = f"{kind}: {len(rs)} done, {gen / res['wall_s']:.1f} agg tok/s"
        if per:
            part += f", per-stream {statistics.median(per):.1f} tok/s"
        if kind == "vision":
            span = (
                res["wall_s"] if res.get("mode") == "pool" else last
            )  # a pool's tables share one wall
            part += f", {3600 * len(rs) / span:.0f} tables/h, median {statistics.median(x['wall_s'] for x in rs):.0f}s"
        else:
            part += f", prefill {statistics.median(x['prefill_ms'] for x in rs):.0f} ms"
        out.append(part)
    return (
        " | ".join(out)
        + f" | errors {errs} | wall {res['wall_s']:.0f}s | peak VRAM {res['vram_peak_mib']} MiB"
    )


def report() -> None:
    for kind in ("text", "vision", "mixed", "vpool", "mpool"):
        p = os.path.join(OUT, f"results_{kind}.jsonl")
        if not os.path.exists(p):
            continue
        print(f"== {kind}")
        for line in open(p):
            r = json.loads(line)
            print(f"  n={r['n']:2d} r={r.get('round', 0)}  {summarize(r)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    for k, lv, mt in (
        ("text", "1,2,4,6,8,10,12,14,16", 512),
        ("vision", "1,2,4,5,6,8", 4096),
        ("mixed", "4,5,6", 4096),
    ):
        p = sub.add_parser(k)
        p.add_argument("--levels", default=lv)
        p.add_argument("--rounds", type=int, default=2 if k == "text" else 1)
        p.add_argument("--max-tokens", type=int, default=mt)
    for k, lv in (("vpool", "2,4,5,6,8"), ("mpool", "4,5,6")):
        p = sub.add_parser(k)
        p.add_argument("--levels", default=lv)
        p.add_argument("--jobs", type=int, default=24)
        p.add_argument("--max-tokens", type=int, default=4096)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "report":
        report()
    elif a.cmd in ("vpool", "mpool"):
        run_pool(a.cmd, [int(x) for x in a.levels.split(",")], a.jobs, a.max_tokens)
    else:
        run(a.cmd, [int(x) for x in a.levels.split(",")], a.rounds, a.max_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
