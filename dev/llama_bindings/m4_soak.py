#!/usr/bin/env python3
"""M4 gate (c): a canary soak against a live LLMVP server (dev/llama_bindings/PLAN.md, design 5c). 2026-12-01.

Cycles of mixed load until --hours run out. Each cycle sends:
  - --streams concurrent stateless completions (rotating prompts);
  - a three-turn session (start, turns, end);
  - a flow pair (one static_prefix, flowCacheKey, two tails);
  - with --image, a vision request.
After each cycle it samples health (decode failures, unhealed ones, context refreshes, flow hits, the server's RSS)
and, with --pid on a CUDA machine, the server's VRAM (nvidia-smi by pid).

Output is one JSON line per cycle plus a summary: errors by kind, latency percentiles, and RSS / VRAM drift per hour
(least squares over the second half of the run, after warm-up). Gate: no request errors, no unhealed decode
failures, drift within --max-drift-mb-h.

Two ways to drive it:
  --url      a live server (launched by the operator's usual means)
  --config   LLMVP's backend IN PROCESS (as llmvp/onboarding/parity.py loads it), on --bundle (default: the machine's
             default bundle; ouro_llama only since 2026-12-11, when the fork and the --binding switch left LLMVP);
             nothing global is touched (no active_config pointer, no port), and RSS / VRAM are this process's own

    python dev/llama_bindings/m4_soak.py --config muse-glimmer-30b-cuda --hours 2 --out DIR
    python dev/llama_bindings/m4_soak.py --url http://127.0.0.1:8018/graphql --hours 2 --pid 12345 --out DIR
"""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PROMPTS = [
    "Explain in three sentences why basalt weathers faster than granite in a humid climate.",
    "List four minerals that fluoresce under shortwave UV and the activator element of each.",
    "A Raman band near 1086 cm-1 dominates a carbonate spectrum. Which mineral is most likely, and why?",
    "Write a short Python function that returns the median of a list without using statistics.",
    "Summarise the difference between LIBS and XRF for field identification of rocks, in two sentences.",
    "Name three iron oxides and say which one is magnetic.",
]
TURNS = ["Name three noble gases.", "Which of those has the lowest atomic number?",
         "Use that element's name in one figurative sentence."]
FLOW_HEAD = ("You are reviewing mineral identifications. Answer in one short paragraph. Name the mineral, give its "
             "formula, and state one diagnostic property a field geologist could check without instruments.\n\n")
FLOW_TAILS = ["Sample A: a brassy cubic crystal that streaks greenish black.",
              "Sample B: a soft white mineral that fizzes in cold dilute acid."]
HEALTH = ("query{health{status decodeFailures unhealedDecodeFailures contextRefreshes flowHits flowBuilds "
          "memProcessRssMb engineActiveStreams}}")


def gql(url: str, query: str, variables: dict | None = None, timeout: float = 600.0) -> dict:
    body = json.dumps({"query": query, "variables": variables or {}}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def timed(fn, *args):
    t = time.monotonic()
    try:
        res = fn(*args)
        err = None
        if isinstance(res, dict) and res.get("errors"):
            err = str(res["errors"][0].get("message"))[:200]
    except Exception as exc:  # noqa: BLE001 — every failure is data here
        res, err = None, f"{type(exc).__name__}: {exc}"[:200]
    return res, err, time.monotonic() - t


def completion(url, prompt, max_tokens, static_prefix=None, flow_key=None):
    req = {"prompt": prompt, "maxTokens": max_tokens, "temperature": 0.0}
    if static_prefix:
        req.update({"staticPrefix": static_prefix, "flowCacheKey": flow_key})
    q = ("query($r: CompletionRequest!){ completion(request:$r){ text generatedTokens cacheHit "
         "cachedPrefixTokens } }")
    return gql(url, q, {"r": req})


NOBLE_GASES = ("helium", "neon", "argon", "krypton", "xenon", "radon")


def lost_thread(texts):
    """An error in GraphQL's shape when the last turn's answer does not carry
    the element the second turn named: the session answered without its
    history (a context rebuild between two turns did that until 2026-12-12).
    Silent when either answer is empty (a turn that spent its tokens thinking)
    or the second names no gas: those say nothing about the history."""
    second, last = texts[1].lower(), texts[2].lower()
    named = [g for g in NOBLE_GASES if g in second]
    if not named or not last.strip() or any(g in last for g in named):
        return None
    return {"errors": [{"message": f"session lost its thread: turn 2 named {named[0]}, turn 3 said {texts[2][:120]!r}"}]}


def session(url, max_tokens):
    s = gql(url, "mutation{startSession(config:{ttlSeconds:900}){sessionId}}")
    if s.get("errors"):
        return s
    sid = s["data"]["startSession"]["sessionId"]
    try:
        texts = []
        for t in TURNS:
            r = gql(url, "query($sid:String!,$p:String!,$m:Int!){sessionCompletion(request:{sessionId:$sid,"
                         "prompt:$p,maxTokens:$m,temperature:0.0}){text}}", {"sid": sid, "p": t, "m": max_tokens})
            if r.get("errors"):
                return r
            texts.append(str(r["data"]["sessionCompletion"]["text"] or ""))
        return lost_thread(texts) or r
    finally:
        try:
            gql(url, "mutation($s:String!){endSession(sessionId:$s)}", {"s": sid})
        except Exception:  # noqa: BLE001
            pass


def vision(url, image: Path, max_tokens):
    uri = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    q = ("mutation($r: VisionCompletionRequest!){ visionCompletion(request:$r){ text generatedTokens } }")
    return gql(url, q, {"r": {"prompt": "List the column headers in this table.", "images": [{"url": uri}],
                               "maxTokens": max_tokens, "temperature": 0.0}})


class InProcess:
    """The GraphQL calls' in-process twins over LLMVP's own entry points (core.inference, SessionManager)."""

    def __init__(self, config: str, bundle: str | None):
        import asyncio
        import logging
        import os

        llmvp = Path(__file__).resolve().parents[2] / "llmvp"
        os.chdir(llmvp)
        sys.path.insert(0, str(llmvp))
        from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

        raw, _b, _o = _resolve_raw_config(Path(resolve_config_path(config)).resolve(), logging.getLogger("soak"))
        if bundle:
            raw["model"]["ouro_bundle"] = bundle
        raw["logging"] = {"enabled": False}
        set_config(Config(**raw))
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        from core.inference import _get_backend
        from core.session_manager import SessionManager
        from inference.backends.factory import this_process_is_a_gate

        this_process_is_a_gate()
        self.backend = self.call(_get_backend())
        self.mgr = SessionManager(self.backend)

    def call(self, coro, timeout: float = 900.0):
        import asyncio

        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def completion(self, prompt, max_tokens, static_prefix=None, flow_key=None):
        from core.inference import run_completion

        self.call(run_completion(prompt, max_tokens=max_tokens, temperature=0.0, static_prefix=static_prefix,
                                 flow_key=flow_key))
        return {}

    def session(self, max_tokens):
        info = self.call(self.mgr.start_session(ttl_seconds=900))
        try:
            for t in TURNS:
                self.call(self.mgr.session_turn_complete(info.session_id, t, max_tokens=max_tokens, temperature=0.0))
        finally:
            self.call(self.mgr.end_session(info.session_id))
        return {}

    def vision(self, image: Path, max_tokens):
        from core.inference import run_vision_completion

        uri = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}},
                                             {"type": "text", "text": "List the column headers in this table."}]}]
        self.call(run_vision_completion(msgs, max_tokens=max_tokens, temperature=0.0))
        return {}

    def health(self) -> dict:
        h = self.backend.get_health_status() or {}
        eng = h.get("batched_engine") or {}
        try:
            rss_now = int(Path("/proc/self/statm").read_text().split()[1]) * 4096 / 2**20
        except OSError:  # the Mac: the current RSS from ps (getrusage gives only the peak)
            import os

            out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True)
            rss_now = int(out.stdout.strip() or 0) / 1024
        return {"status": h.get("status"), "decodeFailures": eng.get("decode_failures"),
                "unhealedDecodeFailures": h.get("unhealed_decode_failures") or 0,
                "kvPressure": eng.get("kv_pressure_events"), "scrubs": eng.get("hybrid_scrubs"),
                "latchHeals": eng.get("latch_heals"), "memProcessRssMb": round(rss_now, 1)}


def vram_mb(pid: int) -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        vals = [float(line.split(",")[1]) for line in out.splitlines() if line.split(",")[0].strip() == str(pid)]
        return sum(vals) if vals else None
    except Exception:  # noqa: BLE001
        return None


def slope_per_hour(ts: list[float], ys: list[float]) -> float | None:
    pts = [(t, y) for t, y in zip(ts, ys) if y is not None]
    pts = pts[len(pts) // 2:]  # after warm-up
    if len(pts) < 4:
        return None
    mt = statistics.fmean(t for t, _ in pts)
    my = statistics.fmean(y for _, y in pts)
    den = sum((t - mt) ** 2 for t, _ in pts)
    return None if den == 0 else sum((t - mt) * (y - my) for t, y in pts) / den * 3600.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="")
    ap.add_argument("--config", default="", help="in process: LLMVP's backend on this config")
    ap.add_argument("--bundle", help="in process: the bundle (default: the machine's default bundle)")
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--streams", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--image", type=Path)
    ap.add_argument("--pid", type=int, default=0, help="the server's pid, for VRAM by nvidia-smi")
    ap.add_argument("--max-drift-mb-h", type=float, default=200.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out = a.out.expanduser().resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.image:  # in process the working directory moves to llmvp/
        a.image = a.image.expanduser().resolve()
    if bool(a.url) == bool(a.config):
        raise SystemExit("give --url (a live server) or --config (in process)")
    if a.config:
        import os

        ip = InProcess(a.config, a.bundle)
        a.pid = os.getpid()
        do_completion = lambda u, *r: ip.completion(*r)  # noqa: E731
        do_session = lambda u, *r: ip.session(*r)  # noqa: E731
        do_vision = lambda u, *r: ip.vision(*r)  # noqa: E731
        do_health = lambda: {"data": {"health": ip.health()}}  # noqa: E731
    else:
        do_completion, do_session, do_vision = completion, session, vision
        do_health = lambda: gql(a.url, HEALTH)  # noqa: E731
    log = open(a.out / "cycles.jsonl", "a")
    t0 = time.monotonic()
    end = t0 + a.hours * 3600.0
    errors: dict[str, int] = {}
    lat: dict[str, list[float]] = {}
    ts, rss, vram = [], [], []
    n = 0
    last_health: dict = {}
    while time.monotonic() < end:
        n += 1
        results: list = []

        def one(kind, fn, *args):
            res, err, dt = timed(fn, *args)
            results.append((kind, err, dt))

        threads = [threading.Thread(target=one, args=("stateless", do_completion, a.url,
                                                      PROMPTS[(n + i) % len(PROMPTS)], a.max_tokens))
                   for i in range(a.streams)]
        threads.append(threading.Thread(target=one, args=("session", do_session, a.url, a.max_tokens)))
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        for tail in FLOW_TAILS:
            one("flow", do_completion, a.url, tail, a.max_tokens, FLOW_HEAD, "m4_soak")
        if a.image:
            one("vision", do_vision, a.url, a.image, a.max_tokens)
        h, herr, _ = timed(do_health)
        health = (h or {}).get("data", {}).get("health", {}) if not herr else {"error": herr}
        last_health = health or last_health
        for kind, err, dt in results:
            lat.setdefault(kind, []).append(dt)
            if err:
                errors[kind] = errors.get(kind, 0) + 1
        t = time.monotonic() - t0
        ts.append(t)
        rss.append(health.get("memProcessRssMb"))
        vram.append(vram_mb(a.pid) if a.pid else None)
        rec = {"cycle": n, "t_s": round(t, 1), "errors": [(k, e) for k, e, _ in results if e],
               "lat_s": {k: round(max(d for kk, _, d in results if kk == k), 2) for k in {r[0] for r in results}},
               "health": health, "vram_mb": vram[-1]}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if n % 10 == 0:
            print(json.dumps({"cycle": n, "t_min": round(t / 60, 1), "errors": errors, "rss": rss[-1],
                              "vram": vram[-1]}), flush=True)
    summary = {
        "cycles": n, "hours": round((time.monotonic() - t0) / 3600.0, 2), "errors": errors,
        "requests": {k: len(v) for k, v in lat.items()},
        "latency_s": {k: {"p50": round(statistics.median(v), 2), "p95": round(sorted(v)[int(0.95 * (len(v) - 1))], 2)}
                      for k, v in lat.items()},
        "rss_drift_mb_h": slope_per_hour(ts, rss), "vram_drift_mb_h": slope_per_hour(ts, vram),
        "rss_first_last": [next((x for x in rss if x is not None), None), next((x for x in reversed(rss) if x), None)],
        "vram_first_last": [next((x for x in vram if x is not None), None),
                            next((x for x in reversed(vram) if x), None)],
        "health_last": last_health,
    }
    drift = [d for d in (summary["rss_drift_mb_h"], summary["vram_drift_mb_h"]) if d is not None]
    summary["passed"] = (not errors and not int(last_health.get("unhealedDecodeFailures") or 0)
                         and all(abs(d) <= a.max_drift_mb_h for d in drift))
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    sys.stdout.flush()
    if a.config:
        import os

        os._exit(0 if summary["passed"] else 1)  # skip native finalizers, as llmvp/onboarding/parity.py does
    sys.exit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
