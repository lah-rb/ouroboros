#!/usr/bin/env python3
"""MiMo-V2.6-Pro on the Mac through LLMVP's own DFlash path: does the drafter change its speed? (2026-12-09)

spec_mac.py asked it of llama.cpp's server loop. This asks it of LLMVP: one fresh process per arm with LLMVP's real
backend (the persona head pinned, the batched engine, the config's streaming environment), the config overridden
for the lean, the slots and the drafter, then the same three turns, greedy, a fixed number of tokens each.

The speed is WRITING speed: the tokens after the first, over the time from the first token to the end, both from
LLMVP's own tracker lines ("First token arrived after", "Generation complete"). decode_ms on this path includes
the prompt read (20 to 30 s of a turn here), so tokens / decode_ms is not it.

    cd <repo>/llmvp && .venv/bin/python ../dev/moe_stream/mac_port/llmvp_spec.py --lean 1 --draft 3 --slots 56 \\
        --out ~/tmp/x.json
    --draft 0 = the config without a drafter (the baseline of the pair)
"""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

DRAFTER = Path.home() / "models/moe_stream/mimo-v2.6-pro-rl/dflash-MiMo-V2.6-Pro-RL-Q8_0.gguf"
PROMPTS = [
    "You are a mineralogist. A Raman spectrum of an unknown white mineral shows strong bands at 1086, 712, "
    "282 and 155 cm-1, and the sample effervesces in dilute HCl. Identify the mineral, explain which band "
    "belongs to which vibrational mode, and say how you would distinguish it from aragonite.",
    "A Python function must merge two sorted lists of integers into one sorted list without using sorted() or "
    "list.sort(). Write it, explain its time and space complexity, and describe two edge cases a test should cover.",
    "A river is 120 m wide and flows east at 1.5 m/s. A swimmer who swims at 2.5 m/s in still water wants to land "
    "directly north of the starting point. Work out the heading, the crossing time, and how far downstream the "
    "swimmer would land by heading due north instead.",
]
FIRST = re.compile(r"First token arrived after ([\d.]+)s eval")
DONE = re.compile(r"Generation complete: .*generated=(\d+) tok, eval=([\d.]+)s, gen=([\d.]+)s, total=([\d.]+)s")
ENGINE_KEYS = ("recurrent_state", "swa_window", "rollback_ring", "draft_cut_refusals", "draft_stand_downs",
               "draft_split_steps", "kv_pressure_events", "hybrid_scrubs")


class TrackerLines(logging.Handler):
    """The tracker's two lines of the turn in flight, as numbers."""

    def __init__(self):
        super().__init__(logging.INFO)
        self.first = self.total = self.generated = None

    def emit(self, record):
        msg = record.getMessage()
        m = FIRST.search(msg)
        if m:
            self.first = float(m[1])
        m = DONE.search(msg)
        if m:
            self.generated, self.total = int(m[1]), float(m[4])

    def take(self):
        got = (self.first, self.total, self.generated)
        self.first = self.total = self.generated = None
        return got


class StepProfile:
    """Where a writing step's time goes (--profile): the engine's step, the target's decode, the drafter's read of
    the target's rows (process: features out, an inject decode) and its draft. Decodes of more than 8 rows are
    the prompt being read and are kept apart."""

    def __init__(self, eng):
        self.t = {}
        self.bucket = "write"
        ctx, spec = eng._llama._ctx, eng._spec
        self._wrap(ctx, "decode", "decode", rows=True)
        if spec is not None:
            self._wrap(spec, "process", "process")
            self._wrap(spec, "draft", "draft", force="write")
        self._wrap(eng, "_step", "step")

    def _wrap(self, obj, name, key, rows=False, force=None):
        orig = getattr(obj, name)

        def timed(*a, **kw):
            if rows:
                self.bucket = "write" if int(a[0].n_tokens()) <= 8 else "read"
            t0 = time.perf_counter()
            try:
                return orig(*a, **kw)
            finally:
                got = self.t.setdefault((force or self.bucket, key), [0, 0.0])
                got[0] += 1
                got[1] += time.perf_counter() - t0

        setattr(obj, name, timed)

    def take(self):
        out = {f"{b}.{k}": {"calls": n, "ms": round(1000 * sec / n, 1), "s": round(sec, 2)}
               for (b, k), (n, sec) in sorted(self.t.items()) if n}
        self.t = {}
        return out


def find(o, key):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                return v
            r = find(v, key)
            if r is not None:
                return r
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="mimo-v2.6-pro-mac")
    ap.add_argument("--lean", type=float, default=None, help="moe_stream_lean (default: none, exact)")
    ap.add_argument("--draft", type=int, default=0, help="speculative_n_max; 0 = no drafter")
    ap.add_argument("--slots", type=int, default=None, help="moe_stream_slots (a drafter needs room: 56)")
    ap.add_argument("--bundle", default=None, help="ouro_bundle (another streaming tree's bundle, same config)")
    ap.add_argument("--n", type=int, default=256, help="tokens a turn")
    ap.add_argument("--turns", type=int, default=len(PROMPTS), help="how many of the turns to run")
    ap.add_argument("--effort", type=int, default=100)
    ap.add_argument("--profile", action="store_true", help="time the engine's step and its parts (StepProfile)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    from core.config import Config, _resolve_raw_config, resolve_config_path, set_config

    raw, _b, _o = _resolve_raw_config(
        Path(resolve_config_path(a.config)).resolve(), logging.getLogger("spec")
    )
    model = raw["model"]
    model["seed"] = 12345
    if a.slots:
        model["moe_stream_slots"] = a.slots
    if a.bundle:
        model["ouro_bundle"] = a.bundle
    if a.lean is not None:  # not given: whatever the config says (a lean variant keeps its lean)
        model["moe_stream_lean"] = a.lean
    for k in ("speculative_type", "speculative_draft_model", "speculative_n_max", "speculative_scheme"):
        model.pop(k, None)
    if a.draft > 0:
        model.update(speculative_type="dflash", speculative_draft_model=str(DRAFTER), speculative_n_max=a.draft)
    raw["logging"] = {"enabled": False}
    set_config(Config(**raw))
    from core.inference import _get_backend, run_completion
    from inference.backends.factory import this_process_is_a_gate

    this_process_is_a_gate()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    lines = TrackerLines()
    logging.getLogger().addHandler(lines)
    out = {"config": a.config, "lean": model.get("moe_stream_lean"), "draft": a.draft,
           "slots": model.get("moe_stream_slots"), "bundle": model.get("ouro_bundle"), "n": a.n, "effort": a.effort,
           "turns": []}

    async def run():
        t = time.monotonic()
        backend = await _get_backend()
        out["boot_s"] = round(time.monotonic() - t, 1)
        print("boot", out["boot_s"], flush=True)
        profile = StepProfile(backend._engine) if a.profile else None
        prev = {}
        for i, p in enumerate(PROMPTS[: a.turns]):
            lines.take()
            r = await run_completion(p, max_tokens=a.n, temperature=0.0, effort=a.effort)
            first, total, generated = lines.take()
            health = backend.get_health_status() if hasattr(backend, "get_health_status") else {}
            sp = find(health, "speculative") or {}
            cur = {k: sp.get(k) for k in ("drafted", "accepted", "verify_steps", "failures", "enabled",
                                          "selector_top_k", "disabled_reason")}
            write_s = (total - first) if first is not None and total is not None else None
            turn = {
                "i": i,
                "gen_tokens": generated if generated is not None else int(r.generated_tokens or 0),
                "first_token_s": first,
                "total_s": total,
                "write_s": round(write_s, 2) if write_s is not None else None,
                "write_tok_s": round((generated - 1) / write_s, 3) if write_s and generated else None,
                "drafted": (cur.get("drafted") or 0) - (prev.get("drafted") or 0),
                "accepted": (cur.get("accepted") or 0) - (prev.get("accepted") or 0),
                "verify_steps": (cur.get("verify_steps") or 0) - (prev.get("verify_steps") or 0),
                "text_head": (getattr(r, "reasoning", None) or getattr(r, "text", "") or "")[:120],
                "reasoning": getattr(r, "reasoning", None) or "",
                "text": getattr(r, "text", "") or "",
            }
            if profile is not None:
                turn["profile"] = profile.take()
            prev = cur
            out["turns"].append(turn)
            out["speculative"] = cur
            print("turn", json.dumps({k: v for k, v in turn.items() if k not in ("text", "reasoning")}), flush=True)
        eng = find(backend.get_health_status(), "batched_engine") or backend.get_health_status()
        out["engine"] = {k: find(eng, k) for k in ENGINE_KEYS}
        await backend.shutdown()

    asyncio.run(run())
    timed = [t for t in out["turns"] if t["write_s"]]
    tokens, seconds = sum(t["gen_tokens"] - 1 for t in timed), sum(t["write_s"] for t in timed)
    out["write_tok_s"] = round(tokens / seconds, 3) if seconds else None
    drafted = sum(t["drafted"] for t in out["turns"])
    out["acceptance"] = round(sum(t["accepted"] for t in out["turns"]) / drafted, 3) if drafted else None
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).expanduser().write_text(json.dumps(out, indent=1))
    print("RESULT", json.dumps({k: out[k] for k in ("config", "bundle", "lean", "draft", "slots", "boot_s", "write_tok_s", "acceptance",
                                                    "speculative", "engine")}),
          "per turn", [t["write_tok_s"] for t in out["turns"]], flush=True)
    os._exit(0)


main()
