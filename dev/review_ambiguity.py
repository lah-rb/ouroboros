#!/usr/bin/env python3
"""Grade booked packs' either/or flags outside the mission (curation_actions.resolve_ambiguous_values).

The gate flags a value that grounds only through one reading of an either/or printed form ("1,606": 1.606 or
1606?) instead of failing it (operator, 2026-10-20); the repack lane's local engine grades them as its third
duty. This runs the same function on another engine:

  --engine claude                 headless Claude (pack_binder_sonnet.SonnetEffects; the prompt is a few
                                  thousand tokens of contexts, not a document)
  --endpoint URL --model NAME     a routed LLMVP host, e.g. the Mac's qwen3-next

    .venv/bin/python dev/review_ambiguity.py --engine claude [--keys K ...] [--limit N]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.actions import curation_actions as ca  # noqa: E402
from agent.actions.scholarly_actions import read_databank  # noqa: E402
from agent.effects.child import ChildEffects  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402

ROOT = os.path.expanduser("~/corpora/ouroboros-spectra")


def _engine(a):
    if a.engine == "claude":
        import pack_binder_sonnet as pbs

        return pbs.SonnetEffects(a.root)
    fx = LocalEffects(a.root)
    fx._llmvp_domains = {
        **(getattr(fx, "_llmvp_domains", None) or {}),
        "review": {"model": a.model, "endpoint": a.endpoint, "seat_tokens": 65536},
    }
    return ChildEffects(fx, "review_ambiguity", inference_domain="review")


async def main(a) -> int:
    eff = _engine(a)
    bank = await read_databank(eff)
    keys = a.keys or sorted(
        (len((r.get("pack_quality") or {}).get("ambiguous_values") or []), k)
        for k, r in bank.items()
        if ca._ambiguity_open(r)
    )
    keys = [k if isinstance(k, str) else k[1] for k in keys][: a.limit or None]
    print(f"{len(keys)} paper(s) with open either/or flags")
    for key in keys:
        for _ in range(a.max_rounds):
            r = (await read_databank(eff)).get(key) or {}
            if not ca._ambiguity_open(r):
                break
            try:
                res = await ca.resolve_ambiguous_values(eff, key)
            except ca._CurateTransportFault as e:
                print(f"  {key[:56]:<58} transport fault: {str(e)[:120]}")
                break
            print(f"  {key[:56]:<58} {res['outcome']}", flush=True)
            if getattr(eff, "limited", False):
                print("provider limit reached -- stopping")
                return 1
            if not res.get("graded"):
                break
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--engine", choices=("claude", "routed"), default="claude")
    ap.add_argument("--endpoint", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--keys", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=20)
    a = ap.parse_args()
    if a.engine == "routed" and not (a.endpoint and a.model):
        ap.error("--engine routed needs --endpoint and --model")
    raise SystemExit(asyncio.run(main(a)))
