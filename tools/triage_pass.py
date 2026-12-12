#!/usr/bin/env python3
"""Judge the papers waiting for OCR from their first page, on the 3060's VLM.

Operator ruling (2026-10-04): triage on the 3060 is gemma's or qwen3.5-9b's,
reading the page-one IMAGE against the corpus charter -- never paddle's. The
box holds that model only while the OCR lanes are off, so the triage is this
pass, run at the `to ocr` transition (tools/transition_3060.py --triage-pass)
while the mission is stopped, before the box returns to paddle.

    .venv/bin/python tools/triage_pass.py --model gemma-4-12b-3060-vl
    .venv/bin/python tools/triage_pass.py --model qwen3.5-9b-3060-vl --limit 5 --dry-run

Judges every paper still waiting for OCR that has no REAL verdict (a non-empty
content_bin; a bare content_priority was a failed read), except supplements and
the preapproved shelves; then re-judges the old paddle -> muse lane's off-topic
removals (its "is it geological?" rule was narrower than the charter) and sends
every one the topic screen keeps back to the OCR queue. A confident FIT "no"
moves the paper to extract_off_topic -- the review queue, clearable by hand --
with the judge's reason; anything else keeps its place, binned and
prioritised. The box must already serve --model (swap it first).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.corpus import DEFAULT_CORPUS  # noqa: E402

from agent.actions import preocr_triage as pt  # noqa: E402
from agent.effects.child import ChildEffects  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402


async def main_async(a) -> dict:
    import tools.fleet as fleet_tool

    wd = os.path.expanduser(a.working_dir)
    cfg = fleet_tool.load(wd)["config"]
    domains = dict(cfg.get("llmvp_domains") or {})
    endpoint = a.endpoint or fleet_tool.host_endpoint(wd, "box", fleet_tool.T.BOX)
    domains["triage"] = {"endpoint": endpoint, "model": a.model}
    parent = LocalEffects(wd, llmvp_domains=domains)
    fx = ChildEffects(parent, branch="triage_pass", inference_domain="triage")
    return await pt.run_triage_pass(
        fx,
        model=a.model,
        limit=a.limit,
        deadline_s=a.max_minutes * 60,
        dry_run=a.dry_run,
        rescreen_off_topic=not a.no_rescreen,
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True, help="the box's VL config name")
    ap.add_argument(
        "--endpoint", default="", help="default: the fleet block's box endpoint"
    )
    ap.add_argument("--working-dir", default=str(DEFAULT_CORPUS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--dry-run", action="store_true", help="judge, book nothing")
    ap.add_argument(
        "--no-rescreen",
        action="store_true",
        help="skip re-judging the old lane's off-topic removals",
    )
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    counts = asyncio.run(main_async(a))
    print(json.dumps(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
