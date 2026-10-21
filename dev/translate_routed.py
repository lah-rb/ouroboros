#!/usr/bin/env python3
"""Translate ONE paper through the production translate drain on a routed LLMVP host, outside the mission.

The drain (translation_actions.action_translate_drain_batch) is run round after round with its selection pinned
to the one paper, on a lane whose effects route to --endpoint/--model -- the same ChildEffects stamping a fleet
lane gets. Chunk banking, the gates, salvage and the post-translation pack booking are production's own.

--tag-lingual books the paper as lingual first (extraction_status extract_lingual, language --language): for a
paper whose catalog metadata said English while its body is not (2026-10-20: a Hungarian LIBS thesis was packed
from untranslated text).

    .venv/bin/python dev/translate_routed.py --key K --language hu --tag-lingual \\
        --endpoint http://192.168.1.209:8008/graphql --model qwen3-next-80b-a3-batched --seats 8
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.actions import translation_actions as ta  # noqa: E402
from agent.actions.extraction_actions import _translation_pending  # noqa: E402
from agent.actions.scholarly_actions import (  # noqa: E402
    append_extraction_records,
    read_databank,
)
from agent.effects.child import ChildEffects  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402
from agent.models import FlowMeta, StepInput  # noqa: E402

ROOT = os.path.expanduser("~/corpora/ouroboros-spectra")
DOMAIN = "translate_routed"


async def main(a) -> int:
    fx = LocalEffects(a.root)
    rec = dict((await read_databank(fx)).get(a.key) or {})
    if not rec:
        print(f"no record {a.key}")
        return 1
    if a.tag_lingual and not _translation_pending(rec):
        rec["extraction_status"] = "extract_lingual"
        rec["language"] = a.language
        await append_extraction_records(fx, [rec])  # the full merged record
        print(f"tagged {a.key}: extract_lingual, language={a.language}")
    route = {"model": a.model, "endpoint": a.endpoint, "seats": a.seats}
    if a.seat_tokens:
        route["seat_tokens"] = a.seat_tokens
    fx._llmvp_domains = {**(getattr(fx, "_llmvp_domains", None) or {}), DOMAIN: route}
    lane = ChildEffects(fx, "translate_routed", inference_domain=DOMAIN)
    os.environ["OUROBOROS_TRANSLATE_CHUNKS"] = str(a.chunks)

    def _pinned(databank: dict) -> str | None:
        r = databank.get(a.key) or {}
        pending = _translation_pending(r) or ta._retranslation_pending(r)
        return a.key if pending and a.key not in ta._TRANSLATE_CLAIMS else None

    ta.select_translation_paper = _pinned
    t0 = time.time()
    for n in range(1, a.max_rounds + 1):
        out = await ta.action_translate_drain_batch(
            StepInput(
                context={"working_directory": a.root},
                effects=lane,
                meta=FlowMeta(flow_name="translate_routed", step_id="translate"),
            )
        )
        s = out.result or {}
        print(
            f"[{time.time() - t0:7.0f}s] round {n}: chunks {s.get('chunks')} "
            f"status {s.get('status')} {str(s.get('reason') or '')[:160]}",
            flush=True,
        )
        if not s.get("paper"):
            break
    rec = (await read_databank(fx)).get(a.key) or {}
    print(
        "final:",
        {k: rec.get(k) for k in ("extraction_status", "md_path", "pack_status")},
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--key", required=True)
    ap.add_argument("--language", default="")
    ap.add_argument("--tag-lingual", action="store_true")
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--seats", type=int, default=4)
    ap.add_argument("--seat-tokens", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=32, help="chunks per drain round")
    ap.add_argument("--max-rounds", type=int, default=200)
    raise SystemExit(asyncio.run(main(ap.parse_args())))
