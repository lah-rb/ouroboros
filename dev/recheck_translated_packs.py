"""Which translated packs lost support when their English was patched?

The injection repair re-translated the changed spans of finished translations
(chunk-level patches, 2026-10-04/05). A pack built from the English BEFORE its
patch may hold values that only the stale (injected) English stated. The old
.en.md was not kept, so the comparison is against the pack's own record:
`pack_quality.ungrounded` at pack time (U0) versus production grounding_check
of the same pack against the PATCHED English + figtext now (U1).

A value in U1 - U0 grounded at pack time and does not now. Two causes:
  rule    -- it still appears in the patched English as a SUBSTRING: the
             whole-number grounding rule (2026-10-02) rejects what the old
             substring rule accepted; nothing to do with the patch;
  patch   -- it is not in the patched English at all: its support went with
             the stale text. These are the packs to repack.

Read-only: books nothing. Writes databank/_pack_recheck/translated_<stamp>.json.

    .venv/bin/python dev/recheck_translated_packs.py
"""

from __future__ import annotations

import asyncio
import collections
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.actions import curation_actions as ca  # noqa: E402
from agent.actions.scholarly_actions import read_databank  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402

W = os.path.expanduser("~/corpora/ouroboros-spectra")


def _key(u: dict) -> tuple[str, str]:
    return (str(u.get("path")), str(u.get("token")))


async def main() -> None:
    fx = LocalEffects(W)
    bank = await read_databank(fx)
    tot: collections.Counter = collections.Counter()
    rows = []
    for key, r in sorted(bank.items()):
        if not (
            r.get("translated")
            and r.get("pack_status") == "packed"
            and r.get("record_kind") != "supplement"
        ):
            continue
        patched_at = str((r.get("translation_quality") or {}).get("patched_at") or "")
        pack_p = os.path.join(W, "databank", "dataset", f"{key}.json")
        en_p = os.path.join(W, "databank", "markdown", f"{key}.en.md")
        if not patched_at:
            tot["translated, never patched"] += 1
            continue
        if not (os.path.exists(pack_p) and os.path.exists(en_p)):
            tot["patched, pack or English missing"] += 1
            continue
        pack = json.load(open(pack_p, encoding="utf-8"))
        packed_at = str((pack.get("provenance") or {}).get("packed_at") or "")
        if packed_at and packed_at > patched_at:
            tot["packed after the patch"] += 1
            continue
        pq = r.get("pack_quality") or {}
        u0 = {_key(u) for u in pq.get("ungrounded") or []}
        n0 = len(pq.get("ungrounded") or [])
        leaves0 = int(pq.get("numeric_leaves") or 0)
        rate0 = pq.get("grounding_rate")
        truncated = (
            rate0 is not None and round((1 - float(rate0)) * leaves0) > n0
        )  # the pack-time list was capped
        en = open(en_p, encoding="utf-8", errors="replace").read()
        doc = ca.build_curator_doc(en, await ca._load_figtext(fx, key))
        g = ca.grounding_check(pack.get("data") or {}, doc, cap=None)
        u1 = {_key(u) for u in g["ungrounded"]}
        new = u1 - u0
        flat = re.sub(r"[\s,]", "", doc)
        by_rule = {x for x in new if x[1] in doc or x[1] in flat}
        by_patch = new - by_rule
        tot["checked"] += 1
        tot["values"] += int(g["numeric_leaves"])
        tot["newly ungrounded: rule change"] += len(by_rule)
        tot["newly ungrounded: lost with the patch"] += len(by_patch)
        tot["packs with a value lost to the patch"] += bool(by_patch)
        tot["pack-time list truncated"] += bool(truncated)
        if new:
            rows.append(
                {
                    "key": key,
                    "values": g["numeric_leaves"],
                    "lost_patch": sorted(f"{p}={t}" for p, t in by_patch),
                    "lost_rule": sorted(f"{p}={t}" for p, t in by_rule)[:8],
                    "rate_now": round(1 - len(u1) / max(1, g["numeric_leaves"]), 4),
                    "rate_at_pack": rate0,
                    "pack_time_list_truncated": truncated,
                    "pack_status": r.get("pack_status"),
                }
            )
    out = os.path.join(W, "databank", "_pack_recheck")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(
        out, f"translated_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    )
    json.dump(
        {"totals": dict(tot), "rows": rows},
        open(path, "w"),
        indent=1,
        ensure_ascii=False,
    )
    print(json.dumps(dict(tot), indent=1))
    for x in sorted(rows, key=lambda x: -len(x["lost_patch"]))[:20]:
        if x["lost_patch"]:
            print(f"  {x['key'][:50]:<52} lost {len(x['lost_patch']):>3}/{x['values']:<4} "
                  f"rate {x['rate_at_pack']} -> {x['rate_now']}  {x['lost_patch'][:3]}")  # fmt: skip
    print(f"-> {path}")


if __name__ == "__main__":
    asyncio.run(main())
