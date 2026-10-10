"""Identity audit (operator, 2026-10-10): run agent.identity.check over stored documents. Read-only.

Layer 3 of the identity check (see agent/identity.py) and its validation harness:
- `scan` checks every record with stored markdown (or --keys / --status) and writes one JSON line per record
  to --out with its verdict, signals and the document's own heading;
- `--known KEYS.txt` marks known-bad keys so the report shows recall on them;
- `summary` reads a scan and prints verdict counts per review status.
The repair (routing confirmed wrong documents back to acquisition) is a separate, reviewed step.
"""

import argparse
import asyncio
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from agent import identity as I  # noqa: E402
from agent.actions.scholarly_actions import read_databank  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402

WS = os.path.expanduser("~/corpora/ouroboros-spectra")


def scan(a) -> int:
    db = asyncio.run(read_databank(LocalEffects(WS)))
    index = I.TitleIndex(db)
    known = set()
    if a.known:
        known = {
            line.strip()
            for line in open(a.known)
            if line.strip() and not line.startswith("#")
        }
    keys = sorted(db)
    if a.keys:
        keys = [line.strip() for line in open(a.keys) if line.strip()]
    n = collections.Counter()
    with open(a.out, "w", encoding="utf-8") as out:
        for k in keys:
            r = db.get(k) or {}
            if a.status and (r.get("review_status") or "unreviewed") != a.status:
                continue
            text = I.read_head(WS, r.get("md_path") or "")
            if not text:
                continue
            en = I.read_head(WS, r.get("md_en_path") or "")
            with open(
                os.path.join(WS, r["md_path"]), encoding="utf-8", errors="replace"
            ) as f:
                body = f.read()
            res = I.check(r, text, index=index, en_text=en, body=body)
            n[res["verdict"]] += 1
            out.write(json.dumps({"key": k, "known_bad": k in known, "review_status": r.get("review_status") or "",
                                  "title": (r.get("title") or "")[:160], **res}, ensure_ascii=False) + "\n")  # fmt: skip
    print(f"checked {sum(n.values())}: {dict(n)}")
    return 0


def summary(a) -> int:
    rows = [json.loads(line) for line in open(a.out, encoding="utf-8")]
    by = collections.Counter(
        (r["review_status"] or "unreviewed", r["verdict"]) for r in rows
    )
    for (st, v), c in sorted(by.items()):
        print(f"  {st:12s} {v:15s} {c:6d}")
    known = [r for r in rows if r["known_bad"]]
    if known:
        hit = sum(1 for r in known if r["verdict"] in I.ROUTED)
        unc = sum(1 for r in known if r["verdict"] == I.UNCLEAR)
        print(
            f"known bad: {len(known)} -> routed {hit}, unclear {unc}, match {len(known) - hit - unc}"
        )
        for r in known:
            print(
                f"    {r['verdict']:15s} {r['key'][:60]:60s} | reads {r['observed_title'][:70]!r}"
            )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("scan", "summary"))
    ap.add_argument(
        "--out", default=os.path.expanduser("~/tmp/identity_audit/scan.jsonl")
    )
    ap.add_argument("--keys", default="")
    ap.add_argument("--known", default="")
    ap.add_argument("--status", default="", help="accepted | denied | unreviewed")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    return scan(a) if a.cmd == "scan" else summary(a)


if __name__ == "__main__":
    sys.exit(main())
