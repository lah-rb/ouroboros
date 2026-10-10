"""Identity audit (operator, 2026-10-10): run agent.identity.check over stored documents. Read-only.

Layer 3 of the identity check (see agent/identity.py) and its validation harness:
- `scan` checks every record with stored markdown (or --keys / --status) and writes one JSON line per record
  to --out with its verdict, signals and the document's own heading;
- `--known KEYS.txt` marks known-bad keys so the report shows recall on them;
- `summary` reads a scan and prints verdict counts per review status;
- `repair` routes the AGENT-CONFIRMED wrong documents and collections (--confirm-dir: group_*_confirm.json, plus
  --known-confirmed: a JSON {key: {verdict, document_title, reason}} of records already read in full) back to
  acquisition with agent/actions/identity_actions.route_wrong_document -- the mission's own router -- then runs a
  second salvage pass over the quarantined documents (a record emptied in pass one may be the true home of a
  document routed before it). Pre-change rows are appended to <confirm-dir>/repair_backup.jsonl. Dry run unless
  --apply.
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


def repair(a) -> int:
    import glob
    import shutil

    from agent.actions import identity_actions as IA
    from agent.actions.scholarly_actions import (
        append_extraction_records,
        append_records,
    )

    confirmed = {}
    for p in sorted(glob.glob(os.path.join(a.confirm_dir, "group_*_confirm.json"))):
        for r in json.load(open(p, encoding="utf-8")):
            confirmed[r["key"]] = r
    if a.known_confirmed:
        confirmed.update(json.load(open(a.known_confirmed, encoding="utf-8")))
    scan_rows = {}
    if os.path.exists(a.out):
        scan_rows = {
            r["key"]: r for r in map(json.loads, open(a.out, encoding="utf-8"))
        }
    todo = {
        k: c
        for k, c in confirmed.items()
        if c.get("verdict") in ("different_work", "collection")
    }
    fx = LocalEffects(WS)
    db = asyncio.run(read_databank(fx))
    todo = {
        k: c
        for k, c in todo.items()
        if k in db and db[k].get("extraction_status") != I.WRONG_DOCUMENT
    }
    print(f"confirmed {len(confirmed)}; to route {len(todo)}: "
          + str(collections.Counter(db[k].get("review_status") or "unreviewed" for k in todo)))  # fmt: skip
    for k, c in sorted(todo.items()):
        print(
            f"  {c['verdict']:15s} {(db[k].get('review_status') or 'unreviewed'):10s} {k[:55]:55s} | {c.get('document_title', '')[:60]!r}"
        )
    if not a.apply:
        print("dry run: nothing written")
        return 0
    backup = os.path.join(a.confirm_dir, "repair_backup.jsonl")
    with open(backup, "a", encoding="utf-8") as f:
        for k in sorted(todo):
            f.write(json.dumps(db[k], ensure_ascii=False) + "\n")
    done = []

    async def run():
        for k, c in sorted(todo.items()):
            sr = scan_rows.get(k) or {}
            result = {"verdict": I.WRONG_DOCUMENT if c["verdict"] == "different_work" else I.COLLECTION,
                      "signals": sr.get("signals") or {}, "observed_title": c.get("document_title", ""),
                      "other_titles": sr.get("other_titles") or [], "layer": 3,
                      "review_reading": {"identity": c["verdict"], "document_title": c.get("document_title", ""),
                                         "reason": c.get("reason", "")}}  # fmt: skip
            out = await IA.route_wrong_document(fx, {**db[k], "paper_key": k}, result,
                                                "identity audit 2026-10-10 (layer 3, agent-confirmed)")  # fmt: skip
            done.append(out)
            print(f"  routed {k[:55]:55s} salvaged_to={out.get('salvaged_to') or '-'}")
        # pass two: a record emptied above may be the true home of a document routed before it
        IA._INDEX["index"] = None
        index, fresh = await IA.title_index(fx)
        for out in done:
            if out.get("salvaged_to") or not out.get("quarantine"):
                continue
            if out.get("verdict") != I.WRONG_DOCUMENT:
                continue  # a collection holds many works: it is never handed to one of them
            q = os.path.join(WS, out["quarantine"])
            key = out["key"]
            md = os.path.join(q, "databank", "markdown", f"{key}.md")
            pdf = os.path.join(q, "pdfs", f"{key}.pdf")
            if not (os.path.isfile(md) and os.path.isfile(pdf)):
                continue
            target = I.salvage_target(
                index, open(md, encoding="utf-8", errors="replace").read(), key, fresh
            )
            dst_rel = os.path.join("pdfs", f"{target}.pdf")
            if not target or os.path.exists(os.path.join(WS, dst_rel)):
                continue
            shutil.copy2(pdf, os.path.join(WS, dst_rel))
            t_ext, t_papers = I.salvage_rows(
                fresh[target], dst_rel, str(db[key].get("oa_pdf_url") or ""), key
            )
            await append_extraction_records(fx, [t_ext])
            await append_records(fx, [t_papers])
            print(f"  pass two: {key} -> salvaged to {target}")

    asyncio.run(run())
    print(f"routed {len(done)}; backup {backup}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("scan", "summary", "repair"))
    ap.add_argument(
        "--confirm-dir", default=os.path.expanduser("~/tmp/identity_audit/confirm")
    )
    ap.add_argument("--known-confirmed", default="")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument(
        "--out", default=os.path.expanduser("~/tmp/identity_audit/scan.jsonl")
    )
    ap.add_argument("--keys", default="")
    ap.add_argument("--known", default="")
    ap.add_argument("--status", default="", help="accepted | denied | unreviewed")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    return {"scan": scan, "summary": summary, "repair": repair}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
