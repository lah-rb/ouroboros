#!/usr/bin/env python3
"""The OCR-loop stage, run over the backlog: hold, re-read with OvisOCR2, splice, Sonnet judges (2026-10-16).

The rule and its reasons live in agent/ocr_loops.py; new extractions are held as they are booked. This is the
operator's way through the backlog (OPEN_TASKS §25a, in its approved order: unreviewed, extraction_damage
denials, accepted, packed).

  status                 documents by hold state and group
  mark [--apply]         hold every document whose markdown carries a marker (the backlog)
  repair [--group G] [--key K ...] [--limit N] [--apply] [--no-judge]
                         re-read each held document's marked pages with OvisOCR2 on the 3060 box, splice,
                         have Sonnet judge each place against the page image, then book:
                           every place complete   -> released: the repaired markdown written (the original
                                                     kept under databank/_ocr_loop_repair/<stamp>/), an
                                                     extraction_damage denial re-armed for review, a packed
                                                     paper marked repack_owed
                           anything else          -> quarantined, with the reasons, for the operator
                         Translated documents are quarantined (the splice is source-language text; the
                         English needs a re-bank), and so is a document whose markdown pages no longer
                         match its PDF's (a chapter cut).

    .venv/bin/python tools/ocr_loop_fallback.py status
    .venv/bin/python tools/ocr_loop_fallback.py mark --apply
    .venv/bin/python tools/ocr_loop_fallback.py repair --group unreviewed --apply
    .venv/bin/python tools/ocr_loop_fallback.py requeue --reason "shares no stretch" --apply

  requeue --reason TEXT [--key K ...] [--apply]
                         put quarantined documents whose reason contains TEXT back on hold, for a
                         repair run after a fix (the quarantine reason is kept as `requeued_from`)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import json
import os
import shutil
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import ocr_loops as O  # noqa: E402

CORPUS = os.path.expanduser("~/corpora/ouroboros-spectra")
ENDPOINT = os.environ.get(
    "OUROBOROS_OCR_BACKUP_ENDPOINT", "http://192.168.1.76:8008/graphql"
)
MODEL = os.environ.get("OUROBOROS_OCR_BACKUP_MODEL", "ovis-ocr2-3060")
PROMPT = (
    "\n"
    + (
        Path(__file__).resolve().parent.parent
        / "dev"
        / "ocr_backup_bench"
        / "ovis_prompt.txt"
    )
    .read_text()
    .strip()
)
DPI = 160
JUDGE_PURPOSE, JUDGE_DAILY_CAP = "ocr_loop_judge", 400
GROUPS = (
    "unreviewed",
    "denied_extraction_damage",
    "accepted",
    "packed",
    "denied_other",
)


def _gql(query: str, variables: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(ENDPOINT, data=json.dumps({"query": query, "variables": variables}).encode(),
                                 headers={"content-type": "application/json"})  # fmt: skip
    with urllib.request.urlopen(req, timeout=timeout) as fh:
        d = json.loads(fh.read())
    if d.get("errors"):
        raise RuntimeError(str(d["errors"])[:300])
    return d.get("data") or {}


def ensure_backup_model() -> None:
    """A secondary is COLD after every server restart: knock on loadModel once."""
    res = _gql(
        "mutation($n:String!){ loadModel(name:$n){ ok detail } }", {"n": MODEL}, 300
    )["loadModel"]
    if not res.get("ok"):
        raise RuntimeError(f"loadModel({MODEL}) refused: {res.get('detail')}")


def read_page(png: bytes) -> str:
    q = "mutation V($r: VisionCompletionRequest!) { visionCompletion(request: $r) { text visionModel } }"
    r = {"prompt": PROMPT, "images": [{"url": "data:image/png;base64," + base64.b64encode(png).decode()}],
         "model": MODEL, "maxTokens": 16000, "temperature": 0.0}  # fmt: skip
    out = _gql(q, {"r": r})["visionCompletion"]
    if out.get("visionModel") and out["visionModel"] != MODEL:
        raise RuntimeError(f"served by {out['visionModel']!r}, not {MODEL!r}")
    return out.get("text") or ""


def group_of(rec: dict) -> str:
    st = rec.get("review_status")
    if not st:
        return "unreviewed"
    if st == "denied":
        return (
            "denied_extraction_damage"
            if rec.get("deny_category") == "extraction_damage"
            else "denied_other"
        )
    return "packed" if rec.get("pack_status") == "packed" else "accepted"


async def _bank(root: str):
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(root)
    return fx, await read_databank(fx)


def _source_md(root: str, key: str, rec: dict) -> tuple[str, str]:
    rel = rec.get("md_path") or f"databank/markdown/{key}.md"
    p = os.path.join(root, rel)
    return rel, (
        open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""
    )


async def cmd_status(root: str) -> int:
    _, db = await _bank(root)
    c = collections.Counter()
    for k, r in db.items():
        st = (r.get("ocr_loops") or {}).get("status")
        if st:
            c[(st, group_of(r))] += 1
    for (st, g), n in sorted(c.items()):
        print(f"  {n:5} {st:12} {g}")
    return 0


async def cmd_mark(root: str, apply: bool) -> int:
    from agent.actions.scholarly_actions import append_extraction_records

    fx, db = await _bank(root)
    rows, groups = [], collections.Counter()
    for k, r in db.items():
        if (r.get("ocr_loops") or {}).get("status") or r.get("duplicate_of"):
            continue
        if r.get("extraction_status") not in (
            "extracted",
            "extract_unverified",
            "extract_lingual",
        ):
            continue
        _, md = _source_md(root, k, r)
        st = O.hold_state(md) if md else None
        if st:
            rows.append({**r, "ocr_loops": st})
            groups[group_of(r)] += 1
    print(f"{len(rows)} document(s) to hold: {dict(groups)}")
    if apply and rows:
        await append_extraction_records(fx, rows)
        print("held.")
    return 0


async def cmd_requeue(root: str, reason: str, keys: list[str], apply: bool) -> int:
    from agent.actions.scholarly_actions import append_extraction_records

    if not reason and not keys:
        print("requeue needs --reason or --key")
        return 2
    fx, db = await _bank(root)
    rows = []
    for k, r in sorted(db.items()):
        st = r.get("ocr_loops") or {}
        if st.get("status") != "quarantined" or (keys and k not in keys):
            continue
        if reason and reason not in str(st.get("reason") or ""):
            continue
        back = {
            x: v for x, v in st.items() if x not in ("reason", "repairs", "judge_reply")
        }
        rows.append({**r, "ocr_loops": {**back, "status": "held",
                                        "requeued_from": str(st.get("reason") or "")[:300]}})  # fmt: skip
        print(f"  {k[:70]}  ({str(st.get('reason') or '')[:80]})")
    print(
        f"{len(rows)} quarantined document(s) back on hold{'' if apply else ' (dry run)'}"
    )
    if apply and rows:
        await append_extraction_records(fx, rows)
    return 0


async def repair_one(
    fx, root: str, key: str, rec: dict, apply: bool, judge: bool, stage_root: Path
) -> dict:
    from agent.actions import curation_actions as ca
    from agent.actions.cloud_escalation import escalate_agent
    from agent.actions.scholarly_actions import (
        append_extraction_records,
        append_records,
    )

    import pymupdf

    now = datetime.now(timezone.utc).isoformat()
    rel, md = _source_md(root, key, rec)
    state = dict(rec.get("ocr_loops") or {})
    out = {"key": key, "group": group_of(rec)}

    async def quarantine(reason: str, extra: dict | None = None) -> dict:
        out.update(outcome="quarantined", reason=reason)
        if apply:
            await append_extraction_records(fx, [{**rec, "ocr_loops": {**state, "status": "quarantined",
                                                  "reason": reason, "at": now, **(extra or {})}}])  # fmt: skip
        return out

    if rec.get("translated") or os.path.exists(
        os.path.join(root, "databank", "markdown", f"{key}.en.md")
    ):
        return await quarantine(
            "translated: repair the source, then re-bank the translation"
        )
    pages = md.split(O.PAGE_SEP)
    pdf = os.path.join(root, rec.get("pdf_path") or "")
    try:
        doc = pymupdf.open(pdf)
    except Exception as e:  # noqa: BLE001
        return await quarantine(f"pdf unreadable: {e}"[:200])
    if doc.page_count != len(pages):
        return await quarantine(
            f"page map: {len(pages)} markdown pages vs {doc.page_count} PDF pages"
        )
    marked = O.marker_pages(md)
    stage = stage_root / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    splices, new_pages, t0 = [], list(pages), time.time()
    for i in marked:
        png = doc[i].get_pixmap(dpi=DPI).tobytes("png")
        (stage / f"page_{i + 1}.png").write_bytes(png)
        try:
            backup = read_page(png)
        except Exception as e:  # noqa: BLE001
            return await quarantine(f"backup read failed on page {i + 1}: {e}"[:300])
        (stage / f"backup_{i + 1}.md").write_text(backup, encoding="utf-8")
        repaired, done = O.repair_page(pages[i], backup)
        for s in done:
            s.meta["page"] = i + 1
        if not done or not done[-1].ok:
            return await quarantine(
                f"page {i + 1}: {done[-1].why if done else 'nothing to splice'}"
            )
        splices += done
        new_pages[i] = repaired
    out["read_s"] = round(time.time() - t0, 1)
    out["places"] = len(splices)
    verdicts = None
    if judge:
        (stage / "repair.md").write_text(O.repair_brief(splices), encoding="utf-8")
        (stage / "BRIEF.md").write_text(O.JUDGE_BRIEF, encoding="utf-8")
        esc = await escalate_agent(fx, "Follow BRIEF.md in this directory.", purpose=JUDGE_PURPOSE,
                                   daily_cap=JUDGE_DAILY_CAP, working_dir=str(stage), max_turns=12, timeout_s=900)  # fmt: skip
        if not esc.ok:
            out.update(
                outcome="judge_unavailable",
                reason=(esc.error or "")[:200],
                limited=esc.limited,
            )
            return (
                out  # nothing booked: the document stays held, the next run tries again
            )
        verdicts = O.parse_judgement(esc.text, len(splices))
        if verdicts is None:
            return await quarantine(
                "the judge's reply did not parse", {"judge_reply": esc.text[:500]}
            )
    summary = [{"page": s.meta.get("page"), "mode": s.mode, "inserted_chars": len(s.inserted),
                "removed_chars": len(s.meta.get("paddle_dropped", "")),
                **({"verdict": v["verdict"], "loop_kind": v.get("loop_kind", ""), "note": v.get("note", "")[:200]}
                   if verdicts else {})} for s, v in zip(splices, verdicts or [{}] * len(splices))]  # fmt: skip
    out["verdicts"] = collections.Counter(x.get("verdict", "unjudged") for x in summary)
    out["notes"] = [
        f"p{x.get('page')} {x.get('verdict', '-')}/{x.get('loop_kind', '-')}: {x.get('note', '')}"
        for x in summary
    ]
    if verdicts is None or any(v["verdict"] != "complete" for v in verdicts):
        return await quarantine("the judge did not find every place complete" if verdicts else "not judged",
                                {"repairs": summary})  # fmt: skip
    out["outcome"] = "released"
    if not apply:
        return out
    backup_dir = (
        Path(root)
        / "databank"
        / "_ocr_loop_repair"
        / datetime.now().strftime("%Y%m%dT%H%M%S")
    )
    backup_dir.mkdir(parents=True, exist_ok=True)
    md_path = Path(root) / rel
    shutil.copy2(md_path, backup_dir / md_path.name)
    tmp = md_path.with_suffix(".md.tmp")
    tmp.write_text(O.PAGE_SEP.join(new_pages), encoding="utf-8")
    os.replace(tmp, md_path)
    released = {"status": "released", "pages": marked, "repairs": summary, "at": now, "backup": str(backup_dir.relative_to(root)),
                "reader": MODEL, **({"repack_owed": True} if rec.get("pack_status") == "packed" else {})}  # fmt: skip
    await append_extraction_records(fx, [{**rec, "ocr_loops": released}])
    if (
        rec.get("review_status") == "denied"
        and rec.get("deny_category") == "extraction_damage"
    ):
        out["rearmed_from"] = await ca.rearm_review(fx, key, "OCR loops repaired (agent/ocr_loops.py)",
                                                    "ocr_loop_fallback")  # fmt: skip
    return out


async def cmd_repair(
    root: str, group: str, keys: list[str], limit: int, apply: bool, judge: bool
) -> int:
    fx, db = await _bank(root)
    todo = [(k, r) for k, r in sorted(db.items())
            if (r.get("ocr_loops") or {}).get("status") == "held" and (not keys or k in keys)
            and (keys or group == "all" or group_of(r) == group)]  # fmt: skip
    todo = todo[: limit or None]
    print(f"{len(todo)} held document(s) [{group}] -> {MODEL} at {ENDPOINT}; judge {'on' if judge else 'OFF'}"
          f"{'' if apply else ' (dry run: nothing booked)'}", flush=True)  # fmt: skip
    if not todo:
        return 0
    ensure_backup_model()
    stage_root = Path(root) / ".agent" / "ocr_loop_judge"
    tally = collections.Counter()
    for k, r in todo:
        res = await repair_one(fx, root, k, r, apply, judge, stage_root)
        tally[res.get("outcome")] += 1
        print(json.dumps({x: (dict(v) if isinstance(v, collections.Counter) else v) for x, v in res.items()},
                         ensure_ascii=False)[:400], flush=True)  # fmt: skip
        if res.get("limited"):
            print("judge limited: stopping (the documents stay held)")
            break
    print("done:", dict(tally))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=("status", "mark", "repair", "requeue"))
    ap.add_argument("--reason", default="")
    ap.add_argument("--root", default=CORPUS)
    ap.add_argument("--group", choices=(*GROUPS, "all"), default="unreviewed")
    ap.add_argument("--key", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    a = ap.parse_args()
    if a.command == "status":
        return asyncio.run(cmd_status(a.root))
    if a.command == "mark":
        return asyncio.run(cmd_mark(a.root, a.apply))
    if a.command == "requeue":
        return asyncio.run(cmd_requeue(a.root, a.reason, a.key, a.apply))
    return asyncio.run(
        cmd_repair(a.root, a.group, a.key, a.limit, a.apply, not a.no_judge)
    )


if __name__ == "__main__":
    sys.exit(main())
