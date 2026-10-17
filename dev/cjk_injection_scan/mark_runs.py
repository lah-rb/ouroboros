#!/usr/bin/env python3
"""Send documents with injected CJK (verify.py's `injected` runs) through the OCR-loop stage.

Each injected run is replaced by the collapse marker the OCR-loop stage repairs
(`*[degenerate OCR run collapsed: ...]*`), and the document is HELD: the scraper's `ocr_loops` lane
re-reads the page with OvisOCR2, splices what the page shows, has Sonnet judge it against the page image,
and on release re-banks the translation (a patch) and re-queues the pack. The earlier OCR-loop state is
kept as `ocr_loops.previous` (book_release carries it forward).

Safe against a live mission: a run is re-found in the CURRENT markdown (its text at the recorded place)
or skipped; the source before marking is copied under databank/_ocr_loop_repair/<stamp>_cjk/; the hold
is written BEFORE the marked markdown, so no lane packs a document mid-change.

    .venv/bin/python dev/cjk_injection_scan/mark_runs.py --keys K ... [--vision] [--apply]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent import ocr_loops as O  # noqa: E402

HERE = Path(__file__).resolve().parent
WS = Path(os.path.expanduser("~/corpora/ouroboros-spectra"))
sys.path.insert(0, str(HERE))
import scan as S  # noqa: E402


def marker(cjk: int) -> str:
    return (f"*[degenerate OCR run collapsed: injected CJK text, {cjk:,} CJK characters absent from the "
            "PDF's text layer — content at this location was not read]*")  # fmt: skip


async def mark(fx, key: str, rec: dict, runs: list[dict], apply: bool) -> dict:
    from agent.actions.scholarly_actions import append_extraction_records

    st = dict(rec.get("ocr_loops") or {})
    if O.held(rec):
        return {"key": key, "skip": f"already {st.get('status')}"}
    md_path = WS / rec["md_path"]
    md = md_path.read_text(encoding="utf-8")
    pages = md.split(O.PAGE_SEP)
    done, missed = [], []
    for r in sorted(
        runs, key=lambda r: (r["page"], -r["start"])
    ):  # right to left within a page
        i = r["page"] - 1
        found = [
            x
            for x in S.runs_of(pages[i])
            if x["start"] == r["start"] and x["chars"] == r["chars"]
        ]
        if not found or found[0]["sample"] != r["sample"]:
            missed.append(f"p{r['page']}@{r['start']}")
            continue
        a, b = r["start"], r["start"] + r["chars"]
        pages[i] = pages[i][:a] + marker(r["cjk"]) + pages[i][b:]
        done.append({"page": r["page"], "cjk": r["cjk"], "chars": r["chars"]})
    out = {"key": key, "marked": done, "missed": missed}
    if not done or not apply:
        return out
    new_md = O.PAGE_SEP.join(pages)
    hold = O.hold_state(new_md)
    hold["reason"] = "paddle CJK injection (dev/cjk_injection_scan)"
    if st:
        hold["previous"] = st
    backup = (
        WS
        / "databank"
        / "_ocr_loop_repair"
        / (datetime.now().strftime("%Y%m%dT%H%M%S") + "_cjk")
    )
    backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(md_path, backup / md_path.name)
    # HOLD FIRST: out of every lane before the markdown changes
    await append_extraction_records(fx, [{**rec, "ocr_loops": hold}])
    tmp = md_path.with_suffix(".md.tmp")
    tmp.write_text(new_md, encoding="utf-8")
    os.replace(tmp, md_path)
    out.update(
        held=hold["pages"],
        backup=str(backup.relative_to(WS)),
        at=datetime.now(timezone.utc).isoformat(),
    )
    return out


async def main_async(a) -> int:
    from agent.actions.scholarly_actions import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(WS))
    db = await read_databank(fx)
    runs: dict[str, list[dict]] = {}
    # the text layer's `injected` runs, or (--vision) the runs Sonnet found invented or misread on the page
    source, wanted = (
        ("vision.jsonl", ("no", "different"))
        if a.vision
        else ("verified.jsonl", ("injected",))
    )
    for line in (HERE / source).open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("on_page" if a.vision else "verdict") in wanted and r["key"] in a.keys:
            runs.setdefault(r["key"], []).append(r)
    for key in a.keys:
        res = await mark(fx, key, db.get(key) or {}, runs.get(key, []), a.apply)
        print(json.dumps(res, ensure_ascii=False), flush=True)
        with (HERE / "marked.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**res, "applied": a.apply}, ensure_ascii=False) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument(
        "--vision",
        action="store_true",
        help="mark the runs vision_check.py found off the page",
    )
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
