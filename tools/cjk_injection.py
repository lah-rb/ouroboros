#!/usr/bin/env python3
"""Paddle's CJK injection in non-CJK sources: the DOCUMENT-level check (2026-10-16).

Paddle (PaddleOCR-VL), sampled warm, wrote invented CJK into non-CJK pages: a French thesis carried ~1,800
characters of looping Japanese dates ("1840年1月21日の授行後、1840年1月22日の授行後、..."). The OCR-loop
guard misses it (the dates vary, so no unit repeats exactly), and the extraction's per-region guard
(tools/pdf_extract/ocr_loop_lib.find_injections) skips a region that is mostly non-Latin, so a whole region
of invented CJK passes. No translation of it is English, so it surfaces only as a translation gap. The
2026-10-16 run found 78 documents (~50,000 characters); its record is dev/cjk_injection_scan/README.md.

Four stages, each reading the one before from the work directory (--dir, default <root>/.agent/cjk_injection):

  scan     every document whose language is not CJK (and that is under 25 % CJK by letters) is searched for
           CJK RUNS of at least 40 CJK characters (MIN_CJK; punctuation and digits allowed inside); each
           run is described: zlib ratio (an injection loops), bilingual (the block words of a genuine CJK
           abstract or keyword block), page, length, kana share, a sample.  Read-only.
           -> runs.jsonl (rewritten)
  verify   each run against its PDF's own text layer: the share of its 6-character CJK shingles found in the
           PDF's CJK text.  genuine >= 0.5;  injected < 0.1 in a PDF whose text layer holds 2,000
           characters (TEXT_MIN);  unverifiable: no usable text layer;  unclear: the rest.  Read-only.
           runs.jsonl -> verified.jsonl (rewritten)
  vision   the reader (boss-sonnet-reader, read-only `claude -p`) judges the runs the text layer could not
           settle against the page image: yes (the page prints it) / different (CJK there, other text:
           misread) / no (invented). --runs: a JSON list of verified rows, chosen by hand (2026-10-16: the
           unclear and unverifiable runs, and the injected runs in PDFs that print CJK elsewhere -- the
           text-layer test misled on 16 of those 19, old Japanese scans).  CALLS CLAUDE: costs money on
           every run.  -> vision.jsonl (appended)
  mark     the chosen documents' runs (verified `injected`, or with --vision the vision `no` / `different`
           runs) become collapse markers and the document is HELD for the scraper's `ocr_loops` lane
           (OvisOCR2 re-reads the page, Sonnet judges, the release re-banks the translation and re-queues
           the pack). The earlier OCR-loop state is kept as `ocr_loops.previous`. A run is re-found in the
           CURRENT markdown or skipped; the source is copied under databank/_ocr_loop_repair/<stamp>_cjk/;
           the hold is written BEFORE the markdown. Dry run unless --apply.  -> marked.jsonl (appended)

    .venv/bin/python tools/cjk_injection.py scan
    .venv/bin/python tools/cjk_injection.py verify
    .venv/bin/python tools/cjk_injection.py vision --runs look.json
    .venv/bin/python tools/cjk_injection.py mark --keys K ... [--vision] [--apply]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import zlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.corpus import DEFAULT_CORPUS  # noqa: E402

from agent import ocr_loops as O  # noqa: E402
from agent.actions import ocr_loop_actions as M  # noqa: E402
from agent.fsio import atomic_write_text  # noqa: E402
from agent.llm_json import decode_braced  # noqa: E402
from tools.spend import add_spend_flag, spend_refused  # noqa: E402

CORPUS = str(DEFAULT_CORPUS)
#: The work directory under the corpus: runs.jsonl, verified.jsonl, vision.jsonl, marked.jsonl.
WORK_DIR = Path(".agent") / "cjk_injection"

# ── scan ──────────────────────────────────────────────────────────────────

CJK_LANGS = {"ja", "zh", "ko", "zh-cn", "zh-tw", "jp", "cn"}
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f"
_CJK_CH = re.compile(f"[{_CJK}]")
_KANA = re.compile("[぀-ヿｦ-ﾟ]")
#: a run: CJK characters with the punctuation, digits and spaces that sit between them
_RUN = re.compile(f"[{_CJK}][{_CJK}　-〿＀-￯0-9０-９\\s.,:;()\\-–—~/%]*[{_CJK}]")
MIN_CJK = 40
#: words of a genuine abstract / keyword / classification block
_BILINGUAL = re.compile(
    "摘要|摘 要|关键词|關鍵詞|关 键 词|中图分类号|文献标识码|要旨|キーワード|抄録|초록|주제어"
)
DOC_CJK_SHARE = (
    0.25  # a document this CJK by letters is a CJK document, whatever its tag
)


def runs_of(page: str) -> list[dict]:
    out = []
    for m in _RUN.finditer(page):
        run = m.group(0)
        n = len(_CJK_CH.findall(run))
        if n < MIN_CJK:
            continue
        raw = run.encode("utf-8")
        out.append({
            "start": m.start(), "cjk": n, "chars": len(run),
            "zlib": round(len(zlib.compress(raw, 9)) / max(1, len(raw)), 3),
            "kana": round(len(_KANA.findall(run)) / n, 2),
            "bilingual": bool(_BILINGUAL.search(page[max(0, m.start() - 200): m.end() + 50])),
            "sample": run[:80].replace("\n", " "),
        })  # fmt: skip
    return out


def kind(run: dict) -> str:
    if run["bilingual"]:
        return "bilingual block"
    if run["zlib"] < 0.25:
        return "looping"
    return "unlooped"


async def cmd_scan(root: Path, work: Path) -> int:
    from agent.databank import read_databank
    from agent.effects.local import LocalEffects

    db = await read_databank(LocalEffects(str(root)))
    docs = 0
    by_kind: Counter = Counter()
    docs_by_kind: dict[str, set] = {}
    rows = []
    for key, r in db.items():
        if not r.get("md_path") or r.get("duplicate_of"):
            continue
        if str(r.get("language") or "").lower() in CJK_LANGS:
            continue
        p = root / r["md_path"]
        if not p.is_file():
            continue
        md = p.read_text(encoding="utf-8", errors="replace")
        letters = sum(ch.isalpha() for ch in md) or 1
        if len(_CJK_CH.findall(md)) / letters >= DOC_CJK_SHARE:
            continue
        docs += 1
        for i, page in enumerate(md.split(O.PAGE_SEP)):
            for run in runs_of(page):
                k = kind(run)
                by_kind[k] += 1
                docs_by_kind.setdefault(k, set()).add(key)
                rows.append({"key": key, "page": i + 1, "kind": k, "language": r.get("language"),
                             "review_status": r.get("review_status"), "pack_status": r.get("pack_status"),
                             "translated": bool(r.get("translated")), **run})  # fmt: skip
    work.mkdir(parents=True, exist_ok=True)
    (work / "runs.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
        encoding="utf-8",
    )
    print(
        f"{docs} non-CJK documents scanned; {len(rows)} CJK runs of >= {MIN_CJK} CJK characters"
    )
    for k, n in by_kind.most_common():
        cjk = sum(x["cjk"] for x in rows if x["kind"] == k)
        print(
            f"  {k:16} {n:5} runs in {len(docs_by_kind[k]):4} documents, {cjk:,} CJK characters"
        )
    return 0


# ── verify ────────────────────────────────────────────────────────────────

_NOT_CJK = re.compile(f"[^{_CJK}]+")
SHINGLE = 6
TEXT_MIN = 2000


def _shingles(s: str) -> set[str]:
    s = _NOT_CJK.sub("", s)
    return {s[i : i + SHINGLE] for i in range(0, max(0, len(s) - SHINGLE + 1))}


async def cmd_verify(root: Path, work: Path) -> int:
    import pymupdf

    from agent.databank import read_databank
    from agent.effects.local import LocalEffects

    db = await read_databank(LocalEffects(str(root)))
    runs = [json.loads(x) for x in (work / "runs.jsonl").open(encoding="utf-8")]
    by_doc = defaultdict(list)
    for r in runs:
        by_doc[r["key"]].append(r)
    out, verdicts = [], Counter()
    for key, rs in by_doc.items():
        rec = db.get(key) or {}
        md = (root / rec["md_path"]).read_text(encoding="utf-8", errors="replace")
        pages = md.split(O.PAGE_SEP)
        pdf = M.pdf_file(root, key, rec)
        text = ""
        if pdf:
            try:
                with pymupdf.open(str(pdf)) as doc:
                    text = "".join(p.get_text() for p in doc)
            except (
                Exception
            ):  # noqa: BLE001 -- an unreadable PDF is unverifiable, not a crash
                text = ""
        pdf_sh = _shingles(text)
        usable = len(text.strip()) >= TEXT_MIN
        for r in rs:
            run = pages[r["page"] - 1][r["start"] : r["start"] + r["chars"]]
            sh = _shingles(run)
            hit = len(sh & pdf_sh) / len(sh) if sh else 0.0
            v = (
                "genuine"
                if hit >= 0.5
                else (
                    "injected"
                    if usable and hit < 0.1
                    else "unverifiable" if not usable else "unclear"
                )
            )
            verdicts[v] += 1
            out.append(
                {
                    **r,
                    "pdf": bool(pdf),
                    "text_layer": len(text),
                    "hit": round(hit, 3),
                    "verdict": v,
                }
            )
    (work / "verified.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8"
    )
    print("runs:", dict(verdicts))
    docs = defaultdict(Counter)
    for x in out:
        docs[x["key"]][x["verdict"]] += 1
    print(
        "documents with an injected run:",
        sum(1 for c in docs.values() if c["injected"]),
    )
    print(
        "documents with only unverifiable runs:",
        sum(1 for c in docs.values() if set(c) == {"unverifiable"}),
    )
    return 0


# ── vision ────────────────────────────────────────────────────────────────

VISION_PURPOSE, VISION_CAP = "cjk_vision_check", 60
VISION_DIR = Path(".agent") / "cjk_vision"

VISION_BRIEF = """You are checking OCR output of a scientific document against its page images. Read `runs.md` here:
each run names its page image (`page_<N>.png`), which you must read, and gives a stretch of CJK text the OCR
wrote on that page, with the text before and after it.

For each run decide, from the image:
  - "yes": the page prints this CJK text (small OCR slips aside);
  - "different": the page prints CJK text at that place, but substantially different text;
  - "no": the page prints no such CJK text there (the OCR invented it; the page shows other content).

Answer with ONLY this JSON:
{"runs": [{"run": 1, "on_page": "yes|different|no", "note": "<= 20 words"}]}
"""


async def vision_check(fx, key: str, rec: dict, runs: list[dict]) -> list[dict]:
    """The reader's verdict on each of one document's runs, against the page images (`on_page`: yes |
    different | no, or skip when it could not be asked or did not answer)."""
    import pymupdf

    from agent.actions.cloud_escalation import escalate_agent

    root = Path(getattr(fx, "working_directory", "") or ".")
    md = (root / rec["md_path"]).read_text(encoding="utf-8", errors="replace")
    pages = md.split(O.PAGE_SEP)
    targets = sorted({r["page"] - 1 for r in runs})
    stage = root / VISION_DIR / key[:120]
    stage.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(str(M.pdf_file(root, key, rec))) as doc:
        where = M.pdf_pages_for(root, key, pages, targets, doc)
        if isinstance(where, str):
            return [{**r, "on_page": "skip", "note": where} for r in runs]
        for i in targets:
            (stage / f"page_{i + 1}.png").write_bytes(
                doc[where[i]].get_pixmap(dpi=M.DPI).tobytes("png")
            )
    parts = []
    for n, r in enumerate(runs, 1):
        pg = pages[r["page"] - 1]
        a, b = r["start"], r["start"] + r["chars"]
        parts.append(f"## Run {n} (page_{r['page']}.png)\n\nBEFORE:\n```\n{pg[max(0, a - 300):a]}\n```\n\n"
                     f"RUN:\n```\n{pg[a:b][:2000]}\n```\n\nAFTER:\n```\n{pg[b:b + 300]}\n```\n")  # fmt: skip
    (stage / "runs.md").write_text("\n".join(parts), encoding="utf-8")
    (stage / "BRIEF.md").write_text(VISION_BRIEF, encoding="utf-8")
    esc = await escalate_agent(
        fx,
        "Follow BRIEF.md in this directory.",
        purpose=VISION_PURPOSE,
        daily_cap=VISION_CAP,
        working_dir=str(stage),
        max_turns=10 + 2 * len(targets),
        timeout_s=900 + 120 * len(targets),
    )
    if not esc.ok:
        return [
            {
                **r,
                "on_page": "skip",
                "note": f"reader unavailable: {(esc.error or esc.skipped)[:120]}",
            }
            for r in runs
        ]
    reply = decode_braced(esc.text or "", strict=False)
    try:
        got = {int(x["run"]): x for x in reply["runs"]} if reply is not None else {}
    except (KeyError, TypeError, ValueError):
        got = {}
    if not got:
        (stage / "reply.txt").write_text(esc.text or "", encoding="utf-8")
    return [
        {**r, "on_page": (got.get(n) or {}).get("on_page", "skip"), "note": str((got.get(n) or {}).get("note", "no answer"))[:200]}
        for n, r in enumerate(runs, 1)
    ]  # fmt: skip


async def cmd_vision(root: Path, work: Path, runs_file: str, spend: bool = True) -> int:
    from agent.databank import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(root))
    db = await read_databank(fx)
    by_doc = defaultdict(list)
    for r in json.loads(Path(runs_file).read_text(encoding="utf-8")):
        by_doc[r["key"]].append(r)
    if by_doc and spend_refused(
        spend, f"the Sonnet reader ({VISION_PURPOSE})", len(by_doc), "document"
    ):
        return 0
    sem = asyncio.Semaphore(3)
    work.mkdir(parents=True, exist_ok=True)

    async def one(key: str) -> None:
        async with sem:
            res = await vision_check(fx, key, db[key], by_doc[key])
        with (work / "vision.jsonl").open("a", encoding="utf-8") as fh:
            fh.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in res))
        counts = {}
        for x in res:
            counts[x["on_page"]] = counts.get(x["on_page"], 0) + 1
        print(
            json.dumps(
                {"key": key, "runs": len(res), "verdicts": counts}, ensure_ascii=False
            ),
            flush=True,
        )

    await asyncio.gather(*(one(k) for k in by_doc))
    return 0


# ── mark ──────────────────────────────────────────────────────────────────


def marker(cjk: int) -> str:
    return (f"*[degenerate OCR run collapsed: injected CJK text, {cjk:,} CJK characters absent from the "
            "PDF's text layer — content at this location was not read]*")  # fmt: skip


#: The hold's reason on the record, as the 2026-10-16 marks wrote it (a `requeue --reason` matches it).
HOLD_REASON = "paddle CJK injection (dev/cjk_injection_scan)"


async def mark(fx, key: str, rec: dict, runs: list[dict], apply: bool) -> dict:
    """Replace one document's chosen runs with collapse markers and hold it for the OCR-loop lane (on
    `apply`; otherwise only what would be marked). A held document is skipped."""
    from agent.databank import append_extraction_records

    root = Path(getattr(fx, "working_directory", "") or ".")
    st = dict(rec.get("ocr_loops") or {})
    if O.held(rec):
        return {"key": key, "skip": f"already {st.get('status')}"}
    md_path = root / rec["md_path"]
    md = md_path.read_text(encoding="utf-8")
    pages = md.split(O.PAGE_SEP)
    done, missed = [], []
    for r in sorted(
        runs, key=lambda r: (r["page"], -r["start"])
    ):  # right to left within a page
        i = r["page"] - 1
        found = [
            x
            for x in runs_of(pages[i])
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
    hold["reason"] = HOLD_REASON
    if st:
        hold["previous"] = st
    backup = (
        root
        / "databank"
        / "_ocr_loop_repair"
        / (datetime.now().strftime("%Y%m%dT%H%M%S") + "_cjk")
    )
    backup.mkdir(parents=True, exist_ok=True)
    shutil.copy2(md_path, backup / md_path.name)
    # HOLD FIRST: out of every lane before the markdown changes
    await append_extraction_records(fx, [{**rec, "ocr_loops": hold}])
    atomic_write_text(str(md_path), new_md)
    out.update(
        held=hold["pages"],
        backup=str(backup.relative_to(root)),
        at=datetime.now(timezone.utc).isoformat(),
    )
    return out


async def cmd_mark(
    root: Path, work: Path, keys: list[str], vision: bool, apply: bool
) -> int:
    from agent.databank import read_databank
    from agent.effects.local import LocalEffects

    fx = LocalEffects(str(root))
    db = await read_databank(fx)
    runs: dict[str, list[dict]] = {}
    # the text layer's `injected` runs, or (--vision) the runs Sonnet found invented or misread on the page
    source, wanted = (
        ("vision.jsonl", ("no", "different"))
        if vision
        else ("verified.jsonl", ("injected",))
    )
    for line in (work / source).open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("on_page" if vision else "verdict") in wanted and r["key"] in keys:
            runs.setdefault(r["key"], []).append(r)
    for key in keys:
        res = await mark(fx, key, db.get(key) or {}, runs.get(key, []), apply)
        print(json.dumps(res, ensure_ascii=False), flush=True)
        with (work / "marked.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({**res, "applied": apply}, ensure_ascii=False) + "\n")
    return 0


# ── the command line ──────────────────────────────────────────────────────


def _parser() -> argparse.ArgumentParser:
    raw = argparse.RawDescriptionHelpFormatter
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=raw)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--root", default=CORPUS, help="the corpus (default %(default)s)"
    )
    common.add_argument(
        "--dir",
        default="",
        help=f"the work directory (default <root>/{WORK_DIR})",
    )
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")
    sub.add_parser(
        "scan",
        parents=[common],
        help="find CJK runs in non-CJK documents -> runs.jsonl (read-only)",
        description="Find CJK runs of >= 40 CJK characters in every non-CJK document's source\n"
        "markdown; describe each (zlib ratio, bilingual block words, kana share).\n"
        "Read-only. Writes <dir>/runs.jsonl (rewritten).",
        formatter_class=raw,
    )
    sub.add_parser(
        "verify",
        parents=[common],
        help="judge each run against its PDF's text layer -> verified.jsonl (read-only)",
        description="Judge each run in <dir>/runs.jsonl against its PDF's own text layer by\n"
        "6-character CJK shingles: genuine (>= 0.5 found), injected (< 0.1 in a PDF\n"
        "with a text layer), unverifiable (no usable text layer), unclear.\n"
        "Read-only. Writes <dir>/verified.jsonl (rewritten).",
        formatter_class=raw,
    )
    p = sub.add_parser(
        "vision",
        parents=[common],
        help="Sonnet judges chosen runs against the page image -> vision.jsonl (costs money)",
        description="The reader (boss-sonnet-reader, read-only `claude -p`) judges each run in\n"
        "--runs against its page image: yes / different / no. Appends\n"
        "<dir>/vision.jsonl. Calls Claude, which costs money: only with --spend\n"
        "(without it: how many calls it would make, and nothing is called).",
        formatter_class=raw,
    )
    p.add_argument(
        "--runs",
        required=True,
        help="a JSON list of verified rows to check (dev/cjk_injection_scan: look.json)",
    )
    add_spend_flag(p)
    p = sub.add_parser(
        "mark",
        parents=[common],
        help="replace the chosen runs with collapse markers and hold the documents",
        description="Replace each named document's runs (verified `injected`; with --vision the\n"
        "vision `no` / `different` runs) with collapse markers and HOLD the document\n"
        "for the OCR-loop lane (the source backed up under\n"
        "databank/_ocr_loop_repair/<stamp>_cjk/, the hold written first). A held\n"
        "document is skipped. Dry run unless --apply. Appends <dir>/marked.jsonl.",
        formatter_class=raw,
    )
    p.add_argument("--keys", nargs="+", required=True)
    p.add_argument("--apply", action="store_true")
    p.add_argument(
        "--vision",
        action="store_true",
        help="mark the runs the vision stage found off the page",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    root = Path(a.root)
    work = Path(a.dir) if a.dir else root / WORK_DIR
    if a.command == "scan":
        return asyncio.run(cmd_scan(root, work))
    if a.command == "verify":
        return asyncio.run(cmd_verify(root, work))
    if a.command == "vision":
        return asyncio.run(cmd_vision(root, work, a.runs, a.spend))
    return asyncio.run(cmd_mark(root, work, a.keys, a.vision, a.apply))


if __name__ == "__main__":
    sys.exit(main())
