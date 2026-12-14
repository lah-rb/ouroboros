"""tools/cjk_injection.py: the document-level check for paddle's invented CJK (dev/cjk_injection_scan,
2026-10-16): scan -> verify against the PDF's text layer -> (vision) -> mark into the OCR-loop lane.

The reader is faked (cloud_escalation.escalate_agent): no `claude -p`, no network.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

import tools.cjk_injection as C
from agent import ocr_loops as O

ENGLISH = " ".join(
    f"The sample {i} was measured by infrared spectroscopy at room temperature."
    for i in range(20)
)
#: paddle's injection: a looping run of dates (7 CJK characters a repeat)
INJECTED = "1840年1月21日の授行後、" * 10
#: a genuine Japanese sentence the PDF prints
GENUINE = "本研究では日本各地の花崗岩に含まれる鉱物の赤外線吸収スペクトルを測定し結晶構造との関係を詳しく調べた結果を報告する"


def _pdf(path: Path, pages: list[str]) -> None:
    """A PDF whose text layer holds `pages` (one string a page), in rows that fit the page."""
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        cjk = bool(C._CJK_CH.search(text))
        width = 20 if cjk else 80
        for row, k in enumerate(range(0, len(text), width)):
            page.insert_text((30, 30 + 8 * row), text[k : k + width],
                             fontname="japan" if cjk else "helv", fontsize=6)  # fmt: skip
    doc.save(str(path))


def _corpus(tmp_path: Path, extra: dict | None = None) -> Path:
    """a: an English paper with an injected run on page 2 (its PDF holds English only);
    g: an English paper with a genuine Japanese abstract its PDF prints; s: a scan (no text layer);
    j: a paper tagged ja (skipped); d: a duplicate (skipped)."""
    from agent.databank import EXTRACTION_OWNED_FIELDS, _JSONL_INDEX

    _JSONL_INDEX.clear()
    db = tmp_path / "databank"
    (db / "markdown").mkdir(parents=True)
    (db / "pdfs").mkdir()
    docs = {
        "a": (["Front page. " + ENGLISH, f"Results. {INJECTED} More results."], [ENGLISH] * 2),
        "g": ([ENGLISH, f"Abstract. {GENUINE}"], [ENGLISH, GENUINE]),
        "s": ([ENGLISH, f"Abstract. {INJECTED}"], ["", ""]),
        "j": ([ENGLISH, f"Abstract. {INJECTED}"], [ENGLISH] * 2),
        "d": ([ENGLISH, f"Abstract. {INJECTED}"], [ENGLISH] * 2),
    }  # fmt: skip
    rows = []
    for key, (pages, pdf_pages) in docs.items():
        (db / "markdown" / f"{key}.md").write_text(
            O.PAGE_SEP.join(pages), encoding="utf-8"
        )
        _pdf(db / "pdfs" / f"{key}.pdf", pdf_pages)
        rows.append({"paper_key": key, "title": key.upper(), "md_path": f"databank/markdown/{key}.md",
                     "pdf_path": f"databank/pdfs/{key}.pdf", "extraction_status": "extracted",
                     "language": "ja" if key == "j" else "en", "review_status": "accepted",
                     **({"duplicate_of": "a"} if key == "d" else {}), **(extra or {}).get(key, {})})  # fmt: skip
    (db / "papers.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (db / "extraction.jsonl").write_text(
        "".join(
            json.dumps({k: v for k, v in r.items() if k in EXTRACTION_OWNED_FIELDS or k == "paper_key"}) + "\n"
            for r in rows
        )  # fmt: skip
    )
    return tmp_path


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def _rec(ws: Path, key: str) -> dict:
    from agent.databank import _JSONL_INDEX, read_databank
    from agent.effects.local import LocalEffects

    _JSONL_INDEX.clear()
    return asyncio.run(read_databank(LocalEffects(str(ws))))[key]


def _scan_and_verify(ws: Path) -> Path:
    work = ws / C.WORK_DIR
    assert asyncio.run(C.cmd_scan(ws, work)) == 0
    assert asyncio.run(C.cmd_verify(ws, work)) == 0
    return work


def test_a_run_is_described_by_its_loop_and_its_block_words():
    (loop,) = C.runs_of(f"Text {INJECTED} text")
    assert loop["cjk"] == 70 and C.kind(loop) == "looping"
    (prose,) = C.runs_of(f"Text {GENUINE} text")
    assert C.kind(prose) == "unlooped"
    (block,) = C.runs_of(f"摘要 {GENUINE}")
    assert C.kind(block) == "bilingual block"
    assert C.runs_of("短い日本語の文です。") == [], "under MIN_CJK"


def test_scan_finds_runs_in_non_cjk_documents_only(tmp_path):
    ws = _corpus(tmp_path)
    work = ws / C.WORK_DIR
    assert asyncio.run(C.cmd_scan(ws, work)) == 0
    runs = _rows(work / "runs.jsonl")
    assert sorted(r["key"] for r in runs) == [
        "a",
        "g",
        "s",
    ], "ja tag and duplicate skipped"
    a = next(r for r in runs if r["key"] == "a")
    assert (a["page"], a["kind"], a["cjk"]) == (2, "looping", 70)
    page = (ws / "databank/markdown/a.md").read_text().split(O.PAGE_SEP)[1]
    assert page[a["start"] : a["start"] + a["chars"]].startswith("年1月21日")


def test_verify_judges_each_run_against_its_pdf_text_layer(tmp_path):
    ws = _corpus(tmp_path)
    work = _scan_and_verify(ws)
    verdicts = {r["key"]: r["verdict"] for r in _rows(work / "verified.jsonl")}
    assert verdicts == {"a": "injected", "g": "genuine", "s": "unverifiable"}


def test_mark_is_a_dry_run_unless_applied(tmp_path, capsys):
    ws = _corpus(tmp_path)
    work = _scan_and_verify(ws)
    before = (ws / "databank/markdown/a.md").read_text()
    assert asyncio.run(C.cmd_mark(ws, work, ["a"], vision=False, apply=False)) == 0
    (row,) = _rows(work / "marked.jsonl")
    assert row["applied"] is False and row["marked"][0]["cjk"] == 70
    assert (ws / "databank/markdown/a.md").read_text() == before
    assert "ocr_loops" not in _rec(ws, "a")


def test_mark_holds_the_document_for_the_ocr_loop_lane(tmp_path):
    earlier = {"status": "released", "pages": [0], "reader": "ovis-ocr2-3060"}
    ws = _corpus(tmp_path, {"a": {"ocr_loops": earlier}})
    work = _scan_and_verify(ws)
    assert asyncio.run(C.cmd_mark(ws, work, ["a"], vision=False, apply=True)) == 0
    md = (ws / "databank/markdown/a.md").read_text()
    assert INJECTED[4:] not in md and C.marker(70) in md
    assert O.marker_pages(md) == [1], "the lane's own marker"
    rec = _rec(ws, "a")
    st = rec["ocr_loops"]
    assert O.held(rec) and st["status"] == "held" and st["pages"] == [1]
    assert st["reason"] == C.HOLD_REASON and st["previous"] == earlier
    (backup,) = (ws / "databank" / "_ocr_loop_repair").glob("*_cjk/a.md")
    assert INJECTED in backup.read_text(), "the source before marking is kept"
    # a held document is left alone
    res = asyncio.run(
        C.mark(None, "a", rec, [_rows(work / "verified.jsonl")[0]], apply=True)
    )
    assert res == {"key": "a", "skip": "already held"}


def test_mark_skips_a_run_that_moved_in_the_current_markdown(tmp_path):
    ws = _corpus(tmp_path)
    work = _scan_and_verify(ws)
    p = ws / "databank/markdown/a.md"
    p.write_text(p.read_text().replace("Results. ", "Results and more. "))
    from agent.effects.local import LocalEffects

    run = next(r for r in _rows(work / "verified.jsonl") if r["key"] == "a")
    res = asyncio.run(C.mark(LocalEffects(str(ws)), "a", _rec(ws, "a"), [run], True))
    assert res == {"key": "a", "marked": [], "missed": [f"p2@{run['start']}"]}
    assert "ocr_loops" not in _rec(ws, "a")


@pytest.fixture
def reader(monkeypatch):
    from agent.actions import cloud_escalation as ce

    state = {"reply": None, "calls": []}

    async def escalate_agent(effects, prompt, **kw):
        state["calls"].append(kw)
        if state["reply"] is None:
            return ce.Escalation(ok=False, error="provider limit", limited=True)
        return ce.Escalation(ok=True, text=state["reply"])

    monkeypatch.setattr(ce, "escalate_agent", escalate_agent)
    return state


def test_vision_records_the_readers_verdict_per_run(tmp_path, reader):
    ws = _corpus(tmp_path)
    work = _scan_and_verify(ws)
    chosen = [r for r in _rows(work / "verified.jsonl") if r["key"] == "s"]
    (ws / "look.json").write_text(json.dumps(chosen))
    reader["reply"] = json.dumps({"runs": [{"run": 1, "on_page": "no", "note": "invented"}]})  # fmt: skip
    assert asyncio.run(C.cmd_vision(ws, work, str(ws / "look.json"))) == 0
    (row,) = _rows(work / "vision.jsonl")
    assert (row["key"], row["on_page"], row["note"]) == ("s", "no", "invented")
    (call,) = reader["calls"]
    assert call["purpose"] == "cjk_vision_check" and call["daily_cap"] == 60
    assert call["max_turns"] == 12 and "boss" not in call, "the reader entry (Sonnet)"
    stage = ws / ".agent" / "cjk_vision" / "s"
    assert (stage / "BRIEF.md").read_text() == C.VISION_BRIEF
    assert (stage / "page_2.png").is_file() and "RUN:" in (
        stage / "runs.md"
    ).read_text()
    # the vision stage's `no` runs are what `mark --vision` marks
    assert asyncio.run(C.cmd_mark(ws, work, ["s"], vision=True, apply=True)) == 0
    assert O.held(_rec(ws, "s"))


def test_the_vision_check_without_spend_calls_nobody(tmp_path, reader, capsys):
    """tools/spend.py: without --spend the command says what it would call and
    stops."""
    ws = _corpus(tmp_path)
    work = _scan_and_verify(ws)
    chosen = [r for r in _rows(work / "verified.jsonl") if r["key"] == "s"]
    (ws / "look.json").write_text(json.dumps(chosen))
    assert asyncio.run(C.cmd_vision(ws, work, str(ws / "look.json"), spend=False)) == 0
    assert "would call the Sonnet reader (cjk_vision_check): 1 call(s)" in (
        capsys.readouterr().out
    )
    assert reader["calls"] == [] and not (work / "vision.jsonl").exists()


def test_vision_marks_every_run_skip_when_the_reader_is_unavailable(tmp_path, reader):
    ws = _corpus(tmp_path)
    work = _scan_and_verify(ws)
    from agent.effects.local import LocalEffects

    runs = [r for r in _rows(work / "verified.jsonl") if r["key"] == "a"]
    res = asyncio.run(C.vision_check(LocalEffects(str(ws)), "a", _rec(ws, "a"), runs))
    assert [r["on_page"] for r in res] == ["skip"]
    assert res[0]["note"] == "reader unavailable: provider limit"


def test_the_command_line(tmp_path):
    a = C._parser().parse_args(["scan", "--root", str(tmp_path)])
    assert (a.command, a.root, a.dir) == ("scan", str(tmp_path), "")
    a = C._parser().parse_args(["mark", "--keys", "k1", "k2", "--vision"])
    assert (a.keys, a.vision, a.apply, a.root) == (["k1", "k2"], True, False, C.CORPUS)
    a = C._parser().parse_args(["vision", "--runs", "look.json", "--dir", "/w"])
    assert (a.runs, a.dir) == ("look.json", "/w")
    for argv in (["mark"], ["vision"], []):
        with pytest.raises(SystemExit):
            C._parser().parse_args(argv)
