"""agent/actions/pdf_slice.py: oversize stage B -- a long PDF sliced before OCR (operator, 2026-10-12)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.actions import pdf_slice as ps
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult

SEP = ps.PAGE_SEP


def _pdf(path: Path, pages: int) -> None:
    import pymupdf

    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text(
            (72, 72), f"Chapter {i // 20 + 1}. Raman spectra of calcite, page {i + 1}."
        )
    doc.save(str(path))


# ── the plan ──────────────────────────────────────────────────────────


def test_parse_pad_and_ranges():
    p = ps.parse_slice(
        'note {"verdict": "cut", "keep_pages": [[5, 8], [20, 20]], "dataset_pages": [[30, 31]], "notes": "n"}'
    )
    assert (
        p["verdict"] == "cut"
        and p["keep"] == {5, 6, 7, 8, 20}
        and p["dataset"] == {30, 31}
    )
    assert ps.parse_slice("no json here") is None
    assert ps.padded({1, 20}, 2, 21) == {1, 2, 3, 18, 19, 20, 21}
    assert ps.to_ranges({1, 2, 3, 7, 9, 10}) == [[1, 3], [7, 7], [9, 10]]
    assert ps.from_ranges([[1, 3], [7, 7]]) == {1, 2, 3, 7}


def test_only_confident_single_works_and_collection_articles_are_sliced():
    high = {"action": "ocr", "fit": "yes", "confidence": "high", "kind": "single"}
    assert ps.slice_mode({}, high) == "slice"
    assert (
        ps.slice_mode({}, {**high, "confidence": "medium"}) == ""
    )  # borderline: OCR whole
    assert ps.slice_mode({}, {**high, "fit": "unclear"}) == ""
    assert (
        ps.slice_mode({}, {"action": "collection_item", "kind": "collection"})
        == "article"
    )
    assert ps.slice_mode({"pdf_slice": {"applied": False}}, high) == ""  # asked once
    assert (
        ps.slice_mode({"extract_progress": {"parts": [{}]}}, high) == ""
    )  # under way: no slice


def _plan(tmp_path, reply, pages=200):
    _pdf(tmp_path / "d.pdf", pages)
    fx = MockEffects(inference_responses=[reply])
    return (
        asyncio.run(
            ps.plan(
                fx,
                pdf_abs=str(tmp_path / "d.pdf"),
                title="T",
                charters="C",
                mode="slice",
            )
        ),
        fx,
    )


def test_a_plan_is_padded_and_applied(tmp_path):
    p, fx = _plan(
        tmp_path,
        json.dumps(
            {"verdict": "cut", "keep_pages": [[20, 40]], "dataset_pages": [[150, 155]]}
        ),
    )
    assert p["ok"] and p["applied"]
    # padded 4 both ways, plus the title pages; the dataset is padded too
    assert p["keep"] == [[1, 3], [16, 44]] and p["dataset"] == [[146, 159]]
    assert p["pages_ocr"] == 3 + 29 + 14
    sent = fx.calls_to("run_inference")[0]
    assert sent.args["config_overrides"]["model"] == "boss-sonnet"


def test_an_article_opens_on_its_own_title_page(tmp_path):
    _pdf(tmp_path / "d.pdf", 300)
    fx = MockEffects(
        inference_responses=[json.dumps({"verdict": "cut", "keep_pages": [[100, 120]]})]
    )
    p = asyncio.run(ps.plan(fx, pdf_abs=str(tmp_path / "d.pdf"), title="A Raman study", charters="C",
                            mode="article"))  # fmt: skip
    # one page ahead, not four into the last article
    assert p["applied"] and p["keep"] == [[99, 124]]


def test_a_plan_that_keeps_almost_everything_or_doubts_is_not_applied(tmp_path):
    p, _ = _plan(tmp_path, json.dumps({"verdict": "cut", "keep_pages": [[1, 190]]}))
    assert p["ok"] and not p["applied"] and "OCR whole" in p["why_not"]
    p, _ = _plan(tmp_path, json.dumps({"verdict": "unsure", "keep_pages": [[1, 20]]}))
    assert p["ok"] and not p["applied"]
    p, _ = _plan(tmp_path, "I cannot plan this.")
    assert not p["ok"]  # nothing parsed: books nothing


def test_segments_never_cross_a_cut():
    rec = {
        "pdf_slice": {
            "applied": True,
            "pages": 120,
            "keep": [[1, 10], [51, 60]],
            "dataset": [[100, 105]],
        }
    }
    r = ps.extract_ranges(rec)
    assert r == [(0, 10), (50, 60), (99, 105)]
    assert ps.next_segment(r, 0, 25) == (0, 10)
    assert ps.next_segment(r, 10, 25) == (50, 60)
    assert ps.next_segment(r, 60, 4) == (99, 103)
    assert ps.next_segment(r, 105, 25) is None
    assert ps.pages_left(rec, 0) == 26 and ps.pages_left(rec, 55) == 11
    assert ps.extract_ranges({"pdf_slice": {"applied": False}}) is None


# ── extraction: only the slice is OCR'd, and the markdown keeps a page map ──


@pytest.mark.asyncio
async def test_a_sliced_paper_is_ocrd_only_on_its_ranges(tmp_path):
    from agent.actions import extraction_actions as ea
    from agent.actions.extraction_actions import action_extract_pdf_batch
    from agent.databank import read_databank
    from agent.models import FlowMeta, StepInput

    wd = tmp_path / "ws"
    (wd / "databank" / "markdown").mkdir(parents=True)
    rec = {"paper_key": "t", "access_status": "oa_pdf", "pdf_path": "pdfs/t.pdf", "title": "A thesis",
           "pdf_slice": {"applied": True, "pages": 120, "keep": [[1, 10], [51, 60]], "dataset": [[100, 105]],
                         "notes": "kept the Raman chapter"}}  # fmt: skip
    fx = MockEffects(files={"databank/papers.jsonl": json.dumps(rec) + "\n"})
    # the spectra mission's staging: the sibling corpus beside the workspace
    staging = "../mineral-refs/_dataset_staging"
    fx._state["mission"] = SimpleNamespace(
        config=SimpleNamespace(dataset_staging_dir=staging)
    )
    ran = []

    async def tool(command, working_dir=None, timeout=30):
        a, b = map(int, command[command.index("--page-range") + 1].split(":"))
        ran.append((a, b))
        md = f"markdown/t.part_{a:04d}.md"
        (wd / "databank" / md).write_text(
            SEP.join(f"Text of PDF page {p + 1}." for p in range(a, b))
        )
        rep = {"paper_key": "t", "md_path": md, "total_pages": 120, "page_range": [a, b], "pages": b - a,
               "verified_pages": b - a, "unverified_pages": 0, "numeric_match_rate": 0.95,
               "span_pass_rate": 0.9, "max_repeat_words": 0, "figures_kept": 0, "error": ""}  # fmt: skip
        return CommandResult(
            return_code=0, stdout=json.dumps(rep), stderr="", command="x"
        )

    fx.run_command = tool
    si = StepInput(context={}, params={}, meta=FlowMeta(flow_name="ocr_drain", step_id="t"), effects=fx,
                   inputs={"paper_keys": ["t"], "working_directory": str(wd)})  # fmt: skip
    await action_extract_pdf_batch(si)
    assert ran == [
        (0, 10),
        (50, 60),
        (99, 105),
    ], ran  # nothing outside the slice reached the OCR
    md = (wd / "databank" / "markdown" / "t.md").read_text()
    pages = md.split(SEP)
    assert len(pages) == 26  # one markdown page per OCR'd PDF page
    assert pages[0] == "Text of PDF page 1."
    assert (
        pages[10].startswith("[Pages 11-50 of the PDF omitted")
        and "Text of PDF page 51." in pages[10]
    )
    assert (
        pages[20].startswith("[Pages 61-99 of the PDF omitted")
        and "moved to the dataset staging" in pages[20]
    )
    assert "[Pages 106-120 of the PDF omitted" in pages[-1]
    staged = tmp_path / "mineral-refs" / "_dataset_staging" / "t"
    assert (
        (staged / "pages_0100-0105.md").read_text().startswith("Text of PDF page 100.")
    )
    prov = json.loads((wd / "databank" / "pdf_slices" / "t.json").read_text())
    assert prov["md_pages"] == [[1, 10], [51, 60], [100, 105]]
    bank = await read_databank(fx)
    assert bank["t"]["extraction_status"] == "extracted"
    assert bank["t"]["pdf_slice"]["md_pages"] == [[1, 10], [51, 60], [100, 105]]
    # table triage reads that map
    assert ps.md_page_map(bank["t"], 26)[10] == 51
    assert (
        ea._pages_remaining({**rec, "extract_progress": {"next_page": 55}}, str(wd))
        == 11
    )


# ── the claim-time handoff: the screen's confident verdict is sliced in the same row ──


def _screened(tmp_path, replies, recs):
    from tests.conftest import MINIMAL_CHARTERS as charters

    db = {}
    for i, extra in enumerate(recs):
        _pdf(tmp_path / f"p{i}.pdf", 200)
        db[f"k{i}"] = {"paper_key": f"k{i}", "title": f"Paper {i}", "pdf_path": f"p{i}.pdf",
                       "access_status": "oa_pdf", **extra}  # fmt: skip
    fx = MockEffects(
        files={".agent/charters.yaml": charters}, inference_responses=replies
    )
    return fx, db


def _rows(fx) -> dict:
    raw = fx._files.get("databank/extraction.jsonl", "")
    return {
        r["paper_key"]: r
        for r in (json.loads(x) for x in raw.splitlines() if x.strip())
    }


SCREEN = "CHARTER: raman\nFIT: yes\nCONFIDENCE: {conf}\nKIND: single\nRECORD: same\nLANGUAGE: english\nREASON: r"
CUT = json.dumps(
    {
        "verdict": "cut",
        "keep_pages": [[20, 60]],
        "dataset_pages": [],
        "notes": "the Raman chapter",
    }
)


def test_a_confident_screen_is_sliced_and_both_verdicts_book_in_one_row(tmp_path):
    from agent.actions import long_doc_screen as lds

    fx, db = _screened(
        tmp_path,
        [SCREEN.format(conf="high"), CUT, SCREEN.format(conf="medium")],
        [{}, {}],
    )
    out = asyncio.run(lds.screen_claimed(fx, db, ["k0", "k1"], str(tmp_path)))
    assert out["keep"] == ["k0", "k1"] and out["counts"]["sliced"] == 1
    rows = _rows(fx)
    assert (
        rows["k0"]["long_screen"]["action"] == "ocr"
        and rows["k0"]["pdf_slice"]["applied"]
    )
    assert rows["k0"]["pdf_slice"]["keep"] == [[1, 3], [16, 64]]
    assert "pdf_slice" not in rows["k1"]  # borderline: OCR'd whole, never asked
    assert len(fx.calls_to("run_inference")) == 3


def test_a_verdict_booked_before_stage_b_is_sliced_at_its_next_claim(tmp_path):
    from agent.actions import long_doc_screen as lds

    before = {
        "long_screen": {
            "action": "ocr",
            "fit": "yes",
            "confidence": "high",
            "kind": "single",
        }
    }
    fx, db = _screened(tmp_path, [CUT], [before])
    asyncio.run(lds.screen_claimed(fx, db, ["k0"], str(tmp_path)))
    row = _rows(fx)["k0"]
    assert row["pdf_slice"]["applied"] and row["long_screen"] == before["long_screen"]


def test_a_limited_slice_books_the_screen_alone_and_stops_the_round(tmp_path):
    from agent.actions import long_doc_screen as lds

    fx, db = _screened(
        tmp_path, [SCREEN.format(conf="high"), "You've hit your usage limit"], [{}, {}]
    )
    out = asyncio.run(lds.screen_claimed(fx, db, ["k0", "k1"], str(tmp_path)))
    assert out["keep"] == ["k0", "k1"]
    rows = _rows(fx)
    assert (
        rows["k0"]["long_screen"]["action"] == "ocr" and "pdf_slice" not in rows["k0"]
    )
    assert (
        "k1" not in rows and len(fx.calls_to("run_inference")) == 2
    )  # asked again next claim


def test_without_a_staging_dir_dataset_pages_stay_in_the_text(tmp_path):
    """The staging is the mission's (config.dataset_staging_dir): a mission
    naming none moves nothing out of the corpus text and stages nothing."""
    wd = tmp_path / "ws"
    (wd / "databank" / "markdown").mkdir(parents=True)
    (wd / "databank" / "markdown" / "t.part.md").write_text(
        SEP.join(f"Text of PDF page {p}." for p in (1, 2, 3))
    )
    rec = {
        "pdf_slice": {
            "applied": True,
            "pages": 3,
            "keep": [[1, 2]],
            "dataset": [[3, 3]],
        }
    }
    parts = [{"range": [0, 3], "md_path": "markdown/t.part.md"}]
    md = ps.assemble(str(wd), "t", parts, rec, "T")
    assert md.split(SEP)[2] == "Text of PDF page 3." and "dataset staging" not in md
    assert not (tmp_path / "mineral-refs").exists()
    md = ps.assemble(str(wd), "t", parts, rec, "T", staging_dir=str(tmp_path / "st"))
    assert "moved to the dataset staging" in md.split(SEP)[2]
    assert (tmp_path / "st" / "t" / "pages_0003-0003.md").exists()


def test_a_part_that_lost_its_page_separators_books_no_page_map(tmp_path):
    """The OCR of a part did not keep one chunk per page: its text is kept
    once, in order, under the part's first page, so the slice can no longer
    say which PDF page each markdown page is. It must not claim one: table
    triage would render every table of the part from its FIRST page and let
    the model "fix" numbers from the wrong image. Without the map the paper is
    skipped by table triage as a page-map mismatch, the safe side."""
    wd = tmp_path / "ws"
    (wd / "databank" / "markdown").mkdir(parents=True)
    (wd / "databank" / "markdown" / "t.part.md").write_text(
        "Pages one to three, run together."
    )
    rec = {"pdf_slice": {"applied": True, "pages": 3, "keep": [[1, 3]]}}
    parts = [{"range": [0, 3], "md_path": "markdown/t.part.md"}]
    md = ps.assemble(str(wd), "t", parts, rec, "T")
    assert md.count("Pages one to three, run together.") == 1
    assert ps.md_page_map(rec, md.count(SEP) + 1) is None
    prov = json.loads((wd / "databank" / "pdf_slices" / "t.json").read_text())
    assert ps.md_page_map({"pdf_slice": prov}, md.count(SEP) + 1) is None
