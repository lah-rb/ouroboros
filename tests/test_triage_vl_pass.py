"""Single-page VL triage and the pre-OCR triage pass (operator, 2026-10-04).

Paddle no longer reads pages for triage: a general VLM on the 3060 (gemma, or
qwen3.5-9b) reads the page-one IMAGE against the corpus charter, in a pass over
the papers waiting for OCR. The same day's audit found the lane's bookings
broken two ways, both covered here: a failed read booked `content_priority`
with an empty bin, which then counted as "already judged" (1,230 papers), and
every verdict was a 3-field sidecar row, which REPLACES the paper's earlier
extraction row (113 papers lost cursors, statuses and paths).
"""

from __future__ import annotations

import json
import types

import pytest

from agent.actions import preocr_triage as pt
from agent.actions.extraction_actions import _triage_claimed
from agent.actions.scholarly_actions import read_databank
from agent.effects.mock import MockEffects


def test_parse_fit_reads_an_answer_whose_newlines_were_stripped():
    """LLMVP's vision cleaner deleted every newline from qwen/gemma answers
    (2026-10-05); an older server still will."""
    v = pt.parse_fit(
        "<think></think>FIT: yesTYPE: researchTECHNIQUE: ramanREASON: rock art."
    )
    assert v == {
        "fit": "yes",
        "type": "research",
        "technique": "raman",
        "reason": "rock art.",
    }


def test_parse_fit_ignores_the_echoed_template_and_markdown():
    assert pt.parse_fit("FIT: yes | no | unclear\nTYPE: research | review") == {}
    assert pt.parse_fit("**FIT:** Unclear.\n**REASON:** a review.") == {
        "fit": "unclear",
        "reason": "a review.",
    }
    v = pt.parse_fit("FIT: yes\n...\nFIT: no\nTYPE: Research\nTECHNIQUE: LIBS")
    assert v == {"fit": "no", "type": "research", "technique": "libs"}


@pytest.mark.parametrize(
    "parsed, verdict, bin_, prio",
    [
        ({"fit": "no", "technique": "raman"}, "off_topic", "off_topic", pt.PRIO_LOW),
        ({"fit": "yes", "technique": "raman"}, "ok", "raman", pt.PRIO_THIN_BIN),
        ({"fit": "unclear", "technique": "raman"}, "ok", "raman", pt.PRIO_NORMAL),
        ({"fit": "yes", "type": "review"}, "ok", "review", pt.PRIO_LOW),
        (
            {"fit": "yes", "type": "review", "technique": "xrd"},
            "ok",
            "xrd",
            pt.PRIO_LOW,
        ),
        ({"fit": "yes"}, "ok", "none", pt.PRIO_NORMAL),
        ({"type": "research"}, "unknown", "", pt.PRIO_NORMAL),
    ],
)
def test_fit_verdict_mapping(parsed, verdict, bin_, prio):
    v = pt.fit_verdict(parsed, "gemma-4-12b-3060-vl")
    assert (v["verdict"], v["bin"], v["priority"]) == (verdict, bin_, prio)


def test_a_bare_priority_is_not_a_verdict_and_shelves_are_exempt():
    assert not pt.has_content_verdict({"content_priority": 1, "content_bin": ""})
    assert pt.has_content_verdict({"content_priority": 1, "content_bin": "none"})
    assert pt.triage_exempt({"record_kind": "supplement"}) == "supplement"
    assert pt.triage_exempt({"binder": True}) == "preapproved"
    assert pt.triage_exempt({"curation_method": "closed_preapproved"}) == "preapproved"
    assert pt.triage_exempt({"paper_key": "k"}) == ""


def test_verdict_row_is_the_full_record_and_unknown_books_nothing():
    rec = {
        "paper_key": "k",
        "extract_progress": {"parts": 3, "next_page": 30},
        "extraction_status": "",
        "md_path": "databank/markdown/k.md",
    }
    row = pt.verdict_row(rec, "k", {"verdict": "ok", "bin": "raman", "priority": 0})
    assert row["extract_progress"] == {"parts": 3, "next_page": 30}
    assert row["md_path"] == "databank/markdown/k.md"
    assert (row["content_bin"], row["content_priority"]) == ("raman", 0)
    off = pt.verdict_row(
        rec, "k", {"verdict": "off_topic", "bin": "off_topic", "priority": 2,
                   "reason": "no", "judge": "m"}  # fmt: skip
    )
    assert off["extraction_status"] == "extract_off_topic"
    assert off["content_judge"] == "m"
    assert pt.verdict_row(rec, "k", {"verdict": "unknown"}) is None


@pytest.mark.asyncio
async def test_the_lane_rejudges_fake_verdicts_and_books_full_records(monkeypatch):
    calls: list[str] = []

    async def fake_triage(effects, key, pdf):
        calls.append(key)
        if key == "unreadable":
            return {"verdict": "unknown", "bin": "", "priority": 1, "reason": "x"}
        return {"verdict": "ok", "bin": "libs", "priority": 0, "reason": "x"}

    monkeypatch.setattr(pt, "triage_one", fake_triage)
    monkeypatch.setattr(pt, "TRIAGE_BUDGET", 10)
    databank = {
        # booked priority 1 with an empty bin by a failed read: NOT judged
        "fake": {"paper_key": "fake", "pdf_path": "p/f.pdf", "content_priority": 1,
                 "content_bin": "", "extract_progress": {"parts": 2}},  # fmt: skip
        "real": {"paper_key": "real", "pdf_path": "p/r.pdf", "content_priority": 0,
                 "content_bin": "raman"},  # fmt: skip
        "unreadable": {"paper_key": "unreadable", "pdf_path": "p/u.pdf"},
    }
    fx = MockEffects()
    out = await _triage_claimed(None, fx, databank, ["fake", "real", "unreadable"])
    assert calls == ["fake", "unreadable"]
    assert sorted(out["keep"]) == ["fake", "real", "unreadable"]
    rows = [
        json.loads(x)
        for x in fx.written_files["databank/extraction.jsonl"].splitlines()
        if x.strip()
    ]
    assert [r["paper_key"] for r in rows] == ["fake"]  # unknown booked nothing
    assert rows[0]["extract_progress"] == {"parts": 2}  # the cursor survives
    assert rows[0]["content_bin"] == "libs"


def _bank(records: list[dict]) -> dict[str, str]:
    return {"databank/papers.jsonl": "\n".join(json.dumps(r) for r in records) + "\n"}


@pytest.mark.asyncio
async def test_the_pass_judges_only_unjudged_papers_waiting_for_ocr(monkeypatch):
    base = {"access_status": "oa_pdf", "pdf_path": "pdfs/x.pdf"}
    records = [
        {**base, "paper_key": "a"},
        {**base, "paper_key": "b", "content_priority": 1, "content_bin": ""},
        {**base, "paper_key": "judged", "content_priority": 0, "content_bin": "raman"},
        {**base, "paper_key": "done", "extraction_status": "extracted"},
        {**base, "paper_key": "supp", "record_kind": "supplement"},
        {**base, "paper_key": "binder", "binder": True},
    ]
    seen: list[str] = []

    async def fake_vl(effects, key, pdf, *, model, charter):
        seen.append(key)
        assert model == "gemma-4-12b-3060-vl" and charter == "minerals"
        if key == "a":
            return {"verdict": "off_topic", "bin": "off_topic", "priority": 2,
                    "reason": "page-one fit judge: no", "judge": model}  # fmt: skip
        return {"verdict": "ok", "bin": "xrd", "priority": 1, "reason": "",
                "judge": model}  # fmt: skip

    monkeypatch.setattr(pt, "triage_page_vl", fake_vl)
    fx = MockEffects(
        files=_bank(records), mission=types.SimpleNamespace(objective="minerals")
    )
    counts = await pt.run_triage_pass(fx, model="gemma-4-12b-3060-vl")
    assert seen == ["a", "b"]
    assert counts["candidates"] == 2 and counts["exempt"] == 2
    assert counts["off_topic"] == 1 and counts["kept"] == 1 and counts["booked"] == 2
    bank = await read_databank(fx)
    assert bank["a"]["extraction_status"] == "extract_off_topic"
    assert bank["a"]["content_judge"] == "gemma-4-12b-3060-vl"
    assert bank["b"]["content_bin"] == "xrd"
    assert bank["b"]["access_status"] == "oa_pdf"  # papers side untouched


@pytest.mark.asyncio
async def test_a_dry_run_books_nothing(monkeypatch):
    async def fake_vl(effects, key, pdf, *, model, charter):
        return {"verdict": "ok", "bin": "xrd", "priority": 1, "judge": model}

    monkeypatch.setattr(pt, "triage_page_vl", fake_vl)
    fx = MockEffects(
        files=_bank(
            [{"paper_key": "a", "access_status": "oa_pdf", "pdf_path": "p.pdf"}]
        ),
        mission=types.SimpleNamespace(objective="minerals"),
    )
    counts = await pt.run_triage_pass(fx, model="m", dry_run=True)
    assert counts["judged"] == 1 and counts["booked"] == 0
    assert "databank/extraction.jsonl" not in fx.written_files


@pytest.mark.asyncio
async def test_the_pass_rescreens_the_old_lanes_off_topic_removals(monkeypatch):
    """The paddle -> muse lane's "is it geological?" rule was narrower than the
    charter; its removals are re-judged on the topic question, the kept ones
    return to the OCR queue, and a re-judged paper is never re-screened."""
    base = {"access_status": "oa_pdf", "pdf_path": "pdfs/x.pdf"}
    old = {"extraction_status": "extract_off_topic", "content_bin": "off_topic",
           "content_priority": 2, "failure_reason": "first page is not geological"}  # fmt: skip
    records = [
        {**base, "paper_key": "pending"},
        {**base, **old, "paper_key": "pigment"},
        {**base, **old, "paper_key": "cows"},
        {**base, **old, "paper_key": "rejudged", "content_judge": "gemma"},
    ]

    async def fake_vl(effects, key, pdf, *, model, charter):
        if key == "cows":
            return {"verdict": "off_topic", "bin": "off_topic", "priority": 2,
                    "reason": "page-one fit judge (m): no -- cattle", "judge": model}  # fmt: skip
        return {"verdict": "ok", "bin": "raman", "priority": 0, "reason": "",
                "judge": model}  # fmt: skip

    monkeypatch.setattr(pt, "triage_page_vl", fake_vl)
    fx = MockEffects(
        files=_bank(records), mission=types.SimpleNamespace(objective="minerals")
    )
    counts = await pt.run_triage_pass(fx, model="m")
    assert counts["candidates"] == 1 and counts["rescreen"] == 2
    assert counts["rescued"] == 1 and counts["booked"] == 3
    bank = await read_databank(fx)
    assert bank["pigment"]["extraction_status"] == ""  # back on the OCR queue
    assert bank["pigment"]["failure_reason"] == ""
    assert bank["pigment"]["content_bin"] == "raman"
    assert bank["cows"]["extraction_status"] == "extract_off_topic"
    assert bank["cows"]["failure_reason"].endswith("cattle")
    assert bank["cows"]["content_judge"] == "m"
    assert bank["rejudged"]["failure_reason"] == "first page is not geological"
    # a second pass finds nothing left to re-screen
    again = await pt.run_triage_pass(fx, model="m")
    assert again["rescreen"] == 0 and again["candidates"] == 0
    # and --no-rescreen leaves the off-topic queue alone
    fx2 = MockEffects(
        files=_bank(records), mission=types.SimpleNamespace(objective="minerals")
    )
    assert (await pt.run_triage_pass(fx2, model="m", rescreen_off_topic=False))[
        "rescreen"
    ] == 0
