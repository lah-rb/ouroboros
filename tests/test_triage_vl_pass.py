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
from agent.databank import read_databank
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
    v = pt.fit_verdict(
        parsed, "gemma-4-12b-3060-vl", frozenset({"libs", "raman", "ftir"})
    )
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

    async def fake_vl(effects, key, pdf, *, model, charter, thin_bins=frozenset()):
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
    async def fake_vl(effects, key, pdf, *, model, charter, thin_bins=frozenset()):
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

    async def fake_vl(effects, key, pdf, *, model, charter, thin_bins=frozenset()):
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


# ── the page itself, and a paper OCR'd while the pass ran ──────────────


def _judging_effects(tmp_path, answer: str):
    """A real workspace whose vision call answers `answer` and records the
    image it was shown."""
    from agent.effects.local import LocalEffects

    class Judging(LocalEffects):
        shown: list[bytes] = []

        async def run_vision(self, prompt, image_path, **kw):
            self.shown.append(open(image_path, "rb").read()[:8])
            return types.SimpleNamespace(text=answer, error="")

    return Judging(str(tmp_path))


@pytest.mark.asyncio
async def test_the_judge_reads_page_one_and_an_unreadable_file_is_corrupt(tmp_path):
    """A path bug in the render would book every paper extract_failed: page
    one of a real PDF reaches the judge as a PNG, and only a file that does
    not render is `corrupt`, booked extract_failed with the render's reason."""
    import pymupdf

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "Raman spectra of calcite", fontsize=11)
    doc.save(tmp_path / "p.pdf")
    (tmp_path / "bad.pdf").write_bytes(b"\xff\xd8\xff\xe0 a jpeg")
    fx = _judging_effects(
        tmp_path, "FIT: yes\nTYPE: research\nTECHNIQUE: raman\nREASON: r"
    )

    v = await pt.triage_page_vl(fx, "k", "p.pdf", model="m", charter="minerals")
    assert (v["verdict"], v["bin"]) == ("ok", "raman")
    assert fx.shown == [b"\x89PNG\r\n\x1a\n"]

    v = await pt.triage_page_vl(fx, "k", "bad.pdf", model="m", charter="minerals")
    assert v["verdict"] == "corrupt" and v["reason"].startswith("render failed")
    assert len(fx.shown) == 1, "the judge is not asked about a page that did not render"
    row = pt.verdict_row({"paper_key": "k"}, "k", v)
    assert row["extraction_status"] == "extract_failed"
    assert row["failure_reason"] == v["reason"]


@pytest.mark.asyncio
async def test_a_paper_ocrd_while_the_pass_ran_keeps_its_extraction(monkeypatch):
    """The pass books against a FRESH read: an off-topic verdict reached for a
    paper the OCR drain finished meanwhile is moot, never written over it."""
    from agent.databank import append_extraction_records

    fx = MockEffects(
        files=_bank(
            [{"paper_key": "a", "access_status": "oa_pdf", "pdf_path": "p.pdf"}]
        ),
        mission=types.SimpleNamespace(objective="minerals"),
    )

    async def judged_while_ocr_finished(
        effects, key, pdf, *, model, charter, thin_bins=frozenset()
    ):
        await append_extraction_records(effects, [{"paper_key": key, "extraction_status": "extracted",
                                                   "md_path": f"databank/markdown/{key}.md"}])  # fmt: skip
        return {"verdict": "off_topic", "bin": "off_topic", "priority": 2, "reason": "no", "judge": model}  # fmt: skip

    monkeypatch.setattr(pt, "triage_page_vl", judged_while_ocr_finished)
    counts = await pt.run_triage_pass(fx, model="m", book_every=1)
    assert counts["off_topic"] == 1 and counts["booked"] == 0
    assert (await read_databank(fx))["a"]["extraction_status"] == "extracted"
