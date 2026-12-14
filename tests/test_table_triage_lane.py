"""The table-triage lane (2026-10-03): accepted papers with tables wait for it
before their pack, it reads each table against its page, and the pack reads
the corrections it applied.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.actions import curation_actions as ca
from agent.actions import table_triage_actions as tl
from agent.databank import read_databank
from agent.effects.mock import MockEffects
from agent.effects.protocol import FailureKind, InferenceResult
from agent.models import FlowMeta, StepInput
from agent.actions import curate_doc as cd

TABLE = (
    "<table><tr><td>Storage</td><td>Loss</td><td></td></tr>"
    "<tr><td>SSL</td><td>9334.4</td><td>12</td></tr></table>"
)
FIXED = (
    "<table><tr><td>Sample</td><td>Storage</td><td>Loss</td></tr>"
    "<tr><td>SSL</td><td>9334.4</td><td>12</td></tr></table>"
)
MD = (
    "# Paper\n\nIntro on page one."
    + tl.PAGE_SEP
    + "Table 1.\n\n"
    + TABLE
    + "\n\nAfter."
)


@pytest.fixture(autouse=True)
def _env(monkeypatch, _table_triage_gate_off):
    # the suite runs with the gate off (conftest); this module tests it on
    monkeypatch.delenv("OUROBOROS_TABLE_TRIAGE", raising=False)
    monkeypatch.delenv("OUROBOROS_DISABLE_LANES", raising=False)
    tl._TRIAGE_CLAIMS.clear()
    yield
    tl._TRIAGE_CLAIMS.clear()


def _rec(**kw) -> dict:
    return {
        "paper_key": "p",
        "title": "T",
        "extraction_status": "extracted",
        "figure_count": 0,
        "review_status": "accepted",
        "pack_status": "",
        "pdf_path": "pdfs/p.pdf",
        **kw,
    }


class _Vision(MockEffects):
    """MockEffects with a scripted vision path and a real working directory."""

    def __init__(self, root, answers, **kw):
        super().__init__(**kw)
        self.working_directory = str(root)
        self.answers = list(answers)
        self.vision_calls = []

    async def run_vision(self, prompt, image_path, **kw):
        self.vision_calls.append((image_path, kw))
        a = self.answers.pop(0) if self.answers else ""
        if isinstance(a, InferenceResult):
            return a
        return SimpleNamespace(text=a, error=None)


def _failed(error: str, failure: FailureKind) -> InferenceResult:
    """A failed vision call as the effects layer returns it."""
    return InferenceResult(
        text="", tokens_generated=0, finished=False, error=error, failure=failure
    )


def _pdf(root, pages: int) -> None:
    import pymupdf

    (root / "pdfs").mkdir(exist_ok=True)
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"page {i + 1}")
    doc.save(root / "pdfs" / "p.pdf")


def _files(rec: dict) -> dict:
    """The databank as production splits it: extraction-owned fields live in
    extraction.jsonl (append_records keeps them out of papers.jsonl)."""
    from agent.databank import EXTRACTION_OWNED_FIELDS

    ext = {k: v for k, v in rec.items() if k in EXTRACTION_OWNED_FIELDS}
    pap = {k: v for k, v in rec.items() if k not in EXTRACTION_OWNED_FIELDS}
    pap["paper_key"] = rec["paper_key"]
    return {
        "databank/papers.jsonl": json.dumps(pap) + "\n",
        "databank/extraction.jsonl": json.dumps({"paper_key": rec["paper_key"], **ext})
        + "\n",
    }


def _fx(tmp_path, answers, md=MD, pages=2, rec=None) -> _Vision:
    _pdf(tmp_path, pages)
    return _Vision(
        tmp_path,
        answers,
        files={**_files(rec or _rec()), "databank/markdown/p.md": md},
    )


def _si(fx) -> StepInput:
    return StepInput(
        context={},
        params={},
        inputs={},
        meta=FlowMeta(flow_name="table_triage_drain", step_id="drain"),
        effects=fx,
    )


# ── pure parts ────────────────────────────────────────────────────────


def test_doc_tables_take_their_page_from_the_chunk():
    tables = tl.doc_tables(MD)
    assert [(t["index"], t["page"]) for t in tables] == [(0, 2)]


def test_corrections_overlay_only_a_table_that_is_unchanged():
    side = {
        "tables": [{"index": 0, "sha": tl._sha(TABLE), "apply": True, "html": FIXED}]
    }
    assert FIXED in tl.apply_corrections(
        MD, side
    ) and TABLE not in tl.apply_corrections(MD, side)
    stale = {"tables": [{"index": 0, "sha": "0" * 16, "apply": True, "html": FIXED}]}
    assert tl.apply_corrections(MD, stale) == MD, "the doc changed since: keep the OCR"
    kept = {"tables": [{"index": 0, "sha": tl._sha(TABLE), "apply": False, "html": ""}]}
    assert tl.apply_corrections(MD, kept) == MD


def test_the_pack_waits_only_while_the_lane_is_on(monkeypatch):
    rec = _rec()
    assert tl.awaiting_table_triage(rec) and not ca._curation_pending(rec)
    assert ca._pack_waiting(rec), "still work for the completion checks"
    for status in ("done", "no_tables", "skipped"):
        assert ca._curation_pending({**rec, "table_triage_status": status})
    assert not tl.awaiting_table_triage({**rec, "pack_status": "packed"})
    assert not tl.awaiting_table_triage({**rec, "record_kind": "supplement"})
    assert not tl.awaiting_table_triage({**rec, "review_status": ""})
    monkeypatch.setenv("OUROBOROS_DISABLE_LANES", "ocr,table_triage")
    assert ca._curation_pending(rec), "lane off: the gate opens with it"
    monkeypatch.setenv("OUROBOROS_DISABLE_LANES", "")
    monkeypatch.setenv("OUROBOROS_TABLE_TRIAGE", "0")
    assert ca._curation_pending(rec)


def test_a_lingual_paper_awaiting_translation_is_pack_waiting_too():
    rec = _rec(extraction_status="extract_lingual", table_triage_status="no_tables")
    assert not ca._curation_pending(rec) and ca._pack_waiting(rec)


# ── the lane ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_round_corrects_the_table_and_releases_the_pack(tmp_path):
    answer = "VERDICT: fixed\nPROBLEMS:\n- header lost 'Sample'\nTABLE:\n" + FIXED
    fx = _fx(tmp_path, [answer])
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "done"
    image, kw = fx.vision_calls[0]
    assert image.endswith("_p2.png"), "the table's own page"
    assert kw["effort"] == 50  # "medium" by the fixed table (2026-12-04)
    side = json.loads((await fx.read_file("databank/table_triage/p.json")).content)
    e = side["tables"][0]
    assert e["apply"] and e["html"] == FIXED and e["numbers"] == "structure-only"
    rec = (await read_databank(fx))["p"]
    assert (
        rec["table_triage_status"] == "done" and rec["table_triage"]["corrected"] == 1
    )
    assert ca._curation_pending(rec), "pack-eligible again"
    doc = await cd.raw_curator_doc(fx, "p")
    assert FIXED in doc and TABLE not in doc
    raw = await cd.raw_curator_doc(fx, "p", corrected=False)
    assert TABLE in raw, "the window repair reads the booked form"
    assert not list((tmp_path / "databank" / "_table_triage").glob("*.png"))


@pytest.mark.asyncio
async def test_an_empty_answer_is_read_again(tmp_path):
    fx = _fx(tmp_path, ["", "", "VERDICT: ok"])
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert len(fx.vision_calls) == 3
    assert out.result["outcomes"][0]["outcome"] == "done"
    side = json.loads((await fx.read_file("databank/table_triage/p.json")).content)
    assert side["tables"][0]["verdict"] == "ok" and not side["tables"][0]["apply"]


@pytest.mark.asyncio
async def test_degenerate_reads_give_up_after_two_and_keep_the_ocr(tmp_path):
    loop = _failed(
        "GraphQL errors: cycle period 8 x 12 (aborted after 463 generated tokens)",
        FailureKind.DEGENERATE,
    )
    fx = _fx(tmp_path, [loop])
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "0/1 tables"
    fx.answers = [loop]
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "done"
    rec = (await read_databank(fx))["p"]
    assert (
        rec["table_triage_status"] == "done" and rec["table_triage"]["corrected"] == 0
    )


@pytest.mark.asyncio
async def test_a_detokenization_abort_spends_a_read_like_any_loop(tmp_path):
    """class-audit-textmatch-6: the server aborts a degenerate stream whose
    bytes do not decode as "detokenization failed"; the effects layer called it
    degenerate, but the lane re-matched the text against curation's list,
    which lacked it, and ended the round as a transport fault -- the table came
    back every round instead of spending its two reads."""
    detok = _failed(
        "GraphQL errors: detokenization failed: invalid continuation byte "
        "(aborted after 12 generated tokens)",
        FailureKind.DEGENERATE,
    )
    fx = _fx(tmp_path, [detok])
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "0/1 tables"
    side = json.loads((await fx.read_file("databank/table_triage/p.json")).content)
    assert side["tables"][0]["errors"] == 1, "the read was spent on the table"


@pytest.mark.asyncio
async def test_a_transport_fault_spends_nothing(tmp_path):
    fx = _fx(
        tmp_path,
        [_failed("Connection error: server unreachable", FailureKind.TRANSPORT)],
    )
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "0/1 tables"
    side = json.loads((await fx.read_file("databank/table_triage/p.json")).content)
    assert side["tables"] == [], "nothing recorded against the table"


@pytest.mark.asyncio
async def test_no_tables_and_a_bad_page_map_release_the_pack_at_once(tmp_path):
    fx = _fx(tmp_path, [], md="# Paper\n\nNo tables here.")
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "no tables"
    assert (await read_databank(fx))["p"]["table_triage_status"] == "no_tables"

    tl._TRIAGE_CLAIMS.clear()
    fx = _fx(tmp_path, [], pages=5)  # 2 markdown pages vs a 5-page PDF
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"].startswith("skipped (page map")
    assert (await read_databank(fx))["p"]["table_triage_status"] == "skipped"
    assert fx.vision_calls == [], "a guessed page is never read"


@pytest.mark.asyncio
async def test_a_round_books_the_tables_it_read_as_its_work_units(tmp_path):
    """Tables read are the balancer's unit for this drain; the flow returns
    the summary's work_units and the worker pool records it."""
    fx = _fx(tmp_path, ["VERDICT: ok"])
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["read"] == 1 and out.result["work_units"] == 1
    assert out.context_updates["table_triage_summary"]["work_units"] == 1

    tl._TRIAGE_CLAIMS.clear()
    fx = _fx(tmp_path, [], md="# Paper\n\nNo tables here.")
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["work_units"] == 0


@pytest.mark.asyncio
async def test_a_sliced_paper_reads_each_table_on_its_own_pdf_page(tmp_path):
    # a pre-OCR slice OCR'd PDF pages 3 and 7 of 9: markdown page 2 is PDF page 7
    rec = _rec(pdf_slice={"applied": True, "pages": 9, "md_pages": [[3, 3], [7, 7]]})
    fx = _fx(tmp_path, ["VERDICT: ok"], pages=9, rec=rec)
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "done"
    assert fx.vision_calls[0][0].endswith("_p7.png")


@pytest.mark.asyncio
async def test_a_cut_documents_tables_are_read_on_their_pages_in_the_original(tmp_path):
    """A chapter cut drops the pages of what it removed, so the cut text's
    page numbers are not the PDF's: each kept table is shown the page it holds
    in the pre-cut original. A table the original does not hold is shown no
    page at all (a guessed page would let the model "fix" its numbers from
    another table)."""
    other = TABLE.replace("SSL", "LSS")
    cut = "# Paper\n\nIntro." + tl.PAGE_SEP + "Table 1.\n\n" + TABLE + "\n\n" + other
    original = tl.PAGE_SEP.join(
        ["# Paper\n\nIntro.", "A chapter the cut removed.", "Table 1.\n\n" + TABLE]
    )
    rec = _rec(chapter_cut={"provenance": "databank/chapter_cuts/p.json"})
    fx = _fx(tmp_path, ["VERDICT: ok"], md=cut, pages=3, rec=rec)
    fx._files["databank/markdown/_chapter_cut/p.md"] = original
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "done"
    assert [image for image, _ in fx.vision_calls] == [
        str(tmp_path / "databank" / "_table_triage" / "p_p3.png")
    ]
    side = json.loads((await fx.read_file("databank/table_triage/p.json")).content)
    unplaced = next(e for e in side["tables"] if e["index"] == 1)
    assert (unplaced["verdict"], unplaced["page"]) == ("unparsed", 0)


@pytest.mark.asyncio
async def test_the_lanes_idle_when_the_gate_is_off(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_TABLE_TRIAGE", "0")
    fx = _fx(tmp_path, ["VERDICT: ok"])
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["reason"] == "disabled" and fx.vision_calls == []


@pytest.mark.asyncio
async def test_booking_a_deferred_pack_keeps_the_review_and_an_owed_repack():
    from agent.actions.curation_actions import action_curate_book_result

    for before, after in (("", ""), ("needs_repack", "needs_repack")):
        fx = MockEffects(files=_files(_rec(pack_status=before)))
        state = {
            "paper_key": "p",
            "review": {"status": "accepted", "summary": "s"},
            "pack": {
                "status": "awaiting_table_triage",
                "reason": "waits",
                "attempts": 0,
            },
        }
        await action_curate_book_result(
            StepInput(effects=fx, context={"curate_state": state})
        )
        rec = (await read_databank(fx))["p"]
        assert rec["review_status"] == "accepted" and rec["pack_status"] == after

    fx = MockEffects(files=_files(_rec()))
    state = {
        "paper_key": "p",
        "review": {"status": "accepted", "summary": "s"},
        "pack": {"status": "awaiting_translation", "reason": "x", "attempts": 0},
        "table_triage_status": "no_tables",
    }
    await action_curate_book_result(
        StepInput(effects=fx, context={"curate_state": state})
    )
    assert (await read_databank(fx))["p"]["table_triage_status"] == "no_tables"


@pytest.mark.parametrize(
    "md,pack_status,triage_status,turns",
    [
        (MD, "awaiting_table_triage", None, 1),
        ("# Paper\n\nThe Raman band sits at 465 cm-1.", "packed", "no_tables", 2),
    ],
    ids=["tables_wait", "no_tables_pack"],
)
@pytest.mark.asyncio
async def test_a_paper_accepted_this_round_waits_for_its_tables(
    md, pack_status, triage_status, turns
):
    """Selection cannot see a verdict reached inside the round, so the round
    itself holds the pack of a paper it just accepted while its doc has
    tables (one turn: the review); a doc with none is marked `no_tables`
    and packs at once. (Disabling the wait left the suite green, 2026-12-13
    audit.)"""
    rec = _rec(review_status="")
    fx = MockEffects(
        files={**_files(rec), "databank/markdown/p.md": md},
        pool_health={"kvPoolTokens": 65536},
        inference_responses=[
            json.dumps({"verdict": "accept", "summary": "ok", "issues": []}),
            json.dumps({"raman_band_cm1": 465}),
        ],
    )
    state = await ca._curate_stateless(fx, "p", md, rec=rec)
    assert state["review"]["status"] == "accepted"
    assert state["pack"]["status"] == pack_status
    assert state.get("table_triage_status") == triage_status
    assert len([c for c in fx.calls if c.method == "run_inference"]) == turns


@pytest.mark.asyncio
async def test_papers_with_the_fewest_tables_go_first(tmp_path):
    many = MD + tl.PAGE_SEP + TABLE + "\n\n" + TABLE
    files = {}
    for key, md in (("big", many), ("small", MD), ("none", "# No tables")):
        rec = _rec(paper_key=key)
        for k, v in _files(rec).items():
            files[k] = files.get(k, "") + v
        files[f"databank/markdown/{key}.md"] = md
    fx = MockEffects(files=files)
    db = await read_databank(fx)
    order = [await tl.select_paper(fx, db) for _ in range(3)]
    assert order == ["none", "small", "big"]


@pytest.mark.asyncio
async def test_the_lane_runs_through_child_effects_as_the_mission_does(tmp_path):
    """Live 2026-10-03: ChildEffects.run_vision did not accept `reasoning`, so
    every round raised TypeError -- the mock above takes any keyword. The
    keyword is `effort` since 2026-12-04; the same break would recur."""
    from agent.effects.child import ChildEffects

    answer = "VERDICT: fixed\nPROBLEMS:\n- header lost 'Sample'\nTABLE:\n" + FIXED
    base = _fx(tmp_path, [answer])
    fx = ChildEffects(base, branch="lane:table_triage")
    out = await tl.action_table_triage_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "done"
    assert base.vision_calls[0][1]["effort"] == 50
