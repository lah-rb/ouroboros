"""agent/actions/ocr_loop_actions.py: the OCR-loop repair as a pipeline lane, and what a release re-arms
(2026-10-16: the operator put the repairs into the scraper pipeline)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from agent import ocr_loops as O
from agent.actions import ocr_loop_actions as M

MARK = "*[degenerate OCR run collapsed: 120 repeated words of 'the case is' — content at this location was not read]*"
PAGE = f"The calcite band sits at 1086 cm-1 in every sample. The case is {MARK} and the aragonite band follows at 1085 cm-1 here."  # fmt: skip
BACKUP = "The calcite band sits at 1086 cm-1 in every sample. Dolomite shows its band at 1097 cm-1 instead. And the aragonite band follows at 1085 cm-1 here."  # fmt: skip


def _ws(tmp_path: Path, rec: dict, *, en: str = "") -> Path:
    import pymupdf

    from agent.databank import _JSONL_INDEX

    _JSONL_INDEX.clear()
    db = tmp_path / "databank"
    (db / "markdown").mkdir(parents=True)
    (db / "pdfs").mkdir()
    md = O.PAGE_SEP.join(["Front page text of the paper.", PAGE])
    (db / "markdown" / "k.md").write_text(md, encoding="utf-8")
    if en:
        (db / "markdown" / "k.en.md").write_text(en, encoding="utf-8")
    pdf = pymupdf.open()
    for _ in range(2):
        pdf.new_page()
    pdf.save(str(db / "pdfs" / "k.pdf"))
    base = {"paper_key": "k", "title": "K", "md_path": "databank/markdown/k.md", "pdf_path": "databank/pdfs/k.pdf",
            "extraction_status": "extracted", "ocr_loops": {"status": "held", "pages": [1], "markers": 1}}  # fmt: skip
    from agent.databank import EXTRACTION_OWNED_FIELDS

    full = {**base, **rec}
    (db / "papers.jsonl").write_text(json.dumps(full) + "\n")
    ext = {
        k: v
        for k, v in full.items()
        if k in EXTRACTION_OWNED_FIELDS or k == "paper_key"
    }
    (db / "extraction.jsonl").write_text(json.dumps(ext) + "\n")
    return tmp_path


def _fx(ws: Path):
    from agent.effects.local import LocalEffects

    return LocalEffects(str(ws))


def _rec(ws: Path) -> dict:
    from agent.databank import _JSONL_INDEX, read_databank

    _JSONL_INDEX.clear()
    return asyncio.run(read_databank(_fx(ws)))["k"]


@pytest.fixture
def reader_and_judge(monkeypatch):
    """The box's OvisOCR2 read and the Sonnet judge, faked: the judge finds every place complete."""
    from agent.actions import cloud_escalation as ce

    calls = {"reads": 0, "judged": 0}

    def read_page(endpoint, png, model):
        calls["reads"] += 1
        return BACKUP

    async def escalate_agent(effects, prompt, **kw):
        calls["judged"] += 1
        brief = (Path(kw["working_dir"]) / "repair.md").read_text()
        n = brief.count("### Place")
        return ce.Escalation(ok=True, text=json.dumps({"places": [
            {"place": i + 1, "verdict": "complete", "loop_kind": "real_loop", "note": ""} for i in range(max(n, 1))]}))  # fmt: skip

    monkeypatch.setattr(M, "read_page", read_page)
    monkeypatch.setattr(ce, "escalate_agent", escalate_agent)
    return calls


def test_the_prompt_is_ovis_official_prompt():
    # A copy of the OCR backup bench's prompt (dev/ocr_backup_bench/ovis_prompt.txt).
    official = Path(__file__).resolve().parent / "data" / "ovis_prompt.txt"
    assert M.PROMPT == "\n" + official.read_text().strip()


def test_selection_follows_the_approved_order_and_skips_claims_and_reader_failures():
    held = {"ocr_loops": {"status": "held"}}
    db = {
        "z_other": {**held, "review_status": "denied", "deny_category": "corpus_fit"},
        "y_packed": {**held, "review_status": "accepted", "pack_status": "packed"},
        "x_damage": {
            **held,
            "review_status": "denied",
            "deny_category": "extraction_damage",
        },
        "w_new": {**held},
        "v_released": {"ocr_loops": {"status": "released"}},
    }
    assert M.select(db, set()) == "w_new"
    assert M.select(db, {"w_new"}) == "x_damage"
    M._READER_FAILED["x_damage"] = 1000.0
    try:
        assert M.select(db, {"w_new"}, now=1000.0 + 60) == "y_packed"
        assert M.select(db, {"w_new"}, now=1000.0 + M.READER_RETRY_S + 1) == "x_damage"
    finally:
        M._READER_FAILED.clear()


def test_a_released_packed_paper_is_queued_for_a_repack(tmp_path, reader_and_judge):
    ws = _ws(tmp_path, {"review_status": "accepted", "pack_status": "packed"})
    res = asyncio.run(M.repair_one(_fx(ws), "k", _rec(ws)))
    assert res["outcome"] == "released" and res["repack"] == "needs_repack"
    md = (ws / "databank" / "markdown" / "k.md").read_text()
    assert (
        O.MARKER_RE.search(md) is None and "Dolomite shows its band at 1097 cm-1" in md
    )
    rec = _rec(ws)
    assert (
        rec["pack_status"] == "needs_repack"
        and rec["ocr_loops"]["status"] == "released"
    )
    assert rec["ocr_loops"]["repack_queued_at"] and not O.held(rec)
    (backup,) = (ws / "databank" / "_ocr_loop_repair").glob("*/k.md")
    assert MARK in backup.read_text(), "the original is kept"


def test_a_release_releases_the_hold_before_it_queues_the_repack(
    tmp_path, reader_and_judge
):
    """The two-file order of `book_release`: the extraction row releases the
    hold first, then the papers row arms the work owed, so no lane sees owed
    work on a document still held. A crash between them leaves the repaired
    document released and its pack as it was."""
    from agent.databank import DATABANK_PATH, EXTRACTION_PATH
    from tests.conftest import RecordingEffects, WriteCrash

    ws = _ws(tmp_path, {"review_status": "accepted", "pack_status": "packed"})
    fx = RecordingEffects(_fx(ws))
    assert asyncio.run(M.repair_one(fx, "k", _rec(ws)))["outcome"] == "released"
    assert fx.writes == [
        ("append_file", EXTRACTION_PATH),
        ("append_file", DATABANK_PATH),
    ]

    ws2 = _ws(
        tmp_path / "again", {"review_status": "accepted", "pack_status": "packed"}
    )
    fx = RecordingEffects(_fx(ws2), crash_at=2)
    with pytest.raises(WriteCrash):
        asyncio.run(M.repair_one(fx, "k", _rec(ws2)))
    rec = _rec(ws2)
    assert rec["ocr_loops"]["status"] == "released" and rec["pack_status"] == "packed"


def test_a_document_held_again_keeps_its_earlier_repair_on_release(
    tmp_path, reader_and_judge
):
    earlier = {
        "status": "released",
        "pages": [4],
        "restoration": {"by": "claude-opus-5-5"},
    }
    ws = _ws(
        tmp_path,
        {
            "ocr_loops": {
                "status": "held",
                "pages": [1],
                "markers": 1,
                "previous": earlier,
            }
        },
    )
    res = asyncio.run(M.repair_one(_fx(ws), "k", _rec(ws)))
    assert res["outcome"] == "released"
    st = _rec(ws)["ocr_loops"]
    assert st["status"] == "released" and st["previous"] == earlier


def test_a_released_damage_denial_is_re_armed_for_review(tmp_path, reader_and_judge):
    ws = _ws(
        tmp_path, {"review_status": "denied", "deny_category": "extraction_damage"}
    )
    res = asyncio.run(M.repair_one(_fx(ws), "k", _rec(ws)))
    assert (
        res["outcome"] == "released"
        and res["rearmed_from"]["deny_category"] == "extraction_damage"
    )
    assert not _rec(ws).get("review_status")


def test_a_translated_paper_is_repaired_at_its_source_and_its_translation_re_banked(
    tmp_path, reader_and_judge, monkeypatch
):
    ws = _ws(tmp_path, {"review_status": "accepted", "pack_status": "packed", "translated": True,
                        "md_en_path": "databank/markdown/k.en.md", "translate_epoch": 2}, en="English.")  # fmt: skip
    seen = {}

    def plan(root, key, rec, old, new):
        seen.update(old=old, new=new)
        return {
            "plan": [len(new)],
            "parts": {},
            "carried": 0,
            "dirty_chunks": 1,
            "changed_pages": [1],
        }

    monkeypatch.setattr(M, "plan_translation_rebank", plan)
    res = asyncio.run(M.repair_one(_fx(ws), "k", _rec(ws)))
    assert res["outcome"] == "released" and res["retranslate"]["dirty_chunks"] == 1
    assert MARK in seen["old"] and MARK not in seen["new"]
    rec = _rec(ws)
    assert rec["retranslate"] is True and rec["translate_epoch"] == 3
    # what the patch owes, in source characters (the balancer sizes the translate queue by it)
    assert (
        res["retranslate"]["dirty_chars"]
        == rec["retranslate_info"]["dirty_chars"]
        == len(seen["new"])
    )
    assert (
        rec["pack_status"] == "packed"
    ), "the repack waits for the patch of the repaired English"
    assert O.repack_after_patch(rec)
    bank = (ws / "databank" / "translations" / "k.parts.jsonl").read_text().splitlines()
    assert json.loads(bank[0]) == {
        "plan": [len(seen["new"])],
        "src_len": len(seen["new"]),
    }
    from agent.actions.translation_actions import _retranslation_pending

    assert _retranslation_pending(rec), "the translate drain owes the patch"


def test_the_english_of_the_pages_the_repair_did_not_touch_is_carried(
    tmp_path, reader_and_judge
):
    """The real re-bank planner: the English aligns page by page onto the
    source it was made from; the repaired page is owed a patch and the
    untouched one keeps its English."""
    en = O.PAGE_SEP.join(
        ["The front page of the paper, in English.", PAGE.replace(MARK, "")]
    )
    ws = _ws(tmp_path, {"review_status": "accepted", "translated": True, "translate_epoch": 1,
                        "md_en_path": "databank/markdown/k.en.md"}, en=en)  # fmt: skip
    res = asyncio.run(M.repair_one(_fx(ws), "k", _rec(ws)))
    assert res["outcome"] == "released"
    assert (res["retranslate"]["carried"], res["retranslate"]["dirty_chunks"]) == (1, 1)
    rec = _rec(ws)
    assert (
        rec["retranslate"] is True
        and rec["retranslate_info"]["mode"] == "ocr_loop_repair"
    )
    head = json.loads(
        (ws / "databank" / "translations" / "k.parts.jsonl").read_text().splitlines()[0]
    )
    assert head["src_len"] == len((ws / "databank" / "markdown" / "k.md").read_text())


def test_a_translation_that_cannot_be_re_banked_is_re_translated_whole(
    tmp_path, reader_and_judge, monkeypatch
):
    """The English could not be carried onto the repaired source: every chunk is owed a re-translation
    (the patch path; the current English stands meanwhile) -- a repaired source is never quarantined for it.
    """
    ws = _ws(
        tmp_path,
        {"review_status": "accepted", "translated": True, "translate_epoch": 1},
        en="English.",
    )
    monkeypatch.setattr(
        M, "plan_translation_rebank", lambda *a: {"skip": "page count changed 2 -> 3"}
    )
    res = asyncio.run(M.repair_one(_fx(ws), "k", _rec(ws)))
    assert res["outcome"] == "released" and res["retranslate"]["carried"] == 0
    assert MARK not in (ws / "databank" / "markdown" / "k.md").read_text()
    rec = _rec(ws)
    assert (
        rec["retranslate"] is True
        and rec["retranslate_info"]["mode"] == "ocr_loop_repair_full"
    )


def test_a_reader_failure_books_nothing(tmp_path, reader_and_judge, monkeypatch):
    ws = _ws(tmp_path, {"review_status": "accepted"})

    def down(endpoint, png, model):
        raise OSError("connection refused")

    monkeypatch.setattr(M, "read_page", down)
    res = asyncio.run(M.repair_one(_fx(ws), "k", _rec(ws)))
    assert res["outcome"] == "reader_unavailable"
    assert _rec(ws)["ocr_loops"]["status"] == "held", "the box, not the document"


def _judge_says(verdict: str):
    return json.dumps({"places": [{"place": 1, "verdict": verdict, "loop_kind": "real_loop", "note": "n"}]})  # fmt: skip


@pytest.mark.parametrize(
    "reply, outcome, status, for_the_operator",
    [
        (_judge_says("incomplete"), "quarantined", "quarantined", "repairs"),
        (_judge_says("wrong"), "quarantined", "quarantined", "repairs"),
        ("I looked at the page and it seems fine.", "quarantined", "quarantined", "judge_reply"),
        (None, "judge_unavailable", "held", ""),
    ],
    ids=["incomplete", "wrong", "unparsed", "judge_down"],
)  # fmt: skip
def test_a_repair_the_judge_does_not_pass_is_never_released(
    tmp_path, reader_and_judge, monkeypatch, reply, outcome, status, for_the_operator
):
    """A release writes the spliced markdown and puts the paper back in every
    lane; anything short of "complete" at every place quarantines it for the
    operator (with the judge's verdicts, or its reply when that did not
    parse), and a judge that cannot be reached books nothing (still held)."""
    from agent.actions import cloud_escalation as ce

    ws = _ws(tmp_path, {"review_status": "accepted"})

    async def judge(effects, prompt, **kw):
        if reply is None:
            return ce.Escalation(ok=False, error="provider unreachable")
        return ce.Escalation(ok=True, text=reply)

    monkeypatch.setattr(ce, "escalate_agent", judge)
    res = asyncio.run(M.repair_one(_fx(ws), "k", _rec(ws)))
    assert res["outcome"] == outcome
    assert MARK in (ws / "databank" / "markdown" / "k.md").read_text()
    booked = _rec(ws)["ocr_loops"]
    assert booked["status"] == status
    assert not for_the_operator or booked[for_the_operator]
    assert not (ws / "databank" / "_ocr_loop_repair").exists()


def test_a_backup_read_that_cannot_be_spliced_is_quarantined_unjudged(
    tmp_path, reader_and_judge, monkeypatch
):
    """A backup read that shares no text with the page cannot be anchored at
    the marker: the page would keep its marker (or lose real text), so the
    document goes to the operator and the judge is not asked."""
    ws = _ws(tmp_path, {"review_status": "accepted"})
    monkeypatch.setattr(
        M, "read_page", lambda e, p, m: "Völlig anderer Text ohne Bezug zur Seite."
    )
    res = asyncio.run(M.repair_one(_fx(ws), "k", _rec(ws)))
    assert res["outcome"] == "quarantined" and res["reason"].startswith("page 2:")
    assert MARK in (ws / "databank" / "markdown" / "k.md").read_text()
    assert _rec(ws)["ocr_loops"]["status"] == "quarantined"
    assert reader_and_judge["judged"] == 0


def test_the_lane_reads_nothing_when_the_judge_would_be_refused(
    tmp_path, reader_and_judge, monkeypatch
):
    from agent.actions import cloud_escalation as ce
    from agent.models import StepInput

    ws = _ws(tmp_path, {"review_status": "accepted"})

    async def capped(effects, purpose, cap):
        return f"daily cap {cap} reached"

    monkeypatch.setattr(ce, "would_admit", capped)
    out = asyncio.run(M.action_ocr_loop_batch(StepInput(effects=_fx(ws))))
    assert (
        "judge unavailable" in out.result["reason"] and reader_and_judge["reads"] == 0
    )


def test_a_down_reader_is_stamped_and_the_claim_released(
    tmp_path, reader_and_judge, monkeypatch
):
    """A reader that cannot read leaves the document held and stamps it, so
    the lane does not retry a down box every round; the claim is released."""
    from agent.models import StepInput

    ws = _ws(tmp_path, {"review_status": "accepted"})

    def down(endpoint, png, model):
        raise OSError("connection refused")

    monkeypatch.setattr(M, "ensure_reader", lambda endpoint, model: None)
    monkeypatch.setattr(M, "read_page", down)
    M._READER_FAILED.clear()
    try:
        out = asyncio.run(M.action_ocr_loop_batch(StepInput(effects=_fx(ws))))
        assert not out.result["outcomes"] and "k" in M._READER_FAILED
        assert not M._CLAIMS
        assert _rec(ws)["ocr_loops"]["status"] == "held"
    finally:
        M._READER_FAILED.clear()


def test_would_admit_counts_nothing(tmp_path):
    from agent.actions import cloud_escalation as ce

    fx = _fx(tmp_path)
    (tmp_path / ".agent").mkdir()
    assert asyncio.run(ce.would_admit(fx, "p", 1)) == ""
    assert asyncio.run(ce.would_admit(fx, "p", 1)) == "", "asking twice spends nothing"
    st = {"calls": {"p": {ce._today(): 1}}}
    (tmp_path / ce.STATE_PATH).write_text(json.dumps(st))
    assert "daily cap" in asyncio.run(ce.would_admit(fx, "p", 1))


def test_the_patch_of_repaired_english_repacks_an_english_pack(tmp_path):
    from agent.actions.translation_actions import _book_pack_state_after_translation

    ws = _ws(
        tmp_path,
        {"review_status": "accepted", "pack_status": "packed", "pack_language": "en"},
    )
    rec = _rec(ws)
    asyncio.run(_book_pack_state_after_translation(_fx(ws), rec, "translated", ""))
    assert (
        _rec(ws)["pack_status"] == "packed"
    ), "a verified English pack stands on an ordinary patch"
    asyncio.run(
        _book_pack_state_after_translation(_fx(ws), rec, "translated", "", repack=True)
    )
    assert _rec(ws)["pack_status"] == "needs_repack"


def test_a_re_armed_translated_paper_is_patched_before_its_review():
    """Its review reads the English: the patch of the repaired chunks goes first."""
    from agent.actions.curation_actions import _curation_pending
    from agent.actions.translation_actions import _retranslation_pending

    rec = {"paper_key": "k", "md_path": "databank/markdown/k.md", "extraction_status": "extracted",
           "translated": True, "md_en_path": "databank/markdown/k.en.md", "figtext_status": "figtext_done",
           "table_triage_status": "done", "ocr_loops": {"status": "released"}}  # fmt: skip
    owed = {**rec, "retranslate": True}
    assert _retranslation_pending(owed) and not _curation_pending(owed)
    assert _curation_pending(
        {**rec, "retranslate": False}
    ), "patched: the review is owed"
    assert not _retranslation_pending(
        {**owed, "review_status": "denied"}
    ), "a denial owes no patch"


def test_a_record_without_its_pdf_path_finds_its_pdf(tmp_path):
    (tmp_path / "pdfs").mkdir()
    (tmp_path / "pdfs" / "k.pdf").write_bytes(b"%PDF")
    assert M.pdf_file(tmp_path, "k", {"pdf_path": None}) == tmp_path / "pdfs" / "k.pdf"
    moved = {
        "pdf_path": "/mnt/elsewhere/corpus/pdfs/k.pdf"
    }  # written on another machine
    assert M.pdf_file(tmp_path, "k", moved) == tmp_path / "pdfs" / "k.pdf"
    assert M.pdf_file(tmp_path, "x", {}) is None


def test_a_chapter_cut_page_is_placed_through_the_saved_original(tmp_path):
    class _Doc:
        page_count = 4

    orig = O.PAGE_SEP.join(
        ["cover", "chapter one cut away", f"kept text before {MARK} kept after", "end"]
    )
    cut = tmp_path / "databank" / "markdown" / "_chapter_cut"
    cut.mkdir(parents=True)
    (cut / "k.md").write_text(orig)
    live = [
        "cover",
        "[Section omitted from this corpus copy: Chapter 1]",
        f"kept text before {MARK} kept after",
    ]
    assert M.pdf_pages_for(tmp_path, "k", live, [2], _Doc()) == {2: 2}
    (cut / "k.md").write_text(orig.replace("kept text before", "other"))
    assert "not found once" in M.pdf_pages_for(tmp_path, "k", live, [2], _Doc())


def test_furniture_reads_cover_each_page_parity_once():
    assert M.furniture_pages({10}, 40) == {12}
    assert M.furniture_pages({10, 12}, 40) == set(), "two reads of a parity already"
    assert M.furniture_pages({10, 11}, 40) == {12, 13}
    assert M.furniture_pages({39}, 40) == {37}


def test_a_page_drowned_in_its_loop_is_placed_by_its_words_or_its_neighbours(tmp_path):
    """A thesis's chapter-cut original ran two pages ahead of its PDF (two table footnotes the OCR split
    into pages of their own), and the page to place was a caption and an invented number column.
    """

    class _Page:
        def __init__(self, text):
            self.text = text

        def get_text(self):
            return self.text

    class _Doc:
        def __init__(self, texts):
            self.texts = texts
            self.page_count = len(texts)

        def __getitem__(self, j):
            return _Page(self.texts[j])

    vocab = [
        " ".join(
            f"{w}{c}word"
            for w in (
                "alpha",
                "beta",
                "gamma",
                "delta",
                "epsilon",
                "zeta",
                "theta",
                "iota",
                "kappa",
                "lambda",
            )
        )
        for c in "abcdefghijklmnop"
    ]
    pdf = _Doc(vocab)
    junk = " ".join(f"26015-{n}" for n in range(1, 400))
    orig = (
        vocab[:5] + ["footnote", "footnote"] + vocab[5:]
    )  # two pages the PDF does not have
    orig[10] = (
        f"tableau composition produit fusion granite leucosome theriault lafrance {junk} {MARK}"
    )
    pdf.texts[8] = (
        "tableau composition produit fusion granite leucosome theriault lafrance 60.61 0.75"
    )
    cut = tmp_path / "databank" / "markdown" / "_chapter_cut"
    cut.mkdir(parents=True)
    (cut / "k.md").write_text(O.PAGE_SEP.join(orig))
    live = ["kept"] * 3 + [orig[10]]
    assert M.pdf_pages_for(tmp_path, "k", live, [3], pdf) == {
        3: 8
    }, "placed by its words"
    orig[10] = (
        f"{junk} {MARK}"  # no words of its own left: the neighbours' offset places it
    )
    (cut / "k.md").write_text(O.PAGE_SEP.join(orig))
    assert M.pdf_pages_for(tmp_path, "k", [*live[:3], orig[10]], [3], pdf) == {3: 8}


def test_a_re_collapsed_live_page_is_found_in_the_cut_original_by_its_context():
    """The live copy was re-collapsed after the cut: its marker's counts differ from the original's."""
    orig = [
        "cover",
        "other page",
        "intro text of the kept page before the loop *[degenerate OCR run collapsed: 90 repeated words of 'x y' — content at this location was not read]* rest",
    ]
    live = "intro text of the kept page before the loop *[degenerate OCR run collapsed: 120 repeated words of 'x y' — content at this location was not read]* rest"
    assert M._in_original(live, orig) == [2]


# ── the backup reader is not loaded back after a deliberate unload (2026-12-22) ──


@pytest.mark.parametrize(
    "state, loads",
    [("cold", True), ("hot", False), ("active", False), ("unloaded", None)],
)
def test_the_reader_is_loaded_only_when_cold(monkeypatch, state, loads):
    """ensure_reader loads on the lane's own initiative: through
    llmvp_wire.servable_action, a cold reader is loaded, a servable one is
    left alone, and one unloaded on purpose raises UnloadedOnPurpose with no
    loadModel (every repair unit's knock used to load it back)."""
    asked = []

    def gql(endpoint, query, variables, timeout=900):
        asked.append("load" if "loadModel" in query else "models")
        if "loadModel" in query:
            return {"loadModel": {"ok": True, "detail": ""}}
        return {"models": [{"name": "ovis-ocr2-3060", "state": state}]}

    monkeypatch.setattr(M, "_gql", gql)
    if loads is None:
        with pytest.raises(M._WIRE.UnloadedOnPurpose, match="unloaded on purpose"):
            M.ensure_reader("http://box/graphql", "ovis-ocr2-3060")
        assert asked == ["models"]
        return
    M.ensure_reader("http://box/graphql", "ovis-ocr2-3060")
    assert asked == (["models", "load"] if loads else ["models"])


def test_a_unit_whose_reader_was_unloaded_on_purpose_says_so(
    tmp_path, reader_and_judge, monkeypatch, caplog
):
    import logging

    from agent.models import StepInput

    ws = _ws(tmp_path, {"review_status": "accepted"})

    def unloaded(endpoint, model):
        raise M._WIRE.UnloadedOnPurpose(model)

    monkeypatch.setattr(M, "ensure_reader", unloaded)
    with caplog.at_level(logging.WARNING, logger="agent.actions.ocr_loop_actions"):
        out = asyncio.run(M.action_ocr_loop_batch(StepInput(effects=_fx(ws))))
    assert not out.result["outcomes"] and reader_and_judge["reads"] == 0
    assert "was unloaded on purpose; loadModel it to resume" in out.result["reason"]
    assert any(
        "unloaded on purpose" in r.getMessage() and r.levelno == logging.WARNING
        for r in caplog.records
    )
    assert not M._CLAIMS
