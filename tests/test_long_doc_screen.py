"""agent/actions/long_doc_screen.py: the escalated pre-OCR screen for long documents (2026-10-12)."""

from __future__ import annotations

import asyncio

from agent.actions import long_doc_screen as lds
from agent.effects.mock import MockEffects


def test_parse_and_action():
    v = lds.parse_screen(
        "FIT: no\nCONFIDENCE: high\nKIND: single\nRECORD: same\nLANGUAGE: french\nREASON: food"
    )
    assert v["fit"] == "no" and lds.action_of(v) == "off_topic"
    # a "no" short of high confidence goes on to the curator
    v = lds.parse_screen(
        "FIT: no\nCONFIDENCE: medium\nKIND: single\nRECORD: same\nLANGUAGE: x\nREASON: r"
    )
    assert lds.action_of(v) == "ocr"
    v = lds.parse_screen(
        "**FIT:** yes\n**KIND:** collection\n**RECORD:** item\nLANGUAGE: english\nREASON: r"
    )
    assert (v["fit"], v["kind"], v["record"]) == ("yes", "collection", "item")
    assert lds.action_of(v) == "collection_item"
    # a collection that does not hold the record's work is the identity route, whatever its topic
    v = lds.parse_screen(
        "FIT: yes\nKIND: collection\nRECORD: absent\nLANGUAGE: x\nREASON: r"
    )
    assert lds.action_of(v) == "wrong_document"
    # an edited volume whose record IS the volume is an ordinary document
    v = lds.parse_screen(
        "FIT: yes\nKIND: collection\nRECORD: same\nLANGUAGE: x\nREASON: r"
    )
    assert lds.action_of(v) == "ocr"
    # doubt never removes: a truncated reply is OCR'd
    assert lds.action_of(lds.parse_screen("FIT")) == "ocr"


def test_a_limited_or_unparsed_screen_books_nothing():
    for reply in ("You've hit your usage limit", "I cannot judge this."):
        fx = MockEffects(inference_responses=[reply])
        r = asyncio.run(
            lds.screen(fx, packet="p", pages=200, title="t", charters="c", daily_cap=5)
        )
        assert not r["ok"] and r["action"] == "ocr"
    fx = MockEffects(
        inference_responses=[
            "FIT: no\nCONFIDENCE: high\nKIND: single\nRECORD: same\nLANGUAGE: english\nREASON: r"
        ]
    )
    r = asyncio.run(
        lds.screen(fx, packet="p", pages=200, title="t", charters="c", daily_cap=5)
    )
    assert r["ok"] and r["action"] == "off_topic"
    sent = fx.calls_to("run_inference")[0].args["config_overrides"]
    assert sent["model"] == "boss-sonnet"


def test_the_prompt_carries_the_charters_the_record_and_the_packet():
    p = lds.build_prompt(
        "CHARTER libs -- LIBS", "=== OPENING PAGES ===\nabc", 312, "A thesis"
    )
    assert "CHARTER libs" in p and '"A thesis"' in p and "312 pages" in p and "abc" in p


# ── the OCR drain's claim-time screen ─────────────────────────────────

import json  # noqa: E402
from pathlib import Path  # noqa: E402

REPLY = "CHARTER: none\nFIT: {fit}\nCONFIDENCE: {conf}\nKIND: {kind}\nRECORD: {record}\nLANGUAGE: english\nREASON: r"


def _pdf(path: Path, pages: int) -> None:
    import pymupdf

    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text(
            (72, 72), f"Chapter {i}: surgical outcomes of hernia repair, page {i}. " * 3
        )
    doc.save(str(path))


def _setup(tmp_path, replies, pages=(160,)):
    root = Path(__file__).resolve().parents[1]
    charters = (root / "missions" / "charters" / "spectra.yaml").read_text()
    db = {}
    for i, n in enumerate(pages):
        _pdf(tmp_path / f"p{i}.pdf", n)
        db[f"k{i}"] = {"paper_key": f"k{i}", "title": f"Paper {i}", "pdf_path": f"p{i}.pdf",
                       "access_status": "oa_pdf"}  # fmt: skip
    fx = MockEffects(
        files={".agent/charters.yaml": charters}, inference_responses=replies
    )
    return fx, db


def _sidecar(fx) -> list[dict]:
    raw = fx._files.get("databank/extraction.jsonl", "")
    return [json.loads(x) for x in raw.splitlines() if x.strip()]


def test_a_confident_off_topic_long_paper_leaves_the_round_and_a_hedged_one_stays(
    tmp_path,
):
    fx, db = _setup(tmp_path, [REPLY.format(fit="no", conf="high", kind="single", record="same"),
                               REPLY.format(fit="no", conf="medium", kind="single", record="same")],
                    pages=(160, 170))  # fmt: skip
    out = asyncio.run(lds.screen_claimed(fx, db, ["k0", "k1"], str(tmp_path)))
    assert out["keep"] == ["k1"] and out["counts"]["off_topic"] == 1
    rows = {r["paper_key"]: r for r in _sidecar(fx)}
    assert rows["k0"]["extraction_status"] == "extract_off_topic"
    assert rows["k0"]["long_screen"]["action"] == "off_topic"
    assert (
        rows["k1"]["long_screen"]["action"] == "ocr"
        and "extraction_status" not in rows["k1"]
    )


def test_a_collection_without_the_records_work_takes_the_identity_route(
    tmp_path, monkeypatch
):
    fx, db = _setup(
        tmp_path,
        [REPLY.format(fit="yes", conf="high", kind="collection", record="absent")],
    )
    routed = []

    async def fake_route(effects, rec, result, by, *, salvage=True):
        routed.append((rec["paper_key"], result["verdict"], salvage))

    import agent.actions.identity_actions as ia

    monkeypatch.setattr(ia, "route_wrong_document", fake_route)
    out = asyncio.run(lds.screen_claimed(fx, db, ["k0"], str(tmp_path)))
    assert out["keep"] == [] and routed == [("k0", "collection", False)]


def test_short_judged_and_limited_papers_are_not_escalated(tmp_path):
    fx, db = _setup(
        tmp_path, ["You've hit your usage limit"], pages=(10, 160, 160, 160)
    )
    db["k1"]["long_screen"] = {"action": "ocr"}  # judged before
    out = asyncio.run(
        lds.screen_claimed(fx, db, ["k0", "k1", "k2", "k3"], str(tmp_path))
    )
    assert out["keep"] == ["k0", "k1", "k2", "k3"]  # doubt and limits never remove
    # one call only: k0 is short, k1 judged, k2 limited -> k3 is not tried this round
    assert len(fx.calls_to("run_inference")) == 1
    assert not _sidecar(fx)


def test_the_acquisition_overlap_lane_screens_a_long_document_before_ocr(
    tmp_path, monkeypatch
):
    """The acquire step's OCR lane claims from the same queue as the OCR drain, so it applies the same
    gate: a long document the screen sends to the review queue is not OCR'd whole."""
    from agent.actions import acquire_overlap_actions as ao
    from agent.actions import extraction_actions as ea
    from agent.models import StepInput, StepOutput

    fx, db = _setup(
        tmp_path, [REPLY.format(fit="no", conf="high", kind="single", record="same")]
    )
    fx._files["databank/papers.jsonl"] = json.dumps(db["k0"]) + "\n"
    ocr_calls = []

    async def fake_extract(step_input):
        ocr_calls.append(list(step_input.inputs["paper_keys"]))
        return StepOutput(result={"extracted": 0}, observations="ok")

    monkeypatch.setattr(ea, "action_extract_pdf_batch", fake_extract)
    ea._OCR_CLAIMS.clear()
    try:
        out = asyncio.run(
            ao._ocr_lane(
                StepInput(effects=fx, inputs={"working_directory": str(tmp_path)}), 1
            )
        )
    finally:
        ea._OCR_CLAIMS.clear()
    assert ocr_calls == [], "the screened-out document must not reach OCR"
    assert out["attempted"] == 0 and out["long_screen"]["off_topic"] == 1
    assert _sidecar(fx)[-1]["extraction_status"] == "extract_off_topic"


def test_the_ocr_drain_screens_its_claim_and_then_declines_an_empty_queue(
    tmp_path, monkeypatch
):
    from agent.actions import extraction_actions as ea
    from agent.models import StepInput

    fx, db = _setup(
        tmp_path, [REPLY.format(fit="no", conf="high", kind="single", record="same")]
    )
    fx._files["databank/papers.jsonl"] = json.dumps(db["k0"]) + "\n"
    monkeypatch.setenv("OUROBOROS_OCR_DRAIN_PDFS", "4")
    si = StepInput(effects=fx, inputs={"working_directory": str(tmp_path)})
    ea._OCR_CLAIMS.clear()
    try:
        out = asyncio.run(ea.action_ocr_drain_batch(si))
        again = asyncio.run(ea.action_ocr_drain_batch(si))
    finally:
        ea._OCR_CLAIMS.clear()
    assert out.result["attempted"] == 0 and out.result["work_units"] == 0
    assert out.result["long_screen"]["off_topic"] == 1
    assert "screened out" in out.observations
    assert again.result == {"attempted": 0, "reason": "nothing unclaimed pending"}
    assert not ea._OCR_CLAIMS, "the drain releases its claim"
