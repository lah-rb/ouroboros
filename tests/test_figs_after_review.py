"""Text-first curation for figure-heavy papers (operator, 2026-10-07).

A paper with >= FIGS_AFTER_REVIEW_MIN figures is reviewed on its text; its
figures are read only once it is accepted, and its pack waits for them.
Historically papers at >= 50 figures were denied 59-80 % of the time and
reading their figures first cost ~30 % of all figure reads.
"""

from __future__ import annotations

import json

import pytest

from agent.actions import curation_actions as ca
from agent.actions.scholarly_actions import read_databank
from agent.effects.mock import MockEffects
from agent.models import StepInput


def _rec(**extra) -> dict:
    return {
        "paper_key": "p",
        "title": "Paper p",
        "doi": "10.1/p",
        "license": "cc-by",
        "year": 2024,
        "extraction_status": "extracted",
        "figure_count": 60,
        **extra,
    }


def test_a_figure_heavy_paper_is_reviewed_before_its_figures_are_read(monkeypatch):
    monkeypatch.delenv("OUROBOROS_FIGS_AFTER_REVIEW", raising=False)
    unreviewed = _rec()
    assert not ca._fig_pending(unreviewed)
    assert ca._curation_pending(unreviewed), "its text-first review is owed"
    accepted = _rec(review_status="accepted")
    assert ca._fig_pending(accepted), "accepted: now its figures are read"
    assert not ca._curation_pending(accepted), "the pack waits for the figures"
    assert ca._pack_waiting(accepted), "still work, not done"
    denied = _rec(review_status="denied")
    assert not ca._fig_pending(denied) and not ca._curation_pending(denied)
    read = _rec(review_status="accepted", figtext_status="figtext_done")
    assert not ca._fig_pending(read) and ca._curation_pending(read)


def test_below_the_threshold_figures_still_come_first(monkeypatch):
    monkeypatch.delenv("OUROBOROS_FIGS_AFTER_REVIEW", raising=False)
    small = _rec(figure_count=49)
    assert ca._fig_pending(small) and not ca._curation_pending(small)
    supplement = _rec(record_kind="supplement")  # never curated: figures first
    assert ca._fig_pending(supplement)
    monkeypatch.setenv("OUROBOROS_FIGS_AFTER_REVIEW", "0")  # the old order
    assert ca._fig_pending(_rec()) and not ca._curation_pending(_rec())


def test_figtext_selection_skips_unreviewed_heavy_papers(monkeypatch):
    monkeypatch.delenv("OUROBOROS_FIGS_AFTER_REVIEW", raising=False)
    ca._FIGTEXT_CLAIMS.clear()
    bank = {
        "heavy": {**_rec(), "paper_key": "heavy"},
        "accepted": {**_rec(review_status="accepted"), "paper_key": "accepted"},
        "small": {**_rec(figure_count=5), "paper_key": "small"},
    }
    keys = ca.select_figtext_batch(bank, 200)
    ca._FIGTEXT_CLAIMS.clear()
    assert "heavy" not in keys and {"accepted", "small"} <= set(keys)


@pytest.mark.asyncio
async def test_an_accept_on_text_defers_the_pack_until_the_figures_are_read(
    monkeypatch,
):
    monkeypatch.delenv("OUROBOROS_FIGS_AFTER_REVIEW", raising=False)
    ext = {"paper_key": "p", "extraction_status": "extracted", "figure_count": 60}
    fx = MockEffects(
        files={
            "databank/papers.jsonl": json.dumps(_rec()) + "\n",
            # extraction-owned fields live in extraction.jsonl, as in the bank
            "databank/extraction.jsonl": json.dumps(ext) + "\n",
        },
        pool_health={"kvPoolTokens": 65536},
        inference_responses=[
            json.dumps({"verdict": "accept", "summary": "ok", "issues": []})
        ],
    )
    state = await ca._curate_stateless(fx, "p", "TEXT ONLY DOC", rec=_rec())
    assert state["review"]["status"] == "accepted"
    assert state["pack"]["status"] == "awaiting_figtext"
    assert (
        len([c for c in fx.calls if c.method == "run_inference"]) == 1
    ), "no pack turn"

    await ca.action_curate_book_result(
        StepInput(effects=fx, context={"curate_state": state})
    )
    rec = (await read_databank(fx))["p"]
    assert rec["review_status"] == "accepted" and rec["pack_status"] == ""
    assert ca._fig_pending(rec) and ca._pack_waiting(rec)


@pytest.mark.parametrize(
    "prior, kept",
    [
        ("operator_accept", "operator_accept+"),
        ("operator_accept+muse+muse", "operator_accept+"),  # a repack: the head only
        ("binder_preapproved", "binder_preapproved+"),
        ("muse-glimmer-30b-cuda+muse-glimmer-30b", ""),  # a model's verdict: replaced
        ("", ""),
    ],
)
@pytest.mark.asyncio
async def test_a_booking_keeps_an_operator_ruling_at_the_head(prior, kept):
    """2026-10-09: the booking overwrote curation_method, so every packed
    operator accept read "muse-glimmer-30b-cuda+muse-glimmer-30b"."""
    rec = _rec(review_status="accepted", curation_method=prior)
    fx = MockEffects(files={"databank/papers.jsonl": json.dumps(rec) + "\n"})
    state = {
        "paper_key": "p",
        "review": {"status": "accepted", "summary": "ok", "issues": []},
        "pack": {"status": "awaiting_translation", "reason": "waiting"},
    }
    await ca.action_curate_book_result(
        StepInput(effects=fx, context={"curate_state": state})
    )
    method = (await read_databank(fx))["p"]["curation_method"]
    if kept:
        assert method.startswith(kept) and method.count("+") == 2, method
    else:
        assert not method.startswith(("operator", "binder")) and method.count("+") == 1
