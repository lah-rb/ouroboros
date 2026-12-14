"""The remote repack lane: pack-only work on another engine, and NO-BURN (2026-10-01).

The repack_r* lanes run gemma-4-12b on the 3060 box against accepted papers
still owed a pack. They never review, they pack the raw doc with the verdict
on record carried verbatim, and they book a pack ONLY when it passed the
gates: a failed pack, an over-seat window, a non-English raw doc or an engine
fault books nothing and leaves the paper for the muse lanes.
"""

from __future__ import annotations

import json

import pytest

from agent.actions import curation_actions as ca
from agent.actions.curation_actions import (
    _CURATE_BOOKED,
    _REPACK_DECLINED,
    _select_repack_paper,
    action_repack_drain_batch,
)
from agent.actions.curate_doc import CURATE_CLAIMS, DOC_SIZE_CACHE
from agent.databank import append_records, read_databank
from agent.effects.child import ChildEffects
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from tests.conftest import databank_files

MD = "# Results\nThe quartz Raman band sits at 465 cm-1 and calcite at 1086 cm-1.\n"


def _route(seat: int = 49152) -> dict:
    return {
        "repack_remote": {
            "endpoint": "http://192.168.1.76:8008/graphql",
            "model": "gemma-4-12b-3060",
            "seat_tokens": seat,
        }
    }


def _rec(key: str, **extra) -> dict:
    return {
        "paper_key": key,
        "title": f"Paper {key}",
        "doi": f"10.1/{key}",
        "license": "cc-by",
        "year": 2024,
        "extraction_status": "extracted",
        "figure_count": 0,
        **extra,
    }


def _accepted(key: str, **extra) -> dict:
    return _rec(
        key,
        review_status="accepted",
        review_summary="quartz and calcite Raman",
        **extra,
    )


def _lane(records, markdown, responses=(), seat=49152):
    files = databank_files(records)
    for key, md in markdown.items():
        files[f"databank/markdown/{key}.md"] = md
    base = MockEffects(
        files=files,
        pool_health={"kvPoolTokens": 65536},
        inference_responses=list(responses),
    )
    base._llmvp_domains = _route(seat)
    return base, ChildEffects(
        base, branch="lane:repack_r1", inference_domain="repack_remote"
    )


def _si(fx) -> StepInput:
    return StepInput(
        context={},
        params={},
        inputs={},
        meta=FlowMeta(flow_name="repack_drain", step_id="drain"),
        effects=fx,
    )


@pytest.fixture(autouse=True)
def _clean():
    for s in (
        CURATE_CLAIMS,
        DOC_SIZE_CACHE,
        _CURATE_BOOKED,
        _REPACK_DECLINED,
        ca._REPACK_DECLINES_PENDING,
    ):
        s.clear()
    yield
    for s in (
        CURATE_CLAIMS,
        DOC_SIZE_CACHE,
        _CURATE_BOOKED,
        _REPACK_DECLINED,
        ca._REPACK_DECLINES_PENDING,
    ):
        s.clear()


@pytest.mark.asyncio
async def test_only_accepted_papers_owed_a_pack_are_taken_repacks_first():
    records = [
        _accepted("small_unpacked"),
        _accepted("big_repack", pack_status="needs_repack"),
        _rec("unreviewed"),
        _rec("denied", review_status="denied"),
        _accepted("done", pack_status="packed"),
    ]
    md = {k["paper_key"]: MD for k in records}
    md["big_repack"] = MD * 20
    _, fx = _lane(records, md)
    bank = await read_databank(fx)
    assert await _select_repack_paper(fx, bank) == "big_repack"
    assert await _select_repack_paper(fx, bank) == "small_unpacked"
    assert await _select_repack_paper(fx, bank) == ""


@pytest.mark.asyncio
async def test_a_passing_pack_books_on_the_production_path_with_one_turn():
    base, fx = _lane(
        [_accepted("p", pack_status="needs_repack")],
        {"p": MD},
        responses=[json.dumps({"raman_peak_wavenumber_cm-1": [465, 1086]})],
    )
    out = await action_repack_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["paper_key"] == "p"
    turns = [c for c in base.calls if c.method == "run_inference"]
    assert len(turns) == 1, "a pack turn and no review turn"
    assert turns[0].args["config_overrides"]["domain"] == "repack_remote"
    rec = (await read_databank(fx))["p"]
    assert rec["pack_status"] == "packed"
    assert rec["review_summary"] == "quartz and calcite Raman"
    assert rec["pack_doc_form"] == "raw"
    assert rec["curation_method"].startswith("gemma-4-12b-3060+")
    assert not CURATE_CLAIMS


@pytest.mark.asyncio
async def test_a_failed_pack_books_nothing_and_leaves_the_paper_for_muse():
    invented = json.dumps({"chemical_composition_mass_fraction_pct": [0.028, 0.004]})
    _, fx = _lane(
        [_accepted("p", pack_status="needs_repack")],
        {"p": MD},
        responses=[invented, invented],  # both attempts fabricate
    )
    out = await action_repack_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"].startswith("declined: gates")
    # a decline is no work for the balancer: booked typed, not read off the prose
    assert out.result["work_units"] == 0
    rec = (await read_databank(fx))["p"]
    assert rec["pack_status"] == "needs_repack", "nothing booked: still owed"
    assert "p" in _REPACK_DECLINED and not CURATE_CLAIMS
    again = await action_repack_drain_batch(_si(fx))
    assert again.result["attempted"] == 0 and again.result["reason"]


@pytest.mark.asyncio
async def test_a_partial_pack_books_nothing(monkeypatch):
    """Production books the windows that passed; this lane books whole packs
    only (a references-only merge booked live, 2026-10-01)."""

    async def partial(effects, doc, registry):
        return {
            "status": "packed",
            "data": {"articles_referenced": [{"year": 2019}]},
            "attempts": 3,
            "quality": {"windows": 2, "windows_passed": 1, "numeric_leaves": 1},
        }

    monkeypatch.setattr(ca, "_pack_windowed", partial)
    _, fx = _lane([_accepted("p", pack_status="needs_repack")], {"p": MD})
    out = await action_repack_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"].startswith(
        "declined: partial pack: 1/2"
    )
    assert (await read_databank(fx))["p"]["pack_status"] == "needs_repack"
    assert "p" in _REPACK_DECLINED


@pytest.mark.asyncio
async def test_a_curate_trusted_model_books_its_partial_pack(monkeypatch):
    """2026-10-17: repack lanes opened on muse for the missed-window repairs. Muse is the production
    packer: its partial pack books (the missed windows owed a repair), as on a curate lane.
    """

    async def partial(effects, doc, registry):
        return {
            "status": "packed",
            "data": {"materials": [{"name": "quartz", "raman_band_cm1": 465}]},
            "attempts": 1,
            "quality": {"windows": 2, "windows_passed": 1, "numeric_leaves": 1,
                        "window_outcomes": [{"window": 0, "passed": True}, {"window": 1, "passed": False}]},
        }  # fmt: skip

    monkeypatch.setattr(ca, "_pack_windowed", partial)
    base, fx = _lane([_accepted("p", pack_status="needs_repack")], {"p": MD})
    base._llmvp_domains["repack_remote"]["model"] = "muse-glimmer-30b-cuda"
    base._fleet_view = {
        "curate_models": ["muse-glimmer-30b-cuda", "qwen3-next-80b-a3-batched"]
    }
    out = await action_repack_drain_batch(_si(fx))
    assert not out.result["outcomes"][0]["outcome"].startswith("declined")
    assert out.result["work_units"] == 1
    assert "p" not in _REPACK_DECLINED
    assert (await read_databank(fx))["p"]["pack_status"] == "packed"


@pytest.mark.asyncio
async def test_a_window_over_the_lane_seat_is_declined_without_a_turn():
    base, fx = _lane([_accepted("p")], {"p": MD * 400}, seat=20_000)
    out = await action_repack_drain_batch(_si(fx))
    assert "seat" in out.result["outcomes"][0]["outcome"]
    assert not [c for c in base.calls if c.method == "run_inference"]
    assert (await read_databank(fx))["p"].get("pack_status", "") == ""


@pytest.mark.asyncio
async def test_a_non_english_raw_doc_is_declined_without_a_turn():
    russian = "Гидрометаллургическая переработка техногенных отходов германия. " * 20
    base, fx = _lane([_accepted("p")], {"p": russian})
    out = await action_repack_drain_batch(_si(fx))
    assert "non-English" in out.result["outcomes"][0]["outcome"]
    assert not [c for c in base.calls if c.method == "run_inference"]
    # ...and it goes to translation, not just away (2026-10-07)
    assert (await read_databank(fx))["p"]["extraction_status"] == "extract_lingual"


@pytest.mark.asyncio
async def test_foreign_table_labels_send_a_repack_to_translation():
    from tests.conftest import ENGLISH_PROSE, GERMAN_TABLE

    base, fx = _lane([_accepted("p")], {"p": ENGLISH_PROSE + "\n\n" + GERMAN_TABLE})
    out = await action_repack_drain_batch(_si(fx))
    assert "table labels not English" in out.result["outcomes"][0]["outcome"]
    assert not [c for c in base.calls if c.method == "run_inference"]
    assert (await read_databank(fx))["p"]["extraction_status"] == "extract_lingual"


@pytest.mark.asyncio
async def test_a_transport_fault_ends_the_round_and_the_paper_stays_eligible(
    monkeypatch,
):
    async def down(*a, **k):
        raise ca._CurateTransportFault(
            "Connection error: all connection attempts failed"
        )

    monkeypatch.setattr(ca, "_pack_only_raw", down)
    _, fx = _lane([_accepted("p", pack_status="needs_repack")], {"p": MD})
    out = await action_repack_drain_batch(_si(fx))
    assert out.result["attempted"] == 0 and "transport fault" in out.result["reason"]
    assert "p" not in _REPACK_DECLINED and not CURATE_CLAIMS
    assert (await read_databank(fx))["p"]["pack_status"] == "needs_repack"


@pytest.mark.asyncio
async def test_a_decline_outlives_the_process_until_the_doc_changes():
    """Each restart used to re-run every declined paper first (~2.5 h a time)."""
    invented = json.dumps({"chemical_composition_mass_fraction_pct": [0.028, 0.004]})
    base, fx = _lane(
        [_accepted("p", pack_status="needs_repack")],
        {"p": MD},
        responses=[invented, invented],
    )
    await action_repack_drain_batch(_si(fx))
    saved = json.loads((await base.read_file(ca.REPACK_DECLINES_PATH)).content)
    assert saved["p"]["model"] == "gemma-4-12b-3060"
    assert saved["p"]["why"].startswith("gates")

    _REPACK_DECLINED.clear()  # a fresh process
    bank = await read_databank(fx)
    assert await _select_repack_paper(fx, bank) == "", "skipped across the restart"

    rec = {**bank["p"], "figtext_status": "figtext_done"}  # the doc changed
    await append_records(base, [rec])
    assert await _select_repack_paper(fx, await read_databank(fx)) == "p"


@pytest.mark.asyncio
async def test_a_translation_that_still_reads_foreign_is_declined_without_a_turn():
    """A pack must be English: a paper marked translated whose English file
    is still Russian (a failed or partial translation) is not packed. The
    untranslated branch beside it was guarded; this one could be removed with
    the suite green (2026-12-13 audit)."""
    russian = "Гидрометаллургическая переработка техногенных отходов германия. " * 20
    en = "databank/markdown/p.en.md"
    base, fx = _lane(
        [_accepted("p", extraction_status="extracted", translated=True, md_en_path=en)],
        {"p": russian},
    )
    await base.write_file(en, russian)
    out = await action_repack_drain_batch(_si(fx))
    assert "non-English" in out.result["outcomes"][0]["outcome"]
    assert not [c for c in base.calls if c.method == "run_inference"]
    assert (await read_databank(fx))["p"].get("pack_status", "") == ""
