"""Missed windows of a booked partial pack are packed again (2026-10-02).

A windowed pack books the merge of the windows that passed; the windows that
failed used to be forgotten. Operator ruling 2026-10-02: repacks are attempted
on the missed sections, tracked, so the rest of the packing work is not wasted.
The repack lane re-runs ONLY the missed windows, merges what passes into the
stored pack, folds only the new keys into the registry, and records every
round on the window it was spent on.
"""

from __future__ import annotations

import json

import pytest

from agent.actions import curation_actions as ca
from agent.actions.curation_actions import (
    _CURATE_BOOKED,
    _REPACK_DECLINED,
    _WINDOW_REPAIR_DECLINED,
    KEY_REGISTRY_PATH,
    action_repack_drain_batch,
    fold_pack_into_registry,
    missed_windows_owed,
)
from agent.actions.curate_doc import CURATE_CLAIMS, DOC_SIZE_CACHE
from agent.databank import read_databank
from agent.effects.child import ChildEffects
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput

DOC = (
    "# Paper\n\nIntro text with no numbers.\n\n"
    "## Methods\n\nRaman spectra were collected at 532 nm on quartz with 10 accumulations.\n\n"
    "## Results\n\nPeaks at 465 and 1091 cm-1 were observed for the quartz sample.\n\n"
    "## Discussion\n\nThe 465 band is the A1 mode; the sample count was 3.\n\n"
)
INVENTED = json.dumps({"raman_peak_wavenumber_cm-1": [999, 1234]})
# The muse pack: window 0 has nothing (no JSON object, twice), window 2 is
# invented twice -- so windows 1 and 3 are booked and 0 and 2 are missed.
FIRST_PACK = [
    json.dumps({}),
    json.dumps({}),
    json.dumps({"laser_nm": 532, "accumulations": 10}),
    INVENTED,
    INVENTED,
    json.dumps({"sample_count": 3}),
]
BANDS = json.dumps({"raman_peak_wavenumber_cm-1": [465, 1091]})


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("OUROBOROS_PACK_WINDOW_TOKENS", "20")
    monkeypatch.setenv("OUROBOROS_PACK_WINDOW_CAP", "60")
    sets = (
        CURATE_CLAIMS,
        DOC_SIZE_CACHE,
        _CURATE_BOOKED,
        _REPACK_DECLINED,
        _WINDOW_REPAIR_DECLINED,
    )
    for s in sets:
        s.clear()
    yield
    for s in sets:
        s.clear()


async def _booked_partial(
    key: str = "p",
    md: str = DOC,
    *,
    packed: str = DOC,
    responses: list[str] = FIRST_PACK,
    sidecar: dict | None = None,
) -> MockEffects:
    """A paper booked the production way with a partial pack of `packed` (DOC)."""
    first = MockEffects(inference_responses=list(responses))
    pack = await ca._pack_windowed(first, packed, {})
    assert pack["status"] == "packed"
    assert pack["quality"]["windows_passed"] >= 2
    files = {
        f"databank/markdown/{key}.md": md,
        f"databank/dataset/{key}.json": json.dumps(
            {"paper_key": key, "data": pack["data"], "provenance": {"model": "muse"}}
        ),
    }
    if sidecar is not None:
        files[f"databank/table_triage/{key}.json"] = json.dumps(sidecar)
    rec = {
        "paper_key": key,
        "title": "T",
        "extraction_status": "extracted",
        "figure_count": 0,
        "review_status": "accepted",
        "pack_status": "packed",
        "dataset_path": f"databank/dataset/{key}.json",
        "pack_quality": pack["quality"],
    }
    files["databank/papers.jsonl"] = json.dumps(rec) + "\n"
    base = MockEffects(files=files, pool_health={"kvPoolTokens": 65536})
    base._llmvp_domains = {
        "repack_remote": {
            "endpoint": "http://192.168.1.76:8008/graphql",
            "model": "gemma-4-12b-3060",
            "seat_tokens": 49152,
        }
    }
    await fold_pack_into_registry(base, {}, pack["data"], key)
    return base


def _lane(base: MockEffects, responses) -> ChildEffects:
    base._inference_responses = list(responses)
    base._inference_index = 0
    return ChildEffects(base, branch="lane:repack_r1", inference_domain="repack_remote")


def _si(fx) -> StepInput:
    return StepInput(
        context={},
        params={},
        inputs={},
        meta=FlowMeta(flow_name="repack_drain", step_id="drain"),
        effects=fx,
    )


def _turns(base) -> int:
    return len([c for c in base.calls if c.method == "run_inference"])


@pytest.mark.asyncio
async def test_only_the_missed_windows_run_and_a_pass_merges_into_the_stored_pack():
    base = await _booked_partial()
    fx = _lane(base, [json.dumps({}), json.dumps({}), BANDS])
    out = await action_repack_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "repaired 1/2 missed window(s)"
    assert _turns(base) == 3, "window 0 twice, window 2 once; 1 and 3 never re-run"

    env = json.loads((await base.read_file("databank/dataset/p.json")).content)
    assert env["data"] == {
        "laser_nm": 532,
        "accumulations": 10,
        "sample_count": 3,
        "raman_peak_wavenumber_cm-1": [465, 1091],
    }
    assert env["provenance"]["model"] == "muse", "the original packer stays named"
    assert [r["window"] for r in env["provenance"]["window_repairs"]] == [2]
    assert env["provenance"]["window_repairs"][0]["model"] == "gemma-4-12b-3060"

    q = (await read_databank(fx))["p"]["pack_quality"]
    assert q["windows_passed"] == 3
    rows = {o["window"]: o for o in q["window_outcomes"]}
    assert rows[2]["passed"] and rows[2]["repaired_by"] == "gemma-4-12b-3060"
    assert rows[2]["repair_rounds"] == 1
    assert not rows[0]["passed"] and rows[0]["repair_rounds"] == 1
    assert rows[0]["repair_feedback"] == "output was not a JSON object"
    assert "repair_rounds" not in rows[1], "a passed window is never spent on"
    assert [(r["window"], r["passed"]) for r in q["window_repairs"]] == [
        (0, False),
        (2, True),
    ]

    reg = json.loads((await base.read_file(KEY_REGISTRY_PATH)).content)
    assert reg["laser_nm"]["count"] == 1, "the paper's booked keys are not re-counted"
    assert reg["raman_peak_wavenumber_cm-1"]["count"] == 1


@pytest.mark.asyncio
async def test_a_failed_round_changes_no_data_and_the_cap_retires_the_window():
    base = await _booked_partial()
    before = (await base.read_file("databank/dataset/p.json")).content
    rounds = [json.dumps({}), json.dumps({}), INVENTED, INVENTED]
    for n in (1, 2):
        _CURATE_BOOKED.clear()
        fx = _lane(base, rounds)
        out = await action_repack_drain_batch(_si(fx))
        assert out.result["outcomes"][0]["outcome"] == "repaired 0/2 missed window(s)"
        assert (await base.read_file("databank/dataset/p.json")).content == before
        rec = (await read_databank(fx))["p"]
        rows = {o["window"]: o for o in rec["pack_quality"]["window_outcomes"]}
        assert rows[2]["repair_rounds"] == n
        assert "UNGROUNDED" in rows[2]["repair_feedback"]
    assert missed_windows_owed(rec) == [], "two rounds, then the window is retired"
    _CURATE_BOOKED.clear()
    out = await action_repack_drain_batch(_si(_lane(base, [])))
    assert out.result["attempted"] == 0
    assert len(rec["pack_quality"]["window_repairs"]) == 4


@pytest.mark.asyncio
async def test_a_changed_doc_is_marked_stale_and_never_repaired_by_guesswork():
    base = await _booked_partial(md=DOC + "## Appendix\n\nA table of 12 sites.\n\n")
    fx = _lane(base, [BANDS])
    out = await action_repack_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"].startswith("window map stale")
    assert _turns(base) == 0
    rec = (await read_databank(fx))["p"]
    stale = rec["pack_quality"]["window_map_stale"]
    assert (stale["windows_booked"], stale["windows_now"]) == (4, 5)
    assert missed_windows_owed(rec) == []
    # queued for the full repack it was "left for" (28 sat orphaned as packed, 2026-10-17); the booked
    # dataset itself stays as it was until that repack replaces it
    assert rec["pack_status"] == "needs_repack"
    env = json.loads((await base.read_file("databank/dataset/p.json")).content)
    assert env["provenance"]["model"] == "muse", "the booked pack is untouched"


@pytest.mark.asyncio
async def test_a_map_cut_from_the_corrected_tables_is_repaired_not_stale():
    """The pack cuts the table-CORRECTED doc; the repair used to cut only the raw
    one, so every corrected paper's fresh partial read as stale and looped
    through full repacks (69 of 97 stale flags, 2026-10-18)."""
    from agent.actions.table_triage_actions import _sha, apply_corrections

    broken = "<table><tr><td>Band</td><td>cm-1</td></tr><tr><td>465 quartz</td><td></td></tr></table>"
    fixed = (
        "<table><tr><td>Band</td><td>cm-1</td></tr>"
        "<tr><td>quartz, the A1 mode of the sample</td><td>465</td></tr></table>"
    )
    side = {
        "tables": [
            {
                "index": 0,
                "sha": _sha(broken),
                "verdict": "wrong",
                "apply": True,
                "html": fixed,
            }
        ]
    }
    md = DOC + "## Table\n\n" + broken + "\n\n"
    corrected = apply_corrections(md, side)
    assert fixed in corrected and broken not in corrected
    table = json.dumps({"band_cm-1": 465})
    base = await _booked_partial(
        md=md, packed=corrected, responses=FIRST_PACK + [table], sidecar=side
    )
    fx = _lane(base, [json.dumps({}), json.dumps({}), BANDS])
    out = await action_repack_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["outcome"] == "repaired 1/2 missed window(s)"
    rec = (await read_databank(fx))["p"]
    assert "window_map_stale" not in rec["pack_quality"]
    assert rec["pack_status"] == "packed"


@pytest.mark.asyncio
async def test_a_pack_still_owed_comes_before_any_window_repair():
    base = await _booked_partial()
    owed = {
        "paper_key": "q",
        "title": "Q",
        "doi": "10.1/q",
        "license": "cc-by",
        "year": 2024,
        "extraction_status": "extracted",
        "figure_count": 0,
        "review_status": "accepted",
        "pack_status": "needs_repack",
    }
    await base.write_file(
        "databank/papers.jsonl",
        (await base.read_file("databank/papers.jsonl")).content
        + json.dumps(owed)
        + "\n",
    )
    await base.write_file(
        "databank/markdown/q.md", "# R\n\nQuartz shows a band at 465 cm-1.\n"
    )
    monkey = json.dumps({"raman_peak_wavenumber_cm-1": [465]})
    out = await action_repack_drain_batch(_si(_lane(base, [monkey])))
    assert out.result["outcomes"][0]["paper_key"] == "q"


@pytest.mark.asyncio
async def test_a_repairs_first_host_repairs_before_the_owed_pack():
    """2026-10-17: missed-window repairs grew 42 -> 161 papers behind the packs; a host the fleet marks
    repack_repairs_first takes the repair first and packs only when none is owed."""
    base = await _booked_partial()
    owed = {"paper_key": "q", "title": "Q", "doi": "10.1/q", "license": "cc-by", "year": 2024,
            "extraction_status": "extracted", "figure_count": 0, "review_status": "accepted",
            "pack_status": "needs_repack"}  # fmt: skip
    await base.write_file(
        "databank/papers.jsonl",
        (await base.read_file("databank/papers.jsonl")).content
        + json.dumps(owed)
        + "\n",
    )
    await base.write_file(
        "databank/markdown/q.md", "# R\n\nQuartz shows a band at 465 cm-1.\n"
    )
    base._llmvp_domains["mac"] = dict(base._llmvp_domains["repack_remote"])
    base._fleet_view = {"repairs_first_hosts": ["mac"]}
    base._inference_responses = [json.dumps({}), json.dumps({}), BANDS]
    base._inference_index = 0
    fx = ChildEffects(base, branch="lane:repack_mac1", inference_domain="mac")
    out = await action_repack_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["paper_key"] == "p"
    assert out.result["outcomes"][0]["outcome"].startswith("repaired")


@pytest.mark.asyncio
@pytest.mark.parametrize("lane, first", [("lane:repack2", "p"), ("lane:repack3", "q")])
async def test_only_the_first_n_lanes_of_a_host_repair_first(lane, first):
    """repack_repairs_first: 2 on the local host -- repack and repack2 take repairs first, repack3 packs."""
    base = await _booked_partial()
    owed = {"paper_key": "q", "title": "Q", "doi": "10.1/q", "license": "cc-by", "year": 2024,
            "extraction_status": "extracted", "figure_count": 0, "review_status": "accepted",
            "pack_status": "needs_repack"}  # fmt: skip
    await base.write_file(
        "databank/papers.jsonl",
        (await base.read_file("databank/papers.jsonl")).content
        + json.dumps(owed)
        + "\n",
    )
    await base.write_file(
        "databank/markdown/q.md", "# R\n\nQuartz shows a band at 465 cm-1.\n"
    )
    base._fleet_view = {"repairs_first_hosts": {"local": 2}}
    base._inference_responses = [json.dumps({}), json.dumps({}), BANDS]
    base._inference_index = 0
    fx = ChildEffects(base, branch=lane, inference_domain="")
    out = await action_repack_drain_batch(_si(fx))
    assert out.result["outcomes"][0]["paper_key"] == first
