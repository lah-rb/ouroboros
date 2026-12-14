"""A faulted pack window costs that window; a faulting paper backs off.

2026-10-07: four pack-only papers faulted every round ("empty response text",
loops, dropped connections); each fault aborted the whole pack, the round
declined unbooked and pack-only-first re-selected the same paper, so the
local curate lanes cycled on them and reviews fell from ~10/h to ~1/h (the
2026-09-06 lane sink, see memory pack-only-first-was-a-lane-sink).
"""

from __future__ import annotations

import pytest

from agent.actions import curation_actions as ca
from agent.effects.mock import MockEffects
from tests.conftest import PACK_DOC as DOC  # 4 windows at 20-token targets


@pytest.fixture(autouse=True)
def _windows(monkeypatch):
    monkeypatch.setenv("OUROBOROS_PACK_WINDOW_TOKENS", "20")
    monkeypatch.setenv("OUROBOROS_PACK_WINDOW_CAP", "60")
    ca._CURATE_FAULT_BACKOFF.clear()


def _one_window(faulty: set[int], data=None):
    async def fake(effects, w, total, registry, aliases, prior_keys, **kw):
        if w.index in faulty:
            raise ca._CurateTransportFault("empty response text")
        return (
            (data or {f"k{w.index}": w.index}),
            {"passed": True, "feedback": ""},
            1,
            [],
        )

    return fake


@pytest.mark.asyncio
async def test_one_faulted_window_is_recorded_unpassed_and_the_pack_completes(
    monkeypatch,
):
    monkeypatch.setattr(ca, "_pack_one_window", _one_window({2}))
    monkeypatch.setattr(ca, "_run_pack_gates", lambda merged, doc, reg: {
        "passed": True, "grounding": {"grounding_rate": 1.0, "numeric_leaves": 0, "ungrounded": []},
        "registry": {"new_keys": [], "reused_keys": []}, "near_dups": [], "feedback": ""})  # fmt: skip
    saved = {}

    async def keep(i, rec):
        saved[i] = rec

    out = await ca._pack_windowed(MockEffects(), DOC, {}, on_window=keep)
    assert out["status"] == "packed" and out["quality"]["windows_faulted"] == 1
    w2 = [o for o in out["quality"]["window_outcomes"] if o["window"] == 2][0]
    assert w2["passed"] is False and "empty response" in w2["faulted"]
    assert (
        2 not in saved
    ), "a faulted window is never handed to on_window (a resume re-runs it)"
    rec = {
        "review_status": "accepted",
        "pack_status": "packed",
        "pack_quality": out["quality"],
    }
    assert [o["window"] for o in ca.missed_windows_owed(rec)] == [
        2
    ], "the repair owes it"


@pytest.mark.asyncio
async def test_a_run_of_faults_or_nothing_passed_raises_unbooked(monkeypatch):
    monkeypatch.setattr(ca, "_pack_one_window", _one_window({1, 2, 3}))
    with pytest.raises(ca._CurateTransportFault):
        await ca._pack_windowed(MockEffects(), DOC, {})
    monkeypatch.setattr(ca, "_pack_one_window", _one_window({0, 1, 2, 3}))
    with pytest.raises(ca._CurateTransportFault):
        await ca._pack_windowed(MockEffects(), DOC, {})


#: A fifth section: five windows, so a run of three can be told from two in
#: a row and from three apart.
DOC5 = DOC + "## Outlook\n\nA second sample of 7 grains is planned.\n\n"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "faulty", [{1, 2}, {0, 2, 4}], ids=["two_in_a_row", "three_apart"]
)
async def test_faults_short_of_a_run_of_three_cost_only_their_windows(
    monkeypatch, faulty
):
    """THREE faults IN A ROW are an outage (_PACK_FAULT_RUN); fewer, or more
    that are not consecutive, cost their windows and the pack completes with
    them owed. A drift to two would bring back unbooked rounds on papers with
    two adjacent bad windows (the 2026-10-07 lane sink); neither the number
    nor "in a row" was pinned (2026-12-13 audit)."""
    monkeypatch.setattr(ca, "_pack_one_window", _one_window(faulty))
    monkeypatch.setattr(ca, "_run_pack_gates", lambda merged, doc, reg: {
        "passed": True, "grounding": {"grounding_rate": 1.0, "numeric_leaves": 0, "ungrounded": []},
        "registry": {"new_keys": [], "reused_keys": []}, "near_dups": [], "feedback": ""})  # fmt: skip
    out = await ca._pack_windowed(MockEffects(), DOC5, {})
    assert out["status"] == "packed"
    assert out["quality"]["windows"] == 5
    rec = {"review_status": "accepted", "pack_status": "packed",
           "pack_quality": out["quality"]}  # fmt: skip
    assert {o["window"] for o in ca.missed_windows_owed(rec)} == faulty


@pytest.mark.asyncio
async def test_a_seat_refusal_still_propagates(monkeypatch):
    from agent.effects.protocol import FailureKind, InferenceResult, Oversize

    calls = []

    async def refuse(effects, w, total, registry, aliases, prior_keys, **kw):
        calls.append(w.index)
        refused = InferenceResult(
            text="",
            tokens_generated=0,
            error="GraphQL errors: Combined prompt length (146344) exceeds the "
            "model's per-stream context limit",
            failure=FailureKind.OVERSIZE,
            oversize=Oversize(scope="stream", prompt_tokens=146344, limit=131072),
        )
        raise ca._CurateTransportFault(str(refused.error), refused)

    monkeypatch.setattr(ca, "_pack_one_window", refuse)
    with pytest.raises(ca._CurateTransportFault):
        await ca._pack_windowed(MockEffects(), DOC, {})
    assert len(calls) == 1, "re-raised at the first window, for routing"


def test_fault_backoff_doubles_and_caps(monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(ca.time, "monotonic", lambda: t[0])
    assert ca._note_transport_fault("k") == 20 * 60 and ca._in_fault_backoff("k")
    assert ca._note_transport_fault("k") == 40 * 60
    for _ in range(10):
        wait = ca._note_transport_fault("k")
    assert wait == 4 * 3600
    t[0] += 4 * 3600 + 1
    assert not ca._in_fault_backoff("k") and not ca._in_fault_backoff("other")


@pytest.mark.asyncio
async def test_the_selectors_pass_over_a_paper_in_fault_backoff():
    from agent.databank import read_databank
    from tests.conftest import clear_curate_state, curate_bank_files, curate_paper

    clear_curate_state()
    rec = curate_paper("op", review_status="accepted", figtext_status="figtext_done",
               curation_method="operator_accept")  # fmt: skip
    fx = MockEffects(
        files=curate_bank_files([rec], {"op": "text " * 50}),
        pool_health={"kvPoolTokens": 65536},
    )
    db = await read_databank(fx)
    ca._note_transport_fault("op")
    assert await ca.select_curate_paper(fx, db, 400_000) == ("", "")
    ca._CURATE_FAULT_BACKOFF.clear()
    assert await ca.select_curate_paper(fx, db, 400_000) == ("op", "")
