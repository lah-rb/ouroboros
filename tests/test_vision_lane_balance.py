"""Figtext and table triage share muse's vision streams; each drain's share
follows its lane count, so the counts are the balance knob (operator,
2026-10-06: favour table triage until its backlog clears)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.scheduler import worker_pool as wp


def _vision_names():
    return [ln.name for ln in wp._all_scraper_lanes({}) if ln.resource == "vision_ctx"]


def test_defaults_keep_four_figtext_and_three_table_triage_lanes(monkeypatch):
    monkeypatch.delenv("OUROBOROS_FIGTEXT_LANES", raising=False)
    monkeypatch.delenv("OUROBOROS_TABLE_TRIAGE_LANES", raising=False)
    assert _vision_names() == [
        "figtext", "figtext2", "figtext3", "figtext4",
        "table_triage", "table_triage2", "table_triage3",
    ]  # fmt: skip


def test_the_env_rebalances_the_vision_lanes(monkeypatch):
    monkeypatch.setenv("OUROBOROS_FIGTEXT_LANES", "2")
    monkeypatch.setenv("OUROBOROS_TABLE_TRIAGE_LANES", "5")
    names = _vision_names()
    assert [n for n in names if n.startswith("figtext")] == ["figtext", "figtext2"]
    assert [n for n in names if n.startswith("table_triage")] == [
        "table_triage", "table_triage2", "table_triage3", "table_triage4", "table_triage5",
    ]  # fmt: skip
    lanes = {ln.name: ln for ln in wp._all_scraper_lanes({})}
    assert lanes["table_triage5"].flow == "table_triage_drain"
    monkeypatch.setenv("OUROBOROS_FIGTEXT_LANES", "nonsense")
    assert sum(n.startswith("figtext") for n in _vision_names()) == 4


def test_the_drain_profiles_favour_figure_reading_once_triage_cleared():
    """2026-10-06 the split favoured table triage (2 + 5) until its backlog
    cleared; it cleared 2026-10-07 and figure reading is the critical path:
    one figtext lane per vision stream, one table-triage lane for new accepts."""
    from tools.transition_3060 import COMMON_ENV

    # 4 + 1 starved triage (refused while the vision queue is non-empty): 3 + 2
    assert COMMON_ENV["OUROBOROS_FIGTEXT_LANES"] == "3"
    assert COMMON_ENV["OUROBOROS_TABLE_TRIAGE_LANES"] == "2"


def test_the_vision_brief_reports_average_requests_per_phase():
    """Integrated request-seconds differenced over wall time are the
    average number of requests in each phase (LLMVP vision_phases)."""
    from agent.effects.capacity import vision_phase_brief

    prev = {"t": 0.0, "visionStreamsCap": 4, "visionRequests": 100,
            "visionSemWaitS": 0, "visionSeatWaitS": 0, "visionEncoderWaitS": 0,
            "visionInstallS": 0, "visionDecodeS": 0}  # fmt: skip
    cur = dict(prev, t=300.0, visionRequests=141, visionSemWaitS=240.0,
               visionSeatWaitS=183.0, visionInstallS=96.0, visionDecodeS=813.0)  # fmt: skip
    brief = vision_phase_brief(prev, cur)
    assert brief == (
        "4 streams: decode 2.71 install 0.32 encoder 0.00 seat 0.61 sem 0.80"
        " | 41 req (492/h)"
    )
    # a server restart (counters went backwards) or no elapsed time: nothing
    assert vision_phase_brief(cur, prev) == ""
    assert vision_phase_brief(cur, cur) == ""


@pytest.mark.asyncio
async def test_the_feed_reads_vision_phases_best_effort():
    from agent.effects.capacity import CapacityFeed

    async def _old_server(q):
        return {"errors": [{"message": "Cannot query field 'visionStreamsCap'"}]}

    async def _new_server(q):
        return {"data": {"health": {"capacity": {
            "visionStreamsCap": 4, "visionRequests": 7, "visionSemWaitS": 1.5,
            "visionSeatWaitS": 0, "visionEncoderWaitS": 0, "visionInstallS": 2,
            "visionDecodeS": 9}}}}  # fmt: skip

    assert await CapacityFeed("u", post_fn=_old_server).vision_phases() is None
    assert await CapacityFeed("u").vision_phases() is None  # no poster
    got = await CapacityFeed("u", post_fn=_new_server).vision_phases()
    assert got["visionStreamsCap"] == 4 and got["visionDecodeS"] == 9 and "t" in got


@pytest.mark.asyncio
async def test_the_lane_report_carries_the_vision_brief(caplog):
    import logging

    from agent.scheduler.worker_pool import Lane, WorkerPool

    reads = iter([
        {"t": 0.0, "visionStreamsCap": 4, "visionRequests": 0, "visionDecodeS": 0.0},
        {"t": 100.0, "visionStreamsCap": 4, "visionRequests": 10, "visionDecodeS": 250.0},
    ])  # fmt: skip

    class _Feed:
        def snapshot(self):
            return None

        async def vision_phases(self):
            return next(reads)

    pool = WorkerPool(
        None, [Lane(name="x", flow="f", resource="paddle")],
        capacity_model=SimpleNamespace(_feed=_Feed()),
    )  # fmt: skip
    assert await pool._vision_brief() == ""  # first read is the baseline
    brief = await pool._vision_brief()
    assert brief.startswith("4 streams: decode 2.50")
    with caplog.at_level(logging.INFO):
        pool._emit_report(brief)
    assert "| vision 4 streams: decode 2.50" in caplog.text
