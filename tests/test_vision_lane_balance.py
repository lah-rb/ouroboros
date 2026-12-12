"""Figtext and table triage share muse's vision streams; each drain's share
follows its lane count, so the counts are the balance knob (operator,
2026-10-06: favour table triage until its backlog clears)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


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
