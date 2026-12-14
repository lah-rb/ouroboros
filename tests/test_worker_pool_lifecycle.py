"""The pool's lifecycle around a mission run.

The pool is opt-in by flow set: a mission on a set its CUE does not mark
`pooled` gets no pool, no capacity feed, and no behavioural change whatsoever. A
pooled mission runs its fleet block's lanes and does not start without one.
"""

from __future__ import annotations


import pytest

from agent.scheduler.fleet import FleetError, derive_fleet
from agent.flow_sets import FLOW_SETS
from agent.scheduler.lifecycle import worker_pool_for
from tests.conftest import REPO_ROOT

FLOWS = str(REPO_ROOT / "flows")


class _Fx:
    """Minimal effects: a flow set, its fleet block (derived from no routes
    and no env knobs), and a record of what got started."""

    def __init__(self, flow_set, fleet=None):
        self._flow_set = flow_set
        self._fleet = derive_fleet({}, {}) if fleet is None else fleet
        self.capacity_started = False
        self.capacity_stopped = False
        self.working_directory = "/tmp/wd"

    async def load_mission(self):
        class _Cfg:
            flow_set = self._flow_set

        class _M:
            config = _Cfg()

        return _M()

    def capacity_start(self):
        self.capacity_started = True

    async def capacity_stop(self):
        self.capacity_stopped = True


@pytest.mark.asyncio
async def test_a_mission_on_an_unpooled_set_gets_no_pool_and_no_feed():
    fx = _Fx("extractor")
    async with worker_pool_for(fx, flows_dir=FLOWS) as pool:
        assert pool is None
    assert not fx.capacity_started, "an unpooled mission must not even open a feed"


@pytest.mark.asyncio
async def test_an_unknown_or_unreadable_mission_gets_no_pool():
    class _Broken:
        working_directory = ""

        async def load_mission(self):
            raise RuntimeError("no mission")

    async with worker_pool_for(_Broken(), flows_dir=FLOWS) as pool:
        assert pool is None


@pytest.mark.asyncio
async def test_a_pooled_mission_starts_lanes_and_stops_them_cleanly():
    fx = _Fx("scraper_v3")
    async with worker_pool_for(fx, flows_dir=FLOWS) as pool:
        assert pool is not None
        # The set assertion pins the LIVE lane roster so a lane can't
        # vanish silently. Translate lanes reopened 2026-08-29 as the
        # post-accept gated lanes the 2026-08-22 closure prescribed.
        assert {ln.name for ln in pool.lanes} == {
            "ocr",
            "figtext",
            "figtext2",  # second vision lane, 2026-08-26 figtext campaign
            "figtext3",  # third lane, P5 ramp (server at 3 streams)
            "figtext4",  # fourth lane, P5 ramp step 2
            "table_triage",  # OCR table correction before the pack (2026-10-03)
            "table_triage2",
            "table_triage3",
            "translate",  # post-accept translation, reopened 2026-08-29
            # translate2 restored 2026-08-30: one lane was REFUSED (not
            # empty) by five dynamic curate lanes claiming the whole free
            # pool, cutting translation 84%. Seven text lanes against six
            # seats is deliberate over-subscription so the split rebalances.
            "translate2",
            # translate3/4 added 2026-09-18 for the post-OCR translation
            # stretch (operator approval); text_seat inflight 7 -> 9.
            "translate3",
            "translate4",
            "curate",
            "curate2",
            "curate3",
            "curate4",
            "curate5",
            # NO curate_r lanes: this mission routes no curate_remote, and an
            # unrouted remote lane would run on the LOCAL server unadmitted
            # (built only when routed since 2026-10-08; see
            # tests/test_worker_pool_remote_lane.py for the routed roster).
            "recover",
            "biblio",
        }
        # Lanes reach the real drain flows by name from the global
        # registry.
        assert {ln.flow for ln in pool.lanes} <= set(pool.flow_registry)
        assert pool.inputs["working_directory"] == "/tmp/wd"
    assert pool.stopping, "the pool must be stopped on the way out"
    assert fx.capacity_stopped


@pytest.mark.asyncio
async def test_a_pooled_mission_without_a_fleet_block_does_not_start():
    """Its lanes are the fleet's: without a block the mission stops with a
    message naming what to add, before any feed opens."""
    fx = _Fx("scraper_v3", fleet={})
    with pytest.raises(FleetError, match="no fleet block.*tools/fleet.py"):
        async with worker_pool_for(fx, flows_dir=FLOWS):
            pass
    assert not fx.capacity_started


@pytest.mark.asyncio
async def test_the_mission_still_runs_when_the_pool_cannot_start(monkeypatch):
    """The controller alone is a working pipeline, just a slower one. A
    scheduler that fails to start must never take the mission with it."""

    def boom(*a, **k):
        raise RuntimeError("registry exploded")

    monkeypatch.setattr("agent.loop._load_flows", boom)
    async with worker_pool_for(_Fx("scraper_v3"), flows_dir=FLOWS) as pool:
        assert pool is None  # degraded, not raised


@pytest.mark.asyncio
async def test_the_deadline_is_handed_to_the_pool():
    fx = _Fx("scraper_v3")
    async with worker_pool_for(fx, flows_dir=FLOWS, max_wall_clock_s=123) as pool:
        assert pool.deadline is not None


def test_only_the_lane_scrapers_are_pooled():
    assert {n for n, s in FLOW_SETS.items() if s.pooled} == {"scraper_v3"}


@pytest.mark.asyncio
async def test_an_exception_from_the_mission_passes_through_untouched():
    """CAUGHT LIVE on the first pooled run. The startup guard originally
    wrapped the `yield`, so it caught whatever the mission body raised —
    including the budget-park RuntimeError that is the NORMAL end of a
    bounded run — logged it as a startup failure, and then yielded a
    second time. That breaks the context-manager protocol and replaces
    the real error with 'generator didn't stop after athrow()', which is
    how a clean cycle-limit park came back looking like a crash.
    """
    fx = _Fx("scraper_v3")
    with pytest.raises(RuntimeError, match="Mission parked as paused"):
        async with worker_pool_for(fx, flows_dir=FLOWS):
            raise RuntimeError("Agent completed 3 cycles. Mission parked as paused")
    # And the pool still shut down on the way out.
    assert fx.capacity_stopped


@pytest.mark.asyncio
async def test_the_pool_stops_even_when_the_mission_raises():
    fx = _Fx("scraper_v3")
    seen = {}
    with pytest.raises(ValueError):
        async with worker_pool_for(fx, flows_dir=FLOWS) as pool:
            seen["pool"] = pool
            raise ValueError("boom")
    assert seen["pool"] is not None and seen["pool"].stopping
