"""Fleet wiring into the worker pool (symmetric lanes P2).

- lanes_for_mission: no fleet -> the legacy builders; a fleet -> its plan,
  with routes merged into the effects' llmvp_domains; an invalid fleet runs
  NO lanes and says why; OUROBOROS_DISABLE_LANES stays the emergency switch.
- WorkerPool.reconcile: starts missing lanes, retires extra ones
  cooperatively -- a busy lane finishes the unit in hand, an idle lane leaves
  without sleeping out its backoff.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from agent.scheduler import fleet as F
from agent.scheduler.worker_pool import Lane, WorkerPool
from tests.test_fleet import _domains


class _Fx:
    def __init__(self, fleet=None, domains=None):
        self._fleet = fleet or {}
        self._llmvp_domains = dict(domains or {})
        self._llmvp_endpoint = "http://localhost:8008/graphql"


def test_no_fleet_is_the_legacy_lane_set(monkeypatch):
    from agent.scheduler.worker_pool import lanes_for_scraper

    monkeypatch.delenv("OUROBOROS_DISABLE_LANES", raising=False)
    fx = _Fx(domains=_domains("qwen3-next-80b-a3", "repack"))
    lanes, caps = F.lanes_for_mission(fx)
    assert caps is None
    assert [ln.name for ln in lanes] == [
        ln.name for ln in lanes_for_scraper(fx._llmvp_domains)
    ]


def test_a_fleet_supplies_lanes_caps_and_routes(monkeypatch, caplog):
    monkeypatch.delenv("OUROBOROS_DISABLE_LANES", raising=False)
    monkeypatch.setenv("OUROBOROS_FIGTEXT_LANES", "7")
    fleet = F.derive_fleet({}, _domains("muse-glimmer-30b-mac", "repack"))
    fleet["lanes"]["figtext"] = {"local": 2, "mac": 1}
    fx = _Fx(fleet=fleet, domains={})
    with caplog.at_level(logging.WARNING, logger="agent.scheduler.fleet"):
        lanes, caps = F.lanes_for_mission(fx)
    names = {ln.name for ln in lanes}
    assert {"figtext", "figtext2", "figtext_mac1"} <= names and "figtext3" not in names
    assert (
        fx._llmvp_domains["mac"]["model"] == "muse-glimmer-30b-mac"
    ), "routes merged in"
    assert caps["vision@mac"] == 1 and caps["text_seat"] == 9
    assert any("OUROBOROS_FIGTEXT_LANES" in r.getMessage() for r in caplog.records)


def test_disable_lanes_is_still_the_emergency_switch(monkeypatch):
    monkeypatch.setenv("OUROBOROS_DISABLE_LANES", "curate5,ocr")
    fleet = F.derive_fleet({}, _domains("qwen3-next-80b-a3", "ocr"))
    lanes, _ = F.lanes_for_mission(_Fx(fleet=fleet))
    names = {ln.name for ln in lanes}
    assert "curate5" not in names and "curate4" in names
    assert not [ln for ln in lanes if ln.flow == "ocr_drain"]


def test_an_invalid_fleet_runs_no_lanes(caplog):
    with caplog.at_level(logging.ERROR, logger="agent.scheduler.fleet"):
        lanes, caps = F.lanes_for_mission(_Fx(fleet={"hosts": {}, "lanes": {}}))
    assert lanes == [] and caps is None
    assert any("INVALID" in r.getMessage() for r in caplog.records)


def _pool(lanes, run):
    pool = WorkerPool(effects=None, lanes=lanes)
    pool._run_flow = run  # type: ignore[method-assign]
    pool._min_unit_s = 0.0
    return pool


@pytest.mark.asyncio
async def test_reconcile_starts_and_retires_lanes():
    ran: list[str] = []

    async def run(lane):
        ran.append(lane.name)
        return None  # idle -> the lane backs off

    a = Lane(name="a", flow="f", resource="r", idle_backoff_s=600.0, seats=0)
    b = Lane(name="b", flow="f", resource="r", idle_backoff_s=600.0, seats=0)
    pool = _pool([a], run)
    pool.start()
    await asyncio.sleep(0.05)
    out = pool.reconcile([a, b])
    assert out == {"started": ["b"], "retired": []}
    await asyncio.sleep(0.05)
    t0 = asyncio.get_running_loop().time()
    out = pool.reconcile([b])
    assert out["retired"] == ["a"]
    await asyncio.wait_for(pool._lane_tasks["a"], timeout=2.0)
    assert asyncio.get_running_loop().time() - t0 < 1.0, "an idle lane leaves at once"
    assert [ln.name for ln in pool.lanes] == ["b"]
    assert pool.reconcile([b]) == {"started": [], "retired": []}, "idempotent"
    await pool.stop()


@pytest.mark.asyncio
async def test_a_busy_lane_finishes_its_unit_before_it_retires():
    started, finished = asyncio.Event(), []
    release = asyncio.Event()

    async def run(lane):
        started.set()
        await release.wait()
        finished.append(lane.name)
        return "done"

    a = Lane(name="a", flow="f", resource="r", seats=0)
    pool = _pool([a], run)
    pool.start()
    await started.wait()
    pool.reconcile([])
    await asyncio.sleep(0.05)
    assert not pool._lane_tasks["a"].done(), "never cancelled mid-unit"
    release.set()
    await asyncio.wait_for(pool._lane_tasks["a"], timeout=2.0)
    assert finished == ["a"] and pool.state["a"].units_done == 1
    await pool.stop()
