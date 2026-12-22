"""Per-host admission (symmetric lanes P3, 2026-10-08).

A remote host is admitted on ITS feed, never this machine's. The `liveness`
policy refuses only when the host is unreachable, not serving, or fatal --
a connected server that has published no snapshot yet (a freshly swapped or
idle LLMVP) is up. Admission "none" (the default for remote hosts) is exactly
today's remote-lane behaviour.
"""

from __future__ import annotations

import time

import pytest

from agent.effects.capacity import CapacityFeed, Snapshot
from agent.scheduler import fleet as F
from agent.scheduler.capacity_model import CapacityModel
from agent.scheduler.worker_pool import Lane, WorkerPool
from tests.conftest import fleet_domains


def _snap(**kw) -> Snapshot:
    base = dict(free_cells=1000, seats_free=1, waiting=0, serving=True, source="ws")
    base.update(kw)
    return Snapshot(**base)


def test_link_state():
    feed = CapacityFeed("http://mac:8008/graphql")
    assert feed.link_state() == "unknown"
    feed._last_fail = time.monotonic()
    assert feed.link_state() == "down"
    feed._last_ok = time.monotonic() + 1
    assert feed.link_state() == "up"
    feed._last_ok, feed._last_fail = None, None
    feed._connected = True  # connected, nothing published yet: UP (R7)
    assert feed.link_state() == "up"


class _Feed:
    def __init__(self, state, snap=None):
        self.state, self.snap = state, snap

    def link_state(self):
        return self.state

    def snapshot(self):
        return self.snap


def test_liveness_refuses_only_an_unreachable_or_broken_host():
    up = CapacityModel(_Feed("up"), policy="liveness")
    assert up.admit("x", 0, 0).admitted
    assert not CapacityModel(_Feed("down"), policy="liveness").admit("x", 0, 0).admitted
    busy = _snap(waiting=5, free_cells=0, seats_free=0)
    assert (
        CapacityModel(_Feed("up", busy), policy="liveness").admit("x", 0, 0).admitted
    ), "liveness ignores queue depth and cells"
    parked = _snap(serving=False)
    assert (
        not CapacityModel(_Feed("up", parked), policy="liveness")
        .admit("x", 0, 0)
        .admitted
    )


def test_each_lane_is_admitted_on_its_own_host():
    local_model, mac_model = object(), object()
    pool = WorkerPool(effects=None, lanes=[], capacity_model=local_model,
                      host_models={"mac": mac_model})  # fmt: skip
    assert (
        pool._model_for(Lane("figtext", "f", "vision_ctx", host="local")) is local_model
    )
    assert (
        pool._model_for(Lane("curate", "f", "text_seat")) is local_model
    )  # legacy local
    assert (
        pool._model_for(Lane("recover", "f", "network", host="network")) is local_model
    )
    assert (
        pool._model_for(
            Lane("figtext_mac1", "f", "vision@mac", domain="mac", host="mac")
        )
        is mac_model
    )
    assert (
        pool._model_for(
            Lane("repack_r1", "f", "any@box", domain="repack_remote", host="box")
        )
        is None
    )
    assert (
        pool._model_for(Lane("curate_r1", "f", "text@mac", domain="curate_remote"))
        is None
    )


@pytest.mark.asyncio
async def test_a_down_host_holds_its_lanes_and_the_report_names_it():
    ran = []

    async def run(lane):
        ran.append(lane.name)
        return "done"

    lane = Lane(
        "figtext_mac1", "figtext_drain", "vision@mac", seats=0, domain="mac", host="mac"
    )
    pool = WorkerPool(effects=None, lanes=[lane],
                      host_models={"mac": CapacityModel(_Feed("down"), policy="liveness")})  # fmt: skip
    pool._run_flow = run  # type: ignore[method-assign]
    assert await pool._one_unit(lane, pool.state[lane.name]) is False
    assert ran == [] and "host unreachable" in pool._last_refusal


def test_host_models_follow_the_fleet_admission():
    fleet = F.derive_fleet({}, fleet_domains("muse-glimmer-30b-mac", "repack"))
    fleet["lanes"]["figtext"] = {"local": 3, "mac": 1}
    fleet["hosts"]["mac"]["admission"] = "liveness"
    started = []

    class _Fx:
        _fleet = fleet

        def capacity_host_feed(self, domain):
            started.append(domain)
            return _Feed("up")

    plan = F.desired_lanes(fleet, local_endpoint="x")
    models = F.host_models_for(_Fx(), plan.lanes)
    assert set(models) == {"mac"} and models["mac"].policy == "liveness"
    assert started and started[0] in {"mac", "curate_remote", "table_triage_remote"}
    assert "box" not in models, "admission none: today's behaviour"


@pytest.mark.asyncio
async def test_an_ocr_lane_a_secondary_serves_is_gated_on_the_secondarys_entry():
    """2026-12-21: OCR on the local paddle (a secondary beside muse) was
    refused while muse's queue was deep and paddle idle. The pool hands the
    lane's served_by to the gate, which reads paddle's residentCapacity entry."""
    ran = []

    async def run(lane):
        ran.append(lane.name)
        return "done"

    async def post(query):
        assert "residentCapacity" in query
        return {"data": {"health": {"unloadedModels": [], "residentCapacity": [
            {"model": "paddle-ocr-vl", "serving": True, "waiting": paddle_waiting[0]}]}}}  # fmt: skip

    feed = CapacityFeed("http://127.0.0.1:8008/graphql", post_fn=post)
    feed._snapshot = _snap(waiting=9)  # the primary's: a deep queue
    feed._connected = True
    model = CapacityModel(feed)
    lane = Lane("ocr", "ocr_drain", "paddle", est_kv=0, seats=0, host="local",
                served_by="paddle-ocr-vl")  # fmt: skip
    pool = WorkerPool(effects=None, lanes=[lane], capacity_model=model)
    pool._run_flow = run  # type: ignore[method-assign]

    paddle_waiting = [0]
    assert await feed.poll_residents()
    assert await pool._one_unit(lane, pool.state[lane.name]) is True
    assert ran == ["ocr"]

    paddle_waiting[0] = 3
    assert await feed.poll_residents()
    assert await pool._one_unit(lane, pool.state[lane.name]) is False
    assert ran == ["ocr"] and pool._last_refusal == "ocr: paddle-ocr-vl queue depth 3"
