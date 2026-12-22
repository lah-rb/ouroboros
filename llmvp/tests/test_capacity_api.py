"""The GraphQL capacity surface: one type, two deliveries.

`Subscription.capacity` pushes and `health { capacity }` returns the SAME
type built from the SAME snapshot, so a scheduler cannot get one answer
from the push path and a contradicting one from the poll fallback. These
tests pin that, plus the two lifecycle properties a long-lived subscriber
depends on: an immediate first frame, and deregistration on disconnect.
"""

from __future__ import annotations

import asyncio

import pytest

import api.graphql_api as gql
from inference.capacity import PRIMARY, CapacityBus

#: The registry name the pointer gives the primary in these tests.
MUSE = "muse-glimmer-30b-cuda"


@pytest.fixture(autouse=True)
def _fresh_bus(monkeypatch):
    """Each test gets its own bus — the module singleton is process-wide —
    and a primary named by the pointer, with no backend up."""
    from core import model_registry
    from inference.backends import factory

    bus = CapacityBus()
    monkeypatch.setattr("inference.capacity.BUS", bus)
    monkeypatch.setattr(model_registry, "active_name", lambda: MUSE)
    monkeypatch.setattr(factory, "get_backend", lambda: None)
    return bus


FIELDS = {
    "serving": True,
    "seats_total": 4,
    "seats_free": 3,
    "free_cells": 41_000,
    "live_occupancy": 20_000,
    "waiting": 0,
}


def test_schema_exposes_capacity_on_both_paths():
    sdl = str(gql.schema)
    assert "type Capacity" in sdl
    # Nullable on health (an older backend has none), non-null on the
    # subscription (a frame is always a real snapshot).
    assert "capacity: Capacity\n" in sdl
    assert "capacity: Capacity!" in sdl
    assert "residentCapacity: [Capacity!]!" in sdl


def test_health_capacity_prefers_backend_seat_truth(_fresh_bus):
    """The engine derives seats from stream occupancy; the backend owns
    the queue a request must actually win. Health reports the latter."""
    _fresh_bus.publish(dict(FIELDS), PRIMARY)
    cap = gql._health_capacity(
        {"available_instances": 1, "pool_size": 4, "checked_out": 3}
    )
    assert cap is not None
    assert cap.seats_free == 1, "backend availability wins"
    assert cap.free_cells == 41_000, "KV still comes from the engine snapshot"


def test_health_capacity_is_none_before_any_publish(_fresh_bus):
    """None, not zeros — a zeroed capacity reads as 'server full' and
    would stall a scheduler that has no other signal."""
    assert gql._health_capacity({"available_instances": 4}) is None


def test_health_capacity_survives_a_broken_bus(monkeypatch):
    class _Boom:
        @property
        def latest(self):
            raise RuntimeError("bus exploded")

    monkeypatch.setattr("inference.capacity.BUS", _Boom())
    assert gql._health_capacity({"available_instances": 4}) is None


@pytest.mark.asyncio
async def test_subscription_yields_current_snapshot_first(_fresh_bus):
    """A scheduler connecting to an IDLE server must learn capacity
    immediately, not block until something happens to change."""
    _fresh_bus.publish(dict(FIELDS), PRIMARY)
    agen = gql.Subscription().capacity()
    first = await asyncio.wait_for(agen.__anext__(), timeout=2.0)
    assert first.free_cells == 41_000
    assert first.seats_total == 4
    await agen.aclose()


@pytest.mark.asyncio
async def test_subscription_pushes_changes_then_unregisters(_fresh_bus):
    agen = gql.Subscription().capacity()
    _fresh_bus.publish(dict(FIELDS), PRIMARY)
    await asyncio.wait_for(agen.__anext__(), timeout=2.0)  # first frame
    assert _fresh_bus.subscriber_count == 1

    _fresh_bus.publish({**FIELDS, "free_cells": 9_000, "waiting": 2}, PRIMARY)
    await asyncio.sleep(0)
    nxt = await asyncio.wait_for(agen.__anext__(), timeout=2.0)
    assert nxt.free_cells == 9_000 and nxt.waiting == 2

    await agen.aclose()
    assert _fresh_bus.subscriber_count == 0, "finally must unregister"


@pytest.mark.asyncio
async def test_subscription_closes_cleanly_at_the_subscriber_cap(
    _fresh_bus, monkeypatch
):
    """Refusing must end the stream, not hang a client waiting forever."""
    monkeypatch.setattr(_fresh_bus, "subscribe", lambda loop: None)
    agen = gql.Subscription().capacity()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(agen.__anext__(), timeout=2.0)


def test_snapshot_mapping_covers_every_scalar_field(_fresh_bus):
    """Field-by-field mapping means a new dataclass field is invisible on
    the wire until someone adds it here — this test names that cost."""
    from inference.capacity import CapacitySnapshot

    snap = CapacitySnapshot(seq=7, free_cells=123, waiting=4, engine_fatal="x")
    cap = gql._capacity_from_snapshot(snap, None, MUSE)
    assert (cap.seq, cap.free_cells, cap.waiting, cap.engine_fatal) == (
        7,
        123,
        4,
        "x",
    )
    scalars = {
        f
        for f, t in CapacitySnapshot.__dataclass_fields__.items()
        if f != "seats_by_persona"
    }
    missing = {f for f in scalars if not hasattr(cap, f)}
    assert not missing, f"unmapped snapshot fields: {missing}"


# ── one capacity per model (inference/capacity.py, rule 5; 2026-12-21) ──
#
# The rig's test of batched vision with secondaries: every loaded model's
# engine published as the primary, so health's capacity showed whichever had
# published last with `model` empty, engineSteps alternated between muse's and
# paddle's engines, and after ovis was unloaded mid-request health showed one
# active stream for an idle muse.

PADDLE = "paddle-ocr-vl"


def _secondary(streams_cap=4, seats=None):
    """A hot secondary's backend as health reads it: a projector, its own
    phase record and its own seat queue."""
    from types import SimpleNamespace

    from inference.vision_phases import VisionPhases

    return SimpleNamespace(
        config=SimpleNamespace(
            model=SimpleNamespace(
                mmproj_path="/p.gguf", vision_batched_max_streams=streams_cap
            )
        ),
        vision_phases=VisionPhases(),
        seat_counts=lambda: seats
        or {"pool_size": 4, "available_instances": 1, "checked_out": 3},
    )


def test_health_capacity_is_the_primarys_and_names_it(_fresh_bus):
    _fresh_bus.publish({**FIELDS, "engine_steps": 100}, PRIMARY)
    _fresh_bus.publish({**FIELDS, "engine_steps": 7, "active_streams": 1}, PADDLE)
    cap = gql._health_capacity({"available_instances": 3, "pool_size": 4})
    assert cap.model == MUSE
    assert (cap.engine_steps, cap.active_streams) == (100, 0)


@pytest.mark.asyncio
async def test_the_subscription_pushes_the_primarys_frames_only(_fresh_bus):
    agen = gql.Subscription().capacity()
    _fresh_bus.publish(dict(FIELDS), PRIMARY)
    first = await asyncio.wait_for(agen.__anext__(), timeout=2.0)
    assert first.model == MUSE

    _fresh_bus.publish({**FIELDS, "free_cells": 5, "waiting": 3}, PADDLE)
    nxt = asyncio.ensure_future(agen.__anext__())
    await asyncio.sleep(0.05)
    assert not nxt.done(), "a secondary's frame was pushed as the server's"

    _fresh_bus.publish({**FIELDS, "free_cells": 9_000}, PRIMARY)
    frame = await asyncio.wait_for(nxt, timeout=2.0)
    assert (frame.model, frame.free_cells, frame.waiting) == (MUSE, 9_000, 0)
    await agen.aclose()


def test_health_names_each_secondarys_capacity_beside_the_primarys(
    _fresh_bus, monkeypatch
):
    """residentCapacity: each hot secondary from its own engine's snapshot,
    its own seats and its own vision record; one that has published nothing
    yet is left out."""
    from core import resident_models

    paddle = _secondary(streams_cap=4)
    monkeypatch.setattr(
        resident_models,
        "resident_backends",
        lambda: [(PADDLE, paddle), ("ovis-ocr2", _secondary())],
    )
    monkeypatch.setattr(
        gql,
        "get_health_status",
        lambda: {"status": "ok", "pool_size": 8, "available_instances": 6},
    )
    _fresh_bus.publish({**FIELDS, "free_cells": 41_000}, PRIMARY)
    _fresh_bus.publish({**FIELDS, "free_cells": 3_000, "active_streams": 3}, PADDLE)

    result = asyncio.run(
        gql.schema.execute(
            "{ health { capacity { model freeCells seatsFree activeStreams }"
            " residentCapacity { model freeCells seatsFree seatsTotal"
            " seatsCheckedOut activeStreams visionStreamsCap } } }"
        )
    )
    assert result.errors is None, result.errors
    health = result.data["health"]
    assert health["capacity"] == {
        "model": MUSE,
        "freeCells": 41_000,
        "seatsFree": 6,
        "activeStreams": 0,
    }
    assert health["residentCapacity"] == [
        {
            "model": PADDLE,
            "freeCells": 3_000,
            "seatsFree": 1,
            "seatsTotal": 4,
            "seatsCheckedOut": 3,
            "activeStreams": 3,
            "visionStreamsCap": 4,
        }
    ]


def test_two_engines_each_report_their_own_and_an_unloaded_ones_goes(
    _fresh_bus, monkeypatch
):
    """The rig's three observations on two real engines: the primary idle,
    a secondary decoding one stream. Health's capacity is the primary's
    (named, no stream), the secondary's is under its name, and once the
    secondary's engine shuts down its snapshot is gone and the primary's
    still stands."""
    import dataclasses
    import threading

    from conftest import FakeCtx, FakeSampler, engine_with, make_request
    from core import resident_models

    sampling, release = threading.Event(), threading.Event()

    class _Holding(FakeSampler):
        def sample(self, ctx, idx):
            if self.sampled_at:  # the stream is live: hold it mid-decode
                sampling.set()
                release.wait(5)
            return super().sample(ctx, idx)

    muse = engine_with(FakeCtx(), samplers={})
    ovis = engine_with(FakeCtx(), samplers={"page": _Holding([10, 11, 12])})
    ovis.options = dataclasses.replace(ovis.options, model_name="ovis-ocr2")
    monkeypatch.setattr(
        resident_models, "resident_backends", lambda: [("ovis-ocr2", _secondary())]
    )
    muse.start()
    ovis.start()
    try:
        ovis.submit(make_request("page", [100]))
        assert sampling.wait(5)
        assert _fresh_bus.latest("ovis-ocr2").active_streams == 1

        cap = gql._health_capacity({"available_instances": 2, "pool_size": 2})
        assert (cap.model, cap.active_streams) == (MUSE, 0)
        (res,) = gql._resident_capacity()
        assert (res.model, res.active_streams) == ("ovis-ocr2", 1)
    finally:
        stopper = threading.Thread(target=ovis.shutdown)
        stopper.start()
        release.set()
        stopper.join(5)

    try:
        assert _fresh_bus.latest("ovis-ocr2") is None
        assert gql._resident_capacity() == []
        cap = gql._health_capacity({"available_instances": 2, "pool_size": 2})
        assert (cap.model, cap.active_streams) == (MUSE, 0)
    finally:
        muse.shutdown()
    assert _fresh_bus.latest(PRIMARY) is None
