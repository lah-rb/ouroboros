"""Where batched vision requests spend their time (inference/vision_phases.py).

Muse's four vision streams averaged 2.7 decoding while the lanes kept five
rounds live; a table read waited a median 22 s between the stream semaphore
and its first decode step and nothing said where. These tests pin the
tracker's arithmetic and that the batched path never leaves a live count.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from inference import vision_phases as vp


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_integrated_seconds_are_exact_averages():
    clock = _Clock()
    tr = vp.VisionPhases(clock=clock)
    a = vp.RequestPhases(tr)
    b = vp.RequestPhases(tr)
    a.begin("seat_wait")
    clock.t += 10
    b.begin("seat_wait")  # two waiting from t=110
    clock.t += 5
    a.begin("decode")  # a waited 15 s
    clock.t += 20
    b.end()  # b waited 25 s
    a.end()  # a decoded 20 s
    snap = tr.snapshot()
    assert snap["live"] == dict.fromkeys(vp.PHASES, 0)
    assert snap["seconds"]["seat_wait"] == pytest.approx(40.0)  # 15 + 25
    assert snap["seconds"]["decode"] == pytest.approx(20.0)
    # over the 35 s window: 40/35 requests waiting on average
    assert a.durations == {"seat_wait": 15.0, "decode": 20.0}
    assert "seat 15.0s" in a.summary() and "decode 20.0s" in a.summary()
    a.end()  # idempotent
    assert tr.snapshot()["live"]["decode"] == 0


@pytest.mark.asyncio
async def test_a_served_request_walks_every_phase_and_leaves_none_live(monkeypatch):
    from core import inference as ci
    from conftest import batched_vision_rig

    async def _gen(**kw):
        return "VERDICT: ok"

    rig = batched_vision_rig(monkeypatch, _gen)
    out = await ci._run_vision_batched(
        rig.backend, rig.mcfg, rig.msgs, None, [], 100, 0.0
    )
    assert out is not None
    snap = rig.backend.vision_phases.snapshot()  # the serving model's record
    assert snap["live"] == dict.fromkeys(vp.PHASES, 0)
    assert snap["requests"] == 1


@pytest.mark.asyncio
async def test_a_degenerate_abort_closes_its_phase_and_is_not_served(monkeypatch):
    from core import inference as ci
    from inference.repetition import DegenerateGenerationError
    from conftest import batched_vision_rig

    async def _loop(**kw):
        raise DegenerateGenerationError("cycle period 4 x 12", tokens_generated=9)

    rig = batched_vision_rig(monkeypatch, _loop)
    with pytest.raises(DegenerateGenerationError):
        await ci._run_vision_batched(
            rig.backend, rig.mcfg, rig.msgs, None, [], 100, 0.0
        )
    snap = rig.backend.vision_phases.snapshot()
    assert snap["live"] == dict.fromkeys(vp.PHASES, 0)
    assert snap["requests"] == 0


@pytest.mark.asyncio
async def test_each_model_keeps_its_own_record(monkeypatch):
    """A hot secondary serves batched vision on its own engine (2026-12-21):
    its requests are counted in its record, never in the primary's, which is
    the one the capacity type reports."""
    from core import inference as ci
    from conftest import batched_vision_rig

    async def _gen(**kw):
        return "ok"

    primary = batched_vision_rig(monkeypatch, _gen)
    secondary = batched_vision_rig(monkeypatch, _gen)
    await ci._run_vision_batched(
        secondary.backend, secondary.mcfg, secondary.msgs, None, [], 100, 0.0
    )
    assert secondary.backend.vision_phases.snapshot()["requests"] == 1
    assert primary.backend.vision_phases.snapshot()["requests"] == 0


def test_the_capacity_type_carries_the_primarys_phases(monkeypatch):
    from api import graphql_api as ga
    from inference.backends import factory

    tr = vp.VisionPhases()
    r = vp.RequestPhases(tr)
    r.begin("install")
    primary = SimpleNamespace(
        config=SimpleNamespace(
            model=SimpleNamespace(mmproj_path="/p.gguf", vision_batched_max_streams=4)
        ),
        vision_phases=tr,
    )
    monkeypatch.setattr(factory, "get_backend", lambda: primary)
    fields = ga._vision_phase_fields(primary)
    assert fields["vision_streams_cap"] == 4
    assert fields["vision_installing"] == 1 and fields["vision_decoding"] == 0
    cap = ga.Capacity(**fields)
    assert cap.vision_install_s >= 0.0
    # health's capacity (the primary's) carries them
    from core import model_registry
    from inference.capacity import PRIMARY, CapacityBus, CapacitySnapshot

    bus = CapacityBus()
    bus.publish({}, PRIMARY)
    monkeypatch.setattr("inference.capacity.BUS", bus)
    monkeypatch.setattr(model_registry, "active_name", lambda: "muse")
    assert ga._health_capacity({}).vision_installing == 1
    # a secondary's Capacity carries ITS record, not the primary's
    other = SimpleNamespace(config=primary.config, vision_phases=vp.VisionPhases())
    cap = ga._capacity_from_snapshot(CapacitySnapshot(model="p"), other, "p")
    assert cap.vision_installing == 0
    primary.config.model.mmproj_path = None  # no projector: no vision
    assert ga._vision_phase_fields(primary) == {}
    assert ga._vision_phase_fields(None) == {}  # none up yet
    r.end()
