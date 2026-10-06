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


def _fresh_tracker(monkeypatch):
    tr = vp.VisionPhases()
    monkeypatch.setattr(vp, "TRACKER", tr)
    return tr


@pytest.mark.asyncio
async def test_a_served_request_walks_every_phase_and_leaves_none_live(monkeypatch):
    from core import inference as ci
    from tests.test_vision_batched_install import _vision_rig

    tr = _fresh_tracker(monkeypatch)

    async def _gen(**kw):
        return "VERDICT: ok"

    rig = _vision_rig(monkeypatch, _gen)
    out = await ci._run_vision_batched(
        rig.backend, rig.mcfg, rig.msgs, 100, 0.0, None, [], 100, 0.0
    )
    assert out is not None
    snap = tr.snapshot()
    assert snap["live"] == dict.fromkeys(vp.PHASES, 0)
    assert snap["requests"] == 1


@pytest.mark.asyncio
async def test_a_degenerate_abort_closes_its_phase_and_is_not_served(monkeypatch):
    from core import inference as ci
    from inference.repetition import DegenerateGenerationError
    from tests.test_vision_batched_install import _vision_rig

    tr = _fresh_tracker(monkeypatch)

    async def _loop(**kw):
        raise DegenerateGenerationError("cycle period 4 x 12", tokens_generated=9)

    rig = _vision_rig(monkeypatch, _loop)
    with pytest.raises(DegenerateGenerationError):
        await ci._run_vision_batched(
            rig.backend, rig.mcfg, rig.msgs, 100, 0.0, None, [], 100, 0.0
        )
    snap = tr.snapshot()
    assert snap["live"] == dict.fromkeys(vp.PHASES, 0)
    assert snap["requests"] == 0


def test_the_capacity_type_carries_the_phases(monkeypatch):
    import core.config as cc
    from api import graphql_api as ga

    tr = _fresh_tracker(monkeypatch)
    r = vp.RequestPhases(tr)
    r.begin("install")
    cfg = SimpleNamespace(
        model=SimpleNamespace(vision_batched=True, vision_batched_max_streams=4)
    )
    monkeypatch.setattr(cc, "get_config", lambda: cfg)
    fields = ga._vision_phase_fields()
    assert fields["vision_streams_cap"] == 4
    assert fields["vision_installing"] == 1 and fields["vision_decoding"] == 0
    cap = ga.Capacity(**fields)
    assert cap.vision_install_s >= 0.0
    cfg.model.vision_batched = False
    assert ga._vision_phase_fields() == {}
    r.end()
