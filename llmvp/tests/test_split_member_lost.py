"""A split model whose member is lost: the engine PARKS until an operator restart (2026-12-22, the operator: "Start
simple with the park").

A lost member is not a broken context: llama_decode returns -4 (ouro_llama DecodeError.rc DECODE_MEMBER_LOST) and so
does every later one. So the context is not rebuilt, the loss does not count toward the unhealed failures that stop the
process, everything in flight fails RETRIABLE, and health names the member and the reason. A member lost while the
engine idles is found by its poll. The split itself is conftest's FakeSplitModel behind the real SplitWatch.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from conftest import (
    EOG,
    FakeCtx,
    FakeSampler,
    FakeSplitModel,
    engine_with,
    make_request,
    make_slot,
    schema_config,
)
from conftest import split_raw as _raw

from core.config import Config
from core.errors import RETRIABLE
from inference import batched_engine as be
from inference.capacity import BUS, PRIMARY
from inference.split_link import SplitWatch
from ouro_llama.core import DECODE_MEMBER_LOST, DecodeError

# a fixed set: what a set that follows adds to health is tests/test_split_follow.py's
MODEL_SPLIT = Config(**_raw(moe_stream_split_follow=False)).model.split
PARKED = f"{FakeSplitModel.LOSS}; engine parked: restart LLMVP once the member is back"


def _minus_four() -> DecodeError:
    return DecodeError("llama_decode failed (code -4)", DECODE_MEMBER_LOST)


def _engine(ctx=None, samplers=None, *, split=True):
    eng = engine_with(ctx or FakeCtx(), samplers=samplers or {})
    model = FakeSplitModel()
    if split:
        eng.options.split = SplitWatch(model, MODEL_SPLIT)
    eng.rebuilds, eng.declared = 0, []
    eng._rebuild_fn = lambda: setattr(eng, "rebuilds", eng.rebuilds + 1)
    eng.options.on_unservable = eng.declared.append
    return eng, model


class LosingCtx(FakeCtx):
    """Decodes ``good`` batches, then the member is lost: -4 for good."""

    def __init__(self, good: int) -> None:
        super().__init__()
        self.good = good
        self.model = None

    def decode(self, batch):
        super().decode(batch)
        if len(self.decoded_batches) <= self.good:
            return 0
        self.model.lose()
        raise _minus_four()


def _until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def _assert_parked(eng):
    health = eng.health()
    assert health["engine_fatal"] == PARKED
    assert eng.rebuilds == 0 and eng.declared == []
    assert health["unhealed_decode_failures"] == 0 and health["latch_heals"] == 0
    snap = BUS.latest(PRIMARY)
    assert snap.serving is False and snap.engine_fatal == PARKED


@pytest.fixture
def running():
    """Starts an engine; stops every one started."""
    engines = []

    def start(eng):
        engines.append(eng)
        eng.start()
        return eng

    yield start
    for eng in engines:
        eng.shutdown()


# ── lost in a decode ─────────────────────────────────────────────────────────


def test_a_member_lost_in_a_decode_fails_the_streams_retriable_and_parks(running):
    ctx = LosingCtx(good=2)
    samplers = {r: FakeSampler([10] * 50 + [EOG]) for r in ("a", "b")}
    eng, ctx.model = _engine(ctx, samplers)
    reqs = [
        make_request("a", [100], max_tokens=40, slot=make_slot(0)),
        make_request("b", [100], max_tokens=40, slot=make_slot(1)),
    ]
    for r in reqs:
        eng.submit(r)
    running(eng)
    _until(lambda: all(r.out.done for r in reqs))
    for r in reqs:
        assert r.out.error.extensions == {"code": RETRIABLE}
        assert str(r.out.error) == PARKED
    _until(lambda: eng._fatal is not None)
    _assert_parked(eng)
    assert eng.health()["decode_failures"] == 1
    decodes = len(ctx.decoded_batches)
    # new work is refused at once, by name, and never decoded
    with pytest.raises(be.RetriableEngineError) as err:
        eng.submit(make_request("c", [100]))
    assert str(err.value) == f"engine unavailable ({PARKED})"
    assert len(ctx.decoded_batches) == decodes


def test_losses_never_count_as_unhealed_failures():
    """The count stops the process at its limit. Right after a heal a loss is a second failure in a row by that rule."""
    eng, model = _engine()
    eng._healed_since_failure = True
    model.lose()
    for _ in range(be.UNHEALED_LIMIT + 1):
        eng._on_fatal(_minus_four())
    _assert_parked(eng)


def test_any_fatal_decode_while_the_member_is_lost_parks():
    eng, model = _engine()
    model.lose()
    eng._on_fatal(DecodeError("llama_decode failed (code -3)", -3))
    _assert_parked(eng)


def test_another_fatal_decode_of_a_split_model_still_heals():
    eng, _model = _engine()
    eng._on_fatal(DecodeError("llama_decode failed (code -3)", -3))
    assert eng.rebuilds == 1 and eng.health()["engine_fatal"] is None


def test_the_park_flags_the_seats_for_their_sessions():
    """As any park: a session on them is torn down at its next turn, not told to replay."""
    eng, model = _engine()
    seat = make_slot(0)
    seat.pinned = True
    seat.cells_lost = object()
    eng._seats = [seat]
    model.lose()
    eng._on_fatal(_minus_four())
    assert seat._needs_context_refresh is True and seat.cells_lost is None


# ── lost while idle ──────────────────────────────────────────────────────────


def test_a_member_lost_while_idle_parks_before_the_next_request(running, monkeypatch):
    monkeypatch.setattr(be, "_SPLIT_POLL_S", 0.01)
    ctx = FakeCtx()
    eng, model = _engine(ctx)
    running(eng)
    _until(lambda: model.polls > 3)
    assert eng.health()["engine_fatal"] is None
    model.lose()
    _until(lambda: eng._fatal is not None and not BUS.latest(PRIMARY).serving)
    _assert_parked(eng)
    assert ctx.decoded_batches == [] and eng.health()["decode_failures"] == 0
    polls = model.polls
    time.sleep(0.1)
    assert model.polls == polls, "a parked engine has nothing to poll for"


def test_an_engine_without_a_split_waits_without_a_poll(running, monkeypatch):
    waits = []
    eng, _ = _engine(split=False)
    real = eng._wake.wait
    monkeypatch.setattr(
        eng,
        "_wake",
        _Recording(
            eng._wake, lambda timeout=None: waits.append(timeout) or real(timeout)
        ),
    )
    running(eng)
    _until(lambda: waits)
    assert waits == [None]


class _Recording:
    """A Condition whose wait() is replaced."""

    def __init__(self, cond, wait):
        self._cond, self.wait = cond, wait

    def __enter__(self):
        return self._cond.__enter__()

    def __exit__(self, *exc):
        return self._cond.__exit__(*exc)

    def notify_all(self):
        self._cond.notify_all()


def test_requests_not_yet_admitted_fail_with_the_park(running):
    """From the inbox and from the queue for pool room: nobody is left waiting on a parked engine."""
    eng, model = _engine()
    joining, waiting = make_request("j", [100]), make_request("w", [100])
    eng.submit(joining)
    eng._waiting.append(waiting)
    model.lose()
    running(eng)
    _until(lambda: joining.out.done and waiting.out.done)
    for r in (joining, waiting):
        assert r.out.error.extensions == {"code": RETRIABLE}
    _assert_parked(eng)
    assert eng._waiting == [] and eng._join_inbox == []


def test_a_control_operation_that_met_the_loss_fails_retriable(running):
    """A head read or an image decodes inside a control operation, outside every stream."""
    eng, model = _engine()

    def op():
        model.lose()
        raise _minus_four()

    running(eng)
    with pytest.raises(be.RetriableEngineError):
        eng.control(op).result(timeout=5)
    _until(lambda: eng._fatal is not None)


# ── the backend: health, no refresh, the model freed ─────────────────────────


@pytest.fixture
def backend():
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    b = LlamaCppBackend(
        schema_config(
            cache_strategy="batched",
            resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
            app=SimpleNamespace(backend_timeout=0.2),
            model=SimpleNamespace(name="m", family="", n_ctx=4096),
        )
    )
    b._engine, b.split_model = _engine()
    b._split_watch = b._engine.options.split
    b._primary_instance = SimpleNamespace(close=lambda: None, _n_ctx_seq=4096)
    b._ready_event.set()
    return b


_QUERY = """{ health { status split { mode listen deadlineMs placementHash members {
    address state failure roundTripP50Ms roundTripP99Ms requests timeouts
    nearDeadline experts build device }
    follow { every priorSha256 sequence tokens movedNow swaps commits starts
    switches rewinds waitMsTotal waitMsMax memberReadMs } } } }"""


def _query(monkeypatch, backend) -> dict:
    import api.graphql_api as gql

    monkeypatch.setattr(gql, "get_health_status", backend.get_health_status)
    result = asyncio.run(gql.schema.execute(_QUERY))
    assert result.errors is None, result.errors
    return result.data["health"]


def test_health_shows_the_split_and_then_the_loss(monkeypatch, backend):
    health = _query(monkeypatch, backend)
    assert health["status"] == "ok"
    member = {
        "address": "192.0.2.20",
        "state": "ready",
        "failure": None,
        "roundTripP50Ms": 0.5,
        "roundTripP99Ms": 1.25,
        "requests": 4140,
        "timeouts": 0,
        "nearDeadline": 2,
        "experts": 7,
        "build": "a build",
        "device": "a device",
    }
    assert health["split"] == {
        "mode": "activations",
        "listen": "192.0.2.10:9900",
        "deadlineMs": 2000,
        "placementHash": "sha256:" + "22" * 32,
        "members": [member],
        "follow": None,
    }
    backend.split_model.lose()
    backend._engine._on_fatal(_minus_four())
    health = _query(monkeypatch, backend)
    assert health["status"] == "error"
    assert health["split"]["members"] == [
        {**member, "state": "lost", "failure": FakeSplitModel.LOSS}
    ]


def test_health_without_a_split_has_no_block(monkeypatch, backend):
    backend._split_watch = None
    assert _query(monkeypatch, backend) == {"status": "ok", "split": None}


def test_a_split_that_does_not_report_leaves_health_standing(monkeypatch, backend):
    monkeypatch.setattr(backend.split_model, "split_report", lambda: 1 / 0)
    assert _query(monkeypatch, backend) == {"status": "ok", "split": None}


def test_a_lost_member_is_not_refreshed_away(monkeypatch, backend):
    """A new context could not decode its heads without the member; the engine waits for the restart."""
    monkeypatch.setattr(
        backend, "_refresh_batched", lambda *a, **k: pytest.fail("a rebuild")
    )
    backend._h_requests_since_refresh = 10**6
    backend._refresh_quiet_s = 0
    assert backend._refresh_decision() is not None
    backend.split_model.lose()
    assert backend._refresh_decision() is None
    assert asyncio.run(backend.refresh_context("manual")) == {
        "refreshed": 0,
        "reason": "manual",
        "status": "split_member_lost",
    }


def test_the_watch_lets_go_before_the_model_is_freed(backend):
    """Health runs on another thread than the shutdown: a freed model is a native crash, not an exception."""
    watch = backend._split_watch
    freed = []

    def close():
        freed.append(watch._model)

    backend._primary_instance.close = close
    asyncio.run(backend.shutdown())
    assert freed == [None]
    assert watch.lost() is False and watch.health()["members"][0]["state"] == "detached"


def test_the_backend_watches_the_model_it_loaded(monkeypatch):
    """initialize() makes the watch, and the engine gets that one."""
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    b = LlamaCppBackend(Config(**_raw(moe_stream_split_follow=False)))
    model = FakeSplitModel()
    monkeypatch.setattr(b, "_kv_preflight", lambda: None)
    monkeypatch.setattr(
        b,
        "_create_primary_instance",
        lambda: SimpleNamespace(_model=model, _ctx=FakeCtx()),
    )
    monkeypatch.setattr(b, "_settle_session_strategy", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        asyncio.run(b.initialize())
    assert b._split_watch.lost() is False
    model.lose()
    assert b._split_watch.lost() is True
