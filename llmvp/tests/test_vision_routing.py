"""Which vision path a request takes, and whose engine serves it (2026-12-21).

Until 2026-12-21 run_vision_completion sent every request that NAMED a model
to the private path (``if mcfg.vision_batched and not model``), the primary's
own name included, and the OCR clients always name theirs
(tools/pdf_extract/extract_batch.py, agent/roles.py): vision_batched served
them nothing. A hot secondary was private-only too, although every
LlamaCppBackend runs its own engine, seats and encoder pool and pins the empty
"vision" head when its config sets vision_batched. And the batched path's
stream semaphore was process-wide, sized by the first config that used it.

Now: the SERVING model's flag decides, whoever it is; a secondary is served on
its own engine, with only the FSM split (which reads the active config's
family) left out; each model has its own stream gate, sized by its own
vision_batched_max_streams, and its own phase record. Since the private path
went (2026-12-21) the projector is the one switch (vision_batched went too): a
model without one serves no vision request.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest

from core.config import GenerationConfig
from conftest import batched_vision_rig, make_config, schema_config


def _serving(rig, name: str, *, projector: bool = True) -> None:
    """Give a batched rig's backend the config run_vision_completion reads."""
    rig.mcfg.name = name
    rig.mcfg.mmproj_path = "mmproj.gguf" if projector else None
    rig.backend.config = schema_config(
        model=rig.mcfg,
        generation=GenerationConfig.model_construct(
            max_tokens_default=64, temperature_default=0.0
        ),
    )
    rig.backend.vision_paths_served = set()


class _Untouchable:
    """A backend the request must not reach."""

    def __getattr__(self, name):
        raise AssertionError(f"the request reached this backend's {name}")


async def _answer(**kw):
    kw["instance"]._last_completion_tokens = [1, 2]
    return "VERDICT: ok"


# ── the named primary ─────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [None, "muse"], ids=["unnamed", "named"])
async def test_the_primary_takes_the_batched_path_named_or_not(monkeypatch, model):
    """The OCR clients send the primary's own name; _get_backend resolves it
    to the primary, and the request is the primary's: batched, FSM split
    on."""
    from core import inference as ci

    rig = batched_vision_rig(monkeypatch, _answer)
    _serving(rig, "muse")

    async def _gb(name=None):
        return rig.backend  # the active model's name resolves to the primary

    seen = []
    finish = ci._vision_answer

    def _finish(raw, family, think, *, fsm):
        seen.append(fsm)
        return finish(raw, family, think, fsm=fsm)

    monkeypatch.setattr(ci, "_get_backend", _gb)
    monkeypatch.setattr(ci, "_vision_answer", _finish)
    out = await ci.run_vision_completion(messages=rig.msgs, model=model)
    assert out.handler == "batched-engine" and out.vision_model == "muse"
    assert seen == [True], "the primary's reply goes through the FSM split"
    assert rig.backend.vision_paths_served == {"batched"}


# ── a hot secondary ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_secondary_with_batched_vision_is_served_on_its_own_engine(
    monkeypatch,
):
    """paddle beside muse on the rig: loadModel + visionCompletion(model:
    paddle). Its own engine, seat, encoder pool, gate and record serve it;
    the primary is never touched, and the active config's FSM split never
    runs on its reply (a thinking request here, so it would)."""
    from core import inference as ci

    rig = batched_vision_rig(monkeypatch, _answer)
    _serving(rig, "paddle")
    primary = _Untouchable()

    async def _gb(name=None):
        return rig.backend if name == "paddle" else primary

    def _no_fsm(*a, **k):
        raise AssertionError("the active config's FSM split ran on a secondary")

    seen = []
    finish = ci._vision_answer

    def _finish(raw, family, think, *, fsm):
        seen.append((think, fsm))
        return finish(raw, family, think, fsm=fsm)

    monkeypatch.setattr(ci, "_get_backend", _gb)
    monkeypatch.setattr(ci, "_strip_delimiter", _no_fsm)
    monkeypatch.setattr(ci, "_vision_answer", _finish)
    out = await ci.run_vision_completion(messages=rig.msgs, model="paddle", effort=60)
    assert seen == [(True, False)], "a thinking request, finished without the FSM"
    assert out.handler == "batched-engine" and out.vision_model == "paddle"
    assert out.text == "VERDICT: ok" and out.generated_tokens == 2
    assert ("install", 1) in rig.calls, "installed on the secondary's own seat"
    assert rig.calls[-2:] == [("scrub", "vision"), ("release", True)]
    assert rig.backend._vision_batched_stats["served"] == 1
    assert rig.backend.vision_phases.snapshot()["requests"] == 1
    assert rig.backend.vision_paths_served == {"batched"}


@pytest.mark.asyncio
async def test_a_secondary_without_a_projector_is_refused(monkeypatch):
    """A model without a projector serves no vision request, secondary or
    primary, and says so by name. (Until 2026-12-21 a projector without
    vision_batched went to the private path; with both gone the projector is
    the one switch.)"""
    from core import inference as ci

    rig = batched_vision_rig(monkeypatch, _answer)
    _serving(rig, "ovis-ocr2", projector=False)

    async def _gb(name=None):
        return rig.backend if name == "ovis-ocr2" else _Untouchable()

    async def _batched(*a, **k):  # pragma: no cover — must not be reached
        raise AssertionError("batched vision entered without a projector")

    monkeypatch.setattr(ci, "_get_backend", _gb)
    monkeypatch.setattr(ci, "_run_vision_batched", _batched)
    with pytest.raises(RuntimeError, match="vision is not configured for 'ovis-ocr2'"):
        await ci.run_vision_completion(messages=rig.msgs, model="ovis-ocr2")
    assert rig.calls == []


# ── the stream gate: one per model ────────────────────────────────────


@pytest.mark.parametrize("streams", [2, 5])
def test_each_backend_sizes_its_gate_by_its_own_config(streams):
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    cfg = make_config(model_extra={"vision_batched_max_streams": streams})
    backend = LlamaCppBackend(cfg)
    assert backend.vision_streams._value == streams
    other = LlamaCppBackend(make_config())
    assert other.vision_streams is not backend.vision_streams
    assert other.vision_streams._value == 3  # the schema's default


@pytest.mark.asyncio
async def test_a_full_gate_holds_its_own_models_requests_only(monkeypatch):
    """Model A allows one stream and has one in flight. A request on model B
    is served at once; A's next waits at A's gate until A's first is done.
    Under the process-wide semaphore (sized 1 by A, the first to use it) B's
    request waited behind A's."""
    from core import inference as ci

    release = asyncio.Event()

    async def _held(**kw):
        await release.wait()
        return "a"

    async def _quick(**kw):
        return "b"

    a = batched_vision_rig(monkeypatch, _held, max_streams=1)
    b = batched_vision_rig(monkeypatch, _quick, max_streams=4)
    args = (None, [], 100, 0.0)
    first = asyncio.create_task(
        ci._run_vision_batched(a.backend, a.mcfg, a.msgs, *args)
    )
    for _ in range(100):
        await asyncio.sleep(0)
        if a.backend.vision_streams.locked():
            break
    assert a.backend.vision_streams.locked(), "A's one stream is in flight"
    served = await asyncio.wait_for(
        ci._run_vision_batched(b.backend, b.mcfg, b.msgs, *args), timeout=2
    )
    assert served is not None and served.text == "b"
    second = asyncio.create_task(
        ci._run_vision_batched(a.backend, a.mcfg, a.msgs, *args)
    )
    await asyncio.sleep(0.05)
    assert not second.done()
    assert a.backend.vision_phases.snapshot()["live"]["sem_wait"] == 1
    assert b.backend.vision_phases.snapshot()["live"]["sem_wait"] == 0
    release.set()
    assert (await first).text == "a" and (await second).text == "a"
    assert a.backend.vision_phases.snapshot()["requests"] == 2
    assert b.backend.vision_phases.snapshot()["requests"] == 1


# ── a request on a secondary that is unloaded under it (2026-12-21) ──────
#
# The rig: unloading a secondary with a page in flight failed it RETRIABLE
# ("engine shut down") and a retry could only fail, the model being gone. The
# engine now answers its own work MODEL_UNLOADED after an unloadModel and
# MODEL_NOT_LOADED when the server stops (tests/test_batched_engine.py, WHOSE);
# these are the requests that reach the backend after its engine went.


def _backend(**kw):
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    b = LlamaCppBackend(make_config(), **kw)
    b._ready_event.set()  # as initialize() leaves it
    return b


@pytest.mark.parametrize(
    "kw, unloaded, code",
    [
        ({"resident_name": "ovis-ocr2"}, True, "MODEL_UNLOADED"),
        ({"resident_name": "ovis-ocr2"}, False, "MODEL_NOT_LOADED"),
        ({"primary": True}, False, "RETRIABLE"),
    ],
    ids=["secondary-unloaded", "secondary-stopped", "primary"],
)
def test_a_request_reaching_a_shut_down_backend_is_refused_by_whose_it_is(
    kw, unloaded, code
):
    """A vision request waiting at the model's stream gate when it is unloaded
    reaches acquire_instance after the shutdown: until 2026-12-21 RETRIABLE
    ("Backend not initialized"). One that was routed to the secondary just
    before the unload reaches the vision path with no engine."""
    import core.inference as ci
    from core import resident_models

    resident_models._reset_for_tests()
    if unloaded:
        resident_models._registry.unloaded.add("ovis-ocr2")
    b = _backend(**kw)
    asyncio.run(b.shutdown())
    with pytest.raises(RuntimeError) as seat:
        asyncio.run(b.acquire_instance(persona="vision"))
    assert seat.value.extensions["code"] == code
    with pytest.raises(RuntimeError) as path:
        asyncio.run(ci._run_vision_batched(b, b.config.model, [], None, [], 64, 0.0))
    assert path.value.extensions["code"] == code
    if kw.get("resident_name"):
        assert seat.value.extensions["model"] == "ovis-ocr2"
    resident_models._reset_for_tests()


def test_a_backend_not_up_yet_is_still_a_retry():
    import core.inference as ci
    from core.errors import RetryShortly

    b = _backend(resident_name="ovis-ocr2")
    with pytest.raises(RetryShortly, match="Backend not initialized"):
        asyncio.run(b.acquire_instance(persona="vision"))
    with pytest.raises(RetryShortly, match="not up yet"):
        asyncio.run(ci._run_vision_batched(b, b.config.model, [], None, [], 64, 0.0))


# ── a request waiting for a seat when the model goes (2026-12-21) ────────
#
# acquire_instance waited for a released seat up to backend_timeout. A request
# waiting there when its secondary was unloaded waited it out (300 s on paddle)
# and failed BUSY, which its client retried against a model that was gone.


def _waiting_backend(timeout: float, **kw):
    """A backend that is up with every seat taken: one seat, checked out."""
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    config = make_config()
    config.app.backend_timeout = timeout
    b = LlamaCppBackend(config, **kw)
    b._ready_event.set()
    b._pool_queue = asyncio.Queue()
    b._engine = _Engine()
    return b


class _Engine:
    """What acquire_instance and shutdown ask of the engine."""

    _persona_heads = {"default": None, "vision": None}

    def shutdown(self):
        pass


@pytest.mark.parametrize(
    "kw, unloaded, code",
    [
        ({"resident_name": "paddle-ocr-vl"}, True, "MODEL_UNLOADED"),
        ({"resident_name": "paddle-ocr-vl"}, False, "MODEL_NOT_LOADED"),
        ({"primary": True}, False, "RETRIABLE"),
    ],
    ids=["secondary-unloaded", "secondary-stopped", "primary"],
)
def test_a_request_waiting_for_a_seat_fails_at_once_when_the_model_goes(
    kw, unloaded, code
):
    from core import resident_models

    resident_models._reset_for_tests()
    if unloaded:
        resident_models._registry.unloaded.add("paddle-ocr-vl")

    async def scenario():
        b = _waiting_backend(600.0, **kw)
        waiters = [
            asyncio.create_task(b.acquire_instance(persona="vision")) for _ in range(3)
        ]
        await asyncio.sleep(0.05)
        assert not any(w.done() for w in waiters), "every seat is taken: they wait"
        t0 = asyncio.get_running_loop().time()
        await b.shutdown()
        done = await asyncio.wait_for(
            asyncio.gather(*waiters, return_exceptions=True), timeout=2.0
        )
        return done, asyncio.get_running_loop().time() - t0

    try:
        answers, took = asyncio.run(scenario())
    finally:
        resident_models._reset_for_tests()
    assert took < 2.0
    assert [a.extensions["code"] for a in answers] == [code] * 3


def test_a_seat_released_still_ends_the_wait_and_a_full_wait_is_still_busy():
    from core.errors import SeatBusy

    async def scenario():
        b = _waiting_backend(0.2, resident_name="paddle-ocr-vl")
        waiter = asyncio.create_task(b._wait_for_seat(b._pool_queue, 600.0, "vision"))
        await asyncio.sleep(0.01)
        b._pool_queue.put_nowait("seat")
        got = await asyncio.wait_for(waiter, 2.0)
        with pytest.raises(SeatBusy, match="busy"):
            await b._wait_for_seat(b._pool_queue, 0.05, "vision")
        # the busy wait left no getter behind to swallow the next seat
        b._pool_queue.put_nowait("seat2")
        got2 = await b._wait_for_seat(b._pool_queue, 1.0, "vision")
        # a seat released as the shutdown begins is taken, never dropped
        b._shut_down.set()
        b._pool_queue.put_nowait("seat3")
        return got, got2, await b._wait_for_seat(b._pool_queue, 1.0, "vision")

    assert asyncio.run(scenario()) == ("seat", "seat2", "seat3")


# ── one log line a page when the model goes (2026-12-21) ─────────────────
#
# A page in flight when ovis was unloaded on the rig logged an ERROR with a
# traceback for the request, a second ERROR with a traceback ("seat scrub
# failed": the scrub asked the engine that had just shut down) and a WARNING
# ("seat clear failed on release").


class _ShutEngine:
    """The rig's engine, refusing control work once the backend has shut down
    (as BatchedEngine.control does after its shutdown); ``scrub_raises``: the
    second control call (the scrub, after the head) fails on its own."""

    def __init__(self, backend, scrub_raises=None):
        self.backend, self.scrub_raises, self.calls = backend, scrub_raises, 0

    def control(self, fn):
        from concurrent.futures import Future

        from core.errors import ModelUnloaded

        self.calls += 1
        if self.backend.has_shut_down():
            raise ModelUnloaded("paddle-ocr-vl")
        if self.calls == 2 and self.scrub_raises is not None:
            raise self.scrub_raises
        fut = Future()
        fut.set_result(None)
        return fut


def _records(caplog, at=logging.WARNING):
    return [r for r in caplog.records if r.levelno >= at]


def test_a_page_whose_model_went_under_it_logs_one_line(monkeypatch, caplog):
    import core.inference as ci
    from core.errors import ModelUnloaded

    async def _unloaded_mid_decode(**kw):
        rig.backend._shut_down.set()
        raise ModelUnloaded("paddle-ocr-vl")

    rig = batched_vision_rig(monkeypatch, _unloaded_mid_decode)
    _serving(rig, "paddle-ocr-vl")
    rig.backend._engine = _ShutEngine(rig.backend)
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ModelUnloaded):
            asyncio.run(
                ci._run_vision_batched(
                    rig.backend, rig.mcfg, rig.msgs, None, [], 64, 0.0
                )
            )
    (line,) = _records(caplog)
    assert line.levelno == logging.ERROR and line.exc_info is None
    assert "paddle-ocr-vl went under it" in line.getMessage()
    assert "ModelUnloaded" in line.getMessage()


def test_a_real_scrub_failure_is_still_an_error_with_its_traceback(monkeypatch, caplog):
    import core.inference as ci

    async def _answer(**kw):
        return "text"

    rig = batched_vision_rig(monkeypatch, _answer)
    _serving(rig, "paddle-ocr-vl")
    rig.backend._engine = _ShutEngine(
        rig.backend, RuntimeError("seq 3 would not clear")
    )
    with caplog.at_level(logging.DEBUG):
        asyncio.run(
            ci._run_vision_batched(rig.backend, rig.mcfg, rig.msgs, None, [], 64, 0.0)
        )
    (line,) = _records(caplog)
    assert line.getMessage() == "batched vision: seat scrub failed"
    assert line.levelno == logging.ERROR and line.exc_info is not None


def test_a_seat_given_back_after_the_shutdown_is_let_go_quietly(caplog):
    async def scenario():
        b = _waiting_backend(1.0, resident_name="paddle-ocr-vl")
        b._checked_out = 1
        await b.shutdown()
        with caplog.at_level(logging.DEBUG):
            await b.release_instance(SimpleNamespace(seq=0, _leased_at=1.0))
        return b

    b = asyncio.run(scenario())
    assert _records(caplog) == []
    assert b._checked_out == 0
