"""Batched single-context decode engine (the one decode mode).

Stage 0 coverage: config preconditions, seq-map arithmetic, engine
inbox/pause plumbing (no model, no llama_cpp import). The step loop's
behavior tests land with Stage 1 (FakeCtx/FakeSampler).
"""

from __future__ import annotations

import pytest

from conftest import (  # the engine's doubles
    EOG,
    FakeCtx,
    FakeSampler,
    engine_options,
    engine_with,
    make_request,
    make_slot,
    raw_config,
)
from core.config import Config
from inference.runaway_capture import CHECK_INTERVAL
from inference.batched_engine import (
    BatchedEngine,
    OutputBridge,
    RetriableEngineError,
    SeqSlot,
    StreamPhase,
    plan_seq_map,
)

# ── config preconditions ──────────────────────────────────────────────


def test_no_cache_strategy_is_implied():
    """An old pool config that names no strategy is refused, the field
    named."""
    from pydantic import ValidationError

    assert Config.model_validate(raw_config()).cache_strategy == "batched"
    with pytest.raises(ValidationError) as err:
        Config.model_validate(raw_config(stack=False))
    assert [(e["loc"], e["type"]) for e in err.value.errors()] == [
        (("cache_strategy",), "missing")
    ]


def test_batched_requires_swa_full():
    """The full profile forks pinned heads: it needs full-size SWA caches,
    named in the refusal; the restricted profile does not."""
    with pytest.raises(
        ValueError, match="cache_strategy batched requires model.swa_full: true"
    ):
        Config.model_validate(raw_config({"swa_full": False}))
    for restricted in ("hybrid_batched", "windowed_batched"):
        raw = {**raw_config(stack=False), "cache_strategy": restricted}
        c = Config.model_validate(raw)
        assert c.restricted_profile and c.model.swa_full is False
    assert Config.model_validate(raw_config()).restricted_profile is False


# ── seq map ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "args, kw, n_seq_max, bands",
    [
        # the working seats are seqs 0 and 1; heads, then reasoning heads
        ((2, ["user_sim"], ["low", "high"]), {}, 6,
         {"persona": {"default": 2, "user_sim": 3}, "reasoning": {"low": 4, "high": 5}}),
        # "default" passed explicitly must not double-allocate
        ((1, ["default"], []), {}, 2, {"persona": {"default": 1}}),
        # 4 working + 2 personas + 2 reasoning = 8; the snapshot band [8, 10)
        ((4, ["default", "user_sim"], ["low", "high"]), {"snapshots": 2}, 10,
         {"snap": [8, 9]}),
        ((4, [], []), {"snapshots": 0}, 5, {"snap": []}),
        # the gpt-oss swarm: 128 seats + default + 2 reasoning + 2 snapshots
        ((128, [], ["low", "high"]), {"snapshots": 2}, 133, {"snap": [131, 132]}),
        # the flow band sits above the snapshots: snaps [6, 8), flow [8, 16)
        ((4, [], ["low"]), {"snapshots": 2, "flow_slots": 8}, 16,
         {"snap": [6, 7], "flow": list(range(8, 16))}),
        ((4, [], []), {"snapshots": 2, "flow_slots": 0}, 7, {"flow": []}),
    ],
    ids=["layout", "default-dedup", "snapshot-band", "no-snapshot-band",
         "production-shape", "flow-band", "no-flow-band"],
)  # fmt: skip
def test_the_seq_map_lays_out_its_bands(args, kw, n_seq_max, bands):
    m = plan_seq_map(*args, **kw)
    assert m.n_seq_max == n_seq_max and m.n_working == args[0]
    got = {
        "persona": m.persona_seqs,
        "reasoning": m.reasoning_seqs,
        "snap": list(m.snap_seqs),
        "flow": list(m.flow_seqs),
    }
    assert bands, "a row must name at least one band"
    assert {k: got[k] for k in bands} == bands


@pytest.mark.parametrize(
    "args, kw, name",
    [
        ((0, [], []), {}, "n_working"),
        ((4, [], []), {"snapshots": -1}, "snapshots"),
        ((4, [], []), {"flow_slots": -1}, "flow_slots"),
        ((4, [], []), {"swa_reserve": -1}, "swa_reserve"),
    ],
    ids=["no-seats", "negative-snapshots", "negative-flow", "negative-reserve"],
)
def test_the_seq_map_refuses_an_impossible_count(args, kw, name):
    with pytest.raises(ValueError, match=name):
        plan_seq_map(*args, **kw)


# ── engine inbox plumbing (no model) ──────────────────────────────────


def _mk_engine() -> BatchedEngine:
    return BatchedEngine(
        llama=None,
        seq_map=plan_seq_map(2, [], []),
        n_batch=8,
        capture_dir="/tmp/llmvp-test-captures",
        options=engine_options(),
    )


def test_control_ops_run_on_decode_thread_and_return_futures():
    import threading

    eng = _mk_engine()
    eng.start()
    try:
        ran_on = eng.control(lambda: threading.current_thread().name).result(5)
        assert ran_on == "llmvp-decode"
        boom = eng.control(lambda: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            boom.result(5)
    finally:
        eng.shutdown()


def test_pause_parks_at_step_boundary_and_resume_continues():
    eng = _mk_engine()
    eng.start()
    try:
        eng.pause(timeout=5)
        # Control ops queued during pause run after resume.
        fut = eng.control(lambda: "post-resume")
        eng.resume()
        assert fut.result(5) == "post-resume"
    finally:
        eng.shutdown()


def _wait_until(pred, timeout=5.0):
    """Poll the decode thread's work from the test thread."""
    import time

    deadline = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < deadline, "the decode thread never got there"
        time.sleep(0.005)


def test_shutdown_fails_a_live_stream_and_refuses_new_work():
    """A stream decoding when shutdown arrives is finished with a retriable
    error at the next step boundary, and the engine takes no more work."""
    import threading

    sampling, release = threading.Event(), threading.Event()

    class _Holding(FakeSampler):
        def sample(self, ctx, idx):
            if self.sampled_at:  # the stream is live: hold it mid-decode
                sampling.set()
                release.wait(5)
            return super().sample(ctx, idx)

    sampler = _Holding([10, 11, 12])
    eng = engine_with(FakeCtx(), samplers={"a": sampler})
    eng.start()
    req = make_request("a", [100])
    eng.submit(req)
    assert sampling.wait(5)
    stopper = threading.Thread(target=eng.shutdown)
    stopper.start()
    _wait_until(lambda: eng._shutdown)
    release.set()
    stopper.join(5)

    assert len(sampler.sampled_at) == 2  # it was decoding, not finished
    assert req.out.done
    assert isinstance(req.out.error, RetriableEngineError)
    assert "engine shut down" in str(req.out.error)
    assert not eng._streams
    with pytest.raises(RetriableEngineError, match="shut down"):
        eng.control(lambda: None)
    with pytest.raises(RetriableEngineError, match="shut down"):
        eng.submit(make_request("b", [100]))


class TestShutdownAnswersEveryCaller:
    """Found 2026-12-13 by the test-suite audit: shutdown failed the live
    streams and nothing else. A request submitted but not yet taken from the
    inbox, one parked for pool room and a control operation not yet run have
    no stream; nothing ever finished them, so their callers waited across a
    model swap or a server stop for as long as their own timeout allowed.
    The engine is paused in each case so the work is certainly still pending
    when the shutdown arrives."""

    def _paused_engine(self):
        eng = _mk_engine()
        eng.start()
        eng.pause(timeout=5)
        return eng

    def test_a_request_still_in_the_inbox_is_failed(self):
        eng = self._paused_engine()
        req = make_request("inbox", [100, 101])
        eng.submit(req)
        eng.shutdown()
        assert req.out.done
        assert isinstance(req.out.error, RetriableEngineError)

    def test_a_request_parked_for_room_is_failed(self):
        eng = self._paused_engine()
        req = make_request("parked", [100, 101])
        # The decode thread is parked at a step boundary (pause's contract),
        # so the queue it alone drains can be filled from here.
        eng._waiting.append(req)
        eng.shutdown()
        assert req.out.done
        assert isinstance(req.out.error, RetriableEngineError)
        assert eng._waiting == []

    def test_a_control_operation_not_yet_run_is_failed(self):
        eng = self._paused_engine()
        fut = eng.control(lambda: "never runs")
        eng.shutdown()
        with pytest.raises(RetriableEngineError):
            fut.result(2)


#: Whose engine shuts down and why, and the code its work is answered with:
#: the primary's (a swap, a stop: the same request may be served after either),
#: a hot secondary's that unloadModel took down (it stays unloaded) and one that
#: stops with the server (cold after the restart); 2026-12-21.
WHOSE = [
    ("", False, "RETRIABLE"),
    ("ovis-ocr2", True, "MODEL_UNLOADED"),
    ("ovis-ocr2", False, "MODEL_NOT_LOADED"),
]
WHOSE_IDS = ["primary", "secondary-unloaded", "secondary-stopped"]


@pytest.fixture
def unload_marks():
    """The resident registry's deliberate-unload marks, cleared around a test."""
    from core import resident_models

    resident_models._reset_for_tests()
    yield resident_models._registry.unloaded
    resident_models._reset_for_tests()


@pytest.mark.parametrize("name, unloaded, code", WHOSE, ids=WHOSE_IDS)
def test_a_live_stream_is_answered_by_whose_engine_shut_down(
    name, unloaded, code, unload_marks
):
    """The rig, 2026-12-21: a page decoding on ovis when ovis was unloaded
    failed RETRIABLE ("engine shut down"), and its retry could only fail."""
    import dataclasses
    import threading

    from core.errors import ModelStopped, ModelUnloaded

    if unloaded:
        unload_marks.add(name)

    sampling, release = threading.Event(), threading.Event()

    class _Holding(FakeSampler):
        def sample(self, ctx, idx):
            if self.sampled_at:  # the stream is live: hold it mid-decode
                sampling.set()
                release.wait(5)
            return super().sample(ctx, idx)

    eng = engine_with(FakeCtx(), samplers={"page": _Holding([10, 11, 12])})
    eng.options = dataclasses.replace(eng.options, model_name=name)
    eng.start()
    req = make_request("page", [100])
    eng.submit(req)
    assert sampling.wait(5)
    stopper = threading.Thread(target=eng.shutdown)
    stopper.start()
    _wait_until(lambda: eng._shutdown)
    release.set()
    stopper.join(5)

    assert req.out.done and req.out.error.extensions["code"] == code
    if name:
        assert isinstance(req.out.error, ModelUnloaded if unloaded else ModelStopped)
        assert req.out.error.extensions["model"] == name
    else:
        assert isinstance(req.out.error, RetriableEngineError)


@pytest.mark.parametrize("name, unloaded, code", WHOSE, ids=WHOSE_IDS)
def test_work_without_a_stream_and_later_work_are_answered_alike(
    name, unloaded, code, unload_marks
):
    """A request in the inbox, one parked for room and a control operation
    not yet run get the same answer as a live stream, and so does work that
    arrives after the shutdown (submit, control)."""
    import dataclasses

    if unloaded:
        unload_marks.add(name)
    eng = _mk_engine()
    eng.options = dataclasses.replace(eng.options, model_name=name)
    eng.start()
    eng.pause(timeout=5)
    inbox = make_request("inbox", [100, 101])
    eng.submit(inbox)
    parked = make_request("parked", [100, 101])
    eng._waiting.append(parked)
    fut = eng.control(lambda: "never runs")
    eng.shutdown()

    assert inbox.out.error.extensions["code"] == code
    assert parked.out.error.extensions["code"] == code
    assert fut.exception(2).extensions["code"] == code
    with pytest.raises(RuntimeError) as late:
        eng.submit(make_request("late", [100]))
    assert late.value.extensions["code"] == code
    with pytest.raises(RuntimeError) as late:
        eng.control(lambda: None)
    assert late.value.extensions["code"] == code


@pytest.mark.parametrize("case", ["no-seat", "sampler-refused", "empty-prompt"])
def test_a_request_the_engine_cannot_run_is_answered_not_admitted(case):
    """Each is the caller's error on its own bridge; the engine runs nothing
    for it (a bad grammar is the usual reason a sampler cannot be built)."""
    from types import SimpleNamespace

    def refuse(req):
        raise ValueError("bad grammar")

    sampler = SimpleNamespace(sample=None, accept=None)
    eng = engine_with(FakeCtx(), samplers={"a": sampler})
    req = make_request("a", [100])
    req._stream_id = "a"
    if case == "no-seat":
        req.slot = None
    elif case == "sampler-refused":
        eng._sampler_factory = refuse
    else:
        req.prompt_tokens = []
    eng._admit(req)
    assert req.out.done and req.out.error is not None
    assert not eng._streams and not eng._waiting


def test_the_prefill_budget_comes_back_once_the_pool_is_empty():
    """KV pressure halves the live prefill budget; nothing running is the one
    moment the cause is certainly gone, so a transient must not tax every
    later request's time to first token."""
    eng = _mk_engine()
    eng._live_prefill_budget, eng._consecutive_pressure = 2, 3
    eng.start()
    try:
        # a control op wakes the idle loop; it runs after the reset
        got = eng.control(
            lambda: (eng._live_prefill_budget, eng._consecutive_pressure)
        ).result(5)
    finally:
        eng.shutdown()
    assert got == (eng._prefill_chunk, 0)


def test_cancelling_after_shutdown_is_harmless():
    """A consumer abandoning its stream after the engine went down: the stream
    is dead anyway, and the cancel must not raise into the consumer's
    cleanup."""
    eng = _mk_engine()
    eng.start()
    eng.shutdown()
    eng.cancel("gone")  # must not raise


def test_health_shape():
    eng = _mk_engine()
    h = eng.health()
    assert "decode_mode" not in h
    assert h["active_streams"] == 0
    for key in (
        "engine_steps",
        "prefill_budget",
        "kv_pressure_events",
        "kv_evictions",
        "engine_fatal",
    ):
        assert key in h


# ── SeqSlot telemetry contract ────────────────────────────────────────


def test_seqslot_duck_types_instance_telemetry_surface():
    """core/inference.py + session_manager read these attrs off the handle
    after a generate call — the SeqSlot facade must carry every one."""
    slot = SeqSlot(seq=0)
    for attr in (
        "n_tokens",
        "_n_ctx",
        "input_ids",
        "_needs_context_refresh",
        "_last_completion_tokens",
        "_last_gen_start_pos",
        "_last_kv_base",
        "_last_dynamic_len",
        "_last_flow_hit",
        "_last_flow_key",
        "_last_cache_hit",
        "_last_temperature",
    ):
        assert hasattr(slot, attr), attr
    assert StreamPhase.PREFILL is not StreamPhase.DECODING


# ── step loop with fakes (no llama_cpp, no thread — drive _admit/_step) ─


def test_single_stream_prefill_decode_eog_and_telemetry():
    ctx = FakeCtx()
    sampler = FakeSampler([10, 11, EOG])
    eng = engine_with(ctx, samplers={"a": sampler})
    req = make_request("a", [100, 101, 102])
    req._stream_id = "a"
    eng._admit(req)

    eng._step()  # prefill all 3 tokens (positions 2,3,4), logits on last
    assert ctx.decoded_batches[0] == [
        (100, 2, (0,), False),
        (101, 3, (0,), False),
        (102, 4, (0,), True),
    ]
    assert sampler.sampled_at == [2]  # last prompt row

    eng._step()  # feeds tok 10 at pos 5, samples 11
    assert ctx.decoded_batches[1] == [(10, 5, (0,), True)]
    eng._step()  # feeds 11, samples EOG -> retire
    assert req.out.done and req.out.error is None
    assert "".join(req.out.chunks) == "<10><11>"

    slot = req.slot
    assert slot._last_completion_tokens == [10, 11]
    assert slot._last_gen_start_pos == 5  # static 2 + prompt 3
    assert slot._last_dynamic_len == 3
    # KV parity: EOG was sampled but never fed — n_tokens excludes it.
    assert slot.n_tokens == 7  # 2 static + 3 prompt + 2 decoded
    assert slot.input_ids == [1, 2, 100, 101, 102, 10, 11]
    assert not eng._streams


def test_prefill_interleaves_with_decoding_stream():
    ctx = FakeCtx()
    s_a, s_b = FakeSampler([10, 11, 12, EOG]), FakeSampler([20, EOG])
    eng = engine_with(ctx, samplers={"a": s_a, "b": s_b}, prefill_chunk=2)

    ra = make_request("a", [100], slot=make_slot(0))
    ra._stream_id = "a"
    eng._admit(ra)
    eng._step()  # a prefills+samples

    rb = make_request("b", [200, 201, 202], slot=make_slot(1))
    rb._stream_id = "b"
    eng._admit(rb)

    eng._step()  # a decodes; b prefills first 2 (budget)
    rows = ctx.decoded_batches[1]
    assert rows[0] == (10, 3, (0,), True)  # a's generation row FIRST
    assert rows[1:] == [(200, 2, (1,), False), (201, 3, (1,), False)]

    eng._step()  # a decodes; b prefills last token (logits)
    rows = ctx.decoded_batches[2]
    assert rows[0][2] == (0,) and rows[1] == (202, 4, (1,), True)
    # Sampled from correct absolute rows.
    assert s_b.sampled_at == [1]
    # Both streams decode together next step.
    eng._step()
    assert [r[2] for r in ctx.decoded_batches[3]] == [(0,), (1,)]


def test_kv_pressure_rewinds_exactly_and_halves_budget():
    # Script: first decode -> 1 (KV full), then success.
    ctx = FakeCtx(decode_script=[1, 0])
    sampler = FakeSampler([10, EOG])
    eng = engine_with(ctx, samplers={"a": sampler}, prefill_chunk=64)
    req = make_request("a", [100, 101, 102])
    req._stream_id = "a"
    eng._admit(req)
    slot = req.slot

    eng._step()  # decode fails with 1
    s = eng._streams["a"]
    # Bookkeeping rewound to the mark; KV truncated at the mark position.
    assert (s.n_past, s.prompt_pos) == (2, 0)
    assert slot.input_ids == [1, 2]
    assert ctx.seq_rm_calls[-1] == (0, 2, -1)
    assert s.phase.value == "prefill"
    assert eng._live_prefill_budget == 32  # halved from 64
    assert eng.health()["kv_pressure_events"] == 1

    eng._step()  # retry succeeds; sampler fires on last prompt row
    assert sampler.sampled_at == [2]
    assert s.phase.value == "decoding"


def test_kv_pressure_evicts_largest_stateless_stream_when_no_prefill():
    ctx = FakeCtx(decode_script=[1])
    s_a, s_b = FakeSampler([10, 11, 12]), FakeSampler([20])
    eng = engine_with(ctx, samplers={"a": s_a, "b": s_b})
    # Two DECODING streams (no prefill left): a is deeper than b.
    for rid, sampler, seq, depth in (("a", s_a, 0, 30), ("b", s_b, 1, 5)):
        slot = make_slot(seq)
        req = make_request(rid, [100], slot=slot)
        req._stream_id = rid
        eng._admit(req)
        s = eng._streams[rid]
        s.phase = StreamPhase.DECODING
        s.prompt_pos = 1
        s.last_token = 9
        s.n_past = depth
    eng._live_prefill_budget = 16  # already at floor

    eng._step()
    a, b = eng._streams.get("a"), eng._streams.get("b")
    assert a is None and b is not None  # deepest stateless stream evicted
    assert eng.health()["kv_evictions"] == 1


def test_stop_text_and_max_tokens_retirement():
    ctx = FakeCtx()
    # "<10><11>" contains stop text "<11>"
    s_a = FakeSampler([10, 11, 12, 13])
    eng = engine_with(ctx, samplers={"a": s_a})
    req = make_request("a", [100], stop_texts=["<11>"])
    req._stream_id = "a"
    eng._admit(req)
    for _ in range(3):
        eng._step()
    assert req.out.done and "".join(req.out.chunks) == "<10><11>"

    # max_tokens cap
    s_b = FakeSampler([20, 21, 22, 23])
    eng2 = engine_with(FakeCtx(), samplers={"b": s_b})
    rb = make_request("b", [100], max_tokens=2)
    rb._stream_id = "b"
    eng2._admit(rb)
    for _ in range(4):
        eng2._step()
    assert rb.out.done and "".join(rb.out.chunks) == "<20><21>"


def test_degenerate_detok_aborts_stream_cleanly(tmp_path):
    ctx = FakeCtx()
    s_a = FakeSampler([999, 999, 999])  # invalid UTF-8 bytes, valid detok
    eng = engine_with(ctx, samplers={"a": s_a}, capture_dir=str(tmp_path))

    # Wire a guard that trips on the 3rd repeat.
    class TripGuard:
        def __init__(self):
            self.n = 0

        def observe(self, tok):
            self.n += 1
            return "run" if self.n >= 3 else None

    eng.options.repetition_guard = TripGuard
    req = make_request("a", [100])
    req._stream_id = "a"
    eng._admit(req)
    for _ in range(4):
        if not eng._streams:
            break
        eng._step()
    from inference.repetition import DegenerateGenerationError

    assert isinstance(req.out.error, DegenerateGenerationError)


def test_closed_bridge_swept_before_step():
    ctx = FakeCtx()
    s_a = FakeSampler([10, 11, 12, 13, 14])
    eng = engine_with(ctx, samplers={"a": s_a})
    req = make_request("a", [100])
    req._stream_id = "a"
    eng._admit(req)
    eng._step()
    req.out.closed = True  # consumer abandoned
    eng._sweep_closed_bridges()
    assert not eng._streams
    assert req.out.done


def test_fatal_decode_fails_all_streams_and_parks_engine():
    boom = RuntimeError(
        "llama_decode failed (code -3): Graph computation failed internally"
    )
    ctx = FakeCtx(decode_script=[boom])
    s_a, s_b = FakeSampler([10]), FakeSampler([20])
    eng = engine_with(ctx, samplers={"a": s_a, "b": s_b})
    ra, rb = make_request("a", [100], slot=make_slot(0)), make_request(
        "b", [200], slot=make_slot(1)
    )
    ra._stream_id, rb._stream_id = "a", "b"
    eng._admit(ra)
    eng._admit(rb)
    try:
        eng._step()
    except RuntimeError as exc:
        eng._on_fatal(exc)
    assert isinstance(ra.out.error, RetriableEngineError)
    assert isinstance(rb.out.error, RetriableEngineError)
    # No rebuild_fn wired -> engine parks unavailable.
    assert eng.health()["engine_fatal"] is not None
    with pytest.raises(RetriableEngineError):
        eng.submit(make_request("c", [1]))


def test_fatal_with_rebuild_heals_and_marks_pinned_seats():
    boom = RuntimeError(
        "llama_decode failed (code -3): Graph computation failed internally"
    )
    ctx = FakeCtx(decode_script=[boom])
    s_a, s_b = FakeSampler([10]), FakeSampler([20])
    eng = engine_with(ctx, samplers={"a": s_a, "b": s_b})
    pinned, stateless = make_slot(0), make_slot(1)
    pinned.pinned = True
    rebuilds = []
    eng._seats = [pinned, stateless]
    eng._rebuild_fn = lambda: rebuilds.append(1)

    ra = make_request("a", [100], slot=pinned)
    rb = make_request("b", [200], slot=stateless)
    ra._stream_id, rb._stream_id = "a", "b"
    eng._admit(ra)
    eng._admit(rb)
    try:
        eng._step()
    except RuntimeError as exc:
        eng._on_fatal(exc)

    assert rebuilds == [1]
    assert isinstance(ra.out.error, RetriableEngineError)
    # The pinned session seat carries what it held (its cells are gone; the
    # session replays it at its next turn); the stateless seat holds nothing to
    # replay (its next prepare re-forks). Both are unflagged once healed.
    assert pinned.cells_lost is not None and not pinned._needs_context_refresh
    assert stateless.cells_lost is None and not stateless._needs_context_refresh
    assert pinned.n_tokens == stateless.n_tokens == 0
    # Engine healed: accepting work again, counters reflect the event.
    h = eng.health()
    assert h["engine_fatal"] is None
    assert h["decode_failures"] == 1 and h["latch_heals"] == 1
    rc = make_request("c", [1], slot=make_slot(1))
    eng.submit(rc)  # must not raise


def test_a_fatal_decode_on_the_running_thread_heals_and_serves_the_next():
    """The decode thread routes a fatal decode itself (_run). The tests above
    call _step and _on_fatal by hand, so a loop that let the error through
    would pass them all; on the server the first -3 on the shared context
    would kill the decode thread, and every stream and every later request
    would hang with the weights still resident."""
    boom = RuntimeError("llama_decode failed (code -3): x")
    s_a, s_b = FakeSampler([10]), FakeSampler([20, EOG])
    eng = engine_with(FakeCtx(decode_script=[boom]), samplers={"a": s_a, "b": s_b})
    rebuilds = []
    eng._rebuild_fn = lambda: rebuilds.append(1)
    eng.start()
    try:
        ra = make_request("a", [100])
        eng.submit(ra)
        _wait_until(lambda: ra.out.done)
        assert isinstance(ra.out.error, RetriableEngineError)
        assert rebuilds == [1] and eng.health()["latch_heals"] == 1

        rb = make_request("b", [200])
        eng.submit(rb)
        _wait_until(lambda: rb.out.done)
        assert rb.out.error is None and "".join(rb.out.chunks) == "<20>"
    finally:
        eng.shutdown()
    assert not eng._thread.is_alive()


def test_evicting_every_stream_fails_each_retriably_and_keeps_the_long_ones():
    """The refresh drain's deadline and a model swap retire every live stream
    (evict_all_streams). Each ends with a retriable error, never a success,
    and one past CHECK_INTERVAL tokens is captured first: on 2026-07-30 a
    60,659-token generation guillotined by the timed refresh left no record
    anywhere."""
    import concurrent.futures

    eng = engine_with(FakeCtx(), samplers={"a": FakeSampler([]), "b": FakeSampler([])})

    def inline(fn):
        fut = concurrent.futures.Future()
        fut.set_result(fn())
        return fut

    eng.control = inline
    reqs = {}
    for rid, seq in (("a", 0), ("b", 1)):
        reqs[rid] = make_request(rid, [100], slot=make_slot(seq))
        reqs[rid]._stream_id = rid
        eng._admit(reqs[rid])
    captures = []
    # "a" sits exactly on the floor, "b" has generated nothing
    eng._streams["a"].completion_tokens = list(range(CHECK_INTERVAL))
    for rid in reqs:
        eng._streams[rid].pipeline.dump_capture = lambda why, rid=rid: captures.append(
            (rid, why)
        )

    assert eng.evict_all_streams("context refresh") == 2
    for req in reqs.values():
        assert req.out.done and isinstance(req.out.error, RetriableEngineError)
    assert captures == [("a", "evicted mid-generation: context refresh")]
    assert eng.h_runaway_captures == 1 and not eng._streams


def test_failed_rebuild_parks_engine():
    boom = RuntimeError("llama_decode failed (code -3): x")
    ctx = FakeCtx(decode_script=[boom])
    eng = engine_with(ctx, samplers={"a": FakeSampler([10])})

    def _bad_rebuild():
        raise RuntimeError("rebuild exploded")

    eng._rebuild_fn = _bad_rebuild
    ra = make_request("a", [100])
    ra._stream_id = "a"
    eng._admit(ra)
    try:
        eng._step()
    except RuntimeError as exc:
        eng._on_fatal(exc)
    assert "rebuild exploded" in (eng.health()["engine_fatal"] or "")


def test_retire_stashes_per_stream_timing():
    ctx = FakeCtx()
    sampler = FakeSampler([10, EOG])
    eng = engine_with(ctx, samplers={"a": sampler})
    req = make_request("a", [100, 101])
    req._stream_id = "a"
    eng._admit(req)
    for _ in range(3):
        if not eng._streams:
            break
        eng._step()
    slot = req.slot
    assert slot._last_prefill_s >= 0.0
    assert slot._last_decode_s >= 0.0
    assert slot._last_completion_tokens == [10]
    # The sampler's temperature, reported back as what the stream used.
    assert slot._last_temperature == 0.0


def test_the_first_token_span_holds_the_prompts_last_batch(monkeypatch):
    """The prefill span ends as the last prompt row is put into a batch, before that batch is decoded: a prompt of one
    micro-batch reads as 0 s and its time as generation (2026-12-28). The first token's span holds all of the prompt.
    """
    clock = [100.0]
    monkeypatch.setattr("inference.batched_engine.time.monotonic", lambda: clock[0])
    ctx = FakeCtx()
    decode = ctx.decode

    def slow(batch):
        clock[0] += 16.0
        return decode(batch)

    ctx.decode = slow
    eng = engine_with(ctx, samplers={"a": FakeSampler([10, 11, EOG])})
    req = make_request("a", [100, 101])
    req._stream_id = "a"
    eng._admit(req)
    submitted = eng._streams["a"].t_submit = clock[0]
    while eng._streams:
        eng._step()
    assert req.slot._last_first_token_s == 16.0
    assert clock[0] - submitted == 48.0  # the prompt, then two tokens' decodes


def test_prepare_and_clear_seat_fork_semantics():
    ctx = FakeCtx()
    eng = engine_with(ctx, samplers={})
    slot = SeqSlot(seq=1, _n_ctx=4096)
    eng.prepare_seat(slot, "default")
    # Cleared then forked from the persona head seq (2 = first head seq).
    assert ctx.seq_rm_calls[-1] == (1, 0, -1)
    assert ctx.seq_cp_calls[-1] == (2, 1, -1, -1)
    assert slot.n_tokens == 2 and slot.input_ids == [1, 2]
    with pytest.raises(KeyError):
        eng.prepare_seat(slot, "ghost")
    eng.clear_seat(slot)
    assert slot.n_tokens == 0 and not slot.pinned


# ── Stage 2: per-seq session surgeries (control ops, live thread) ─────


def _running_engine_with_ctx():
    ctx = FakeCtx()
    eng = engine_with(ctx, samplers={})
    eng.start()
    return ctx, eng


def test_purge_to_truncates_seq_and_bookkeeping():
    ctx, eng = _running_engine_with_ctx()
    try:
        slot = SeqSlot(seq=1, _n_ctx=4096)
        slot._engine_ref = eng
        slot.n_tokens = 10
        slot.input_ids = list(range(10))
        slot.purge_to(6)
        assert (1, 6, -1) in ctx.seq_rm_calls
        assert slot.n_tokens == 6 and slot.input_ids == [0, 1, 2, 3, 4, 5]
    finally:
        eng.shutdown()


def test_window_seat_drops_oldest_half_beyond_static_head():
    ctx, eng = _running_engine_with_ctx()
    try:
        slot = SeqSlot(seq=0, _n_ctx=4096)
        slot.n_tokens = 10
        slot.static_len = 2
        slot.input_ids = list(range(10))
        new_n = eng.window_seat_sync(slot, n_keep=2)
        # n_discard = (10-2)//2 = 4: drop [2,6), shift [6,10) down by 4.
        assert new_n == 6 and slot.n_tokens == 6
        assert (0, 2, 6) in ctx.seq_rm_calls
        assert slot.input_ids == [0, 1, 6, 7, 8, 9]
        assert eng.health()["kv_forced_windows"] == 1
        # No-op below the discard threshold.
        slot2 = SeqSlot(seq=1, _n_ctx=4096)
        slot2.n_tokens = 3
        slot2.input_ids = [0, 1, 2]
        assert eng.window_seat_sync(slot2, n_keep=2) == 3
    finally:
        eng.shutdown()


def test_a_media_seat_is_never_slid():
    """M-RoPE forbids a KV shift, and a 1-pos media seat's sentinel region is
    not position-dense (cell_debt): the slide's seq_add would corrupt its KV.
    The window is refused and the seat untouched."""
    ctx, eng = _running_engine_with_ctx()
    try:
        slot = SeqSlot(seq=0, _n_ctx=4096)
        slot.n_tokens, slot.static_len, slot.has_media = 10, 2, True
        slot.input_ids = list(range(10))
        assert eng.window_seat_sync(slot, n_keep=2) == 10
        assert ctx.seq_rm_calls == [] and ctx.seq_add_calls == []
        assert slot.input_ids == list(range(10))
        assert eng.health()["kv_forced_windows"] == 0
    finally:
        eng.shutdown()


def test_install_head_replaces_seat_content():
    from inference.batched_engine import PersonaHead

    ctx, eng = _running_engine_with_ctx()
    try:
        slot = SeqSlot(seq=1, _n_ctx=4096)
        slot.n_tokens = 50
        head = PersonaHead(name="low", seq=5, tokens=[7, 8, 9])
        eng.install_head_sync(slot, head)
        assert (1, 0, -1) in ctx.seq_rm_calls
        assert (5, 1, -1, -1) in ctx.seq_cp_calls
        assert slot.n_tokens == 3 and slot.static_len == 3
        assert slot.input_ids == [7, 8, 9]
    finally:
        eng.shutdown()


def test_pinned_session_is_windowed_not_destroyed_under_pressure():
    """A pinned seat is the LAST victim, and windowing it is not eviction.

    This asserted "never touched" and passed by doing nothing — which is a
    LIVELOCK: with only pinned streams resident, _relieve_pressure logged an
    error and returned, _step retried, and pressure recurred forever with no
    progress. (The old code said as much: "future: force-window the largest
    session instead.")

    The turn now ends early, but the SESSION SURVIVES — _retire's pinned branch
    advances `slot.n_tokens` to what was actually decoded and leaves the KV
    live, so the next turn continues from a consistent position. That is the
    invariant worth protecting; "the stream object stays in the dict" was not.
    """
    ctx = FakeCtx(decode_script=[1])
    s_a = FakeSampler([10])
    eng = engine_with(ctx, samplers={"a": s_a})
    slot = make_slot(0)
    slot.pinned = True  # session seat
    req = make_request("a", [100], slot=slot)
    req._stream_id = "a"
    eng._admit(req)
    s = eng._streams["a"]
    s.phase = StreamPhase.DECODING
    s.prompt_pos = 1
    s.last_token = 9
    eng._live_prefill_budget = 16
    eng._step()  # terminal pressure: only a pinned stream is resident

    assert "a" not in eng._streams, "the turn ends rather than livelocking"
    assert (
        s.end_reason == "kv_pressure_truncated"
    ), "the caller must be able to tell this from a natural stop"
    assert slot.pinned, "the seat stays a session seat"
    assert slot.n_tokens == s.n_past, "session KV survives at the decoded position"


def test_unpinned_streams_are_windowed_before_pinned_ones():
    """Ordering guard: a stateless borrow is always preferred as the victim."""
    ctx = FakeCtx(decode_script=[1])
    eng = engine_with(ctx, samplers={"a": FakeSampler([10]), "b": FakeSampler([11])})
    pinned_slot, free_slot = make_slot(0), make_slot(1)
    pinned_slot.pinned = True
    for sid, slot in (("a", pinned_slot), ("b", free_slot)):
        req = make_request(sid, [100], slot=slot)
        req._stream_id = sid
        eng._admit(req)
        st = eng._streams[sid]
        st.phase = StreamPhase.DECODING
        st.prompt_pos = 1
        st.last_token = 9
    # Make the pinned stream the LARGEST so "largest wins" would pick it if the
    # pinned preference were not applied first.
    eng._streams["a"].n_past = 9_000
    eng._streams["b"].n_past = 10
    eng._live_prefill_budget = 16
    eng._step()

    assert "a" in eng._streams, "the session must outlive the stateless borrow"
    assert "b" not in eng._streams


@pytest.mark.parametrize(
    "written,captured",
    [(0, False), (CHECK_INTERVAL - 1, False), (CHECK_INTERVAL, True)],
    ids=["nothing", "below-the-floor", "on-the-floor"],
)
def test_a_force_windowed_stream_past_the_floor_leaves_its_text(written, captured):
    """Force-windowing under KV pressure ends a stream early; one that wrote
    CHECK_INTERVAL tokens or more is captured first, as an abandoned or an
    evicted one is, so its text can be read afterwards."""
    ctx = FakeCtx(decode_script=[1])
    eng = engine_with(ctx, samplers={"a": FakeSampler([10])})
    req = make_request("a", [100], slot=make_slot(0))
    req._stream_id = "a"
    eng._admit(req)
    s = eng._streams["a"]
    s.phase = StreamPhase.DECODING
    s.prompt_pos = 1
    s.last_token = 9
    s.completion_tokens = list(range(written))
    captures = []
    s.pipeline.dump_capture = captures.append
    eng._live_prefill_budget = 16
    eng._step()  # the decode reports a full KV and there is no prefill to shrink

    assert "a" not in eng._streams and s.end_reason == "kv_pressure_truncated"
    assert captures == (["force-windowed under KV pressure"] if captured else [])
    assert eng.h_runaway_captures == int(captured)


def test_output_bridge_end_and_error_semantics():
    import asyncio

    async def scenario():
        loop = asyncio.get_running_loop()
        ok = OutputBridge(loop)
        ok.emit("a")
        ok.emit("b")
        ok.finish()
        got = [chunk async for chunk in ok]
        assert got == ["a", "b"]

        bad = OutputBridge(loop)
        bad.emit("partial")
        bad.finish(RetriableEngineError("engine rebuilt"))
        seen = []
        with pytest.raises(RetriableEngineError):
            async for chunk in bad:
                seen.append(chunk)
        assert seen == ["partial"]

    asyncio.run(scenario())


# ── the pressure ladder must actually descend (2026-08-24/25 wedge) ──
#
# Every pre-existing pressure test here scripts the SECOND decode to
# succeed, or hand-sets the budget to the floor. Neither exercises
# repeated pressure, which is exactly why an oscillation that ran
# 2,288,327 times in production was never caught by this file.


def test_the_prefill_budget_never_rises_between_two_pressure_events():
    """The direct regression. Growth used to run once per _step, so the
    halving was undone before the next batch was built and the budget
    oscillated between two values forever."""
    ctx = FakeCtx(decode_script=[1, 1])
    eng = engine_with(ctx, samplers={"a": FakeSampler([10, EOG])}, prefill_chunk=64)
    req = make_request("a", [100, 101, 102])
    req._stream_id = "a"
    eng._admit(req)

    eng._step()
    assert eng._live_prefill_budget == 32  # 64 -> 32
    eng._step()
    # On the old code this reads 32 again (grown back to 64, halved to 32).
    assert eng._live_prefill_budget == 16


def test_repeated_pressure_descends_the_ladder_to_the_floor():
    ctx = FakeCtx(decode_script=[1] * 7)
    eng = engine_with(ctx, samplers={"a": FakeSampler([10, EOG])}, prefill_chunk=64)
    req = make_request("a", [100, 101, 102])
    req._stream_id = "a"
    eng._admit(req)

    seen = []
    for _ in range(7):
        eng._step()
        seen.append(eng._live_prefill_budget)
    # Strictly decreasing until it pins at the floor, and it MUST reach it —
    # rung 2 (evict) is unreachable while the budget stays above _MIN.
    assert seen[0] == 32
    assert min(seen) == 16
    assert seen == sorted(seen, reverse=True)


def test_the_budget_climbs_only_after_clean_steps():
    """Growth on evidence, not on the passage of a step."""
    ctx = FakeCtx(decode_script=[1] + [0] * 8)
    eng = engine_with(ctx, samplers={"a": FakeSampler([10] * 12)}, prefill_chunk=64)
    req = make_request("a", [100, 101, 102])
    req._stream_id = "a"
    eng._admit(req)

    eng._step()
    assert eng._live_prefill_budget == 32
    for _ in range(3):  # _PREFILL_RECOVERY_STEPS - 1
        eng._step()
        assert eng._live_prefill_budget == 32
    eng._step()
    assert eng._live_prefill_budget == 64


def test_sustained_pressure_yields_the_decode_thread():
    from inference import batched_engine as be

    ctx = FakeCtx()
    eng = engine_with(ctx, samplers={}, prefill_chunk=64)
    slept = []
    eng._sleep = slept.append

    eng._consecutive_pressure = be._PRESSURE_BACKOFF_AFTER
    eng._pressure_backoff()
    assert len(slept) == 1 and 0 < slept[0] <= be._PRESSURE_BACKOFF_MAX_S

    # NEVER sleep on pending control work: a control op is a seat release,
    # which is the very thing that relieves the pressure.
    slept.clear()
    eng._control_inbox = [("fn", "fut")]
    eng._pressure_backoff()
    assert slept == []


def test_pressure_below_the_threshold_does_not_yield():
    from inference import batched_engine as be

    eng = engine_with(FakeCtx(), samplers={}, prefill_chunk=64)
    slept = []
    eng._sleep = slept.append
    eng._consecutive_pressure = be._PRESSURE_BACKOFF_AFTER - 1
    eng._pressure_backoff()
    assert slept == []


def test_pressure_that_cannot_be_relieved_clears_the_engine():
    """The backstop. Spinning is not a recoverable state; an empty pool is —
    every caller retries."""
    from inference import batched_engine as be

    ctx = FakeCtx()
    eng = engine_with(ctx, samplers={"a": FakeSampler([10, EOG])}, prefill_chunk=64)
    req = make_request("a", [100, 101, 102])
    req._stream_id = "a"
    eng._admit(req)
    assert eng._streams

    eng._sleep = lambda _s: None
    eng._consecutive_pressure = be._PRESSURE_GIVE_UP
    eng._pressure_backoff()
    assert eng._streams == {}
    assert eng._consecutive_pressure == 0


def test_a_clean_decode_resets_the_pressure_run():
    ctx = FakeCtx(decode_script=[1, 0])
    eng = engine_with(ctx, samplers={"a": FakeSampler([10, EOG])}, prefill_chunk=64)
    req = make_request("a", [100, 101, 102])
    req._stream_id = "a"
    eng._admit(req)
    eng._step()
    assert eng._consecutive_pressure == 1
    eng._step()
    assert eng._consecutive_pressure == 0


def test_start_publishes_the_empty_pool_before_any_request(monkeypatch):
    """A freshly started engine must leave a snapshot in BUS.latest(its name).

    Every other publish is an occupancy change, so an idle engine that has
    served nothing has published nothing -- and a scheduler subscribing to
    it gets no first frame, polls the same empty latest(), settles on its
    legacy rung with cells unknown, and never sends the request that would
    have seeded the bus (measured 2026-09-06). The frame is published from
    start() BEFORE the decode thread exists, the one race-free moment; no
    loop is bound here, exactly as at boot, and latest() must still be set.
    """
    from inference.capacity import PRIMARY, CapacityBus

    bus = CapacityBus()
    monkeypatch.setattr("inference.capacity.BUS", bus)
    eng = _mk_engine()
    assert bus.latest(PRIMARY) is None, "nothing may be published before start()"
    eng.start()
    try:
        snap = bus.latest(PRIMARY)
        assert snap is not None, "start() must publish the initial snapshot"
        assert snap.serving is True
        assert snap.waiting == 0
        assert snap.seats_free == snap.seats_total, "a fresh pool is fully available"
    finally:
        eng.shutdown()


def test_an_engine_that_shut_down_takes_its_snapshot_with_it(monkeypatch):
    """A secondary's engine publishes under its own name, and its snapshot
    goes at shutdown: after ovis was unloaded mid-request on the rig
    (2026-12-21), its last frame, one stream live, stood as the server's. A
    publish after shutdown (a decode thread that outlived the join) cannot
    put it back."""
    import dataclasses

    from inference.capacity import PRIMARY, CapacityBus

    bus = CapacityBus()
    monkeypatch.setattr("inference.capacity.BUS", bus)
    eng = _mk_engine()
    eng.options = dataclasses.replace(eng.options, model_name="ovis-ocr2")
    eng.start()
    assert bus.latest("ovis-ocr2") is not None
    assert bus.latest(PRIMARY) is None, "a secondary never publishes as the primary"
    eng.shutdown()
    assert bus.latest("ovis-ocr2") is None
    eng._publish_capacity()
    assert bus.latest("ovis-ocr2") is None


class _PosCtx(FakeCtx):
    """FakeCtx plus the KV end per seq (memory_seq_pos_max)."""

    def __init__(self, pos):
        super().__init__()
        self.pos = dict(pos)

    def memory_seq_pos_max(self, seq):
        return self.pos.get(seq, -1)


def test_a_stream_whose_seq_disagrees_with_the_kv_fails_alone():
    """2026-10-06: seq 7 held 22,334 positions while a new stream on it
    started at 1,855; llama.cpp rejected the whole batch 148 times over four
    hours, each failure retiring every stream. Now only that stream fails,
    its seq is scrubbed, and the rest of the batch decodes."""
    from inference.batched_engine import RetriableEngineError

    ctx = _PosCtx({0: 1, 1: 500})  # seq 0 ends at the head (n_tokens 2); seq 1 is stale
    eng = engine_with(
        ctx, samplers={"a": FakeSampler([10, EOG]), "b": FakeSampler([20])}
    )
    a = make_request("a", [100], slot=make_slot(0))
    b = make_request("b", [200], slot=make_slot(1))
    for r in (a, b):
        r._stream_id = r.request_id
        eng._admit(r)
    eng._step()
    assert b.out.done and isinstance(b.out.error, RetriableEngineError)
    assert "seq 1 KV ends at 500" in str(b.out.error)
    assert (1, 0, -1) in ctx.seq_rm_calls and b.slot.n_tokens == 0
    assert b.slot._needs_context_refresh is True
    assert all(row[2] == (0,) for row in ctx.decoded_batches[0])  # only seq 0 rows
    assert not a.out.done and eng.h_seq_conflicts == 1
    assert eng.health()["seq_conflicts"] == 1


def test_two_seats_on_one_seq_fail_the_intruder_and_keep_the_owner_kv():
    from inference.batched_engine import RetriableEngineError

    ctx = _PosCtx({0: 1})  # the KV agrees with the seat holding 2 tokens
    eng = engine_with(ctx, samplers={"a": FakeSampler([10]), "b": FakeSampler([20])})
    owner = make_request("a", [100], slot=make_slot(0))
    intruder_slot = make_slot(0, n_tokens=2)
    intruder_slot.n_tokens = 10  # this seat believes the seq holds 10
    intruder = make_request("b", [200], slot=intruder_slot)
    for r in (owner, intruder):
        r._stream_id = r.request_id
        eng._admit(r)
    eng._step()
    assert isinstance(intruder.out.error, RetriableEngineError)
    assert ctx.seq_rm_calls == []  # the owner's cells are untouched
    assert intruder_slot._needs_context_refresh is True
    assert not owner.out.done


def test_an_empty_seq_is_never_a_conflict():
    ctx = _PosCtx({})  # every seq empty: ggml checks only non-empty seqs
    eng = engine_with(ctx, samplers={"a": FakeSampler([10])})
    a = make_request("a", [100], slot=make_slot(0))
    a._stream_id = "a"
    eng._admit(a)
    eng._step()
    assert not a.out.done and eng.h_seq_conflicts == 0


def test_a_seat_waiting_in_the_join_inbox_is_never_cleared():
    """2026-12-04: a request submitted but not yet admitted holds a seat
    prepared for it; a clear then took the head from under its first chunk."""
    ctx = _PosCtx({})
    eng = engine_with(ctx, samplers={"a": FakeSampler([10])})
    slot = make_slot(0)
    eng._join_inbox.append(make_request("a", [100], slot=slot))
    assert eng.clear_seat(slot) is False
    assert ctx.seq_rm_calls == [] and eng.h_clear_refusals == 1


def test_a_conflicting_seat_is_scrubbed_before_its_stream_is_failed():
    """Failing the stream wakes its consumer, whose release hands the seat
    on: the next holder must find it scrubbed already (2026-12-04)."""
    ctx = _PosCtx({1: 500})
    eng = engine_with(ctx, samplers={"b": FakeSampler([20])})
    b = make_request("b", [200], slot=make_slot(1))
    at_finish = {}
    finish = b.out.finish

    def recording_finish(error=None):
        at_finish.update(
            n_tokens=b.slot.n_tokens,
            refresh=b.slot._needs_context_refresh,
            removed=list(ctx.seq_rm_calls),
        )
        finish(error)

    b.out.finish = recording_finish
    b._stream_id = "b"
    eng._admit(b)
    eng._step()
    assert at_finish == {"n_tokens": 0, "refresh": True, "removed": [(1, 0, -1)]}


def test_a_seat_counts_the_streams_admitted_onto_it_and_retired_from_it():
    ctx = FakeCtx()
    eng = engine_with(ctx, samplers={"a": FakeSampler([EOG])})
    slot = make_slot(0)
    a = make_request("a", [100], slot=slot)
    a._stream_id = "a"
    eng._admit(a)
    assert slot.streams_seen == 1
    for _ in range(5):
        if a.out.done:
            break
        eng._step()
    assert a.out.done and slot.streams_seen == 2


def test_chaos_seat_conflict_fails_one_stream_alone_and_scrubs_its_seat(
    monkeypatch,
):
    from inference import chaos
    from inference.batched_engine import RetriableEngineError, StreamPhase

    monkeypatch.setitem(chaos.left, "seat_conflict", 1)
    ctx = _PosCtx({})
    eng = engine_with(ctx, samplers={"c": FakeSampler([10])})
    c = make_request("c", [300], slot=make_slot(1))
    c._stream_id = "c"
    eng._admit(c)
    s = eng._streams["c"]
    s.phase, s.last_token, s.n_past = StreamPhase.DECODING, 5, 20
    ctx.pos[1] = 19  # the seat and the cache agree
    assert eng._drop_inconsistent_seqs([s]) == []
    assert chaos.left["seat_conflict"] == 0
    assert isinstance(c.out.error, RetriableEngineError)
    assert "stream starts at 23" in str(c.out.error)  # 20, put 3 ahead
    assert ctx.seq_rm_calls == [(1, 0, -1)]  # the scrub, nothing else
    assert c.slot.n_tokens == 0 and c.slot._needs_context_refresh is True
