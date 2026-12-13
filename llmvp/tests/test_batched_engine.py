"""Batched single-context decode engine (the one decode mode).

Stage 0 coverage: config preconditions, seq-map arithmetic, engine
inbox/pause plumbing (no model, no llama_cpp import). The step loop's
behavior tests land with Stage 1 (FakeCtx/FakeSampler).
"""

from __future__ import annotations

import pytest

from conftest import BATCHED_MODEL as _BATCHED_MODEL
from core.config import Config
from inference.batched_engine import (
    BatchedEngine,
    OutputBridge,
    RetriableEngineError,
    SeqSlot,
    StreamPhase,
    plan_seq_map,
)

# ── config preconditions ──────────────────────────────────────────────


def _cfg(model_extra=None, resources_extra=None, *, stack=True) -> dict:
    """A raw config dict naming cache_strategy batched, with the swa_full it
    needs; ``stack=False`` leaves both out (the validator's own tests)."""
    return {
        **({"cache_strategy": "batched"} if stack else {}),
        "app": {"host": "0.0.0.0", "port": 1, "log_level": "info"},
        "model": {
            "name": "m",
            "family": "harmony",
            "path": "/nonexistent.gguf",
            "n_ctx": 4096,
            "n_gpu_layers": 0,
            "seed": -1,
            "verbose": False,
            **(_BATCHED_MODEL if stack else {}),
            **(model_extra or {}),
        },
        "prompt": {"persona_file": "./knowledge/SOUL.md"},
        "generation": {},
        "knowledge": {"tokens_bin": "./data/m.tokens.bin", "token_limit": 1024},
        "resources": {
            "cpu_threads": 1,
            "max_concurrent_requests": 2,
            **(resources_extra or {}),
        },
        "logging": {"enabled": False},
    }


@pytest.mark.parametrize("mode", ["pool", "batched", "turbo"])
def test_the_decode_mode_key_is_refused_by_name(mode):
    """Pool mode was removed on 2026-12-11 (the fork-drop plan's stage 3),
    which left decode_mode one value: the key is refused with a line saying
    what to do, whatever it states."""
    with pytest.raises(
        ValueError,
        match=r"resources.decode_mode went with pool mode on 2026-12-11; there is "
        r"no batched equivalent: remove the line",
    ):
        Config.model_validate(_cfg(resources_extra={"decode_mode": mode}))


def test_no_cache_strategy_is_implied():
    """An old pool config that names no strategy is refused, the field
    named."""
    assert Config.model_validate(_cfg()).cache_strategy == "batched"
    with pytest.raises(ValueError, match=r"cache_strategy\n  Field required"):
        Config.model_validate(_cfg(stack=False))


def test_batched_requires_swa_full():
    """The full profile forks pinned heads: it needs full-size SWA caches,
    named in the refusal; the restricted profile does not."""
    with pytest.raises(
        ValueError, match="cache_strategy batched requires model.swa_full: true"
    ):
        Config.model_validate(_cfg({"swa_full": False}))
    for restricted in ("hybrid_batched", "windowed_batched"):
        raw = {**_cfg(stack=False), "cache_strategy": restricted}
        c = Config.model_validate(raw)
        assert c.restricted_profile and c.model.swa_full is False
    assert Config.model_validate(_cfg()).restricted_profile is False


def test_batched_rejects_speculative():
    with pytest.raises(ValueError, match="speculative"):
        Config.model_validate(_cfg({**_BATCHED_MODEL, "speculative": True}))


def test_slot_personas_is_refused_by_name():
    # It was warned and ignored under batched; it went with pool mode.
    with pytest.raises(
        ValueError,
        match="resources.slot_personas went with pool mode on 2026-12-11; the "
        "batched equivalent is the personas map",
    ):
        Config.model_validate(
            _cfg(_BATCHED_MODEL, {"slot_personas": ["default", "default"]})
        )


# ── seq map ───────────────────────────────────────────────────────────


def test_seq_map_layout_and_bounds():
    m = plan_seq_map(2, ["user_sim"], ["low", "high"])
    assert m.n_working == 2  # the working seats are seqs 0 and 1
    assert m.persona_seqs == {"default": 2, "user_sim": 3}
    assert m.reasoning_seqs == {"low": 4, "high": 5}
    assert m.n_seq_max == 6


def test_seq_map_default_dedup_and_minimums():
    # "default" passed explicitly must not double-allocate.
    m = plan_seq_map(1, ["default"], [])
    assert m.persona_seqs == {"default": 1}
    assert m.n_seq_max == 2
    with pytest.raises(ValueError, match="n_working"):
        plan_seq_map(0, [], [])


# ── engine inbox plumbing (no model) ──────────────────────────────────


def _options(**over):
    """EngineOptions with the config defaults (core/config.py) for the
    settings it takes from a config; ``over`` replaces any."""
    from inference.batched_engine import EngineOptions

    kw = dict(family="", count_shared_head_once=False, long_cycle_guard=True)
    return EngineOptions(**{**kw, **over})


def _mk_engine() -> BatchedEngine:
    return BatchedEngine(
        llama=None,
        seq_map=plan_seq_map(2, [], []),
        n_batch=8,
        capture_dir="/tmp/llmvp-test-captures",
        options=_options(),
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


def test_shutdown_rejects_new_work_and_fails_streams():
    eng = _mk_engine()
    eng.start()
    eng.shutdown()
    with pytest.raises(RuntimeError, match="shut down"):
        eng.control(lambda: None)
    assert isinstance(RetriableEngineError("x"), RuntimeError)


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
        req = _req("inbox", [100, 101])
        eng.submit(req)
        eng.shutdown()
        assert req.out.done
        assert isinstance(req.out.error, RetriableEngineError)

    def test_a_request_parked_for_room_is_failed(self):
        eng = self._paused_engine()
        req = _req("parked", [100, 101])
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


class FakeCtx:
    """Records KV ops; decode returns scripted codes (default 0)."""

    def __init__(self, decode_script=None):
        self.decode_script = list(decode_script or [])
        self.decoded_batches = []  # list of row tuples per decode call
        self.seq_rm_calls = []
        self.seq_cp_calls = []
        self.seq_add_calls = []

    def decode(self, batch):
        # The engine's lazy embd batch for vision installs (the binding's
        # batch: conftest's FakeBatch under the test binding) has no
        # .rows; record its row count instead so embd decodes still register
        # as decode calls.
        self.decoded_batches.append(
            list(batch.rows)
            if hasattr(batch, "rows")
            else [("embd", int(batch.n_tokens()))]
        )
        if self.decode_script:
            code = self.decode_script.pop(0)
            if isinstance(code, Exception):
                raise code
            return code
        return 0

    def memory_seq_rm(self, seq, p0, p1):
        self.seq_rm_calls.append((seq, p0, p1))

    def memory_seq_cp(self, src, dst, p0, p1):
        self.seq_cp_calls.append((src, dst, p0, p1))

    def memory_seq_add(self, seq, p0, p1, delta):
        self.seq_add_calls.append((seq, p0, p1, delta))

    def memory_seq_pos_max(self, seq):
        # every seq reads as empty: the engine's seq/KV agreement check passes
        # every stream (_PosCtx models a KV end)
        return -1


class FakeBatch:
    def __init__(self):
        self.rows = []

    def reset(self):
        self.rows = []

    def add_token(self, token, pos, seq_ids, logits):
        self.rows.append((token, pos, tuple(seq_ids), bool(logits)))

    def n_tokens(self):
        return len(self.rows)


class FakeSampler:
    """Pops tokens from a script; records accepts."""

    def __init__(self, script):
        self.script = list(script)
        self.accepted = []
        self.sampled_at = []  # idx values used

    def sample(self, ctx, idx):
        self.sampled_at.append(idx)
        return self.script.pop(0)

    def accept(self, token, accept_grammar):
        self.accepted.append((token, accept_grammar))


class FakeVocab:
    """ouro's Model as the token pipeline reads it."""

    def detokenize(self, tokens, special=False, remove_special=False):
        # token N -> b"<N>"; token 999 -> invalid UTF-8 continuation byte
        out = b""
        for t in tokens:
            out += b"\xa9" if t == 999 else f"<{t}>".encode()
        return out


class FakeLlama:
    def __init__(self, ctx):
        self._ctx = ctx
        self._seed = 42
        self._n_ctx = 4096
        self._model = FakeVocab()


class FakeBridge:
    def __init__(self):
        self.chunks = []
        self.error = None
        self.done = False
        self.closed = False

    def emit(self, text):
        self.chunks.append(text)

    def finish(self, error=None):
        self.error = error
        self.done = True


EOG = 7777


def _engine_with(
    ctx,
    *,
    samplers,
    n_batch=64,
    prefill_chunk=None,
    seats=2,
    capture_dir="/tmp/llmvp-test-captures",
):
    from inference.batched_engine import BatchedEngine, PersonaHead

    heads = {"default": PersonaHead(name="default", seq=seats, tokens=[1, 2])}
    eng = BatchedEngine(
        FakeLlama(ctx),
        plan_seq_map(seats, [], []),
        n_batch=n_batch,
        prefill_chunk=prefill_chunk,
        persona_heads=heads,
        capture_dir=capture_dir,
        sampler_factory=lambda req: samplers[req.request_id],
        is_eog=lambda tok: tok == EOG,
        # guards tested separately
        options=_options(repetition_guard=lambda: None, long_cycle_guard=False),
    )
    eng._batch = FakeBatch()
    return eng


def _slot(seq, n_tokens=2):
    s = SeqSlot(seq=seq, _n_ctx=4096)
    s.n_tokens = n_tokens
    s.static_len = n_tokens
    s.input_ids = [1, 2][:n_tokens]
    return s


def _req(rid, prompt, max_tokens=8, slot=None, stop_texts=None):
    from inference.batched_engine import StreamRequest

    return StreamRequest(
        prompt_tokens=list(prompt),
        max_tokens=max_tokens,
        sampling_kwargs={"temp": 0.0},
        out=FakeBridge(),
        slot=slot or _slot(0),
        stop_texts=stop_texts or [],
        request_id=rid,
    )


def test_single_stream_prefill_decode_eog_and_telemetry():
    ctx = FakeCtx()
    sampler = FakeSampler([10, 11, EOG])
    eng = _engine_with(ctx, samplers={"a": sampler})
    req = _req("a", [100, 101, 102])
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
    eng = _engine_with(ctx, samplers={"a": s_a, "b": s_b}, prefill_chunk=2)

    ra = _req("a", [100], slot=_slot(0))
    ra._stream_id = "a"
    eng._admit(ra)
    eng._step()  # a prefills+samples

    rb = _req("b", [200, 201, 202], slot=_slot(1))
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
    eng = _engine_with(ctx, samplers={"a": sampler}, prefill_chunk=64)
    req = _req("a", [100, 101, 102])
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
    eng = _engine_with(ctx, samplers={"a": s_a, "b": s_b})
    # Two DECODING streams (no prefill left): a is deeper than b.
    for rid, sampler, seq, depth in (("a", s_a, 0, 30), ("b", s_b, 1, 5)):
        slot = _slot(seq)
        req = _req(rid, [100], slot=slot)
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
    eng = _engine_with(ctx, samplers={"a": s_a})
    req = _req("a", [100], stop_texts=["<11>"])
    req._stream_id = "a"
    eng._admit(req)
    for _ in range(3):
        eng._step()
    assert req.out.done and "".join(req.out.chunks) == "<10><11>"

    # max_tokens cap
    s_b = FakeSampler([20, 21, 22, 23])
    eng2 = _engine_with(FakeCtx(), samplers={"b": s_b})
    rb = _req("b", [100], max_tokens=2)
    rb._stream_id = "b"
    eng2._admit(rb)
    for _ in range(4):
        eng2._step()
    assert rb.out.done and "".join(rb.out.chunks) == "<20><21>"


def test_degenerate_detok_aborts_stream_cleanly(tmp_path):
    ctx = FakeCtx()
    s_a = FakeSampler([999, 999, 999])  # invalid UTF-8 bytes, valid detok
    eng = _engine_with(ctx, samplers={"a": s_a}, capture_dir=str(tmp_path))

    # Wire a guard that trips on the 3rd repeat.
    class TripGuard:
        def __init__(self):
            self.n = 0

        def observe(self, tok):
            self.n += 1
            return "run" if self.n >= 3 else None

    eng.options.repetition_guard = TripGuard
    req = _req("a", [100])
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
    eng = _engine_with(ctx, samplers={"a": s_a})
    req = _req("a", [100])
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
    eng = _engine_with(ctx, samplers={"a": s_a, "b": s_b})
    ra, rb = _req("a", [100], slot=_slot(0)), _req("b", [200], slot=_slot(1))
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
        eng.submit(_req("c", [1]))


def test_fatal_with_rebuild_heals_and_marks_pinned_seats():
    boom = RuntimeError(
        "llama_decode failed (code -3): Graph computation failed internally"
    )
    ctx = FakeCtx(decode_script=[boom])
    s_a, s_b = FakeSampler([10]), FakeSampler([20])
    eng = _engine_with(ctx, samplers={"a": s_a, "b": s_b})
    pinned, stateless = _slot(0), _slot(1)
    pinned.pinned = True
    rebuilds = []
    eng._seats = [pinned, stateless]
    eng._rebuild_fn = lambda: rebuilds.append(1)

    ra = _req("a", [100], slot=pinned)
    rb = _req("b", [200], slot=stateless)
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
    rc = _req("c", [1], slot=_slot(1))
    eng.submit(rc)  # must not raise


def test_failed_rebuild_parks_engine():
    boom = RuntimeError("llama_decode failed (code -3): x")
    ctx = FakeCtx(decode_script=[boom])
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10])})

    def _bad_rebuild():
        raise RuntimeError("rebuild exploded")

    eng._rebuild_fn = _bad_rebuild
    ra = _req("a", [100])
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
    eng = _engine_with(ctx, samplers={"a": sampler})
    req = _req("a", [100, 101])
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


def test_prepare_and_clear_seat_fork_semantics():
    ctx = FakeCtx()
    eng = _engine_with(ctx, samplers={})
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
    eng = _engine_with(ctx, samplers={})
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
    eng = _engine_with(ctx, samplers={"a": s_a})
    slot = _slot(0)
    slot.pinned = True  # session seat
    req = _req("a", [100], slot=slot)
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
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10]), "b": FakeSampler([11])})
    pinned_slot, free_slot = _slot(0), _slot(1)
    pinned_slot.pinned = True
    for sid, slot in (("a", pinned_slot), ("b", free_slot)):
        req = _req(sid, [100], slot=slot)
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
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10, EOG])}, prefill_chunk=64)
    req = _req("a", [100, 101, 102])
    req._stream_id = "a"
    eng._admit(req)

    eng._step()
    assert eng._live_prefill_budget == 32  # 64 -> 32
    eng._step()
    # On the old code this reads 32 again (grown back to 64, halved to 32).
    assert eng._live_prefill_budget == 16


def test_repeated_pressure_descends_the_ladder_to_the_floor():
    ctx = FakeCtx(decode_script=[1] * 7)
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10, EOG])}, prefill_chunk=64)
    req = _req("a", [100, 101, 102])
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
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10] * 12)}, prefill_chunk=64)
    req = _req("a", [100, 101, 102])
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
    eng = _engine_with(ctx, samplers={}, prefill_chunk=64)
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

    eng = _engine_with(FakeCtx(), samplers={}, prefill_chunk=64)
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
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10, EOG])}, prefill_chunk=64)
    req = _req("a", [100, 101, 102])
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
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10, EOG])}, prefill_chunk=64)
    req = _req("a", [100, 101, 102])
    req._stream_id = "a"
    eng._admit(req)
    eng._step()
    assert eng._consecutive_pressure == 1
    eng._step()
    assert eng._consecutive_pressure == 0


def test_start_publishes_the_empty_pool_before_any_request(monkeypatch):
    """A freshly started engine must leave a snapshot in BUS.latest().

    Every other publish is an occupancy change, so an idle engine that has
    served nothing has published nothing -- and a scheduler subscribing to
    it gets no first frame, polls the same empty latest(), settles on its
    legacy rung with cells unknown, and never sends the request that would
    have seeded the bus (measured 2026-09-06). The frame is published from
    start() BEFORE the decode thread exists, the one race-free moment; no
    loop is bound here, exactly as at boot, and latest() must still be set.
    """
    from inference.capacity import CapacityBus

    bus = CapacityBus()
    monkeypatch.setattr("inference.capacity.BUS", bus)
    eng = _mk_engine()
    assert bus.latest() is None, "nothing may be published before start()"
    eng.start()
    try:
        snap = bus.latest()
        assert snap is not None, "start() must publish the initial snapshot"
        assert snap.serving is True
        assert snap.waiting == 0
        assert snap.seats_free == snap.seats_total, "a fresh pool is fully available"
    finally:
        eng.shutdown()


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
    eng = _engine_with(
        ctx, samplers={"a": FakeSampler([10, EOG]), "b": FakeSampler([20])}
    )
    a = _req("a", [100], slot=_slot(0))
    b = _req("b", [200], slot=_slot(1))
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
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10]), "b": FakeSampler([20])})
    owner = _req("a", [100], slot=_slot(0))
    intruder_slot = _slot(0, n_tokens=2)
    intruder_slot.n_tokens = 10  # this seat believes the seq holds 10
    intruder = _req("b", [200], slot=intruder_slot)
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
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10])})
    a = _req("a", [100], slot=_slot(0))
    a._stream_id = "a"
    eng._admit(a)
    eng._step()
    assert not a.out.done and eng.h_seq_conflicts == 0


def test_a_seat_waiting_in_the_join_inbox_is_never_cleared():
    """2026-12-04: a request submitted but not yet admitted holds a seat
    prepared for it; a clear then took the head from under its first chunk."""
    ctx = _PosCtx({})
    eng = _engine_with(ctx, samplers={"a": FakeSampler([10])})
    slot = _slot(0)
    eng._join_inbox.append(_req("a", [100], slot=slot))
    assert eng.clear_seat(slot) is False
    assert ctx.seq_rm_calls == [] and eng.h_clear_refusals == 1


def test_a_conflicting_seat_is_scrubbed_before_its_stream_is_failed():
    """Failing the stream wakes its consumer, whose release hands the seat
    on: the next holder must find it scrubbed already (2026-12-04)."""
    ctx = _PosCtx({1: 500})
    eng = _engine_with(ctx, samplers={"b": FakeSampler([20])})
    b = _req("b", [200], slot=_slot(1))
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
    eng = _engine_with(ctx, samplers={"a": FakeSampler([EOG])})
    slot = _slot(0)
    a = _req("a", [100], slot=slot)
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
    eng = _engine_with(ctx, samplers={"c": FakeSampler([10])})
    c = _req("c", [300], slot=_slot(1))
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
