"""Pool scaling: generation guard, drain-abort, backoff, LRU reaping.

Exercises the real ``LlamaCppBackend`` with stubbed instance
creation/warm-up and plain fake instances — llama_cpp is never imported
(its import is lazy), so the asyncio scaling logic runs fast and
model-free. House style matches the existing suite: sync test functions
driving ``asyncio.run``.

The invariant under test: no GPU work (generation, eval, load_state,
save_state — every generation_guard span) may run concurrently with a
JIT scaling operation's spawn/warm-up/teardown.
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace

import pytest

from inference.backends.llama_cpp_backend import LlamaCppBackend
from inference.repetition import DegenerateGenerationError

# ── fakes ─────────────────────────────────────────────────────────────


class FakeState:
    n_tokens = 10
    llama_state_size = 1024


class FakeLlama:
    """Stands in for a Llama instance — every GPU op is a no-op."""

    def __init__(self):
        self._ctx = object()
        self._batch = object()

    def load_state(self, state):
        pass

    def save_state(self):
        return FakeState()

    def reset(self):
        pass

    def close(self):
        pass


def make_backend(
    jit_limit=None,
    max_concurrent=2,
    backend_timeout=0.2,
    scale_wait_timeout=0.5,
    instance_idle_ttl=0.1,
) -> LlamaCppBackend:
    """Real backend, stub creation/warm-up, fake instances, tiny timeouts."""
    config = SimpleNamespace(
        resources=SimpleNamespace(
            cpu_threads=1,
            max_concurrent_requests=max_concurrent,
            jit_concurrency_limit=jit_limit,
            scale_wait_timeout=scale_wait_timeout,
            instance_idle_ttl=instance_idle_ttl,
        ),
        app=SimpleNamespace(backend_timeout=backend_timeout),
    )
    backend = LlamaCppBackend(config)
    backend._check_is_hybrid = lambda inst: False
    backend._create_primary_instance = lambda: FakeLlama()

    backend.spawn_calls = 0

    def _create_shared(primary, n_ctx_override=None):
        backend.spawn_calls += 1
        return FakeLlama()

    backend._create_shared_instance = _create_shared

    def _warm_up(inst, idx=0, persona=None):
        if backend._static_state is None:
            backend._static_state = FakeState()

    backend._warm_up_instance = _warm_up
    backend.rewarm_calls = 0

    def _rewarm():
        backend.rewarm_calls += 1

    backend._rewarm_after_teardown = _rewarm
    backend._close_shared_context = lambda inst: None
    # Neutralize the cooldown so reap tests don't have to wait it out.
    backend._last_scale_up_time = time.monotonic() - 10_000
    return backend


def install_stream(backend, chunks=("a", "b"), error_after=None):
    """Patch generate_stream_sync with a canned sync generator."""

    def fake_stream(instance, prompt_tokens, max_tokens, temperature, **kwargs):
        for i, chunk in enumerate(chunks):
            if error_after is not None and i == error_after:
                raise DegenerateGenerationError("test-degenerate")
            yield chunk

    backend.generate_stream_sync = fake_stream


async def teardown(backend):
    await backend._cancel_scaler_task()


async def consume_first_then_hold(backend, proceed: asyncio.Event):
    """Start a stream, consume one chunk, hold mid-stream until told.

    Between chunks the generation_guard stays held — the generation is
    'active' from the pool's perspective, exactly like a slow client.
    """
    agen = backend.generate_stream_async(FakeLlama(), [1, 2, 3], 16, 0.4)
    first = await agen.__anext__()
    assert first == "a"

    async def finish():
        await proceed.wait()
        async for _ in agen:
            pass

    return asyncio.create_task(finish()), agen


# ── eager mode (production path) ──────────────────────────────────────


def test_eager_init_full_pool_and_identical_lifecycle():
    async def main():
        backend = make_backend(jit_limit=None, max_concurrent=2)
        await backend.initialize()
        assert len(backend._all_instances) == 2
        assert backend._pool_queue.qsize() == 2
        assert backend._scaler_task is None  # no scaler in eager mode
        assert backend._ready_event.is_set()
        health = backend.get_health_status()
        assert health["status"] == "ok"
        assert health["jit_enabled"] is False
        await teardown(backend)

    asyncio.run(main())


def test_eager_acquire_release_updates_checked_out_not_generations():
    async def main():
        backend = make_backend(jit_limit=None, max_concurrent=2)
        await backend.initialize()
        inst = await backend.acquire_instance()
        assert backend._checked_out == 1
        assert backend._active_generations == 0  # checkout is not GPU work
        await backend.release_instance(inst)
        assert backend._checked_out == 0
        await teardown(backend)

    asyncio.run(main())


# ── generation counter lifecycle ──────────────────────────────────────


def test_generation_counter_balances_on_stream_completion():
    async def main():
        backend = make_backend(jit_limit=None, max_concurrent=1)
        await backend.initialize()
        install_stream(backend)
        proceed = asyncio.Event()
        finisher, _ = await consume_first_then_hold(backend, proceed)
        assert backend._active_generations == 1
        assert not backend._drain_event.is_set()
        proceed.set()
        await finisher
        assert backend._active_generations == 0
        assert backend._drain_event.is_set()
        await teardown(backend)

    asyncio.run(main())


def test_generation_counter_balances_on_stream_abandon():
    async def main():
        backend = make_backend(jit_limit=None, max_concurrent=1)
        await backend.initialize()
        install_stream(backend)
        agen = backend.generate_stream_async(FakeLlama(), [1], 16, 0.4)
        await agen.__anext__()
        assert backend._active_generations == 1
        await agen.aclose()  # client disconnects mid-stream
        assert backend._active_generations == 0
        assert backend._drain_event.is_set()
        await teardown(backend)

    asyncio.run(main())


def test_generation_counter_balances_on_generation_error():
    async def main():
        backend = make_backend(jit_limit=None, max_concurrent=1)
        await backend.initialize()
        install_stream(backend, chunks=("a", "b"), error_after=1)
        agen = backend.generate_stream_async(FakeLlama(), [1], 16, 0.4)
        await agen.__anext__()
        with pytest.raises(DegenerateGenerationError):
            async for _ in agen:
                pass
        assert backend._active_generations == 0
        assert backend._drain_event.is_set()
        await teardown(backend)

    asyncio.run(main())


# ── scaling vs generations ────────────────────────────────────────────


def test_pinned_idle_checkout_does_not_block_scale_up():
    """DEFECT-3a regression: a session pinned between turns (checkout
    held, no generation running) must not stall the drain — scale-up
    proceeds immediately."""

    async def main():
        backend = make_backend(jit_limit=3, max_concurrent=1)
        await backend.initialize()
        pinned = await backend.acquire_instance()  # session pin, idle
        assert backend._checked_out == 1

        started = time.perf_counter()
        second = await backend.acquire_instance()  # queue empty → scale-up
        elapsed = time.perf_counter() - started

        assert len(backend._all_instances) == 3
        assert second is not None
        # Drain returned instantly — nowhere near the 0.2s drain timeout.
        assert elapsed < 0.15
        await backend.release_instance(pinned)
        await backend.release_instance(second)
        await teardown(backend)

    asyncio.run(main())


def test_scale_up_aborts_on_drain_timeout_without_spawning():
    """DEFECT-1 regression: an active generation that outlives the drain
    budget must ABORT the scale-up — no contexts spawned concurrently
    with GPU work — and set the retry backoff."""

    async def main():
        backend = make_backend(jit_limit=3, max_concurrent=1, backend_timeout=0.05)
        await backend.initialize()
        install_stream(backend)
        # Empty the queue so the scale-up's "instances became available"
        # double-check doesn't short-circuit before the drain.
        pinned = await backend.acquire_instance()
        proceed = asyncio.Event()
        finisher, _ = await consume_first_then_hold(backend, proceed)
        assert backend._active_generations == 1

        await backend._jit_batch_scale_up()

        assert backend.spawn_calls == 0  # nothing spawned under load
        assert len(backend._all_instances) == 1
        assert backend._scaling_gate.is_set()  # gate reopened via finally
        assert backend._scale_up_backoff_until > time.monotonic()

        proceed.set()
        await finisher
        await backend.release_instance(pinned)
        await teardown(backend)

    asyncio.run(main())


def test_scale_up_backoff_suppresses_retrigger():
    async def main():
        backend = make_backend(jit_limit=3, max_concurrent=1, backend_timeout=0.05)
        await backend.initialize()
        backend._scale_up_backoff_until = time.monotonic() + 60

        pinned = await backend.acquire_instance()  # drains queue
        # Next acquire: backoff suppresses scale-up; falls to slow path
        # and times out on the empty queue (backend_timeout 0.05s).
        with pytest.raises(RuntimeError, match="busy"):
            await backend.acquire_instance()
        assert backend.spawn_calls == 0
        await backend.release_instance(pinned)
        await teardown(backend)

    asyncio.run(main())


def test_scaling_gate_blocks_new_generation_until_open():
    async def main():
        backend = make_backend(jit_limit=None, max_concurrent=1)
        await backend.initialize()
        install_stream(backend)
        backend._scaling_gate.clear()

        chunks = []

        async def consume():
            async for c in backend.generate_stream_async(FakeLlama(), [1], 16, 0.4):
                chunks.append(c)

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.05)
        assert chunks == []  # blocked at the gate
        assert backend._active_generations == 0

        backend._scaling_gate.set()
        await task
        assert chunks == ["a", "b"]
        await teardown(backend)

    asyncio.run(main())


def test_gate_generation_timeout_raises_clear_error():
    async def main():
        backend = make_backend(
            jit_limit=None, max_concurrent=1, scale_wait_timeout=0.05
        )
        await backend.initialize()
        install_stream(backend)
        backend._scaling_gate.clear()
        agen = backend.generate_stream_async(FakeLlama(), [1], 16, 0.4)
        with pytest.raises(RuntimeError, match="scale_wait_timeout"):
            await agen.__anext__()
        assert backend._active_generations == 0
        backend._scaling_gate.set()
        await teardown(backend)

    asyncio.run(main())


def test_generation_guard_reentrancy_no_deadlock_and_balanced_count():
    """A session turn holds the guard across its whole body; the generate
    wrapper re-enters inside it via ``_nested_guard=True``. The nested
    entry must not wait on the scaling gate (a scaler draining behind a
    closed gate would deadlock against us) and the counter must balance."""

    async def main():
        backend = make_backend(jit_limit=None, max_concurrent=1)
        await backend.initialize()
        install_stream(backend)

        async with backend.generation_guard():
            assert backend._active_generations == 1
            # A scaler closes the gate and starts draining — it is now
            # waiting for US. Our nested generate must proceed regardless
            # (this is exactly session_turn mid-turn).
            backend._scaling_gate.clear()
            chunks = []
            async for c in backend.generate_stream_async(
                FakeLlama(), [1], 16, 0.4, _nested_guard=True
            ):
                chunks.append(c)
                assert backend._active_generations == 2
            assert chunks == ["a", "b"]
            assert backend._active_generations == 1
            backend._scaling_gate.set()

        assert backend._active_generations == 0
        assert backend._drain_event.is_set()
        await teardown(backend)

    asyncio.run(main())


def test_concurrent_acquires_single_batch_spawn():
    async def main():
        backend = make_backend(jit_limit=3, max_concurrent=1)
        await backend.initialize()
        pinned = await backend.acquire_instance()  # empty the queue

        a, b = await asyncio.gather(
            backend.acquire_instance(), backend.acquire_instance()
        )
        # Batch spawns all remaining slots exactly once (TOCTOU
        # double-check stops the second caller from re-spawning).
        assert backend.spawn_calls == 2  # limit 3 − existing 1
        assert len(backend._all_instances) == 3
        assert a is not None and b is not None
        for inst in (pinned, a, b):
            await backend.release_instance(inst)
        await teardown(backend)

    asyncio.run(main())


# ── LRU reaping ───────────────────────────────────────────────────────


async def _scaled_up_backend():
    backend = make_backend(jit_limit=3, max_concurrent=1, instance_idle_ttl=0.05)
    await backend.initialize()
    pinned = await backend.acquire_instance()
    await backend._jit_batch_scale_up()
    await backend.release_instance(pinned)
    assert len(backend._all_instances) == 3
    backend._last_scale_up_time = time.monotonic() - 10_000  # bypass cooldown
    return backend


def test_scaler_tick_reaps_at_most_one_lru_and_respects_ttl():
    async def main():
        backend = await _scaled_up_backend()
        metas = backend._instance_meta
        non_primary = [
            i for i in backend._all_instances if i is not backend._primary_instance
        ]
        now = time.monotonic()
        # Staggered idle times: lru is far past the ttl, fresh is recent.
        lru, fresh = non_primary
        metas[id(lru)].last_released_at = now - 100
        metas[id(fresh)].last_released_at = now  # idle < ttl → protected

        await backend._scaler_tick()
        assert len(backend._all_instances) == 2
        assert lru not in backend._all_instances  # LRU picked
        assert fresh in backend._all_instances
        assert backend.rewarm_calls == 0  # pool not back to 1 yet

        await backend._scaler_tick()  # fresh still inside its ttl
        assert len(backend._all_instances) == 2

        await teardown(backend)

    asyncio.run(main())


def test_rewarm_only_when_pool_returns_to_one_and_health_fields_stable():
    async def main():
        backend = await _scaled_up_backend()
        now = time.monotonic()
        for inst in backend._all_instances:
            if inst is not backend._primary_instance:
                backend._instance_meta[id(inst)].last_released_at = now - 100

        await backend._scaler_tick()
        assert len(backend._all_instances) == 2
        assert backend.rewarm_calls == 0
        await backend._scaler_tick()
        assert len(backend._all_instances) == 1
        assert backend.rewarm_calls == 1  # exactly once, at pool=1

        health = backend.get_health_status()
        for key in (
            "status",
            "pool_size",
            "available_instances",
            "active_instances",
            "in_flight",
            "jit_enabled",
            "jit_limit",
        ):
            assert key in health, f"missing health field {key}"
        assert health["checked_out"] == 0
        assert len(health["instances"]) == 1
        assert health["instances"][0]["is_primary"] is True

        await teardown(backend)

    asyncio.run(main())


# ── resident-seq fallback: un-fragmentation gate ──────────────────────


class ShiftyCtx:
    def __init__(self, can_shift: bool):
        self._can = can_shift

    def memory_can_shift(self):
        return self._can


def test_resident_fallback_unfragments_context():
    # A model that cannot shift (iSWA without swa_full — the OLMo 2026-07-22
    # incident) must not keep the resident seq-band context: without
    # kv_unified, llama.cpp splits n_ctx per sequence, so n_seq_max=12 left
    # the fallback with a twelfth of the window (5,632 cells — smaller than
    # the first design prompt). The gate must force single-seq and rebuild.
    async def main():
        backend = make_backend(jit_limit=None, max_concurrent=1)
        primary = FakeLlama()
        primary._ctx = ShiftyCtx(False)
        primary.context_params = SimpleNamespace(n_seq_max=12)
        backend._create_primary_instance = lambda: primary
        backend._resident_requested = True
        rebuilds = []
        backend._refresh_context_sync = lambda inst: rebuilds.append(
            inst.context_params.n_seq_max
        )
        await backend.initialize()
        assert backend._resident_active is False
        assert rebuilds == [1]  # rebuilt after forcing single-seq
        await teardown(backend)

    asyncio.run(main())


def test_resident_active_keeps_band():
    # Shift-capable model: resident stays active, no rebuild happens.
    async def main():
        backend = make_backend(jit_limit=None, max_concurrent=1)
        primary = FakeLlama()
        primary._ctx = ShiftyCtx(True)
        primary.context_params = SimpleNamespace(n_seq_max=12)
        backend._create_primary_instance = lambda: primary
        backend._resident_requested = True
        rebuilds = []
        backend._refresh_context_sync = lambda inst: rebuilds.append(1)
        await backend.initialize()
        assert backend._resident_active is True
        assert rebuilds == []
        assert primary.context_params.n_seq_max == 12
        await teardown(backend)

    asyncio.run(main())


# ── abandoned-stream retirement (the copy_logits race) ────────────────
#
# Live failure (qwen3-next, July 22): the agent watchdog cancelled a 33k-
# token runaway; the sync generator's deferred GeneratorExit fired 1.1s
# into the NEXT request on the same instance and tore down shared sampling
# state under it → copy_logits(None) → no inference progress for 23 min.
# The fix: generate_stream_async deterministically closes the sync
# generator before the guard drops (finally, shielded), and retires any
# still-registered prior stream before a new stream's first token.


def test_close_stream_gen_suspended():
    closed = []

    def gen_fn():
        try:
            yield "a"
            yield "b"
        finally:
            closed.append(True)

    g = gen_fn()
    assert next(g) == "a"  # suspended at a yield
    assert LlamaCppBackend._close_stream_gen(g) is True
    assert closed == [True]


def test_close_stream_gen_waits_out_inflight_next():
    import threading

    release = threading.Event()
    closed = []

    def gen_fn():
        try:
            yield "a"
            release.wait(5)  # simulates a slow llama_decode inside next()
            yield "b"
        finally:
            closed.append(True)

    g = gen_fn()
    assert next(g) == "a"
    t = threading.Thread(target=lambda: next(g))
    t.start()
    time.sleep(0.05)  # the worker is now blocked inside next()
    threading.Timer(0.2, release.set).start()
    assert LlamaCppBackend._close_stream_gen(g, timeout_s=5) is True
    assert closed == [True]
    t.join(5)


def test_close_stream_gen_timeout_returns_false():
    import threading

    release = threading.Event()

    def gen_fn():
        yield "a"
        release.wait(10)
        yield "b"

    g = gen_fn()
    next(g)
    t = threading.Thread(target=lambda: next(g))
    t.start()
    time.sleep(0.05)
    assert LlamaCppBackend._close_stream_gen(g, timeout_s=0.3) is False
    release.set()  # let the thread finish; retire the generator for real
    t.join(5)
    LlamaCppBackend._close_stream_gen(g, timeout_s=1)


def test_abandoned_stream_closed_on_aclose():
    # Consumer abandons mid-stream (the watchdog-cancel path drives
    # aclose): the sync generator's finally must have run and the
    # registration cleared by the time aclose returns.
    async def main():
        backend = make_backend()
        await backend.initialize()
        state = {"closed": False}

        def fake_stream(instance, prompt_tokens, max_tokens, temperature, **kwargs):
            try:
                for i in range(1000):
                    yield f"c{i}"
            finally:
                state["closed"] = True

        backend.generate_stream_sync = fake_stream
        inst = FakeLlama()
        agen = backend.generate_stream_async(inst, [1], 16, 0.4)
        assert await agen.__anext__() == "c0"
        assert inst._active_stream_gen is not None
        await agen.aclose()
        assert state["closed"] is True
        assert inst._active_stream_gen is None
        await teardown(backend)

    asyncio.run(main())


def test_cancelled_consumer_closes_stream():
    # End-to-end task cancellation: after the cancelled task settles (plus
    # the loop draining asyncgen finalization), the stream must be retired.
    async def main():
        backend = make_backend()
        await backend.initialize()
        state = {"closed": False}

        def fake_stream(instance, prompt_tokens, max_tokens, temperature, **kwargs):
            try:
                for i in range(1000):
                    yield f"c{i}"
            finally:
                state["closed"] = True

        backend.generate_stream_sync = fake_stream
        inst = FakeLlama()
        started = asyncio.Event()

        async def consume():
            async for _ in backend.generate_stream_async(inst, [1], 16, 0.4):
                started.set()
                await asyncio.sleep(3600)  # slow client, cancelled mid-stream

        task = asyncio.create_task(consume())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        for _ in range(40):  # asyncgen finalization is scheduled, not inline
            if state["closed"]:
                break
            await asyncio.sleep(0.05)
        assert state["closed"] is True
        assert inst._active_stream_gen is None
        await teardown(backend)

    asyncio.run(main())


def test_prior_abandoned_stream_retired_before_reuse():
    # Lazy-finalization escape hatch: a prior stream still registered on
    # the instance (its GC close never ran) is closed by the entry check
    # before the new stream produces its first token.
    async def main():
        backend = make_backend()
        await backend.initialize()
        closed = []

        def orphan_fn():
            try:
                yield "x"
                yield "y"
            finally:
                closed.append(True)

        orphan = orphan_fn()
        next(orphan)  # suspended mid-stream, GeneratorExit pending forever
        inst = FakeLlama()
        inst._active_stream_gen = orphan
        install_stream(backend, chunks=("a", "b"))
        out = []
        async for c in backend.generate_stream_async(inst, [1], 16, 0.4):
            out.append(c)
        assert out == ["a", "b"]
        assert closed == [True]  # retired before the new stream ran
        assert inst._active_stream_gen is None
        await teardown(backend)

    asyncio.run(main())


# ── adaptive head-swap beyond harmony ─────────────────────────────────
#
# Pins key on the resolved effort point's LINE (formats/effort.py) since the
# effort line (2026-12-04); the real family schemas are used, so these also
# pin what each converted / shimmed family pins in production.


def _backend_with_family(
    family,
    *,
    head_swap=True,
    resident=True,
    default_effort=50,
    thinking="per_request",
    effort_points=None,
):
    from types import SimpleNamespace

    from formats.registry import clear_cache

    clear_cache()
    backend = make_backend(jit_limit=None, max_concurrent=1)
    backend.config.model = SimpleNamespace(
        family=family,
        reasoning_head_swap=head_swap,
        default_effort=default_effort,
        effort_points=effort_points,
        thinking=thinking,
        thinking_available=True,
        resident_seq_cache=resident,
    )
    LlamaCppBackend.__init__(backend, backend.config)
    return backend


def test_head_swap_enabled_for_a_bimodal_family():
    """A family qualifies when its effort points render distinct lines into
    the cached head. BIMODAL collapse (gemma, production default 100 =
    <|think|>): the only other line is the padded off-state, so ONE extra
    head is pinned, built at its point (0)."""
    b = _backend_with_family("gemma", default_effort=100)
    assert b._reasoning_head_swap is True
    assert b._reasoning_default_line == "<|think|>"
    assert b._reasoning_pins == {"  ": 0}
    # gemma's points disagree on think: a gated family. Until 2026-12-04 its
    # session head machinery stood down; now only its non-thinking head is
    # kept out of sessions (option (b)). The padded off line is quiet.
    assert b._reasoning_gated is True
    assert b._reasoning_quiet_lines == {"  "}


def test_head_swap_tekken_pins_only_high():
    """Tekken activation (2026-08-03): mistral-medium's dial is head-borne
    ([MODEL_SETTINGS] reasoning_effort), so per-request efforts need the
    head swap. Parity is natural — both rendered heads tokenize to 12
    tokens ("none" and "high" are single tokens in the tekken vocab), no
    padding trick required. With default_effort 10 (the old thinking_mode
    low; text 'none'), the 0 and 50 points collapse onto the default and only
    the 'high' head is pinned (tekken's points: 0 / 50 "none", 100 "high";
    all think, so tekken is no gate family and its head-swap stays live)."""
    b = _backend_with_family("tekken", default_effort=10)
    assert b._reasoning_head_swap is True
    assert b._reasoning_pins == {"high": 100}
    assert b._reasoning_gated is False
    assert b._reasoning_quiet_lines == set()


def test_head_swap_harmony_pins_the_two_other_words():
    b = _backend_with_family("harmony", default_effort=50)
    assert b._reasoning_head_swap is True
    assert b._reasoning_default_line == "medium"
    assert b._reasoning_pins == {"low": 10, "high": 100}


def test_head_swap_disabled_for_a_family_whose_head_has_no_slot():
    """glm4 renders no reasoning line into its head (no prefix, no
    post_system, no {reasoning} in the template): every point builds the
    same head, so pinning would be waste. Until 2026-12-04 the test was
    "harmony, or a reasoning.levels map" — mimo2's map pinned three
    identical heads."""
    for fam in ("glm4", "mimo2"):
        b = _backend_with_family(fam)
        assert b._reasoning_head_swap is False, fam


def test_head_swap_disabled_without_resident_or_flag():
    assert _backend_with_family("harmony", resident=False)._reasoning_head_swap is False
    assert (
        _backend_with_family("harmony", head_swap=False)._reasoning_head_swap is False
    )


def test_head_swap_policy_on_pins_nothing():
    """thinking: "on" serves ONE point for every request — one line, no head
    to swap to (the old code pinned every level's head regardless). Since
    D4 (2026-12-04) that point is the config's default_effort; with none
    set, the family's top, as before."""
    b = _backend_with_family("harmony", thinking="on", default_effort=None)
    assert b._reasoning_default_line == "high"
    assert b._reasoning_pins == {}
    assert b._reasoning_head_swap is False
    b = _backend_with_family("harmony", thinking="on", default_effort=50)
    assert b._reasoning_default_line == "medium"
    assert b._reasoning_pins == {}
    assert b._reasoning_head_swap is False


def test_head_swap_config_override_moves_the_pins():
    """model.effort_points replaces the family's points: a model whose card
    places its settings differently gets ITS heads pinned."""
    b = _backend_with_family(
        "harmony",
        default_effort=0,
        effort_points=[
            {"at": 0, "think": True, "line": "low"},
            {"at": 90, "think": True, "line": "high"},
        ],
    )
    assert b._reasoning_default_line == "low"
    assert b._reasoning_pins == {"high": 90}


def test_head_resolution_serves_the_family_ceiling():
    """Replaces _clamp_reasoning_level (2026-08-16, operator: a ceiling
    request on a family whose map stops lower serves the highest that
    exists, never the default): 100 resolves to harmony's "high" point and
    muse-glimmer's "xhigh"; every point's line is the default's or pinned."""
    b = _backend_with_family("harmony", default_effort=10)
    assert b._resolve_head(100).line == "high"
    assert b._resolve_head(75).line == "high"  # tie 50/100 -> the higher
    assert b._resolve_head("xhigh").line == "high"  # legacy alias
    m = _backend_with_family("muse-glimmer", default_effort=10)
    assert m._resolve_head(100).line == "xhigh"
    assert m._resolve_head(75).line.strip() == "high"
    for fam_backend in (b, m):
        lines = set(fam_backend._reasoning_pins) | {fam_backend._reasoning_default_line}
        for effort in range(0, 101):
            assert fam_backend._resolve_head(effort).line in lines


def _pinned_instance(backend, static=(1, 2, 3, 4)):
    """A pool instance with the default head on SEQ_STATIC and the backend's
    pins on the reasoning band, as _pin_reasoning_heads leaves it (the head
    tokens are fakes: each pin's head is [9, at, at, at])."""
    from tests.conftest import make_instance

    inst = make_instance(n_tokens=len(static))
    inst._static_tokens = list(static)
    inst._static_len = len(static)
    default = backend._reasoning_default_line
    inst._reasoning_seqs = {default: 0}
    inst._reasoning_head_tokens = {default: list(static)}
    inst._reasoning_head_len = {default: len(static)}
    for i, (line, at) in enumerate(backend._reasoning_pins.items()):
        inst._reasoning_seqs[line] = 100 + i
        inst._reasoning_head_tokens[line] = [9, at, at, at]
        inst._reasoning_head_len[line] = 4
    inst._reasoning_current = default
    return inst


def test_install_forks_the_head_the_resolved_point_renders():
    b = _backend_with_family("harmony", default_effort=50)
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    assert b._install_reasoning_head(inst, 100) is True
    assert inst._reasoning_current == "high"
    assert list(inst.input_ids[:4]) == [9, 100, 100, 100]
    # the legacy alias and a nearby effort resolve to the same pinned head
    assert b._install_reasoning_head(inst, "low") is True
    assert inst._reasoning_current == "low"
    assert b._install_reasoning_head(inst, 20) is True  # nearest: 10 = low
    assert inst._reasoning_current == "low"


def test_effort_zero_is_a_request_on_the_completion_path():
    """0 must swap to the 0 point's head — a falsy check served the default."""
    b = _backend_with_family("harmony", default_effort=50)
    b._decode_mode = "pool"
    b._resident_active = True
    inst = _pinned_instance(b)
    out = b._completion_reasoning_head(inst, [1, 2, 3, 4, 77], 0)
    assert out == [9, 10, 10, 10, 77]  # the low head + the dynamic tail
    # the default point's line needs no swap
    inst = _pinned_instance(b)
    assert b._completion_reasoning_head(inst, [1, 2, 3, 4, 77], 50) == [
        1,
        2,
        3,
        4,
        77,
    ]
    assert b._completion_reasoning_head(inst, [1, 2, 3, 4, 77], None) == [
        1,
        2,
        3,
        4,
        77,
    ]


def test_splice_keys_on_the_line_and_skips_the_installed_one():
    b = _backend_with_family("harmony", default_effort=50)
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    inst.n_tokens = 10
    assert b._splice_reasoning_head(inst, 50) is False  # already installed
    assert b._splice_reasoning_head(inst, 75) is True  # tie -> high
    assert inst._reasoning_current == "high"
    assert b._splice_reasoning_head(inst, 100) is False  # same line


def test_a_hybrid_never_splices_but_still_installs_at_turn_0():
    """dev/effort_line/HYBRID_CHECK.md: a mid-session splice on a recurrent
    model loses the body's state (§25(d): logits off by 4.8-8.3), so it is
    refused and the session keeps its head; the turn-0 whole-sequence install
    is exact and stays allowed."""
    b = _backend_with_family("harmony", default_effort=50)
    b._decode_mode = "pool"
    b._is_hybrid = True
    inst = _pinned_instance(b)
    inst.n_tokens = 10
    assert b._splice_reasoning_head(inst, 100) is False
    assert inst._reasoning_current == "medium"
    assert b._install_reasoning_head(inst, 100) is True  # turn 0: whole-seq fork
    assert inst._reasoning_current == "high"


# ── option (b): a gated family never installs a non-thinking head in a
# session (2026-12-04, dev/effort_line/HEAD_SWAP.md; it replaced the
# stand-down, under which gate families never swapped session heads at all).


@pytest.mark.parametrize(
    "family, default_effort, think_effort, think_line",
    [
        # gemma resting at 100: the only thinking head IS the default; a 100
        # turn re-forks it. The off head never reaches a session.
        ("gemma", 100, 100, "<|think|>"),
        # chatml (step-3.7) resting at 50 ("medium"): its 0 point reuses the
        # "low" line, a head that thinks — still not installed for a 0 turn
        # (the gate closes it on the current head); 10 installs "low".
        ("chatml", 50, 10, "low"),
        # hy3 resting at 50 (nearest point 10, "low"): no_think never installs.
        ("hunyuan3", 50, 100, "high"),
    ],
)
def test_gated_session_keeps_its_head_on_a_zero_turn(
    family, default_effort, think_effort, think_line
):
    b = _backend_with_family(family, default_effort=default_effort)
    assert b._reasoning_head_swap is True and b._reasoning_gated is True
    b._decode_mode = "pool"
    default = b._reasoning_default_line
    # turn 0 at 0: nothing installed, the default head stays
    inst = _pinned_instance(b)
    ops_before = len(inst._ctx.ops)
    assert b._install_reasoning_head(inst, 0) is False
    assert inst._reasoning_current == default
    assert len(inst._ctx.ops) == ops_before  # no KV surgery at all
    # a thinking turn swaps to its head
    assert b._install_reasoning_head(inst, think_effort) is True
    assert inst._reasoning_current == think_line
    # mid-session at 0: the splice keeps the thinking head
    inst.n_tokens = 10
    ops_before = len(inst._ctx.ops)
    assert b._splice_reasoning_head(inst, 0) is False
    assert inst._reasoning_current == think_line
    assert len(inst._ctx.ops) == ops_before


def test_gated_session_splices_between_thinking_heads():
    """hy3 swaps between its thinking heads like any family (per-turn depth,
    which the stand-down used to block), and a turn without an effort
    follows the default point back (option (e))."""
    b = _backend_with_family("hunyuan3", default_effort=50)
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    inst.n_tokens = 10
    assert b._splice_reasoning_head(inst, 100) is True
    assert inst._reasoning_current == "high"
    assert b._splice_reasoning_head(inst, 0) is False  # (b): high stays
    assert inst._reasoning_current == "high"
    assert b._splice_reasoning_head(inst, None) is True  # (e): back to low
    assert inst._reasoning_current == "low"
    assert b._splice_reasoning_head(inst, None) is False  # already there


def test_gemma_resting_off_splices_to_think_and_never_back():
    """A config whose default_effort rests on gemma's OFF point: the default
    head is the off head. A thinking turn splices <|think|> in (the padded
    heads are equal length); after that neither a 0 turn nor a turn without
    an effort (which resolves to the default, 0) puts the off head back —
    the gate closes those turns on the thinking head."""
    b = _backend_with_family("gemma", default_effort=0)
    assert b._reasoning_default_line == "  "
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    inst.n_tokens = 10
    assert b._splice_reasoning_head(inst, 0) is False
    assert b._splice_reasoning_head(inst, None) is False
    assert inst._reasoning_current == "  "
    assert b._splice_reasoning_head(inst, 100) is True
    assert inst._reasoning_current == "<|think|>"
    assert b._splice_reasoning_head(inst, 0) is False
    assert b._splice_reasoning_head(inst, None) is False
    assert inst._reasoning_current == "<|think|>"


def test_tekken_still_installs_none():
    """tekken declares think True at "none" (it has no gate: the head is its
    whole switch), so it is not gated and (b) never applies — a 0 request
    installs "none" on a config resting at high, and a turn without an
    effort splices back to the default "high" (option (e) stops a head from
    sticking)."""
    b = _backend_with_family("tekken", default_effort=100)
    assert b._reasoning_gated is False
    assert b._reasoning_pins == {"none": 0}
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    assert b._install_reasoning_head(inst, 0) is True
    assert inst._reasoning_current == "none"
    assert list(inst.input_ids[:4]) == [9, 0, 0, 0]
    inst.n_tokens = 10
    assert b._splice_reasoning_head(inst, None) is True
    assert inst._reasoning_current == "high"
    assert b._splice_reasoning_head(inst, 0) is True
    assert inst._reasoning_current == "none"


def test_a_completion_on_a_gated_family_still_installs_the_off_head():
    """(b) is a SESSION rule. A stateless completion installs the requested
    point's head, off heads included, so its head and gate agree as in the
    official template (until 2026-12-04 the pool path returned before the
    install on gate families; the batched path never did)."""
    b = _backend_with_family("gemma", default_effort=100)
    b._decode_mode = "pool"
    b._resident_active = True
    inst = _pinned_instance(b)
    out = b._completion_reasoning_head(inst, [1, 2, 3, 4, 77], 0)
    assert out == [9, 0, 0, 0, 77]  # the off head + the dynamic tail
    assert inst._reasoning_current == "  "


def test_a_refused_splice_onto_a_quiet_head_warns_the_thinking_is_lost(caplog):
    """The edge (b) leaves: the head rests on a non-thinking point's head
    (gemma resting at 0), a thinking turn needs a splice, and the splice is
    refused (unequal head lengths). The turn is not failed; a WARNING names
    the lost thinking."""
    import logging

    b = _backend_with_family("gemma", default_effort=0)
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    inst._reasoning_head_tokens["<|think|>"] = [9, 100, 100, 100, 100]
    inst._reasoning_head_len["<|think|>"] = 5  # unpadded: 5 vs the off head's 4
    inst.n_tokens = 10
    with caplog.at_level(logging.WARNING):
        assert b._splice_reasoning_head(inst, 100) is False
    assert inst._reasoning_current == "  "
    lost = [r for r in caplog.records if "THINKING LOST" in r.getMessage()]
    assert len(lost) == 1 and lost[0].levelno == logging.WARNING
    assert "unequal head lengths" in lost[0].getMessage()


def test_a_refused_splice_between_thinking_heads_loses_no_thinking(caplog):
    """A refused splice from one thinking head to another (hy3 low -> high,
    unequal lengths) keeps a head that can think: only the mismatch warning,
    never the lost-thinking one."""
    import logging

    b = _backend_with_family("hunyuan3", default_effort=50)
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    inst._reasoning_head_len["high"] = 5
    inst.n_tokens = 10
    with caplog.at_level(logging.WARNING):
        assert b._splice_reasoning_head(inst, 100) is False
    msgs = [r.getMessage() for r in caplog.records]
    assert any("head-len mismatch" in m for m in msgs)
    assert not any("THINKING LOST" in m for m in msgs)


class _FakeHeadEngine:
    """The batched engine's head surface: pinned heads + the two control
    ops, recorded. splice_head_sync refuses unequal lengths like the real
    one (head vs the seat's static_len)."""

    def __init__(self, backend, persona_len=4, reasoning_len=4):
        self._persona_heads = {
            "default": SimpleNamespace(seq=1, n_tokens=persona_len, tokens=[1] * 4)
        }
        self._reasoning_heads = {
            line: SimpleNamespace(seq=100 + i, n_tokens=reasoning_len, tokens=[9] * 4)
            for i, line in enumerate(backend._reasoning_pins)
        }
        self.ops = []

    def install_head_sync(self, slot, head):
        self.ops.append(("install", head.seq))
        slot.static_len = head.n_tokens
        slot._reasoning_current = None

    def splice_head_sync(self, slot, head):
        if head.n_tokens != slot.static_len:
            self.ops.append(("refused", head.seq))
            return False
        self.ops.append(("splice", head.seq))
        return True


def _batched_backend(family, default_effort, **engine_kw):
    b = _backend_with_family(family, default_effort=default_effort)
    b._decode_mode = "batched"
    b._engine = _FakeHeadEngine(b, **engine_kw)
    seat = SimpleNamespace(seq=7, persona="default", static_len=4, n_tokens=4)
    return b, seat


def test_batched_gated_session_never_installs_a_non_thinking_head():
    b, seat = _batched_backend("gemma", 100)
    assert b._install_reasoning_head(seat, 0) is False
    seat.n_tokens = 10
    assert b._splice_reasoning_head(seat, 0) is False
    assert b._engine.ops == []  # no control op reached the decode thread
    # hy3: no_think is kept out, high splices in, None follows the default
    b, seat = _batched_backend("hunyuan3", 50)
    seat.n_tokens = 10
    assert b._splice_reasoning_head(seat, 0) is False
    assert b._splice_reasoning_head(seat, 100) is True
    assert seat._reasoning_current == "high"
    assert b._splice_reasoning_head(seat, None) is True
    assert seat._reasoning_current == "low"
    assert b._engine.ops == [("splice", 101), ("splice", 1)]


def test_batched_refused_splice_onto_a_quiet_head_warns(caplog):
    import logging

    b, seat = _batched_backend("gemma", 0, reasoning_len=5)
    seat.n_tokens = 10
    with caplog.at_level(logging.WARNING):
        assert b._splice_reasoning_head(seat, 100) is False
    assert any("THINKING LOST" in r.getMessage() for r in caplog.records)
    assert b._engine.ops == [("refused", 100)]


def test_a_native_range_value_has_no_pinned_head(caplog):
    """deepseek41 pins only its POINTS (0 here, beside the default's 75): a
    value inside the range is served by the gate on the default head, never
    by an invented pin, and is no warning (the gate applies its think). (Until
    2026-12-04 the session path stood down on gate families; now it is the
    pins that have nothing to fork for a native value.)"""
    import logging

    b = _backend_with_family("deepseek41", default_effort=75)
    assert b._reasoning_default_line.startswith("Reasoning Effort: 75 (")
    assert b._reasoning_pins == {"": 0}
    assert b._reasoning_gated is True
    b._decode_mode = "pool"
    b._resident_active = True
    inst = _pinned_instance(b)
    with caplog.at_level(logging.WARNING):
        assert b._completion_reasoning_head(inst, [1, 2, 3, 4, 5], 37) == [
            1,
            2,
            3,
            4,
            5,
        ]
        # the same with the swap in play: the native value has no pin
        b._reasoning_head_swap = True
        assert b._completion_reasoning_head(inst, [1, 2, 3, 4, 5], 37) == [
            1,
            2,
            3,
            4,
            5,
        ]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert inst._reasoning_current == b._reasoning_default_line


# ── option (e): the head follows the turn, through the real SessionManager ──


def _drive_session(monkeypatch, backend, inst, efforts):
    """Run ``efforts`` as consecutive turns of one resident session through
    SessionManager.session_turn. The manager's backend is a thin double
    whose head-swap actuators are ``backend``'s REAL methods (recorded); the
    renderer, tokenizer and generation are stubbed as in
    test_session_degenerate. Returns [(op, effort, returned, head after)]."""
    import core.session_manager as sm
    from core.session_manager import SessionManager, SessionState

    class _Renderer:
        def for_config(self, model_cfg):
            return self  # the manager binds its backend's config (D14)

        def render_turn_transition_segments(self):
            return []

        def render_user_segments(self, prompt):
            return [(prompt, False)]

        def render_generation_prompt_segments(self, effort=None):
            return []

        def resolve(self, effort=None, reasoning=None):
            return SimpleNamespace(think=True)

        def prefills_think_opener(self, effort=None):
            return False

        def stop_tokens(self, mode=None):
            return []

    monkeypatch.setattr(sm, "_get_format_renderer", lambda family: _Renderer())
    monkeypatch.setattr(sm, "get_cached_tokenizer", lambda: object())
    monkeypatch.setattr(sm, "tokenize_segments", lambda tok, segs: [1, 2, 3])
    calls = []

    class _Backend:
        _resident_active = True
        _resident_static_len = 4
        _session_flow_fork = False
        _reasoning_head_swap = True
        config = SimpleNamespace(
            model=SimpleNamespace(
                family="test",
                session_full_replay=True,
                resident_strip_reasoning=False,
            ),
            generation=None,
        )

        def _install_reasoning_head(self, i, effort):
            got = backend._install_reasoning_head(i, effort)
            calls.append(("install", effort, got, i._reasoning_current))
            return got

        def _splice_reasoning_head(self, i, effort):
            got = backend._splice_reasoning_head(i, effort)
            calls.append(("splice", effort, got, i._reasoning_current))
            return got

        def _window_resident_seq(self, i, n_keep):
            raise AssertionError("no turn here should window")

        def generate_stream_async(self, **kw):
            async def _gen():
                i = kw["instance"]
                i.n_tokens += len(kw["prompt_tokens"]) + 2  # the turn decodes
                yield "ok"

            return _gen()

    mgr = SessionManager(_Backend())
    mgr._sessions["s1"] = SessionState(instance=inst)

    async def drive():
        for effort in efforts:
            async for _ in mgr.session_turn("s1", "q", max_tokens=16, effort=effort):
                pass

    asyncio.run(drive())
    return calls


def test_session_turn_without_effort_splices_back_to_the_default_head(monkeypatch):
    """tekken resting at high: turn 0 asks 0 and installs "none"; the next
    turn carries no effort, so its gate renders at default_effort — and its
    head now follows (option (e)): a splice back to "high". Before
    2026-12-04 no actuator ran on that turn and "none" stuck."""
    b = _backend_with_family("tekken", default_effort=100)
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    calls = _drive_session(monkeypatch, b, inst, [0, None, None])
    assert calls == [
        ("install", 0, True, "none"),
        ("splice", None, True, "high"),
        ("splice", None, False, "high"),  # already the default: a no-op
    ]
    assert inst._reasoning_current == "high"


def test_session_turn_zero_without_effort_installs_nothing(monkeypatch):
    """At turn 0 acquire's fork already holds the default head: an effort-less
    first turn calls no actuator at all."""
    b = _backend_with_family("tekken", default_effort=100)
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    calls = _drive_session(monkeypatch, b, inst, [None, 0, None])
    assert calls == [
        ("splice", 0, True, "none"),
        ("splice", None, True, "high"),
    ]


def test_session_gemma_zero_then_none_thinks_on_the_default_head(monkeypatch):
    """The 08-21 shape (probe arm B: 0, then no effort) on gemma resting at
    100: turn 0 installs nothing ((b): the gate closes it on <|think|>), and
    the effort-less turn finds <|think|> under its open gate. Arm C (100, 0,
    none) likewise never leaves <|think|>."""
    b = _backend_with_family("gemma", default_effort=100)
    b._decode_mode = "pool"
    inst = _pinned_instance(b)
    calls = _drive_session(monkeypatch, b, inst, [0, None])
    assert calls == [
        ("install", 0, False, "<|think|>"),
        ("splice", None, False, "<|think|>"),
    ]
    inst = _pinned_instance(b)
    calls = _drive_session(monkeypatch, b, inst, [100, 0, None])
    assert [c[3] for c in calls] == ["<|think|>"] * 3


# ── short-window graft pins (2026-12-04, inference/head_graft.py) ──────
#
# A non-default head is assembled from the default head where the boot's
# conditions hold: the prefix copied, the changed tokens plus the window
# evaluated, the rest copied. Otherwise the full build, as before. The fake
# heads are 40 tokens with the level at position 5 (medium 1005, low 510,
# high 600); harmony at default 50 pins low (effort 10) and high (100).

_GL = 40
_G_STATIC = [1000 + i for i in range(_GL)]


def _g_head(pos, tok, length=_GL):
    head = [1000 + i for i in range(length)]
    head[pos] = tok
    return head


def _graft_instance(static=tuple(_G_STATIC)):
    """A pool instance holding ``static`` on SEQ_STATIC, whose eval writes the
    ledger as the real one does, and whose ctx records the ledger at every
    whole-seq copy OFF seq 0 (what a band pin captures)."""
    from tests.conftest import RecordingCtx, make_instance

    inst = make_instance(n_tokens=len(static), n_ctx=128)
    inst.input_ids[: len(static)] = list(static)
    inst._static_tokens = list(static)
    inst._static_len = len(static)
    inst._persona = "default"
    inst.at_pin = {}

    class _Ctx(RecordingCtx):
        def memory_seq_cp(self, src, dst, p0, p1):
            super().memory_seq_cp(src, dst, p0, p1)
            if src == 0 and (p0, p1) == (-1, -1):
                inst.at_pin[dst] = (
                    inst.n_tokens,
                    [int(t) for t in inst.input_ids[: inst.n_tokens]],
                )

    inst._ctx = _Ctx()

    def _eval(toks):
        toks = list(toks)
        inst.eval_calls.append(toks)
        inst.input_ids[inst.n_tokens : inst.n_tokens + len(toks)] = toks
        inst.n_tokens += len(toks)

    inst.eval = _eval
    return inst


def _graft_backend(
    monkeypatch,
    heads,
    *,
    family="harmony",
    default_effort=50,
    kv_unified=True,
    graft=True,
    window=16,
    hybrid=False,
):
    b = _backend_with_family(family, default_effort=default_effort)
    b.config.model.kv_unified = kv_unified
    b.config.model.reasoning_head_graft = graft
    b.config.model.reasoning_head_graft_window = window
    b._is_hybrid = hybrid
    b._reasoning_seq_base = lambda: 50
    monkeypatch.setattr(
        "preprocessing.builder.build_static_tokens",
        lambda config, effort=None, persona="default": list(heads[effort]),
    )
    return b


def _g_graft_ops(src, seq, p0=5, q=22, n=_GL):
    ops = [("rm", 0, 0, -1), ("cp", src, 0, 0, p0)]
    if q < n:
        ops.append(("cp", src, 0, q, n))
    return ops + [("rm", seq, 0, -1), ("cp", 0, seq, -1, -1)]


def _g_full_ops(seq):
    return [("rm", 0, 0, -1), ("rm", seq, 0, -1), ("cp", 0, seq, -1, -1)]


_G_RESTORE = [("rm", 0, 0, -1), ("cp", 1, 0, -1, -1)]


def _pin_lines(caplog):
    return [
        r.getMessage() for r in caplog.records if "reasoning heads by" in r.getMessage()
    ]


def test_pool_pins_reasoning_heads_by_graft(monkeypatch, caplog):
    import logging

    low, high = _g_head(5, 510), _g_head(5, 600)
    b = _graft_backend(monkeypatch, {10: low, 100: high})
    inst = _graft_instance()
    with caplog.at_level(logging.INFO):
        b._pin_reasoning_heads(inst)
    assert inst._ctx.ops == _g_graft_ops(1, 50) + _g_graft_ops(1, 51) + _G_RESTORE
    assert inst.eval_calls == [low[5:22], high[5:22]]  # the level + 16
    # each pin captured the ledger a full build leaves
    assert inst.at_pin == {50: (_GL, low), 51: (_GL, high)}
    assert inst._reasoning_seqs == {"medium": 1, "low": 50, "high": 51}
    assert inst._reasoning_head_tokens["high"] == high
    assert inst._reasoning_head_len == {"medium": _GL, "low": _GL, "high": _GL}
    # seq 0 is back on the pristine static
    assert inst.n_tokens == _GL and list(inst.input_ids[:_GL]) == _G_STATIC
    (line,) = _pin_lines(caplog)
    assert line.startswith(
        "🧠 pinned 2 reasoning heads by graft (window 16): effort@10 17/40 tok "
        "recomputed, effort@100 17/40 tok recomputed | 46 head cells shared with "
        "the default head | band base seq 50 | "
    ), line


def test_pool_graft_leaves_what_a_full_build_leaves(monkeypatch):
    heads = {10: _g_head(5, 510), 100: _g_head(5, 600)}
    out = {}
    for graft in (True, False):
        b = _graft_backend(monkeypatch, heads, graft=graft)
        inst = _graft_instance()
        b._pin_reasoning_heads(inst)
        out[graft] = (
            inst.at_pin,
            inst._reasoning_seqs,
            inst._reasoning_head_tokens,
            inst._reasoning_head_len,
            inst.n_tokens,
            list(inst.input_ids[:_GL]),
        )
    assert out[True] == out[False]


@pytest.mark.parametrize(
    "kw,why",
    [
        ({"hybrid": True}, "hybrid/recurrent model"),
        ({"graft": False}, "model.reasoning_head_graft is false"),
        ({"kv_unified": False}, "kv_unified is false"),
    ],
)
def test_pool_graft_falls_back_to_the_full_build(monkeypatch, caplog, kw, why):
    import logging

    low, high = _g_head(5, 510), _g_head(5, 600)
    b = _graft_backend(monkeypatch, {10: low, 100: high}, **kw)
    inst = _graft_instance()
    with caplog.at_level(logging.INFO):
        b._pin_reasoning_heads(inst)
    assert inst._ctx.ops == _g_full_ops(50) + _g_full_ops(51) + _G_RESTORE
    assert inst.eval_calls == [low, high]
    assert inst.at_pin == {50: (_GL, low), 51: (_GL, high)}
    (line,) = _pin_lines(caplog)
    assert line.startswith(f"🧠 pinned 2 reasoning heads by full ({why}"), line
    assert "effort@10 40 tok, effort@100 40 tok" in line
    assert "graft (" not in line


@pytest.mark.parametrize(
    "params",
    [
        SimpleNamespace(options={"kv_unified": False}),  # ouro compat
        SimpleNamespace(kv_unified=False),  # the fork's ctypes struct
    ],
)
def test_pool_graft_refused_when_the_context_reports_split_kv(monkeypatch, params):
    """The config says kv_unified, the context says otherwise: a partial
    cross-stream seq_cp would abort llama.cpp, so the full build."""
    low, high = _g_head(5, 510), _g_head(5, 600)
    b = _graft_backend(monkeypatch, {10: low, 100: high})
    inst = _graft_instance()
    inst.context_params = params
    assert (
        b._reasoning_graft_refusal(inst) == "the context was built without kv_unified"
    )
    b._pin_reasoning_heads(inst)
    assert inst.eval_calls == [low, high]
    inst.context_params = SimpleNamespace(options={"kv_unified": True})
    assert b._reasoning_graft_refusal(inst) is None


def test_pool_graft_falls_back_per_head_on_unequal_lengths(monkeypatch, caplog):
    import logging

    low, high = _g_head(5, 510), _g_head(5, 600, length=_GL + 1)
    b = _graft_backend(monkeypatch, {10: low, 100: high})
    inst = _graft_instance()
    with caplog.at_level(logging.INFO):
        b._pin_reasoning_heads(inst)
    assert inst._ctx.ops == _g_graft_ops(1, 50) + _g_full_ops(51) + _G_RESTORE
    assert inst.eval_calls == [low[5:22], high]
    assert inst._reasoning_head_len["high"] == _GL + 1
    (line,) = _pin_lines(caplog)
    assert (
        "by graft (window 16): effort@10 17/40 tok recomputed | full (head length "
        "41 != default 40): effort@100 41 tok | 23 head cells shared" in line
    ), line


def test_pool_graft_window_clamped_at_the_head_end(monkeypatch):
    """A family whose level ENDS the head (tekken's post_system): the window
    reaches the end, so the tail is recomputed exactly and only the prefix is
    shared. tekken at 10 pins only high (100)."""
    high = _g_head(37, 7)
    b = _graft_backend(monkeypatch, {100: high}, family="tekken", default_effort=10)
    inst = _graft_instance()
    b._pin_reasoning_heads(inst)
    assert inst._ctx.ops == _g_graft_ops(1, 50, p0=37, q=_GL) + _G_RESTORE
    assert inst.eval_calls == [high[37:]]
    assert inst.at_pin == {50: (_GL, high)}


def test_pool_graft_window_follows_the_config(monkeypatch):
    low, high = _g_head(5, 510), _g_head(5, 600)
    b = _graft_backend(monkeypatch, {10: low, 100: high}, window=1)
    inst = _graft_instance()
    b._pin_reasoning_heads(inst)
    assert inst.eval_calls == [low[5:7], high[5:7]]  # the level + 1
    assert inst.at_pin == {50: (_GL, low), 51: (_GL, high)}
    # an unvalidated config's window below 1 still never plans the one-token graft
    b.config.model.reasoning_head_graft_window = 0
    assert b._reasoning_graft_window() == 1


def test_pool_pin_line_logs_once_per_method(monkeypatch, caplog):
    """N pool slots and every refresh repeat the same pins: INFO once, then
    DEBUG; a change of method is news again."""
    import logging

    heads = {10: _g_head(5, 510), 100: _g_head(5, 600)}
    b = _graft_backend(monkeypatch, heads)
    with caplog.at_level(logging.DEBUG):
        b._pin_reasoning_heads(_graft_instance())
        b._pin_reasoning_heads(_graft_instance())
        b.config.model.reasoning_head_graft = False
        b._pin_reasoning_heads(_graft_instance())
    levels = [
        r.levelno for r in caplog.records if "reasoning heads by" in r.getMessage()
    ]
    assert levels == [logging.INFO, logging.DEBUG, logging.INFO]


def _graft_batched(monkeypatch, heads, **kw):
    from inference.batched_engine import plan_seq_map

    b = _graft_backend(monkeypatch, heads, **kw)
    b._decode_mode = "batched"
    b.config.model.vision_batched = False
    # 4 seats; default persona head on seq 4; low on 5, high on 6
    b._batched_map = plan_seq_map(4, [], list(b._reasoning_pins))
    monkeypatch.setattr(
        "preprocessing.static_tokens.get_static_tokens",
        lambda persona, config=None, raw=False: list(_G_STATIC),
    )
    primary = _graft_instance(static=())
    b._primary_instance = primary
    return b, primary


_G_PERSONA_OPS = [("rm", 0, 0, -1), ("rm", 4, 0, -1), ("cp", 0, 4, -1, -1)]


def test_batched_pins_reasoning_heads_by_graft(monkeypatch, caplog):
    import logging

    low, high = _g_head(5, 510), _g_head(5, 600)
    b, primary = _graft_batched(monkeypatch, {10: low, 100: high})
    with caplog.at_level(logging.INFO):
        heads, reasoning = b._pin_batched_heads()
    assert primary._ctx.ops == (
        _G_PERSONA_OPS
        + _g_graft_ops(4, 5)  # grafted from the default persona head's seq
        + _g_graft_ops(4, 6)
        + [("rm", 0, 0, -1)]
    )
    assert primary.eval_calls == [_G_STATIC, low[5:22], high[5:22]]
    assert primary.at_pin == {4: (_GL, _G_STATIC), 5: (_GL, low), 6: (_GL, high)}
    assert {k: (h.seq, h.tokens) for k, h in reasoning.items()} == {
        "low": (5, low),
        "high": (6, high),
    }
    assert heads["default"].seq == 4
    (line,) = _pin_lines(caplog)
    assert line.startswith(
        "🧠 pinned 2 reasoning heads by graft (window 16): effort@10 17/40 tok "
        "recomputed, effort@100 17/40 tok recomputed | 46 head cells shared with "
        "the default head | batched band | "
    ), line


@pytest.mark.parametrize(
    "kw,lengths,why",
    [
        ({"hybrid": True}, (_GL, _GL), "hybrid/recurrent model"),
        ({"graft": False}, (_GL, _GL), "model.reasoning_head_graft is false"),
        ({"kv_unified": False}, (_GL, _GL), "kv_unified is false"),
        ({}, (_GL + 1, _GL + 2), "head length 41 != default 40"),
    ],
)
def test_batched_graft_falls_back_to_the_full_build(
    monkeypatch, caplog, kw, lengths, why
):
    import logging

    low, high = _g_head(5, 510, lengths[0]), _g_head(5, 600, lengths[1])
    b, primary = _graft_batched(monkeypatch, {10: low, 100: high}, **kw)
    with caplog.at_level(logging.INFO):
        _heads, reasoning = b._pin_batched_heads()
    assert primary._ctx.ops == (
        _G_PERSONA_OPS + _g_full_ops(5) + _g_full_ops(6) + [("rm", 0, 0, -1)]
    )
    assert primary.eval_calls == [_G_STATIC, low, high]
    assert primary.at_pin[5] == (len(low), low)
    assert reasoning["high"].tokens == high
    (line,) = _pin_lines(caplog)
    assert f"full ({why}" in line, line
    assert "graft (" not in line
