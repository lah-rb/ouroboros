"""The vision pool: N private single-seq contexts, one owner at a time.

TWO THINGS ARE UNDER TEST, and the first is a correctness fix rather than a
feature. Before the pool, every vision request shared ONE instance with no
mutual exclusion — ``generation_guard`` is a counting guard that deliberately
lets generations run together, so two concurrent vision calls landed on the
same Llama object and raced on the mtmd handler's token ledger
(``n_tokens`` / ``input_ids``) and its KV. It never fired because every
caller so far is sequential. A checkout queue closes that at width 1 and
makes width > 1 genuinely parallel.

Model-free: instances are sentinels, so this runs with no weights and no
Metal.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference.backends.llama_cpp_backend import LlamaCppBackend  # noqa: E402
from conftest import schema_config  # noqa: E402


class FakeVision:
    """A stand-in vision context. Identity is what the tests track; its
    context records the clears and its ledger is the one a request leaves."""

    def __init__(self, idx: int):
        self.idx = idx
        self.closed = False
        self.clears: list = []
        self._ctx = SimpleNamespace(memory_clear=self.clears.append)
        self.n_tokens = 0
        self._last_eval_output_start = self._last_eval_output_count = 0
        # what the backend's _create_vision_instance sets on every context
        self._needs_context_refresh = False


def make_backend(
    pool_size=None, mmproj="/proj.gguf", vision_n_ctx=8192, split_mode="layer"
):
    """``pool_size`` None leaves model.vision_pool_size at the schema's default."""
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(
            cpu_threads=1,
            max_concurrent_requests=1,
        ),
        app=SimpleNamespace(backend_timeout=0.5),
        model=SimpleNamespace(
            family="",
            name="fake",
            mmproj_path=mmproj,
            vision_n_ctx=vision_n_ctx,
            split_mode=split_mode,
            **({} if pool_size is None else {"vision_pool_size": pool_size}),
        ),
    )
    backend = LlamaCppBackend(schema_config(config))
    backend._primary_instance = object()
    made = []

    def _create(primary):
        inst = FakeVision(len(made))
        made.append(inst)
        return inst

    backend._create_vision_instance = _create
    backend._close_shared_context = lambda inst: setattr(inst, "closed", True)
    # The pool builds under generation_guard, which waits on the readiness
    # gate a real initialize() sets. A stub never runs initialize, so without
    # this every build times out on the readiness wait rather than testing
    # anything about the pool.
    backend._ready_event.set()
    backend.made = made
    return backend


# ── construction ──────────────────────────────────────────────────────


def test_pool_defaults_to_one_context():
    b = make_backend()  # the schema's vision_pool_size
    asyncio.run(b._build_vision_pool())
    assert len(b.made) == 1
    assert b._vision_instances == b.made


def test_pool_builds_requested_width():
    b = make_backend(pool_size=4)
    asyncio.run(b._build_vision_pool())
    assert len(b.made) == 4
    assert b._vision_pool.qsize() == 4


def test_pool_is_lazy_until_first_use():
    b = make_backend(pool_size=4)
    assert b._vision_pool is None
    assert b.made == []


def test_pool_build_is_idempotent():
    b = make_backend(pool_size=2)

    async def go():
        await b._build_vision_pool()
        await b._build_vision_pool()

    asyncio.run(go())
    assert len(b.made) == 2


def test_missing_mmproj_raises():
    b = make_backend(pool_size=1, mmproj=None)
    with pytest.raises(RuntimeError, match="vision is not configured"):
        asyncio.run(b._build_vision_pool())


def test_zero_or_negative_width_is_refused_at_load():
    """A misconfigured 0 must not build an empty pool — checkout would hang
    forever on an empty queue with no error anywhere. The schema refuses it
    (vision_pool_size >= 1), so the pool builds the width it is given."""
    from pydantic import ValidationError

    from core.config import ModelConfig

    base = dict(name="m", family="chatml", path="/m.gguf", n_ctx=8, n_gpu_layers=0)
    for bad in (0, -3, None):
        with pytest.raises(ValidationError, match="vision_pool_size"):
            ModelConfig(**base, seed=0, verbose=False, vision_pool_size=bad)


@pytest.mark.parametrize("split_mode", ["none", "layer", "tensor"])
def test_every_split_mode_builds_its_private_contexts_on_the_primarys_weights(
    split_mode,
):
    """A private vision context is a second llama context on the primary's
    weights (``primary.sibling``, n_seq_max 1, vision_n_ctx cells). Under
    split_mode tensor the backend refused to build one from 2026-09-29, when
    llama.cpp's tensor-parallel backend aborted on a second context, so a
    tensor-split model had no private vision path. On bundle fork-b11372 a
    second context builds under tensor split, and qwen3.8-27b-cuda-translate
    answered vision through the private path (2026-12-13,
    ~/tmp/editing_pass/gpu/k/tensor/); the refusal went, and every split mode
    builds its contexts the same way."""
    b = make_backend(pool_size=2, vision_n_ctx=4096, split_mode=split_mode)
    del b._create_vision_instance  # the backend's own, not the builder's stand-in
    asked = []

    class _Primary:
        def sibling(self, *, n_ctx, n_seq_max):
            asked.append((n_ctx, n_seq_max))
            return SimpleNamespace(n=len(asked))

    b._primary_instance = _Primary()
    asyncio.run(b._build_vision_pool())
    assert asked == [(4096, 1), (4096, 1)]
    assert [inst.n for inst in b._vision_instances] == [1, 2]
    assert all(inst._n_ctx_seq == 4096 for inst in b._vision_instances)
    assert not any(inst._needs_context_refresh for inst in b._vision_instances)
    assert b._vision_pool.qsize() == 2


def test_a_private_context_is_never_a_seat():
    """THE invariant that protects the text path's KV bands: a private vision
    context in the seat list or the seat queue could be handed to a text
    request whose seq 0 is a live fork target, and the vision request's clear
    would wipe the pinned heads, the flow band and the snapshot band while
    the text path kept serving. Building the pool leaves both untouched (the
    contexts' single sequence: the split-mode test above)."""
    b = make_backend(pool_size=2)
    seats = [SimpleNamespace(seq=0), SimpleNamespace(seq=1)]
    b._engine_seats = list(seats)
    b._pool_queue = asyncio.Queue()
    for seat in seats:
        b._pool_queue.put_nowait(seat)
    asyncio.run(b._build_vision_pool())
    assert b._engine_seats == seats
    assert [b._pool_queue.get_nowait() for _ in range(2)] == seats
    assert b._pool_queue.empty()


# ── exclusion (the bug this closes) ───────────────────────────────────


def test_checkout_is_exclusive_at_width_one():
    b = make_backend(pool_size=1)
    order = []

    async def worker(tag):
        async with b.acquire_vision_instance() as inst:
            order.append(("in", tag, inst.idx))
            await asyncio.sleep(0.02)
            order.append(("out", tag, inst.idx))

    async def go():
        await asyncio.gather(worker("a"), worker("b"))

    asyncio.run(go())
    # Strict alternation: no second "in" before the first "out".
    assert [o[0] for o in order] == ["in", "out", "in", "out"]


def test_two_owners_never_share_a_context_at_width_two():
    b = make_backend(pool_size=2)
    held: list = []
    seen_together = []

    async def worker(tag):
        async with b.acquire_vision_instance() as inst:
            held.append(inst.idx)
            seen_together.append(sorted(held))
            await asyncio.sleep(0.02)
            held.remove(inst.idx)

    async def go():
        await asyncio.gather(*(worker(i) for i in range(2)))

    asyncio.run(go())
    # Both ran concurrently...
    assert [0, 1] in seen_together
    # ...and each on a DIFFERENT context.
    assert all(len(set(s)) == len(s) for s in seen_together)


def test_width_two_admits_exactly_two_at_once():
    b = make_backend(pool_size=2)
    concurrent = []

    async def worker(_):
        async with b.acquire_vision_instance():
            concurrent.append(1)
            peak = sum(concurrent)
            await asyncio.sleep(0.02)
            concurrent.pop()
            return peak

    async def go():
        return await asyncio.gather(*(worker(i) for i in range(5)))

    peaks = asyncio.run(go())
    assert max(peaks) == 2, f"pool width not enforced: peaks={peaks}"


def test_instance_returns_to_the_pool_on_exception():
    """A request that raises must not shrink the pool — repeated failures
    would otherwise starve vision into a silent deadlock."""
    b = make_backend(pool_size=1)

    async def go():
        for _ in range(3):
            with pytest.raises(ValueError):
                async with b.acquire_vision_instance():
                    raise ValueError("boom")
        # Still checkoutable afterwards.
        async with b.acquire_vision_instance() as inst:
            return inst

    inst = asyncio.run(go())
    assert inst is b.made[0]
    assert b._vision_pool.qsize() == 1


def test_every_release_clears_the_context_for_the_next_owner():
    """2026-08-23, qwen3.8-27b: request 1 answered and every later one died
    (`find_slot: non-consecutive token position`) for the life of the process:
    a deepstack projector's positions drifted across the carried-over ledger
    and KV. Each release rewinds the ledger and clears the cells, even when
    the request raised."""
    b = make_backend(pool_size=1)

    async def go():
        async with b.acquire_vision_instance() as inst:
            inst.n_tokens, inst._last_eval_output_count = 900, 1
        with pytest.raises(ValueError):
            async with b.acquire_vision_instance() as inst:
                inst.n_tokens = 40
                raise ValueError("the request failed")
        return inst

    inst = asyncio.run(go())
    assert inst.clears == [True, True]
    assert (inst.n_tokens, inst._last_eval_output_count) == (0, 0)


# ── a context whose decode failed is replaced before it serves again ─


def _fail_decode(b, inst):
    from ouro_llama.core import DecodeError

    b._mark_decode_failure(inst, DecodeError("llama_decode failed", -3))


def test_a_context_whose_decode_failed_is_replaced_before_it_serves_again():
    """The Metal error latch: a context whose decode failed with -3 fails
    every later decode until it is rebuilt. The engine rebuilds its context
    before it serves again; until 2026-12-14 a private vision context went
    back to its pool marked, the mark had no reader, and the next request
    drew the latched context. It is closed and replaced at its next checkout,
    the replacement is the one shutdown closes, and a context that did not
    fail is served as it is."""
    b = make_backend(pool_size=2)

    async def go():
        async with b.acquire_vision_instance() as first:
            _fail_decode(b, first)
        served = []
        for _ in range(2):
            async with b.acquire_vision_instance() as inst:
                served.append(inst)
        return first, served

    first, served = asyncio.run(go())
    healthy, fresh = b.made[1], b.made[2]
    assert first is b.made[0] and first.closed
    assert served == [healthy, fresh] and not healthy.closed
    assert not fresh._needs_context_refresh and not fresh.closed
    assert b._vision_instances == [fresh, healthy]
    assert b._h_vision_context_refreshes == 1


def test_a_replacement_that_fails_to_build_keeps_the_pools_place():
    """The build error is the request's; the closed context goes back still
    marked, so the next request tries the replacement again and the pool
    never shrinks into a silent deadlock."""
    b = make_backend(pool_size=1)
    build = b._create_vision_instance

    def no_memory(primary):
        raise RuntimeError("failed to create a vision context")

    async def go():
        async with b.acquire_vision_instance() as inst:
            _fail_decode(b, inst)
        b._create_vision_instance = no_memory
        with pytest.raises(RuntimeError, match="vision context"):
            async with b.acquire_vision_instance():
                raise AssertionError("served on a context that failed")
        b._create_vision_instance = build
        async with b.acquire_vision_instance() as inst:
            return inst

    inst = asyncio.run(go())
    assert inst is b.made[1] and b.made[0].closed
    assert b._vision_pool.qsize() == 1 and b._vision_instances == [inst]


# ── teardown ──────────────────────────────────────────────────────────


def test_shutdown_closes_every_projector_before_the_model():
    """Each projector context binds the model and holds the projector's
    weights on its device: the model's encoder pool (shared by the private
    contexts and batched vision) and the head-image projector. shutdown()
    closes them all, before the vision contexts and the primary (the model)
    go; a resident secondary's unload left them to garbage collection after
    the model."""
    from inference.vision_batched import MtmdEncoder, MtmdEncoderPool

    closed = []

    def _projector(name):
        enc = MtmdEncoder("/proj.gguf")
        enc._ctx = SimpleNamespace(close=lambda: closed.append(name))
        return enc

    b = make_backend()
    del b._close_shared_context  # the real teardown of a vision context
    pool = MtmdEncoderPool("/proj.gguf", size=2)
    for i, enc in enumerate(pool._encoders):
        enc._ctx = SimpleNamespace(close=lambda i=i: closed.append(f"pool {i}"))
    b._vision_encoder_pool = pool
    b._head_encoder = _projector("head")

    def _closing(name):
        return SimpleNamespace(close=lambda: closed.append(name))

    # Every private context, not just the first: one left behind is GPU
    # memory with no handle, and the governor then admits against it.
    b._vision_instances = [
        SimpleNamespace(
            _sampling_ctx=_closing(f"vision {i} sampler"),
            _ctx=_closing(f"vision {i} context"),
            _batch=_closing(f"vision {i} batch"),
        )
        for i in range(2)
    ]
    b._primary_instance = _closing("primary")

    asyncio.run(b.shutdown())

    assert closed == [
        "pool 0",
        "pool 1",
        "head",
        *(
            f"vision {i} {part}"
            for i in range(2)
            for part in ("sampler", "context", "batch")
        ),
        "primary",
    ]
    assert b._vision_encoder_pool is None and b._head_encoder is None
    assert b._vision_instances == [] and b._vision_pool is None
