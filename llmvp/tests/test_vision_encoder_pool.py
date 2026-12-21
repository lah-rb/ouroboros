"""One pool of projector copies per loaded model (backend ``vision_encoders``,
model.vision_encoders): a batched vision request leases a copy for its
tokenize + encode + install and gives it back, and no copy serves two requests
at once. (Until 2026-12-21 the private vision contexts leased from the same
pool; each had loaded a projector copy of its own before that.)
"""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

import pytest

from conftest import schema_config
from inference.backends.llama_cpp_backend import LlamaCppBackend


class _Mtmd:
    """ouro_llama's Mtmd, recording each load (one projector copy)."""

    loads: list = []

    def __init__(self, path, model, options):
        _Mtmd.loads.append((path, model, dict(options)))
        self.marker = "<__media__>"

    def close(self):
        pass


@pytest.fixture
def mtmd(monkeypatch):
    import inference.llama_compat as lc

    _Mtmd.loads = []
    monkeypatch.setattr(lc, "mtmd_class", lambda: _Mtmd)
    return _Mtmd


def _backend(*, encoders=1, batched=True):
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
        app=SimpleNamespace(backend_timeout=0.5),
        model=SimpleNamespace(
            family="",
            name="paddle",
            mmproj_path="/proj.gguf",
            vision_encoders=encoders,
            vision_batched=batched,
        ),
    )
    b = LlamaCppBackend(schema_config(config))
    model = object()
    b._primary_instance = SimpleNamespace(_model=model)
    b._ready_event.set()  # generation_guard waits on it
    return b, model


@pytest.mark.asyncio
@pytest.mark.parametrize("encoders", [1, 2])
async def test_the_pool_loads_its_copies_once(mtmd, encoders):
    b, model = _backend(encoders=encoders)
    pool = await b.vision_encoders()
    assert await b.vision_encoders() is pool  # one pool per model
    assert [(p, m) for p, m, _ in mtmd.loads] == [("/proj.gguf", model)] * encoders


def _placed(b, ouro_test_binding, *, gpu=True):
    """The projector placement a config sets: CUDA1 (or the CPU), a token cap
    of 777; the test binding's bundle can place an mtmd projector."""
    ouro_test_binding.bundle.has = lambda cap: cap == "mtmd_device"
    mcfg = b.config.model
    mcfg.vision_projector_device = "CUDA1"
    mcfg.vision_projector_gpu = gpu
    mcfg.vision_image_max_tokens = 777
    return {
        "use_gpu": gpu,
        **({"device": "CUDA1"} if gpu else {}),
        "print_timings": False,
        "n_threads": 4,
        "warmup": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("gpu", [True, False], ids=["cuda1", "cpu"])
async def test_every_copy_loads_where_the_config_places_it(
    mtmd, ouro_test_binding, gpu
):
    """The governor charges the projector to vision_projector_device
    (resident_models.projector_device); a pool that dropped the option put
    every copy on device 0, the live OOM test_resident_models records."""
    b, model = _backend(encoders=2)
    want = {**_placed(b, ouro_test_binding, gpu=gpu), "image_max_tokens": 777}
    await b.vision_encoders()
    assert mtmd.loads == [("/proj.gguf", model, want)] * 2


def test_the_head_image_projector_is_made_once_with_the_knowledge_cap(
    mtmd, ouro_test_binding
):
    """Head images are encoded at the knowledge section's own token cap, on
    the configured device; a re-pin (rebuild, refresh) reuses the projector."""
    b, model = _backend()
    want = {**_placed(b, ouro_test_binding), "image_max_tokens": 333}
    b.config.knowledge = SimpleNamespace(image_max_tokens=333)
    enc = b._head_image_encoder()
    assert b._head_image_encoder() is enc
    enc.ensure(model)
    assert mtmd.loads == [("/proj.gguf", model, want)]


@pytest.mark.asyncio
async def test_vision_encoders_refuses_a_model_without_a_projector(mtmd):
    b, _ = _backend()
    b.config.model.mmproj_path = None
    with pytest.raises(RuntimeError, match="vision is not configured"):
        await b.vision_encoders()
    assert mtmd.loads == []


# ── two requests never use one copy at once ───────────────────────────


def _watch_copies(monkeypatch, meet: int = 1):
    """Wrap MtmdEncoder.split_prompt (the first thing a lease does with its
    copy) to record, per copy, how many requests are inside it at once.
    ``meet`` > 1: that many requests wait for each other inside, so the
    overlap does not depend on two threads landing in one sleep."""
    import inference.vision_batched as vb

    inner = vb.MtmdEncoder.split_prompt
    lock = threading.Lock()
    busy: dict = {}
    seen = {"peak": 0, "copies": set(), "overlap": 0}
    barrier = threading.Barrier(meet) if meet > 1 else None

    def _split(self, *a):
        with lock:
            busy[id(self)] = busy.get(id(self), 0) + 1
            seen["peak"] = max(seen["peak"], busy[id(self)])
            seen["copies"].add(id(self))
            seen["overlap"] = max(seen["overlap"], sum(busy.values()))
        if barrier is not None:
            barrier.wait(5)
        else:
            time.sleep(0.05)
        with lock:
            busy[id(self)] -= 1
        return inner(self, *a)

    monkeypatch.setattr(vb.MtmdEncoder, "split_prompt", _split)
    return seen


def _loaded_pool(size: int):
    """The model's pool of projector copies (MtmdEncoderPool), each copy
    already loaded."""
    from inference.vision_batched import MtmdEncoderPool

    pool = MtmdEncoderPool("mmproj.gguf", size=size)
    for enc in pool._encoders:
        enc._ctx, enc._marker = "MTMD", "<__media__>"
    return pool


@pytest.mark.asyncio
@pytest.mark.parametrize("encoders", [1, 2])
async def test_two_batched_requests_never_lease_one_copy_at_once(monkeypatch, encoders):
    """Through the request path: the lease covers the split, so with one copy
    the two requests take it in turn, and with two each takes its own at
    once. (Until 2026-12-21 the same held for a private and a batched request
    sharing the copy.)"""
    import inference.vision_batched as vb
    from conftest import batched_vision_rig
    from core import inference as ci

    async def _generate(**kw):
        kw["instance"]._last_completion_tokens = [1]
        return "ok"

    monkeypatch.setattr(
        vb.MtmdEncoder,
        "split_prompt",
        lambda self, *a: SimpleNamespace(text2=[1, 2], free=lambda: None),
    )
    r = batched_vision_rig(monkeypatch, _generate, pool=_loaded_pool(encoders))
    seen = _watch_copies(monkeypatch, meet=encoders)
    outs = await asyncio.gather(
        *(
            ci._run_vision_batched(r.backend, r.mcfg, r.msgs, None, [], 100, 0.0)
            for _ in range(2)
        )
    )
    assert all(o.handler == "batched-engine" for o in outs)
    assert seen["peak"] == 1  # one request per copy
    assert len(seen["copies"]) == encoders
    assert seen["overlap"] == encoders  # two copies serve two at once


# ── teardown ──────────────────────────────────────────────────────────


def test_shutdown_closes_every_projector_before_the_model():
    """Each projector context binds the model and holds the projector's
    weights on its device: the model's encoder pool and the head-image
    projector. shutdown() closes them all before the primary (the model)
    goes; a resident secondary's unload left them to garbage collection
    after the model. (Moved from test_vision_pool.py when the private vision
    contexts it also closed went, 2026-12-21.)"""
    from inference.vision_batched import MtmdEncoder, MtmdEncoderPool

    closed = []

    def _projector(name):
        enc = MtmdEncoder("/proj.gguf")
        enc._ctx = SimpleNamespace(close=lambda: closed.append(name))
        return enc

    b, _ = _backend()
    pool = MtmdEncoderPool("/proj.gguf", size=2)
    for i, enc in enumerate(pool._encoders):
        enc._ctx = SimpleNamespace(close=lambda i=i: closed.append(f"pool {i}"))
    b._vision_encoder_pool = pool
    b._head_encoder = _projector("head")
    b._primary_instance = SimpleNamespace(close=lambda: closed.append("primary"))

    asyncio.run(b.shutdown())

    assert closed == ["pool 0", "pool 1", "head", "primary"]
    assert b._vision_encoder_pool is None and b._head_encoder is None
