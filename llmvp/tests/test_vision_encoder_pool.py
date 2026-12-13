"""One pool of projector copies per loaded model (backend ``vision_encoders``,
model.vision_encoders), shared by the private vision contexts and batched
vision: a context costs KV only, a request leases a copy for its tokenize +
encode + install and gives it back, and no copy serves two requests at once.
Each private context loaded a projector copy of its own before, beside the
batched path's pool.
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


def _backend(*, pool=2, encoders=1, batched=True):
    config = SimpleNamespace(
        cache_strategy="batched",
        resources=SimpleNamespace(cpu_threads=1, max_concurrent_requests=1),
        app=SimpleNamespace(backend_timeout=0.5),
        model=SimpleNamespace(
            family="",
            name="paddle",
            mmproj_path="/proj.gguf",
            vision_pool_size=pool,
            vision_encoders=encoders,
            vision_batched=batched,
            vision_n_ctx=64,
        ),
    )
    b = LlamaCppBackend(schema_config(config))
    model = object()
    b._primary_instance = SimpleNamespace(
        _model=model,
        sibling=lambda n_ctx, n_seq_max: SimpleNamespace(_model=model),
    )
    b._ready_event.set()  # generation_guard waits on it
    return b, model


@pytest.mark.asyncio
async def test_the_private_contexts_load_no_projector_and_the_pool_loads_once(mtmd):
    b, model = _backend(pool=2, encoders=1)
    await b._build_vision_pool()
    assert len(b._vision_instances) == 2
    assert mtmd.loads == []  # a private context is KV only
    pool = await b.vision_encoders()
    assert await b.vision_encoders() is pool  # one pool per model
    assert [(p, m) for p, m, _ in mtmd.loads] == [("/proj.gguf", model)]


@pytest.mark.asyncio
async def test_a_copy_is_loaded_as_each_private_context_loaded_its_own(mtmd):
    """Same projector, model and mtmd options as the private context's own
    copy (MtmdEncoder(mmproj, projector_device, use_gpu, image_max_tokens),
    n_threads 4), so an encode on it is the same computation."""
    from inference.vision_batched import MtmdEncoder

    b, model = _backend(pool=1, encoders=1)
    mcfg = b.config.model
    await b.vision_encoders()
    (pooled,) = mtmd.loads
    MtmdEncoder(
        str(mcfg.mmproj_path),
        projector_device=mcfg.vision_projector_device,
        use_gpu=bool(mcfg.vision_projector_gpu),
        image_max_tokens=mcfg.vision_image_max_tokens,
    ).ensure(model)
    assert mtmd.loads[1] == pooled


@pytest.mark.asyncio
async def test_vision_encoders_refuses_a_model_without_a_projector(mtmd):
    b, _ = _backend()
    b.config.model.mmproj_path = None
    with pytest.raises(RuntimeError, match="vision is not configured"):
        await b.vision_encoders()
    assert mtmd.loads == []


# ── two requests never use one copy at once ───────────────────────────


def _watch_copies(monkeypatch):
    """Wrap MtmdEncoder.split_prompt (the first thing a lease does with its
    copy) to record, per copy, how many requests are inside it at once."""
    import inference.vision_batched as vb

    inner = vb.MtmdEncoder.split_prompt
    lock = threading.Lock()
    busy: dict = {}
    seen = {"peak": 0, "copies": set(), "overlap": 0}

    def _split(self, *a):
        with lock:
            busy[id(self)] = busy.get(id(self), 0) + 1
            seen["peak"] = max(seen["peak"], busy[id(self)])
            seen["copies"].add(id(self))
            seen["overlap"] = max(seen["overlap"], sum(busy.values()))
        time.sleep(0.2)
        with lock:
            busy[id(self)] -= 1
        return inner(self, *a)

    monkeypatch.setattr(vb.MtmdEncoder, "split_prompt", _split)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("encoders", [1, 2])
async def test_two_private_requests_never_lease_one_copy_at_once(monkeypatch, encoders):
    from test_vision_private_path import _rig

    r = _rig(monkeypatch, encoders=encoders, contexts=2)
    seen = _watch_copies(monkeypatch)
    outs = await asyncio.gather(
        *(
            r.ci._run_vision_private(r.backend, r.mcfg, r.msgs, None, [], 400, 0.0)
            for _ in range(2)
        )
    )
    assert all(o is not None for o in outs)
    assert seen["peak"] == 1  # one request per copy
    assert len(seen["copies"]) == encoders
    assert seen["overlap"] == encoders  # two copies serve two at once


@pytest.mark.asyncio
async def test_a_private_and_a_batched_request_share_the_one_copy_in_turn(
    monkeypatch,
):
    from test_vision_batched_install import _vision_rig
    from test_vision_private_path import _rig

    r = _rig(monkeypatch, encoders=1, contexts=1)

    async def _generate(**kw):
        kw["instance"]._last_completion_tokens = [1]
        return "ok"

    rb = _vision_rig(monkeypatch, _generate, pool=r.pool)
    seen = _watch_copies(monkeypatch)
    private, batched = await asyncio.gather(
        r.ci._run_vision_private(r.backend, r.mcfg, r.msgs, None, [], 400, 0.0),
        r.ci._run_vision_batched(rb.backend, rb.mcfg, rb.msgs, None, [], 100, 0.0),
    )
    assert private is not None and batched is not None
    assert batched.handler == "batched-engine"
    assert seen["peak"] == 1 and seen["overlap"] == 1
    assert len(seen["copies"]) == 1
