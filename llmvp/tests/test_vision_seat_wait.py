"""A vision request that finds every seat busy is answered by the private path.

Run v50g, 2026-10-01: all 8 of muse's seats held curate/translate turns. A batched
vision request waits once for a seat (backend_timeout, inside acquire_instance), then
falls back to the private path's vision context. Muse runs tensor split, and from
2026-09-29 the backend refused a second llama context under tensor split (llama.cpp's
tensor-parallel backend aborted on one then), so every fallback failed with "cannot
build a vision context" and the run lost ~85 % of its figure readings. Until
2026-12-13 a seat wait of up to 900 s under tensor split stood in for the missing
fallback. On bundle fork-b11372 a second context builds under tensor split
(~/tmp/editing_pass/gpu/k/tensor/), the refusal went, and the one wait then the
fallback holds for every split mode.

The request runs end to end over the real backend's private-path machinery (the
vision pool's build, the backend's own ``_create_vision_instance`` on the primary's
weights, the encoder pool), with fakes only where a model or a GPU would be: the
primary's sibling context, the projector, the seats and the generation.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import schema_config  # noqa: E402
from core.config import GenerationConfig, ModelConfig
from core.errors import SeatBusy

BUSY = SeatBusy(
    "All inference instances are busy [vision] — try again later (active=8, limit=8)"
)


class _Ctx:
    def memory_seq_rm(self, seq, p0, p1):
        return True

    def memory_clear(self, data):
        return True


class _VisionContext:
    """The second llama context ``primary.sibling`` builds for the private path."""

    def __init__(self):
        self.n_tokens = 0
        self.input_ids = np.zeros(256, dtype=np.intc)
        self.n_batch = 64
        self._ctx = _Ctx()
        self._model = SimpleNamespace(int={"n_embd_inp": 8}.__getitem__)

    def eval(self, toks):
        self.n_tokens += len(toks)


def _rig(monkeypatch, split_mode):
    """The primary: muse with batched vision under ``split_mode``, every seat busy."""
    import inference.vision_batched as vb
    from inference.backends import factory
    from inference.backends.llama_cpp_backend import LlamaCppBackend

    mcfg = ModelConfig.model_construct(
        family="muse-glimmer",
        name="muse",
        mmproj_path="mmproj.gguf",
        split_mode=split_mode,
        vision_batched=True,
        vision_pool_size=1,
        vision_n_ctx=4096,
        vision_encoders=1,
        vision_image_roots=[],
        vision_max_image_bytes=1024,
    )
    backend = LlamaCppBackend(
        schema_config(
            model=mcfg,
            generation=GenerationConfig.model_construct(
                max_tokens_default=64, temperature_default=0.0
            ),
            resources={},
            app={},
            cache_strategy="batched",
        )
    )
    backend._ready_event.set()  # initialize() sets it; the generation guard waits
    seen = SimpleNamespace(seat_waits=0, siblings=[], generated_on=[])

    def _sibling(*, n_ctx, n_seq_max):
        seen.siblings.append((n_ctx, n_seq_max))
        return _VisionContext()

    backend._primary_instance = SimpleNamespace(
        _model=SimpleNamespace(), sibling=_sibling
    )
    backend._engine = (
        SimpleNamespace()
    )  # the model's own engine: its seats are all busy

    async def _every_seat_busy(persona=None):
        """A wait for a seat that ends busy (backend_timeout's worth)."""
        seen.seat_waits += 1
        if seen.seat_waits > 1:
            raise AssertionError("a second wait for a seat")
        raise BUSY

    backend.acquire_instance = _every_seat_busy

    def _generate(inst, toks, max_tokens, temperature, **kw):
        seen.generated_on.append(inst)
        inst._last_completion_tokens = [1, 2, 3]
        return "a figure of three panels"

    backend.generate_sync = _generate

    def _loaded(self, llama_model):
        self._ctx, self._marker = "MTMD", "<__media__>"

    def _split(self, prompt_text, images, add_special):
        return vb.SplitPrompt(
            pre=[[1, 2], vb.MediaChunk(ptr=None, n_tokens=10, needs_atomic=False)],
            text2=[7],
        )

    def _decode(self, lctx, chunk, embd, n_past, seq, n_batch):
        return n_past + chunk.n_tokens

    monkeypatch.setattr(vb.MtmdEncoder, "ensure", _loaded)
    monkeypatch.setattr(vb.MtmdEncoder, "split_prompt", _split)
    monkeypatch.setattr(
        vb.MtmdEncoder,
        "encode",
        lambda self, chunk, n_embd: np.zeros(chunk.n_tokens * n_embd, np.float32),
    )
    monkeypatch.setattr(vb.MtmdEncoder, "decode_image_atomic", _decode)
    monkeypatch.setattr(vb.SplitPrompt, "free", lambda self: None)
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    # the primary for this test; monkeypatch puts the previous one back
    monkeypatch.setattr(factory, "_backend_instance", factory.get_backend())
    factory.set_backend(backend)
    return backend, seen


@pytest.mark.asyncio
@pytest.mark.parametrize("split_mode", ["none", "layer", "tensor"])
async def test_a_figure_read_with_every_seat_busy_is_answered_by_the_private_path(
    monkeypatch, split_mode
):
    from core import inference as ci

    backend, seen = _rig(monkeypatch, split_mode)
    out = await ci.run_vision_completion(
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "Describe the figure."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
        ]}],  # fmt: skip
        effort=0,
    )
    assert out.handler == "private-renderer"
    assert out.text == "a figure of three panels"
    # one wait for a seat, then the fallback: no second wait
    assert seen.seat_waits == 1
    assert backend._vision_batched_stats["fallbacks"] == 1
    # the private context was built on the primary's weights and decoded the answer
    assert seen.siblings == [(4096, 1)]
    assert seen.generated_on == backend._vision_instances
