"""A vision request that finds every seat busy fails with SeatBusy: the client retries.

Run v50g, 2026-10-01: all 8 of muse's seats held curate/translate turns. A batched
vision request waits once for a seat (backend_timeout, inside acquire_instance).
Until 2026-12-21 it then fell back to the private path's vision context (from
2026-09-29 to 2026-12-13 refused under tensor split, which lost the run ~85 % of its
figure readings; until 2026-12-13 a seat wait of up to 900 s under tensor split stood
in for the missing fallback). The private path went on 2026-12-21: the one wait
stands, and a request that finds every seat still busy fails with the engine's
SeatBusy (code BUSY), counted, for every split mode. Seats are sized for vision
(resources.max_concurrent_requests >= vision_batched_max_streams).

The request runs end to end over the real backend (its gate, its phase record, its
encoder pool), with fakes only where a model or a GPU would be: the projector and
the seats.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from conftest import schema_config  # noqa: E402
from core.config import GenerationConfig, ModelConfig
from core.errors import SeatBusy

BUSY = SeatBusy(
    "All inference instances are busy [vision] — try again later (active=8, limit=8)"
)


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
    seen = SimpleNamespace(seat_waits=0)
    backend._primary_instance = SimpleNamespace(_model=SimpleNamespace())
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

    def _loaded(self, llama_model):
        self._ctx, self._marker = "MTMD", "<__media__>"

    monkeypatch.setattr(vb.MtmdEncoder, "ensure", _loaded)
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    # the primary for this test; monkeypatch puts the previous one back
    monkeypatch.setattr(factory, "_backend_instance", factory.get_backend())
    factory.set_backend(backend)
    return backend, seen


@pytest.mark.asyncio
@pytest.mark.parametrize("split_mode", ["none", "layer", "tensor"])
async def test_a_figure_read_with_every_seat_busy_fails_with_seat_busy(
    monkeypatch, split_mode
):
    from core import inference as ci

    backend, seen = _rig(monkeypatch, split_mode)
    with pytest.raises(SeatBusy, match="All inference instances are busy"):
        await ci.run_vision_completion(
            messages=[{"role": "user", "content": [
                {"type": "text", "text": "Describe the figure."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}},
            ]}],  # fmt: skip
            effort=0,
        )
    # one wait for a seat, then the request's error: no second wait
    assert seen.seat_waits == 1
    assert backend._vision_batched_stats["failed"] == 1
    assert backend._vision_batched_stats["served"] == 0
    assert backend.vision_paths_served == set()
    # nothing left live in the model's phase record or its gate
    assert not any(backend.vision_phases.snapshot()["live"].values())
    assert not backend.vision_streams.locked()
