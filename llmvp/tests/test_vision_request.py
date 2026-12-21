"""What a vision request is, before any engine work: the one intake, the
family's own prompt, and the refusals that come before the model is touched.

Kept from test_vision_private_path.py when the private vision path went
(2026-12-21): these never depended on which path served the request. How a
request is routed and served is tests/test_vision_routing.py; the batched
install, tests/test_vision_batched_install.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from core.config import GenerationConfig


def test_the_shared_intake_serves_one_user_message_and_refuses_history(monkeypatch):
    from core import inference as ci

    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    mcfg = SimpleNamespace(vision_image_roots=[], vision_max_image_bytes=1024)
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
    one = [{"role": "system", "content": "You read tables."},
           {"role": "user", "content": [{"type": "text", "text": "see"}, img]}]  # fmt: skip
    assert ci._vision_intake(one, mcfg, "<m>", "[", "]") == (
        "You read tables.",
        "see [<m>]",
        [b"png"],
    )
    history = one + [{"role": "assistant", "content": "ok"}]
    assert ci._vision_intake(history, mcfg, "<m>", "", "") is None
    no_image = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    assert ci._vision_intake(no_image, mcfg, "<m>", "", "") is None
    # media_first (PaddleOCR-VL's template): images ahead of the text, no separator
    ocr = [{"role": "user", "content": [{"type": "text", "text": "OCR:"}, img]}]
    assert ci._vision_intake(ocr, mcfg, "<m>", "", "", media_first=True)[1] == "<m>OCR:"
    # no vision path serves a second user message or a part it cannot place
    two_users = one + [{"role": "user", "content": [img]}]
    assert ci._vision_intake(two_users, mcfg, "<m>", "", "") is None
    audio = [{"role": "user", "content": [img, {"type": "input_audio"}]}]
    assert ci._vision_intake(audio, mcfg, "<m>", "", "") is None


def test_a_prompt_whose_markers_do_not_match_its_images_is_refused():
    """A user who typed the media marker would shift every image one place:
    the renderer refuses the request instead."""
    from inference.vision_batched import VisionInstallError, render_vision_prompt

    with pytest.raises(VisionInstallError, match="marker count 2 != images 1"):
        render_vision_prompt("muse-glimmer", "", "see <m> and <m>", "<m>", 1)


@pytest.mark.asyncio
async def test_a_request_with_no_image_is_refused_before_the_model(monkeypatch):
    from core import inference as ci
    from inference.vision_images import ImageIntakeError

    class _Backend:
        config = SimpleNamespace(
            model=SimpleNamespace(
                mmproj_path="/p.gguf",
                name="m",
                vision_image_roots=[],
                vision_max_image_bytes=1024,
            )
        )

        async def vision_encoders(self):  # pragma: no cover — never reached
            raise AssertionError("the encoder pool for a text-only request")

    async def _gb(model=None):
        return _Backend()

    monkeypatch.setattr(ci, "_get_backend", _gb)
    with pytest.raises(ImageIntakeError, match="no image parts"):
        await ci.run_vision_completion(
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        )


def test_paddle_renders_its_own_template_and_leaves_the_brackets_to_mtmd():
    # mtmd emits <|IMAGE_START|>/<|IMAGE_END|> around every paddle image; the
    # schema writing them too doubled them (2026-12-01)
    from core import inference as ci
    from inference.vision_batched import render_vision_prompt

    assert ci._vision_media_wrappers("paddleocr") == ("", "")
    assert ci._vision_media_first("paddleocr") is True
    assert ci._vision_media_first("gemma") is False
    out = render_vision_prompt("paddleocr", "", "<__media__>OCR:", "<__media__>", 1)
    assert out == "<|begin_of_sentence|>User: <__media__>OCR:\nAssistant:\n"


_IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}


@pytest.mark.asyncio
@pytest.mark.parametrize("projector", ["/p.gguf", None], ids=["projector", "none"])
async def test_the_projector_is_the_one_switch(monkeypatch, projector):
    """Since 2026-12-21 a model with a projector serves images on the batched
    path and one without serves none, refused by name before any intake or
    engine work. (model.vision_batched also had to say so until that day; with
    the private path gone its one useful value was true, and it went.)"""
    from core import inference as ci

    served = []

    async def _batched(backend, mcfg, *a, **k):
        served.append(mcfg.name)
        return ci.VisionOutcome(text="read", handler="batched-engine")

    class _Backend:
        config = SimpleNamespace(
            model=SimpleNamespace(
                mmproj_path=projector,
                name="gemma-text",
                family="gemma",
                vision_image_roots=[],
                vision_max_image_bytes=1024,
            ),
            generation=GenerationConfig.model_construct(
                max_tokens_default=64, temperature_default=0.0
            ),
        )
        vision_paths_served: set = set()

    backend = _Backend()

    async def _gb(model=None):
        return backend

    monkeypatch.setattr(ci, "_get_backend", _gb)
    monkeypatch.setattr(ci, "_run_vision_batched", _batched)
    monkeypatch.setattr(
        "inference.vision_images.resolve_image_part", lambda part, roots, limit: b"png"
    )
    request = [{"role": "user", "content": [{"type": "text", "text": "x"}, _IMAGE]}]
    if projector is None:
        with pytest.raises(
            RuntimeError, match="vision is not configured for 'gemma-text'"
        ):
            await ci.run_vision_completion(request)
        assert served == []
        return
    out = await ci.run_vision_completion(request)
    assert out.handler == "batched-engine" and served == ["gemma-text"]
    assert backend.vision_paths_served == {"batched"}


@pytest.mark.asyncio
async def test_a_request_of_another_shape_is_refused_by_name(monkeypatch):
    """Earlier turns or a second user message: the path serves one user
    message and an optional system message. Until 2026-12-21 such a request
    fell through both paths and failed with "the private path did not serve
    this request"; now it is refused for what it is, before a seat is taken,
    and is no failure of the server's (not counted)."""
    from core import inference as ci
    from conftest import batched_vision_rig

    async def _generate(**kw):  # pragma: no cover — must not be reached
        raise AssertionError("generated for a refused request")

    rig = batched_vision_rig(monkeypatch, _generate)
    two_users = rig.msgs + [{"role": "user", "content": [_IMAGE]}]
    with pytest.raises(ValueError, match="one user message"):
        await ci._run_vision_batched(
            rig.backend, rig.mcfg, two_users, None, [], 100, 0.0
        )
    assert rig.backend._vision_batched_stats["failed"] == 0
    assert rig.calls == [], "no seat was taken"
