"""PaddleOCR-VL's vision prompt is its GGUF template's, byte for byte (formats/paddleocr.yaml).

The template is banked at tests/fixtures/paddleocr_chat_template.jinja, read on 2026-12-14 with
`llmvp.py --gguf-geometry PaddleOCR-VL-1.6.Q8_0.gguf --template` from the weights the paddle-ocr-vl
configs serve. It writes every image ahead of the text (tokens.media_first) and brackets each one
with <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>. LLMVP writes mtmd's media marker where the
image goes, and mtmd brackets the image itself (PROJECTOR_TYPE_PADDLEOCR; doubled brackets until
2026-12-01, formats/schema.py media_open), so the template's bracketed placeholder stands for the
marker in the comparison.
"""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

import jinja2
import pytest

from inference.vision_batched import render_vision_prompt

TEMPLATE = (
    Path(__file__).resolve().parent / "fixtures" / "paddleocr_chat_template.jinja"
)
MARKER = "<__media__>"
IMAGE = "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"


def _official(messages) -> str:
    rendered = (
        jinja2.Environment()
        .from_string(TEMPLATE.read_text(encoding="utf-8"))
        .render(messages=messages, add_generation_prompt=True)
    )
    return rendered.replace(IMAGE, MARKER)


@pytest.mark.parametrize("n_images", [1, 2])
def test_an_ocr_request_renders_as_the_template_does(n_images):
    """The request in the extraction tool's part order (the text, then the
    image) through the intake both vision paths share, then the renderer."""
    from core.inference import _vision_intake, _vision_media_first

    uri = "data:image/png;base64," + base64.b64encode(b"png?").decode()
    image = {"type": "image_url", "image_url": {"url": uri}}
    request = [{"role": "user", "content": [{"type": "text", "text": "OCR:"}]}]
    request[0]["content"] += [image] * n_images
    mcfg = SimpleNamespace(vision_image_roots=[], vision_max_image_bytes=1024)
    system, user, images = _vision_intake(
        request, mcfg, MARKER, "", "", media_first=_vision_media_first("paddleocr")
    )
    ours = render_vision_prompt("paddleocr", system, user, MARKER, len(images))
    content = [{"type": "image"}] * n_images + [{"type": "text", "text": "OCR:"}]
    assert ours == _official([{"role": "user", "content": content}])
