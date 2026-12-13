"""Qwen 4 renders as its own template does (formats/qwen4.yaml).

The template is read from Qwen4-35B-A3B-Q8_0.gguf and banked as
tests/fixtures/qwen4_chat_template.jinja beside the others (QWEN4_TEMPLATE names
another copy). Its system turn holds the reasoning line alone and the
persona follows as a second system turn; the think prefill has no newlines.
"""

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from conftest import schema_config  # noqa: E402

TEMPLATE = Path(
    os.environ.get(
        "QWEN4_TEMPLATE",
        Path(__file__).resolve().parent / "fixtures" / "qwen4_chat_template.jinja",
    )
)
CFG = schema_config(
    model=SimpleNamespace(
        thinking="per_request", thinking_available=True, thinking_mode=None
    )
)


def _ours(level, cfg=CFG):
    from formats.registry import clear_cache, get_renderer

    clear_cache()
    r = get_renderer("qwen4")
    with patch("core.config.get_config", return_value=cfg):
        kw = {"reasoning": level} if level else {}
        segs = r.render_system_segments(persona="PERSONA", **kw)
        return (
            "".join(t for t, _ in segs)
            + r.render_user("Hello")
            + r.render_generation_prompt(reasoning=level)
        )


def test_qwen4_rendering_matches_official_template():
    jinja2 = pytest.importorskip("jinja2")
    if not TEMPLATE.is_file():
        pytest.skip("official Qwen 4 template not banked")
    import jinja2.ext

    class Generation(jinja2.ext.Extension):
        """Hugging Face's {% generation %} marks the assistant's own tokens
        for training masks; it renders its body unchanged."""

        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(("name:endgeneration",), drop_needle=True)

    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols", Generation])
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env.from_string(TEMPLATE.read_text(encoding="utf-8"))

    def official(effort):
        return tpl.render(
            messages=[
                {"role": "system", "content": "PERSONA"},
                {"role": "user", "content": "Hello"},
            ],
            add_generation_prompt=True,
            tools=None,
            reasoning_effort=effort,
        )

    for canonical, effort in (
        ("low", "low"),
        ("medium", "high"),
        ("high", "xhigh"),
        ("xhigh", "xhigh"),
    ):
        ours, theirs = _ours(canonical), official(effort)
        assert ours == theirs, f"{canonical}:\nours    : {ours!r}\nofficial: {theirs!r}"

    # Thinking off: the "off" line, and the think prefilled closed.
    off = schema_config(
        model=SimpleNamespace(
            thinking="off", thinking_available=True, thinking_mode=None
        )
    )
    assert _ours(None, off) == official("off")


def test_qwen4_shape_without_the_template():
    low = _ours("low")
    assert low.startswith(
        "<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n"
        "<|im_start|>system\nPERSONA<|im_end|>\n"
    )
    assert low.endswith("<|im_start|>assistant\n<think>")
    assert _ours("high").count("Reasoning effort is set to xhigh.") == 1
