"""MiMo-V2's rendering is its GGUF template's, byte for byte (formats/mimo2.yaml, 2026-12-01).

The template (banked at tests/fixtures/mimo2_chat_template.jinja from MiMo-V2.6-Pro-RL's GGUF) closes messages with a bare
<|im_end|>, prefills nothing when thinking is enabled (the model opens its own <think>), '<think></think>' when it
is disabled, and writes the think pair before every previous assistant answer, empty when there is no reasoning.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from conftest import schema_config  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent / "fixtures" / "mimo2_chat_template.jinja"


def _official(messages, **kw) -> str:
    jinja2 = pytest.importorskip("jinja2")
    if not TEMPLATE.is_file():
        pytest.skip("template not banked")
    env = jinja2.Environment()
    return env.from_string(TEMPLATE.read_text()).render(
        messages=messages, add_generation_prompt=True, tools=None, **kw
    )


def _renderer(thinking: str):
    from formats.registry import clear_cache, get_renderer

    cfg = schema_config(
        model=SimpleNamespace(
            thinking=thinking, thinking_available=True, family="mimo2"
        )
    )
    p = patch("core.config.get_config", return_value=cfg)
    p.start()
    clear_cache()
    return get_renderer("mimo2"), p


@pytest.mark.parametrize(
    "thinking,kw", [("on", {}), ("off", {"enable_thinking": False})]
)
def test_system_user_generation(thinking, kw):
    r, p = _renderer(thinking)
    try:
        ours = r.render_system(persona="You are a mineralogist.") + r.render_user(
            "Name a carbonate."
        )
        ours += r.render_generation_prompt()
    finally:
        p.stop()
    msgs = [{"role": "system", "content": "You are a mineralogist."},
            {"role": "user", "content": "Name a carbonate."}]  # fmt: skip
    assert ours == _official(msgs, **kw)


def test_history_carries_the_empty_think_pair():
    r, p = _renderer("on")
    try:
        ours = (
            r.render_user("first ask")
            + r.render_assistant_history("first answer")
            + r.render_user("second ask")
            + r.render_generation_prompt()
        )
        with_reasoning = r.render_assistant_history("ans", thinking="why")
    finally:
        p.stop()
    msgs = [{"role": "user", "content": "first ask"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second ask"}]  # fmt: skip
    assert ours == _official(msgs)
    assert with_reasoning == "<|im_start|>assistant\n<think>why</think>ans<|im_end|>"
