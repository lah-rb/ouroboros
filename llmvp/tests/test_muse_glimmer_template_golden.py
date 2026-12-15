"""Muse-Glimmer's rendering is its GGUF template's, byte for byte (formats/muse-glimmer.yaml).

The template is banked at tests/fixtures/muse_glimmer_chat_template.jinja, read on 2026-12-14 with
`llmvp.py --gguf-geometry muse-glimmer-30B-kquant-dynamic.gguf --template` from the weights the
muse-glimmer-30b-cuda config serves. Each effort point's line rides the template's
`reasoning_strength` as the format states it: the low / medium / high lines carry two trailing
spaces so that every point's head tokenizes to the same length (formats/muse-glimmer.yaml), the
one deliberate difference from the card's words. BOS is the tokenizer's (add_bos), so the
template's bos_token is empty here.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jinja2
import pytest
from conftest import schema_config  # noqa: E402
from formats.registry import load_schema

TEMPLATE = (
    Path(__file__).resolve().parent / "fixtures" / "muse_glimmer_chat_template.jinja"
)
POINTS = load_schema("muse-glimmer").effort.points


def _official(messages, **kw) -> str:
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    return env.from_string(TEMPLATE.read_text(encoding="utf-8")).render(
        messages=messages, add_generation_prompt=True, bos_token="", **kw
    )


@pytest.fixture
def renderer():
    from formats.registry import clear_cache, get_renderer

    cfg = schema_config(
        model=SimpleNamespace(
            thinking="per_request", thinking_available=True, family="muse-glimmer"
        )
    )
    with patch("core.config.get_config", return_value=cfg):
        clear_cache()
        yield get_renderer("muse-glimmer")


@pytest.mark.parametrize("point", POINTS, ids=[str(p.at) for p in POINTS])
def test_system_user_generation_at_each_effort_point(renderer, point):
    ours = (
        renderer.render_system(persona="You are a mineralogist.", effort=point.at)
        + renderer.render_user("Name a carbonate.")
        + renderer.render_generation_prompt(point.at)
    )
    msgs = [{"role": "system", "content": "You are a mineralogist."},
            {"role": "user", "content": "Name a carbonate."}]  # fmt: skip
    assert ours == _official(msgs, reasoning_strength=point.line)


def test_history_carries_the_answer_to_the_user_and_drops_the_reasoning(renderer):
    """An earlier answer is the template's content-only message (thinking.history
    drop, 2026-12-14). The template writes a `to=self` reasoning message only
    when the caller passes reasoning back, with no last-user gate, so by
    configs/reference.yaml step 3c the stripped history is the canonical one:
    reasoning passed to the renderer is not written."""
    top = POINTS[-1]
    ours = (
        renderer.render_system(persona="You are a mineralogist.", effort=top.at)
        + renderer.render_user("first ask")
        + renderer.render_assistant_history("first answer", thinking="why")
        + renderer.render_user("second ask")
        + renderer.render_generation_prompt(top.at)
    )
    msgs = [{"role": "system", "content": "You are a mineralogist."},
            {"role": "user", "content": "first ask"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second ask"}]  # fmt: skip
    assert ours == _official(msgs, reasoning_strength=top.line)
    # the template itself writes whatever reasoning the caller passes
    msgs[2] = {**msgs[2], "reasoning_content": "why"}
    assert "<|start|>assistant to=self<|message|>why<|eom|>" in _official(
        msgs, reasoning_strength=top.line
    )
