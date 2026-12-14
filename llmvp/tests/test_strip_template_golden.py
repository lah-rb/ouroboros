"""A session's stream is its template's rendering of the same conversation.

A session keeps every turn in the KV: each turn appends the transition that
closes the previous answer, the user turn and the generation prompt, and the
model's own tokens (reasoning, its close, the answer) stay where they were
generated (core/session_manager.py session_turn). The prior-turn reasoning
strip that cut the reasoning out went with pool mode on 2026-12-11. So the
stream is on-distribution only if it IS the official template's rendering of
the conversation with every prior turn's reasoning kept: qwen3.8 by its
default, qwen3.6 with ``preserve_thinking``. (qwen3.5's template has no such
mode: it always drops the reasoning before the last user turn.)

The model's tokens are taken from the template's own rendering of each prior
answer, after the opener our generation prompt prefilled; that the template's
answer starts with our prefill is checked on the way.

One known, documented boundary difference is normalised away here and pinned
separately: our turn transition is a bare ``<|im_end|>`` where the template
has ``<|im_end|>\\n`` (formats/qwen*.yaml turn_transition).
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jinja2
import pytest
from conftest import schema_config  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TURNS = [("first ask", "first answer"), ("second ask", "second answer")]
LAST = "third ask"
_HEAD = "<|im_start|>assistant\n"


def _official(template: str, **kw) -> str:
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    messages = []
    for ask, answer in TURNS:
        messages.append({"role": "user", "content": ask})
        messages.append(
            {"role": "assistant", "content": answer, "reasoning_content": "R"}
        )
    messages.append({"role": "user", "content": LAST})
    return env.from_string(template).render(
        messages=messages, add_generation_prompt=True, tools=None, **kw
    )


def _ours(family: str, official: str) -> str:
    """The session's stream, built with the session's own renderer calls: per
    turn the transition (after the first), the user turn and the generation
    prompt, then what the model generated, which stays in the KV."""
    from formats.registry import clear_cache, get_renderer

    answers = _assistant_spans(official)[: len(TURNS)]
    cfg = schema_config(
        model=SimpleNamespace(thinking="on", thinking_available=True, family=family)
    )
    with patch("core.config.get_config", return_value=cfg):
        clear_cache()
        r = get_renderer(family)
        segments: list = []
        for i, (ask, _answer) in enumerate(TURNS):
            if i:
                segments += r.render_turn_transition_segments()
            segments += r.render_user_segments(ask)
            segments += r.render_generation_prompt_segments()
            prefill = "".join(t for t, _ in segments).rsplit(_HEAD, 1)[1]
            assert answers[i].startswith(prefill), (prefill, answers[i])
            segments.append((answers[i][len(prefill) :], False))
        segments += r.render_turn_transition_segments()
        segments += r.render_user_segments(LAST)
        segments += r.render_generation_prompt_segments()
        return "".join(t for t, _ in segments)


def _from_first_user(s: str) -> str:
    return s[s.index("<|im_start|>user") :]


def _norm(s: str) -> str:
    return s.replace("<|im_end|>\n", "<|im_end|>")


def _assistant_spans(s: str) -> list[str]:
    return re.findall(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", s, flags=re.S)


CASES = [
    ("qwen38", "qwen38_chat_template.jinja", {}),
    ("qwen", "qwen36_chat_template.jinja", {"preserve_thinking": True}),
]


@pytest.mark.parametrize("family,template,kw", CASES, ids=[c[1] for c in CASES])
def test_a_session_stream_is_the_templates_conversation(family, template, kw):
    official = _official((FIXTURES / template).read_text(), **kw)
    ours = _ours(family, official)
    # Every prior answer keeps its reasoning, as the template renders it.
    assert all("R" in span for span in _assistant_spans(official))
    # The whole stream, modulo the documented transition newline.
    assert _norm(_from_first_user(ours)) == _norm(_from_first_user(official))


def test_the_transition_newline_difference_is_still_the_only_one():
    """Pins finding 8 of the 2026-09-22 plan: if the transition gains its
    newline, drop the normalisation above and this test with it."""
    official = _official((FIXTURES / "qwen38_chat_template.jinja").read_text())
    ours = _from_first_user(_ours("qwen38", official))
    assert ours != _from_first_user(official)
    assert "<|im_end|><|im_start|>user" in ours
