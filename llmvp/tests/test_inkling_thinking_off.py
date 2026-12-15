"""Inkling's thinking-off form, and reading a stream that starts inside the answer.

Inkling's template has no off: effort 0 is its minimum, and at 0 the model
still writes a reasoning message. What stops it (measured 2026-11-23, see
formats/inkling.yaml) is supplying the messages: an EMPTY reasoning message,
and the answer message opened after it. An empty reasoning message alone does
not; the model opens a second one.

That puts the answer's header in the prompt, not in the stream. The extraction
finds the answer by its header, so before this a stream that began inside the
answer came back as nothing at all.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from core import inference  # noqa: E402
from formats.registry import get_renderer  # noqa: E402
from conftest import schema_config  # noqa: E402

OFF_FORM = (
    "<|message_model|><|content_thinking|><|end_message|>"
    "<|message_model|><|content_text|>"
)


def _cfg(thinking, family="inkling"):
    # default_effort 75: the resting point of a thinking config (inkling's
    # 0.9). Policy "off" serves the family's 0 point whatever this says; on
    # the effort line a per_request config RESTING at 0 would be the off form
    # too, which is not what the "as before" tests below are about.
    return schema_config(
        model=NS(
            family=family,
            thinking=thinking,
            thinking_available=True,
            default_effort=75,
        )
    )


def test_off_supplies_an_empty_reasoning_message_and_opens_the_answer():
    r = get_renderer("inkling")
    with patch("core.config.get_config", return_value=_cfg("off")):
        assert r.render_generation_prompt() == OFF_FORM
        assert r.prefilled_content_header() == "<|content_text|>"
        # Not a think the stream has to close: the reasoning message is shut.
        assert r.prefills_think_opener() is False


def test_off_puts_the_templates_lowest_effort_in_the_head():
    """Off is the family's lowest level. Canonical low is 0.2 here; the
    template's minimum is 0, which this family names `none`."""
    from formats.renderer import join_segments

    r = get_renderer("inkling")
    with patch("core.config.get_config", return_value=_cfg("off")):
        head = join_segments(r.render_system_segments(persona="P", reasoning="none"))
        assert head.endswith("Thinking effort level: 0<|end_message|>")
        # Whatever level the caller names: off does not take requests.
        head = join_segments(r.render_system_segments(persona="P", reasoning="high"))
        assert head.endswith("Thinking effort level: 0<|end_message|>")
    with patch("core.config.get_config", return_value=_cfg("per_request")):
        head = join_segments(r.render_system_segments(persona="P", reasoning="low"))
        assert head.endswith("Thinking effort level: 0.2<|end_message|>")


def test_off_in_another_family_is_that_familys_own_zero_point():
    """Off is each family's 0 point (the effort line, 2026-12-04). Qwen 3.8's
    is the empty sentence: no effort line in the head at all. Until the
    2026-12-07 sync this line of the repo rendered canonical low there
    ("Reasoning effort is set to low."), so a head baked before it is stale."""
    from formats.renderer import join_segments

    r = get_renderer("qwen38")
    with patch("core.config.get_config", return_value=_cfg("off", "qwen38")):
        head = join_segments(r.render_system_segments(persona="P"))
    assert "Reasoning effort" not in head


@pytest.mark.parametrize("thinking", ["per_request", "on"])
def test_a_thinking_config_prefills_the_role_alone_as_before(thinking):
    r = get_renderer("inkling")
    with patch("core.config.get_config", return_value=_cfg(thinking)):
        assert r.render_generation_prompt() == "<|message_model|>"
        assert r.prefilled_content_header() == ""


@pytest.mark.parametrize("family", ["harmony", "muse-glimmer"])
def test_channel_families_without_a_disabled_form_render_as_before(family):
    """Only a family that declares the form gets it: off and on render the
    same prompt for harmony and muse, as they always have."""
    r = get_renderer(family)
    with patch("core.config.get_config", return_value=_cfg("off", family)):
        off = r.render_generation_prompt()
        assert r.prefilled_content_header() == ""
    with patch("core.config.get_config", return_value=_cfg("on", family)):
        assert r.render_generation_prompt() == off


def _reading(monkeypatch, thinking):
    cfg = _cfg(thinking)
    monkeypatch.setattr(inference, "config", cfg)
    return patch("core.config.get_config", return_value=cfg)


def test_a_stream_that_starts_inside_the_answer_is_read(monkeypatch):
    stream = "A boat carries what its card says.<|end_message|>"
    with _reading(monkeypatch, "off"):
        assert inference._content_so_far(stream) == "A boat carries what its card says."
        assert (
            inference._strip_delimiter(stream) == "A boat carries what its card says."
        )
        # Still being written: what has come so far is the answer so far.
        assert inference._content_so_far("A boat carr") == "A boat carr"


def test_a_tool_call_in_a_prefilled_answer_is_found(monkeypatch):
    call = '<tool_call>{"name": "card_lookup", "params": {"query": "boat"}}</tool_call>'
    with _reading(monkeypatch, "off"):
        assert inference._content_so_far(call + "<|end_message|>") == call


def test_a_thinking_stream_is_read_as_before(monkeypatch):
    stream = (
        "<|content_thinking|>Boats: the card says.<|end_message|>"
        "<|message_model|><|content_text|>A boat carries what its card says."
        "<|end_message|>"
    )
    with _reading(monkeypatch, "per_request"):
        assert inference._content_so_far(stream) == "A boat carries what its card says."
        # Nothing is put in front of a stream whose prompt did not open the
        # answer: without its own header, it has no answer yet.
        assert inference._content_so_far("A boat carries") == ""


def test_a_request_at_its_own_effort_is_read_with_its_own_header(monkeypatch):
    """A config that rests at a thinking level, asked at effort 0: that
    request's prompt opened the answer, so its stream starts inside it. Until
    2026-12-14 the header put back was the default level's (none there), and
    the completion came back empty."""
    stream = "A boat carries what its card says.<|end_message|>"
    with _reading(monkeypatch, "per_request"):
        assert (
            inference._strip_delimiter(stream, effort=0)
            == "A boat carries what its card says."
        )
        assert inference._with_prefilled_header("Yes.", 0) == "<|content_text|>Yes."
        # at the default level the prompt opened nothing, and nothing is added
        assert inference._with_prefilled_header("Yes.") == "Yes."
        assert inference._strip_delimiter(stream) == ""


def test_the_header_is_not_put_back_twice(monkeypatch):
    with _reading(monkeypatch, "off"):
        assert inference._with_prefilled_header("<|content_text|>Yes.") == (
            "<|content_text|>Yes."
        )
        assert inference._with_prefilled_header("Yes.") == "<|content_text|>Yes."
