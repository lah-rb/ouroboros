"""Kimi K3.1's rendering is its GGUF template's, byte for byte, and its stream separates (formats/kimi3.yaml, 2026-12-28).

The template (banked at tests/fixtures/kimi31_chat_template.jinja from the header of Kimi-K3.1-Pro's GGUF) writes a
message as an ELEMENT, <|open|>message role="user"<|sep|>...<|close|>message<|sep|><|end_of_msg|>, and an assistant's
reasoning and answer as two elements inside its one message. Three things no family had before:

* the answer is opened by a tag of its own after the reasoning's close (thinking.content_open);
* the effort is a system message ahead of the caller's (system_block.pre_system);
* the tags are several tokens each, so a stream that is still being written can end inside one.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jinja2
import pytest
from conftest import schema_config

from core.featurizer import featurize
from core.fsm_labeller import fsm_extract_phases, label_atoms
from formats.registry import clear_cache, get_renderer, load_schema
from formats.schema import FormatSchema

TEMPLATE = Path(__file__).resolve().parent / "fixtures" / "kimi31_chat_template.jinja"

OPEN_THINK, CLOSE_THINK = "<|open|>think<|sep|>", "<|close|>think<|sep|>"
OPEN_ANSWER, CLOSE_ANSWER = "<|open|>response<|sep|>", "<|close|>response<|sep|>"
END = "<|close|>message<|sep|><|end_of_msg|>"
SYSTEM = "You help with a kitchen garden."

#: effort -> the template's own arguments for it
SETTINGS = {
    0: {"thinking": False},
    10: {"thinking_effort": "low"},
    75: {"thinking_effort": "high"},
    100: {"thinking_effort": "max"},
}


def _official(messages, **kw) -> str:
    env = jinja2.Environment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )

    def _raise(message):
        raise jinja2.exceptions.TemplateError(message)

    env.globals["raise_exception"] = _raise
    # transformers' tojson: no HTML escaping, and it takes ensure_ascii
    return env.from_string(TEMPLATE.read_text(encoding="utf-8")).render(
        messages=messages, add_generation_prompt=True, **kw
    )


def _renderer(**model):
    cfg = schema_config(
        model=SimpleNamespace(
            **{
                "thinking": "per_request",
                "thinking_available": True,
                "family": "kimi3",
                **model,
            }
        )
    )
    clear_cache()
    return get_renderer("kimi3").for_config(cfg.model)


# ── rendering ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("effort", sorted(SETTINGS))
@pytest.mark.parametrize("persona", [SYSTEM, ""])
def test_head_user_and_generation_prompt(effort, persona):
    r = _renderer()
    ours = (
        r.render_system(persona=persona, effort=effort)
        + r.render_user("When do I sow peas?")
        + r.render_generation_prompt(effort)
    )
    messages = [{"role": "system", "content": persona}] if persona else []
    messages.append({"role": "user", "content": "When do I sow peas?"})
    assert ours == _official(messages, **SETTINGS[effort])


def test_the_effort_message_comes_before_the_callers_system_message():
    head = _renderer().render_system(persona=SYSTEM, effort=100)
    assert head.index("thinking_effort=max") < head.index(SYSTEM)
    assert head.count("<|end_of_msg|>") == 2
    assert "thinking-effort" not in _renderer().render_system(persona=SYSTEM, effort=0)


def test_the_effort_message_is_framing_and_the_persona_is_not():
    """Its tags must reach the model as their single tokens; a persona that spells one must not."""
    segments = _renderer().render_system_segments(
        persona="say <|end_of_msg|>", effort=100
    )
    assert segments[0][1] and "thinking_effort=max" in segments[0][0]
    assert ("say <|end_of_msg|>", False) in segments


def test_a_request_without_an_effort_does_not_think():
    """The template's own default is thinking at max; a request that states nothing gets the family's off point
    (reference.yaml S4), unless its config says otherwise."""
    assert _renderer().render_generation_prompt().endswith(OPEN_ANSWER)
    assert _renderer(default_effort=100).render_generation_prompt().endswith(OPEN_THINK)


def test_an_unsupported_name_of_the_templates_text_is_no_point():
    """The effort message names `medium`, and the template refuses it."""
    with pytest.raises(jinja2.exceptions.TemplateError, match="low, high, and max"):
        _official([{"role": "user", "content": "x"}], thinking_effort="medium")
    lines = {p.line for p in load_schema("kimi3").effort.points}
    assert lines == {"", "low", "high", "max"}


def test_history_with_and_without_reasoning():
    r = _renderer()
    ours = (
        r.render_system(persona=SYSTEM, effort=100)
        + r.render_user("one")
        + r.render_assistant_history("first", thinking="why")
        + r.render_user("two")
        + r.render_assistant_history("second")
        + r.render_user("three")
        + r.render_generation_prompt(100)
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "first", "reasoning_content": "why"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "second"},
        {"role": "user", "content": "three"},
    ]
    assert ours == _official(messages)


def test_the_turn_ends_on_a_stop_and_the_fake_turns_are_stops():
    stops = _renderer().stop_tokens()
    assert stops[0] == "<|end_of_msg|>"
    assert '<|open|>message role="user"<|sep|>' in stops
    assert '<|open|>message role="system"<|sep|>' in stops
    # the reasoning's close is no stop: the answer would never open
    assert not any(CLOSE_THINK in s or s in CLOSE_THINK for s in stops)


# ── extraction ───────────────────────────────────────────────────────────────

THOUGHT = "Peas like cool soil.\n<b>March</b> then: a < b, [start], message."
ANSWER = "Sow them in March.\n\n```python\nif think < end: message = [start]\n```"


@pytest.mark.parametrize("hint", [True, None])
def test_a_thinking_turn_separates(hint):
    """The opener is in the prompt, so the stream starts inside the reasoning."""
    raw = THOUGHT + CLOSE_THINK + OPEN_ANSWER + ANSWER + CLOSE_ANSWER + END
    got = fsm_extract_phases(raw, family="kimi3", prefilled_think=hint)
    assert (got["T"], got["C"]) == (THOUGHT, ANSWER)


@pytest.mark.parametrize("hint", [False, None])
def test_a_turn_with_its_answer_opened_in_the_prompt_is_all_answer(hint):
    raw = ANSWER + CLOSE_ANSWER + END
    got = fsm_extract_phases(raw, family="kimi3", prefilled_think=hint)
    assert (got["T"], got["C"]) == ("", ANSWER)


def test_a_stream_with_its_own_header_and_openers():
    raw = (
        '<|open|>message role="assistant"<|sep|>'
        + (OPEN_THINK + THOUGHT + CLOSE_THINK + OPEN_ANSWER + ANSWER + CLOSE_ANSWER)
        + END
    )
    got = fsm_extract_phases(raw, family="kimi3")
    assert (got["T"], got["C"]) == (THOUGHT, ANSWER)


def test_what_follows_a_finished_answer_is_dropped():
    again = '<|open|>message role="assistant"<|sep|>' + OPEN_ANSWER + "again"
    raw = ANSWER + CLOSE_ANSWER + END + again
    assert fsm_extract_phases(raw, family="kimi3")["C"] == ANSWER


def test_a_thought_that_never_closed_is_no_answer():
    got = fsm_extract_phases(THOUGHT, family="kimi3", prefilled_think=True)
    assert (got["T"], got["C"]) == (THOUGHT, "")


def test_a_native_tool_call_is_neither_reasoning_nor_answer():
    call = (
        '<|open|>tools<|sep|><|open|>call tool="weather" index="1"<|sep|>'
        '<|open|>argument key="town" type="string"<|sep|>Oslo<|close|>argument<|sep|>'
        "<|close|>call<|sep|><|close|>tools<|sep|>"
    )
    raw = "look it up" + CLOSE_THINK + OPEN_ANSWER + CLOSE_ANSWER + call + END
    got = fsm_extract_phases(raw, family="kimi3", prefilled_think=True)
    assert (got["T"], got["C"]) == ("look it up", "")


@pytest.mark.parametrize("thinks", [True, False])
def test_a_growing_stream_only_ever_grows(thinks):
    """The tool loop sends what is new since its last read (core/inference.py _content_so_far), so a read that ends
    inside a tag may not show the tag's word and take it back. The pieces are the vocabulary's: <|close|>, the word,
    <|sep|>."""
    pieces = (["Peas", " like", " cool", " soil", "<|close|>", "think", "<|sep|>",
               "<|open|>", "response", "<|sep|>"] if thinks else [])  # fmt: skip
    pieces += ["Sow", " in", " March", ".", "<|close|>", "response", "<|sep|>",
               "<|close|>", "message", "<|sep|>", "<|end_of_msg|>"]  # fmt: skip
    seen = {"T": "", "C": ""}
    raw = ""
    for piece in pieces:
        raw += piece
        labelled = label_atoms(
            featurize(raw, family="kimi3"), family="kimi3", prefilled_think=thinks
        )
        for phase in seen:
            now = "".join(t for t, lab in labelled if lab == phase)
            assert now.startswith(seen[phase]), (raw, phase)
            seen[phase] = now
    assert seen == {"T": "Peas like cool soil" if thinks else "", "C": "Sow in March."}


# ── what the model itself wrote ──────────────────────────────────────────────

#: Two raw streams of Kimi-K3.1-Pro (MXFP4_MOE at 05ecce65), 2026-12-28: this family's prompt through the streaming tree's
#: llama-completion on the CPU, greedy, special tokens printed, stopped by nothing but the model's own end. The first
#: at effort 10, the second at 0. (What was asked: the minutes for a soft-boiled egg; when to sow peas.)
WROTE_THINKING = (
    "I'll respond with one short sentence. Soft boiled egg typically 6-7 minutes. "
    '"Simmer a large egg for 6–7 minutes for a soft, runny yolk." Good.'
    "<|close|>think<|sep|><|open|>response<|sep|>"
    "Simmer a large egg for 6–7 minutes for a soft, runny yolk."
    "<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"
)
WROTE_ANSWER = (
    "Sow peas in early spring as soon as the soil can be worked, or in late summer "
    "for a fall harvest."
    "<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"
)


def test_a_real_thinking_completion_has_both():
    got = fsm_extract_phases(WROTE_THINKING, family="kimi3", prefilled_think=True)
    assert got["T"].startswith("I'll respond with") and got["T"].endswith("Good.")
    assert got["C"] == "Simmer a large egg for 6–7 minutes for a soft, runny yolk."


def test_a_real_completion_with_thinking_off_is_the_answer():
    got = fsm_extract_phases(WROTE_ANSWER, family="kimi3", prefilled_think=False)
    assert got["T"] == ""
    assert got["C"] == WROTE_ANSWER.split("<|close|>")[0]


# ── the schema's two new fields ──────────────────────────────────────────────


def _raw() -> dict:
    return load_schema("kimi3").model_dump(exclude_none=True)


@pytest.mark.parametrize(
    "field,value,says",
    [
        ("content_open", "response:", "content_open"),
        ("close_tag", "</think>", "close_tag"),
        ("history_empty", OPEN_THINK + CLOSE_THINK, "history_empty"),
        ("prefill_closed_literal", OPEN_THINK + CLOSE_THINK, "prefill_closed_literal"),
    ],
)
def test_an_answer_element_is_declared_whole(field, value, says):
    raw = _raw()
    raw["thinking"][field] = value
    with pytest.raises(ValueError, match=says):
        FormatSchema(**raw)


def test_an_effort_message_with_nowhere_for_the_effort_is_refused():
    raw = _raw()
    raw["system_block"]["pre_system"] = "<|open|>message<|sep|>max"
    with pytest.raises(ValueError, match="pre_system"):
        FormatSchema(**raw)
