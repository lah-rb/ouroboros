"""A placeholder in a prompt is filled, or its section says what its absence
means (`may_lack`). No value is a key that did not come or None; an empty text
is a value (flows/shared/turn.cue #Section, agent/loader.py)."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from agent.errors import MissingPlaceholderError
from agent.flow_lint import check_placeholders
from agent.flow_presence import load_presence
from agent.loader import REF_PATTERN, PromptRenderer, load_prompt_text
from agent.models import TurnDefinition
from agent.turn_renderer import TurnRenderer
from tests.conftest import compiled_flows

WHY = {"context.soil": "no one dug"}
META = {"flow_name": "dig", "step_id": "ask"}


@pytest.fixture
def prompts(tmp_path):
    (tmp_path / "turn.yaml").write_text("id: turn\ncontent: 'Soil: {context.soil}.'\n")
    return tmp_path


def _turn(**section) -> dict:
    return {
        "response_shape": "prose",
        "sections": [{"type": "problem", "required": True, **section}],
        "transitions": {"default": "end", "no_answer": "end"},
        "response": {},
    }


def _render_turn(prompts, context, **section) -> str:
    turn = TurnDefinition.model_validate(_turn(**section))
    return TurnRenderer(prompts).render(turn, {"context": context, "meta": META})


SOURCES = [
    {"template": "turn"},
    {"literal": "Soil: {context.soil}."},
    {"literal": "Dig.", "title": "Soil: {context.soil}."},
]


@pytest.mark.parametrize("context", [{}, {"soil": None}], ids=["left out", "None"])
@pytest.mark.parametrize("source", SOURCES, ids=["template", "literal", "title"])
def test_a_turn_with_an_unfilled_placeholder_does_not_render(prompts, source, context):
    with pytest.raises(MissingPlaceholderError, match="'dig'.*'ask'.*context.soil"):
        _render_turn(prompts, context, **source)


@pytest.mark.parametrize("source", SOURCES, ids=["template", "literal", "title"])
def test_a_turn_whose_section_says_why_renders_nothing_there(prompts, source):
    assert "Soil: ." in _render_turn(prompts, {}, may_lack=WHY, **source)
    assert "Soil: ." in _render_turn(prompts, {"soil": ""}, **source)


@pytest.mark.parametrize("stated", [{"context.soil": ""}, {"context.soil": " "}])
def test_a_turn_states_the_reason(stated):
    with pytest.raises(ValidationError, match="may_lack"):
        TurnDefinition.model_validate(_turn(template="turn", may_lack=stated))


def _sections(prompts, *sections) -> None:
    (prompts / "old.yaml").write_text(yaml.safe_dump({"sections": list(sections)}))


def _render_old(prompts, context) -> str:
    return PromptRenderer(prompts).render("old", {"context": context, "meta": META})


def test_a_prompt_file_follows_the_same_rule(prompts):
    section = {"id": "ground", "content": "Soil: {context.soil}."}
    _sections(prompts, section)
    with pytest.raises(MissingPlaceholderError, match="context.soil.*ground"):
        _render_old(prompts, {})
    assert _render_old(prompts, {"soil": ""}) == "Soil: ."
    _sections(prompts, {**section, "may_lack": WHY})
    assert _render_old(prompts, {}) == "Soil: ."


def test_a_section_left_out_has_no_placeholder(prompts):
    _sections(prompts, {"when": "context.soil", "content": "Soil: {context.soil}."})
    assert _render_old(prompts, {}) == ""


# ── what the linter proves of them ───────────────────────────────────


def _faults(prompts, given=(), maybe=(), **step) -> set[str]:
    flow = {
        "flow": "dig",
        "version": 1,
        "description": "d",
        "input": {"required": list(given), "optional": list(maybe)},
        "entry": "ask",
        "steps": {
            "ask": {"action": "inference", **step},
            "end": {"action": "noop", "terminal": True, "status": "done"},
        },
    }
    return {r.check for r in check_placeholders({"dig": flow}, prompts)}


@pytest.mark.parametrize(
    "given, maybe, stated, faults",
    [
        (["soil"], [], None, set()),
        ([], ["soil"], None, {"placeholder_unproved"}),
        ([], ["soil"], WHY, set()),
        (["soil"], [], WHY, {"may_lack_unneeded"}),
        (["soil"], [], {"context.rock": "x"}, {"may_lack_unneeded"}),
    ],
)
def test_a_placeholder_is_proved_or_named(prompts, given, maybe, stated, faults):
    more = {"may_lack": stated} if stated else {}
    turn = _turn(template="turn", **more)
    assert _faults(prompts, given, maybe, turn=turn) == faults
    _sections(prompts, {"content": "Soil: {context.soil}.", **more})
    old = {"template": "old", "output": "free_text"}
    on = {
        "resolver": {
            "type": "rule",
            "rules": [{"condition": "true", "transition": "end"}],
        }
    }
    assert _faults(prompts, given, maybe, prompt_template=old, **on) == faults


def test_an_input_is_held_to_the_same(prompts):
    turn = _turn(literal="Soil: {input.soil}.")
    assert _faults(prompts, maybe=["soil"], turn=turn) == {"placeholder_unproved"}
    assert _faults(prompts, given=["soil"], turn=turn) == set()


def test_what_the_step_computes_is_there(prompts):
    made = {"formatter": "value_text", "output_key": "soil", "params": {"source": "x"}}
    assert _faults(prompts, turn=_turn(template="turn"), pre_compute=[made]) == set()


def test_a_section_shown_only_with_its_key_needs_no_reason(prompts):
    _sections(prompts, {"when": "context.soil", "content": "Soil: {context.soil}."})
    old = {"template": "old", "output": "free_text"}
    on = {
        "resolver": {
            "type": "rule",
            "rules": [{"condition": "true", "transition": "end"}],
        }
    }
    assert _faults(prompts, maybe=["soil"], prompt_template=old, **on) == set()


def test_the_templates_a_patch_picks_from_are_filled():
    """The linter cannot tell which template a ref names, so the two a patch
    turn can get are held here."""
    flows = compiled_flows()
    clean, _ = load_presence(flows).placeholders("patch", "rewrite_symbol")
    for kind in ("class", "function"):
        text = load_prompt_text(f"patch/rewrite_{kind}_instruction")
        refs = set(REF_PATTERN.findall(text))
        assert refs and refs <= clean
