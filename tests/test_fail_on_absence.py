"""Fail on absence: a value that never arrives is an error, or a stated fact.

The contract (flows/shared/turn.cue #Section): every section of a turn is
``required: true`` — an empty or missing value fails the step, naming the flow,
the step, the section and the key — or states ``absent_means``, why the prompt
is sound without it, and is then left out. It declares exactly one of the two.
A flow's required return that is missing when the flow ends fails it too.

Before this, an empty section was dropped with no word unless it was marked
(1 of 263 was, and the mark only kept its empty heading), and a missing return
was a line in the log.
"""

from __future__ import annotations

import asyncio
import copy
import json
import types

import pytest

from agent.effects.mock import MockEffects
from agent.errors import FlowRuntimeError, MissingReturnError, MissingSectionError
from agent.flow_lint import (
    check_presence,
    check_section_absence,
)
from agent.loader import assemble_returns
from agent.models import FlowDefinition, Section, TurnDefinition
from agent.runtime import _fit_step_keys, _fit_tail_sections, execute_flow
from agent.turn_renderer import TurnRenderer
from tests.conftest import REPO_ROOT, blanks

_GO = {"type": "instruction", "literal": "go", "required": True}


def _turn(*sections: dict, shape: str = "prose", response: dict | None = None) -> dict:
    return {
        "response_shape": shape,
        "sections": [*sections, _GO],
        "transitions": {"default": "done", "no_answer": "done"},
        "response": response or {},
        "retries": 0,
    }


def _flow(turn: dict, **over) -> dict:
    return {
        "flow": "probe",
        "context_tier": "session_task",
        "entry": "ask",
        "steps": {
            "ask": {
                "action": "inference",
                "context": {"optional": ["x"]},
                "turn": turn,
            },
            "done": {"action": "noop", "terminal": True, "status": "done"},
        },
        **over,
    }


def _ref(key: str = "context.x", **over) -> dict:
    return {"type": "evidence", "ref": {"$ref": key}, **over}


def _namespaces(**context) -> dict:
    return {
        "input": {},
        "context": context,
        "meta": {"flow_name": "probe", "step_id": "ask"},
    }


def _render(section: dict, **context) -> str:
    turn = TurnDefinition.model_validate(_turn(section))
    return TurnRenderer(REPO_ROOT / "prompts").render(turn, _namespaces(**context))


# ── the declaration ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    "declared, ok",
    [
        ({"required": True}, True),
        ({"absent_means": "no earlier attempt exists on a first try"}, True),
        ({}, False),
        ({"required": False}, False),
        ({"absent_means": "  "}, False),
        ({"required": True, "absent_means": "nothing was found"}, False),
    ],
)
def test_a_section_declares_exactly_one(declared, ok):
    section = _ref(**declared)
    if ok:
        Section.model_validate(section)
    else:
        with pytest.raises(ValueError):
            Section.model_validate(section)
    findings = check_section_absence({"probe": _flow(_turn(section))})
    assert [r.level for r in findings] == ([] if ok else ["ERROR"])
    if not ok:
        assert (findings[0].flow, findings[0].step) == ("probe", "ask")
        assert "context.x" in findings[0].message


def test_an_undecided_absence_is_a_warning():
    section = _ref(absent_means="UNDECIDED: does a run without x make sense?")
    (finding,) = check_section_absence({"probe": _flow(_turn(section))})
    assert finding.level == "WARNING"
    assert finding.check == "section_absence_undecided"
    assert "context.x" in finding.message
    assert "does a run without x make sense?" in finding.message


# ── the renderer ─────────────────────────────────────────────────────


@pytest.mark.parametrize("value", [None, "", " \n", [], {}, {"body": "", "name": "f"}])
def test_an_empty_required_section_fails_naming_where(value):
    with pytest.raises(MissingSectionError) as e:
        _render(_ref(required=True, title="Search results"), x=value)
    err = e.value
    assert isinstance(err, FlowRuntimeError)
    assert (err.flow, err.step, err.key) == ("probe", "ask", "context.x")
    for named in ("probe", "ask", "Search results", "context.x"):
        assert named in str(err)


def test_a_missing_key_fails_a_required_section():
    with pytest.raises(MissingSectionError):
        _render(_ref(required=True))


@pytest.mark.parametrize("value", [0, False])
def test_a_falsy_value_is_not_an_absence(value):
    assert f"\n{value}\n" in _render(_ref(required=True), x=value)


@pytest.mark.parametrize("value", [None, ""])
def test_a_stated_absence_is_left_out(value):
    prompt = _render(_ref(absent_means="none was found", title="Hits"), x=value)
    assert "Hits" not in prompt and "none was found" not in prompt
    assert prompt == _render(_GO).replace("go\n\ngo", "go")


def test_a_required_template_that_renders_to_nothing_fails():
    """patch/change_spec is nothing but `{input.change_spec}`."""
    section = {"type": "problem", "template": "patch/change_spec", "required": True}
    with pytest.raises(MissingSectionError) as e:
        turn = TurnDefinition.model_validate(_turn(section))
        TurnRenderer(REPO_ROOT / "prompts").render(turn, blanks())
    assert e.value.key == "patch/change_spec"


def test_a_required_dynamic_template_with_no_name_fails():
    """The b75 run: the pre_compute that names the template never ran, and the
    instruction of every patch turn was dropped."""
    section = {"type": "instruction", "template": {"$ref": "context.x"}}
    with pytest.raises(MissingSectionError) as e:
        _render({**section, "required": True})
    assert e.value.key == "context.x"


# ── the runtime ──────────────────────────────────────────────────────


async def _noop(step_input):
    from agent.models import StepOutput

    return StepOutput()


def _run(flow: dict, effects, actions: dict | None = None, **inputs):
    return asyncio.run(
        execute_flow(
            FlowDefinition.model_validate(flow),
            inputs,
            {"noop": _noop, **(actions or {})},
            effects=effects,
        )
    )


def test_the_step_fails_before_the_model_is_asked():
    effects = MockEffects(inference_responses=["never sent"])
    with pytest.raises(MissingSectionError, match="probe.*ask.*context.x"):
        _run(_flow(_turn(_ref(required=True))), effects)
    assert effects.calls_to("run_inference") == []


def test_an_action_that_renders_its_own_turn_keeps_the_typed_error():
    """patch's rewrite_symbol renders its turn inside an action, whose errors
    the runtime re-raises as a plain FlowRuntimeError."""
    from agent.actions.ast_actions import _render_wrapper_turn

    async def wrapper(step_input):
        _render_wrapper_turn(step_input, "unused")

    flow = _flow(_turn(_ref(required=True)))
    flow["steps"]["ask"]["action"] = "wrapper"
    with pytest.raises(MissingSectionError) as e:
        _run(flow, MockEffects(), {"wrapper": wrapper})
    assert (e.value.flow, e.value.step) == ("probe", "ask")


@pytest.mark.asyncio
async def test_measuring_a_fitted_section_does_not_fail_it():
    """Fitting renders the prompt with the value taken out, to measure the
    rest; a section that is empty only there has not lost anything."""

    class _Small(MockEffects):
        async def cache_health(self):
            return {"nCtxSeq": 16384}

        async def token_count(self, texts, model=""):
            return [len(t) // 4 for t in texts]

    text = "".join(f"line {i}\n" for i in range(40_000))
    turn = TurnDefinition.model_validate(_turn(_ref(required=True, fit="tail")))
    ns = _namespaces(x=text)
    await _fit_tail_sections(turn, ns, _Small(), {}, "ask")
    assert 0 < len(ns["context"]["x"]) < len(text)

    from agent.runtime import _render_for_measuring

    turn = TurnDefinition.model_validate(_turn(_ref(required=True)))
    ns = _namespaces(x=text)
    step = types.SimpleNamespace(fit={"context.x": "tail"})
    await _fit_step_keys(
        step, ns, _Small(), {}, "ask", lambda n: _render_for_measuring(turn, n)
    )
    assert 0 < len(ns["context"]["x"]) < len(text)


@pytest.mark.usefixtures("real_schema_registry")
def test_an_absence_inside_a_write_flow_is_the_cause_its_goal_is_told():
    """create fails inside file_ops for want of the objective: the sub-flow's
    failure, and file_ops' report names the section."""
    from agent.actions.registry import build_action_registry
    from tests.conftest import bare_mission, load_compiled_flow

    mission = bare_mission()
    mission.objective = ""
    effects = MockEffects(mission=mission, inference_responses=["never sent"])
    result = asyncio.run(
        execute_flow(
            load_compiled_flow("file_ops"),
            {
                "mission_id": mission.id,
                "goal_id": "g",
                "target_file_path": "new.py",
                "flow_directive": "Create new.py",
                "working_directory": ".",
            },
            build_action_registry(),
            effects=effects,
            flow_registry={"create": load_compiled_flow("create")},
        )
    )
    report = result.context["directive_report"]
    assert report["status"] == "failed"
    assert "Nothing was written" in report["summary"]
    assert "context.objective_brief" in report["summary"]
    assert effects.calls_to("run_inference") == []


# ── returns ──────────────────────────────────────────────────────────


def _returns(may: bool = False) -> dict:
    """A flow's ``returns`` and ``ends``: an answer when it ends ``done``."""
    brings = {"may_return": {"answer": "none"}} if may else {"returns": ["answer"]}
    return {
        "returns": {"answer": {"type": "string", "from": "context.x"}},
        "ends": {"done": brings},
    }


def _returning(may: bool = False) -> FlowDefinition:
    return FlowDefinition.model_validate(_flow(_turn(_GO), **_returns(may)))


def test_a_missing_required_return_fails():
    with pytest.raises(MissingReturnError) as e:
        assemble_returns(_returning(), "done", {})
    assert isinstance(e.value, FlowRuntimeError)
    assert (e.value.flow, e.value.field, e.value.key) == (
        "probe",
        "answer",
        "context.x",
    )


def test_a_return_that_may_be_absent_is_left_out():
    assert assemble_returns(_returning(may=True), "done", {}) == {}


@pytest.mark.parametrize("value", [False, "", 0, []])
def test_an_empty_return_was_still_returned(value):
    assert assemble_returns(_returning(), "done", {"x": value}) == {"answer": value}


def test_the_flow_fails_at_its_end():
    with pytest.raises(MissingReturnError, match="answer"):
        _run(_flow(_turn(_GO), **_returns()), MockEffects())


def test_lint_sees_a_return_no_path_provides():
    """A required return is a required key of every step that ends the flow."""

    def lost(flow: dict) -> list:
        found = check_presence({"probe": flow})
        return [f for f in found if f.check == "return_unproved"]

    flow = _flow(_turn(_GO), **_returns())
    (finding,) = lost(flow)
    assert (finding.level, finding.step) == ("ERROR", "done")
    assert "answer" in finding.message

    published = copy.deepcopy(flow)
    published["steps"]["ask"]["publishes"] = ["x"]
    assert lost(published) == []
    given = _flow(_turn(_GO), **_returns(), input={"required": ["x"]})
    assert lost(given) == []
    assert lost(_flow(_turn(_GO), **_returns(True))) == []


# ── the shipped flows ────────────────────────────────────────────────


def test_every_shipped_section_declares_what_its_absence_is():
    flows = json.loads((REPO_ROOT / "flows" / "compiled.json").read_text())
    errors = [r for r in check_section_absence(flows) if r.level == "ERROR"]
    assert errors == [], "\n".join(map(str, errors))


def test_a_prose_turns_envelope_is_never_required():
    """A prose turn has no envelope, so a required one could never render."""
    flows = json.loads((REPO_ROOT / "flows" / "compiled.json").read_text())
    wrong = [
        f"{name}.{step}"
        for name, flow in flows.items()
        for step, sd in (flow.get("steps") or {}).items()
        if (sd.get("turn") or {}).get("response_shape") == "prose"
        for s in sd["turn"]["sections"]
        if s["type"] == "envelope" and "absent_means" not in s
    ]
    assert wrong == []
