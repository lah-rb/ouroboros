"""Stage S1b of the flow contract: what is declared arrives.

A step returns every key its `publishes` lists, or says why one may be absent
(`may_publish`), or reports a failure. What a step requires is there on every
path on which nothing failed, and what it calls optional is there on some.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.effects.mock import MockEffects
from agent.errors import (
    FlowRuntimeError,
    MissingContextError,
    MissingInputError,
    MissingOutputError,
    StepFailedError,
    UndeclaredOutputError,
)
from agent.models import Failure, FlowDefinition, StepOutput
from agent.runtime import execute_flow


def _rule(*rules: tuple[str, str]) -> dict:
    return {
        "type": "rule",
        "rules": [{"condition": c, "transition": t} for c, t in rules],
    }


ON = _rule(("true", "done"))


def _flow(name: str = "dig", steps: dict | None = None, **act) -> dict:
    """``act`` runs the action ``act`` and ends at ``done``."""
    return {
        "flow": name,
        "context_tier": "session_task",
        "entry": "act",
        "steps": {
            "act": {"action": "act", "resolver": ON, **act},
            **(steps or {}),
            "done": {"action": "noop", "terminal": True, "status": "done"},
            "gave_up": {"action": "noop", "terminal": True, "status": "gave_up"},
        },
    }


async def _noop(step_input):
    return StepOutput()


def _run(flow: dict, act, inputs: dict | None = None, *others: dict, **actions):
    flows = {f["flow"]: FlowDefinition.model_validate(f) for f in (flow, *others)}
    return asyncio.run(
        execute_flow(
            flows[flow["flow"]],
            inputs or {},
            {"noop": _noop, "act": act, **actions},
            effects=MockEffects(),
            flow_registry=flows,
        )
    )


def _returns(updates: dict, failure: Failure | None = None, **result):
    async def act(step_input):
        return StepOutput(result=result, context_updates=updates, failure=failure)

    return act


# ── a listed output ──────────────────────────────────────────────────


@pytest.mark.parametrize("returned", [{}, {"soil": None}], ids=["left out", "None"])
def test_a_listed_output_that_does_not_come_raises(returned):
    with pytest.raises(MissingOutputError) as e:
        _run(_flow(publishes=["soil", "depth"]), _returns({"depth": 2, **returned}))
    assert e.value.identity == ("MissingOutputError", "dig", "act", "soil")
    assert "may_publish" in str(e.value)


@pytest.mark.parametrize("value", ["", [], {}, 0, False])
def test_an_empty_value_is_a_value(value):
    held = _run(_flow(publishes=["soil"]), _returns({"soil": value})).context
    assert held["soil"] == value


def test_an_output_that_may_be_absent_says_why():
    step = {"publishes": ["depth"], "may_publish": {"soil": "the ground is rock"}}
    assert _run(_flow(**step), _returns({"depth": 2})).status == "done"
    assert _run(_flow(**step), _returns({"depth": 2, "soil": 1})).context["soil"] == 1
    with pytest.raises(UndeclaredOutputError):
        _run(_flow(**step), _returns({"depth": 2, "bed": 1}))


@pytest.mark.parametrize(
    "step",
    [
        {"publishes": ["soil"], "may_publish": {"soil": "the ground is rock"}},
        {"may_publish": {"soil": " "}},
    ],
    ids=["in both lists", "no reason"],
)
def test_a_step_that_lists_an_output_wrongly_does_not_load(step):
    with pytest.raises(ValueError, match="soil"):
        FlowDefinition.model_validate(_flow(**step))


# ── a step that failed ───────────────────────────────────────────────

ROCK = Failure(kind="action", message="the spade broke")


def test_a_step_that_reports_a_failure_owes_no_output():
    on = {"to": "done", "because": "there is no soil to see to"}
    result = _run(_flow(publishes=["soil"], on_failed=on), _returns({}, ROCK))
    assert result.status == "done" and "soil" not in result.context


def test_the_resolver_routes_on_a_failure():
    rules = _rule(("result.failed == true", "gave_up"), ("true", "done"))
    flow = _flow(publishes=["soil"], resolver=rules)
    assert _run(flow, _returns({}, ROCK)).status == "gave_up"
    assert _run(flow, _returns({"soil": 1})).status == "done"


def test_a_failure_no_rule_takes_ends_the_flow_with_its_cause():
    rules = _rule(("result.deep == true", "done"))
    with pytest.raises(StepFailedError, match="the spade broke") as e:
        _run(_flow(resolver=rules), _returns({}, ROCK, deep=False))
    assert isinstance(e.value, FlowRuntimeError)


# ── a sub-flow's outputs ─────────────────────────────────────────────


def _parent(**step) -> dict:
    return _flow("yard", action="flow", flow="dig", **step)


def test_a_sub_flow_that_ended_well_owes_what_the_parent_lists():
    child = _flow(may_publish={"soil": "the ground is rock"})
    with pytest.raises(MissingOutputError, match="soil"):
        _run(_parent(publishes=["soil"]), _returns({}), None, child)
    told = _parent(may_publish={"soil": "the ground is rock"})
    assert _run(told, _returns({}), None, child).status == "done"


@pytest.mark.parametrize("raises", [True, False])
def test_a_sub_flow_that_failed_owes_nothing(raises):
    async def act(step_input):
        if raises:
            raise RuntimeError("the spade broke")
        return StepOutput()

    child = _flow()
    child["steps"]["done"]["status"] = "failed"
    rules = _rule(("result.failed == true", "gave_up"), ("true", "done"))
    parent = _parent(publishes=["soil"], resolver=rules)
    assert _run(parent, act, None, child).status == "gave_up"


# ── what a step requires ─────────────────────────────────────────────


def test_a_required_key_that_is_none_is_missing():
    flow = _flow(context={"required": ["soil"]})
    flow["input"] = {"optional": ["soil"]}
    with pytest.raises(MissingContextError) as e:
        _run(flow, _noop, {"soil": None})
    assert e.value.identity == ("MissingContextError", "dig", "act", "soil")


def test_a_required_input_that_is_none_is_missing():
    flow = {**_flow(), "input": {"required": ["soil"]}}
    with pytest.raises(MissingInputError, match="soil"):
        _run(flow, _noop, {"soil": None})
