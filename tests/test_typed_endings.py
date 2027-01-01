"""Stage S2 of the flow contract: how a failure goes through a flow.

A step that could not do its job says so, and the flow goes on only where it
says where (`on_failed`); else it fails too, with the same cause."""

from __future__ import annotations

import asyncio

import pytest

from agent.effects.mock import MockEffects
from agent.errors import StepFailedError
from agent.flow_lint import check_failure_rules
from agent.models import FlowDefinition, StepOutput
from agent.runtime import execute_flow


def _rule(*rules) -> dict:
    """Rules from (condition, step) pairs; a bare step is the catch-all."""
    pairs = [("true", r) if isinstance(r, str) else r for r in rules]
    return {
        "type": "rule",
        "rules": [{"condition": c, "transition": t} for c, t in pairs],
    }


def _end(status: str = "success", **more) -> dict:
    return {"action": "noop", "terminal": True, "status": status, **more}


def _flow(name: str = "yard", **steps) -> dict:
    return {
        "flow": name,
        "context_tier": "session_task",
        "entry": next(iter(steps)),
        "steps": steps,
    }


async def _noop(given):
    return StepOutput()


async def _dig(given):
    return StepOutput.failed("action", "the spade broke", result={"depth": 3})


def _run(*flows: dict, **actions):
    made = {f["flow"]: FlowDefinition.model_validate(f) for f in flows}
    return asyncio.run(
        execute_flow(
            made[flows[0]["flow"]],
            {},
            {"noop": _noop, "dig": _dig, **actions},
            effects=MockEffects(),
            flow_registry=made,
        )
    )


DIG = {"action": "dig", "resolver": _rule("done")}
ON = {"on_failed": {"to": "patch", "because": "the hole is filled in"}}
ENDS = {"done": _end(), "patch": _end("patched")}


# ── where a failure goes ─────────────────────────────────────────────


def test_a_catch_all_does_not_take_a_failure():
    with pytest.raises(StepFailedError, match="the spade broke"):
        _run(_flow(go=DIG, **ENDS))


def test_a_failure_goes_where_the_step_sends_it():
    assert _run(_flow(go={**DIG, **ON}, **ENDS)).status == "patched"


def test_a_rule_with_a_condition_is_asked_first():
    deep = {**DIG, **ON, "resolver": _rule(("result.depth == 3", "done"), "patch")}
    assert _run(_flow(go=deep, **ENDS)).status == "success"


def test_what_did_not_fail_does_not_go_there():
    fine = {"action": "noop", "resolver": _rule("done"), **ON}
    assert _run(_flow(go=fine, **ENDS)).status == "success"


@pytest.mark.parametrize("on, status", [({}, None), (ON, "patched")])
@pytest.mark.parametrize("child", ["raised", "ended failed"])
def test_a_sub_flow_that_failed_is_a_failure_of_the_step(child, on, status):
    shed = _flow("shed", go=DIG, **ENDS)
    if child == "ended failed":
        shed = _flow("shed", stop=_end("failed"))
    call = {"action": "flow", "flow": "shed", "resolver": _rule("done"), **on}
    yard = _flow(go=call, **ENDS)
    if status:
        assert _run(yard, shed).status == status
    else:
        with pytest.raises(StepFailedError):
            _run(yard, shed)


def test_a_reason_is_given():
    with pytest.raises(ValueError, match="because"):
        FlowDefinition.model_validate(
            _flow(go={**DIG, "on_failed": {"to": "patch", "because": ""}}, **ENDS)
        )


# ── what the linter asks ─────────────────────────────────────────────


def _faults(*flows: dict) -> list[str]:
    return [r.check for r in check_failure_rules({f["flow"]: f for f in flows})]


SHED = _flow("shed", stop=_end())


@pytest.mark.parametrize(
    "rules, on, faults",
    [
        (["done"], {}, ["failure_unruled"]),
        ([("result.status == 'success'", "done"), "done"], {}, ["failure_unruled"]),
        ([("result.status == 'failed'", "patch"), "done"], {}, []),
        ([("result.failed == true", "patch"), "done"], {}, []),
        (["done"], ON, []),
    ],
)
def test_a_step_that_runs_a_flow_has_a_rule_for_its_failure(rules, on, faults):
    call = {"action": "flow", "flow": "shed", "resolver": _rule(*rules), **on}
    assert _faults(_flow(go=call, **ENDS), SHED) == faults


def test_a_step_that_cannot_fail_has_none():
    fine = {"action": "noop", "resolver": _rule("done"), **ON}
    assert _faults(_flow(go=fine, **ENDS)) == ["on_failed_unneeded"]
