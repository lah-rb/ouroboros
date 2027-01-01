"""Stage S2 of the flow contract: how a failure goes through a flow.

A step that could not do its job says so, and the flow goes on only where it
says where (`on_failed`); else it fails too, with the same cause."""

from __future__ import annotations

import asyncio

import pytest

from agent.effects.mock import MockEffects
from agent.errors import StepFailedError
from agent.flow_lint import check_failure_rules
from agent.loop import _resolve_tail_call
from agent.models import FlowDefinition, StepOutput
from agent.runtime import execute_flow
from tests.conftest import compiled_flows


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


# ── the cause ────────────────────────────────────────────────────────


async def _slip(given):
    raise ValueError("the boot was wet")


CALL = {"action": "flow", "flow": "shed", "resolver": _rule("done")}
KEPT = {"on_failed": {**ON["on_failed"], "cause": "why"}}


def test_a_failure_says_where_it_happened():
    with pytest.raises(StepFailedError) as error:
        _run(_flow(go=DIG, **ENDS))
    cause = error.value.failure
    assert (cause.flow, cause.step, cause.via) == ("yard", "go", ())
    assert (cause.kind, cause.message) == ("action", "the spade broke")


def test_a_cause_goes_through_every_parent_as_it_is():
    """Two flows up it is still the first step's, with the way it came."""
    shed = _flow("shed", go=DIG, **ENDS)
    barn = _flow("barn", call=CALL, **ENDS)
    ask = {"action": "flow", "flow": "barn", "resolver": _rule("done"), **KEPT}
    why = _run(_flow(ask=ask, **ENDS), barn, shed).context["why"]
    assert (why.flow, why.step, why.message) == ("shed", "go", "the spade broke")
    assert why.via == ("barn.call", "yard.ask")


def test_a_flow_that_ends_failed_gives_the_cause_of_its_last_failed_step():
    sweep = {"action": "noop", "resolver": _rule("stop")}
    dig = {**DIG, "on_failed": {"to": "sweep", "because": "the yard is swept"}}
    steps = {"go": dig, "sweep": sweep, "stop": _end("failed"), "done": _end()}
    result = _run(_flow(**steps))
    assert result.status == "failed"
    assert result.failure.message == "the spade broke"


def test_a_failed_ending_no_step_failed_before_speaks_for_itself():
    result = _run(_flow(stop=_end("failed", description="no spade in the shed")))
    assert result.failure.message == "no spade in the shed"
    assert _run(_flow(**ENDS)).failure is None


@pytest.mark.parametrize("raised", [True, False])
def test_an_exception_is_a_cause_too(raised):
    shed = _flow("shed", go=DIG, **ENDS)
    if raised:
        shed = _flow("shed", go={"action": "slip", "terminal": True, "status": "x"})
    yard = _flow(ask={**CALL, **KEPT}, **ENDS)
    why = _run(yard, shed, slip=_slip).context["why"]
    assert ("the boot was wet" in why.message) is raised
    assert (why.kind, why.flow, why.via) == ("action", "shed", ("yard.ask",))


def test_a_rule_asks_for_the_key_of_the_cause_and_keeps_it():
    async def frost(given):
        return StepOutput.failed("action", "the ground is frozen", key="ground")

    rule = {
        "condition": "result.failed == true and result.failure.key == 'ground'",
        "transition": "wait",
        "cause": "frozen",
    }
    shed = _flow("shed", go={**DIG, "action": "frost"}, **ENDS)
    rules = {"type": "rule", "rules": [rule, *_rule("done")["rules"]]}
    yard = _flow(ask={**CALL, **KEPT, "resolver": rules}, wait=_end("later"), **ENDS)
    held = _run(yard, shed, frost=frost)
    assert held.status == "later" and "why" not in held.context
    assert held.context["frozen"].message == "the ground is frozen"
    # Another failure is not that rule's.
    other = _run(yard, _flow("shed", go=DIG, **ENDS))
    assert other.status == "patched" and "frozen" not in other.context


def test_a_cause_is_gone_once_its_step_does_its_job():
    async def second_try(given, tries=[]):
        tries.append(1)
        if len(tries) == 1:
            return StepOutput.failed("action", "the spade broke")
        return StepOutput()

    on = {"on_failed": {"to": "again", "because": "once more", "cause": "why"}}
    again = {"action": "noop", "resolver": _rule("go")}
    go = {**DIG, "action": "second_try", **on}
    result = _run(_flow(go=go, again=again, **ENDS), second_try=second_try)
    assert result.status == "success" and "why" not in result.context


# ── how a flow ended ─────────────────────────────────────────────────


@pytest.mark.parametrize("end", [{"terminal": True}, {"tail_call": {"flow": "x"}}])
def test_an_ending_has_a_status(end):
    with pytest.raises(ValueError, match="status"):
        FlowDefinition.model_validate(_flow(stop={"action": "noop", **end}))


def _handed(**takes) -> dict:
    """What a tail call from an ending ``dug`` hands a flow that takes this."""
    call = {"flow": "barn", "input_map": {"n": 1}}
    yard = _flow(stop={"action": "noop", "status": "dug", "tail_call": call})
    flows = {f["flow"]: f for f in (yard, {**_flow("barn", **ENDS), "input": takes})}
    made = {n: FlowDefinition.model_validate(f) for n, f in flows.items()}
    return _resolve_tail_call(_run(yard), made["yard"], made).inputs


def test_the_next_flow_hears_how_the_last_one_ended():
    assert _handed(required=["n"], optional=["last_status"])["last_status"] == "dug"
    assert _handed(required=["n"]) == {"n": 1}


def test_the_ending_of_a_child_is_the_one_its_step_declares():
    """patch ended 'success' by its step and 'failed' by its action's result;
    the result won."""

    async def says(given):
        return StepOutput(result={"status": "lost"})

    shed = _flow("shed", stop=_end("found", action="says"))
    rules = _rule(("result.status == 'found'", "done"), "patch")
    yard = _flow(go={**CALL, **ON, "resolver": rules}, **ENDS)
    assert _run(yard, shed, says=says).status == "success"


def test_a_gates_no_is_not_a_failure():
    """A gate that did its job and found the work wanting is not one that could
    not run."""
    flows = compiled_flows()
    for gate in ("quality_gate", "curate_gate", "extract_gate", "research_gate"):
        assert flows[gate]["steps"]["gate_fail"]["status"] == "rejected"


def test_a_walk_that_wrote_no_file_ends_failed():
    """finalize's step said success over it."""
    steps = compiled_flows()["patch"]["steps"]
    assert steps["finalize"]["on_failed"]["to"] == "nothing_changed"
    assert steps["nothing_changed"]["status"] == "failed"


# ── what a flow hands back ───────────────────────────────────────────


def _shed(status: str, **ends) -> dict:
    """A flow that ends with this status holding ``depth`` and ``mud``."""
    go = {"action": "fill", "publishes": ["depth", "mud"], "resolver": _rule("stop")}
    returns = {n: {"type": "int", "from": f"context.{n}"} for n in ("depth", "soil")}
    return {
        **_flow("shed", go=go, stop=_end(status)),
        "returns": returns,
        "ends": ends,
    }


async def _fill(given):
    return StepOutput(context_updates={"depth": 0, "mud": 2})


def _asks(**lists) -> dict:
    return _flow(go={**CALL, **ON, **lists}, **ENDS)


def test_a_parent_takes_what_the_ending_brings_and_nothing_else():
    shed = _shed("success", success={"returns": ["depth"]})
    took = _run(_asks(publishes=["depth"]), shed, fill=_fill)
    assert took.context["depth"] == 0
    # ``mud`` stands in the child's context and is not returned.
    asked = _asks(publishes=["depth"], may_publish={"mud": "no rain"})
    assert "mud" not in _run(asked, shed, fill=_fill).context


def test_each_ending_brings_its_own():
    ends = {"success": {"returns": ["depth"]}, "dry": {}}
    asked = _asks(may_publish={"depth": "the ground was dry"})
    assert "depth" in _run(asked, _shed("success", **ends), fill=_fill).context
    assert "depth" not in _run(asked, _shed("dry", **ends), fill=_fill).context


def test_a_failed_ending_brings_what_it_lists():
    asked = _asks(may_publish={"depth": "nobody dug"})
    shed = _shed("failed", failed={"returns": ["depth"]})
    result = _run(asked, shed, fill=_fill)
    assert (result.status, result.context["depth"]) == ("patched", 0)


def test_an_ending_without_what_it_promises_is_a_failure_of_the_step():
    shed = _shed("success", success={"returns": ["soil"]})
    asked = _asks(**{"on_failed": KEPT["on_failed"]})
    why = _run(asked, shed, fill=_fill).context["why"]
    assert (why.kind, why.flow, why.key) == ("contract", "shed", "context.soil")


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


def test_a_cause_that_is_kept_is_read():
    call = {**CALL, **KEPT}
    assert _faults(_flow(go=call, **ENDS), SHED) == ["cause_unread"]
    told = _end("patched", context={"required": ["why"]})
    assert _faults(_flow(go=call, done=_end(), patch=told), SHED) == []


def test_an_ending_does_not_write_what_the_loop_hands_over():
    back = {"flow": "shed", "input_map": {"last_status": "success"}}
    end = {"action": "noop", "status": "success", "tail_call": back}
    assert _faults(_flow(stop=end), SHED) == ["last_status_written"]
