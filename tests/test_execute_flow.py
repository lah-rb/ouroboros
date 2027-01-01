"""execute_flow's own paths that no compiled flow drives in the suite: a
custom action's pre_compute, a sub-flow that raises, and a history snapshot
that fails. Each runs the real runtime on a small hand-built flow."""

from __future__ import annotations

import pytest

from agent.effects.mock import MockEffects
from agent.models import FlowDefinition, StepDefinition, StepInput, StepOutput
from agent.runtime import execute_flow


def _goto(target: str) -> dict:
    return {"type": "rule", "rules": [{"condition": "true", "transition": target}]}


def _done(status: str = "done") -> StepDefinition:
    return StepDefinition(action="noop", terminal=True, status=status)


async def _noop(step_input: StepInput) -> StepOutput:
    return StepOutput(result={})


@pytest.mark.asyncio
async def test_a_custom_action_steps_pre_compute_reaches_the_action():
    """b75: pre_compute was declared on patch.rewrite_symbol (a custom action,
    rewrite_symbol_turn) and silently ignored, so its call_graph_block and
    kind_instruction_template keys vanished from the rendered prompts. The
    inference paths run pre_compute themselves; a custom action gets it only
    from the runtime, before dispatch. Three compiled steps depend on that
    (patch.rewrite_symbol, interact.run_acceptance_checks,
    ops_task.run_checks)."""
    seen: list[dict] = []

    async def record(step_input: StepInput) -> StepOutput:
        seen.append(dict(step_input.context))
        return StepOutput(result={})

    flow = FlowDefinition(
        flow="t_pre_compute",
        entry="act",
        input={"required": ["target"]},
        steps={
            "act": StepDefinition(
                action="record",
                pre_compute=[
                    {
                        "formatter": "extract_field",
                        "output_key": "kind_block",
                        "params": {
                            "source": {"$ref": "input.target"},
                            "field": "kind",
                        },
                    }
                ],
                resolver=_goto("done"),
            ),
            "done": _done(),
        },
    )

    result = await execute_flow(
        flow,
        {"target": {"kind": "function"}},
        {"record": record, "noop": _noop},
        effects=MockEffects(),
    )

    assert result.status == "done"
    assert [ctx.get("kind_block") for ctx in seen] == ["function"]


def _parent_running(child: str) -> FlowDefinition:
    """A parent whose sub-flow step routes on the failed result's shape: the
    status and the error text, as a parent routing on a child's failure
    does."""
    return FlowDefinition(
        flow="t_parent",
        entry="run_child",
        steps={
            "run_child": StepDefinition(
                action="flow",
                flow=child,
                input_map={},
                resolver={
                    "type": "rule",
                    "rules": [
                        {
                            "condition": "result.status == 'failed' "
                            "and 'child_boom' in result.failure.message",
                            "transition": "contained",
                        },
                        {"condition": "true", "transition": "not_contained"},
                    ],
                },
            ),
            "contained": _done("contained"),
            "not_contained": _done("not_contained"),
        },
    )


def _child(required: list[str]) -> FlowDefinition:
    return FlowDefinition(
        flow="t_child",
        entry="boom",
        input={"required": required},
        steps={
            "boom": StepDefinition(action="explode", resolver=_goto("end")),
            "end": _done(),
        },
    )


@pytest.mark.parametrize(
    "required, error_text",
    [
        pytest.param([], "child_boom", id="its_action_raises"),
        # A sub-flow's input_map drifting from the child's declared inputs:
        # _validate_inputs refuses the child at its start.
        pytest.param(["child_boom_input"], "child_boom_input", id="input_missing"),
    ],
)
@pytest.mark.asyncio
async def test_a_sub_flow_that_raises_is_a_failed_step_of_its_parent(
    required, error_text
):
    """The containment boundary between nested flows (file_ops ->
    diagnose_issue -> escalate): a child that raises becomes the parent
    step's result {"status": "failed", "failure": ...}, and the parent routes
    on it. Re-raising would end the whole parent flow (and the mission
    cycle); a drifted result shape would send the parent down its default
    edge."""

    async def explode(step_input: StepInput) -> StepOutput:
        raise RuntimeError("child_boom from the action")

    child = _child(required)
    result = await execute_flow(
        _parent_running(child.flow),
        {},
        {"explode": explode, "noop": _noop},
        effects=MockEffects(),
        flow_registry={child.flow: child},
    )

    assert result.status == "contained"
    assert result.steps_executed == ["run_child", "contained"]
    assert any(error_text in o for o in result.observations), result.observations


class _SnapshotFails(MockEffects):
    """An effects whose history store fails on every snapshot."""

    def __init__(self) -> None:
        super().__init__()
        self.snapshots: list[str] = []

    async def history_checkpoint(self, source: str, trigger: str, ctx: dict):
        self.snapshots.append(trigger)
        raise OSError("history store unwritable")


@pytest.mark.asyncio
async def test_a_failed_history_snapshot_does_not_fail_the_step():
    """The runtime snapshots the workspace at every step end. A git or disk
    error there is logged, never raised: LocalEffects.history_checkpoint
    catches nothing itself, so without the runtime's guard one bad snapshot
    would fail every step of every flow."""
    flow = FlowDefinition(
        flow="t_snapshot",
        entry="first",
        steps={
            "first": StepDefinition(action="noop", resolver=_goto("second")),
            "second": StepDefinition(action="noop", resolver=_goto("done")),
            "done": _done(),
        },
    )
    effects = _SnapshotFails()

    result = await execute_flow(flow, {}, {"noop": _noop}, effects=effects)

    assert result.status == "done"
    assert effects.snapshots == ["first", "second", "done"]
