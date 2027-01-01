"""The parallel step: concurrent child flows under the ownership contract.

Branches are share-nothing workers behind ChildEffects: whole-document
mission writes RAISE, push_note is rewritten as a merge-safe mission op,
sessions are stripped, and a failed branch fills its slot without sinking
siblings. No flow in flows/ uses the step at present; these tests drive it
with synthetic flows.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.extraction_actions import (
    _OCR_CLAIMS,
    release_ocr_keys,
    select_ocr_batch,
)
from agent.effects.child import ChildEffects
from agent.effects.mock import MockEffects
from agent.errors import FlowRuntimeError
from agent.models import FlowDefinition, StepDefinition, StepOutput
from agent.persistence.models import MissionConfig, MissionState
from agent.runtime import execute_flow
from tests.conftest import entered_with


def _leaf(action: str) -> FlowDefinition:
    return FlowDefinition(
        flow=f"{action}_flow",
        entry="work",
        returns={"leaf_out": {"type": "string", "from": "context.leaf_out"}},
        ends={"success": {"may_return": {"leaf_out": "some leaves give none"}}},
        steps={
            "work": StepDefinition(
                action=action,
                description="leaf work",
                resolver={
                    "type": "rule",
                    "rules": [{"condition": "true", "transition": "done"}],
                },
                publishes=["leaf_out"],
            ),
            "done": StepDefinition(
                action="noop", description="end", terminal=True, status="success"
            ),
        },
    )


def _parent(branches: list[dict], publishes: list[str] | None = None) -> FlowDefinition:
    return FlowDefinition(
        flow="parent",
        entry="fan",
        steps={
            "fan": StepDefinition(
                action="parallel",
                description="fan out",
                branches=branches,
                max_parallel=2,
                resolver={
                    "type": "rule",
                    "rules": [{"condition": "true", "transition": "done"}],
                },
                publishes=publishes or [],
            ),
            "done": StepDefinition(
                action="noop", description="end", terminal=True, status="success"
            ),
        },
    )


async def _noop(step_input) -> StepOutput:
    return StepOutput(result={}, observations="noop")


@pytest.mark.asyncio
async def test_branches_run_concurrently_and_fill_slots():
    marks: dict[str, list[float]] = {"a": [], "b": []}

    def _worker(name: str):
        async def act(step_input) -> StepOutput:
            loop = asyncio.get_event_loop()
            marks[name].append(loop.time())
            await asyncio.sleep(0.05)
            marks[name].append(loop.time())
            return StepOutput(
                result={"who": name},
                observations=name,
                context_updates={"leaf_out": name},
            )

        return act

    registry = {"work_a": _worker("a"), "work_b": _worker("b"), "noop": _noop}
    flows = {
        "parent": _parent([{"flow": "work_a_flow"}, {"flow": "work_b_flow"}]),
        "work_a_flow": _leaf("work_a"),
        "work_b_flow": _leaf("work_b"),
    }
    out = await execute_flow(
        flow_def=flows["parent"],
        inputs={},
        action_registry=registry,
        effects=MockEffects(),
        flow_registry=flows,
    )
    assert out.status == "success"
    # Each branch's namespaced result is always published to context.
    assert out.context["work_a_flow_result"]["_status"] == "success"
    assert out.context["work_b_flow_result"]["_status"] == "success"
    # leaf_out is published by BOTH branches — not single-owner, so the
    # runtime must NOT guess a winner; the parent merges explicitly or not
    # at all.
    assert "leaf_out" not in out.context
    # Concurrency: b started before a finished.
    assert marks["b"][0] < marks["a"][1]


@pytest.mark.asyncio
async def test_failed_branch_isolated_and_publish_passthrough():
    async def boom(step_input) -> StepOutput:
        raise RuntimeError("branch down")

    async def ok(step_input) -> StepOutput:
        return StepOutput(
            result={"fine": True},
            observations="ok",
            context_updates={"leaf_out": "survivor"},
        )

    registry = {"work_a": boom, "work_b": ok, "noop": _noop}
    flows = {
        "parent": _parent(
            [{"flow": "work_a_flow"}, {"flow": "work_b_flow"}],
            publishes=["leaf_out"],
        ),
        "work_a_flow": _leaf("work_a"),
        "work_b_flow": _leaf("work_b"),
    }
    out = await execute_flow(
        flow_def=flows["parent"],
        inputs={},
        action_registry=registry,
        effects=MockEffects(),
        flow_registry=flows,
    )
    assert out.context["work_a_flow_result"]["_status"] == "failed"
    assert "error" in out.context["work_a_flow_result"]
    assert out.context["work_b_flow_result"]["_status"] == "success"
    # Single-owner publish: leaf_out came from exactly one branch.
    assert out.context.get("leaf_out") == "survivor"


@pytest.mark.asyncio
async def test_ambient_session_keys_stripped():
    seen: dict = {}

    async def peek(step_input) -> StepOutput:
        seen.update(dict(step_input.inputs or {}))
        return StepOutput(result={}, observations="peek")

    registry = {"work_a": peek, "noop": _noop}
    parent = _parent(
        [
            {
                "flow": "work_a_flow",
                "input_map": {
                    "inference_session_id": {"$ref": "input.inference_session_id"},
                    "payload": {"$ref": "input.payload"},
                },
            }
        ]
    )
    flows = {
        "parent": parent,
        "work_a_flow": entered_with(_leaf("work_a"), "payload"),
    }
    await execute_flow(
        flow_def=entered_with(parent, "inference_session_id", "payload"),
        inputs={"inference_session_id": "sess-1", "payload": "keep"},
        action_registry=registry,
        effects=MockEffects(),
        flow_registry=flows,
    )
    assert seen.get("payload") == "keep"
    assert "inference_session_id" not in seen


# ── ChildEffects contract ─────────────────────────────────────────────


@pytest.mark.asyncio
async def test_child_effects_blocks_owner_writes():
    child = ChildEffects(MockEffects(), branch="b1")
    with pytest.raises(FlowRuntimeError, match="mission ownership"):
        await child.save_mission(object())
    with pytest.raises(FlowRuntimeError, match="mission ownership"):
        await child.push_event(object())


@pytest.mark.asyncio
async def test_child_push_note_rewrites_to_op():
    mission = MissionState(
        objective="t", config=MissionConfig(working_directory="/tmp/x")
    )
    fx = MockEffects(mission=mission)
    child = ChildEffects(fx, branch="ocr_drain")
    ok = await child.push_note(
        content="branch note", category="general", source_flow="ocr_drain"
    )
    assert ok is True
    assert [n.content for n in mission.notes] == ["branch note"]
    # And it went through mission_apply, not save_mission.
    assert fx.calls_to("mission_apply")
    assert not fx.calls_to("save_mission")


@pytest.mark.asyncio
async def test_child_stamps_branch_on_traces():
    class _Ev:
        branch = ""

    class _Parent:
        def __init__(self):
            self.events = []

        async def emit_trace(self, event):
            self.events.append(event)

    parent = _Parent()
    child = ChildEffects(parent, branch="discover_work")
    await child.emit_trace(_Ev())
    assert parent.events[0].branch == "discover_work"


# ── OCR claims ────────────────────────────────────────────────────────


def test_ocr_claims_are_disjoint_and_release():
    bank = {
        f"p{i}": {
            "access_status": "oa_pdf",
            "pdf_path": f"/x/p{i}.pdf",
        }
        for i in range(6)
    }
    _OCR_CLAIMS.clear()
    try:
        first = select_ocr_batch(bank, 4)
        second = select_ocr_batch(bank, 4)
        assert len(first) == 4
        assert set(first).isdisjoint(second)
        assert len(second) == 2  # only the unclaimed remainder
        release_ocr_keys(first)
        third = select_ocr_batch(bank, 6)
        assert set(third) == set(first)  # released keys selectable again
    finally:
        _OCR_CLAIMS.clear()


def _looping(action: str, max_steps: int) -> FlowDefinition:
    return FlowDefinition(
        flow=f"{action}_flow",
        entry="work",
        max_steps=max_steps,
        steps={
            "work": StepDefinition(
                action=action,
                description="never finishes",
                resolver={
                    "type": "rule",
                    "rules": [{"condition": "true", "transition": "work"}],
                },
            ),
        },
    )


@pytest.mark.asyncio
async def test_a_branch_runs_under_its_own_flows_step_ceiling():
    """A branch's ceiling is its flow's max_steps (CUE), as for a sub-flow."""
    calls = {"n": 0}

    async def spin(step_input) -> StepOutput:
        calls["n"] += 1
        return StepOutput(result={}, observations="again")

    flows = {
        "parent": _parent([{"flow": "spin_flow"}]),
        "spin_flow": _looping("spin", max_steps=7),
    }
    out = await execute_flow(
        flow_def=flows["parent"],
        inputs={},
        action_registry={"spin": spin, "noop": _noop},
        effects=MockEffects(),
        flow_registry=flows,
    )
    assert out.context["spin_flow_result"]["_status"] == "failed"
    assert calls["n"] == 7


# ── The linter's parallel-branch rule (flow_lint.check_parallel_branches) ──
#
# No compiled flow runs `action: parallel` today, so the rule's body runs on
# nothing in the repository; these rows are its only exercise.


def _branching(branch: dict) -> dict:
    """A compiled-flow dict: `parent` fans out to `child`, whose steps are
    `branch` (no `child` flow at all when `branch` is empty)."""
    flows = {
        "parent": {
            "flow": "parent",
            "steps": {
                "fan": {"action": "parallel", "branches": [{"flow": "child"}]},
                "done": {"action": "noop", "terminal": True, "status": "done"},
            },
        }
    }
    if branch:
        flows["child"] = {"flow": "child", "steps": branch}
    return flows


@pytest.mark.parametrize(
    "branch, expected",
    [
        pytest.param(
            {"a": {"action": "noop", "terminal": True, "status": "done"}},
            [],
            id="terminal_branch",
        ),
        pytest.param({}, [("ERROR", "not found")], id="branch_flow_missing"),
        pytest.param(
            {"a": {"action": "noop", "tail_call": {"flow": "x"}}},
            [("ERROR", "tail-calls")],
            id="branch_tail_calls",
        ),
        pytest.param(
            {"a": {"action": "harvest_research_findings", "terminal": True}},
            [("WARNING", "mission-mutating")],
            id="branch_mutates_the_mission",
        ),
    ],
)
def test_the_linter_checks_each_parallel_branch(branch, expected):
    from agent.flow_lint import check_parallel_branches

    results = check_parallel_branches(_branching(branch))
    assert [(r.flow, r.step, r.check) for r in results] == [
        ("parent", "fan", "parallel_branches")
    ] * len(expected)
    for r, (level, words) in zip(results, expected):
        assert r.level == level and words in r.message, r.message
