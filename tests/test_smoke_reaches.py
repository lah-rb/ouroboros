"""The smoke fails on a unit nothing ran and on a failure no one is told of, and
its made-up answers take a flow every way it can go (agent/flow_smoke.py,
agent/smoke/)."""

from __future__ import annotations

import asyncio
import json

from agent.actions.registry import ActionRegistry, build_action_registry
from agent.effects.mock import MockEffects
from agent.errors import MaxStepsExceeded
from agent.flow_smoke import problems_in
from agent.loader import load_compiled
from agent.models import FlowDefinition, StepOutput
from agent.runtime import execute_flow, watched_steps
from agent.smoke import known
from agent.smoke.effects import Choices, Running, running
from agent.smoke.project import STATES
from agent.smoke.reach import ON_FAILED, SmokeReach, units_named, ways_of
from agent.smoke.replies import replies_to
from agent.smoke.scenes import SCENES
from tests.conftest import REPO_ROOT, load_compiled_flow


def _to(*rules) -> dict:
    """Rules from (condition, step) pairs; a bare step is the catch-all."""
    pairs = [("true", r) if isinstance(r, str) else r for r in rules]
    return {
        "type": "rule",
        "rules": [{"condition": c, "transition": t} for c, t in pairs],
    }


END = {"action": "noop", "terminal": True, "status": "success"}


def _flow(name: str, **steps) -> FlowDefinition:
    return FlowDefinition.model_validate(
        {
            "flow": name,
            "context_tier": "session_task",
            "entry": next(iter(steps)),
            "steps": steps,
        }
    )


async def _noop(given):
    return StepOutput()


async def _dig(given):
    return StepOutput.failed("action", "the spade broke")


async def _fall(given):
    raise RuntimeError("the ladder fell")


def _run(*flows: FlowDefinition) -> tuple[SmokeReach, list[str]]:
    """What a run of the first flow reached, and the smoke's problems with it."""
    registry = ActionRegistry()
    for name, action in (("noop", _noop), ("dig", _dig), ("fall", _fall)):
        registry.register(name, action)
    by_name = {f.flow: f for f in flows}
    reach = SmokeReach()
    with watched_steps(reach), reach.counting(registry):
        try:
            asyncio.run(
                execute_flow(flows[0], {}, registry, max_steps=5, flow_registry=by_name)
            )
        except Exception:  # noqa: BLE001 - what is told of it is under test
            pass
    return reach, problems_in(reach, by_name)


def _calling(child: str, *rules) -> dict:
    return {"action": "flow", "flow": child, "resolver": _to(*rules)}


# ── what fails the smoke ─────────────────────────────────────────────


def test_a_unit_that_nothing_ran_fails():
    away = {"action": "noop", "resolver": _to(("result.soil == true", "dig"), "done")}
    dig = {"action": "dig", "resolver": _to("done")}
    _, (problem,) = _run(_flow("yard", go=away, dig=dig, done=END))
    assert "action dig never ran" in problem and "yard.dig" in problem


def test_an_exception_inside_a_sub_flow_fails_though_its_parent_goes_on():
    go = {**_calling("shed", "done"), "on_failed": {"to": "done", "because": "so"}}
    yard = _flow("yard", go=go, done=END)
    fall = {"action": "fall", "resolver": _to("done")}
    reach, problems = _run(yard, _flow("shed", climb=fall, done=END))
    assert reach.ways["yard", "go", ON_FAILED] == 1
    assert any("shed.climb" in p and "the ladder fell" in p for p in problems)


def test_a_loop_that_meets_its_limit_fails():
    spin = {"action": "noop", "resolver": _to("go")}
    reach, problems = _run(_flow("yard", go=spin, done=END))
    assert MaxStepsExceeded.__name__ in reach.broken["yard", "go"]
    assert len(problems) == 1


def test_a_failure_that_ends_its_flow_with_its_cause_is_told():
    dig = {"action": "dig", "resolver": _to(("result.soil == true", "done"))}
    reach, _ = _run(_flow("yard", go=dig, done=END))
    assert not reach.broken


# ── what is known and waits ──────────────────────────────────────────


def test_what_is_known_is_of_the_flows():
    flows = load_compiled(REPO_ROOT / "flows")
    for name, step in known.BREAKS:
        assert step in flows[name].steps


# ── the answers ──────────────────────────────────────────────────────


def test_each_call_goes_the_way_least_tried_and_wrong_only_when_allowed():
    choices = Choices()
    running.set(Running("yard", "dig"))
    assert [choices.pick("c", ["a", "b"], ("x",)) for _ in range(3)] == ["a", "b", "a"]
    choices.begin(faults=1)
    # Wrong in the same way for the rest of the run, and then no more.
    assert [choices.pick("c", ["a", "b"], ("x",)) for _ in range(2)] == ["x", "x"]
    choices.begin(faults=1)
    assert choices.pick("c", ["a", "b"], ("x",)) == "b"


def test_a_call_goes_wrong_only_in_the_flow_named_and_as_the_script_says():
    choices = Choices()
    yard = Running().then("yard", "go", None, None)
    running.set(yard.then("shed", "climb", None, None))
    choices.pick("c", ["a"], ("x",))
    choices.begin(faults=1, only_in="yard")
    assert choices.pick("c", ["a"], ("x",)) == "a"
    choices.begin(faults=0, script={"yard.go/shed.climb c": "x"})
    assert choices.pick("c", ["a"], ("x",)) == "x"


def test_the_step_within_and_the_step_after_are_told_apart():
    first = Running().then("yard", "go", None, None)
    inside = first.then("shed", "climb", None, None)
    assert inside.within == first
    assert inside.then("shed", "open", None, None).within == first
    assert inside.then("yard", "rest", None, None).within is None


def test_a_menu_is_answered_with_every_option_it_shows():
    turn = load_compiled_flow("deep_search").steps["reflect"].turn
    shown = "## Options\n\n- **search** (argument: `query`) — Look\n- **done** — End"
    replies = replies_to("deep_search", "reflect", turn, None, shown)
    told = [json.loads(r) for r in replies.values()]
    assert [t["choice"] for t in told] == ["search", "done"]
    assert told[0]["query"]


def test_an_example_is_turned_round():
    prompt = (
        '```json\n{"ok": true, "names": ["a"], "kind": "x"}\n```\n"kind": "x" | "y"'
    )
    replies = replies_to("yard", "ask", None, None, prompt).values()
    values = [json.loads(r.split("\n")[1]) for r in replies]
    assert {"ok": False, "names": ["a"], "kind": "x"} in values
    assert {"ok": True, "names": [], "kind": "x"} in values
    assert {"ok": True, "names": ["a"], "kind": "y"} in values


def test_every_state_and_scene_can_be_made():
    flows = load_compiled(REPO_ROOT / "flows")
    for state in STATES.values():
        state.mission()
    for scene in SCENES:
        assert scene.flow in flows and scene.state in STATES


def test_ways_and_units_are_read_from_the_flows():
    dig = {"action": "dig", "resolver": _to(("result.soil == true", "done"), "done")}
    flows = {"yard": _flow("yard", go=dig, done=END)}
    assert units_named(flows) == {
        "action dig": ["yard.go"],
        "action noop": ["yard.done"],
    }
    assert ways_of(flows) == [
        ("yard", "go", "result.soil == true"),
        ("yard", "go", "true"),
    ]


# ── faults it came upon that are not repaired ────────────────────────


def test_a_call_without_a_target_is_told_so():
    """It went on to create a file, which needs a name."""
    effects = MockEffects(mission=STATES["testing"].mission())
    asked = {
        "mission_id": "garden",
        "goal_id": "due",
        "target_file_path": "",
        "flow_directive": "Water the leeks.",
        "working_directory": "/w",
    }
    result = asyncio.run(
        execute_flow(
            flow_def=load_compiled_flow("file_ops"),
            inputs=asked,
            action_registry=build_action_registry(),
            effects=effects,
            flow_registry=load_compiled(REPO_ROOT / "flows"),
        )
    )
    assert result.status == "failed" and "run_create" not in result.steps_executed
    report = result.context["directive_report"]
    assert report["summary"] == "Nothing was written: no target file was named"
