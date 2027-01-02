"""A mission that gets no functional goals is planned again from its design, and that
had no end: each cycle asked three times and handed back to the controller, which
planned again. After three failed cycles in a row the mission parks with the cause
(operator, 2027-01-01), as it does on a file no round could write.

The controller and the planning flow run one after the other as the loop runs them."""

import asyncio

import pytest

from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult
from agent.loop import FlowTailCall, _resolve_tail_call
from agent.models import FlowDefinition
from agent.persistence.models import PARKED_NOTE
from agent.runtime import execute_flow, init_renderers
from agent.smoke.project import FILES, STATES
from tests.conftest import REPO_ROOT, compiled_flows

GOALS = """```json
{"goals": [{"headline": "`due` lists the dry plots",
"pass_criteria": "The dry plots are printed, one a line."}]}
```"""


class _Planner(MockEffects):
    """Answers each request for the functional goals with the next reply, and with
    the last one from then on."""

    def __init__(self, mission, *replies: str):
        super().__init__(files=dict(FILES), mission=mission)
        self.replies, self.asked = list(replies), 0

    async def run_inference(self, prompt, config_overrides=None, **_):
        text = ""
        if "goal decomposition" in prompt:
            self.asked += 1
            text = self.replies[min(self.asked, len(self.replies)) - 1]
        return InferenceResult(text=text, tokens_generated=len(text), finished=True)


@pytest.fixture(scope="module")
def flows():
    init_renderers(str(REPO_ROOT / "prompts"))
    return {
        name: FlowDefinition.model_validate(flow)
        for name, flow in compiled_flows().items()
        if "steps" in flow
    }


@pytest.fixture
def mission():
    mission = STATES["testing"].mission()
    mission.goals = []
    return mission


def _run(flows, effects, mission):
    """Until the mission has goals or stops: (planning cycles, the last status)."""
    entry, inputs, cycles = "mission_control", {"mission_id": mission.id}, 0
    for _ in range(40):
        flow = flows[entry]
        result = asyncio.run(
            execute_flow(
                flow,
                inputs,
                build_action_registry(),
                effects=effects,
                flow_registry=flows,
            )
        )
        cycles += entry == "design_and_plan"
        after = _resolve_tail_call(result, flow, flows)
        if mission.goals or not isinstance(after, FlowTailCall):
            return cycles, result.status
        entry, inputs = after.target_flow, after.inputs
    raise AssertionError(f"still planning after {cycles} cycles")


def _parked(mission) -> list[str]:
    return [n.content for n in mission.notes if n.content.startswith(PARKED_NOTE)]


def test_a_mission_that_gets_no_goals_parks_with_the_cause(flows, mission):
    effects = _Planner(mission, "I would rather not.")
    assert _run(flows, effects, mission) == (3, "blocked")
    assert effects.asked == 9  # each cycle asks three times
    assert mission.status == "paused" and mission.goals == []
    (said,) = _parked(mission)
    assert "3 planning rounds" in said and "I would rather not." in said

    # `mission resume` buys one round, as it does for a file.
    mission.status = "active"
    assert _run(flows, effects, mission) == (1, "blocked")
    assert mission.status == "paused" and len(_parked(mission)) == 2


def test_only_failures_in_a_row_count(flows, mission):
    effects = _Planner(mission, *[""] * 6, GOALS, "")
    assert _run(flows, effects, mission)[0] == 3
    assert "`due` lists the dry plots" in [g.description for g in mission.goals]
    assert mission.status == "active" and not _parked(mission)

    mission.goals = []
    assert _run(flows, effects, mission) == (3, "blocked")


def test_a_plan_made_from_the_design_there_is_has_its_files(flows, mission):
    """The design came to the goals only from the step that had just parsed it, so a
    second round planned the functional goals alone: no file was ever to be built, and
    nothing was to start."""
    effects = _Planner(mission, *[""] * 3, GOALS)
    assert _run(flows, effects, mission)[0] == 2
    planned = {
        f for g in mission.goals if g.type == "structural" for f in g.associated_files
    }
    assert planned == {*mission.architecture.canonical_files(), "plots.json"}
    assert "Program starts cleanly" in " ".join(g.description for g in mission.goals)
