"""A test file that is red at the gate fails it, whatever the model's summary says,
and the goal it becomes can be settled on either side: the program is corrected, or the
test is (operator, 2027-01-01: "as long as the fix ensures that the diagnosis has a path
for test correction and code correction, this looks like the right shape").

The two routes are run on a real workspace with the compiled flows: the real pytest and
history, a scripted model, and no terminal."""

import asyncio
import json

import pytest

from agent.actions.mission_actions import (
    _GATE_GOAL_REOPEN_CEILING,
    action_harvest_quality_findings,
)
from agent.actions.refinement_actions import action_apply_quality_gate_results
from agent.actions.registry import build_action_registry
from agent.actions.stale_tests import action_run_stale_tests, red_test_finding
from agent.effects.local import LocalEffects
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult, InferenceResult
from agent.loader import load_compiled
from agent.loop import FlowTailCall, _resolve_tail_call
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from agent.runtime import execute_flow, init_renderers
from agent.trace import get_step_context, step_context
from tests.conftest import REPO_ROOT, entered_with, load_compiled_flow

TEST = "tests/test_soup.py"
SIGNATURE = f"red-test:{TEST}"
RED = f"E   assert 30 == 3\n\nFAILED {TEST}::test_salt - assert 30 == 3\n1 failed\n"


def _finding(ran: str = RED) -> dict:
    return red_test_finding(
        TEST, f"python -m pytest {TEST}", "def test_salt(): ...", ran
    )


def _mission(folder="/w") -> MissionState:
    done = [
        GoalRecord(id="salt", description="Salt is weighed", type="functional"),
        GoalRecord(
            id="pot",
            description="soup.py holds the pot",
            type="structural",
            associated_files=["soup.py"],
        ),
    ]
    for goal in done:
        goal.status = "complete"
    return MissionState(
        objective="A recipe book",
        config=MissionConfig(working_directory=str(folder), web_research=False),
        architecture=ArchitectureState(
            run_command="python soup.py",
            creation_order=["soup.py"],
            modules=[ModuleSpec(file="soup.py", responsibility="the pot")],
        ),
        goals=done,
        environment_verified=True,
        tests_verified=True,
    )


def _step(action, effects, inputs=None, **context):
    meta = FlowMeta(flow_name="quality_gate", step_id="x")
    given = {"context": context, "inputs": inputs or {}, "params": {}, "meta": meta}
    return asyncio.run(action(StepInput(**given, effects=effects)))


# ── the runner ───────────────────────────────────────────────────────

LOG = [
    {"changed": [".agent/mission.json"], "first": True},
    {"changed": ["soup.py", TEST], "first": False},
]


class _Pot(MockEffects):
    """Runs the test file with the results given, one a run."""

    def __init__(self, *results: CommandResult):
        files = {"soup.py": "", TEST: "def test_salt(): ...\n"}
        super().__init__(files=files, mission=_mission(), workspace_log=LOG)
        self.results = list(results)

    async def run_command(self, command, working_dir=None, timeout=30):
        if command[0] != "/bin/sh":
            return CommandResult(0, "", "", "")
        return self.results.pop(0)


def _ran(code: int, said: str = "") -> CommandResult:
    return CommandResult(code, said, "", "")


def test_a_red_that_holds_is_a_finding_with_the_test_and_what_it_printed():
    out = _step(action_run_stale_tests, _Pot(_ran(1, RED), _ran(1, RED)))
    (finding,) = out.context_updates["red_tests"]
    assert (finding["signature"], finding["file"]) == (SIGNATURE, TEST)
    assert finding["class"] == "quality"
    for part in (TEST, "def test_salt(): ...", "assert 30 == 3", "python -m pytest"):
        assert part in finding["verification_evidence"]
    assert len(out.context_updates["validation_results"]) == 1


@pytest.mark.parametrize(
    "results",
    [(_ran(1, RED), _ran(0, "1 passed")), (_ran(5, "no tests ran"),)],
    ids=["red once, green again", "a file that holds no test"],
)
def test_what_is_not_red_fails_nothing(results):
    """As the regression sweep does before it reopens a goal, a red is run twice."""
    out = _step(action_run_stale_tests, _Pot(*results))
    assert out.context_updates == {"validation_results": [], "red_tests": []}


def test_a_red_that_does_not_hold_is_said():
    out = _step(action_run_stale_tests, _Pot(_ran(1, RED), _ran(0, "1 passed")))
    assert f"red once, then green: {TEST}" in out.observations


# ── the gate's verdict ───────────────────────────────────────────────

PASS = json.dumps({"verdict": "pass", "blocking_issues": [], "summary": "Fine."})
NAMES_IT = json.dumps(
    {
        "verdict": "fail",
        "blocking_issues": [
            {"issue": "test_salt fails: 30 grams", "class": "functional"},
            {"issue": "The help text misspells `pinch`", "class": "quality"},
        ],
    }
)


@pytest.mark.parametrize("mode", ["completion", "checkpoint"])
@pytest.mark.parametrize("said", [PASS, "I would rather not say.", ""])
def test_no_summary_talks_a_red_test_away(said, mode):
    out = _step(
        action_apply_quality_gate_results,
        MockEffects(),
        {"mode": mode},
        inference_response=said,
        validation_results=[{"name": TEST, "passed": False}],
        red_tests=[_finding()],
    )
    assert out.result["all_passing"] is False and out.result["has_findings"] is True
    assert [
        t["signature"] for t in out.context_updates["quality_results"]["fix_tasks"]
    ] == [SIGNATURE]


def test_the_summarys_own_word_on_the_same_test_is_not_a_second_finding():
    out = _step(
        action_apply_quality_gate_results,
        MockEffects(),
        {"mode": "completion"},
        inference_response=NAMES_IT,
        validation_results=[],
        red_tests=[_finding()],
    )
    tasks = out.context_updates["quality_results"]["fix_tasks"]
    assert [t.get("signature") or t["issue"] for t in tasks] == [
        "The help text misspells `pinch`",
        SIGNATURE,
    ]


def test_the_gate_ends_rejected_over_a_summary_that_passes():
    flow = load_compiled_flow("quality_gate").model_copy(
        update={"entry": "evaluate_results"}
    )
    held = {
        "inference_response": PASS,
        "project_manifest": {"soup.py": ""},
        "validation_results": [],
        "red_tests": [_finding()],
        "terminal_output": "",
    }
    given = {
        "working_directory": "/w",
        "mission_id": "m",
        "mission_objective": "A recipe book",
        "architecture_run_command": "python soup.py",
        "architecture_smoke_command": "",
        "architecture": "",
        "mode": "completion",
        "task_profile": "",
    }
    result = asyncio.run(
        execute_flow(
            entered_with(flow, *held),
            {**given, **held},
            build_action_registry(),
            effects=MockEffects(mission=_mission()),
            flow_registry={},
        )
    )
    assert result.status == "rejected", result.steps_executed
    (task,) = result.returns["quality_results"]["fix_tasks"]
    assert task["signature"] == SIGNATURE and "30 == 3" in task["verification_evidence"]


# ── the goal ─────────────────────────────────────────────────────────


def _harvest(mission, finding):
    results = {"all_passing": False, "fix_tasks": [finding]}
    effects = MockEffects(mission=mission)
    given = {"mission": mission, "quality_results": results}
    return _step(action_harvest_quality_findings, effects, **given)


def test_the_finding_is_a_goal_at_once_and_no_proposal():
    """Admission may find it to be another goal's behaviour and send that goal to a
    play test, which corrects neither side."""
    mission = _mission()
    _harvest(mission, _finding())
    goal = mission.goals[-1]
    assert (goal.type, goal.origin, goal.status) == (
        "quality",
        "quality_gate",
        "incomplete",
    )
    assert (goal.finding_signature, goal.associated_files) == (SIGNATURE, [TEST])
    assert "30 == 3" in goal.verification_evidence and goal.gate_failures == 1
    assert mission.proposals == []


def test_a_test_that_stays_red_opens_its_goal_again_and_then_parks():
    mission = _mission()
    _harvest(mission, _finding())
    goal = mission.goals[-1]
    for n in range(_GATE_GOAL_REOPEN_CEILING):
        goal.status = "complete"
        out = _harvest(mission, _finding(f"{RED}run {n}"))
        assert goal.status == "incomplete" and not out.result.get("blocked")
        assert f"run {n}" in goal.verification_evidence  # what it prints now
    goal.status = "complete"
    out = _harvest(mission, _finding())
    assert out.result["blocked"] is True
    assert TEST in out.context_updates["gate_failure_reason"]
    assert len([g for g in mission.goals if g.finding_signature]) == 1


# ── the two routes ───────────────────────────────────────────────────

SOUP = "def salt():\n    return {}\n"
SALTED = "from soup import salt\n\n\ndef test_salt():\n    assert salt() == {}\n"


class _Kitchen(LocalEffects):
    """A real workspace; the model's replies by step, and what it was shown."""

    def __init__(self, folder, replies: dict[str, str]):
        super().__init__(working_directory=str(folder), history_mode="full")
        self.replies = replies
        self.shown: list[tuple[str, str]] = []

    def _reply(self, prompt: str) -> InferenceResult:
        at = get_step_context() or {}
        step = f"{at.get('flow')}.{at.get('step')}"
        self.shown.append((step, prompt))
        text = self.replies.get(step, "")
        return InferenceResult(text=text, tokens_generated=len(text), finished=True)

    async def run_inference(self, prompt, config_overrides=None, **_):
        return self._reply(prompt)

    async def session_inference(self, session_id, prompt, config_overrides=None, **_):
        return self._reply(prompt)

    async def start_inference_session(self, config=None, *_, **__):
        return "s"

    async def end_inference_session(self, session_id):
        return True

    async def cache_health(self):
        return {"nCtxSeq": 200_000}

    async def token_count(self, texts, *_, **__):
        return [len(t) // 4 for t in texts]


def _concludes(target: str, symbol: str, change: str, flow: str = "file_ops") -> str:
    said = {
        "choice": "conclude",
        "target_file": target,
        "target_symbol": symbol,
        "root_cause": "The book says 3 grams and one of the two says 30.",
        "change_spec": change,
        "kind": "code_fix",
        "related_symbols": [],
        "recommended_flow": flow,
    }
    return f"```json\n{json.dumps(said)}\n```"


def _worked(folder, conclusion: str, rewrite: str, files: dict[str, str]):
    """A red test at the gate, harvested, and its goal worked by the controller until
    it is at the gate again: (the flows that ran with their steps, the effects)."""
    init_renderers(str(REPO_ROOT / "prompts"))
    flows = dict(load_compiled(REPO_ROOT / "flows"))
    controller = flows["mission_control"]
    at_the_gate = controller.steps["idle"].model_copy(
        update={"terminal": True, "tail_call": None, "status": "at the gate"}
    )
    steps = {**controller.steps, "dispatch_quality_gate": at_the_gate}
    flows["mission_control"] = controller.model_copy(update={"steps": steps})
    effects = _Kitchen(
        folder,
        {
            "diagnose_issue.investigate": conclusion,
            "patch.rewrite_symbol": f"```python\n{rewrite}```",
        },
    )
    mission = _mission(folder)
    checks = {"py": {"syntax": ["python", "-m", "py_compile", "{file}"]}}
    ran: list[tuple[str, list[str]]] = []

    async def work():
        await effects.save_mission(mission)
        effects.history_open(mission.id)
        with step_context(mission.id, 1, "file_ops", "write_files"):
            await effects.write_file(".agent/env.json", json.dumps(checks))
            for path, text in files.items():
                await effects.write_file(path, text)
        with step_context(mission.id, 1, "quality_gate", "run_stale_tests"):
            red = await action_run_stale_tests(
                StepInput(context={}, params={}, meta=_GATE, effects=effects)
            )
        (finding,) = red.context_updates["red_tests"]
        held = await effects.load_mission()
        harvest = {"mission": held, "quality_results": {"fix_tasks": [finding]}}
        await action_harvest_quality_findings(
            StepInput(context=harvest, params={}, meta=_GATE, effects=effects)
        )
        entry, inputs = "mission_control", {"mission_id": mission.id}
        for _ in range(12):
            flow = flows[entry]
            result = await execute_flow(
                flow,
                inputs,
                build_action_registry(),
                effects=effects,
                flow_registry=flows,
            )
            ran.append((entry, result.steps_executed))
            after = _resolve_tail_call(result, flow, flows)
            if not isinstance(after, FlowTailCall):
                break
            entry, inputs = after.target_flow, after.inputs
        with step_context(mission.id, 2, "quality_gate", "run_stale_tests"):
            return await action_run_stale_tests(
                StepInput(context={}, params={}, meta=_GATE, effects=effects)
            )

    again = asyncio.run(work())
    return ran, effects, again


_GATE = FlowMeta(flow_name="quality_gate", step_id="run_stale_tests")


@pytest.mark.parametrize("side", ["the program", "the test"])
def test_a_red_test_is_settled_on_the_side_the_diagnosis_names(tmp_path, side):
    files = {"soup.py": SOUP.format(30), TEST: SALTED.format(3)}
    if side == "the program":
        conclusion = _concludes("soup.py", "salt", "Return 3.")
        rewrite, corrected, left = SOUP.format(3), "soup.py", TEST
    else:
        conclusion = _concludes(TEST, "test_salt", "Expect the 30 the book asks for.")
        rewrite, corrected, left = SALTED.format(30).split("\n\n\n")[1], TEST, "soup.py"
    ran, effects, again = _worked(tmp_path, conclusion, rewrite, files)

    worked = [flow for flow, _ in ran if flow != "mission_control"]
    assert worked == ["diagnose_issue", "file_ops"], ran
    controller = [steps for flow, steps in ran if flow == "mission_control"]
    assert controller[0][-2:] == ["quality_sweep_next", "dispatch_quality_fix"]
    assert controller[1][-2:] == ["quality_sweep_next", "dispatch_quality_fix"]
    assert controller[-1][-1] == "dispatch_quality_gate"
    assert not any("admit_proposals" in steps for steps in controller)
    # The side named was corrected, the other left as it was, and the gate's next
    # run of the test is green.
    assert (tmp_path / corrected).read_text() != files[corrected]
    assert (tmp_path / left).read_text() == files[left]
    assert again.result == {"ran": 1, "failed": 0}
    mission = asyncio.run(effects.load_mission())
    assert {g.status for g in mission.goals} == {"complete"}
    assert len(mission.goals) == 3  # and no goal about the test file as a file

    # The diagnosis was shown the test, its source and what it printed, is told that
    # either side may be wrong, and not that the program must match the test.
    seed, *_ = [p for s, p in effects.shown if "## What happened" in p]
    for part in (TEST, "assert salt() == 3", "30 == 3", "correct the test"):
        assert part in seed
    assert "match this interface exactly" not in seed


def test_a_diagnosis_that_finds_nothing_wrong_edits_nothing(tmp_path):
    """It used to send an edit to the code the diagnosis had called right."""
    files = {"soup.py": SOUP.format(30), TEST: SALTED.format(3)}
    conclusion = _concludes("soup.py", "salt", "", flow="retest")
    ran, effects, again = _worked(tmp_path, conclusion, "", files)
    assert [flow for flow, _ in ran if flow != "mission_control"] == ["diagnose_issue"]
    assert {p: (tmp_path / p).read_text() for p in files} == files
    assert again.result == {"ran": 1, "failed": 1}  # the gate finds it again
