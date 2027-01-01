"""The made-up project the smoke runs on: its files, and its mission at the
points a controller can meet it.

A planner for watering a shared garden's plots. It comes from no mission that
was ever run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from agent.persistence.models import (
    ArchitectureState,
    DataShapeContract,
    DirectiveReport,
    Event,
    FailedAttempt,
    GoalRecord,
    InterfaceContract,
    MissionConfig,
    MissionState,
    ModuleSpec,
    Proposal,
    ProposalRecord,
    ReopenEvent,
    ReopenPair,
    WarningRecord,
)

WHEN = "2026-01-05T08:00:00+00:00"
OBJECTIVE = (
    "A command line planner for watering a shared garden: list the plots, mark "
    "one as watered, and show which are due."
)

# ── the project ──────────────────────────────────────────────────────

PLOTS = '''"""The garden's plots."""

import json
import os

DAYS = 7


class Garden:
    def __init__(self, path):
        self.path = path
        self.plots = json.load(open(path))["plots"]

    def due(self, day):
        return [name for name, plot in self.plots.items() if plot["next"] <= day]

    def water(self, name, day):
        plot = self.plots[name]
        plot["next"] = day + plot["every"]


def describe(name, plot):
    return f"{name}: every {plot['every']} days"
'''
WATER = '''"""Plan the watering of a shared garden."""

import sys

from plots import Garden, describe


def main(argv):
    garden = Garden("plots.json")
    if argv[:1] == ["due"]:
        print("\\n".join(garden.due(3)))
        return 0
    for name, plot in garden.plots.items():
        print(describe(name, plot))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''
TEST_PLOTS = """from plots import Garden


def test_a_dry_plot_is_due():
    assert Garden("plots.json").due(3) == ["beans"]
"""
DATA = {"plots": {"beans": {"every": 2, "next": 1}, "leeks": {"every": 5, "next": 4}}}

FILES = {
    "water.py": WATER,
    "plots.py": PLOTS,
    "plots.json": json.dumps(DATA, indent=2) + "\n",
    "test_plots.py": TEST_PLOTS,
    "README.md": "# Water\n\nRun `python water.py` to see every plot.\n",
    "pyproject.toml": '[project]\nname = "water"\ndependencies = ["pytest"]\n',
}

#: How the project's files are checked, as set_env finds it out.
ENV = {
    "interactive_prompt": "",
    "py": {
        "install_command": ["pip", "install", "-e", "."],
        "test_install_command": ["pip", "install", "pytest"],
        "syntax": ["python", "-m", "py_compile", "{file}"],
        "import": ["python", "-c", "import {module}"],
        "lint": ["ruff", "check", "{file}"],
    },
}
_ENV_FILE = {".agent/env.json": json.dumps(ENV)}


def _architecture() -> ArchitectureState:
    return ArchitectureState(
        import_scheme="flat",
        run_command="python water.py",
        smoke_command="python water.py due",
        modules=[
            ModuleSpec(
                file="plots.py",
                responsibility="Holds the plots and says which are due.",
                defines=["Garden", "describe"],
            ),
            ModuleSpec(
                file="water.py",
                responsibility="The command line.",
                defines=["main"],
                imports_from={"plots.py": ["Garden", "describe"]},
            ),
        ],
        creation_order=["plots.json", "plots.py", "water.py"],
        interfaces=[
            InterfaceContract(
                caller="water.py",
                callee="plots.py",
                symbol="Garden",
                signature="Garden(path)",
            )
        ],
        data_shapes=[
            DataShapeContract(
                file="plots.json",
                consumed_by="plots.py",
                structure='{"plots": {name: {"every": int, "next": int}}}',
            )
        ],
        coherence_criteria=["Every plot in plots.json has a next day."],
    )


# ── the mission ──────────────────────────────────────────────────────


def _report(flow: str, status: str, **more: Any) -> DirectiveReport:
    words = {"headline": f"{flow} ended {status}", "summary": "What was seen."}
    return DirectiveReport(flow=flow, status=status, **{**words, **more})


def _goal(key: str, type_: str, description: str, **more: Any) -> GoalRecord:
    return GoalRecord(id=key, type=type_, description=description, **more)


def _mission(goals: list[GoalRecord], config: dict | None = None, **more: Any):
    held = {"working_directory": ".", "top_phase": "polish", **(config or {})}
    return MissionState(
        id="garden",
        objective=OBJECTIVE,
        config=MissionConfig(**held),
        goals=goals,
        **more,
    )


def _structural(status: str, **more: Any) -> list[GoalRecord]:
    return [
        _goal(
            f"build-{file.split('.')[0]}",
            "structural",
            f"Create {file}",
            status=status,
            associated_files=[file],
            **more,
        )
        for file in ("plots.py", "water.py")
    ]


#: An acceptance check that grounded a finished goal.
CHECK = {
    "name": "due plots",
    "command": "python water.py due",
    "expect": "beans",
    "required": True,
}


@dataclass(frozen=True)
class SmokeState:
    """A mission as a controller can meet it, and the workspace it is in."""

    name: str
    mission: Callable[[], MissionState | None]
    files: dict[str, str]
    window: int = 32768  # the tokens the serving model takes
    events: tuple[Event, ...] = ()


STATES: dict[str, SmokeState] = {}


def state(files: dict[str, str] | None = None, **more: Any) -> Callable:
    """Keep what the function makes as a state, under the function's name."""

    def keep(make: Callable[[], MissionState]) -> Callable[[], MissionState]:
        name = make.__name__.strip("_")
        STATES[name] = SmokeState(name, make, files or {}, **more)
        return make

    return keep


def _late(goals: list[GoalRecord], **more: Any) -> MissionState:
    config = more.pop("config", None)
    return _mission(
        [*_structural("complete"), *goals],
        config,
        **{
            "architecture": _architecture(),
            "environment_verified": True,
            "structural_batch_sent": True,
            "content_batch_sent": True,
            "survey_dispatched": True,
            **more,
        },
    )


def _due(**more: Any) -> GoalRecord:
    return _goal(
        "due",
        "functional",
        "`due` lists the plots to water",
        pass_criteria="The dry plots are printed, one a line.",
        **more,
    )


def _mark(**more: Any) -> GoalRecord:
    return _goal("mark", "functional", "`water <plot>` marks a plot as watered", **more)


@state()
def fresh() -> MissionState:
    return _mission([])


@state()
def designed() -> MissionState:
    return _mission(_structural("incomplete"), architecture=_architecture())


@state()
def designed_serial() -> MissionState:
    mode = {"structural_mode": "serial"}
    return _mission(_structural("incomplete"), mode, architecture=_architecture())


@state()
def designed_session() -> MissionState:
    mode = {"structural_mode": "session"}
    return _mission(_structural("incomplete"), mode, architecture=_architecture())


@state(FILES)
def repairing() -> MissionState:
    """A structural goal whose file is there and failed its checks."""
    failed = _report(
        "file_ops",
        "failed",
        target_file="plots.py",
        files_affected=["plots.py"],
        checks_failed=["syntax"],
        terminal_output="plots.py:9: SyntaxError",
    )
    return _mission(
        _structural("incomplete", reports=[failed]),
        architecture=_architecture(),
        structural_batch_sent=True,
        content_batch_sent=True,
    )


@state()
def uncreatable() -> MissionState:
    """A file no round could write."""
    tries = [
        FailedAttempt(
            target_file="plots.py",
            flow="file_ops",
            reason="the reply held no file",
            diagnosis_summary="",
        )
        for _ in range(4)
    ]
    return _mission(
        _structural("incomplete", failed_attempts=tries),
        architecture=_architecture(),
        structural_batch_sent=True,
    )


@state(FILES)
def unverified() -> MissionState:
    return _mission([*_structural("complete"), _due()], architecture=_architecture())


@state(FILES)
def testing() -> MissionState:
    return _late([_due(), _mark()], survey_dispatched=False)


@state(FILES)
def testing_one() -> MissionState:
    return _late([_due(status="complete", acceptance_checks=[CHECK]), _mark()])


@state(FILES)
def failed_test() -> MissionState:
    seen = _report("interact", "failed", terminal_output="nothing was printed")
    return _late([_due(reports=[seen])])


@state(FILES)
def diagnosed() -> MissionState:
    found = _report(
        "diagnose_issue",
        "diagnosed",
        target_file="plots.py",
        target_symbol="Garden.due",
        change_spec="Compare the day with `next`.",
        recommended_flow="file_ops",
    )
    return _late([_due(reports=[_report("interact", "failed"), found])])


@state(FILES)
def diagnosed_nowhere() -> MissionState:
    """The diagnosis names no file, so the controller asks for one."""
    found = _report("diagnose_issue", "diagnosed", change_spec="Print the plots.")
    return _late([_due(reports=[_report("interact", "failed"), found])])


@state(FILES)
def stuck() -> MissionState:
    tries = [
        FailedAttempt(
            target_file="plots.py",
            target_symbol="Garden.due",
            flow="file_ops",
            reason="the play test failed again",
            diagnosis_summary="the day is compared the wrong way round",
        )
        for _ in range(4)
    ]
    seen = _report("interact", "failed", terminal_output="nothing was printed")
    return _late([_due(reports=[seen], failed_attempts=tries, escalation_count=2)])


@state(FILES)
def warned() -> MissionState:
    warning = WarningRecord(
        kind="undeclared_dependency",
        subject="pytest",
        evidence="ModuleNotFoundError: pytest",
        prescribed_fix="Declare it in pyproject.toml.",
    )
    return _late([_due()], pending_warnings=[warning])


@state(FILES)
def edited() -> MissionState:
    """An edit landed after a goal was passed: its checks run again."""
    done = _due(status="complete", acceptance_checks=[CHECK], acceptance_grounded=True)
    return _late([done, _mark()], regression_dirty=True)


@state(FILES)
def untested() -> MissionState:
    return _late([_due(status="complete")])


@state(FILES)
def before_the_gate() -> MissionState:
    done = _due(status="complete", acceptance_checks=[CHECK])
    return _late([done], tests_verified=True)


@state(FILES)
def after_the_gate() -> MissionState:
    fault = _goal(
        "spelling",
        "quality",
        "The help text misspells `water`",
        origin="quality_gate",
        associated_files=["water.py"],
    )
    return _late([_due(status="complete"), fault], tests_verified=True)


@state(FILES)
def before_the_consumer() -> MissionState:
    done = _due(status="complete", acceptance_checks=[CHECK])
    return _late([done], tests_verified=True, quality_verified=True)


@state(FILES)
def directed() -> MissionState:
    wish = "Let a user skip a plot for a week."
    return _late([_due(status="complete")], pending_directive=wish)


def _proposal(state: str, **more: Any) -> ProposalRecord:
    sentence = "`due` prints nothing for a dry plot"
    proposal = Proposal(
        description=sentence,
        type="functional",
        origin="quality_gate",
        signature="due-empty",
        at=WHEN,
    )
    return ProposalRecord(
        signature="due-empty",
        origin="quality_gate",
        sentence=sentence,
        at=WHEN,
        state=state,
        proposal=proposal,
        **more,
    )


@state(FILES)
def proposed() -> MissionState:
    return _late([_due(status="complete")], proposals=[_proposal("waiting")])


@state(FILES)
def reversed_() -> MissionState:
    held = _proposal(
        "held",
        goal_id="due",
        decided_by="admission",
        decided_at=WHEN,
        verdict={
            "about": "what `due` prints",
            "verdict": "reverses",
            "goal": "due",
            "requirement": "The dry plots are printed, one a line.",
            "why": "It asks for silence.",
        },
    )
    return _late([_due(status="complete")], proposals=[held])


@state(FILES)
def contested() -> MissionState:
    printed = ReopenEvent(check="python water.py due", output="beans, leeks")
    pair = ReopenPair(
        trigger_goal_id="mark",
        reopened_goal_id="due",
        count=3,
        events=[printed] * 3,
        state="held",
    )
    goals = [_due(acceptance_checks=[CHECK]), _mark(acceptance_checks=[CHECK])]
    return _late(goals, reopen_pairs=[pair])


@state(FILES)
def finished() -> MissionState:
    return _late(
        [_due(status="complete")],
        config={"top_phase": "quality"},
        tests_verified=True,
        quality_verified=True,
    )


@state(FILES)
def paused() -> MissionState:
    return _mission([], status="paused")


@state(FILES)
def completed() -> MissionState:
    return _mission([], status="completed")


@state(FILES)
def aborted() -> MissionState:
    return _mission([], status="aborted")


@state()
def designed_data() -> MissionState:
    """A design with data files of its own to fill."""
    plan = _architecture()
    plan.data_shapes += [
        DataShapeContract(file=f, consumed_by="plots.py", structure="{name: str}")
        for f in ("beds.json", "tools.json")
    ]
    data = [
        _goal(
            f"fill-{shape.file.split('.')[0]}",
            "structural",
            f"Fill {shape.file}",
            associated_files=[shape.file],
        )
        for shape in plan.data_shapes
    ]
    return _mission([*_structural("incomplete"), *data], architecture=plan)


@state(_ENV_FILE)
def designed_checked() -> MissionState:
    """A design to build where the checks are known already."""
    return designed()


@state(FILES, window=700)
def cramped() -> MissionState:
    """A play test on a model whose window the project does not fit."""
    return _late([_due()])


@state(FILES, window=120)
def cramped_repair() -> MissionState:
    """A file too long for the model to write again."""
    return diagnosed_nowhere()


@state(FILES)
def rechecked() -> MissionState:
    """A goal that was passed once, failed since, and keeps its checks."""
    return _late([_due(acceptance_checks=[CHECK], acceptance_grounded=True)])


@state(FILES)
def broken_at_once() -> MissionState:
    """Three finished goals whose checks run after an edit."""
    done = {"status": "complete", "acceptance_checks": [CHECK]}
    goals = [
        _goal(key, "functional", f"The {key} are listed", **done)
        for key in ("beans", "leeks", "peas")
    ]
    return _late(goals, regression_dirty=True)


@state({**FILES, "plots.py": PLOTS + "\n</parameter>\n"})
def littered() -> MissionState:
    """A line that is no code stops the parser; the diagnosis takes it out."""
    found = _report(
        "diagnose_issue",
        "diagnosed",
        target_file="plots.py",
        diagnosis_kind="module_fix",
        module_statement="</parameter>",
        module_operation="remove",
        change_spec="Take the stray line out.",
        recommended_flow="file_ops",
    )
    return _late([_due(reports=[_report("interact", "failed"), found])])


@state(FILES)
def misfiled() -> MissionState:
    """The fix is in the data file."""
    found = _report(
        "diagnose_issue",
        "diagnosed",
        target_file="plots.json",
        change_spec="Water the beans every third day.",
        recommended_flow="file_ops",
    )
    return _late([_due(reports=[_report("interact", "failed"), found])])


@state(FILES)
def surveyed() -> MissionState:
    """The program starts; its goals are played in one session."""
    starts = _goal(
        "starts",
        "functional",
        "The program starts cleanly",
        status="complete",
        interaction_mode="deterministic",
    )
    goals = [_due(), _mark()]
    for goal in goals:
        goal.interaction_mode = "exploratory"
    return _late([starts, *goals], survey_dispatched=False)


@state(FILES, window=700)
def surveyed_cramped() -> MissionState:
    return surveyed()


@state({**FILES, "plots.py": PLOTS + PLOTS[PLOTS.index("\ndef describe") :]})
def doubled() -> MissionState:
    """The file defines one name twice."""
    found = _report(
        "diagnose_issue",
        "diagnosed",
        target_file="plots.py",
        target_symbol="describe",
        change_spec="Keep one `describe`.",
        recommended_flow="file_ops",
    )
    return _late([_due(reports=[_report("interact", "failed"), found])])


@state(FILES)
def unplanned_goals() -> MissionState:
    """Goals, and no design to work them by."""
    return _mission(_structural("incomplete"))


@state(FILES)
def directed_repair() -> MissionState:
    mission = directed()
    mission.config.task_profile = "repair"
    return mission


@state()
def fresh_offline() -> MissionState:
    return _mission([], {"web_research": False})


@state({**FILES, "plots.json": '{"plots": '})
def misprinted() -> MissionState:
    """The data file is cut short."""
    return misfiled()


@state()
def fresh_deep() -> MissionState:
    return _mission([], {"deep_research": True})


@state(FILES)
def no_mission() -> None:
    """Nothing in persistence."""


@state(FILES)
def brownfield() -> MissionState:
    """A workspace that held files before the mission did anything."""
    return _mission([], {"workspace_before": "occupied"})
