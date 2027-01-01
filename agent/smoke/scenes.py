"""Runs of the smoke written out: what its exploring does not come upon, because
one call of one step has to go one way on one mission."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Scene:
    """``script``: "flow.step call" -> the way it goes (Choices.begin)."""

    flow: str
    state: str
    script: dict[str, str] = field(default_factory=dict)
    inputs: dict[str, Any] = field(default_factory=dict)
    hops: int = 1
    breaks: tuple[str, ...] = ()  # flows that break wherever they are run


_PLOTS = {"target_file_path": "plots.py"}

_DUE = {
    **_PLOTS,
    "change_spec": "Compare the day with `next`.",
    "target_symbol": "Garden.due",
}
_DEPS = {"quality_gate.analyze_deps reply": "reply 0"}


def _always(step: str, option: str) -> dict[str, str]:
    """The same option at every turn of a step's menu."""
    return {f"{step} menu": option}


SCENES = [
    # Every check derived from the survey fails, twice.
    Scene("survey", "surveyed", {"survey.store_checks command": "fails"}),
    # Three goals fail alike after one edit.
    Scene(
        "mission_control",
        "broken_at_once",
        {"mission_control.regression_sweep_next command": "fails"},
    ),
    Scene(
        "mission_control",
        "broken_at_once",
        {"mission_control.regression_sweep_next command": "fails"},
        breaks=("escalate",),
    ),
    # The gate has no terminal to start the program in, or to play in.
    Scene(
        "mission_control",
        "before_the_gate",
        {**_DEPS, "run_commands.start_terminal terminal": "none"},
    ),
    Scene(
        "mission_control",
        "before_the_gate",
        {**_DEPS, "run_session.start_session terminal": "none"},
    ),
    # A test file fails on the program as it is now.
    Scene(
        "quality_gate",
        "before_the_gate",
        {
            **_DEPS,
            "quality_gate.run_stale_tests record": "older",
            "quality_gate.run_stale_tests command": "fails",
        },
    ),
    # A player who does the same again and again.
    Scene(
        "run_session",
        "testing",
        _always("run_session.plan_interaction", "send_input 0"),
    ),
    Scene(
        "consumer_session",
        "testing",
        _always("consumer_session.plan_interaction", "send_input 0"),
    ),
    # A loop ends at its own limit.
    Scene("classify", "unrouted", _always("classify.explore", "run_command 0")),
    Scene("deep_search", "testing", _always("deep_search.reflect", "search 0")),
    Scene(
        "diagnose_issue",
        "failed_test",
        _always("diagnose_issue.investigate", "trace 0"),
    ),
    Scene(
        "diagnose_issue",
        "failed_test",
        {
            **_always("diagnose_issue.investigate", "conclude 0"),
            **_always("diagnose_issue.author_prepare", "trace 0"),
        },
    ),
    Scene("deep_research", "testing", {"deep_research.merge_reflect reply": "reply 0"}),
    Scene("deep_research", "testing", {"deep_research.merge_reflect reply": "reply 1"}),
    Scene("deep_research", "fresh_offline"),
    # A controller parks: on a file no round could write, and on a fault of the
    # gate that no goal settles.
    Scene("mission_control", "uncreatable"),
    Scene(
        "mission_control",
        "before_the_gate",
        {"quality_gate.analyze_deps reply": "reply 1"},
        hops=40,
    ),
    Scene(
        "interact",
        "testing",
        {"run_commands.start_terminal terminal": "none"},
        {"interaction_mode": "deterministic", "run_command": "python water.py"},
    ),
    Scene(
        "interact",
        "testing",
        {"run_commands.execute_commands program": "fails"},
        {"interaction_mode": "deterministic", "run_command": "python water.py"},
    ),
    Scene(
        "file_ops",
        "misprinted",
        inputs={"target_file_path": "plots.json", "change_spec": "Close the bracket."},
    ),
    # A probe of the gate's own findings that has no terminal, then two that end.
    Scene(
        "quality_gate",
        "before_the_gate",
        {
            **_DEPS,
            "quality_gate.summarize reply": "reply 1",
            "quality_gate.run_probe/run_commands.start_terminal terminal": "none",
        },
    ),
    Scene(
        "quality_gate",
        "before_the_gate",
        {**_DEPS, "quality_gate.summarize reply": "reply 1"},
    ),
    # And one whose judge says nothing.
    Scene(
        "quality_gate",
        "before_the_gate",
        {
            **_DEPS,
            "quality_gate.summarize reply": "reply 1",
            "quality_gate.judge_finding reply": "nothing",
        },
    ),
    # A new file fails its checks, and so does its repair.
    Scene(
        "build_structure_session",
        "designed_checked",
        {"build_structure_session.check_file command": "fails"},
    ),
    # The new body needs an import; the line to add comes before the symbol;
    # the file is right as it is; its checks fail; the change spans files.
    Scene("file_ops", "testing", {"patch.rewrite_symbol reply": "importing"}, _DUE),
    Scene(
        "file_ops",
        "testing",
        inputs={
            **_DUE,
            "diagnosis_kind": "module_fix",
            "module_statement": "import datetime",
        },
    ),
    Scene(
        "file_ops",
        "testing",
        {"file_ops.run_localize reply": "reply 3"},
        {**_PLOTS, "error_output": "plots.py:15: KeyError", "own_checks_decide": True},
    ),
    Scene("file_ops", "testing", {"file_ops.run_checks command": "fails"}, _DUE),
    Scene(
        "file_ops",
        "testing",
        inputs={
            **_DUE,
            "related_symbols": ["water.py:main", "plots.json:/plots/beans"],
        },
    ),
    Scene(
        "file_ops",
        "testing",
        inputs={**_DUE, "related_symbols": ["plots.json:/plots/beans"]},
        breaks=("data_patch",),
    ),
]
