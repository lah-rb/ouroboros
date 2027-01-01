"""Every field a mission stores is read by something, or says why not.

A field nobody reads is written, saved and reasoned about for nothing
(dev/flow_contract/DEAD_FIELDS.md). For each field one of three must hold:

- the scan finds a step or projection that reads it for more than a log line or
  the field itself (dev/flow_contract/readers.py);
- a WITNESS below runs its reader on two values and sees two outcomes. The scan
  follows flow steps only: it cannot see the loop, the command line, the tier
  runner or a list of findings walked by a policy, and called five live fields
  unread;
- it is in UNREAD with the reason it is kept.

What this does not show: that a branch with the read is ever taken, or that a
value read into a text of a step's observation does any good. A projection no
step reads is found by test_flow_contract_states.py."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

import pytest

from agent.effects.mock import MockEffects
from agent.models import StepInput
from agent.persistence.models import (
    CheckFinding,
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
    NoteRecord,
)
from dev.flow_contract.fields import Scanner
from dev.flow_contract.readers import is_idle, read_in_the_repository, stored
from tests.conftest import compiled_flows

PEOPLE = "shown to people: `mission status`, `mission reopen`"

UNREAD = {
    "MissionState.principles": f"{PEOPLE}; the operator keeps it for chat configs",
    "MissionState.created_at": PEOPLE,
    "MissionState.updated_at": PEOPLE,
    "MissionState.reopen_count": PEOPLE,
    "MissionState.schema_version": "the check at load will refuse another version",
    "MissionConfig.effects_profile": (
        "read by `mission start`, outside any step: a dry run works in a copy "
        "(tests/test_dry_run_profile.py pins it)"
    ),
    "DirectiveReport.test_guidance": "a round's own copy, for the guidance work",
    "CheckFinding.member": "the seam gate reads it on a fresh check, not a stored one",
    "ProposalRecord.fault": "shown to people: `mission proposals`, the parked note",
}


def _mission(tmp_path, config: dict | None = None, **kw) -> MissionState:
    """A mission as it comes back from mission.json."""
    mission = MissionState(
        objective="Track the watering of house plants",
        config=MissionConfig(working_directory=str(tmp_path), **(config or {})),
        **kw,
    )
    return MissionState.model_validate_json(mission.model_dump_json())


# ── The witnesses: a field, two values, and what its reader does with each ──


def _phase(field: str) -> Callable:
    def outcome(tmp_path, monkeypatch, value):
        from agent.flow_sets import evaluate_phases, get_flow_set

        done = {"environment_verified": True, "tests_verified": True, field: value}
        goal = GoalRecord(description="g", type="functional", status="complete")
        mission = _mission(tmp_path, goals=[goal], architecture={}, **done)
        return evaluate_phases(mission, get_flow_set("code_core").phases)

    return outcome


def _resumed(tmp_path, monkeypatch, value):
    from agent.mission_runner import take_pending_return

    class Store:
        def save_mission(self, mission):
            pass

    mission = _mission(tmp_path, id="m", pending_return=value)
    return take_pending_return(Store(), mission)


def _booked_cycles(tmp_path, monkeypatch, value):
    from agent.tier.inspection import mission_evidence

    doc = json.loads(_mission(tmp_path, cycles_consumed=value).model_dump_json())
    return mission_evidence(tmp_path, doc)["cycles_booked"]


def _raised_ceiling(tmp_path, monkeypatch, value):
    from agent.flow_sets import reopen_for_raised_ceiling

    config = {"top_phase": "functional"}
    mission = _mission(tmp_path, config, completed_at_phase=value)
    return reopen_for_raised_ceiling(mission)


def _router_brief(tmp_path, monkeypatch, value):
    from agent.formatters import format_mission_meta

    asked = {
        call["params"]["field"]
        for flow in compiled_flows().values()
        for step in flow.get("steps", {}).values()
        for call in step.get("pre_compute") or []
        if call.get("formatter") == "format_mission_meta"
    }
    mission = _mission(tmp_path, router_findings=value)
    return [
        format_mission_meta({"mission": mission, "field": f}, {}) for f in sorted(asked)
    ]


def _started(field: str) -> Callable:
    """What `ouroboros.py start` runs the mission with."""

    def outcome(tmp_path, monkeypatch, value):
        import ouroboros
        from agent import mission_runner
        from agent.effects import local
        from agent.persistence.manager import PersistenceManager

        seen: list[Any] = []

        class Effects:
            def __init__(self, **kw):
                seen.append(kw)

            def history_open(self, mission_id):
                pass

        def run(effects, **kw):
            seen.append((kw["max_cycles"], kw["max_wall_clock_s"]))
            return mission_runner.MissionRunOutcome(parked=True, park_message="x")

        monkeypatch.setattr(local, "LocalEffects", Effects)
        monkeypatch.setattr(mission_runner, "run_mission_isolated", run)
        monkeypatch.delenv("OURO_HISTORY", raising=False)
        store = PersistenceManager(str(tmp_path))
        store.init_agent_dir()
        store.save_mission(_mission(tmp_path, {field: value}))
        args = ["start", "--working-dir", str(tmp_path)]
        ouroboros.cmd_start(ouroboros.build_parser().parse_args(args))
        assert len(seen) == 2
        return seen

    return outcome


def _cleaned(tmp_path, monkeypatch, value):
    from agent.cleanup import citations, engine

    monkeypatch.setattr(citations, "copies_of", lambda *a: ((), ""))
    agent_dir = tmp_path / ".agent"
    agent_dir.mkdir(exist_ok=True)
    mission = _mission(tmp_path, {"workspace_before": value}, id="m")
    (agent_dir / "mission.json").write_text(mission.model_dump_json())
    request = engine.Request(workspace=str(tmp_path))
    return engine.subject(request)[0].workspace_before


def _parks(tmp_path, monkeypatch, value):
    """The tier runner tells one park from the next by the note's id."""
    from agent.tier.runner import gate_faults

    notes = [NoteRecord(id=i, content="c", tags=["gate_blocked"]) for i in value]
    (tmp_path / ".agent").mkdir(exist_ok=True)
    text = _mission(tmp_path, notes=notes).model_dump_json()
    (tmp_path / ".agent" / "mission.json").write_text(text)
    return len(gate_faults(tmp_path))


def _booked_attempts(tmp_path, monkeypatch, value):
    from agent.actions.reporting_actions import action_attach_directive_report

    report = DirectiveReport(
        flow="interact", status="failed", summary="s", no_turns=value
    )
    goal = GoalRecord(id="g", description="g", type="functional")
    mission = _mission(tmp_path, goals=[goal])
    context = {
        "mission": mission,
        "last_result": {"directive_report": report.model_dump()},
        "last_goal_id": "g",
    }
    step = StepInput(context=context, effects=MockEffects(mission=mission))
    asyncio.run(action_attach_directive_report(step))
    return len(mission.goals[0].failed_attempts)


def _next_test(tmp_path, monkeypatch, value):
    from agent.actions.mission_actions import action_functional_sweep_next

    report = DirectiveReport(
        flow="interact",
        status="failed",
        summary="s",
        verdict_lost=True,
        terminal_failure=value,
    )
    goal = GoalRecord(
        id="g", description="g", type="functional", interaction_mode="exploratory"
    )
    goal.reports = [report]
    mission = _mission(tmp_path, goals=[goal], survey_dispatched=True)
    step = StepInput(context={"mission": mission}, effects=MockEffects(mission=mission))
    return asyncio.run(action_functional_sweep_next(step)).result


def _finding(**kw) -> CheckFinding:
    found = CheckFinding(kind="lint", file="bed.py", **kw)
    return CheckFinding.model_validate_json(found.model_dump_json())


def _blocks(tmp_path, monkeypatch, value):
    from agent.check_policy import block_reason

    goal = GoalRecord(description="g", lint_reviewed=True)
    return block_reason(goal, [_finding(code=value)])


def _noted(field: str) -> Callable:
    def outcome(tmp_path, monkeypatch, value):
        from agent.check_policy import notes_text

        return notes_text([_finding(**{field: value})])

    return outcome


def _listed(field: str) -> Callable:
    """What `ouroboros.py mission proposals --decided` says of a proposal filed after
    a ruling."""

    def outcome(tmp_path, monkeypatch, value):
        from agent.goal_admission.cli import decided_lines
        from agent.persistence.models import ProposalRecord

        rest = {"decided_by": "operator", "decided_at": "t", "at": "t", "ruling": ""}
        record = ProposalRecord(
            id="p",
            signature="s",
            origin="quality_gate",
            sentence="the can leaks",
            state="filed",
            goal_id="g",
            verdict={"verdict": "reverses"},
            **{**rest, field: value},
        )
        return decided_lines(record)

    return outcome


WITNESSES: dict[str, tuple[Callable, Any, Any]] = {
    "MissionState.quality_verified": (_phase("quality_verified"), False, True),
    "MissionState.tests_verified": (_phase("tests_verified"), False, True),
    "MissionState.pending_return": (_resumed, {}, {"last_goal_id": "g"}),
    "MissionState.cycles_consumed": (_booked_cycles, 3, 7),
    "MissionState.completed_at_phase": (_raised_ceiling, "structural", "functional"),
    "MissionState.router_findings": (_router_brief, "the pump", "the timer"),
    "MissionConfig.llmvp_endpoint": (
        _started("llmvp_endpoint"),
        "http://a/graphql",
        "http://b/graphql",
    ),
    "MissionConfig.history": (_started("history"), "off", "metrics"),
    "MissionConfig.history_snapshot_excludes": (
        _started("history_snapshot_excludes"),
        [],
        ["seedlings"],
    ),
    "MissionConfig.run_until": (_started("run_until"), "cycle_budget", "completed"),
    "MissionConfig.max_cycles": (_started("max_cycles"), 4, 9),
    "MissionConfig.max_wall_clock_s": (_started("max_wall_clock_s"), 60.0, 90.0),
    "MissionConfig.workspace_before": (_cleaned, "empty", "occupied"),
    "ProposalRecord.at": (_listed("at"), "monday", "tuesday"),
    "ProposalRecord.decided_at": (_listed("decided_at"), "monday", "tuesday"),
    "ProposalRecord.decided_by": (_listed("decided_by"), "admission", "operator"),
    "ProposalRecord.ruling": (_listed("ruling"), "too late", "too dear"),
    "NoteRecord.id": (_parks, ["a", "a"], ["a", "b"]),
    "DirectiveReport.no_turns": (_booked_attempts, False, True),
    "DirectiveReport.terminal_failure": (_next_test, "", "no terminal"),
    "CheckFinding.code": (_blocks, "F401", "F821"),
    "CheckFinding.line": (_noted("line"), 3, 4),
    "CheckFinding.message": (_noted("message"), "unused", "undefined"),
}


@pytest.mark.parametrize("field", WITNESSES)
def test_the_reader_does_another_thing_with_another_value(field, tmp_path, monkeypatch):
    reader, one, other = WITNESSES[field]
    seen = [reader(tmp_path, monkeypatch, value) for value in (one, one, other)]
    assert seen[0] == seen[1], "the outcome depends on something else as well"
    assert seen[1] != seen[2], f"{field} changes nothing"


def test_every_stored_field_is_read_or_says_why_not():
    read = read_in_the_repository()
    unread = {name for name, path in stored().items() if path not in read}
    accounted = WITNESSES.keys() | UNREAD.keys()
    assert not sorted(unread - accounted), (
        "stored, and no reader found. Delete the field, or run its reader in "
        "WITNESSES, or name it in UNREAD with the reason it is kept"
    )
    assert not sorted(
        accounted - unread
    ), "gone, or found by the scan: take it off the list"
    assert not WITNESSES.keys() & UNREAD.keys()


# ── What the scan's half takes for a reader ───────────────────────────


def _counts(goal: GoalRecord) -> None:
    from logging import getLogger

    logger = getLogger("t")
    goal.retest_streak = int(getattr(goal, "retest_streak", 0) or 0) + 1
    goal.round_failures += 1
    logger.info("tested again: %d", goal.retest_streak)


def _decides(goal: GoalRecord) -> bool:
    return goal.retest_streak > 3


def test_a_count_that_feeds_itself_and_the_log_has_no_reader():
    streak, rounds = "mission.goals[].retest_streak", "mission.goals[].round_failures"
    counted = Scanner().scan(_counts).read_at
    assert {streak, rounds} <= counted.keys(), "the scan alone calls both read"
    assert all(is_idle(w, "retest_streak") for w in counted[streak])
    assert all(is_idle(w, "round_failures") for w in counted[rounds])
    (place,) = Scanner().scan(_decides).read_at[streak]
    assert not is_idle(place, "retest_streak")
