"""A missing structural file that no round can write: every failed round is a
record that names its cause, and the sweep stops resending the creation.

On record (tier runs of December): 90 creations came back with no file, the
same prompt sent each time, up to 19 rounds on one file with the files behind
it never tried; and every report said "file_ops completed with status:
failed". Structural records do not feed the stuck-goal escalation.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.diagnosis_session_actions import action_goal_search_gate
from agent.actions.mission_actions import CREATION_ROUNDS
from agent.actions.reporting_actions import action_attach_directive_report
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from tests._structural_arm import Arm, _file_ops, _reply

# ── The report names the cause ────────────────────────────────────────


@pytest.mark.parametrize(
    "reply, cause",
    [
        (_reply(error="long-cycle repetition"), "long-cycle repetition"),
        (_reply(truncated=True, tokens=32768), "cut at its limit after 32768 tokens"),
        (_reply(), "no answer"),
        (_reply("```python\nx = 1\n# ... rest of the code\n```"), "Elision guard"),
    ],
    ids=["generation failed", "cut", "empty", "refused"],
)
def test_a_creation_that_wrote_nothing_says_why(reply, cause):
    report = _file_ops(reply)
    assert (report["status"], report["files_affected"]) == ("failed", [])
    assert cause in report["summary"]


def test_a_symbol_that_could_not_be_inserted_says_why():
    report = _file_ops(
        _reply("```python\ndef run(self):\n    pass\n```"),
        files={"engine.py": "def start():\n    return 1\n"},
        target_symbol="Engine.run",
        change_spec="add run",
    )
    assert report["status"] == "failed"
    assert "parent class 'Engine' not found" in report["summary"]


# ── Every failed round is a record, and only a record ─────────────────


def _failed(cause: str) -> DirectiveReport:
    return DirectiveReport(
        flow="file_ops", status="failed", summary=cause, target_file="engine.py"
    )


def test_a_failed_structural_round_is_booked_and_never_escalates():
    goal = GoalRecord(description="engine", associated_files=["engine.py"])
    mission = MissionState(
        objective="t", config=MissionConfig(working_directory="/w"), goals=[goal]
    )
    fx = MockEffects(mission=mission)
    for n in range(6):
        asyncio.run(
            action_attach_directive_report(
                StepInput(
                    context={
                        "mission": mission,
                        "events": [],
                        "last_goal_id": goal.id,
                        "last_status": "failed",
                        "last_result": {
                            "directive_report": _failed(f"cause {n}").model_dump()
                        },
                    },
                    effects=fx,
                )
            )
        )
    assert [a.reason for a in goal.failed_attempts] == [f"cause {n}" for n in range(6)]
    gate = asyncio.run(
        action_goal_search_gate(
            StepInput(
                inputs={"goal_id": goal.id},
                meta=FlowMeta(flow_name="diagnose_issue", step_id="search_gate"),
                effects=fx,
            )
        )
    )
    assert gate.result["should_search"] is False
    assert goal.escalation_count == 0


# ── The sweep, through the real loop and mission_control ──────────────


def test_the_sweep_goes_on_to_the_other_files_and_comes_back_once(
    monkeypatch, tmp_path
):
    arm = Arm(monkeypatch, tmp_path, {"models.py": 1, "main.py": 2})
    first = ["models.py"] + ["engine.py"] * CREATION_ROUNDS
    assert arm.sent == [*first, "main.py", "main.py", "engine.py"]
    assert arm.ended == "paused"
    (note,) = [n for n in arm.mission.notes if "gate_blocked" in n.tags]
    assert f"engine.py in {CREATION_ROUNDS + 1} rounds" in note.content
    for n in range(1, CREATION_ROUNDS + 2):
        assert f"{n}) loop {n}" in note.content


def test_the_round_it_comes_back_for_can_land(monkeypatch, tmp_path):
    writes = {"models.py": 1, "main.py": 1, "engine.py": CREATION_ROUNDS + 1}
    arm = Arm(monkeypatch, tmp_path, writes)
    assert arm.sent[-2:] == ["main.py", "engine.py"]
    assert arm.ended == "completed"


def test_a_file_that_lands_inside_the_bound_is_as_before(monkeypatch, tmp_path):
    writes = {"models.py": 1, "engine.py": CREATION_ROUNDS, "main.py": 1}
    arm = Arm(monkeypatch, tmp_path, writes)
    assert arm.sent == ["models.py", *["engine.py"] * CREATION_ROUNDS, "main.py"]
    assert arm.ended == "completed"


def test_a_resumed_mission_gets_one_more_round_for_the_file(monkeypatch, tmp_path):
    """The operator resumed it for a reason (another model, more room): it is
    tried, once, and parks again with every round named."""
    writes = {"models.py": 1, "main.py": 1}
    parked = Arm(monkeypatch, tmp_path, writes).mission
    parked.status = "active"
    again = Arm(monkeypatch, tmp_path, {}, mission=parked)
    assert again.sent == ["engine.py"] and again.ended == "paused"

    parked.status = "active"
    third = Arm(monkeypatch, tmp_path, {"engine.py": 1}, mission=parked)
    assert third.sent == ["engine.py"] and third.ended == "completed"


def test_a_file_written_by_hand_while_parked_is_taken(monkeypatch, tmp_path):
    parked = Arm(monkeypatch, tmp_path, {"models.py": 1, "main.py": 1}).mission
    (tmp_path / "engine.py").write_text("x = 1\n")
    parked.status = "active"
    arm = Arm(monkeypatch, tmp_path, {"engine.py": 1}, mission=parked, max_cycles=2)
    # Worked like any file that exists, not parked on again.
    assert arm.sent and arm.ended != "paused"
    assert len([n for n in arm.mission.notes if "gate_blocked" in n.tags]) == 1
