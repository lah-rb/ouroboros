"""Every run of an acceptance check happens on the cold floor (operator,
2026-12-19; agent/actions/cold_floor.py).

The case it was decided on (dev/blind_panel/records/
smoke_20261219_gptoss_mac_survey.md, its last section): a game that saves
every turn and, when its save file exists, opens on "Load saved game? (y/n):".
The session started cold and never saw that prompt. Every check derived from
it was a scripted run, right for the program as the session met it, and every
one was dropped: probed with the session's own save in place, the load prompt
ate the script's first line. With the save moved aside the same check passes.

These tests run that program for real, on a LocalEffects workspace in
tmp_path: the session's save must be set aside while a check runs and come
back byte for byte, what a check writes must be gone before the next check
and before the put-back, and a run that was interrupted must leave nothing
lost or overwritten.
"""

from __future__ import annotations

import json
import logging
import shlex
import sys

import pytest

from agent.actions.cold_floor import ColdFloorError, cold_floor
from agent.actions.interactive_actions import (
    action_flush_transient_files,
    action_snapshot_workspace,
)
from agent.actions.pipeline_actions import (
    _run_authored_checks,
    action_run_goal_acceptance,
    ground_goal_acceptance,
)
from agent.actions.refinement_actions import action_run_validation_checks
from agent.effects.local import LocalEffects
from agent.formatters import format_completion_criteria
from agent.models import FlowMeta, StepInput
from agent.persistence.manager import COLD_FLOOR_DIR, COLD_FLOOR_KEPT_DIR
from agent.persistence.models import (
    ArchitectureState,
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
)
from tests.conftest import load_compiled_flow

# The program: autosaves after every command; with its save present it asks
# first, and the answer is the first line of input.
GAME = """\
import json
import os
import sys

SAVE = "savegame.json"
lines = sys.stdin.read().splitlines()
room = "Entrance"
if os.path.exists(SAVE):
    print("Load saved game? (y/n):")
    if lines and lines.pop(0).strip() == "y":
        with open(SAVE) as f:
            room = json.load(f)["room"]
print(f"You stand in the {room}.")
for command in lines:
    if command == "go north":
        room = "Library"
        print("You enter the Library.")
    elif command == "look":
        print(f"You stand in the {room}.")
    elif command == "quit":
        print("Goodbye.")
        break
    with open(SAVE, "w") as f:
        json.dump({"room": room}, f)
"""

# What the play session left behind: not what any check writes.
SESSION_SAVE = b'{"room": "Library", "turn": 31,\n "note": "the session\'s own"}\n'

PY = shlex.quote(sys.executable)
# Derived from the session, right from a cold start. The first also writes a
# file of its own (tee); both autosave over the session's save path.
C1 = (
    f"printf 'go north\\nquit\\n' | {PY} main.py "
    f"| tee probe_out.log | grep -qF 'You enter the Library.'"
)
# Trips if the previous check's autosave is still there: the load prompt
# would eat "go north".
C2 = (
    f"printf 'go north\\nlook\\nquit\\n' | {PY} main.py "
    f"| grep -qF 'You stand in the Library.'"
)


def _check(cmd: str, name: str) -> dict:
    return {"command": cmd, "name": name, "required": True}


def _goal(**kw) -> GoalRecord:
    base = dict(
        id="g1",
        description="moving north reaches the Library",
        type="functional",
        status="incomplete",
    )
    base.update(kw)
    return GoalRecord(**base)


async def _after_session(tmp_path, goals=(), observed=()):
    """A workspace as a finished play session leaves it: the program, and the
    save the session wrote. The pre-session snapshot saw only the program."""
    (tmp_path / "main.py").write_text(GAME)
    (tmp_path / "savegame.json").write_bytes(SESSION_SAVE)
    fx = LocalEffects(str(tmp_path), history_mode="off")
    mission = MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path)),
        architecture=ArchitectureState(
            modules=[ModuleSpec(file="main.py")], transient_files=[]
        ),
        goals=list(goals),
        observed_transient_files=list(observed),
    )
    await fx.save_mission(mission)
    return fx, mission


def _stash(tmp_path) -> list[str]:
    root = tmp_path / COLD_FLOOR_DIR
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())


def _floor_given_back(tmp_path) -> None:
    assert (tmp_path / "savegame.json").read_bytes() == SESSION_SAVE
    assert not (tmp_path / "probe_out.log").exists()
    assert _stash(tmp_path) == []


def _si(effects, context=None, params=None, step_id="t") -> StepInput:
    return StepInput(
        context=dict(context or {}),
        params=dict(params or {}),
        meta=FlowMeta(flow_name="interact", step_id=step_id),
        effects=effects,
    )


# ── the case itself ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_fixture_reproduces_the_defect_when_run_warm(tmp_path):
    """The fixture is faithful: run warm, as the probe used to (and as
    run_validation_checks still runs an ops task's or the quality gate's
    checks), the session's save turns the first line into the load prompt's
    answer."""
    fx, _m = await _after_session(tmp_path)
    out = await action_run_validation_checks(
        _si(
            fx,
            {
                "validation_strategy": format_completion_criteria(
                    {"source": [_check(C1, "c1")]}, {}
                )
            },
        )
    )
    assert out.result["all_required_passing"] is False
    assert "Load saved game?" in (tmp_path / "probe_out.log").read_text()


@pytest.mark.asyncio
async def test_a_scripted_check_from_a_cold_session_is_armed(tmp_path):
    """The regression: both checks are armed at creation, the session's save
    is back byte for byte, the check's own file is gone, and the second check
    did not trip on the first one's autosave."""
    goal = _goal()
    fx, _m = await _after_session(tmp_path, goals=[goal])

    grounding = await ground_goal_acceptance(
        fx, goal, [_check(C1, "c1"), _check(C2, "c2")], snapshot=["main.py"]
    )

    assert grounding.dropped == ()
    assert [c["command"] for c in goal.acceptance_checks] == [C1, C2]
    assert goal.acceptance_grounded is True
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_the_record_step_after_the_probe_records_the_session_not_the_probe(
    tmp_path,
):
    """The record step is untouched and runs after the probe on the
    workspace as the session left it: the session's save is recorded and
    warned about once; the probe's own file never reaches it."""
    goal = _goal()
    fx, _m = await _after_session(tmp_path, goals=[goal])
    await ground_goal_acceptance(fx, goal, [_check(C1, "c1")], snapshot=["main.py"])

    await action_flush_transient_files(_si(fx, {"workspace_snapshot": ["main.py"]}))

    after = await fx.load_mission()
    assert after.observed_transient_files == ["savegame.json"]
    assert [w.subject for w in after.pending_warnings] == ["savegame.json"]


@pytest.mark.asyncio
async def test_each_check_starts_from_the_same_floor(tmp_path):
    """Cold per check: between two runs the first one's autosave is gone,
    and the session's save is not on the floor either."""
    fx, mission = await _after_session(tmp_path)
    seen: list[bool] = []
    async with cold_floor(fx, mission, ["main.py"]) as floor:
        assert floor.aside == ("savegame.json",)
        for cmd in (C1, C2):
            seen.append((tmp_path / "savegame.json").exists())
            res = await floor.run(["/bin/sh", "-c", cmd], timeout=30)
            assert res.return_code == 0, res.stdout + res.stderr
        seen.append((tmp_path / "savegame.json").exists())
    assert seen == [False, False, False]
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_a_directory_a_check_created_and_left_empty_is_removed(tmp_path):
    fx, mission = await _after_session(tmp_path)
    (tmp_path / "keep").mkdir()
    async with cold_floor(fx, mission, ["main.py"]) as floor:
        await floor.run(
            ["/bin/sh", "-c", "mkdir -p saves/a && echo 1 > saves/a/slot.json"],
            timeout=30,
        )
        assert not (tmp_path / "saves").exists()
        # Whatever its name: a check's own output is never the project's.
        await floor.run(
            ["/bin/sh", "-c", "mkdir -p notes && echo hi > notes/readme.txt"],
            timeout=30,
        )
        assert not (tmp_path / "notes").exists()
    assert (tmp_path / "keep").is_dir()
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_a_file_a_check_redirects_its_output_into_is_not_left_behind(tmp_path):
    """A derived check of the shape `... > out.txt && grep -qF ... out.txt`
    left out.txt in the workspace; it shipped in an artifact and its judges
    charged it (2026-12-19). What a check writes goes when the check ends,
    state-like name or not; what was there before the check stays."""
    fx, mission = await _after_session(tmp_path)
    (tmp_path / "README.md").write_text("the project's own\n")
    cmd = (
        f"printf 'go north\\nquit\\n' | {PY} main.py > out.txt "
        "&& grep -qF 'You enter the Library.' out.txt"
    )
    async with cold_floor(fx, mission, ["main.py", "README.md"]) as floor:
        res = await floor.run(["/bin/sh", "-c", cmd], timeout=30)
        assert res.return_code == 0, res.stdout + res.stderr
        assert not (tmp_path / "out.txt").exists()
    assert (tmp_path / "README.md").read_text() == "the project's own\n"
    assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith(".")) == [
        "README.md",
        "main.py",
        "savegame.json",
    ]
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_the_floor_is_given_back_when_the_block_raises(tmp_path):
    fx, mission = await _after_session(tmp_path)
    with pytest.raises(RuntimeError, match="boom"):
        async with cold_floor(fx, mission, ["main.py"]) as floor:
            await floor.run(["/bin/sh", "-c", C1], timeout=30)
            raise RuntimeError("boom")
    _floor_given_back(tmp_path)


# ── the run sites ────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_post_session_screen_runs_its_checks_cold(tmp_path):
    """interact's run_acceptance_checks step: run_goal_acceptance over the
    stored checks, with the snapshot the flow carries."""
    fx, _m = await _after_session(tmp_path)
    strategy = format_completion_criteria(
        {"source": [_check(C1, "c1"), _check(C2, "c2")]}, {}
    )
    out = await action_run_goal_acceptance(
        _si(
            fx,
            {"validation_strategy": strategy, "workspace_snapshot": ["main.py"]},
            {"max_checks": 6},
        )
    )
    assert out.result["all_required_passing"] is True
    assert out.result["checks_passed"] == 2
    assert "savegame.json" in out.observations  # says what it set aside
    _floor_given_back(tmp_path)


def test_every_acceptance_run_step_carries_the_snapshot_and_the_floor():
    """LOAD-BEARING declarations: a step receives only the context keys it
    declares, so without workspace_snapshot the session's unrecorded files
    stay on the floor."""
    interact = load_compiled_flow("interact").steps
    survey = load_compiled_flow("survey").steps
    for step in (
        interact["load_stored_checks"],
        interact["run_acceptance_checks"],
        interact["store_acceptance"],
        survey["store_checks"],
        survey["store_repaired_checks"],
    ):
        assert "workspace_snapshot" in step.context.optional
    assert interact["run_acceptance_checks"].action == "run_goal_acceptance"


def test_other_check_kinds_keep_the_general_runner():
    """An ops task's criteria and the quality gate's plan are not a goal's
    acceptance checks: they stay on run_validation_checks, which runs as it
    always has (the fixture test above runs it)."""
    for flow in ("ops_task", "quality_gate"):
        actions = {s.action for s in load_compiled_flow(flow).steps.values()}
        assert "run_validation_checks" in actions, flow
        assert "run_goal_acceptance" not in actions, flow


@pytest.mark.asyncio
async def test_the_survey_store_probes_cold(tmp_path):
    from agent.actions.survey_actions import action_store_survey_acceptance

    goal = _goal()
    fx, _m = await _after_session(tmp_path, goals=[goal])
    reply = json.dumps(
        {
            "checks": [
                {"goal_id": "g1", "command": C1, "description": "north"},
                {"goal_id": "g1", "command": C2, "description": "look"},
            ]
        }
    )
    out = await action_store_survey_acceptance(
        _si(
            fx,
            {"inference_response": reply, "workspace_snapshot": ["main.py"]},
            {"goals": [{"id": "g1", "description": goal.description}]},
        )
    )
    assert out.result == {"grounded": 1, "unarmed": 0}
    stored = next(g for g in (await fx.load_mission()).goals if g.id == "g1")
    assert [c["command"] for c in stored.acceptance_checks] == [C1, C2]
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_the_regression_sweep_runs_every_check_cold(tmp_path):
    """Between sessions the save is a known transient (the record step ran).
    The wave used to run warm and 8-wide: here every check would fail warm."""
    from agent.actions.mission_actions import action_regression_sweep

    a = _goal(id="a", status="complete", acceptance_grounded=True)
    a.acceptance_checks = [_check(C1, "c1")]
    b = _goal(id="b", status="complete", acceptance_grounded=True)
    b.acceptance_checks = [_check(C2, "c2")]
    fx, mission = await _after_session(
        tmp_path, goals=[a, b], observed=["savegame.json"]
    )

    out = await action_regression_sweep(
        StepInput(
            context={"mission": mission},
            params={},
            meta=FlowMeta(flow_name="mission_control", step_id="regression_sweep_next"),
            effects=fx,
        )
    )
    assert out.result["reopened"] == 0
    assert (a.status, b.status) == ("complete", "complete")
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_the_verify_only_rung_runs_cold(tmp_path):
    from agent.actions.mission_actions import _verify_only_recert

    g = _goal(regression_reopened=True, regression_check_failed=True)
    g.acceptance_checks = [_check(C1, "c1"), _check(C2, "c2")]
    fx, mission = await _after_session(tmp_path, goals=[g], observed=["savegame.json"])

    assert await _verify_only_recert(g, mission, fx) is True
    assert g.status == "complete"
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_authored_checks_run_cold(tmp_path):
    """The attempt ceiling (gate_goal_acceptance) and the fix landing run an
    authored test through _run_authored_checks."""
    fx, mission = await _after_session(tmp_path)
    got = await _run_authored_checks(
        fx, mission, [{"command": C1}, {"command": C2}], snapshot=["main.py"]
    )
    assert got["passed"] is True, got["report"]
    _floor_given_back(tmp_path)


# ── a run that never finished ────────────────────────────────────────


def _interrupted(tmp_path, *, occupant: bytes | None) -> None:
    """What a run killed between set-aside and put-back leaves: the session's
    save in the stash; and, if it was killed mid-check, the check's own
    autosave at the save's path."""
    held = tmp_path / COLD_FLOOR_DIR / "savegame.json"
    held.parent.mkdir(parents=True, exist_ok=True)
    held.write_bytes(SESSION_SAVE)
    (tmp_path / "savegame.json").unlink()
    if occupant is not None:
        (tmp_path / "savegame.json").write_bytes(occupant)


@pytest.mark.asyncio
async def test_a_leftover_stash_is_put_back_at_the_next_block(tmp_path):
    fx, mission = await _after_session(tmp_path)
    _interrupted(tmp_path, occupant=None)
    async with cold_floor(fx, mission, ["main.py"]) as floor:
        # put back first, then set aside again as this block's own floor
        assert floor.aside == ("savegame.json",)
        assert _stash(tmp_path) == ["savegame.json"]
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_a_leftover_stash_is_put_back_at_the_next_session_entry(tmp_path):
    """The session's entry puts it back BEFORE its flush, so the flush and the
    snapshot see the workspace as the interrupted run would have left it: an
    unrecorded save stays (it pre-dates the session), a recorded one goes."""
    fx, _m = await _after_session(tmp_path)
    _interrupted(tmp_path, occupant=None)
    out = await action_snapshot_workspace(_si(fx, step_id="snapshot_workspace"))
    assert "savegame.json" in out.context_updates["workspace_snapshot"]
    _floor_given_back(tmp_path)

    m = await fx.load_mission()
    m.observed_transient_files = ["savegame.json"]
    await fx.save_mission(m)
    _interrupted(tmp_path, occupant=None)
    out = await action_snapshot_workspace(_si(fx, step_id="snapshot_workspace"))
    assert out.result["pre_flushed"] == 1
    assert not (tmp_path / "savegame.json").exists()
    assert _stash(tmp_path) == []


@pytest.mark.asyncio
async def test_a_leftover_whose_place_was_taken_is_kept_not_overwritten(
    tmp_path, caplog
):
    fx, mission = await _after_session(tmp_path)
    occupant = b'{"room": "Library"}'
    _interrupted(tmp_path, occupant=occupant)
    caplog.set_level(logging.WARNING)

    async with cold_floor(fx, mission, ["main.py"]):
        pass

    assert (tmp_path / "savegame.json").read_bytes() == occupant
    kept = list((tmp_path / COLD_FLOOR_KEPT_DIR).rglob("savegame.json"))
    assert len(kept) == 1 and kept[0].read_bytes() == SESSION_SAVE
    assert _stash(tmp_path) == []
    assert any("place was taken" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_floor_that_cannot_be_set_aside_fails_loudly_and_loses_nothing(
    tmp_path,
):
    fx, mission = await _after_session(tmp_path)
    (tmp_path / ".agent").mkdir(exist_ok=True)
    (tmp_path / COLD_FLOOR_DIR).write_text("not a directory")
    with pytest.raises(ColdFloorError):
        async with cold_floor(fx, mission, ["main.py"]):
            pytest.fail("the block must not run on a warm floor")
    assert (tmp_path / "savegame.json").read_bytes() == SESSION_SAVE


@pytest.mark.asyncio
async def test_a_set_aside_that_fails_partway_puts_back_what_it_moved(tmp_path):
    """The second rename refused: the first file goes back before the error,
    and the block never runs."""
    fx, mission = await _after_session(tmp_path)
    (tmp_path / "game.log").write_text("the session's log")

    class _RefusesTheSave(LocalEffects):
        async def run_command(self, command, working_dir=None, timeout=30):
            if command[:3] == ["mv", "--", "savegame.json"]:
                return await super().run_command(["false"], working_dir, timeout)
            return await super().run_command(command, working_dir, timeout)

    refusing = _RefusesTheSave(str(tmp_path), history_mode="off")
    with pytest.raises(ColdFloorError, match="savegame.json"):
        async with cold_floor(refusing, mission, ["main.py"]):
            pytest.fail("the block must not run on a warm floor")
    assert (tmp_path / "game.log").read_text() == "the session's log"
    assert (tmp_path / "savegame.json").read_bytes() == SESSION_SAVE
    assert _stash(tmp_path) == []


@pytest.mark.asyncio
async def test_a_nested_runtime_file_is_set_aside_and_put_back(tmp_path):
    fx, mission = await _after_session(tmp_path)
    (tmp_path / "saves").mkdir()
    (tmp_path / "saves" / "slot1.json").write_bytes(SESSION_SAVE)
    async with cold_floor(fx, mission, ["main.py"]) as floor:
        assert floor.aside == ("savegame.json", "saves/slot1.json")
        assert not (tmp_path / "saves" / "slot1.json").exists()
    assert (tmp_path / "saves" / "slot1.json").read_bytes() == SESSION_SAVE
    assert not (tmp_path / COLD_FLOOR_DIR).exists()
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_interacts_store_step_hands_the_probe_its_snapshot(tmp_path):
    """store_acceptance (action_store_goal_acceptance) on the first pass: the
    session's save is not recorded yet, so only the snapshot names it."""
    from agent.actions.pipeline_actions import action_store_goal_acceptance

    goal = _goal()
    fx, mission = await _after_session(tmp_path, goals=[goal])
    reply = json.dumps({"checks": [{"command": C1, "description": "north"}]})
    out = await action_store_goal_acceptance(
        StepInput(
            context={
                "mission": mission,
                "inference_response": reply,
                "workspace_snapshot": ["main.py"],
            },
            inputs={"goal_id": "g1"},
            meta=FlowMeta(flow_name="interact", step_id="store_acceptance"),
            effects=fx,
        )
    )
    assert [c["command"] for c in out.context_updates["goal_acceptance_checks"]] == [C1]
    _floor_given_back(tmp_path)


@pytest.mark.asyncio
async def test_the_attempt_ceiling_runs_the_authored_test_cold(tmp_path):
    """load_stored_checks (action_gate_goal_acceptance) at the ceiling: the
    authored test is green on the cold floor, so it is not demoted."""
    from agent.actions.pipeline_actions import (
        _AUTHORED_ATTEMPT_CEILING,
        action_gate_goal_acceptance,
    )
    from agent.persistence.models import FailedAttempt

    goal = _goal(
        authored_test={"path": "tests/test_north.py", "command": C1},
        acceptance_checks=[
            {"command": C1, "name": "authored", "required": True, "source": "authored"}
        ],
        failed_attempts=[
            FailedAttempt(
                target_file="main.py",
                flow="file_ops",
                reason="r",
                diagnosis_summary="d",
            )
            for _ in range(_AUTHORED_ATTEMPT_CEILING)
        ],
    )
    fx, _m = await _after_session(tmp_path, goals=[goal])
    out = await action_gate_goal_acceptance(
        StepInput(
            context={"workspace_snapshot": ["main.py"]},
            inputs={"goal_id": "g1"},
            meta=FlowMeta(flow_name="interact", step_id="load_stored_checks"),
            effects=fx,
        )
    )
    assert out.context_updates["goal_acceptance_checks"][0]["required"] is True
    _floor_given_back(tmp_path)
