"""Epoch v2.0 W2 — league run protocol + park-at-resumable-point.

The old guard (`target != entry`) let one more mission_control pass run after
budget exhaustion — a pass that DECIDES: it re-certifies, commits a
dispatch_config, and parks with the repair pending (devstral shipped a broken
engine exactly this way). The inverted guard parks at the work→entry boundary
with the finished flow's tail-call inputs persisted for replay.
"""

from __future__ import annotations

import asyncio
import json
import os

import pytest

import agent.tier.runner as tr
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.loop import run_agent
from agent.persistence.models import (
    GoalRecord,
    MissionConfig,
    MissionState,
    ModuleSpec,
    ArchitectureState,
)


def _mission(tmp_path):
    return MissionState(
        objective="t",
        status="active",
        config=MissionConfig(working_directory=str(tmp_path), structural_mode="serial"),
        architecture=ArchitectureState(
            run_command="python m.py",
            creation_order=["m.py"],
            modules=[ModuleSpec(file="m.py", responsibility="all")],
        ),
        goals=[
            GoalRecord(
                description="m",
                type="structural",
                associated_files=["m.py"],
                status="incomplete",
            )
        ],
    )


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _run(mission, fx, max_cycles=1, entry_inputs=None):
    with pytest.raises(RuntimeError, match="parked"):
        asyncio.run(
            run_agent(
                mission_id=mission.id,
                effects=fx,
                flows_dir=os.path.join(ROOT, "flows"),
                prompts_dir=os.path.join(ROOT, "prompts"),
                entry_flow="mission_control",
                entry_inputs=entry_inputs,
                max_cycles=max_cycles,
            )
        )
    return fx._state["mission"]


#: How m.py is checked, as project_ops stores it.
_CHECKED = {
    "files": {".agent/env.json": '{"py": {"syntax": ["true"]}}'},
    "commands": {"true": CommandResult(0, "", "", "true")},
}


def _parked(tmp_path):
    mission = _mission(tmp_path)
    fx = MockEffects(
        mission=mission,
        inference_responses=["```python\n# === FILE: m.py ===\nx = 1\n```"] * 6,
        **_CHECKED,
    )
    return _run(mission, fx, max_cycles=1)


def _run_to_its_end(mission, fx, entry_inputs=None):
    """The agent on ``mission`` with no cycle cap: it returns when the mission's
    own flow terminates."""
    result = asyncio.run(
        run_agent(
            mission_id=mission.id,
            effects=fx,
            flows_dir=os.path.join(ROOT, "flows"),
            prompts_dir=os.path.join(ROOT, "prompts"),
            entry_flow="mission_control",
            entry_inputs=entry_inputs,
            max_cycles=None,
        )
    )
    return result, fx._state["mission"]


class TestCyclesOfAMissionThatEnds:
    """``cycles_consumed`` is the mission's lifetime count of work cycles, and
    the tier runner prints it as the arm's. Only the park paths booked it, so
    an arm that completed in one process read 0 (2026-12-18:
    DeepSeek-V4.1-Flash-1214's structural arm, three cycles, "0 cyc (0.0
    cyc/h)"; the same day's MiMo-V2.6-Flash arm read 3 only because it had
    been paused once)."""

    def test_a_mission_that_completes_unparked_books_its_cycles(self, tmp_path):
        mission = _mission(tmp_path)
        mission.config.top_phase = "structural"
        fx = MockEffects(
            mission=mission,
            inference_responses=["```python\n# === FILE: m.py ===\nx = 1\n```"] * 6,
            **_CHECKED,
        )
        result, done = _run_to_its_end(mission, fx)
        assert result.status == "completed" and done.status == "completed"
        assert done.goals[0].status == "complete"
        assert done.cycles_consumed == 1  # the one work flow that wrote m.py

    def test_a_parked_mission_that_then_completes_counts_each_cycle_once(
        self, tmp_path
    ):
        """One cycle booked by the park; the resumed process books the parked
        report and ends without running a work flow, so it adds nothing."""
        from agent.mission_runner import take_pending_return
        from agent.persistence.manager import PersistenceManager

        mission = _mission(tmp_path)
        mission.config.top_phase = "structural"
        fx = MockEffects(
            mission=mission,
            inference_responses=["```python\n# === FILE: m.py ===\nx = 1\n```"] * 6,
            **_CHECKED,
        )
        parked = _run(mission, fx, max_cycles=1)
        assert (parked.status, parked.cycles_consumed) == ("paused", 1)
        pm = PersistenceManager(str(tmp_path))
        pm.init_agent_dir()
        pm.save_mission(parked)
        on_disk = pm.load_mission()
        inputs = take_pending_return(pm, on_disk)
        on_disk = PersistenceManager(str(tmp_path)).load_mission()
        on_disk.status = "active"
        fx2 = MockEffects(mission=on_disk, inference_responses=[])
        result, done = _run_to_its_end(on_disk, fx2, entry_inputs=inputs)
        assert result.status == "completed" and done.status == "completed"
        assert done.cycles_consumed == 1


class TestParkBoundary:
    def test_the_park_saves_the_finished_flows_report_for_replay(self, tmp_path):
        """The park lands at the work->entry boundary, BEFORE the entry flow
        books the finished flow's report: the goal is still incomplete and the
        tail-call inputs that would book it are what the park saves. (The test
        this replaces checked only that pending_return was a non-empty dict;
        junk there left the suite green, 2026-12-13 audit.)"""
        saved = _parked(tmp_path)
        assert saved.status == "paused"
        assert saved.cycles_consumed == 1
        goal = saved.goals[0]
        assert goal.status == "incomplete" and not goal.reports_archived
        pending = saved.pending_return
        assert pending["mission_id"] == saved.id
        assert pending["last_goal_id"] == goal.id
        assert pending["last_status"] == "success"
        assert pending["last_result"]["directive_report"]["flow"] == "file_ops"

    def test_a_resume_books_the_parked_report_once_and_clears_it_first(self, tmp_path):
        """mission_runner.take_pending_return hands the parked inputs to the
        entry flow so the report books as if the process had continued, and
        clears them from the SAVED mission before the run, so a crash mid-run
        cannot replay them twice. It ran in no test (2026-12-13 audit)."""
        from agent.mission_runner import take_pending_return
        from agent.persistence.manager import PersistenceManager

        pm = PersistenceManager(str(tmp_path))
        pm.init_agent_dir()
        pm.save_mission(_parked(tmp_path))
        parked = pm.load_mission()
        goal_id = parked.goals[0].id

        inputs = take_pending_return(pm, parked)
        assert (inputs["mission_id"], inputs["last_goal_id"]) == (parked.id, goal_id)
        on_disk = PersistenceManager(str(tmp_path)).load_mission()
        assert on_disk.pending_return == {}, "cleared before the run"
        assert take_pending_return(pm, on_disk) is None

        on_disk.status = "active"
        fx = MockEffects(
            mission=on_disk,
            inference_responses=["```python\n# === FILE: m.py ===\nx = 2\n```"] * 6,
            **_CHECKED,
        )
        resumed = _run(on_disk, fx, max_cycles=1, entry_inputs=inputs)
        goal = resumed.goals[0]
        assert goal.status == "complete" and goal.reports_archived == 1
        assert resumed.cycles_consumed == 2

    def test_start_hands_the_parked_inputs_to_the_entry_flow(
        self, tmp_path, monkeypatch
    ):
        """`ouroboros.py start` on a parked mission runs its entry flow with
        the inputs take_pending_return gives back; without them the parked
        report would never book. cmd_start's use of it ran in no test
        (2026-12-13 audit)."""
        import ouroboros
        from agent import mission_runner
        from agent.persistence.manager import PersistenceManager

        pm = PersistenceManager(str(tmp_path))
        pm.init_agent_dir()
        pm.save_mission(_parked(tmp_path))
        runs = []

        def run(effects, **kw):
            runs.append(kw)
            return mission_runner.MissionRunOutcome(parked=True, park_message="x")

        monkeypatch.setattr(mission_runner, "run_mission_isolated", run)
        args = ouroboros.build_parser().parse_args(
            ["start", "--working-dir", str(tmp_path), "--history", "off"]
        )
        ouroboros.cmd_start(args)
        parked = PersistenceManager(str(tmp_path)).load_mission()
        ((kw,),) = [runs]
        assert kw["entry_inputs"]["mission_id"] == parked.id
        assert kw["entry_inputs"]["last_goal_id"] == parked.goals[0].id
        assert parked.pending_return == {}, "cleared before the run"


class TestLeagueResolution:
    """An arm's league comes from its llmvp config: config_league reads it
    through the config's `extends:` chain (tests/test_tier_config_chain.py),
    and an arm with no league to read is REFUSED. Until 2026-12-20 a missing,
    misspelt or unreadable league read as grinder; the operator approved the
    refusal that day, because the league sets an arm's wall and its cycle
    budget and a default ran arms under a protocol nobody stated."""

    def _fake_configs(self, tmp_path, name, tier_block):
        d = tmp_path / "llmvp" / "configs"
        d.mkdir(parents=True, exist_ok=True)
        body = "model:\n  name: x\n"
        if tier_block is not None:
            body += "tier:\n" + tier_block
        (d / f"{name}.yaml").write_text(body)
        return tmp_path

    def test_league_read(self, tmp_path, monkeypatch):
        root = self._fake_configs(tmp_path, "slow", "  league: contemplator\n")
        self._fake_configs(tmp_path, "fast", "  league: grinder\n")
        self._fake_configs(tmp_path, "dual", "  league: both\n")
        self._fake_configs(tmp_path, "plain", "  status: not_yet_run\n")
        monkeypatch.setattr(tr, "ROOT", root)
        assert tr.config_league("slow") == "contemplator"
        assert tr.config_league("fast") == "grinder"
        assert tr.config_league("dual") == "both"
        # These two read "grinder" until 2026-12-20 (an absent key, no file):
        # both are refused now, each naming the config and why.
        with pytest.raises(tr.LeagueMissing, match=r"^plain: no file in its chain"):
            tr.config_league("plain")
        with pytest.raises(tr.ConfigUnresolved, match=r"^missing: no llmvp config"):
            tr.config_league("missing")

    def test_a_misspelt_league_is_refused_naming_the_word(self, tmp_path, monkeypatch):
        root = self._fake_configs(tmp_path, "typo", "  league: contemplater\n")
        monkeypatch.setattr(tr, "ROOT", root)
        says = "typo.yaml states tier.league: 'contemplater'"
        with pytest.raises(tr.LeagueUnknown, match=says):
            tr.config_league("typo")

    def test_league_malformed_yaml_is_refused(self, tmp_path, monkeypatch):
        """Read as grinder until 2026-12-20 (the test was
        test_league_malformed_yaml_defaults_grinder)."""
        d = tmp_path / "llmvp" / "configs"
        d.mkdir(parents=True)
        (d / "broken.yaml").write_text("tier: [unclosed\n  league: what")
        monkeypatch.setattr(tr, "ROOT", tmp_path)
        with pytest.raises(tr.ConfigUnresolved, match="broken.yaml does not read"):
            tr.config_league("broken")

    def test_arm_labels_beat_config(self, tmp_path, monkeypatch):
        """The label decides a labelled arm's league. Until 2026-12-20 this ran
        with no configs at all; a label does not excuse a config that does not
        resolve or states no league, so the model's config is written here and
        the bare and unresolved cases are refused."""
        root = self._fake_configs(tmp_path, "hy3", "  league: both\n")
        monkeypatch.setattr(tr, "ROOT", root)
        assert tr.arm_league("hy3[c]") == ("hy3", "contemplator")
        assert tr.arm_league("hy3[g]") == ("hy3", "grinder")
        with pytest.raises(tr.ConfigUnresolved, match="^gone: "):
            tr.arm_league("gone[c]")
        with pytest.raises(tr.ConfigUnresolved, match="^bare: "):
            tr.arm_league("bare")

    def test_both_without_label_runs_grinder(self, tmp_path, monkeypatch):
        root = self._fake_configs(tmp_path, "dual", "  league: both\n")
        monkeypatch.setattr(tr, "ROOT", root)
        # a bare `dual` arm (expansion bypassed) must still get ONE league
        assert tr.arm_league("dual") == ("dual", "grinder")


class TestCyclesCarry:
    def test_reads_mission_json(self, tmp_path):
        agent_dir = tmp_path / ".agent"
        agent_dir.mkdir()
        (agent_dir / "mission.json").write_text(json.dumps({"cycles_consumed": 12}))
        assert tr.cycles_consumed(tmp_path) == 12

    def test_missing_or_corrupt_is_zero(self, tmp_path):
        assert tr.cycles_consumed(tmp_path) == 0
        agent_dir = tmp_path / ".agent"
        agent_dir.mkdir()
        (agent_dir / "mission.json").write_text("{not json")
        assert tr.cycles_consumed(tmp_path) == 0

    def test_the_wall_follows_the_league(self):
        run = tr.TierRun(arms=["x"], wall="2h")
        # grinder: the stage wall
        assert run.arm_wall("grinder") == "2h"
        # contemplator: its own 4h wall, not the stage wall
        assert run.arm_wall("contemplator") == tr.CONTEMPLATOR_WALL == "4h"
        # an override moves only the contemplator's
        run.contemplator_wall = "16h"
        assert (run.arm_wall("contemplator"), run.arm_wall("grinder")) == ("16h", "2h")
