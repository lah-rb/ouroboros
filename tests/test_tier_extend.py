"""`tier extend`, and the state-integrity fixes that had to land under it.

An arm whose mission parks on its wall inside a FINISHED batch is in
exactly the resumable state `tier pause` produces — `status: paused` with
`cycles_consumed` on disk — but `tier resume` only finds a batch parked by
the explicit pause verb, so there was no way back. step37 sat at 15 of 30
contemplator cycles; deepseek at 22.

Three things already broken made re-entry unsafe, and all three bite
`tier resume` today:

  * `_write_state` was a full overwrite fed PARTIAL callers, so every 30s
    heartbeat dropped `results` and a re-entry narrowed `arms` to the
    remaining queue.
  * `_stage` keyed on the loop index, which on any re-entry restarts at 1
    — `tier resume` on arm 3 of 6 re-stages into `arm01` and stage.py
    rmtree's it first, destroying a DIFFERENT model's artifact.
  * `cp -a` into an existing `<label>_agent` nests instead of refreshing.

And one hazard specific to extend, which turned out to be the load-bearing
safety property: `/tmp/tier/<label>` is keyed by model name alone, so a
later batch running the same model overwrites it. Verified on disk
2026-08-05 — both arms of tier_20260803-151411 had been replaced by the
08-04 re-runs, and both replacements happened to sit at exactly 30 cycles,
so a `cycles < 30` guard would have caught it by luck alone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent.tier import runner as tr
from agent.tier.runner import ArmResult, TierRun


def _state(base: Path, **kw) -> None:
    base.mkdir(parents=True, exist_ok=True)
    base.joinpath("STATE.json").write_text(json.dumps(kw))


def _manifest(base: Path, rows: list[tuple[str, str, str]]) -> None:
    base.mkdir(parents=True, exist_ok=True)
    base.joinpath("MANIFEST.txt").write_text(
        "".join(f"{d}  {c}  {s}\n" for d, c, s in rows)
    )


def _mission(work: Path, **kw) -> None:
    (work / ".agent").mkdir(parents=True, exist_ok=True)
    (work / ".agent" / "mission.json").write_text(json.dumps(kw))


def _run(base: Path, arms: list[str]) -> TierRun:
    return TierRun(arms=arms, base=base)


class TestStateIsAlwaysComplete:
    def test_a_reentry_keeps_every_other_arms_result(self, tmp_path):
        base = tmp_path / "r"
        _state(
            base,
            arms=["a", "b", "c"],
            results=[{"config": c, "status": "completed"} for c in "abc"],
        )
        run = _run(base, ["c"])
        run._adopt_prior_state()
        run._record(ArmResult("c", "completed", minutes=99))
        run._write_state(finished=True)
        data = json.loads((base / "STATE.json").read_text())
        assert [r["config"] for r in data["results"]] == ["a", "b", "c"]
        assert data["results"][2]["minutes"] == 99

    def test_a_reentry_replaces_rather_than_duplicates(self, tmp_path):
        base = tmp_path / "r"
        _state(base, arms=["a"], results=[{"config": "a", "status": "completed"}])
        run = _run(base, ["a"])
        run._adopt_prior_state()
        run._record(ArmResult("a", "completed", minutes=42))
        assert len(run.results) == 1 and run.results[0].minutes == 42

    def test_a_failed_reentry_does_not_erase_a_good_record(self, tmp_path):
        """STATE.json must not end up denying an artifact still on disk."""
        base = tmp_path / "r"
        _state(
            base,
            arms=["a"],
            results=[{"config": "a", "status": "completed", "staged": "s/arm01"}],
        )
        run = _run(base, ["a"])
        run._adopt_prior_state()
        run._record(ArmResult("a", "resume_lost", detail="workspace gone"))
        assert run.results[0].status == "completed"
        assert run.results[0].staged == "s/arm01"
        assert "resume_lost" in run.results[0].detail

    def test_heartbeat_writes_do_not_drop_results(self, tmp_path):
        base = tmp_path / "r"
        base.mkdir()
        run = _run(base, ["a"])
        run.results = [ArmResult("a", "completed")]
        run._write_state(current_arm="a", index=1)  # the heartbeat shape
        assert json.loads((base / "STATE.json").read_text())["results"]

    def test_arms_never_narrows_on_reentry(self, tmp_path):
        base = tmp_path / "r"
        _state(base, arms=["a", "b", "c"], results=[])
        run = _run(base, ["c"])
        run._adopt_prior_state()
        run._write_state(finished=True)
        assert json.loads((base / "STATE.json").read_text())["arms"] == ["a", "b", "c"]

    def test_a_fresh_run_writes_exactly_its_own_arms(self, tmp_path):
        """Pins test_tier_runner.py's atomic-write expectation."""
        base = tmp_path / "r"
        base.mkdir()
        run = _run(base, ["a", "b"])
        run._write_state(finished=True)
        assert json.loads((base / "STATE.json").read_text())["arms"] == ["a", "b"]

    def test_unknown_and_missing_result_keys_are_tolerated(self, tmp_path):
        base = tmp_path / "r"
        _state(
            base,
            arms=["a"],
            results=[{"config": "a", "status": "completed", "from_the_future": 1}],
        )
        run = _run(base, ["a"])
        run._adopt_prior_state()
        assert run.results[0].config == "a"

    def test_corrupt_prior_state_does_not_abort(self, tmp_path):
        base = tmp_path / "r"
        base.mkdir()
        (base / "STATE.json").write_text("{not json")
        run = _run(base, ["a"])
        run._adopt_prior_state()
        assert run.results == []


class TestTheRunDateAndMinutes:
    """Every record of an arm says the day its batch began and how long the arm
    ran: a config's `tier:` stub copies the two (TIER_RUBRIC v2 §2)."""

    def test_every_result_row_and_the_state_carry_the_run_date(self, tmp_path):
        run = _run(tmp_path / "r", ["a"])
        run.base.mkdir()
        run.run_date = "2026-12-12"
        run._record(ArmResult("a", "completed", minutes=42))
        run._write_state(finished=True)
        data = json.loads((run.base / "STATE.json").read_text())
        assert data["run_date"] == "2026-12-12"
        assert data["results"][0]["run_date"] == "2026-12-12"
        assert data["results"][0]["minutes"] == 42

    def test_a_reentry_keeps_the_batch_run_date(self, tmp_path):
        base = tmp_path / "r"
        _state(base, arms=["a"], run_date="2026-12-07", results=[])
        run = _run(base, ["a"])
        run._adopt_prior_state()
        run._record(ArmResult("a", "completed", minutes=90))
        assert run.run_date == "2026-12-07"
        assert run.results[0].run_date == "2026-12-07"

    def test_a_batch_recorded_without_one_is_never_given_todays(self, tmp_path):
        base = tmp_path / "r"
        _state(base, arms=["a"], results=[{"config": "a", "status": "completed"}])
        run = _run(base, ["a"])
        run._adopt_prior_state()
        assert run._adopted and run.run_date == ""

    def test_the_manifest_row_shows_both_and_still_reads_back(self, tmp_path):
        base = tmp_path / "r"
        base.mkdir()
        run = _run(base, ["b"])
        run.run_date = "2026-12-12"
        run._manifest(f"{base}/staged/arm02", "b", "staged", 73)
        row = (base / "MANIFEST.txt").read_text()
        assert row == f"{base}/staged/arm02  b  2026-12-12  73min  staged\n"
        assert tr.manifest_rows(base) == [(f"{base}/staged/arm02", "b", "staged")]
        assert tr.arm_slot(base, "b") == 2


class TestTheStagedSlot:
    def test_slot_comes_from_the_manifest_not_the_loop_index(self, tmp_path):
        """The headline regression: a one-arm re-entry must not write arm01
        over a different model's artifact."""
        base = tmp_path / "r"
        _manifest(
            base,
            [
                (f"{base}/staged/arm{i:02d}", c, "staged")
                for i, c in enumerate("abcde", 1)
            ],
        )
        run = _run(base, ["e"])
        run._adopted = True
        assert run._slot_for(1, "e") == 5

    def test_bracket_labels_resolve(self, tmp_path):
        base = tmp_path / "r"
        _manifest(base, [(f"{base}/staged/arm03", "hy3-reap-200b-a21[c]", "staged")])
        assert tr.arm_slot(base, "hy3-reap-200b-a21[c]") == 3

    def test_an_arm_that_never_staged_gets_a_free_slot(self, tmp_path):
        base = tmp_path / "r"
        _manifest(
            base,
            [
                (f"{base}/staged/arm01", "a", "staged"),
                ("-", "b", "NO_ARTIFACT"),
            ],
        )
        run = _run(base, ["b"])
        run._adopted = True
        assert run._slot_for(1, "b") == 2  # not 1 — that is a's

    def test_fresh_run_numbering_is_unchanged(self, tmp_path):
        """Slots are cited in LADDER.md; a fresh run must keep using the loop
        index even when an earlier arm produced no artifact."""
        base = tmp_path / "r"
        _manifest(base, [("-", "a", "NO_ARTIFACT")])
        run = _run(base, ["a", "b"])
        assert run._slot_for(2, "b") == 2

    def test_malformed_manifest_lines_are_skipped(self, tmp_path):
        base = tmp_path / "r"
        base.mkdir()
        (base / "MANIFEST.txt").write_text("garbage\n\nalso  bad\n")
        assert tr.manifest_rows(base) == []


class TestTheWorkspaceIdentityGuard:
    def test_a_reused_workspace_is_refused(self, tmp_path, monkeypatch):
        """THE incident, with its real numbers. Asserts on the ID MISMATCH,
        not the cycle count — both real replacements sat at exactly 30, so a
        cycles-only guard would have passed them by luck."""
        base = tmp_path / "tier_x"
        _state(base, arms=["step37"], finished=True, results=[{"config": "step37"}])
        (base / "step37_agent").mkdir(parents=True)
        (base / "step37_agent" / "mission.json").write_text(
            json.dumps({"mission_id": "bfec03f24352", "cycles_consumed": 15})
        )
        work = tmp_path / "work" / "step37"
        _mission(work, mission_id="8741c9005b02", status="paused", cycles_consumed=15)

        monkeypatch.setattr(tr, "TIER_WORK_ROOT", tmp_path / "work")
        monkeypatch.setattr(tr, "ROOT", tmp_path)
        (tmp_path / "llmvp" / "configs").mkdir(parents=True)
        (tmp_path / "llmvp" / "configs" / "step37.yaml").write_text(
            "tier:\n  league: contemplator\n"
        )

        row = tr.extend_candidates(base)[0]
        assert row["verdict"] == "workspace_reused"
        assert row["snapshot_id"] == "bfec03f24352"
        assert row["live_id"] == "8741c9005b02"
        # The cycle count alone would NOT have caught it.
        assert row["cycles"] < tr.CONTEMPLATOR_CYCLES

    def test_the_runner_refuses_a_reused_workspace_too(self, tmp_path, monkeypatch):
        """Second enforcement: discovery and boot are seconds apart. The arm's
        workspace is where the runner resolves it (tier_work_dir), holding
        another mission; the arm is refused for THAT, before the server is
        touched. (Until 2026-12-13 this test built its workspace elsewhere,
        so the runner looked in the operator's real runs directory, found
        nothing and returned the same status from the "workspace is gone"
        branch: the guard could be deleted under it.)"""
        base = tmp_path / "r"
        base.mkdir()
        monkeypatch.setattr(tr, "TIER_WORK_ROOT", tmp_path / "work")
        work = tr.tier_work_dir("a", for_create=True)
        _mission(work, mission_id="LIVE", status="paused")
        run = _run(base, ["a"])

        def _server_untouched(*a, **k):
            raise AssertionError("a refused resume must not stop or boot the server")

        monkeypatch.setattr(run, "_stop_server", _server_untouched)
        monkeypatch.setattr(run, "_boot_server", _server_untouched)
        res, control = run._run_arm(
            1,
            "a",
            resume={
                "config": "a",
                "work": str(work),
                "mission_id": "SNAP",
                "consumed_s": 0.0,
            },
        )
        assert res.status == "resume_lost"
        assert "LIVE" in res.detail, "refused for the reused mission, not a lost dir"
        assert control is None


class TestVerdictLadder:
    """Every rung, in order. Order is load-bearing twice over: no_config
    before grinder (a deleted config defaults to grinder and would give the
    wrong remedy), and workspace_reused before the status/cycle checks (a
    reused workspace's numbers belong to someone else)."""

    def _one(
        self,
        tmp_path,
        monkeypatch,
        *,
        status="paused",
        cycles=15,
        league="contemplator",
        config=True,
        epoch="v2",
        cycles_field=True,
        live_id="X",
        snap_id="X",
    ):
        base = tmp_path / "r"
        _state(base, arms=["m"], finished=True, results=[])
        base.joinpath("batch.log").write_text(f"rubric=TIER_RUBRIC_{epoch}.1\n")
        (base / "m_agent").mkdir(parents=True)
        (base / "m_agent" / "mission.json").write_text(
            json.dumps({"mission_id": snap_id})
        )
        work = tmp_path / "work" / "m"
        doc = {"mission_id": live_id, "status": status}
        if cycles_field:
            doc["cycles_consumed"] = cycles
        _mission(work, **doc)
        monkeypatch.setattr(tr, "TIER_WORK_ROOT", tmp_path / "work")
        monkeypatch.setattr(tr, "arm_league", lambda a: (a, league))
        monkeypatch.setattr(tr, "ROOT", tmp_path)
        (tmp_path / "llmvp" / "configs").mkdir(parents=True, exist_ok=True)
        if config:
            (tmp_path / "llmvp" / "configs" / "m.yaml").write_text("x: 1\n")
        return tr.extend_candidates(base)[0]

    @pytest.mark.parametrize(
        "kw,expect",
        [
            ({}, "eligible"),
            ({"cycles": 30}, "budget_spent"),
            ({"status": "completed"}, "mission_completed"),
            ({"status": "active"}, "mission_active"),
            ({"league": "grinder"}, "grinder"),
            ({"config": False}, "no_config"),
            ({"epoch": "v1"}, "foreign_epoch"),
            ({"cycles_field": False}, "no_cycle_record"),
            ({"live_id": "OTHER"}, "workspace_reused"),
        ],
        ids=[
            "eligible",
            "spent",
            "completed",
            "active",
            "grinder",
            "no_config",
            "foreign_epoch",
            "no_cycle_record",
            "reused",
        ],
    )
    def test_the_ladder(self, tmp_path, monkeypatch, kw, expect):
        assert self._one(tmp_path, monkeypatch, **kw)["verdict"] == expect

    def test_a_missing_config_beats_the_grinder_rung(self, tmp_path, monkeypatch):
        """Both conditions true at once: the message must name the config,
        not send the operator to re-league something that does not exist."""
        row = self._one(tmp_path, monkeypatch, config=False, league="grinder")
        assert row["verdict"] == "no_config"

    def test_a_reused_workspace_beats_the_cycle_rung(self, tmp_path, monkeypatch):
        """Its cycle count belongs to a different mission — reporting it as
        this arm's is how the wrong mission gets extended."""
        row = self._one(tmp_path, monkeypatch, live_id="OTHER", cycles=30)
        assert row["verdict"] == "workspace_reused"


class TestBaseClaim:
    def test_a_live_owner_blocks_a_second_worker(self, tmp_path):
        base = tmp_path / "r"
        _state(base, arms=["a"], pid=1)  # pid 1 is always alive
        assert _run(base, ["a"])._claim_base() is False

    def test_a_dead_owner_does_not_block(self, tmp_path):
        base = tmp_path / "r"
        _state(base, arms=["a"], pid=999_999)
        assert _run(base, ["a"])._claim_base() is True

    def test_a_fresh_base_is_claimable(self, tmp_path):
        base = tmp_path / "r"
        base.mkdir()
        assert _run(base, ["a"])._claim_base() is True


class TestAgentSnapshot:
    def test_it_does_not_nest_on_reentry(self, tmp_path):
        """The identity guard reads <label>_agent/mission.json; a nested copy
        would leave it reading a stale snapshot forever."""
        base = tmp_path / "r"
        base.mkdir()
        work = tmp_path / "w"
        _mission(work, mission_id="A")
        run = _run(base, ["m"])
        run._snapshot_agent(work, "m")
        _mission(work, mission_id="B")
        run._snapshot_agent(work, "m")
        assert not (base / "m_agent" / ".agent").exists()
        assert tr.snapshot_mission_id(base, "m") == "B"


class _AtTheServer(Exception):
    """A worker under test reached the server; it stops there."""


class TestTheWorkerGetsTheArmBack:
    """`tier resume` and `tier extend` hand the arm to a DETACHED worker as
    flags (--resume-consumed-s, --_extend) that the worker's branch of
    `tier run` turns back into a resume. If that round trip loses them (a
    renamed flag or attribute), the worker starts the arm FRESH, and a fresh
    arm begins with `rm -rf` of its workspace: the paused arm's hours of work
    are gone and nothing says so. agent/tier/cli.py was 24 % covered when the
    2026-12-13 audit found no test that would see it.

    Each case drives ouroboros.main, the commands' own entry point: the
    command spawns nothing (its worker's argv is captured), then the worker
    runs here on that argv, through the real TierRun, until the arm reaches
    the server, where it stops. The work roots are under tmp (tests/conftest.py)
    and the server's stop and boot raise if reached."""

    @pytest.fixture
    def cli(self, tmp_path, monkeypatch):
        from types import SimpleNamespace

        import ouroboros
        from agent.tier import cli as tier_cli

        monkeypatch.setattr(tier_cli, "RUNS", tmp_path / "runs")
        monkeypatch.setattr(tr, "ROOT", tmp_path)
        configs = tmp_path / "llmvp" / "configs"
        configs.mkdir(parents=True)
        (tmp_path / "llmvp" / "active_config.txt").write_text("production\n")
        spawned: list[list[str]] = []
        seen: list[tuple[str, dict | None]] = []
        real_run_arm = TierRun._run_arm

        def spawn(cmd, base, mode):
            spawned.append(cmd)
            return SimpleNamespace(pid=0)

        def run_arm(self, idx, config, resume=None):
            seen.append((config, resume))
            return real_run_arm(self, idx, config, resume=resume)

        def server(self, *a, **k):
            raise _AtTheServer()

        monkeypatch.setattr(tier_cli, "_spawn_worker", spawn)
        monkeypatch.setattr(TierRun, "_run_arm", run_arm)
        monkeypatch.setattr(TierRun, "_stop_server", server)
        monkeypatch.setattr(TierRun, "_boot_server", server)

        def main(*argv):
            monkeypatch.setattr(sys, "argv", ["ouroboros.py", *argv])
            ouroboros.main()

        def worker():
            """Run the one captured worker as its detached process would."""
            assert len(spawned) == 1, spawned
            cmd = spawned.pop()
            assert cmd[:2] == [sys.executable, "ouroboros.py"]
            with pytest.raises(_AtTheServer):
                main(*cmd[2:])
            return cmd

        return SimpleNamespace(
            main=main, worker=worker, spawned=spawned, seen=seen, configs=configs
        )

    @staticmethod
    def _workspace(label, mission_id):
        """A parked arm's workspace, where the runner looks for it, with
        the work its hours produced."""
        work = tr.tier_work_dir(label, for_create=True)
        _mission(work, mission_id=mission_id, status="paused", cycles_consumed=12)
        (work / "game.py").write_text("hours of work\n")
        return work

    def test_tier_resume_resumes_the_paused_arm_in_its_workspace(self, cli, tmp_path):
        base = tmp_path / "runs" / "tier_20261201-010101"
        _state(
            base,
            pid=999_999_999,
            finished=False,
            paused=True,
            arms=["a", "b"],
            paused_arm={"config": "a", "consumed_s": 2400.0, "prior_elapsed_s": 600.0},
            remaining_arms=["a", "b"],
        )
        work = self._workspace("a", "M1")

        cli.main("tier", "resume")
        cli.worker()

        assert cli.seen == [
            ("a", {"config": "a", "consumed_s": 2400.0, "prior_elapsed_s": 600.0})
        ]
        assert (work / "game.py").read_text() == "hours of work\n"

    def test_tier_extend_resumes_the_short_arm_in_its_workspace(self, cli, tmp_path):
        base = tmp_path / "runs" / "tier_20261201-010101"
        _state(
            base,
            pid=999_999_999,
            finished=True,
            arms=["m"],
            results=[{"config": "m", "status": "completed", "minutes": 95}],
        )
        (base / "m_agent").mkdir()
        (base / "m_agent" / "mission.json").write_text(json.dumps({"mission_id": "M1"}))
        (cli.configs / "m.yaml").write_text("tier:\n  league: contemplator\n")
        work = self._workspace("m", "M1")

        cli.main("tier", "extend", "--run", str(base))
        cmd = cli.worker()

        assert "--_extend" in cmd
        assert cli.seen == [
            (
                "m",
                {
                    "config": "m",
                    "consumed_s": 0.0,
                    "prior_elapsed_s": 95 * 60.0,
                    "mission_id": "M1",
                },
            )
        ]
        assert (work / "game.py").read_text() == "hours of work\n"

    def test_tier_run_starts_both_leagues_fresh(self, cli, tmp_path):
        """A league:both model runs as two labelled arms; a fresh arm starts
        from an empty workspace (here, one a previous batch left)."""
        (cli.configs / "h.yaml").write_text("tier:\n  league: both\n")
        stale = self._workspace("h[c]", "OLD")

        cli.main("tier", "run", "--models", "h")
        cmd = cli.worker()

        assert cmd[cmd.index("--models") + 1] == "h[c],h[g]"
        assert cli.seen == [("h[c]", None)]
        assert stale.is_dir() and not any(stale.iterdir())

    def test_extend_never_guesses_between_two_arms(self, cli, tmp_path, capsys):
        base = tmp_path / "runs" / "tier_20261201-010101"
        _state(base, pid=999_999_999, finished=True, arms=["m", "n"], results=[])
        for label in ("m", "n"):
            (base / f"{label}_agent").mkdir()
            (base / f"{label}_agent" / "mission.json").write_text(
                json.dumps({"mission_id": label})
            )
            (cli.configs / f"{label}.yaml").write_text(
                "tier:\n  league: contemplator\n"
            )
            self._workspace(label, label)

        with pytest.raises(SystemExit) as exit_:
            cli.main("tier", "extend", "--run", str(base))

        assert exit_.value.code == 2 and cli.spawned == []
        assert "name one with --arm" in capsys.readouterr().out

    def test_extend_refuses_to_replace_a_judged_artifact(self, cli, tmp_path):
        base = tmp_path / "runs" / "tier_20261201-010101"
        _state(base, pid=999_999_999, finished=True, arms=["m"], results=[])
        _manifest(base, [(f"{base}/staged/arm03", "m", "staged")])
        (base / "m_agent").mkdir()
        (base / "m_agent" / "mission.json").write_text(json.dumps({"mission_id": "M1"}))
        (cli.configs / "m.yaml").write_text("tier:\n  league: contemplator\n")
        self._workspace("m", "M1")
        ladder = tmp_path / "dev" / "blind_panel" / "LADDER.md"
        ladder.parent.mkdir(parents=True)
        ladder.write_text(f"| 1 | {base.name}/staged/arm03 | m |\n")

        with pytest.raises(SystemExit) as exit_:
            cli.main("tier", "extend", "--run", str(base))
        assert exit_.value.code == 1 and cli.spawned == []

        cli.main("tier", "extend", "--run", str(base), "--replace-judged")
        assert len(cli.spawned) == 1
