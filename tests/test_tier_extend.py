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

from agent.paths import mission_archive_root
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
        run._manifest(f"{base}/staged/arm02", "b", "staged", 73, [RIG2])
        row = (base / "MANIFEST.txt").read_text()
        assert row == f"{base}/staged/arm02  b  2026-12-12  73min  {RIG2}  staged\n"
        assert tr.manifest_rows(base) == [(f"{base}/staged/arm02", "b", "staged")]
        assert tr.arm_slot(base, "b") == 2


#: The server's `health { machine }` for the rig (two 3090s, then one) and
#: the Mac, as the runner's query reads it, and the record each one writes.
RIG_CARD = {"description": "NVIDIA GeForce RTX 3090", "totalMib": 24259}
RIG_HEALTH = {"host": "rig", "unifiedMemory": False, "hostMemoryMib": 128_000}
MAC_HEALTH = {
    "host": "mac",
    "unifiedMemory": True,
    "hostMemoryMib": 131_072,
    "gpus": [{"description": "Apple M1 Ultra", "totalMib": 116_000}],
}
RIG2 = "rig: 2x NVIDIA GeForce RTX 3090 (24 GiB)"
RIG1 = "rig: 1x NVIDIA GeForce RTX 3090 (24 GiB)"
MAC = "mac: Apple M1 Ultra, 128 GiB unified"


class TestTheMachine:
    """Every record of an arm names the machine it ran on (operator,
    2026-12-15): a fixed wall means the machine decides how much work a model
    gets done, so the rig with two 3090s, the rig with one and the Mac must
    each read as themselves (TIER_RUBRIC v2 §2)."""

    def test_two_cards_one_card_and_the_mac_each_read_as_themselves(self):
        assert tr.machine_label({**RIG_HEALTH, "gpus": [RIG_CARD] * 2}) == (RIG2, "")
        assert tr.machine_label({**RIG_HEALTH, "gpus": [RIG_CARD]}) == (RIG1, "")
        assert tr.machine_label(MAC_HEALTH) == (MAC, "")

    def test_cards_that_differ_are_each_counted_in_order(self):
        small = {"description": "NVIDIA  GeForce RTX 3060 ", "totalMib": 12_036}
        label, why = tr.machine_label({**RIG_HEALTH, "gpus": [RIG_CARD, small]})
        assert why == ""
        assert label == (
            "rig: 1x NVIDIA GeForce RTX 3090 (24 GiB) + "
            "1x NVIDIA GeForce RTX 3060 (12 GiB)"
        ), "whitespace collapsed: MANIFEST.txt splits on two spaces"

    @pytest.mark.parametrize(
        "machine, why",
        [
            (None, "no machine"),
            ({**RIG_HEALTH, "host": ""}, "no host name"),
            ({**RIG_HEALTH, "gpus": []}, "rig reported no GPU"),
        ],
        ids=["no-machine", "no-host", "no-gpu"],
    )
    def test_what_cannot_be_read_is_unknown_with_its_reason(self, machine, why):
        """A host name alone cannot tell the rig with two cards from the rig
        with one: no GPU table is unknown, never a guess and never ""."""
        label, reason = tr.machine_label(machine)
        assert label == tr.MACHINE_UNKNOWN == "unknown"
        assert why in reason

    @pytest.mark.parametrize(
        "answer, why",
        [
            (ConnectionError("refused"), "did not answer (ConnectionError: refused)"),
            (
                {"errors": [{"message": "Cannot query field 'machine'"}]},
                "refused the query: Cannot query field 'machine'",
            ),
            ({"data": {"health": {"machine": MAC_HEALTH}}}, ""),
        ],
        ids=["no-server", "older-server", "answered"],
    )
    def test_the_runner_asks_the_server_it_booted(self, monkeypatch, answer, why):
        import agent.effects.inference as inference

        asked: list = []

        def graphql_sync(endpoint, query, *a, **k):
            asked.append((endpoint, query))
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(inference, "graphql_sync", graphql_sync)
        label, reason = TierRun._read_machine()
        assert asked == [(tr.ENDPOINT, tr.MACHINE_QUERY)]
        if why:
            assert label == tr.MACHINE_UNKNOWN and why in reason
        else:
            assert (label, reason) == (MAC, "")

    def test_state_carries_it_and_a_reentry_adopts_it(self, tmp_path):
        run = _run(tmp_path / "r", ["a", "b"])
        run.base.mkdir()
        run._record(ArmResult("a", "paused", minutes=40, machines=[RIG2]))
        run._record(ArmResult("b", "unsupported"))
        run._write_state(finished=False, paused=True)
        data = json.loads((run.base / "STATE.json").read_text())
        assert [r["machines"] for r in data["results"]] == [[RIG2], []]
        again = _run(run.base, ["a"])
        again._adopt_prior_state()
        assert [r.machines for r in again.results] == [[RIG2], []]

    def test_the_manifest_row_names_every_machine_and_still_reads_back(self, tmp_path):
        base = tmp_path / "r"
        base.mkdir()
        # rows written before the machine column, then three rows with it
        base.joinpath("MANIFEST.txt").write_text(
            f"{base}/staged/arm01  old  staged\n"
            f"{base}/staged/arm02  older  2026-12-13  90min  staged\n"
        )
        run = _run(base, ["a", "b", "c"])
        run.run_date = "2026-12-15"
        run._manifest(f"{base}/staged/arm03", "a", "staged", 95, [RIG2, MAC])
        run._manifest("-", "b", "UNSUPPORTED", 0, [])
        run._manifest("-", "c", "NO_ARTIFACT", 30, [tr.MACHINE_UNKNOWN])
        rows = (base / "MANIFEST.txt").read_text().splitlines()[2:]
        assert rows == [
            f"{base}/staged/arm03  a  2026-12-15  95min  {RIG2} then {MAC}  staged",
            "-  b  2026-12-15  0min  -  UNSUPPORTED",
            "-  c  2026-12-15  30min  unknown  NO_ARTIFACT",
        ]
        assert [(c, s) for _d, c, s in tr.manifest_rows(base)] == [
            ("old", "staged"),
            ("older", "staged"),
            ("a", "staged"),
            ("b", "UNSUPPORTED"),
            ("c", "NO_ARTIFACT"),
        ]
        assert tr.arm_slot(base, "a") == 3

    def test_the_heartbeat_and_the_summary_name_it(self, tmp_path, monkeypatch):
        from agent.tier.runner import ArmWatch

        base = tmp_path / "r"
        base.mkdir()
        run = _run(base, ["a"])
        monkeypatch.setattr(TierRun, "_healthy", staticmethod(lambda: True))
        watch = ArmWatch(
            config="a",
            league="grinder",
            wall="2h",
            started=0.0,
            machines=[RIG2],
            served=["a", "a-lean1"],
        )
        work = tmp_path / "w"
        work.mkdir()
        run._heartbeat(1, watch, work, base / "s.log", base / "r.log", 7200)
        beat = (base / "HEARTBEAT.txt").read_text()
        assert f"machine        : {RIG2}\n" in beat
        assert "served_by      : a then a-lean1\n" in beat
        state = json.loads((base / "STATE.json").read_text())
        assert state["arm_machines"] == [RIG2]
        assert state["arm_served"] == ["a", "a-lean1"]
        # what `tier resume` continues with
        assert state["top_phase"] == run.top_phase

        monkeypatch.setattr(tr, "ROOT", tmp_path)
        (tmp_path / "llmvp").mkdir()
        monkeypatch.setattr(run, "_stop_server", lambda: True)
        run.production_config = "prod"
        run.results = [ArmResult("a", "completed", minutes=60, machines=[RIG2, MAC])]
        run._finish()
        summary = (base / "batch.log").read_text().split("=== SUMMARY ===")[1]
        assert f"on {RIG2} then {MAC}" in summary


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
        # The arm's config, stating its league: since 2026-12-20 _run_arm
        # reads the league first and refuses an arm with none, which would
        # end this arm before the guard under test is reached.
        monkeypatch.setattr(tr, "ROOT", tmp_path)
        (tmp_path / "llmvp" / "configs").mkdir(parents=True)
        (tmp_path / "llmvp" / "configs" / "a.yaml").write_text(
            "tier:\n  league: contemplator\n"
        )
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
    """Every rung, in order. Order is load-bearing twice over: the config
    refusals (no_config, no_league, bad_league) before grinder (until
    2026-12-20 a deleted config read as grinder and gave the wrong remedy),
    and workspace_reused before the status/cycle checks (a reused
    workspace's numbers belong to someone else).

    ``league`` is what the arm's config states (until 2026-12-20 the ladder
    patched arm_league to answer it, so the refusals, which arm_league now
    raises, could not be reached): None writes a config that states none,
    and ``config=False`` writes no config."""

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
        monkeypatch.setattr(tr, "ROOT", tmp_path)
        (tmp_path / "llmvp" / "configs").mkdir(parents=True, exist_ok=True)
        if config:
            stated = f"tier:\n  league: {league}\n" if league else "x: 1\n"
            (tmp_path / "llmvp" / "configs" / "m.yaml").write_text(stated)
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
            ({"league": None}, "no_league"),
            ({"league": "contemplater"}, "bad_league"),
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
            "no_league",
            "bad_league",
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

    def test_a_config_refusal_carries_its_reason(self, tmp_path, monkeypatch, capsys):
        """`tier extend` prints the refusal's own reason, which names the file
        and the word, not only the rung's help text."""
        row = self._one(tmp_path, monkeypatch, league="contemplater")
        assert "m.yaml states tier.league: 'contemplater'" in row["reason"]
        from agent.tier import cli as tier_cli

        tier_cli._refuse(tmp_path / "r", row)
        assert "m.yaml states tier.league: 'contemplater'" in capsys.readouterr().out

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
    arm begins with an empty workspace: the paused arm's hours of work were
    removed, and nothing said so (archived since 2026-12-25). agent/tier/cli.py was 24 % covered when the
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
    def _leagues(configs, *names, league="contemplator"):
        """A config in ``configs`` stating ``league`` for each of ``names``. Since
        2026-12-20 `tier resume` refuses a queue whose configs do not resolve
        or state no league, and the worker refuses such an arm, so a paused
        batch's arms need configs where these tests had none."""
        for name in names:
            (configs / f"{name}.yaml").write_text(f"tier:\n  league: {league}\n")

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
            top_phase="structural",
            paused_arm={"config": "a", "consumed_s": 2400.0, "prior_elapsed_s": 600.0},
            remaining_arms=["a", "b"],
        )
        self._leagues(cli.configs, "a", "b")
        work = self._workspace("a", "M1")

        cli.main("tier", "resume")
        cmd = cli.worker()

        assert cli.seen == [
            ("a", {"config": "a", "consumed_s": 2400.0, "prior_elapsed_s": 600.0})
        ]
        assert (work / "game.py").read_text() == "hours of work\n"
        # The batch's own top phase, never the default: a structural batch
        # resumed at "quality" runs its arm on into phases it was not set for.
        assert cmd[cmd.index("--top-phase") + 1] == "structural"

    def _paused(self, tmp_path, **kw):
        base = tmp_path / "runs" / "tier_20261201-010101"
        _state(
            base,
            pid=999_999_999,
            finished=False,
            paused=True,
            arms=["a"],
            paused_arm={"config": "a", "consumed_s": 2400.0, "prior_elapsed_s": 0.0},
            remaining_arms=["a"],
            **kw,
        )
        self._leagues(tmp_path / "llmvp" / "configs", "a")
        return base

    def test_tier_resume_names_another_top_phase(self, cli, tmp_path):
        self._paused(tmp_path, top_phase="structural")
        self._workspace("a", "M1")
        cli.main("tier", "resume", "--top-phase", "functional")
        cmd = cli.worker()
        assert cmd[cmd.index("--top-phase") + 1] == "functional"

    def test_tier_resume_refuses_a_batch_that_records_no_top_phase(
        self, cli, tmp_path, capsys
    ):
        """A batch paused before the state carried it: the resume asks for the
        phase and starts nothing; given one, it goes."""
        self._paused(tmp_path)
        self._workspace("a", "M1")
        with pytest.raises(SystemExit) as stop:
            cli.main("tier", "resume")
        assert stop.value.code == 1 and cli.spawned == []
        assert "does not record its top phase" in capsys.readouterr().out

        cli.main("tier", "resume", "--top-phase", "structural")
        cmd = cli.worker()
        assert cmd[cmd.index("--top-phase") + 1] == "structural"

    def test_tier_resume_serve_hands_the_variant_to_the_worker(self, cli, tmp_path):
        """`tier resume --serve`: the paused arm goes on in its workspace, and
        the worker is told which config boots for it."""
        self._paused(tmp_path, top_phase="structural")
        (cli.configs / "a.yaml").write_text("tier:\n  league: contemplator\n")
        (cli.configs / "a-lean1.yaml").write_text("extends: a\n")
        work = self._workspace("a", "M1")

        cli.main("tier", "resume", "--serve", "a-lean1")
        cli.worker()

        assert cli.seen == [
            (
                "a",
                {
                    "config": "a",
                    "consumed_s": 2400.0,
                    "prior_elapsed_s": 0.0,
                    "serve": "a-lean1",
                },
            )
        ]
        assert (work / "game.py").read_text() == "hours of work\n"

    def test_tier_resume_refuses_to_serve_an_arm_from_another_model(
        self, cli, tmp_path, capsys
    ):
        self._paused(tmp_path, top_phase="structural")
        (cli.configs / "a.yaml").write_text("tier:\n  league: contemplator\n")
        (cli.configs / "b-lean1.yaml").write_text("extends: b\n")
        (cli.configs / "b.yaml").write_text("tier:\n  league: contemplator\n")
        self._workspace("a", "M1")
        with pytest.raises(SystemExit) as stop:
            cli.main("tier", "resume", "--serve", "b-lean1")
        assert stop.value.code == 1 and cli.spawned == []
        assert "b-lean1 is not a variant of a" in capsys.readouterr().out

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

    @staticmethod
    def _survey_seen(monkeypatch) -> list:
        """The arms the worker reaches, each with its batch's survey override
        (None: the arm's mission takes the mission default)."""
        seen: list[tuple[str, object]] = []

        def run_arm(self, idx, config, resume=None):
            seen.append((config, self.functional_survey))
            raise _AtTheServer()

        monkeypatch.setattr(TierRun, "_run_arm", run_arm)
        return seen

    @pytest.mark.parametrize(
        "flag, override",
        [([], None), (["--functional-survey", "off"], "off")],
        ids=["mission-default", "told-off"],
    )
    def test_tier_run_hands_the_survey_override_to_the_worker(
        self, cli, monkeypatch, flag, override
    ):
        """The batch's override reaches the worker; a batch that names none
        hands none on."""
        (cli.configs / "g.yaml").write_text("tier:\n  league: grinder\n")
        seen = self._survey_seen(monkeypatch)

        cli.main("tier", "run", "--models", "g", *flag)
        cmd = cli.worker()

        assert ("--functional-survey" in cmd) is bool(flag)
        assert seen == [("g", override)]

    @pytest.mark.parametrize(
        "recorded, flag, override",
        [
            ("on", [], "on"),
            (None, [], None),
            ("on", ["--functional-survey", "off"], "off"),
        ],
        ids=["keeps-on", "keeps-mission-default", "told-off"],
    )
    def test_tier_resume_keeps_the_batchs_survey_override(
        self, cli, tmp_path, monkeypatch, recorded, flag, override
    ):
        """The paused batch's override, unless this resume names another —
        for the arms the resumed batch creates after the paused one."""
        self._paused(tmp_path, top_phase="structural", functional_survey=recorded)
        (cli.configs / "a.yaml").write_text("tier:\n  league: contemplator\n")
        self._workspace("a", "M1")
        seen = self._survey_seen(monkeypatch)

        cli.main("tier", "resume", *flag)
        cmd = cli.worker()

        named = cmd[cmd.index("--functional-survey") + 1] if override else None
        assert named == override
        assert seen == [("a", override)]

    def test_tier_run_starts_both_leagues_fresh(self, cli, tmp_path):
        """A league:both model runs as two labelled arms; a fresh arm starts
        from an empty workspace: the mission that was in it is archived
        (tests/test_mission_aside.py)."""
        from agent.mission_runner import build_and_save_mission

        (cli.configs / "h.yaml").write_text("tier:\n  league: both\n")
        stale = tr.tier_work_dir("h[c]", for_create=True)
        stale.mkdir(parents=True)
        old = build_and_save_mission(str(stale), "the last batch's")

        cli.main("tier", "run", "--models", "h")
        cmd = cli.worker()

        assert cmd[cmd.index("--models") + 1] == "h[c],h[g]"
        assert cli.seen == [("h[c]", None)]
        assert stale.is_dir() and not any(stale.iterdir())
        (kept,) = mission_archive_root().iterdir()
        assert kept.name.endswith(old.id)

    def test_a_variant_of_a_both_model_runs_both_leagues(self, cli):
        """The expansion reads the league through the chain: a variant that
        states none of its own runs both of its base's leagues."""
        (cli.configs / "h.yaml").write_text("tier:\n  league: both\n")
        (cli.configs / "h-lean1.yaml").write_text("extends: h\n")

        cli.main("tier", "run", "--models", "h-lean1")
        cmd = cli.worker()

        assert cmd[cmd.index("--models") + 1] == "h-lean1[c],h-lean1[g]"

    def test_tier_run_refuses_every_model_with_no_league_at_once(
        self, cli, tmp_path, capsys
    ):
        """Every model's league is read before anything starts, and a batch
        with any model that has none is refused whole, naming each config and
        why: no run directory, no worker, no server. Until 2026-12-20 each of
        these ran as a grinder."""
        self._leagues(cli.configs, "g", league="grinder")
        (cli.configs / "plain.yaml").write_text("tier:\n  status: not_yet_run\n")
        (cli.configs / "typo.yaml").write_text("tier:\n  league: grindr\n")
        (cli.configs / "kid.yaml").write_text("extends: gone\n")

        with pytest.raises(SystemExit) as stop:
            cli.main("tier", "run", "--models", "g,missing,plain,typo[c],kid")

        out = capsys.readouterr().out
        assert stop.value.code == 1 and cli.spawned == []
        assert not (tmp_path / "runs").exists(), "no run directory for a refusal"
        assert "REFUSED: tier run — 4 config(s) cannot run an arm" in out
        for said in (
            "  missing: no llmvp config by that name",
            "  plain: no file in its chain (plain.yaml) states tier.league",
            "  typo: typo.yaml states tier.league: 'grindr'",
            "  kid: kid.yaml extends 'gone', which does not resolve",
        ):
            assert said in out
        assert "  g:" not in out

    def test_tier_resume_refuses_a_queue_with_no_league_to_read(
        self, cli, tmp_path, capsys
    ):
        """A paused batch's queue is read again before its worker starts: a
        config that has stopped stating a league since refuses the resume, and
        the batch stays paused, to resume once it does."""
        base = tmp_path / "runs" / "tier_20261201-010101"
        _state(
            base,
            pid=999_999_999,
            finished=False,
            paused=True,
            arms=["a", "b"],
            top_phase="structural",
            paused_arm={"config": "a", "consumed_s": 2400.0, "prior_elapsed_s": 0.0},
            remaining_arms=["a", "b"],
        )
        self._leagues(cli.configs, "a")
        (cli.configs / "b.yaml").write_text("tier:\n  league: maybe\n")
        self._workspace("a", "M1")

        with pytest.raises(SystemExit) as stop:
            cli.main("tier", "resume")

        out = capsys.readouterr().out
        assert stop.value.code == 1 and cli.spawned == []
        assert "  b: b.yaml states tier.league: 'maybe'" in out
        assert tr.read_state(base)["paused"] is True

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
