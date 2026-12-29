"""Tier batch runner — the failures it was built from.

Every test here is a bug that actually happened, either in the 2026-07-29 shell
version or while porting it. None of them need a server or a model.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.mission_config import parse_duration
from agent.tier import cli as tier_cli
from agent.tier import runner
from agent.tier.inspection import next_inspection_s
from agent.tier.runner import DEGEN_MARKER, TierRun


@pytest.fixture
def run(tmp_path: Path, monkeypatch) -> TierRun:
    # what a machine serves is the test's own, never this one's pointer
    monkeypatch.setattr(runner, "served_here", lambda: "serving")
    base = tmp_path / "tier_run"
    base.mkdir()
    return TierRun(arms=["a", "b"], base=base)


def test_a_fresh_arm_with_no_config_leaves_the_last_workspace(tmp_path, monkeypatch):
    """A fresh arm's first act is to delete its label's last workspace. For a
    name the server cannot resolve (a config renamed or archived) that
    deleted the workspace and then failed at the boot: the arm never ran and
    the last run's artifact was gone. Found 2026-12-14, when the DeepSeek
    configs were archived with their workspaces still on disk."""
    monkeypatch.setattr(runner, "TIER_WORK_ROOT", tmp_path / "tier_work")
    base = tmp_path / "tier_run"
    base.mkdir()
    work = runner.tier_work_dir("no-such-config", for_create=True)
    (work / ".agent").mkdir(parents=True)
    (work / "artifact.py").write_text("kept\n")
    arm = TierRun(arms=["no-such-config"], base=base)

    def untouched(*a, **k):
        raise AssertionError("an arm with no config must not stop or boot the server")

    monkeypatch.setattr(arm, "_stop_server", untouched)
    monkeypatch.setattr(arm, "_boot_server", untouched)
    res, control = arm._run_arm(1, "no-such-config")
    assert (res.status, control) == ("unsupported", None)
    assert res.detail == runner.VERDICT_HELP["no_config"]
    assert (work / "artifact.py").read_text() == "kept\n"


def test_a_resumed_arm_whose_config_states_no_league_is_refused(tmp_path, monkeypatch):
    """The worker's own check meets each arm hours apart, so a config can stop
    stating a league between a batch's start and an arm's turn. `tier resume`
    refuses such a queue before it starts; an arm met in the worker is
    refused before the server or its workspace is touched. Until 2026-12-20
    it ran on as a grinder."""
    configs = tmp_path / "llmvp" / "configs"
    configs.mkdir(parents=True)
    (configs / "m.yaml").write_text("tier:\n  status: not_yet_run\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "TIER_WORK_ROOT", tmp_path / "tier_work")
    work = runner.tier_work_dir("m", for_create=True)
    (work / ".agent").mkdir(parents=True)
    (work / "artifact.py").write_text("kept\n")
    base = tmp_path / "tier_run"
    base.mkdir()
    arm = TierRun(arms=["m"], base=base)

    def untouched(*a, **k):
        raise AssertionError("a refused arm must not stop or boot the server")

    monkeypatch.setattr(arm, "_stop_server", untouched)
    monkeypatch.setattr(arm, "_boot_server", untouched)
    res, control = arm._run_arm(1, "m", resume={"config": "m", "consumed_s": 600.0})
    assert (res.status, control) == ("unsupported", None)
    assert res.detail.startswith("no file in its chain (m.yaml) states tier.league")
    assert "UNSUPPORTED — m: no file in its chain" in (base / "batch.log").read_text()
    assert (work / "artifact.py").read_text() == "kept\n"


class _AtTheAgent(Exception):
    """Raised where a fresh arm would start its agent: the arm got that far."""


@pytest.mark.parametrize(
    "league, override, surveyed",
    [
        ("contemplator", None, True),
        ("grinder", None, True),
        ("grinder", "on", True),
        ("contemplator", "off", False),
    ],
    ids=[
        "contemplator-by-default",
        "grinder-by-default",
        "grinder-told-on",
        "contemplator-told-off",
    ],
)
def test_a_fresh_arm_creates_its_mission_with_the_survey_its_batch_decides(
    tmp_path, monkeypatch, league, override, surveyed
):
    """The functional survey (MissionConfig.functional_survey) is on by
    default in every league (the operator, 2026-12-19: "Make the survey step
    the default."; until then a contemplator arm ran it and a grinder arm did
    not). A batch's `--functional-survey on|off` reaches the arm's `mission
    create` as the same flag; a batch that names none passes none, and the
    mission takes its own default. What the mission ends up with is read
    through the parser and the merge `mission create` itself uses."""
    import ouroboros
    from agent.mission_config import merge_create_flags

    configs = tmp_path / "llmvp" / "configs"
    configs.mkdir(parents=True)
    (configs / "m.yaml").write_text(f"tier:\n  league: {league}\n")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    base = tmp_path / "tier_run"
    base.mkdir()
    (base / "m_server.log").write_text("")
    arm = TierRun(arms=["m"], base=base, functional_survey=override)
    monkeypatch.setattr(arm, "_stop_server", lambda: True)
    monkeypatch.setattr(arm, "_boot_server", lambda serve, slog: "")
    monkeypatch.setattr(arm, "_read_machine", lambda: ("rig", ""))
    calls: list[list[str]] = []

    def run(cmd, **kw):
        calls.append(list(cmd))
        return runner.subprocess.CompletedProcess(cmd, 0, "", "")

    def popen(cmd, **kw):
        raise _AtTheAgent()

    monkeypatch.setattr(runner.subprocess, "run", run)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    with pytest.raises(_AtTheAgent):
        arm._run_arm(1, "m")

    create = next(c for c in calls if "create" in c)
    assert ("--functional-survey" in create) is (override is not None)
    args = ouroboros.build_parser().parse_args(create[2:])
    assert args.functional_survey == override
    assert merge_create_flags(None, vars(args)).functional_survey is surveyed
    assert args.top_phase == arm.top_phase


def test_the_survey_override_is_recorded_for_a_resume(tmp_path):
    """STATE.json carries the override (None: the mission default), which
    `tier resume` continues with unless told otherwise."""
    for override in ("on", "off", None):
        run = TierRun(arms=["a"], base=tmp_path, functional_survey=override)
        run._write_state()
        assert runner.read_state(tmp_path)["functional_survey"] == override


def test_a_survey_override_other_than_on_or_off_is_refused(tmp_path):
    with pytest.raises(ValueError, match="'yes'.*on, off"):
        runner.mission_create_argv("m", tmp_path, "structural", "yes")


class TestControl:
    """A control word must fire ONCE."""

    def test_control_word_is_consumed(self, run: TierRun):
        # The shell version's SKIP sentinel had to be unlinked by hand. Leaving
        # it in place would skip the next arm, and the next, silently ending a
        # whole batch on one keystroke.
        (run.base / "CONTROL").write_text("skip")
        assert run._take_control() == "skip"
        assert run._take_control() is None
        assert not (run.base / "CONTROL").exists()

    @pytest.mark.parametrize("word", ["skip", "stop", "force-stop", "pause"])
    def test_every_control_verb_is_recognised(self, run: TierRun, word: str):
        (run.base / "CONTROL").write_text(word + "\n")
        assert run._take_control() == word

    def test_garbage_is_ignored_but_cleared(self, run: TierRun):
        (run.base / "CONTROL").write_text("halt-and-catch-fire")
        assert run._take_control() is None
        assert not (run.base / "CONTROL").exists(), "a stale word must not linger"

    def test_absent_control_is_none(self, run: TierRun):
        assert run._take_control() is None


class TestAuthoredFileCounting:
    """The 622-vs-9 lesson."""

    def test_prunes_venv_cache_and_agent(self, run: TierRun, tmp_path: Path):
        work = tmp_path / "work"
        for rel in ("main.py", "world.yaml", "pkg/engine.py"):
            p = work / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
        # Noise that once inflated one arm to 622 files against another's 80,
        # reading as a 7x productivity gap. Real counts were 9 and 11.
        for rel in (
            ".venv/lib/thing.py",
            "__pycache__/main.pyc",
            ".ruff_cache/x",
            ".agent/mission.json",
            ".git/HEAD",
            "pkg/__pycache__/engine.pyc",
            "OUTCOME",
        ):
            p = work / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("noise")

        names = sorted(p.name for p in run._authored(work))
        assert names == ["engine.py", "main.py", "world.yaml"]

    def test_nested_cache_dirs_are_pruned_at_any_depth(
        self, run: TierRun, tmp_path: Path
    ):
        work = tmp_path / "w"
        deep = work / "a" / "b" / "__pycache__" / "z.pyc"
        deep.parent.mkdir(parents=True)
        deep.write_text("x")
        assert run._authored(work) == []


class TestTally:
    """An arm's result row carries each count in its own field. From 72b9ccef
    (2026-12-13, which put ``run_date`` fourth in ArmResult) to 2026-12-15 the
    tally and the pause passed their counts by position, one field off: the
    muse arm of 2026-12-15 recorded run_date 17 (its files), files 8 (its
    compiling .py), py_fail its goals line, and 0 degenerations for 8."""

    def test_counts_land_in_their_own_fields(
        self, run: TierRun, tmp_path: Path, monkeypatch
    ):
        work = tmp_path / "work"
        work.mkdir()
        (work / "good.py").write_text("x = 1\n")
        (work / "also_good.py").write_text("y = 2\n")
        (work / "broken.py").write_text("def (:\n")
        (work / "world.yaml").write_text("rooms: []\n")
        rlog = tmp_path / "run.log"
        rlog.write_text(f"{DEGEN_MARKER} one\n{DEGEN_MARKER} two\n")
        monkeypatch.setattr(
            runner.subprocess,
            "run",
            lambda *a, **k: SimpleNamespace(
                stdout="Status: paused\nGoals (3/5 complete):\n", stderr=""
            ),
        )
        res = run._tally("some-config", work, rlog, 123)
        assert (res.status, res.minutes) == ("completed", 123)
        assert (res.files, res.py_ok, res.py_fail) == (4, 2, 1)
        assert res.goals == "Status: paused Goals (3/5 complete):"
        assert res.degenerations == 2
        assert res.run_date == ""  # the batch's date, stamped by _record

    def test_counts_cannot_be_passed_by_position(self):
        with pytest.raises(TypeError):
            runner.ArmResult("c", "completed", 5)


class TestRunDiscovery:
    def test_run_dirs_excludes_sidecar_logs(self, tmp_path: Path, monkeypatch):
        # `tier_*` also matches `tier_driver_<stamp>.log`; without an is_dir
        # filter `status` reported a log FILE as the most recent run.
        monkeypatch.setattr(tier_cli, "RUNS", tmp_path)
        (tmp_path / "tier_20260729-010118").mkdir()
        (tmp_path / "tier_driver_20260729-010118.log").write_text("log")
        assert [p.name for p in tier_cli._run_dirs()] == ["tier_20260729-010118"]

    def test_finished_run_is_not_active(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(tier_cli, "RUNS", tmp_path)
        base = tmp_path / "tier_x"
        base.mkdir()
        import os

        (base / "STATE.json").write_text(
            json.dumps({"pid": os.getpid(), "finished": True})
        )
        assert (
            tier_cli._active_run() is None
        ), "a finished run must not take control verbs"

    def test_dead_worker_is_not_active(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(tier_cli, "RUNS", tmp_path)
        base = tmp_path / "tier_y"
        base.mkdir()
        (base / "STATE.json").write_text(json.dumps({"pid": 999_999_999}))
        assert tier_cli._active_run() is None

    def test_live_unfinished_run_is_active(self, tmp_path: Path, monkeypatch):
        import os

        monkeypatch.setattr(tier_cli, "RUNS", tmp_path)
        base = tmp_path / "tier_z"
        base.mkdir()
        (base / "STATE.json").write_text(json.dumps({"pid": os.getpid()}))
        assert tier_cli._active_run() == base

    def test_corrupt_state_does_not_crash_discovery(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(tier_cli, "RUNS", tmp_path)
        base = tmp_path / "tier_bad"
        base.mkdir()
        (base / "STATE.json").write_text("{not json")
        assert tier_cli._active_run() is None


class TestPauseAndResume:
    """Pause is the interleaving verb: park an arm, free the machine, come back."""

    def test_resumed_arm_keeps_its_place_on_the_clock(self, run: TierRun):
        # The wall is the first inspection; a resume carries the time already
        # run, so the wall comes only as much later as the arm had left.
        wall_s = parse_duration(run.arm_wall("grinder"))
        assert next_inspection_s(0, wall_s) == 7200
        assert next_inspection_s(40 * 60, wall_s) - 40 * 60 == 80 * 60  # at 40min
        # Three pauses must not buy eight hours before anyone is asked.
        assert next_inspection_s(115 * 60, wall_s) - 115 * 60 == 5 * 60

    def test_a_resume_past_the_wall_is_not_inspected_on_boot(self, run: TierRun):
        wall_s = parse_duration(run.arm_wall("grinder"))
        assert next_inspection_s(99_999, wall_s) > 99_999

    def test_pause_keeps_the_current_arm_at_the_head_of_the_queue(
        self, run: TierRun, monkeypatch
    ):
        # The arm being paused is the one to resume, so it stays queued. `stop`
        # drops it — it finished. Getting this backwards either re-runs a
        # finished arm or silently loses an unfinished one.
        run.arms = ["a", "b", "c"]
        monkeypatch.setattr(
            run, "_run_arm", lambda i, c, resume=None: (_stub(c), "pause")
        )
        monkeypatch.setattr(run, "_finish", lambda: None)
        run.execute()
        assert run._remaining == ["a", "b", "c"]

    def test_stop_drops_the_finished_arm_from_the_queue(
        self, run: TierRun, monkeypatch
    ):
        run.arms = ["a", "b", "c"]
        monkeypatch.setattr(
            run, "_run_arm", lambda i, c, resume=None: (_stub(c), "stop")
        )
        monkeypatch.setattr(run, "_finish", lambda: None)
        run.execute()
        assert run._remaining == ["b", "c"]

    def test_only_the_first_arm_of_a_resumed_run_resumes(
        self, run: TierRun, monkeypatch
    ):
        # Everything after the resumed arm must start fresh, or arm 2 would try
        # to `mission resume` a workspace that was never created.
        seen = []
        run.arms = ["a", "b"]
        run.resume_from = {"config": "a", "work": "/tmp/tier/a", "consumed_s": 600}
        monkeypatch.setattr(
            run,
            "_run_arm",
            lambda i, c, resume=None: (seen.append(resume), (_stub(c), None))[1],
        )
        monkeypatch.setattr(run, "_finish", lambda: None)
        run.execute()
        assert seen[0] is not None and seen[1] is None

    def test_paused_run_is_neither_active_nor_lost(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(tier_cli, "RUNS", tmp_path)
        base = tmp_path / "tier_p"
        base.mkdir()
        (base / "STATE.json").write_text(
            json.dumps(
                {
                    "pid": 999_999_999,  # worker exited on pause
                    "finished": False,
                    "paused": True,
                    "paused_arm": {"config": "laguna-xs-2.1", "consumed_s": 2400},
                    "remaining_arms": ["laguna-xs-2.1", "gemma-4-31b"],
                }
            )
        )
        assert (
            tier_cli._active_run() is None
        ), "a paused run must not take live control verbs"
        found = tier_cli._paused_runs()
        assert len(found) == 1 and found[0][0] == base

    def test_finished_run_is_not_offered_for_resume(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(tier_cli, "RUNS", tmp_path)
        base = tmp_path / "tier_f"
        base.mkdir()
        (base / "STATE.json").write_text(
            json.dumps({"pid": 1, "finished": True, "paused": True})
        )
        assert tier_cli._paused_runs() == []

    def test_crashed_run_is_not_offered_for_resume(self, tmp_path: Path, monkeypatch):
        """Unfinished is NOT the same as paused. A worker that died mid-arm
        leaves `finished: false` with no `paused_arm`; offering it for resume
        would KeyError on the way in, and there is nothing to resume TO — the
        mission was never parked, so the arm has no clean restart point."""
        monkeypatch.setattr(tier_cli, "RUNS", tmp_path)
        base = tmp_path / "tier_crashed"
        base.mkdir()
        (base / "STATE.json").write_text(
            json.dumps(
                {
                    "pid": 999_999_999,  # dead worker
                    "finished": False,  # never reached _finish()
                    "current_arm": "gemma-4-31b",
                }
            )
        )  # note: no "paused", no "paused_arm"
        assert tier_cli._paused_runs() == []
        assert tier_cli._active_run() is None


def _stub(config: str):
    from agent.tier.runner import ArmResult

    return ArmResult(config, "completed")


class TestAnArmServedByAVariant:
    """`tier resume --serve`: a paused arm may go on under another config of
    the same model (a routing lean), never under another model."""

    @pytest.fixture
    def configs(self, tmp_path: Path, monkeypatch):
        monkeypatch.setattr(runner, "ROOT", tmp_path)
        root = tmp_path / "llmvp" / "configs"
        (root / "fam").mkdir(parents=True)
        (root / "fam" / "m.yaml").write_text("tier:\n  league: both\n")
        (root / "fam" / "m-lean05.yaml").write_text("extends: m\n")
        (root / "fam" / "m-lean1.yaml").write_text("extends: m-lean05\n")
        (root / "other.yaml").write_text("model:\n  name: other\n")
        (root / "other-lean1.yaml").write_text("extends: other\n")
        (root / "loop-a.yaml").write_text("extends: loop-b\n")
        (root / "loop-b.yaml").write_text("extends: loop-a\n")
        (root / "orphan.yaml").write_text("extends: gone\n")
        return runner

    def test_a_config_is_a_variant_of_where_its_extends_chain_ends(self, configs):
        base = configs.llmvp_config_file("m")
        assert base is not None
        assert configs.config_base("m") == base
        assert configs.config_base("m-lean05") == base
        assert configs.config_base("m-lean1") == base
        assert configs.config_base("other-lean1") == configs.llmvp_config_file("other")
        # A chain that does not end, or names nothing, resolves to no model.
        # Until 2026-12-20 that was a silent None; it is refused now, naming
        # the link that fails, as LLMVP's own config_chain does.
        with pytest.raises(configs.ConfigUnresolved, match="extends cycle"):
            configs.config_base("loop-a")
        with pytest.raises(
            configs.ConfigUnresolved,
            match=r"orphan.yaml extends 'gone', which does not resolve",
        ):
            configs.config_base("orphan")
        with pytest.raises(configs.ConfigUnresolved, match="^missing: no llmvp"):
            configs.config_base("missing")

    @pytest.mark.parametrize(
        "arm, serve",
        [
            ("m", "m-lean1"),
            ("m-lean1", "m"),
            ("m-lean05", "m-lean1"),
            ("m", "m"),
            ("m[c]", "m-lean05"),  # a labelled arm of a league:both model
        ],
    )
    def test_variants_of_one_config_serve_each_others_arms(self, configs, arm, serve):
        assert configs.serve_refusal(arm, serve) == ""

    @pytest.mark.parametrize(
        "arm, serve, why",
        [
            ("m", "other-lean1", "other-lean1 is not a variant of m"),
            ("m", "other", "other is not a variant of m"),
            ("m", "missing", "no llmvp config answers to 'missing'"),
            ("m", "loop-a", "loop-a is not a variant of m"),
            ("m", "orphan", "orphan is not a variant of m"),
        ],
    )
    def test_anything_else_is_refused_with_the_reason(self, configs, arm, serve, why):
        assert why in configs.serve_refusal(arm, serve)


class TestDefaults:
    def test_server_comes_down_after_the_chain(self):
        # A batch is scheduled work, not a service window. Leaving ~75-98GB
        # wired for nobody is the wrong resting state.
        assert TierRun(arms=["a"]).leave_server_up is False

    def test_state_file_is_written_atomically(self, run: TierRun):
        run._write_state(current_arm="a", index=1)
        data = json.loads((run.base / "STATE.json").read_text())
        assert data["current_arm"] == "a" and data["arms"] == ["a", "b"]
        assert not (run.base / "STATE.json.tmp").exists(), "temp file must be renamed"


class TestRubricProvenance:
    """The label naming which instrument scored an arm must come FROM the
    instrument. It was hardcoded `v1.0` and went on saying so after the rubric
    became v1.1 — a provenance field that lies is worse than one that is absent,
    because a later reader has no reason to doubt it."""

    def test_the_real_rubric_resolves_to_a_version_it_actually_contains(self):
        """Against the SHIPPED file, not a fixture — deriving a version is only
        useful if it works on the instrument in the repo. Checked by containment
        rather than by re-running the regex, so the test cannot pass by agreeing
        with a broken implementation."""
        got = runner._rubric_version()
        assert got.startswith("TIER_RUBRIC_v"), got
        version = got.removeprefix("TIER_RUBRIC_v")
        assert version[0].isdigit(), f"no version resolved: {got}"
        first_line = runner.RUBRIC.read_text().lstrip().splitlines()[0]
        assert f"v{version}" in first_line

    def test_it_tracks_the_file_rather_than_a_constant(self, tmp_path, monkeypatch):
        bumped = tmp_path / "TIER_RUBRIC_v1.md"
        bumped.write_text("# TIER_RUBRIC v9.7 — solo artifact scoring\n\nbody\n")
        monkeypatch.setattr(runner, "RUBRIC", bumped)
        assert runner._rubric_version() == "TIER_RUBRIC_v9.7"

    def test_a_missing_rubric_says_so_instead_of_asserting_a_version(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(runner, "RUBRIC", tmp_path / "gone.md")
        assert runner._rubric_version() == "TIER_RUBRIC(unreadable)"

    def test_an_unversioned_header_says_so(self, tmp_path, monkeypatch):
        plain = tmp_path / "TIER_RUBRIC_v1.md"
        plain.write_text("# The rubric\n")
        monkeypatch.setattr(runner, "RUBRIC", plain)
        assert runner._rubric_version() == "TIER_RUBRIC(unversioned)"

    def test_an_empty_rubric_does_not_raise(self, tmp_path, monkeypatch):
        empty = tmp_path / "TIER_RUBRIC_v1.md"
        empty.write_text("")
        monkeypatch.setattr(runner, "RUBRIC", empty)
        assert runner._rubric_version() == "TIER_RUBRIC(unreadable)"


class TestDegenerationCounting:
    """`degen` counts the agent's abort EVENTS in the arm's RUN log.

    Two incidents. The shell heartbeat grepped `degenerat|long-cycle|repetition
    guard` and reported 5 for a single abort, because one event writes several
    matching lines; it nearly went into a record as a five-fold problem. And
    until 2026-07-30 the counters read server.log, while DEGEN_MARKER ("aborted
    the generation as degenerate") is written by the AGENT into run.log: every
    tier arm ever recorded degen=0 (15 arms across every sweep), including a
    laguna-s-2.1-apex arm whose long-cycle guard demonstrably fired. A counter
    that cannot go up reads as a clean run. (The tests here used to count the
    marker in text they wrote with str.count, and read the runner's source:
    moving either count back to server.log passed all of them, the 2026-12-13
    audit.)"""

    @pytest.mark.asyncio
    async def test_one_abort_the_agent_logs_counts_once(self, tmp_path: Path):
        """The abort line comes from the agent's own request path, beside the
        server's chatter about the same event."""
        import logging

        from agent.effects.inference import InferenceEffect

        rlog = tmp_path / "a_run.log"
        rlog.write_text("INFO long-cycle guard armed\n")
        abort = {
            "errors": [
                {
                    "message": "long-cycle repetition (aborted after 48 generated tokens)",
                    "extensions": {
                        "code": "DEGENERATE",
                        "reason": "long-cycle repetition",
                        "tokens_generated": 48,
                    },
                }
            ]
        }

        class _Answer:
            def raise_for_status(self):
                return None

            def json(self):
                return abort

        class _Client:
            async def post(self, *a, **kw):
                return _Answer()

        fx = InferenceEffect(endpoint="http://unused")
        fx._watchdog_grace_s = 3600
        agent_log = logging.getLogger("agent.effects.inference")
        handler = logging.FileHandler(rlog)
        agent_log.addHandler(handler)
        try:
            await fx._request_once_with_watchdog(
                _Client(), {"query": "q", "variables": {"request": {"prompt": "p"}}}
            )
        finally:
            agent_log.removeHandler(handler)
            handler.close()
        with open(rlog, "a") as fh:
            fh.write(
                "INFO degenerate specimen written to logs/runaway_captures/x.txt\n"
            )

        assert runner._degen_count(rlog) == 1
        with open(rlog, "a") as fh:
            fh.write(f"WARNING {DEGEN_MARKER}: cycle period 4 x 12\n")
        assert runner._degen_count(rlog) == 2
        assert runner._degen_count(tmp_path / "never_written.log") == 0

    def test_the_heartbeat_counts_the_run_log_not_the_server_log(
        self, run: TierRun, tmp_path: Path, monkeypatch
    ):
        from agent.tier.runner import ArmWatch

        monkeypatch.setattr(TierRun, "_healthy", staticmethod(lambda: True))
        slog, rlog = run.base / "a_server.log", run.base / "a_run.log"
        slog.write_text(f"WARNING {DEGEN_MARKER}: x\n" * 3)
        rlog.write_text(f"INFO working\nWARNING {DEGEN_MARKER}: long-cycle\n")
        work = tmp_path / "work"
        work.mkdir()
        watch = ArmWatch(config="a", league="grinder", wall="2h", started=time.time())
        run._heartbeat(1, watch, work, slog, rlog, 7200)
        state = json.loads((run.base / "STATE.json").read_text())
        assert state["degenerations"] == 1


class TestThePointerABatchPutsBack:
    """Every arm's boot writes its config into llmvp/active_config.txt, and the
    batch's end puts back what it found. Until 2026-12-29 a batch that found no
    pointer put back a model named in a tracked template; the operator: "it
    assumes we ship a model which we do not"."""

    @pytest.fixture
    def batch(self, tmp_path, monkeypatch):
        """A batch whose one arm does what a boot does to the pointer."""
        (tmp_path / "llmvp" / "configs").mkdir(parents=True)
        (tmp_path / "llmvp" / "configs" / "a.yaml").write_text(
            "tier:\n  league: grinder\n"
        )
        monkeypatch.setattr(runner, "ROOT", tmp_path)
        monkeypatch.setattr(TierRun, "_stop_server", lambda self: True)
        started: list = []

        def boot(self, config, slog):
            started.append(config)
            return ""

        monkeypatch.setattr(TierRun, "_boot_server", boot)

        def run_arm(self, idx, config, resume=None):
            started.append(config)
            runner.pointer_file().write_text(config)
            return _stub(config), None

        monkeypatch.setattr(TierRun, "_run_arm", run_arm)

        def make(**kw):
            base = tmp_path / "tier_run"
            base.mkdir(exist_ok=True)
            return TierRun(arms=["a"], base=base, **kw)

        return SimpleNamespace(make=make, started=started)

    def test_a_batch_puts_back_the_model_it_found(self, batch):
        runner.pointer_file().write_text("serving\n")
        assert batch.make().execute() == 0
        assert runner.pointer_file().read_text().strip() == "serving"

    def test_a_batch_that_found_no_pointer_leaves_none(self, batch):
        run = batch.make()
        assert run.execute() == 0
        assert batch.started == ["a"]
        assert not runner.pointer_file().exists()
        assert "names no model, as it was found" in (run.base / "batch.log").read_text()

    def test_a_resumed_batch_knows_that_none_was_found(self, batch):
        """An interrupted batch leaves its arm's name in the pointer: the
        batch's own record says there was none, so the arm's is not kept."""
        batch.make().execute()
        runner.pointer_file().write_text("a")
        batch.make().execute()
        assert not runner.pointer_file().exists()

    def test_leaving_the_server_up_with_no_pointer_is_refused_by_name(self, batch):
        """The end of such a batch boots what the machine serves, and nothing
        says what that is."""
        run = batch.make(leave_server_up=True)
        assert run.execute() == 1
        assert batch.started == []
        assert runner.LEAVE_UP_REFUSAL in (run.base / "batch.log").read_text()

    def test_tier_run_refuses_it_before_a_run_directory_exists(
        self, batch, tmp_path, monkeypatch, capsys
    ):
        import ouroboros

        monkeypatch.setattr(tier_cli, "RUNS", tmp_path / "runs")
        argv = ["ouroboros.py", "tier", "run", "--models", "a", "--leave-server-up"]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as stop:
            ouroboros.main()
        assert stop.value.code == 1 and batch.started == []
        out = capsys.readouterr().out
        assert runner.LEAVE_UP_REFUSAL in out and "nothing was started" in out
        assert not (tmp_path / "runs").exists()


class TestBootJudgement:
    """An arm's boot is judged by health and the server process, not its log."""

    class _Server:
        def __init__(self, rc):
            self.returncode = rc

        def poll(self):
            return self.returncode

    def _boot(
        self, run, tmp_path, monkeypatch, *, healthy, rc, log_text="", clock=None
    ):
        (tmp_path / "llmvp").mkdir(exist_ok=True)
        monkeypatch.setattr(runner, "ROOT", tmp_path)
        run.clock = SimpleNamespace(time=clock or time.time, sleep=lambda s: None)
        monkeypatch.setattr(TierRun, "_healthy", staticmethod(lambda: healthy))

        def popen(argv, stdout=None, **kw):
            stdout.write(log_text)
            return self._Server(rc)

        monkeypatch.setattr(runner.subprocess, "Popen", popen)
        return run._boot_server("cfg-x", run.base / "x_server.log")

    def test_health_ok_is_up(self, run, tmp_path, monkeypatch):
        # a log quoting a failure decides nothing once health says ok
        got = self._boot(run, tmp_path, monkeypatch, healthy=True, rc=None,
                         log_text="❌ Startup failed: an older line\n")  # fmt: skip
        assert got == ""
        assert (tmp_path / "llmvp" / "active_config.txt").read_text() == "cfg-x"

    def test_a_second_boot_keeps_the_earlier_legs_server_log(
        self, run, tmp_path, monkeypatch
    ):
        """A resumed or extended arm boots its server into the same file name.
        The earlier leg's log is the arm's record (2026-12-16: an extend wrote
        over a two-hour arm's): each boot moves what is there to .leg<N>."""
        slog = run.base / "x_server.log"
        for text in ("leg one\n", "leg two\n", "leg three\n"):
            self._boot(run, tmp_path, monkeypatch, healthy=True, rc=None,
                       log_text=text)  # fmt: skip
        assert slog.read_text() == "leg three\n"
        assert (run.base / "x_server.leg1.log").read_text() == "leg one\n"
        assert (run.base / "x_server.leg2.log").read_text() == "leg two\n"

    def test_a_first_boot_leaves_no_leg_file(self, run, tmp_path, monkeypatch):
        self._boot(run, tmp_path, monkeypatch, healthy=True, rc=None, log_text="a\n")
        assert [p.name for p in run.base.glob("x_server*")] == ["x_server.log"]

    def test_a_server_that_exits_failed_its_boot(self, run, tmp_path, monkeypatch):
        got = self._boot(run, tmp_path, monkeypatch, healthy=False, rc=3)
        assert got == "server exited during boot (exit 3)"

    def test_a_server_that_never_answers_times_out(self, run, tmp_path, monkeypatch):
        ticks = iter(range(0, 10 * runner.BOOT_TIMEOUT_S, 600))
        got = self._boot(
            run,
            tmp_path,
            monkeypatch,
            healthy=False,
            rc=None,
            clock=lambda: next(ticks),
        )
        assert got == f"no healthy server within {runner.BOOT_TIMEOUT_S}s"
