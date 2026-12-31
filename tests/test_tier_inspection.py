"""The tier wall is an inspection point, not a kill (TIER_RUBRIC v2 §2, 2026-12-12).

Owner's ruling: "With the peek funcrionality the protocol should shift from a
hard wall to simple inspection and report for judgement." The December audit
measured why: the wall cut three of MiMo's build turns while they were still
generating, 697 minutes in all.

No server and no model: the peek is a fake source, the agent a fake process,
and time a fake clock the runner's sleeps advance.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.tier import cli as tier_cli
from agent.tier import inspection as ins
from agent.tier import runner
from agent.tier.runner import JUDGEMENT_FILE, STOP_GRACE_S, ArmWatch, TierRun

WALL = "10m"
WALL_S = 600


class Clock:
    def __init__(self) -> None:
        self.t = 2_000_000_000.0

    def time(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class FakeAgent:
    """The agent process: runs until ``ends_at`` (None = forever), parks
    ``park_after_s`` after a mission pause when ``parks`` is set."""

    def __init__(self, clock: Clock, ends_at=None, parks=True, park_after_s=120):
        self.clock, self.ends_at = clock, ends_at
        self.parks, self.park_after_s = parks, park_after_s
        self.returncode = None
        self.terminated = self.killed = False

    def poll(self):
        if (
            self.returncode is None
            and self.ends_at is not None
            and self.clock.t >= self.ends_at
        ):
            self.returncode = 0
        return self.returncode

    def paused(self) -> None:
        if self.parks:
            self.ends_at = self.clock.t + self.park_after_s

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def growing(clock: Clock, start: float, rate: float = 5.0):
    """A generation producing ``rate`` chars a second since ``start``."""

    def read(tail):
        n = int((clock.t - start) * rate)
        text = "".join(f"step {i}: placing room {i}.\n" for i in range(n // 26 + 1))
        return [
            {
                "key": "ouro-build",
                "state": "generating",
                "elapsedSeconds": clock.t - start,
                "now": "thinking",
                "thinking": text[-tail:] if tail else "",
                "answer": "",
                "thinkingChars": n,
                "answerChars": 0,
                "rawChars": n,
            }
        ]

    return read


def frozen(chars: int):
    """A generation in flight that produces nothing more."""

    def read(tail):
        return [
            {
                "key": "ouro-stuck",
                "state": "generating",
                "elapsedSeconds": 9000.0,
                "now": "answer",
                "thinking": "",
                "answer": ("x" * chars)[-tail:] if tail else "",
                "thinkingChars": 0,
                "answerChars": chars,
                "rawChars": chars,
            }
        ]

    return read


@pytest.fixture
def arm(tmp_path: Path, monkeypatch):
    """A TierRun with one arm past nothing yet, its workspace, and fakes."""
    clock = Clock()
    monkeypatch.setattr(TierRun, "_healthy", staticmethod(lambda: True))
    base = tmp_path / "tier_run"
    base.mkdir()
    work = tmp_path / "work"
    (work / ".agent").mkdir(parents=True)
    (work / ".agent" / "mission.json").write_text(
        json.dumps(
            {
                "status": "active",
                "cycles_consumed": 0,
                "goals": [{"status": "complete"}, {"status": "incomplete"}],
            }
        )
    )
    (work / "game.py").write_text("print('title')\n")
    run = TierRun(arms=["m"], base=base, clock=clock)
    run._read_health = lambda: {"generationPhase": "generating", "promptTokens": 9}
    pauses: list = []
    agent_box: dict = {}

    def fake_run(argv, **kw):
        if "pause" in argv:
            pauses.append(argv)
            agent_box["agent"].paused()

        class Done:
            returncode, stdout, stderr = 0, "", ""

        return Done()

    monkeypatch.setattr(runner.subprocess, "run", fake_run)

    def watch_it(agent: FakeAgent, peek, on_inspection=None):
        agent_box["agent"] = agent
        calls = {"n": 0}

        def read_peek(tail):
            # The second read of each inspection is the one with a window.
            if tail and on_inspection:
                calls["n"] += 1
                on_inspection(calls["n"])
            return peek(tail)

        run._read_peek = read_peek
        watch = ArmWatch(
            config="m", league="grinder", wall=WALL, started=clock.t, clock=clock
        )
        rlog = base / "m_run.log"
        rlog.write_text("INFO | working\n")
        result = run._watch_arm(1, watch, agent, work, base / "m_server.log", rlog)
        return watch, result

    return run, clock, base, watch_it, pauses


def judge(base: Path, answer: str, inspection: int = 1) -> None:
    (base / JUDGEMENT_FILE).write_text(
        json.dumps({"answer": answer, "arm": "m", "inspection": inspection, "by": "op"})
    )


class TestSchedule:
    def test_first_inspection_is_the_wall_then_every_period(self):
        assert ins.next_inspection_s(0, 7200) == 7200
        assert ins.next_inspection_s(7199, 7200) == 7200
        assert ins.next_inspection_s(7200, 7200) == 7200 + ins.INSPECT_EVERY_S
        assert ins.next_inspection_s(7200 + 61, 7200) == 7200 + ins.INSPECT_EVERY_S
        assert (
            ins.next_inspection_s(7200 + ins.INSPECT_EVERY_S, 7200)
            == 7200 + 2 * ins.INSPECT_EVERY_S
        )

    def test_a_resumed_arm_keeps_its_place_on_the_clock(self):
        """Paused 40 minutes into a 2h wall, the arm reaches the wall 80
        minutes after the resume, not two hours: three pauses must not buy
        three fresh walls before anyone is asked."""
        consumed = 40 * 60
        assert ins.next_inspection_s(consumed, 7200) - consumed == 80 * 60


class TestObserve:
    def _row(self, key, raw, state="generating", **kw):
        return {"key": key, "state": state, "rawChars": raw, **kw}

    def test_growth_between_the_reads_is_producing(self):
        gens, ended = ins.observe([self._row("a", 100)], [self._row("a", 160)], {})
        assert (gens[0].grew, gens[0].stalls, gens[0].jammed) == (60, 0, False)
        assert ended == []

    def test_two_stalled_inspections_are_a_jam(self):
        g1, _ = ins.observe([self._row("a", 500)], [self._row("a", 500)], {})
        assert g1[0].stalls == 1 and not g1[0].jammed
        g2, _ = ins.observe(
            [self._row("a", 500)], [self._row("a", 500)], ins.tracks(g1)
        )
        assert g2[0].stalls == ins.JAM_INSPECTIONS and g2[0].jammed

    def test_growth_since_the_last_inspection_restarts_the_count(self):
        """A 60-second pause in output is not half a jam when the generation
        moved on in the half hour since: the count needs nothing new across
        the inspections, not two quiet minutes."""
        g1, _ = ins.observe([self._row("a", 500)], [self._row("a", 500)], {})
        g2, _ = ins.observe(
            [self._row("a", 900)], [self._row("a", 900)], ins.tracks(g1)
        )
        assert g2[0].stalls == 1 and not g2[0].jammed

    def test_a_generation_with_no_text_never_counts(self):
        """Reading a long prompt looks exactly like this (GLM-5.3 full read
        12,764 tokens for 14 minutes before its first token)."""
        prev: dict = {}
        for _ in range(5):
            gens, _ = ins.observe([self._row("a", 0)], [self._row("a", 0)], prev)
            prev = ins.tracks(gens)
        assert gens[0].stalls == 0 and not gens[0].jammed

    def test_started_and_ended_between_the_reads(self):
        gens, ended = ins.observe(
            [self._row("old", 300)], [self._row("new", 40)], {"old": (300, 0)}
        )
        assert [g.key for g in gens] == ["new"] and gens[0].grew is None
        assert ended == ["old"]

    def test_finished_rows_are_not_in_flight(self):
        gens, _ = ins.observe([], [self._row("a", 9, state="completed")], {})
        assert gens == []

    def test_repetition_is_counted_in_the_current_channel(self):
        orbit = "The boss is weak to the lantern. " * 40
        gens, _ = ins.observe(
            [self._row("a", 100)],
            [self._row("a", 2000, now="thinking", thinking=orbit, answer="")],
            {},
        )
        assert gens[0].repeat_channel == "thinking" and gens[0].repeats >= 1
        plain = "".join(f"line {i} of new prose\n" for i in range(200))
        gens, _ = ins.observe(
            [self._row("a", 100)],
            [self._row("a", 2000, now="thinking", thinking=plain)],
            {},
        )
        assert gens[0].repeats == 0


class TestMissionEvidence:
    DOC = {"status": "active", "goals": [{"status": "complete"}] * 3 + [{}]}

    def test_the_latest_cycle_step_and_turn_of_the_latest_run(
        self, tmp_path, monkeypatch
    ):
        from agent.history import reader

        (tmp_path / ".agent" / "history").mkdir(parents=True)
        events = [
            {"event_type": "cycle_start", "cycle": 3, "flow": "design_and_plan"},
            {"event_type": "cycle_start", "cycle": 4, "flow": "build_structure"},
            {"event_type": "step_end", "flow": "build_structure", "step": "plan",
             "resolver_decision": "generate_all", "wall_time": "2026-12-12T10:00:00+00:00"},
            {"event_type": "command_run"},
        ]  # fmt: skip
        turns = [
            {"flow": "design_and_plan", "step": "critique", "cycle": 3},
            {"flow": "build_structure", "step": "plan", "cycle": 4,
             "generated_tokens": 812, "truncated": False, "degenerate": False},
        ]  # fmt: skip
        monkeypatch.setattr(reader, "latest_run_id", lambda d: "run-b")
        monkeypatch.setattr(reader, "load_events", lambda d, rid, **k: events)
        monkeypatch.setattr(reader, "load_turns", lambda d, rid, **k: turns)
        got = ins.mission_evidence(tmp_path, self.DOC)
        assert (got["goals_done"], got["goals_total"]) == (3, 4)
        assert got["cycle"]["cycle"] == 4 and got["cycle"]["flow"] == "build_structure"
        assert (got["step"]["step"], got["step"]["next"]) == ("plan", "generate_all")
        assert got["turn"]["generated_tokens"] == 812
        assert "history_error" not in got

    def test_a_store_with_no_run_is_reported_as_empty(self, tmp_path):
        """(A bracketed `<label>[c]/` workspace is read like any other since
        eceef1bb: tests/test_bracket_workspace.py. The report used to blame
        glob characters, a cause already fixed, 2026-12-13.)"""
        work = tmp_path / "mimo[c]"
        (work / ".agent" / "history" / "runs").mkdir(parents=True)
        got = ins.mission_evidence(work, self.DOC)
        assert (
            got["history_error"] == "the history store holds no run the reader can list"
        )

    def test_a_reader_failure_is_reported_never_raised(self, tmp_path, monkeypatch):
        from agent.history import reader

        (tmp_path / ".agent" / "history").mkdir(parents=True)

        def broken(d):
            raise FileNotFoundError("part file compacted away")

        monkeypatch.setattr(reader, "latest_run_id", broken)
        got = ins.mission_evidence(tmp_path, self.DOC)
        assert got["history_error"].startswith("FileNotFoundError")
        assert got["goals_done"] == 3


class TestTheWallInspects:
    def test_an_arm_at_its_wall_is_inspected_not_killed(self, arm):
        run, clock, base, watch_it, pauses = arm
        t0 = clock.t
        agent = FakeAgent(clock, ends_at=t0 + WALL_S + 2 * ins.INSPECT_EVERY_S + 300)
        watch, (control, ended_by) = watch_it(agent, growing(clock, t0))
        assert (control, ended_by) == (None, None), "the arm ended on its own"
        assert not agent.terminated and not agent.killed and pauses == []
        # inspected at the wall, then every period, with no answer given
        assert [i["n"] for i in watch.inspections] == [1, 2, 3]
        assert [i["arm_min"] for i in watch.inspections] == [11, 41, 71]
        assert watch.judgements == []

    def test_the_report_carries_the_peek_evidence(self, arm):
        run, clock, base, watch_it, _ = arm
        t0 = clock.t
        agent = FakeAgent(clock, ends_at=t0 + WALL_S + 200)
        watch, _ = watch_it(agent, growing(clock, t0))
        report = Path(watch.inspections[0]["report"])
        assert report.parent == base and report.name == "m_inspection_01.txt"
        text = report.read_text()
        assert "producing: +300 chars in 60s" in text  # two reads a minute apart
        assert "ouro-build" in text and "placing room" in text  # its newest text
        assert "goals 1/2 complete" in text  # the mission's own state
        assert "last file written: game.py" in text
        assert "ouroboros.py tier judge continue" in text
        assert watch.inspections[0]["headline"].startswith("producing: +300 chars")
        state = json.loads((base / "STATE.json").read_text())
        assert state["inspection"]["report"] == str(report)

    def test_continue_lets_it_run_to_the_next_inspection(self, arm):
        run, clock, base, watch_it, pauses = arm
        t0 = clock.t
        agent = FakeAgent(clock, ends_at=t0 + WALL_S + ins.INSPECT_EVERY_S + 300)

        def answer(n):
            if n == 1:
                judge(base, "continue")

        watch, result = watch_it(agent, growing(clock, t0), on_inspection=answer)
        assert result == (None, None) and not agent.terminated and pauses == []
        assert len(watch.inspections) == 2, "inspected again at the next point"
        (given,) = watch.judgements
        assert (given["answer"], given["inspection"], given["by"]) == (
            "continue",
            1,
            "op",
        )
        state = json.loads((base / "STATE.json").read_text())
        assert state["judgements"][0]["answer"] == "continue"

    def test_stop_ends_it_through_the_polite_stop(self, arm):
        run, clock, base, watch_it, pauses = arm
        t0 = clock.t
        agent = FakeAgent(clock, ends_at=None, parks=True)

        watch, result = watch_it(
            agent, growing(clock, t0), on_inspection=lambda n: judge(base, "stop")
        )
        assert result == (None, "stopped_after_inspection")
        assert len(pauses) == 1 and not agent.terminated, "it parked cleanly"
        assert watch.judgements[0]["answer"] == "stop"

    def test_stop_terminates_an_arm_that_does_not_park(self, arm):
        run, clock, base, watch_it, pauses = arm
        t0 = clock.t
        agent = FakeAgent(clock, ends_at=None, parks=False)
        _, result = watch_it(
            agent, growing(clock, t0), on_inspection=lambda n: judge(base, "stop")
        )
        assert result == (None, "stopped_after_inspection")
        assert pauses and agent.terminated
        assert clock.t - t0 >= WALL_S + STOP_GRACE_S, "after the grace, not before"

    def test_two_inspections_with_no_new_token_stop_it_as_jammed(self, arm):
        run, clock, base, watch_it, pauses = arm
        agent = FakeAgent(clock, ends_at=None, parks=False)
        watch, result = watch_it(agent, frozen(5000))
        assert result == (None, "jammed")
        assert [i["jammed"] for i in watch.inspections] == [False, True]
        assert pauses and agent.terminated
        report = Path(watch.inspections[-1]["report"]).read_text()
        assert "JAMMED" in report and "No answer is needed" in report

    def test_a_growing_generation_never_trips_the_jam_bound(self, arm):
        run, clock, base, watch_it, pauses = arm
        t0 = clock.t
        # slower than the slowest config measured: one char every 2 seconds
        agent = FakeAgent(clock, ends_at=t0 + WALL_S + 5 * ins.INSPECT_EVERY_S + 300)
        watch, result = watch_it(agent, growing(clock, t0, rate=0.5))
        assert result == (None, None) and not agent.terminated
        assert len(watch.inspections) == 6
        assert not any(i["jammed"] for i in watch.inspections)

    def test_a_judgement_for_another_arm_is_dropped(self, arm):
        run, clock, base, watch_it, pauses = arm
        t0 = clock.t
        agent = FakeAgent(clock, ends_at=t0 + WALL_S + 300)

        def wrong_arm(n):
            (base / JUDGEMENT_FILE).write_text(
                json.dumps({"answer": "stop", "arm": "other", "inspection": 1})
            )

        watch, result = watch_it(agent, growing(clock, t0), on_inspection=wrong_arm)
        assert result == (None, None) and watch.judgements == [] and pauses == []
        assert not (base / JUDGEMENT_FILE).exists(), "consumed, not left to linger"


class TestTheRecord:
    def _run_arm(
        self,
        tmp_path,
        monkeypatch,
        ended_by,
        judgements,
        *,
        machine=("rig: 2x NVIDIA GeForce RTX 3090 (24 GiB)", ""),
        prior=None,
        control=None,
        serve=None,
        mission=None,
    ):
        """One arm through _run_arm. ``machine`` is what the booted server
        reports (machine_label's pair); ``prior`` is the arm's row from its
        earlier legs, which makes this leg a resume of its parked workspace;
        ``serve`` is what `tier resume --serve` named for it; ``mission`` is
        mission.json (before the leg, after it)."""
        monkeypatch.setattr(runner, "TIER_WORK_ROOT", tmp_path / "tier_work")
        base = tmp_path / "tier_run"
        base.mkdir()
        run = TierRun(arms=["slow[c]"], base=base)
        resume = None
        if prior is not None:
            run.results = [prior]
            (runner.TIER_WORK_ROOT / "slow[c]" / ".agent").mkdir(parents=True)
            resume = {"config": "slow[c]", "consumed_s": 600.0}
            if serve:
                resume["serve"] = serve
        argv_seen: list = []
        self.booted = []

        class Proc:
            returncode = 0

            def wait(self, timeout=None):
                return 0

        doc = runner.TIER_WORK_ROOT / "slow[c]" / ".agent" / "mission.json"

        def write_mission(which):
            if mission:
                doc.parent.mkdir(parents=True, exist_ok=True)
                doc.write_text(json.dumps(mission[which]))

        def popen(argv, **kw):
            argv_seen.append(argv)
            return Proc()

        class Done:
            returncode, stdout, stderr = 0, "Status: active\n", ""

        monkeypatch.setattr(runner.subprocess, "Popen", popen)
        monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: Done())
        monkeypatch.setattr(run, "_stop_server", lambda: True)
        # "slow" is a league:both model's config. Until 2026-12-20 this patched
        # the name lookup to find any name; _run_arm now reads the arm's
        # league through the config's chain first and refuses an arm whose
        # config states none, so the config is written for real.
        monkeypatch.setattr(runner, "ROOT", tmp_path)
        (tmp_path / "llmvp" / "configs").mkdir(parents=True)
        (tmp_path / "llmvp" / "configs" / "slow.yaml").write_text(
            "tier:\n  league: both\n"
        )

        def boot(cfg, slog):
            self.booted.append(cfg)
            slog.write_text("up\n")
            return ""

        monkeypatch.setattr(run, "_boot_server", boot)
        monkeypatch.setattr(run, "_read_machine", lambda: machine)
        staged: list = []

        def stage(work, slot, config, minutes, machines, **parked):
            staged.append(machines)
            run._manifest("-", config, "staged", minutes, machines, **parked)

        monkeypatch.setattr(run, "_stage", stage)
        monkeypatch.setattr(run, "_snapshot_agent", lambda work, config: None)

        def watched(idx, watch, proc, work, slog, rlog):
            write_mission(1)
            watch.started -= watch.wall_s + 40 * 60  # 40 minutes past its wall
            watch.inspections += [
                {"n": 1, "arm_min": 250, "jammed": False},
                {"n": 2, "arm_min": 280, "jammed": ended_by == "jammed"},
            ]
            watch.judgements += judgements
            return control, ended_by

        monkeypatch.setattr(run, "_watch_arm", watched)
        if resume:
            write_mission(0)
        res, _ = run._run_arm(1, "slow[c]", resume=resume)
        self.manifest = runner.manifest_rows(base)
        self.staged, self.log = staged, (base / "batch.log").read_text()
        return res, argv_seen[0]

    def test_the_agent_gets_no_wall_clock(self, tmp_path, monkeypatch):
        """The agent parks itself at --max-wall-clock, which would end the arm
        at its wall; the cycle cap stays."""
        _, argv = self._run_arm(tmp_path, monkeypatch, None, [])
        assert "--max-wall-clock" not in argv
        assert argv[argv.index("--max-cycles") + 1] == str(runner.CONTEMPLATOR_CYCLES)

    def test_stopped_after_inspection_says_on_whose_word(self, tmp_path, monkeypatch):
        answers = [
            {"answer": "continue", "inspection": 1, "by": "op", "arm_min": 252},
            {"answer": "stop", "inspection": 2, "by": "op", "arm_min": 283},
        ]
        res, _ = self._run_arm(
            tmp_path, monkeypatch, "stopped_after_inspection", answers
        )
        assert res.status == "stopped_after_inspection"
        assert res.wall == runner.CONTEMPLATOR_WALL and res.league == "contemplator"
        assert [i["n"] for i in res.inspections] == [1, 2]
        assert res.judgements == answers
        assert "continue (op) x1" in res.detail and "stop (op) x1" in res.detail
        assert "then op stopped it (inspection 2)" in res.detail

    def test_jammed_and_unanswered(self, tmp_path, monkeypatch):
        res, _ = self._run_arm(tmp_path, monkeypatch, "jammed", [])
        assert res.status == "jammed"
        assert "no answer x2" in res.detail and "jam bound" in res.detail

    # ── a mission that parked itself on a fault ───────────────────────

    CAUSE = "structural_sweep: no round could write engine.py:  1) loop\n2) loop"

    def _mission(self, status, *causes, cycles=4):
        return {
            "id": "m",
            "status": status,
            "cycles_consumed": cycles,
            "notes": [{"id": "t", "content": "cut", "tags": ["token_limit"]}]
            + [
                {"id": f"n{i}", "content": c, "tags": ["gate_blocked", "gate"]}
                for i, c in enumerate(causes)
            ],
        }

    def test_an_arm_parked_on_a_fault_is_not_a_completed_one(
        self, tmp_path, monkeypatch
    ):
        parked = self._mission("paused", self.CAUSE)
        res, _ = self._run_arm(tmp_path, monkeypatch, None, [], mission=({}, parked))
        said = " ".join(self.CAUSE.split())
        assert res.status == "parked"
        assert said in res.detail and "then its mission parked itself" in res.detail
        # Judged like any ended arm, and its manifest line says how it ended.
        ((_, arm, ending),) = self.manifest
        assert self.staged and arm == "slow[c]"
        assert ending == f"staged; parked: {said}"
        assert f"!! PARKED ON A FAULT — {said}" in self.log
        # The unspent cycles are named, as for every arm its budget did not end.
        assert "SHORT FINISH — 4/" in self.log

    def test_tier_status_says_so(self, tmp_path, monkeypatch, capsys):
        parked = self._mission("paused", self.CAUSE)
        self._run_arm(tmp_path, monkeypatch, None, [], mission=({}, parked))
        base = tmp_path / "tier_run"
        monkeypatch.setattr(tier_cli, "_active_run", lambda: None)
        monkeypatch.setattr(tier_cli, "_run_dirs", lambda: [base])
        tier_cli._status()
        assert "parked: structural_sweep: no round could" in capsys.readouterr().out

    @pytest.mark.parametrize(
        "doc",
        [("completed",), ("paused",)],
        ids=["finished", "parked by the cycle cap"],
    )
    def test_an_arm_that_ended_on_its_own_is_completed(
        self, tmp_path, monkeypatch, doc
    ):
        """A warning that stopped nothing (token_limit) does not make it one."""
        after = self._mission(*doc)
        res, _ = self._run_arm(tmp_path, monkeypatch, None, [], mission=({}, after))
        assert res.status == "completed" and self.manifest[0][2] == "staged"

    def test_a_fault_of_an_earlier_leg_is_not_this_ones(self, tmp_path, monkeypatch):
        """Resumed after the fault was cured, the arm then ran out its cycles:
        the old note is still there."""
        docs = [self._mission(s, self.CAUSE) for s in ("active", "paused")]
        prior = runner.ArmResult("slow[c]", "parked", minutes=10)
        res, _ = self._run_arm(
            tmp_path, monkeypatch, None, [], prior=prior, mission=docs
        )
        assert res.status == "completed"
        assert "parked" not in res.detail

    def test_the_operators_word_stands_over_the_park(self, tmp_path, monkeypatch):
        parked = self._mission("paused", self.CAUSE)
        stop = [{"answer": "stop", "inspection": 2, "by": "op", "arm_min": 283}]
        res, _ = self._run_arm(
            tmp_path,
            monkeypatch,
            "stopped_after_inspection",
            stop,
            mission=({}, parked),
        )
        assert res.status == "stopped_after_inspection"

    # ── the machine (operator ruling, 2026-12-15) ─────────────────────

    RIG2 = "rig: 2x NVIDIA GeForce RTX 3090 (24 GiB)"
    RIG1 = "rig: 1x NVIDIA GeForce RTX 3090 (24 GiB)"

    @pytest.mark.parametrize(
        "control, status", [(None, "completed"), ("pause", "paused")]
    )
    def test_the_row_names_the_machine_its_server_reported(
        self, tmp_path, monkeypatch, control, status
    ):
        """Both rows an arm that ran writes: the finished one (staged with
        it) and the paused one `tier resume` continues."""
        res, _ = self._run_arm(tmp_path, monkeypatch, None, [], control=control)
        assert res.status == status and res.machines == [self.RIG2]
        assert f"  machine: {self.RIG2}" in self.log
        assert self.staged == ([[self.RIG2]] if status == "completed" else [])

    def test_a_machine_that_cannot_be_read_is_written_unknown_and_warned(
        self, tmp_path, monkeypatch
    ):
        why = "the server did not answer (ConnectError: refused)"
        res, _ = self._run_arm(
            tmp_path, monkeypatch, None, [], machine=(runner.MACHINE_UNKNOWN, why)
        )
        assert res.machines == ["unknown"] and self.staged == [["unknown"]]
        assert f"!! MACHINE UNKNOWN — {why}; the record says 'unknown'" in self.log

    def test_a_resume_on_the_same_machine_names_it_once(self, tmp_path, monkeypatch):
        prior = runner.ArmResult("slow[c]", "paused", minutes=10, machines=[self.RIG2])
        res, _ = self._run_arm(tmp_path, monkeypatch, None, [], prior=prior)
        assert res.machines == [self.RIG2]
        assert "MACHINE CHANGED" not in self.log

    def test_a_resume_on_another_machine_keeps_both(self, tmp_path, monkeypatch):
        """The rig lost a card between the legs: the record keeps the two
        machines in the order run, and the log says so. Never the last leg's
        machine alone, which would pass the arm off as a one-card run."""
        prior = runner.ArmResult("slow[c]", "paused", minutes=10, machines=[self.RIG2])
        res, _ = self._run_arm(
            tmp_path, monkeypatch, None, [], prior=prior, machine=(self.RIG1, "")
        )
        assert res.machines == [self.RIG2, self.RIG1]
        assert self.staged == [[self.RIG2, self.RIG1]]
        assert (
            f"!! MACHINE CHANGED — the arm's earlier legs ran on {self.RIG2}; "
            f"this leg runs on {self.RIG1}." in self.log
        )

    def test_a_resume_of_a_row_from_before_the_field(self, tmp_path, monkeypatch):
        """Its earlier legs' machine was never recorded: unknown, not this
        leg's."""
        prior = runner.ArmResult("slow[c]", "paused", minutes=10)
        res, _ = self._run_arm(tmp_path, monkeypatch, None, [], prior=prior)
        assert res.machines == ["unknown", self.RIG2]
        assert "MACHINE CHANGED" in self.log

    # ── what serves each leg (`tier resume --serve`, 2026-12-18) ──────

    @pytest.mark.parametrize(
        "control, status", [(None, "completed"), ("pause", "paused")]
    )
    def test_the_row_names_the_config_that_served_it(
        self, tmp_path, monkeypatch, control, status
    ):
        """An arm run straight through: its own config, in both rows it can
        write."""
        res, _ = self._run_arm(tmp_path, monkeypatch, None, [], control=control)
        assert res.status == status
        assert self.booted == ["slow"] and res.served == ["slow"]
        assert "served by" not in self.log and "CONFIG CHANGED" not in self.log

    def test_a_resume_under_a_variant_boots_it_and_keeps_both(
        self, tmp_path, monkeypatch
    ):
        """The arm's first leg ran its own config (a row from before the
        field names none, and nothing else could serve it then); the resume
        names a variant. The server boots the variant and the record keeps
        the two in the order run."""
        prior = runner.ArmResult("slow[c]", "paused", minutes=10, machines=[self.RIG2])
        res, _ = self._run_arm(
            tmp_path, monkeypatch, None, [], prior=prior, serve="slow-lean1"
        )
        assert self.booted == ["slow-lean1"]
        assert res.served == ["slow", "slow-lean1"]
        assert "  served by: slow-lean1" in self.log
        assert (
            "!! SERVER CONFIG CHANGED — the arm's earlier legs were served by "
            "slow; this leg is served by slow-lean1." in self.log
        )

    def test_a_later_leg_goes_on_under_what_served_the_last(
        self, tmp_path, monkeypatch
    ):
        """Paused again and resumed (or extended) with nothing named: the arm
        does not fall back to its own config behind the operator's back."""
        prior = runner.ArmResult(
            "slow[c]",
            "paused",
            minutes=10,
            machines=[self.RIG2],
            served=["slow", "slow-lean1"],
        )
        res, _ = self._run_arm(tmp_path, monkeypatch, None, [], prior=prior)
        assert self.booted == ["slow-lean1"]
        assert res.served == ["slow", "slow-lean1"]
        assert "CONFIG CHANGED" not in self.log

    def test_a_resume_can_name_the_arms_own_config_again(self, tmp_path, monkeypatch):
        prior = runner.ArmResult(
            "slow[c]",
            "paused",
            minutes=10,
            machines=[self.RIG2],
            served=["slow", "slow-lean1"],
        )
        res, _ = self._run_arm(
            tmp_path, monkeypatch, None, [], prior=prior, serve="slow"
        )
        assert self.booted == ["slow"]
        assert res.served == ["slow", "slow-lean1", "slow"]
        assert "served by:" not in self.log and "CONFIG CHANGED" in self.log

    def test_an_old_wall_killed_row_is_kept_as_written(self, tmp_path):
        """STATE.json files of finished runs are records: a pre-2026-12-12 row
        reading wall_killed is adopted unchanged, never mapped to a new
        status, and the fields it predates take their empty defaults."""
        base = tmp_path / "tier_old"
        base.mkdir()
        (base / "STATE.json").write_text(
            json.dumps(
                {
                    "pid": 999_999_999,
                    "arms": ["mimo[c]"],
                    "results": [
                        {"config": "mimo[c]", "status": "wall_killed", "minutes": 370}
                    ],
                }
            )
        )
        run = TierRun(arms=["mimo[c]"], base=base)
        run._adopt_prior_state()
        (row,) = run.results
        assert row.status == "wall_killed" and row.minutes == 370
        assert (row.inspections, row.judgements, row.wall) == ([], [], "")


class TestJudgeVerb:
    def _live(self, tmp_path, monkeypatch, **state):
        import os

        monkeypatch.setattr(tier_cli, "RUNS", tmp_path)
        base = tmp_path / "tier_live"
        base.mkdir()
        (base / "STATE.json").write_text(
            json.dumps({"pid": os.getpid(), "current_arm": "m", **state})
        )
        return base

    def test_it_answers_the_latest_inspection(self, tmp_path, monkeypatch, capsys):
        latest = {"n": 3, "report": "r.txt", "headline": "h", "jammed": False}
        base = self._live(tmp_path, monkeypatch, inspection=latest)
        tier_cli._judge("continue")
        sent = json.loads((base / JUDGEMENT_FILE).read_text())
        assert (sent["answer"], sent["arm"], sent["inspection"]) == ("continue", "m", 3)
        assert sent["by"] and sent["at"]
        assert "inspection 3" in capsys.readouterr().out

    def test_nothing_to_answer_before_the_wall(self, tmp_path, monkeypatch, capsys):
        base = self._live(
            tmp_path, monkeypatch, inspection=None, next_inspection_min=120
        )
        with pytest.raises(SystemExit):
            tier_cli._judge("stop")
        assert not (base / JUDGEMENT_FILE).exists()
        assert "tier skip" in capsys.readouterr().out

    def test_a_jammed_arm_needs_no_answer(self, tmp_path, monkeypatch):
        base = self._live(tmp_path, monkeypatch, inspection={"n": 2, "jammed": True})
        with pytest.raises(SystemExit):
            tier_cli._judge("continue")
        assert not (base / JUDGEMENT_FILE).exists()

    def test_status_shows_the_latest_headline(self, tmp_path, monkeypatch, capsys):
        latest = {
            "n": 2,
            "arm_min": 280,
            "at": "2026-12-12T18:31:05",
            "report": "/runs/m_inspection_02.txt",
            "headline": "producing: +412 chars in 60s",
            "jammed": False,
            "next_at": "2026-12-12T19:01:05",
        }
        self._live(tmp_path, monkeypatch, inspection=latest)
        tier_cli._status()
        out = capsys.readouterr().out
        assert "latest inspection: 2" in out
        assert "producing: +412 chars in 60s" in out
        assert "/runs/m_inspection_02.txt" in out

    def test_the_parser_offers_exactly_two_answers(self):
        import ouroboros

        parser = ouroboros.build_parser()
        for answer in ("continue", "stop"):
            assert parser.parse_args(["tier", "judge", answer]).answer == answer
        with pytest.raises(SystemExit):
            parser.parse_args(["tier", "judge", "extend"])
