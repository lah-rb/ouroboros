"""dev/seam_checks: the real controller run from several starting points at once.

The stored run is a small made-up one (a watering book for a greenhouse). The command line
itself is run only to create a mission; the controller is a stand-in that writes a history.
No endpoint and no terminal is started."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from agent.effects.local import LocalEffects
from agent.effects.teardown import drain_effects
from agent.errors import (
    MissingContextError,
    MissingSectionError,
)
from agent.mission_config import parse_duration
from agent.persistence.manager import PersistenceManager
from agent.persistence.models import GoalRecord, MissionConfig, MissionState
from agent.trace import StepStart
from dev.seam_checks import changed, checks, child
from dev.seam_checks.checks import Runner, Store
from dev.seam_checks.segments import CHECKS, Check, Segment
from dev.seam_checks.stored import CheckError, State, StoredRun, copy_files

REPAIR = Segment("repair", "repairs", 45, before="diagnose_issue", lead=1)
FRESH = Segment("fresh", "the start", 45)
URL = "http://x/graphql"


def goal(name: str, status: str = "incomplete") -> GoalRecord:
    return GoalRecord(
        id=name, description=f"Plant {name}", type="functional", status=status
    )


@pytest.fixture
def stored(tmp_path) -> StoredRun:
    """A run with one booked state, and the program changed since."""
    root = tmp_path / "greenhouse"
    root.mkdir()
    (root / "book.py").write_text("print('as it was then')\n")
    (root / "notes.md").write_text(f"Run it in {root}\n")
    files = PersistenceManager(str(root))
    files.init_agent_dir()
    mission = MissionState(
        objective="A watering book",
        status="paused",
        goals=[goal("g1"), goal("g2", "complete")],
        config=MissionConfig(working_directory=str(root)),
    )
    files.save_mission(mission)

    async def live() -> None:
        effects = LocalEffects(str(root), history_mode="full")
        effects.history_open(mission.id)

        async def step(flow: str, name: str) -> None:
            event = StepStart(mission_id=mission.id, cycle=0, flow=flow, step=name)
            await effects.emit_trace(event)

        await step("mission_control", "apply_last_result")
        where = {"flow": "mission_control", "step": "apply_last_result", "cycle": 0}
        await effects.history_checkpoint("step_end", "", where)
        await step("diagnose_issue", "investigate")
        (root / "book.py").write_text("print('changed since')\n")
        await effects.history_checkpoint("step_end", "", {"flow": "file_ops"})
        await drain_effects(effects)

    asyncio.run(live())
    return StoredRun.read(root / ".agent")


# ── states ────────────────────────────────────────────────────────────


def test_a_segment_starts_from_the_last_booked_state_before_its_flow():
    run = StoredRun(
        Path("x"),
        steps=[
            (0.0, ("design_and_plan", "a")),
            (30.0, ("interact", "b")),
            (50.0, ("diagnose_issue", "c")),
            (80.0, ("file_ops", "d")),
            (99.0, ("file_ops", "e")),
        ],
        states=[State(10, "s1"), State(48, "s2"), State(49.5, "s3"), State(60, "s4")],
    )
    assert run.state_for(REPAIR).commit == "s2"
    assert run.expected(REPAIR) == {("diagnose_issue", "c"), ("file_ops", "d")}
    assert run.expected(FRESH) == {("design_and_plan", "a"), ("interact", "b")}
    design = Segment("design", "", 45, max_cycles=1)
    assert run.expected(design) == {("design_and_plan", "a")}
    with pytest.raises(CheckError, match="never came to polish_gate"):
        run.state_for(Segment("polish", "", 45, before="polish_gate"))


def test_a_state_is_copied_as_it_was_and_names_only_its_copy(stored, tmp_path):
    state = stored.state_for(Segment("repair", "", 45, before="diagnose_issue"))
    target = tmp_path / "copy"
    copy_files(stored, state, target, endpoint=URL, files_only=False)
    assert (target / "book.py").read_text() == "print('as it was then')\n"
    for path in target.rglob("*"):
        if path.is_file():
            assert str(stored.agent_dir.parent) not in path.read_text()
    mission = PersistenceManager(str(target)).load_mission()
    assert mission.config.working_directory == str(target)
    assert mission.config.llmvp_endpoint == URL
    assert mission.status == "active"


def test_a_program_can_be_taken_without_its_mission(stored, tmp_path):
    state = stored.states[0]
    copy_files(stored, state, tmp_path / "copy", endpoint=URL, files_only=True)
    assert (tmp_path / "copy" / "book.py").exists()
    assert not (tmp_path / "copy" / ".agent").exists()


def test_a_state_of_another_mission_version_is_refused(stored, tmp_path, monkeypatch):
    field = MissionState.model_fields["schema_version"]
    monkeypatch.setattr(field, "default", field.default + 1)
    with pytest.raises(CheckError, match="the 'whole' segment of check 5"):
        copy_files(
            stored, stored.states[0], tmp_path / "c", endpoint=URL, files_only=False
        )


# ── the definitions ───────────────────────────────────────────────────


def test_the_checks_are_those_of_the_plan():
    assert list(CHECKS) == [1, 2, 3, 4, 5, 6, 7, 8]
    for check in CHECKS.values():
        names = [s.name for s in check.segments]
        assert len(names) == len(set(names))
    alone = {
        k: sum(s.expected_minutes for s in c.segments) / 60 for k, c in CHECKS.items()
    }
    assert [round(alone[k], 1) for k in (1, 2, 4)] == [3.3, 3.3, 3.3]
    assert CHECKS[5].segments[0].stops == 2


def test_the_check_of_the_rulings_runs_what_check_2_ran():
    """So that check 2's directory is its baseline."""
    assert CHECKS[7].segments == CHECKS[2].segments
    assert CHECKS[7].stages == ("rulings",)
    assert changed.read()["rulings"]


def test_the_check_of_the_second_rulings_takes_its_segments_from_check_7():
    """So that check 7's directory is its baseline."""
    assert [s.name for s in CHECKS[8].segments] == ["fresh", "gate", "polish"]
    assert set(CHECKS[8].segments) < set(CHECKS[7].segments)
    assert CHECKS[8].stages == ("rulings2",) and changed.read()["rulings2"]


def test_every_changed_step_is_a_step():
    flows = json.loads((checks.ROOT / "flows" / "compiled.json").read_text())
    for steps in changed.read().values():
        assert steps and all(len(s) == 2 for s in steps)
    some = ("quality_gate", "summarize")
    assert some[1] in flows[some[0]]["steps"]


# ── the price ─────────────────────────────────────────────────────────


def test_clocks_are_stretched_by_what_a_stream_loses():
    speeds = {1: 80.0, 2: 100.0}
    assert checks.stretch(speeds, 1) == 1
    assert checks.stretch(speeds, 2) == pytest.approx(1.6)
    with pytest.raises(CheckError, match="measure it"):
        checks.stretch(speeds, 4)


def test_the_longest_segments_go_first():
    three = [Segment(str(m), "", m) for m in (20, 60, 40)]
    assert checks.hours(three, 1, 1.0) == 2
    assert checks.hours(three, 2, 1.0) == 1
    assert checks.hours(three, 2, 1.5) == 1.5


def test_the_plan_says_what_each_segment_reaches_and_what_none_does(stored):
    check = Check(1, "a check", ("S1a",), (FRESH,), 5)
    text = checks.plan_text(check, stored, {1: 80.0, 2: 100.0})
    assert "expected 2 steps" in text
    assert "1 at once: 0.8 h" in text and "4 at once: no speed measured" in text
    every = len(changed.read()["S1a"])
    assert f"NO SEGMENT IS EXPECTED TO REACH, of S1a: {every}" in text
    assert "cannot run it" in checks.plan_text(CHECKS[6], stored, {1: 80.0})


# ── the listener ──────────────────────────────────────────────────────


def heard(tmp_path, name: str, *args) -> dict:
    listener = child.Listener(tmp_path / "faults")
    record = logging.LogRecord(
        name, logging.WARNING, "", 0, "%s" * len(args), args, None
    )
    listener.emit(record)
    return json.loads((tmp_path / "faults").read_text().splitlines()[-1])


def test_an_error_is_written_with_its_type_and_step(tmp_path):
    missing = MissingSectionError(
        flow="water", step="ask", section="evidence", key="context.soil"
    )
    got = heard(tmp_path, "agent.loop", "water", "mission_control", missing)
    assert (got["type"], got["step"], got["contract"], got["ends"]) == (
        "MissingSectionError",
        "ask",
        True,
        "the cycle",
    )
    got = heard(
        tmp_path,
        "agent.runtime",
        "water",
        MissingContextError(flow="water", step="dig", keys=["x"], there=[]),
    )
    assert (got["flow"], got["step"], got["ends"]) == ("water", "dig", "a sub-flow")


def test_the_listener_hears_what_the_loop_and_the_runtime_say(tmp_path, monkeypatch):
    """The two warnings as they stand in the code: the exception is an argument."""
    import ouroboros

    def start() -> None:
        assert sys.argv[1:] == ["start"]
        logging.getLogger("agent.runtime").warning("Sub-flow %s failed: %s", "w", ValueError("v"))  # fmt: skip

    monkeypatch.setattr(ouroboros, "main", start)
    monkeypatch.setattr(sys, "argv", ["x"])
    child.main([str(tmp_path / "faults"), "start"])
    for name in ("agent.loop", "agent.runtime"):
        log = logging.getLogger(name)
        for handler in [h for h in log.handlers if isinstance(h, child.Listener)]:
            log.removeHandler(handler)
    assert json.loads((tmp_path / "faults").read_text())["type"] == "ValueError"
    loop = (checks.ROOT / "agent" / "loop.py").read_text()
    runtime = (checks.ROOT / "agent" / "runtime.py").read_text()
    assert "raised a flow-runtime error" in loop
    assert 'logger.warning("Sub-flow %s failed: %s", target_flow_name, e)' in runtime


# ── running ───────────────────────────────────────────────────────────

AGENT = """
import asyncio, json, os, sys, time
sys.path.insert(0, os.getcwd())
faults, command, _, work = sys.argv[1:5]
from agent.effects.local import LocalEffects
from agent.effects.teardown import drain_effects
from agent.trace import CycleEnd, StepStart
told = json.load(open(TOLD))[os.path.basename(work)]
path = os.path.join(work, ".agent", "mission.json")
mission = json.load(open(path))

async def live():
    effects = LocalEffects(work, history_mode="full", history_snapshot=False)
    effects.history_open(mission["id"])
    for flow, step in told["steps"]:
        await effects.emit_trace(StepStart(mission_id=mission["id"], cycle=0, flow=flow, step=step))
    await effects.emit_trace(CycleEnd(mission_id=mission["id"], cycle=0, flow="interact", outcome="tail_call"))
    await drain_effects(effects)

asyncio.run(live())
for goal in mission["goals"]:
    if goal["id"] in told.get("completes", []):
        goal["status"] = "complete"
json.dump(mission, open(path, "w"))
with open(faults, "a") as f:
    for fault in told.get("faults", []):
        f.write(json.dumps(fault) + "\\n")
print("ran", " ".join(sys.argv[2:]), told.get("says", ""), flush=True)
open(RAN, "a").write(os.path.basename(work) + "\\n")
time.sleep(told.get("seconds", 0))
sys.exit(told.get("code", 0))
"""


class Bench:
    """A Runner whose agent does what the test tells it, by segment."""

    def __init__(self, tmp_path: Path, stored: StoredRun, up=lambda: True, **told):
        self.store = Store(tmp_path / "out")
        self.ran = tmp_path / "ran"
        self.ran.touch()
        script, said = tmp_path / "agent.py", tmp_path / "told.json"
        said.write_text(json.dumps(told))
        text = AGENT.replace("TOLD", repr(str(said))).replace(
            "RAN", repr(str(self.ran))
        )
        script.write_text(text)

        async def answers(_endpoint: str) -> bool:
            return up()

        self.runner = Runner(
            self.store,
            stored,
            URL,
            agent=(sys.executable, str(script)),
            answers=answers,
            # These tests may run from an export, which has no commit.
            code=lambda: "the code under test",
            look_every=0.05,
        )

    def go(self, *segments: Segment, at_once: int = 2) -> None:
        asyncio.run(
            checks.run_check(self.runner, segments, at_once, say=lambda _: None)
        )

    def starts(self) -> list[str]:
        return self.ran.read_text().split()


STATE = Segment("repair", "repairs", 45, before="diagnose_issue")
SECOND = Segment("second", "the same", 45, before="diagnose_issue")
STEPS = [["diagnose_issue", "investigate"], ["interact", "plan_interaction"]]
FAULT = {
    "ends": "the cycle",
    "flow": "interact",
    "step": "plan_interaction",
    "type": "MissingContextError",
    "contract": True,
    "message": "m",
}


def test_a_segment_is_run_and_what_it_did_is_kept(tmp_path, stored):
    bench = Bench(
        tmp_path,
        stored,
        repair={"steps": STEPS, "completes": ["g1"], "faults": [FAULT]},
    )
    bench.go(STATE)
    got = bench.store.result(STATE)
    assert got["steps"] == ["diagnose_issue.investigate", "interact.plan_interaction"]
    assert got["goals"] == {"completed": 1, "opened_again": 0, "open": 0}
    assert got["contract_errors"] == got["crashed_cycles"] == [FAULT]
    assert got["code"] == "the code under test"
    assert got["cycles"] == 1 and got["died"] == [] and not got["cut"]


def test_the_command_is_one_the_command_line_takes(tmp_path, stored):
    bench = Bench(tmp_path, stored, repair={"steps": STEPS})
    bench.runner.stretched = 1.5
    capped = Segment("repair", "", 45, before="diagnose_issue", max_cycles=1)
    bench.go(capped)
    said = bench.store.path("logs", capped, ".txt").read_text()
    argv = next(line for line in said.splitlines() if line.startswith("ran "))[
        4:
    ].strip()
    import ouroboros

    args = ouroboros.build_parser().parse_args(argv.split())
    assert parse_duration(args.max_wall_clock) == pytest.approx(45 * 60 * 1.5, abs=2)
    assert args.max_cycles == 1 and args.history == "full"


def test_several_run_at_once_and_a_finished_one_is_not_repeated(tmp_path, stored):
    bench = Bench(tmp_path, stored, repair={"steps": STEPS}, second={"steps": STEPS})
    bench.go(STATE)
    bench.go(STATE, SECOND)
    assert bench.starts() == ["repair", "second"]


def test_a_run_that_gave_up_says_so(tmp_path, stored):
    said = "\nAgent terminated: failed"
    bench = Bench(tmp_path, stored, repair={"steps": STEPS, "says": said})
    bench.go(STATE)
    got = bench.store.result(STATE)
    assert got["terminated"] == "failed"
    assert "ENDED AS FAILED" in checks._line(STATE, got)


def test_a_process_that_dies_is_recorded(tmp_path, stored):
    bench = Bench(tmp_path, stored, repair={"steps": STEPS, "code": 1})
    bench.go(STATE)
    assert bench.store.result(STATE)["died"] == [1]


def test_a_segment_stopped_in_mid_step_goes_on(tmp_path, stored):
    bench = Bench(tmp_path, stored, repair={"steps": STEPS, "seconds": 60})
    stopped = Segment("repair", "", 1, before="diagnose_issue", stops=2)
    bench.runner.stretched = 0.2  # twelve seconds, a stop after four and after eight
    bench.runner.grace_s = 0
    bench.go(stopped)
    got = bench.store.result(stopped)
    assert [p["how"] for p in got["processes"]] == [
        "stopped by the check",
        "stopped by the check",
        "cut, its flow did not end",
    ]
    assert got["died"] == [] and got["cut"]
    log = bench.store.path("logs", stopped, ".txt").read_text()
    assert log.index("SIGINT") < log.index("SIGKILL")


def test_a_dead_endpoint_stops_the_check_before_it_starts(tmp_path, stored):
    bench = Bench(tmp_path, stored, up=lambda: False, repair={"steps": STEPS})
    with pytest.raises(CheckError, match="does not answer"):
        bench.go(STATE)
    assert bench.starts() == []


def test_an_endpoint_that_goes_stops_every_segment_and_keeps_none(tmp_path, stored):
    looks = iter([True])
    told = {"steps": STEPS, "seconds": 60}
    bench = Bench(
        tmp_path, stored, up=lambda: next(looks, False), repair=told, second=told
    )
    bench.runner.look_every = 1.0
    with pytest.raises(CheckError, match="is gone"):
        bench.go(STATE, SECOND)
    assert bench.store.result(STATE) is None and bench.store.result(SECOND) is None
    assert not bench.runner._running


def test_a_harness_that_is_stopped_stops_its_segments(tmp_path, stored):
    bench = Bench(tmp_path, stored, repair={"steps": STEPS, "seconds": 60})

    async def stopped() -> None:
        check = checks.run_check(bench.runner, [STATE], 1, say=lambda _: None)
        running = asyncio.ensure_future(checks._until_told(check))
        while not bench.starts():
            await asyncio.sleep(0.1)
        os.kill(os.getpid(), signal.SIGTERM)
        await running

    with pytest.raises(CheckError, match="stopped"):
        asyncio.run(stopped())
    assert bench.store.result(STATE) is None and not bench.runner._running


def test_a_fresh_mission_is_created_without_the_commands_of_its_file(tmp_path):
    runner = Runner(Store(tmp_path / "out"), None, URL)
    work = runner.prepare(FRESH)
    mission = PersistenceManager(str(work)).load_mission()
    assert mission.config.llmvp_endpoint == URL
    assert mission.config.working_directory == str(work)
    assert mission.config.top_phase == "polish" and mission.goals == []
    assert "pre_create" not in runner.store.path("missions", FRESH, ".yaml").read_text()


def test_a_taken_in_program_gets_a_new_mission(tmp_path, stored):
    ingest = Segment("ingest", "", 15, before="diagnose_issue", files_only=True)
    work = Runner(Store(tmp_path / "out"), stored, URL).prepare(ingest)
    assert (work / "book.py").exists()
    assert PersistenceManager(str(work)).load_mission().goals == []


def test_a_directory_takes_one_check_and_lies_outside_the_repository(tmp_path):
    store = Store(tmp_path / "out")
    store.begin(check=1, label="m")
    with pytest.raises(CheckError, match="is a run of"):
        store.begin(check=2, label="m")
    with pytest.raises(CheckError, match="outside"):
        Store(checks.ROOT / "out")


# ── show ──────────────────────────────────────────────────────────────

CHECK = Check(2, "a check", ("S2",), (STATE,), 1)


def shown(tmp_path, **here) -> str:
    """The check's text for a segment that did ``here`` against a plain baseline."""
    plain = {
        "code": "abc",
        "minutes": 45,
        "cycles": 3,
        "steps": [
            "interact.gather_context",
            "interact.size_world",
            "interact.plan_interaction",
        ],
        "contract_errors": [],
        "crashed_cycles": [],
        "died": [],
        "cut": False,
        "last_lines": ["the end"],
        "goals": {"completed": 3, "opened_again": 0, "open": 1},
        "terminated": "parked",
        "tokens": {"written": 1000, "read": 1, "calls": 1, "failed_calls": 0},
    }
    then, now = Store(tmp_path / "then"), Store(tmp_path / "now")
    then.save(STATE, plain)
    now.save(STATE, plain | here)
    return checks.show(CHECK, now, then)


def test_a_check_like_its_baseline_passes(tmp_path):
    text = shown(tmp_path)
    assert "\nPASSED" in text
    assert f"S2 1 of {len(changed.read()['S2'])}" in text


@pytest.mark.parametrize(
    "here, said",
    [
        ({"contract_errors": [FAULT]}, "FAIL no contract error: 1"),
        ({"crashed_cycles": [FAULT]}, "FAIL no crashed cycle the baseline lacks: 1"),
        ({"died": [1]}, "FAIL no process died: 1 repair"),
        (
            {"goals": {"completed": 1, "opened_again": 0, "open": 3}},
            "FAIL goals completed, 1 against the baseline's 3",
        ),
        (
            {"steps": ["interact.gather_context"]},
            "FAIL every baseline step that had the chance ran: 1 did not",
        ),
    ],
)
def test_each_line_can_fail_the_check(tmp_path, here, said):
    text = shown(tmp_path, **here)
    assert "NOT PASSED" in text and said in text


def test_a_branch_not_taken_is_no_failure(tmp_path):
    steps = ["interact.gather_context", "interact.size_world"]
    text = shown(tmp_path, steps=steps)
    assert "\nPASSED" in text and "1 more baseline steps did not run" in text


def test_a_step_that_is_gone_is_not_a_branch_not_taken(tmp_path):
    text = shown(tmp_path, steps=["interact.gather_context", "interact.size_world"])
    assert "no longer in the flows" not in text
    store = Store(tmp_path / "then")
    before = store.result(STATE)
    store.save(STATE, before | {"steps": [*before["steps"], "interact.an_old_step"]})
    text = checks.show(CHECK, Store(tmp_path / "now"), store)
    assert "\nPASSED" in text and "1 more baseline steps did not run" in text
    assert "1 are no longer in the flows" in text


def test_the_changed_steps_that_did_not_run_are_named(tmp_path):
    steps = {".".join(s) for s in changed.read()["S2"]}
    ran = "interact.gather_context"
    assert ran in steps
    text = shown(tmp_path)
    _, _, told = text.partition(f"DID NOT RUN, of S2: {len(steps) - 1}\n")
    named = {
        f"{flow.strip()}.{name}"
        for line in told.splitlines()
        if (flow := line.partition(": ")[0]) != line
        for name in line.partition(": ")[2].split(", ")
    }
    assert named == steps - {ran}


def test_the_rulings_are_not_counted_among_the_stages(tmp_path):
    """The count of check 2's runs was over S1a to S6, and stays comparable."""
    stages = changed.read()
    beside = ("rulings", "rulings2")
    of_the_plan = set().union(*(s for n, s in stages.items() if n not in beside))
    assert f"of every stage S1a to S6: 2 of {len(of_the_plan)}" in shown(tmp_path)


def test_a_check_without_all_its_segments_is_not_complete(tmp_path):
    text = checks.show(CHECK, Store(tmp_path / "none"), None)
    assert "not run" in text and "NOT COMPLETE" in text


def test_the_command_line_says_what_is_wrong(tmp_path, capsys):
    out = ["--out", str(tmp_path / "o"), "--endpoint", URL, "--label", "m"]
    assert checks.main(["run", "--check", "6", *out]) == 1
    assert checks.main(["run", "--check", "1", *out]) == 1
    assert checks.main(["run", "--check", "1", *out, "--at-once", "3"]) == 1
    said = capsys.readouterr().err
    assert "cannot run it" in said and "give --stored" in said and "--speed 3" in said


# ── which code it is ──────────────────────────────────────────────────


def git(root: Path, *args: str) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    done = subprocess.run(
        ["git", "-C", str(root), *who, *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.strip()


@pytest.fixture
def checkout(tmp_path) -> Path:
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "a.py").write_text("one\n")
    git(root, "init", "-q")
    git(root, "add", "a.py")
    git(root, "commit", "-q", "-m", "one", "--no-gpg-sign")
    return root


def test_the_code_is_its_commit_and_whether_it_was_changed(checkout):
    commit = git(checkout, "rev-parse", "HEAD")
    (checkout / "beside.txt").write_text("not tracked\n")
    assert checks.code_version(checkout) == commit[:12]
    (checkout / "a.py").write_text("two\n")
    assert checks.code_version(checkout) == commit[:12] + "+"


def test_a_tree_that_is_no_checkout_is_refused(checkout):
    """An export of a commit, alone or inside another repository."""
    export = checkout / "export"
    export.mkdir()
    for tree in (export, checkout.parent):
        with pytest.raises(CheckError, match="not a git checkout.*git worktree add"):
            checks.code_version(tree)


def test_the_refusal_comes_before_anything_is_asked_or_written(tmp_path, stored):
    bench = Bench(tmp_path, stored, repair={"steps": STEPS})

    def none() -> str:
        raise CheckError("no checkout")

    bench.runner.code = none
    with pytest.raises(CheckError, match="no checkout"):
        bench.go(STATE)
    assert bench.starts() == [] and not (bench.store.root / "work").exists()
