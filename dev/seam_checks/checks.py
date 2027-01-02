#!/usr/bin/env python3
"""The served checks of the seam work: the real controller, run for a fixed time from
several starting points at once, on today's code.

    C=dev/seam_checks/checks.py
    python $C plan [--check K] --stored RUN/.agent [--machine rig] [--speed N=TPS ...]
    python $C run  --check K --stored RUN/.agent --out DIR --endpoint URL --label MODEL \\
                   --at-once N [--machine rig] [--speed N=TPS] [--only NAME ...]
                   [--again NAME ...]
    python $C show --check K --out DIR [--baseline DIR]

WHAT RUNS. A check is a list of segments (segments.py). Each has a directory of its own
under DIR/work, holding a fresh mission or a copy of a stored run's state, and a process
of its own: ``ouroboros.py start`` with a wall clock, which parks the mission at the next
boundary between two flows. The tier runner is not used: it stops every server it finds.

TIME. ``minutes`` of a segment are for a server it has to itself. With N at once each
stream writes more slowly, so its clock is stretched by N x speed(1) / speed(N): it gets
about as far. The stretch is for the whole run, so a long segment beside a short one is
better run alone (check 5). Speeds are those measured (SPEEDS) or given with --speed.

WHAT MUST BE RUNNING: the LLMVP server at --endpoint, with N seats, and with a limit on
each reply where the seats share a pool that one unlimited reply would reserve whole.
Every segment starts its own terminal server as a child process. ``python`` on the PATH
of the calling shell is what the agents run. Their shells are real ones: only the starting
directory keeps them out of other files, and all segments share /tmp.

STATES. --stored is any finished run this code can read: the finished Qwen run until a
stage changes the mission's version (S6 for certain), and after that a run this code has
made, such as check 5's own DIR/work/whole/.agent. A state of another version is refused.

``run`` never repeats a finished segment, and stops them all when the endpoint is gone.
DIR must lie outside the repository. The stored run is only read.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import paths  # noqa: E402
from agent.context_fit import serving_window  # noqa: E402
from agent.effects.inference import InferenceEffect  # noqa: E402
from agent.flow_sets import FLOW_SETS  # noqa: E402
from agent.history import reader  # noqa: E402
from dev.seam_checks import changed  # noqa: E402
from dev.seam_checks.segments import CHECKS, Check, Segment  # noqa: E402
from dev.seam_checks.stored import (  # noqa: E402
    CheckError,
    Step,
    StoredRun,
    copy_files,
)

ENTRY_FLOWS = {spec.entry_flow for spec in FLOW_SETS.values()}
#: Tokens a second of all streams together, by the number of streams. rig:
#: qwen3.8-27b-cuda-tensor with its drafter (llmvp/configs/qwen3.8-27b). mac:
#: gpt-oss-120b with short prompts (dev/serving_perf_reference.md).
SPEEDS: dict[str, dict[int, float]] = {
    "rig": {1: 82.7, 2: 106.1},
    "mac": {1: 50.3, 2: 72.6, 4: 94.4, 8: 105.8},
}
#: How long a segment may go on past its clock, waiting for its flow to end.
GRACE_MINUTES = 60
#: Seconds between two looks at the endpoint; it is gone after MISSES in a row.
LOOK_EVERY, MISSES = 60.0, 3
#: What stops a segment in the middle of a step, in turn: a person, and a power cut.
STOPS = (signal.SIGINT, signal.SIGKILL)


def stretch(speeds: Mapping[int, float], at_once: int) -> float:
    """How much longer a stream takes beside ``at_once - 1`` others than alone."""
    if at_once not in speeds:
        raise CheckError(
            f"no speed is known for {at_once} at once: measure it and give "
            f"--speed {at_once}=TPS"
        )
    return at_once * speeds[1] / speeds[at_once]


# ── the directory of a check ──────────────────────────────────────────


class Store:
    """``run.json``, ``results/<segment>.json``, ``work/<segment>``, ``logs`` and the
    listener's ``faults``."""

    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        if self.root.is_relative_to(ROOT):
            raise CheckError(f"{root} must lie outside the repository")

    def path(self, kind: str, segment: Segment, suffix: str = "") -> Path:
        place = self.root / kind / f"{segment.name}{suffix}"
        place.parent.mkdir(parents=True, exist_ok=True)
        return place

    def result(self, segment: Segment) -> dict | None:
        path = self.path("results", segment, ".json")
        return json.loads(path.read_text()) if path.exists() else None

    def save(self, segment: Segment, result: dict) -> None:
        _write(self.path("results", segment, ".json"), result)

    def forget(self, segment: Segment) -> None:
        self.path("results", segment, ".json").unlink(missing_ok=True)

    def begin(self, **settings: Any) -> None:
        """Settle what the segments of this directory are run with."""
        path = self.root / "run.json"
        if path.exists() and (before := json.loads(path.read_text())) != settings:
            raise CheckError(f"{self.root} is a run of {before}, not of {settings}")
        _write(path, settings)


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    part.replace(path)


# ── running ───────────────────────────────────────────────────────────


async def endpoint_answers(endpoint: str) -> bool:
    client = InferenceEffect(endpoint=endpoint)
    try:
        return (await serving_window(client))[1]
    finally:
        await client.close()


def code_version(root: Path = ROOT) -> str:
    """The commit of the code at ``root``. A tree without one is refused, an export
    of a commit too: nothing in it says which code it is, or that it was not changed."""

    def git(*args: str) -> str:
        done = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    try:
        # A tree inside another repository would be given that one's commit.
        own = Path(git("rev-parse", "--show-toplevel")).resolve() == root.resolve()
        commit = git("rev-parse", "HEAD") if own else ""
    except (OSError, subprocess.CalledProcessError):
        commit = ""
    if not commit:
        raise CheckError(
            f"{root} is not a git checkout with a commit, and a run directory is tied to "
            "the commit its runs were made on. Run this from a clone or a worktree of the "
            "commit (git worktree add DIR COMMIT)"
        )
    changed = git("status", "--porcelain", "--untracked-files=no")
    return commit[:12] + ("+" if changed else "")


@dataclass
class Runner:
    """Runs segments, each in a process of its own."""

    store: Store
    stored: StoredRun | None
    endpoint: str
    stretched: float = 1.0
    #: The command line with the listener in front; a test puts its own here.
    agent: Sequence[str] = (sys.executable, "-m", "dev.seam_checks.child")
    answers: Callable[[str], Awaitable[bool]] = endpoint_answers
    #: Which code a segment runs on, asked when it starts.
    code: Callable[[], str] = code_version
    look_every: float = LOOK_EVERY
    grace_s: float = GRACE_MINUTES * 60
    _running: set[asyncio.subprocess.Process] = field(default_factory=set)

    def prepare(self, segment: Segment) -> Path:
        """The segment's directory with its mission in it, ready to start."""
        work = self.store.path("work", segment)
        if work.exists():
            shutil.rmtree(work)
        for left in ("faults", "logs"):
            self.store.path(left, segment, ".txt").unlink(missing_ok=True)
        work.mkdir(parents=True)
        if segment.from_state:
            if self.stored is None:
                raise CheckError(f"{segment.name} starts from a state: give --stored")
            copy_files(
                self.stored,
                self.stored.state_for(segment),
                work,
                endpoint=self.endpoint,
                files_only=segment.files_only,
            )
        if not segment.from_state or segment.files_only:
            self._create(segment, work)
        return work

    def _create(self, segment: Segment, work: Path) -> None:
        """``mission create``, from the mission's file without its commands: they compile
        the flows, which the segments beside this one are running on."""
        config = yaml.safe_load(
            (ROOT / "missions" / f"{segment.mission}.yaml").read_text()
        )
        for hook in ("pre_create", "post_create"):
            config.pop(hook, None)
        file = self.store.path("missions", segment, ".yaml")
        file.write_text(yaml.safe_dump(config, sort_keys=False))
        argv = ["mission", "create", "--mission_config", str(file)]
        argv += ["--working-dir", str(work), "--llmvp-endpoint", self.endpoint]
        if "flow_set" not in config:
            argv += ["--top-phase", "polish"]
        done = subprocess.run(
            [sys.executable, "ouroboros.py", *argv],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if done.returncode:
            raise CheckError(
                f"{segment.name}: {done.stdout[-500:]}{done.stderr[-500:]}"
            )

    async def run(self, segment: Segment) -> dict:
        """Run a prepared segment to the end of its time and gather what it did."""
        work = self.store.path("work", segment)
        before, code = _goals(work), self.code()
        whole = segment.minutes * 60 * self.stretched
        started = time.monotonic()
        ended: list[dict] = []
        for part in range(segment.stops + 1):
            left = whole - (time.monotonic() - started)
            stop_in = (
                left / (segment.stops + 1 - part) if part < segment.stops else None
            )
            end = await self._process(segment, work, max(1, round(left)), stop_in)
            ended.append(end)
            if end["how"] != "stopped by the check":
                break
        seconds = time.monotonic() - started
        return gather(segment, work, self.store, before, ended, seconds, code)

    async def _process(
        self, segment: Segment, work: Path, clock_s: int, stop_in: float | None
    ) -> dict:
        """One process until it ends, or until it is stopped after ``stop_in`` seconds:
        how it ended, and its exit code."""
        argv = ["start", "--working-dir", str(work), "--history", "full"]
        argv += ["--max-wall-clock", str(clock_s)]
        if segment.max_cycles:
            argv += ["--max-cycles", str(segment.max_cycles)]
        faults = self.store.path("faults", segment, ".txt")
        with self.store.path("logs", segment, ".txt").open("a") as log:
            process = await asyncio.create_subprocess_exec(
                *self.agent, str(faults), *argv,
                cwd=ROOT,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )  # fmt: skip
        self._running.add(process)
        try:
            limit = clock_s + self.grace_s if stop_in is None else stop_in
            try:
                code = await asyncio.wait_for(process.wait(), limit)
                return {"how": "by itself", "code": code}
            except asyncio.TimeoutError:
                pass
            if stop_in is None:
                await _end(process)
                return {"how": "cut, its flow did not end", "code": process.returncode}
            sent = STOPS[_stops_so_far(log.name) % len(STOPS)]
            _mark_stop(log.name, sent)
            await _end(process, sent)
            return {"how": "stopped by the check", "code": process.returncode}
        finally:
            self._running.discard(process)
            if process.returncode is None:
                await _end(process, signal.SIGKILL)

    async def watch(self) -> None:
        """Raise when the endpoint has not answered MISSES times in a row."""
        misses = 0
        while misses < MISSES:
            await asyncio.sleep(self.look_every)
            misses = 0 if await self.answers(self.endpoint) else misses + 1
        raise CheckError("the endpoint is gone: no segment in progress is kept")


_STOPPED = "== stopped by the check with "


def _stops_so_far(log: str) -> int:
    return Path(log).read_text(errors="replace").count(_STOPPED)


def _mark_stop(log: str, sent: signal.Signals) -> None:
    with open(log, "a") as f:
        f.write(f"\n{_STOPPED}{sent.name}\n")


async def _end(
    process: asyncio.subprocess.Process, sent: signal.Signals = signal.SIGINT
) -> None:
    """Stop a process and the terminals it started, hard if it does not go."""
    for how, wait in ((sent, 90), (signal.SIGKILL, 30)):
        try:
            os.killpg(process.pid, how)
        except ProcessLookupError:
            break
        try:
            await asyncio.wait_for(process.wait(), wait)
            break
        except asyncio.TimeoutError:
            continue
    await process.wait()
    try:
        os.killpg(process.pid, signal.SIGKILL)  # what the process left behind
    except ProcessLookupError:
        pass


async def run_check(
    runner: Runner, segments: Sequence[Segment], at_once: int, say=print
) -> None:
    """Run every segment that has no result yet, the longest first."""
    todo = [s for s in segments if runner.store.result(s) is None]
    todo.sort(key=lambda s: -s.minutes)
    if not todo:
        return
    runner.code()  # refuses a tree that is no checkout
    if not await runner.answers(runner.endpoint):
        raise CheckError("the endpoint does not answer with its window")
    for segment in todo:
        runner.prepare(segment)
    seats = asyncio.Semaphore(at_once)

    async def one(segment: Segment) -> None:
        async with seats:
            say(f"{time.strftime('%H:%M')} {segment.name}: started")
            result = await runner.run(segment)
            runner.store.save(segment, result)
            say(f"{time.strftime('%H:%M')} {_line(segment, result)}")

    work = [asyncio.create_task(one(s)) for s in todo]
    watch = asyncio.create_task(runner.watch())
    everything = asyncio.gather(*work)
    try:
        await asyncio.wait({watch, everything}, return_when=asyncio.FIRST_COMPLETED)
        if watch.done():
            watch.result()
        await everything
    finally:
        for task in (watch, *work):
            task.cancel()
        await asyncio.gather(watch, everything, *work, return_exceptions=True)


# ── what a segment did ────────────────────────────────────────────────


def _goals(work: Path) -> dict[str, str]:
    mission = json.loads((work / ".agent" / "mission.json").read_text())
    return {g["id"]: g["status"] for g in mission["goals"]}


def gather(
    segment: Segment,
    work: Path,
    store: Store,
    before: dict[str, str],
    ended: list[dict],
    seconds: float,
    code: str,
) -> dict:
    """The record of a segment, from its history, its mission and the listener."""
    events = reader.load_events(str(work / ".agent"))
    turns = [e for e in events if e["event_type"] == "inference_call"]
    steps = {(e["flow"], e["step"]) for e in events if e["event_type"] == "step_start"}
    faults_file = store.path("faults", segment, ".txt")
    lines = faults_file.read_text().splitlines() if faults_file.exists() else []
    faults = [json.loads(line) for line in lines]
    after = _goals(work)
    mission = json.loads((work / ".agent" / "mission.json").read_text())
    log = store.path("logs", segment, ".txt").read_text(errors="replace")
    done = [g for g, s in after.items() if s == "complete"]
    return {
        "segment": segment.name,
        "code": code,
        "minutes": round(seconds / 60, 1),
        "processes": ended,
        "ended": mission["status"],
        # "parked" when its clock ran out, else what the run's last flow ended as.
        "terminated": ([""] + re.findall(r"^Agent terminated: (\S+)", log, re.M))[-1]
        or "parked",
        "last_lines": [line[:300] for line in log.splitlines()[-4:]],
        "cycles": sum(
            e["event_type"] == "cycle_end" and e["flow"] not in ENTRY_FLOWS
            for e in events
        ),
        "steps": sorted(".".join(s) for s in steps),
        "contract_errors": [f for f in faults if f["contract"]],
        "crashed_cycles": [f for f in faults if f["ends"] == "the cycle"],
        "other_faults": [
            f for f in faults if not f["contract"] and f["ends"] != "the cycle"
        ],
        # A stop the check sent is no fault.
        "died": [e["code"] for e in ended if e["how"] == "by itself" and e["code"]],
        "cut": ended[-1]["how"].startswith("cut"),
        "goals": {
            "completed": sum(before.get(g) != "complete" for g in done),
            "opened_again": sum(
                s == "complete" and after.get(g) != "complete"
                for g, s in before.items()
            ),
            "open": len(after) - len(done),
        },
        "tokens": {
            "written": sum(t.get("generated_tokens") or 0 for t in turns),
            "read": sum(t.get("fresh_prefill_tokens") or 0 for t in turns),
            "calls": len(turns),
            "failed_calls": sum(bool(t.get("error")) for t in turns),
        },
    }


def _line(segment: Segment, r: dict) -> str:
    return (
        f"{segment.name:12}{r['minutes']:6.0f} min {r['cycles']:4} cycles "
        f"{len(r['steps']):4} steps  contract errors {len(r['contract_errors'])}, "
        f"crashed cycles {len(r['crashed_cycles'])}, goals completed "
        f"{r['goals']['completed']}, {r['tokens']['written']:,} tokens written"
        + (f"  PROCESS DIED {r['died']}" if r["died"] else "")
        + ("  CUT: its flow did not end" if r["cut"] else "")
        + ("  THE RUN ENDED AS FAILED" if r["terminated"] == "failed" else "")
        + (
            f"  {failed} calls failed"
            if (failed := r["tokens"]["failed_calls"])
            else ""
        )
    )


# ── plan ──────────────────────────────────────────────────────────────


def hours(segments: Sequence[Segment], at_once: int, stretched: float) -> float:
    """The elapsed time, each segment going to the seat that is free first."""
    seats = [0.0] * at_once
    for minutes in sorted((s.expected_minutes for s in segments), reverse=True):
        seats[seats.index(min(seats))] += minutes * stretched
    return max(seats) / 60


def _of_the_plan(stages: dict[str, set[Step]]) -> set[Step]:
    """The steps the stages S1a to S6 change. The rulings are beside them: counted in,
    they would move the count that the checks before them were given."""
    beside = changed.RULINGS
    return set().union(*(found for n, found in stages.items() if n not in beside))


def _reach(steps: set[Step], stages: dict[str, set[Step]]) -> str:
    return ", ".join(
        f"{name} {len(steps & found)} of {len(found)}" for name, found in stages.items()
    )


def plan_text(check: Check, run: StoredRun, speeds: Mapping[int, float]) -> str:
    """The segments, what each is expected to reach, the price, and what none reaches."""
    lines = [f"CHECK {check.number}: {check.title}"]
    if not check.segments:
        return "\n".join([*lines, check.note])
    every = changed.read()
    stages = {n: every[n] for n in check.stages if n in every}
    any_stage = _of_the_plan(every)
    together: set[Step] = set()
    for s in check.segments:
        got = run.expected(s)
        together |= got
        state = run.state_for(s) if s.from_state else None
        begins = (
            f"minute {state.minute:.0f}, {state.commit[:8]}" if state else s.mission
        )
        limit = f"{s.minutes} min" + (
            f" or {s.max_cycles} cycle" if s.max_cycles else ""
        )
        lines.append(
            f"  {s.name:12}{limit:18}from {begins:26}{s.why}\n"
            + (
                f"  {'':12}expected {len(got)} steps, {len(got & any_stage)} of those any "
                f"stage changes; {_reach(got, stages)}"
                if got
                else f"  {'':12}no stored step list says what it reaches"
            )
        )
    missed = {n: sorted(found - together) for n, found in stages.items()}
    lines += [
        f"  together: {len(together & any_stage)} of {len(any_stage)} changed steps "
        f"(higher is better); {_reach(together, stages)}",
        f"PRICE (more than {check.at_once} at once is of no use):",
    ]
    for n in sorted({*speeds, 1, 2, 4}):
        if n not in speeds:
            lines.append(f"  {n} at once: no speed measured")
            continue
        by = stretch(speeds, n)
        lines.append(
            f"  {n} at once: {hours(check.segments, n, by):.1f} h, clocks x{by:.2f} "
            f"({speeds[n]:g} tokens a second in all)"
        )
    for name, steps in missed.items():
        flows = Counter(s[0] for s in steps)
        said = ", ".join(f"{f} {n}" for f, n in flows.most_common())
        lines.append(
            f"NO SEGMENT IS EXPECTED TO REACH, of {name}: {len(steps)}: {said}"
        )
        lines += [f"    {'.'.join(s)}" for s in steps]
    return "\n".join(lines)


# ── show ──────────────────────────────────────────────────────────────


def _follows(flows: dict) -> dict[Step, set[str]]:
    """Every step's possible next steps in its flow."""
    follows: dict[Step, set[str]] = {}
    for flow, body in flows.items():
        if not isinstance(body, dict) or "steps" not in body:
            continue
        for name, step in body["steps"].items():
            found = {
                r["transition"]
                for r in ((step.get("resolver") or {}).get("rules") or [])
            }
            turn = (step.get("turn") or {}).get("transitions") or {}
            for where in turn.values():
                found |= set(where.values()) if isinstance(where, dict) else {where}
            follows[flow, name] = {f for f in found if isinstance(f, str)}
    return follows


def had_to_run(here: set[str], missing: set[str], flows: dict) -> list[str]:
    """Of the steps ``missing`` here, those a step that ran leads to whatever happens."""
    found = []
    for (flow, name), after in _follows(flows).items():
        if f"{flow}.{name}" in here and len(after) == 1:
            step = f"{flow}.{next(iter(after))}"
            if step in missing:
                found.append(step)
    return sorted(set(found))


def _fault(name: str, f: dict) -> str:
    where = ".".join(filter(None, (f["flow"], f["step"])))
    return f"  {name}: {where}: {f['type']}, ended {f['ends']}: {f['message'][:200]}"


def show(check: Check, store: Store, baseline: Store | None) -> str:
    """Each segment, the pass line, and the changed steps that were reached."""
    got = {s.name: store.result(s) for s in check.segments}
    lines = [f"CHECK {check.number}: {check.title}"]
    for s in check.segments:
        result = got[s.name]
        lines.append(_line(s, result) if result else f"{s.name:12}not run")
    done = {name: r for name, r in got.items() if r}
    codes = sorted({r["code"] for r in done.values()})
    if len(codes) > 1:
        lines.append(f"the segments ran on different code: {', '.join(codes)}")
    lines += ["", *_verdict(check, done, baseline), ""]
    ran = {tuple(s.split(".")) for r in done.values() for s in r["steps"]}
    every = changed.read()
    lines.append("CHANGED STEPS THAT RAN (higher is better):")
    stages = {name: every[name] for name in check.stages if name in every}
    for name, found in stages.items():
        lines.append(f"  {_reach(ran, {name: found})}")
    union = _of_the_plan(every)
    lines.append(f"  of every stage S1a to S6: {len(ran & union)} of {len(union)}")
    for name, found in stages.items():
        lines += ["", f"CHANGED STEPS THAT DID NOT RUN, of {name}: {len(found - ran)}"]
        lines += _by_flow(found - ran)
    return "\n".join(lines)


def _by_flow(steps: set[Step]) -> list[str]:
    flows: dict[str, list[str]] = {}
    for flow, step in sorted(steps):
        flows.setdefault(flow, []).append(step)
    return [f"  {flow}: {', '.join(names)}" for flow, names in flows.items()]


def _verdict(check: Check, done: dict[str, dict], baseline: Store | None) -> list[str]:
    errors = [(n, f) for n, r in done.items() for f in r["contract_errors"]]
    complete = len(done) == len(check.segments)
    tests = [(not errors, f"no contract error: {len(errors)} (lower is better)")]
    notes = [_fault(n, f) for n, f in errors]
    crashes = [(n, f) for n, r in done.items() for f in r["crashed_cycles"]]
    died = [n for n, r in done.items() if r["died"]]
    tests.append((not died, f"no process died: {len(died)} {' '.join(died)}".rstrip()))
    for n in died:
        notes += [f"  {n}: {line}" for line in done[n]["last_lines"]]
    if baseline is None:
        notes += [_fault(n, f) for n, f in crashes if not f["contract"]]
        lines = [f"{len(crashes)} crashed cycles; nothing to compare with"]
    else:
        lines = []
        pairs = {
            s.name: (done[s.name], baseline.result(s))
            for s in check.segments
            if s.name in done and baseline.result(s)
        }
        if not pairs:
            raise CheckError(f"{baseline.root} has no segment of this check")
        flows = json.loads((Path(paths.flows_dir()) / "compiled.json").read_text())
        there = {".".join(step) for step in _follows(flows)}
        forced, untaken, gone = [], 0, 0
        for name, (here, then) in pairs.items():
            missing = set(then["steps"]) - set(here["steps"])
            gone += len(missing - there)
            missing &= there
            must = had_to_run(set(here["steps"]), missing, flows)
            forced += [
                f"  {name}: {s} did not run after the step before it" for s in must
            ]
            untaken += len(missing) - len(must)
        known = {
            (f["flow"], f["type"])
            for _, then in pairs.values()
            for f in then["crashed_cycles"]
        }
        new = [(n, f) for n, f in crashes if (f["flow"], f["type"]) not in known]
        now = sum(here["goals"]["completed"] for here, _ in pairs.values())
        then_ = sum(then["goals"]["completed"] for _, then in pairs.values())
        tests += [
            (
                not forced,
                f"every baseline step that had the chance ran: {len(forced)} did not",
            ),
            (not new, f"no crashed cycle the baseline lacks: {len(new)}"),
            (
                3 * now >= 2 * then_,
                f"goals completed, {now} against the baseline's {then_} (an alarm only)",
            ),
        ]
        notes += forced + [_fault(n, f) for n, f in new if not f["contract"]]
        lines.append(
            f"{len(pairs)} segments compared; {untaken} more baseline steps did not run "
            "because their branch was not taken"
            + (f"; {gone} are no longer in the flows" if gone else "")
        )
    passed = complete and all(ok for ok, _ in tests)
    head = "PASSED" if passed else "NOT PASSED" if complete else "NOT COMPLETE"
    return [
        head,
        *(f"  {'ok  ' if ok else 'FAIL'} {said}" for ok, said in tests),
        *notes,
        *lines,
    ]


# ── the command line ──────────────────────────────────────────────────


def _speed(text: str) -> tuple[int, float]:
    n, _, tps = text.partition("=")
    return int(n), float(tps)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, help: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help)

    def speeds(p: argparse.ArgumentParser) -> None:
        p.add_argument("--machine", choices=tuple(SPEEDS), default="rig")
        p.add_argument("--speed", type=_speed, action="append", default=[])

    p = command("plan", "the segments, what they should reach, and the price")
    p.add_argument("--check", type=int, choices=tuple(CHECKS))
    p.add_argument("--stored", type=Path, required=True)
    speeds(p)

    p = command("run", "run the segments that have no result yet")
    p.add_argument("--check", type=int, choices=tuple(CHECKS), required=True)
    p.add_argument("--stored", type=Path, help="a finished run's .agent directory")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--endpoint", required=True, help="LLMVP's GraphQL URL")
    p.add_argument("--label", required=True, help="the model's name in the results")
    p.add_argument("--at-once", type=int, default=1)
    p.add_argument("--only", action="append", help="a segment to run; all by default")
    p.add_argument("--again", action="append", default=[], help="a segment to repeat")
    speeds(p)

    p = command("show", "the pass line and the changed steps that ran")
    p.add_argument("--check", type=int, choices=tuple(CHECKS), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--baseline", type=Path, help="the directory of an earlier check's run"
    )
    return ap


def _named(check: Check, names: Sequence[str]) -> list[Segment]:
    by_name = {s.name: s for s in check.segments}
    unknown = [n for n in names if n not in by_name]
    if unknown:
        raise CheckError(f"check {check.number} has no segment {', '.join(unknown)}")
    return [by_name[n] for n in names]


async def _until_told(check: Awaitable[None]) -> None:
    """Run ``check``; a SIGTERM stops it and every segment it has started."""
    task = asyncio.ensure_future(check)
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        await task
    except asyncio.CancelledError:
        raise CheckError("stopped: no segment in progress is kept") from None


def _run(args: argparse.Namespace) -> None:
    check = CHECKS[args.check]
    if not check.segments:
        raise CheckError(check.note)
    by = stretch(SPEEDS[args.machine] | dict(args.speed), args.at_once)
    store = Store(args.out)
    segments = _named(check, args.only or [s.name for s in check.segments])
    again = _named(check, args.again)
    stored = None
    if any(s.from_state for s in segments):
        if args.stored is None:
            raise CheckError("this check starts segments from states: give --stored")
        stored = StoredRun.read(args.stored)
    store.begin(check=check.number, label=args.label, stretch=round(by, 3))
    for segment in again:
        store.forget(segment)
    runner = Runner(store, stored, args.endpoint, by)
    asyncio.run(_until_told(run_check(runner, segments, args.at_once)))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "plan":
            run = StoredRun.read(args.stored)
            speeds = SPEEDS[args.machine] | dict(args.speed)
            wanted = [args.check] if args.check else list(CHECKS)
            print("\n\n".join(plan_text(CHECKS[k], run, speeds) for k in wanted))
        elif args.command == "run":
            _run(args)
        else:
            baseline = Store(args.baseline) if args.baseline else None
            print(show(CHECKS[args.check], Store(args.out), baseline))
    except CheckError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
