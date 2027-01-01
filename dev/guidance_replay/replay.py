#!/usr/bin/env python3
"""Do testers get to the behaviour without the guidance a diagnosis wrote for them, and
without a charter written for the occasion?

A stored play test that carried guidance is run again on the program as it stood when it
was dispatched, in four arms:

    guided     with the goal's guidance
    unguided   with the goal's guidance empty
    reused     with the guidance empty, and the charter the same goal had at its play
               test before this one; no charter is written
    low_effort with the guidance empty, and the charter written at effort 10

Every run is made now, on today's code; what the stored test came to is shown beside them
and is not an arm. A case whose goal had no earlier charter has no reused run.

    P=dev/guidance_replay/replay.py
    python $P plan  --stored WORKSPACE/.agent [--stored ...] --out DIR [--seed 1]
                    [--size 45] [--later 12] [--seats 2]
    python $P run   --out DIR --endpoint URL --label MODEL [--concurrency 2]
                    [--effort N] [--arm guided --arm unguided ...]
    python $P show  --out DIR
    python $P pack  --out DIR --pack PACK --key KEY.json --seed 1
    python $P tally --key KEY.json --verdicts PACK/verdicts [--tps 100 --tps 8 ...]

WHICH CASES. ``plan`` decides them from the stored runs and a seed, before anything is
run, and writes them to DIR/cases.json, which is settled once a run has begun:
  1. every test that is known not to have arrived (not_arrived.json) and can be restored;
  2. from the FIRST --stored run, at random, one test a goal and no goal twice: tests of
     guidance that had been used before until --later of them are in, then tests of fresh
     guidance until --size is reached.

ONE RUN. The stored workspace is written into a directory of its own under DIR/work, the
goal is put through production's re-test dispatch, and the flow that dispatch names is
executed once; its return to the controller is not followed. The workspace's name says
nothing of the arm. In the reused arm the harness answers the call of the flow's charter
step itself (``answering``); every other call goes to the endpoint.

EFFORT. A call is sent at the effort its step states, or all of them at --effort N, except
the charter step's in the low_effort arm. A server need not follow: one whose config has
``thinking: "on"`` serves every call at one level, and two efforts can be one level under
two numbers. So before a low_effort run ``run`` asks the endpoint for one token at each of
the two efforts, and refuses when they are not two levels. A mission that was served under
"on" is matched by a server that follows the request and --effort at the level it had.

WHAT MUST BE RUNNING: the LLMVP server at --endpoint, with a seat for each run at once.
The terminal server is no service: every run starts one as its own child process and ends
it with itself. ``python`` on the PATH of the calling shell is what the tester's shell
runs. That shell is a real one, as in a mission: only its starting directory keeps it out
of other files, and two runs at once share /tmp.

``run`` never repeats a finished run, and stops at once when the endpoint or a terminal
does not answer. DIR must lie outside the repository.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from statistics import median
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import paths  # noqa: E402
from agent.actions.mission_actions import _functional_retest_dispatch  # noqa: E402
from agent.actions.pipeline_actions import _load_env_config  # noqa: E402
from agent.actions.registry import build_action_registry  # noqa: E402
from agent.context_fit import serving_window  # noqa: E402
from agent.effects.local import LocalEffects  # noqa: E402
from agent.effects.protocol import InferenceResult  # noqa: E402
from agent.effects.teardown import drain_effects  # noqa: E402
from agent.errors import FlowRuntimeError  # noqa: E402
from agent.history import reader  # noqa: E402
from agent.loader import load_compiled  # noqa: E402
from agent.loop import _resolve_tail_call  # noqa: E402
from agent.models import FlowResult  # noqa: E402
from agent.runtime import execute_flow, init_renderers  # noqa: E402
from agent.tail_call import FlowTailCall  # noqa: E402
from agent.trace import get_step_context  # noqa: E402
from agent.turn_renderer import EmptyMenuError  # noqa: E402
from dev.guidance_replay import charters  # noqa: E402
from dev.guidance_replay.served import PointClient  # noqa: E402
from dev.guidance_replay.stored import (  # noqa: E402
    TEST_FLOWS,
    GUIDANCE_MARK,
    Cost,
    State,
    StoredError,
    StoredTest,
    Verdict,
    is_charter,
    previous_charter,
    read_charters,
    read_tests,
    restore,
    verdict_of,
)
from dev.guidance_replay.walk import GIVEN, WalkError, read_walk  # noqa: E402

NOT_ARRIVED = Path(__file__).with_name("not_arrived.json")
#: The effort of the charter step in the low_effort arm.
LOW = 10
#: A GUESS, for the price alone: a charter's own text (a median of 837 tokens in the Qwen
#: run) and a short thought before it.
LOW_CHARTER_TOKENS = 1300
CONTROLLER, DISPATCH_STEP = "mission_control", "dispatch_functional_test"


class ReplayError(RuntimeError):
    """The tool cannot go on: a bad argument, files that do not fit, a dead server."""


class Arm(str, Enum):
    GUIDED = "guided"
    UNGUIDED = "unguided"
    REUSED = "reused"
    LOW_EFFORT = "low_effort"


# ── the cases ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Case:
    """A stored test that is run again, and what it came to when it was stored."""

    name: str
    agent_dir: str
    run_id: str
    cycle: int
    goal_id: str
    use: int
    verdict: str
    known_not_arrived: bool
    cost: dict
    #: The part of ``cost`` before the tester's first turn.
    planning: dict
    #: The charter the reused arm takes: its run_id and cycle, whether it was ``guided``
    #: and ``explored`` (stored.Charter), and the ``edits`` to the program since.
    previous: dict | None
    #: The mission's own statement of the goal, and whether it is a reported defect.
    goal: str
    defect: bool

    @property
    def arms(self) -> list[Arm]:
        return [a for a in Arm if a is not Arm.REUSED or self.previous]


@dataclass(frozen=True)
class Choice:
    cases: list[Case]
    #: (run_id, cycle) as text, and why the test is no case.
    left_out: dict[str, str]


def known_not_arrived() -> set[tuple[str, int]]:
    return {(r, c) for r, c in json.loads(NOT_ARRIVED.read_text())["tests"]}


def choose(
    runs: Sequence[Sequence[StoredTest]],
    not_arrived: set[tuple[str, int]],
    *,
    seed: int,
    size: int,
    later: int,
) -> Choice:
    """The cases by the rule in this file's head; ``runs[0]`` is the one drawn from."""
    left_out: dict[str, str] = {}
    usable: list[list[tuple[StoredTest, State]]] = []
    for tests in runs:
        usable.append([])
        for test in tests:
            if test.verdict in (Verdict.LOST, Verdict.CRASHED):
                left_out[_ref(test)] = "no verdict was stored"
                continue
            try:
                state = State(test)
                state.check()
            except StoredError as e:
                left_out[_ref(test)] = str(e)
                continue
            usable[-1].append((test, state))
    missed = [t for tests in usable for t in tests if t[0].key in not_arrived]
    chosen = list(missed)
    goals = {t.goal_id for t, _ in chosen}
    drawn = [t for t in usable[0] if t[0].key not in not_arrived]
    random.Random(seed).shuffle(drawn)
    wanted_later = later - sum(t.use > 1 for t, _ in chosen)
    first = [t for t in drawn if t[0].use == 1]
    for pool, wanted in (
        ([t for t in drawn if t[0].use > 1], wanted_later),
        (first, size),
    ):
        for test, state in pool:
            if wanted <= 0 or len(chosen) >= size:
                break
            if test.goal_id in goals:
                continue
            chosen.append((test, state))
            goals.add(test.goal_id)
            wanted -= 1
    taken = {t.key for t, _ in chosen}
    for number, tests in enumerate(usable):
        for test, _ in tests:
            if test.key in taken:
                continue
            left_out[_ref(test)] = (
                "its run gives only the tests that did not arrive"
                if number
                else (
                    "its goal has a case already"
                    if test.goal_id in goals
                    else "not drawn: the cases were full"
                )
            )
    cases = [
        Case(
            name=f"c{number:02}",
            agent_dir=str(test.agent_dir),
            run_id=test.run_id,
            cycle=test.cycle,
            goal_id=test.goal_id,
            use=test.use,
            verdict=test.verdict.value,
            known_not_arrived=test.key in not_arrived,
            cost=asdict(test.cost),
            planning=asdict(test.planning),
            previous=test.previous
            and {
                "run_id": test.previous.run_id,
                "cycle": test.previous.cycle,
                "guided": test.previous.guided,
                "explored": test.previous.explored,
                "edits": test.edits_since,
            },
            goal=state.goal.statement(),
            defect=state.goal.origin == "quality_gate",
        )
        for number, (test, state) in enumerate(
            sorted(chosen, key=lambda t: t[0].key), 1
        )
    ]
    return Choice(cases, left_out)


def _ref(test: StoredTest) -> str:
    return f"{test.run_id} cycle {test.cycle}"


# ── the directory of a replay ─────────────────────────────────────────


@dataclass(frozen=True)
class Job:
    case: Case
    arm: Arm


class Store:
    """``cases.json``, ``run.json``, ``results/<case>-<arm>.json`` and ``work/<name>``."""

    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        if self.root.is_relative_to(ROOT):
            raise ReplayError(f"{root} must lie outside the repository")

    def write_choice(self, choice: Choice, seed: int) -> None:
        path = self.root / "cases.json"
        data = {
            "seed": seed,
            "cases": [asdict(c) for c in choice.cases],
            "left_out": choice.left_out,
        }
        begun = (self.root / "run.json").exists()
        if begun and json.loads(path.read_text()) != data:
            raise ReplayError(f"{path} holds other cases; use a new directory")
        _write(path, data)

    def _choice(self) -> dict:
        path = self.root / "cases.json"
        if not path.exists():
            raise ReplayError(f"{path} does not exist: run plan first")
        return json.loads(path.read_text())

    def cases(self) -> list[Case]:
        return [Case(**c) for c in self._choice()["cases"]]

    def arms(self, case: Case) -> list[Arm]:
        """The arms of a case that this directory's run makes: all, until it is begun."""
        path = self.root / "run.json"
        if not path.exists():
            return case.arms
        made = json.loads(path.read_text())["arms"]
        return [a for a in case.arms if a.value in made]

    def jobs(self) -> list[Job]:
        """The runs of every case, one after the other, in a random order."""
        rng = random.Random(self._choice()["seed"])
        jobs = []
        for case in self.cases():
            order = rng.sample(case.arms, len(case.arms))
            jobs += [Job(case, a) for a in order if a in self.arms(case)]
        return jobs

    def workspace(self, job: Job) -> Path:
        named = f"{self._choice()['seed']}:{job.case.name}:{job.arm.value}"
        return self.root / "work" / hashlib.sha256(named.encode()).hexdigest()[:12]

    def _result(self, job: Job) -> Path:
        return self.root / "results" / f"{job.case.name}-{job.arm.value}.json"

    def result(self, job: Job) -> dict | None:
        path = self._result(job)
        return json.loads(path.read_text()) if path.exists() else None

    def save(self, job: Job, result: dict) -> None:
        _write(self._result(job), result)

    def begin(self, **settings: Any) -> None:
        """Settle what the runs of this directory are made with."""
        path = self.root / "run.json"
        if path.exists() and (before := json.loads(path.read_text())) != settings:
            raise ReplayError(f"{self.root} is a run of {before}, not of {settings}")
        _write(path, settings)


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    part.replace(path)


# ── one run ───────────────────────────────────────────────────────────

#: What a call made outside any step is made from.
NO_STEP = {"flow": "", "step": ""}

#: Builds the effects of a workspace: (workspace, endpoint, history mode, the charter the
#: harness answers the charter step with, or None to have one written).
MakeEffects = Callable[[Path, str, str, str | None], LocalEffects]


def answering(factory: Callable[..., Any], charter: str | None) -> Callable[..., Any]:
    """``factory``, its clients answering the charter step with ``charter``.

    The call is known by the step it is made from: the flow and step the runtime binds
    around every action (trace.step_context), which are also what the history files the
    call under. The prompt is not looked at. No other call is touched."""
    if charter is None:
        return factory

    def make(**kw: Any) -> Any:
        client = factory(**kw)
        ask = client.run_inference

        async def run_inference(*args: Any, **more: Any) -> InferenceResult:
            if not is_charter(get_step_context() or NO_STEP):
                return await ask(*args, **more)
            return InferenceResult(
                text=charter, tokens_generated=0, finished=True, end_reason=GIVEN
            )

        client.run_inference = run_inference
        return client

    return make


def set_efforts(effects: LocalEffects, every: int | None, charter: int | None) -> None:
    """Send every call of ``effects`` at the effort ``every`` and the charter step's at
    ``charter``; None leaves a call at its step's own. Nothing else of a call changes, and
    the history records the effort that was sent."""
    ask, turn = effects.run_inference, effects.session_inference

    def settings(own: dict | None) -> dict | None:
        at_charter = charter is not None and is_charter(get_step_context() or NO_STEP)
        effort = charter if at_charter else every
        return own if effort is None else {**(own or {}), "effort": effort}

    async def run_inference(
        prompt: str, config_overrides: dict | None = None, **more: Any
    ) -> InferenceResult:
        return await ask(prompt, settings(config_overrides), **more)

    async def session_inference(
        session_id: str, prompt: str, config_overrides: dict | None = None
    ) -> InferenceResult:
        return await turn(session_id, prompt, settings(config_overrides))

    effects.run_inference = run_inference  # type: ignore[method-assign]
    effects.session_inference = session_inference  # type: ignore[method-assign]


def real_effects(
    workspace: Path, endpoint: str, history: str, charter: str | None = None
) -> LocalEffects:
    """What ``mission start`` builds, without the snapshots of the workspace."""
    return LocalEffects(
        working_directory=str(workspace),
        llmvp_endpoint=endpoint,
        history_mode=history,
        history_snapshot=False,
        inference_factory=answering(PointClient, charter),
    )


async def dispatch(effects: LocalEffects, goal_id: str, after: str) -> dict:
    """Send the goal to its re-test as the functional sweep does, run that flow once and
    return what the play test left behind."""
    flows = load_compiled(paths.flows_dir())
    mission = await effects.load_mission()
    goal = next(g for g in mission.goals if g.id == goal_id)
    env = await _load_env_config(effects)
    config = _functional_retest_dispatch(
        goal,
        after=after,
        goal_mode=goal.interaction_mode or "",
        run_command="",
        interactive_prompt=env.get("interactive_prompt", ""),
    )
    controller = flows[CONTROLLER]
    handed = _resolve_tail_call(
        FlowResult(
            status=str(controller.steps[DISPATCH_STEP].status),
            context={
                "mission_id": mission.id,
                "mission": mission,
                "dispatch_config": config,
            },
            tail_call=controller.steps[DISPATCH_STEP].tail_call,
        ),
        controller,
        flows,
    )
    assert isinstance(handed, FlowTailCall)
    flow = flows[handed.target_flow]
    inputs = {**handed.inputs, "_trace_cycle": 0}
    left: dict[str, Any] = {"directive": config["flow_directive"], "crash": ""}
    try:
        done = await execute_flow(
            flow_def=flow,
            inputs=inputs,
            action_registry=build_action_registry(),
            effects=effects,
            flow_registry=flows,
        )
    except (FlowRuntimeError, EmptyMenuError) as e:
        return {**left, "crash": str(e), "report": None, "context": {}}
    back = _resolve_tail_call(done, flow, flows)
    assert isinstance(back, FlowTailCall)
    report = (back.inputs.get("last_result") or {}).get("directive_report")
    return {**left, "report": report, "context": done.context}


async def replay(
    job: Job,
    state: State,
    workspace: Path,
    endpoint: str,
    make_effects: MakeEffects,
    effort: int | None = None,
) -> dict:
    """Restore the workspace, run the play test and gather what is kept of it."""
    if workspace.exists():
        shutil.rmtree(workspace)
    guided = job.arm is Arm.GUIDED
    restore(state, workspace, endpoint=endpoint, guided=guided)
    reused = previous_charter(state, workspace) if job.arm is Arm.REUSED else None
    effects = make_effects(workspace, endpoint, "full", reused)
    set_efforts(effects, effort, LOW if job.arm is Arm.LOW_EFFORT else None)
    started = time.monotonic()
    try:
        left = await dispatch(effects, job.case.goal_id, state.after)
        left["charter_point"] = charter_point(effects)
    finally:
        await drain_effects(effects)
    seconds = time.monotonic() - started
    events = reader.load_events(str(workspace / ".agent"))
    turns = [e for e in events if e["event_type"] == "inference_call"]
    asked = None
    for turn in filter(is_charter, turns):
        as_asked = (GUIDANCE_MARK in turn["prompt_content"]) is guided
        given = turn.get("end_reason") == GIVEN
        if not as_asked or given is not (reused is not None):
            raise ReplayError(
                f"{job.case.name}: the {job.arm.value} charter is not that"
            )
        asked = None if given else turn.get("effort")
    report, context = left["report"] or {}, left["context"]
    cost = Cost(
        calls=sum(t.get("end_reason") != GIVEN for t in turns),
        read=sum(t.get("fresh_prefill_tokens") or 0 for t in turns),
        written=sum(t.get("generated_tokens") or 0 for t in turns),
        seconds=round(seconds, 1),
    )
    session = context.get("session_history") or []
    steps = [e for e in events if e.get("flow") in TEST_FLOWS and e.get("step")]
    try:
        walked = None if left["crash"] else read_walk(steps, session)
    except WalkError as e:
        walked = {"fault": str(e)}
    return {
        "case": job.case.name,
        "arm": job.arm.value,
        "workspace": str(workspace),
        "verdict": (
            Verdict.CRASHED if left["crash"] else verdict_of(left["report"])
        ).value,
        "vetoed": bool(report.get("acceptance_vetoed")),
        "headline": report.get("headline", ""),
        "summary": report.get("summary", ""),
        "crash": left["crash"],
        "terminal_failure": report.get("terminal_failure", ""),
        "turn_errors": [t["error"] for t in turns if t.get("error")],
        "charter_effort": {"asked": asked, "served": left["charter_point"]},
        "directive": left["directive"],
        "charter": context.get("execution_persona", ""),
        "typed": [e["input"] for e in session if e.get("input")],
        "transcript": context.get("terminal_output", ""),
        "walk": walked,
        "cost": asdict(cost),
    }


# ── run ───────────────────────────────────────────────────────────────


def charter_point(effects: LocalEffects) -> int | None:
    """The effort the server said it served the charter at; the turns table holds only
    the effort that was asked for."""
    return getattr(effects._get_inference(), "charter_point", None)


def _step_effort() -> int:
    """The effort the charter step states."""
    flow = load_compiled(paths.flows_dir())["interact"]
    return flow.steps["plan_interaction"].turn.config["effort"]


async def check_efforts(
    endpoint: str, make_effects: MakeEffects, effort: int | None
) -> None:
    """Raise unless the endpoint serves the low effort and the one the other arms'
    charters are asked at as two levels. Two that share a level's text have prompts of
    one length, which is how they are found out."""
    fresh = _step_effort() if effort is None else effort
    got = []
    with tempfile.TemporaryDirectory() as empty:
        effects = make_effects(Path(empty), endpoint, "off", None)
        client = effects._get_inference()
        try:
            for asked in (LOW, fresh):
                settings = {"effort": asked, "max_tokens": 1}
                result = await client.run_inference("Say yes.", settings)
                if result.error:
                    raise ReplayError(f"one token at effort {asked}: {result.error}")
                point = getattr(client, "last_point", None)
                got.append((point, result.prompt_tokens))
        finally:
            await drain_effects(effects)
    (low, low_length), (high, high_length) = got
    if low is None or high is None:
        raise ReplayError("the endpoint does not say at which effort it serves a call")
    if low == high or low_length == high_length:
        raise ReplayError(
            f"the low_effort arm would be the unguided arm again: the endpoint serves "
            f"effort {LOW} at {low} and {fresh} at {high}, with prompts of {low_length} "
            f"and {high_length} tokens. Serve a config that follows the request's effort, "
            "give --effort another level, or leave the arm out with --arm"
        )


def code_version(root: Path = ROOT) -> str:
    """The commit of the code at ``root``; every run of a directory has to be of one. A tree without one is refused, an export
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
        raise ReplayError(
            f"{root} is not a git checkout with a commit, and a run directory is tied to "
            "the commit its runs were made on. Run this from a clone or a worktree of the "
            "commit (git worktree add DIR COMMIT)"
        )
    changed = git("status", "--porcelain", "--untracked-files=no")
    return commit + (" with changes" if changed else "")


async def _answers(effects: LocalEffects) -> bool:
    return (await serving_window(effects))[1]


async def check_servers(endpoint: str, make_effects: MakeEffects) -> None:
    """Raise unless the endpoint reports its window and a terminal server starts."""
    with tempfile.TemporaryDirectory() as empty:
        effects = make_effects(Path(empty), endpoint, "off", None)
        try:
            if not await _answers(effects):
                raise ReplayError("the endpoint does not answer with its window")
            try:
                await effects.mcp_connect("terminal")
            except Exception as e:
                raise ReplayError(f"the terminal server does not start: {e}") from e
        finally:
            await drain_effects(effects)


async def run(
    store: Store,
    label: str,
    endpoint: str,
    *,
    concurrency: int = 1,
    effort: int | None = None,
    arms: Sequence[Arm] = tuple(Arm),
    code: Callable[[], str] = code_version,
    make_effects: MakeEffects = real_effects,
) -> None:
    """Make every run that is not finished yet, ``concurrency`` at a time."""
    version = code()
    cases = store.cases()
    init_renderers()
    await check_servers(endpoint, make_effects)
    if Arm.LOW_EFFORT in arms:
        await check_efforts(endpoint, make_effects, effort)
    made = [a.value for a in Arm if a in arms]
    store.begin(label=label, code=version, effort=effort, arms=made)
    jobs = store.jobs()
    states = _states(cases)
    seats = asyncio.Semaphore(concurrency)
    stopped = asyncio.Event()

    async def one(job: Job) -> None:
        async with seats:
            if stopped.is_set() or store.result(job):
                return
            workspace, state = store.workspace(job), states[job.case.name]
            try:
                result = await replay(
                    job, state, workspace, endpoint, make_effects, effort
                )
                await _must_count(result, endpoint, make_effects)
            except BaseException:
                stopped.set()
                raise
            store.save(job, result)
            print(
                f"{job.case.name} {job.arm.value:9} {result['verdict']:18} "
                f"{result['cost']['seconds']:5.0f} s  {result['headline'][:70]}",
                flush=True,
            )

    # Each run is a task of its own: the terminal's connection has to be closed by the
    # task that opened it.
    for done in await asyncio.gather(*map(one, jobs), return_exceptions=True):
        if isinstance(done, BaseException):
            raise done


async def _must_count(result: dict, endpoint: str, make_effects: MakeEffects) -> None:
    """Raise when a run ended for want of a server: it is no result. A dead endpoint can
    end a session before its first turn, which the flow calls a failure."""
    if result["terminal_failure"]:
        raise ReplayError(f"a terminal failed: {result['terminal_failure']}")
    unjudged = result["verdict"] in (Verdict.LOST.value, Verdict.CRASHED.value)
    if unjudged or result["turn_errors"] or not result["transcript"]:
        await check_servers(endpoint, make_effects)


def _states(cases: Sequence[Case]) -> dict[str, State]:
    stored = {
        (folder, t.key): t
        for folder in {c.agent_dir for c in cases}
        for t in read_tests(Path(folder))
    }
    return {c.name: State(stored[c.agent_dir, (c.run_id, c.cycle)]) for c in cases}


# ── plan and show ─────────────────────────────────────────────────────


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h"


def plan_text(choice: Choice, runs: Sequence[Sequence[StoredTest]], seats: int) -> str:
    """The cases, the tests left out, and the price at the first run's speed."""
    cases = choice.cases
    lines = [
        f"{'case':5}{'stored test':32}{'goal':14}{'use':>4}  {'stored verdict':20}"
        f"{'did it arrive':20}charter before it"
    ]
    for c in cases:
        known = "no" if c.known_not_arrived else "not read as a miss"
        lines.append(
            f"{c.name:5}{c.run_id + f' {c.cycle}':32}{c.goal_id:14}{c.use:>4}  "
            f"{c.verdict:20}{known:20}{_before(c)}"
        )
    missed = sum(c.known_not_arrived for c in cases)
    lines += [
        "",
        f"{len(cases)} cases of {len({c.goal_id for c in cases})} goals: {missed} that "
        f"did not arrive, {len(cases) - missed} others; {sum(c.use == 1 for c in cases)}"
        f" first uses of a guidance, {sum(c.use > 1 for c in cases)} later ones",
        "",
        *_reuse(cases),
        "",
        f"LEFT OUT: {len(choice.left_out)} tests",
    ]
    for why, count in Counter(choice.left_out.values()).most_common():
        lines.append(f"  {count:4}  {why}")
    lines += [f"    {ref}: {why}" for ref, why in choice.left_out.items()]
    return "\n".join([*lines, "", *_price(cases, runs[0], seats)])


def _before(case: Case) -> str:
    if not case.previous:
        return "none"
    edits = case.previous["edits"]
    return (
        f"{edits} edit round{'' if edits == 1 else 's'} ago"
        + (", with guidance" if case.previous["guided"] else "")
        + (", for a capability not built yet" if case.previous["explored"] else "")
    )


def _reuse(cases: Sequence[Case]) -> list[str]:
    """Which cases have a reused arm, and how old its charters are."""
    have = [c.previous for c in cases if c.previous]
    lines = [
        f"REUSED ARM: {len(have)} of the {len(cases)} cases have an earlier charter of "
        "their goal"
    ]
    if have:
        edits = [p["edits"] for p in have]
        lines.append(
            f"  {sum(p['guided'] for p in have)} of them were written with guidance, "
            f"{sum(p['explored'] for p in have)} for a capability not built yet; rounds "
            f"of edits to the program since: median {median(edits):g}, from "
            f"{min(edits)} to {max(edits)}, none in {edits.count(0)}"
        )
    lines += [
        f"  {c.name}: not in this arm, its goal had no play test with a charter before"
        for c in cases
        if not c.previous
    ]
    return lines


def _price(cases: Sequence[Case], main: Sequence[StoredTest], seats: int) -> list[str]:
    """Each run as long as the stored test, the reused ones without its planning. The
    planning and the rest have a pace each, both taken from the first stored run."""

    def pace(seconds: float, written: int) -> float:
        return seconds / written if written else 0.0

    plans = [t.planning for t in main]
    planned = pace(sum(p.seconds for p in plans), sum(p.written for p in plans))
    after = pace(
        sum(t.cost.seconds - t.planning.seconds for t in main),
        sum(t.cost.written - t.planning.written for t in main),
    )
    lines = ["PRICE, if each run is as long as the stored test was:"]
    total, runs = 0.0, 0
    for arm in Arm:
        calls = read = written = 0
        seconds = 0.0
        got = [c for c in cases if arm in c.arms]
        for c in got:
            plan = dict(c.planning)
            if arm is Arm.REUSED:
                plan = {k: 0 for k in plan}
            elif arm is Arm.LOW_EFFORT:
                plan["written"] = min(plan["written"], LOW_CHARTER_TOKENS)
            rest = {k: c.cost[k] - c.planning[k] for k in c.cost}
            calls += rest["calls"] + plan["calls"]
            read += rest["read"] + plan["read"]
            written += rest["written"] + plan["written"]
            seconds += rest["written"] * after + plan["written"] * planned
        total += seconds
        runs += len(got)
        lines.append(
            f"  {arm.value:10}{len(got):3} test{'s' * (len(got) != 1)}, {calls:,} calls, "
            f"{read:,} tokens read anew, {written:,} written: {_hours(seconds)}"
        )
    lines.append(
        f"  (low_effort: a GUESS of {LOW_CHARTER_TOKENS:,} tokens a charter, its own text "
        "and a short thought, or the stored length where that is less)"
    )
    lines[0] = lines[0].replace("PRICE", f"PRICE: {runs} play tests")
    lines.append(
        f"  one at a time, at the first stored run's {planned * 1000:.1f} s a 1,000 "
        f"tokens of planning and {after * 1000:.1f} s a 1,000 of the rest: "
        f"{_hours(total)}"
    )
    if seats > 1:
        lines.append(
            f"  {seats} at once: between {_hours(total / seats)} (each as fast as alone) "
            f"and {_hours(total)} (no gain)"
        )
    return lines


def show(store: Store) -> str:
    """The stored runs' charters, then the flow's own verdicts, each case's runs beside
    the stored outcome."""
    lines = []
    for folder in dict.fromkeys(c.agent_dir for c in store.cases()):
        lines += [
            f"STORED RUN {folder}",
            charters.about(read_charters(Path(folder))),
            "",
        ]
    lines += [
        "The flow's own verdict; whether the tester ARRIVED is for the readers (pack).",
        "",
        f"{'case':6}{'stored':20}" + "".join(f"{a.value:20}" for a in Arm),
    ]
    results: dict[Arm, list[dict]] = {arm: [] for arm in Arm}
    notes = []
    for case in store.cases():
        row = f"{case.name:6}{case.verdict:20}"
        for arm in Arm:
            if arm not in store.arms(case):
                row += f"{'not made' if arm in case.arms else 'no earlier charter':20}"
                continue
            got = store.result(Job(case, arm))
            row += f"{got['verdict'] if got else 'not run':20}"
            if got:
                results[arm].append(got)
                unread = (got["walk"] or {}).get("fault", "")
                faults = [*filter(None, [got["crash"], unread]), *got["turn_errors"]]
                notes += [f"{case.name} {arm.value}: {f[:200]}" for f in faults]
        lines.append(row)
    lines.append("")
    for arm, got in results.items():
        if not got:
            continue
        efforts = Counter(
            (e["asked"], e["served"]) for e in (r["charter_effort"] for r in got)
        )
        notes += [
            f"{arm.value}: {n} charters asked for at effort {asked}, served at {served}"
            for (asked, served), n in efforts.items()
            if asked is not None
        ]
        counts = Counter(r["verdict"] for r in got)
        said = ", ".join(f"{counts[v.value]} {v.value}" for v in Verdict)
        seconds = sum(r["cost"]["seconds"] for r in got) / len(got)
        written = sum(r["cost"]["written"] for r in got) / len(got)
        lines.append(
            f"{arm.value:9} {len(got)} runs: {said}; mean {seconds:,.0f} s and "
            f"{written:,.0f} tokens written"
        )
    if notes:
        lines += ["", "Efforts, and faults of single turns:", *notes]
    return "\n".join(lines)


# ── the command line ──────────────────────────────────────────────────


def _positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text} is not above zero")
    return value


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name: str, help: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help)

    p = command("plan", "choose the cases, write them down and price the runs")
    p.add_argument("--stored", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--size", type=_positive, default=45)
    p.add_argument("--later", type=_positive, default=12)
    p.add_argument("--seats", type=_positive, default=2)

    p = command("run", "make the runs that are not finished yet")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--endpoint", required=True, help="LLMVP's GraphQL URL")
    p.add_argument("--label", required=True, help="the model's name in the results")
    p.add_argument("--concurrency", type=_positive, default=1)

    p.add_argument(
        "--effort",
        type=int,
        help="the effort of every call, in place of its step's own",
    )
    p.add_argument(
        "--arm", type=Arm, action="append", help="an arm to run; all when not given"
    )

    p = command("show", "print the flow's verdicts beside the stored ones")
    p.add_argument("--out", type=Path, required=True)

    p = command("pack", "write the blind reading pack and its key")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)

    p = command("tally", "count the readers' answers by arm and by pair")
    p.add_argument("--key", type=Path, required=True)
    p.add_argument("--verdicts", type=Path, required=True)
    p.add_argument(
        "--tps",
        type=_positive,
        action="append",
        default=[],
        help="a writing speed, in tokens a second, to read the walk's length at",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    from dev.guidance_replay import reading

    args = _parser().parse_args(argv)
    try:
        if args.command == "plan":
            store = Store(args.out)
            runs = [read_tests(folder) for folder in args.stored]
            choice = choose(
                runs,
                known_not_arrived(),
                seed=args.seed,
                size=args.size,
                later=args.later,
            )
            store.write_choice(choice, args.seed)
            print(plan_text(choice, runs, args.seats))
        elif args.command == "run":
            store = Store(args.out)
            os.chdir(ROOT)  # the terminal server is a module of this checkout
            asyncio.run(
                run(
                    store,
                    args.label,
                    args.endpoint,
                    concurrency=args.concurrency,
                    effort=args.effort,
                    arms=args.arm or tuple(Arm),
                )
            )
        elif args.command == "show":
            print(show(Store(args.out)))
        elif args.command == "pack":
            print(reading.write_pack(Store(args.out), args.pack, args.key, args.seed))
        else:
            print(reading.tally(args.key, args.verdicts, args.tps))
    except (ReplayError, StoredError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
