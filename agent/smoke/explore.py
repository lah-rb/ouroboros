"""Run every flow of the smoke: each controller on every state of a mission and
on through the flows it calls, and each other flow by itself until nothing new
goes on in it. Nothing is drawn at random: what has been tried least is next."""

from __future__ import annotations

import asyncio
import functools
import itertools
import socket
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

from agent.actions import intake_actions
from agent.actions.registry import ActionRegistry
from agent.flow_sets import FLOW_SETS, get_flow_set
from agent.loop import _resolve_tail_call, _route_director_return
from agent.models import FlowDefinition, StepDefinition, StepInput
from agent.persistence.models import Event, MissionState
from agent.runtime import execute_flow, watched_steps
from agent.smoke import corpus  # noqa: F401 - its states join STATES
from agent.smoke.effects import Choices, Running, World, running
from agent.smoke.project import STATES, SmokeState
from agent.smoke.reach import ON_FAILED, SmokeReach
from agent.smoke.scenes import SCENES
from agent.tail_call import FlowTailCall

#: A flow run by itself is done after so many runs that reached nothing new.
_QUIET_RUNS = 12
_MOST_RUNS = 120
#: The one step of a flow that breaks.
_BROKEN = "broken"
#: How many flows a mission is followed through.
_HOPS = 8
#: The flow sets that work on a corpus, and those one code mission can run on.
_CORPUS = ("scraper_v3", "curator", "extractor")
_CODE = ("code_core", "contract_swarm", "batch_contracted", "integrated")


@contextmanager
def _no_waiting() -> Iterator[None]:
    """Sleeps give way and take no time: a pace kept for a real server."""
    sleep = asyncio.sleep
    asyncio.sleep = lambda seconds, result=None: sleep(0, result)
    try:
        yield
    finally:
        asyncio.sleep = sleep


@contextmanager
def _nothing_outside() -> Iterator[None]:
    """A connection is refused: what a run is answered comes from World."""

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise OSError("the smoke reaches no network")

    held = [(socket.socket, "connect"), (socket, "getaddrinfo")]
    real = [getattr(owner, name) for owner, name in held]
    for owner, name in held:
        setattr(owner, name, refuse)
    try:
        yield
    finally:
        for (owner, name), function in zip(held, real):
            setattr(owner, name, function)


def _of_set(state: SmokeState, flow_set: str) -> tuple[str, SmokeState]:
    """(the set's controller, the state with its mission on that set)."""

    def mission() -> MissionState:
        made = state.mission()
        made.config.flow_set = flow_set
        return made

    return get_flow_set(flow_set).entry_flow, replace(state, mission=mission)


def _breaks(flow: FlowDefinition) -> FlowDefinition:
    """The flow cut to one step that no action is there to run."""
    stop = {"action": _BROKEN, "resolver": {"type": "rule"}}
    return flow.model_copy(
        update={
            "entry": _BROKEN,
            "steps": {_BROKEN: StepDefinition.model_validate(stop)},
            "projections": {},
        }
    )


class Watch(SmokeReach):
    """A SmokeReach that also tells the effects which step is running."""

    def starts(self, flow: FlowDefinition, step: str, given: StepInput) -> None:
        now = running.get()
        running.set(now.then(flow.flow, step, flow.steps[step].turn, given))
        super().starts(flow, step, given)

    def broke(self, flow: FlowDefinition, step: str, error: Exception) -> None:
        if step != _BROKEN:
            super().broke(flow, step, error)


class Explorer:
    def __init__(self, flows: dict[str, FlowDefinition], registry: ActionRegistry):
        self.flows = flows
        self.registry = registry
        self.reach = Watch()
        self.choices = Choices()

    @contextmanager
    def watching(self) -> Iterator[None]:
        with (
            _nothing_outside(),
            _no_waiting(),
            watched_steps(self.reach),
            self.reach.counting(self.registry),
        ):
            yield

    async def run(
        self,
        entry: str,
        inputs: dict[str, Any],
        state: SmokeState,
        faults: int = 0,
        hops: int = 1,
        only_in: str = "",
        script: dict[str, str] | None = None,
    ) -> None:
        """One run from ``entry``, through at most ``hops`` tail calls."""
        intake_actions._DISCOVER_CLAIMS.clear()
        intake_actions._CATALOG_CLAIMS.clear()
        self.choices.begin(faults, only_in, script)
        running.set(Running())
        with tempfile.TemporaryDirectory(prefix="smoke-") as root:
            world = World(
                self.choices, state.mission(), state.files, Path(root), state.window
            )
            world._state["events"] = list(state.events)
            if "working_directory" in inputs:
                inputs = {**inputs, "working_directory": root}
            await self._follow(entry, inputs, world, hops)

    async def _follow(
        self, entry: str, inputs: dict[str, Any], world: World, hops: int
    ) -> None:
        for _ in range(hops):
            flow = self.flows[entry]
            try:
                ended = await execute_flow(
                    flow_def=flow,
                    inputs=inputs,
                    action_registry=self.registry,
                    max_steps=flow.max_steps,
                    effects=world,
                    flow_registry=self.flows,
                )
            except Exception:  # noqa: BLE001 - Watch.broke was told of it
                return
            after = _resolve_tail_call(ended, flow, inputs, self.flows)
            if not isinstance(after, FlowTailCall):
                return
            after = await _route_director_return(after, world)
            entry, inputs = after.target_flow, after.inputs

    def states_of(self, name: str) -> list[SmokeState]:
        """The states a flow is run on by itself."""
        if name in self.corpus_flows:
            kind = [s for s in STATES if s.startswith("corpus")]
        elif self.flows[name].role == "build":
            kind = [s for s in STATES if s.startswith("designed")]
        elif name.startswith("ops"):
            kind = [s for s in STATES if s.startswith("chore")]
        else:
            # A controller gets the missions of its own set, any other flow
            # those of a code mission.
            sets = {s.entry_flow: key for key, s in FLOW_SETS.items()}
            own = sets.get(name, "code_core")
            held = {
                s: mission.config.flow_set
                for s, state in STATES.items()
                if (mission := state.mission()) is not None
            }
            if own in _CODE or own not in held.values():
                kind = [s for s in held if held[s] == "code_core"]
            else:
                kind = [s for s in held if held[s] == own]
            if own in _CODE[1:]:
                return [_of_set(STATES[s], own)[1] for s in kind]
        if any(
            step.action == "load_mission_state"
            for step in self.flows[name].steps.values()
        ):
            kind.insert(0, "no_mission")  # the flow looks for one itself
        return [STATES[s] for s in kind]

    @functools.cached_property
    def corpus_flows(self) -> set[str]:
        """The flows that work on a corpus: the drains, which the lanes run, and
        what their missions' controllers lead to."""
        found = {name for name in self.flows if name.endswith("_drain")}
        todo = [get_flow_set(s).entry_flow for s in _CORPUS] + sorted(found)
        while todo:
            name = todo.pop()
            found.add(name)
            for step in self.flows[name].steps.values():
                tail = (step.tail_call or {}).get("flow")
                todo += [
                    f
                    for f in (step.flow, tail)
                    if isinstance(f, str) and f in self.flows and f not in found
                ]
        return found

    async def alone(self, calls_of: Callable[[str], list[dict]]) -> None:
        """Every flow that is no mission's controller, by itself: one thing more
        going wrong in it each time, until that reaches nothing new."""
        controllers = {s.entry_flow for s in FLOW_SETS.values()} - {"chat_control"}
        for name in sorted(self.flows.keys() - controllers):
            calls = calls_of(name)
            runs = itertools.cycle(itertools.product(self.states_of(name), calls))
            quiet, enough = 0, max(_QUIET_RUNS, 2 * len(calls))
            for n, (state, given) in enumerate(itertools.islice(runs, _MOST_RUNS)):
                known = self.reach.size() + len(self.choices.tried)
                # By turns a fault of its own, and one of a flow it runs.
                only_in = "" if n % 3 == 2 else name
                await self.run(name, given, state, faults=1, only_in=only_in)
                grown = self.reach.size() + len(self.choices.tried) > known
                quiet = 0 if grown else quiet + 1
                if quiet == enough:
                    break

    async def everything(self, calls_of: Callable[[str], list[dict]]) -> None:
        """All of it; ``calls_of``: the inputs of each way a flow is called."""
        with self.watching():
            await self.told()
            await self.scenes(calls_of)
            await self.alone(calls_of)
            for faults in (0, 3):
                await self.missions(faults)
            await self.breaking(calls_of)

    async def breaking(self, calls_of: Callable[[str], list[dict]]) -> None:
        """Each step that runs a flow, where that flow breaks: what comes after
        has to go on without it."""
        whole = self.flows
        for name, flow in whole.items():
            for step, definition in flow.steps.items():
                if definition.action != "flow":
                    continue
                child = whole[definition.flow]
                self.flows = {**whole, child.flow: _breaks(child)}
                runs = itertools.product(self.states_of(name), calls_of(name))
                for state, given in itertools.islice(runs, _MOST_RUNS):
                    if self.reach.ways[name, step, ON_FAILED]:
                        break
                    await self.run(name, given, state)
        self.flows = whole

    async def scenes(self, calls_of: Callable[[str], list[dict]]) -> None:
        """What is reached only where one call goes one way."""
        whole = self.flows
        for scene in SCENES:
            self.flows = whole | {f: _breaks(whole[f]) for f in scene.breaks}
            inputs = {**calls_of(scene.flow)[0], **scene.inputs}
            states = [(scene.flow, STATES[scene.state])]
            if scene.flow == get_flow_set("code_core").entry_flow:
                states = [_of_set(states[0][1], chosen) for chosen in _CODE]
            for entry, state in states:
                script = {
                    call.replace(f"{scene.flow}.", f"{entry}."): way
                    for call, way in scene.script.items()
                }
                await self.run(entry, inputs, state, hops=scene.hops, script=script)
        self.flows = whole

    async def told(self) -> None:
        """Every controller, on a mission that has ended or is told something."""
        first = {}
        for made in STATES.values():
            if (mission := made.mission()) is not None:
                if mission.goals or mission.config.flow_set not in first:
                    first[mission.config.flow_set] = made
        for flow_set in sorted({*first, *_CODE}):
            base = first.get(flow_set) or first["code_core"]
            for status, event in (
                *((s, None) for s in ("paused", "completed", "aborted")),
                *(("active", e) for e in ("user_message", "pause", "abort")),
            ):

                def mission(base=base, status=status, flow_set=flow_set):
                    made = base.mission()
                    made.status, made.config.flow_set = status, flow_set
                    return made

                events = (Event(type=event),) if event else ()
                state = SmokeState(base.name, mission, base.files, base.window, events)
                entry = get_flow_set(flow_set).entry_flow
                if "message" not in self.flows[entry].input.required:  # not a chat
                    await self.run(entry, {"mission_id": "smoke"}, state)

    async def missions(self, faults: int) -> None:
        """Every state, from its controller."""
        for name, state in STATES.items():
            if name == "no_mission":
                continue
            flow_set = state.mission().config.flow_set
            for chosen in _CODE if flow_set == "code_core" else (flow_set,):
                entry, on_set = _of_set(state, chosen)
                await self.run(entry, {"mission_id": "smoke"}, on_set, faults, _HOPS)
