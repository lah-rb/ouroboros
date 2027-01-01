"""dev/guidance_replay: stored play tests run again with and without their guidance.

The stored run is made here, by production's own flow, on a small made-up program (a
watering book for a greenhouse) with a canned server and a canned terminal. No endpoint
and no terminal is started."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from pathlib import Path

import httpx
import pytest

from agent.effects.inference import InferenceEffect
from agent.effects.local import LocalEffects
from agent.effects.protocol import InferenceResult
from agent.effects.teardown import drain_effects
from agent.persistence.manager import PersistenceManager
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from agent.runtime import init_renderers
from agent.trace import CycleEnd, get_step_context, step_context
from dev.guidance_replay import charters, reading, replay, routes, served, walk
from dev.guidance_replay.replay import Arm, ReplayError, Store
from dev.guidance_replay.stored import (
    State,
    StoredError,
    Verdict,
    read_tests,
    restore,
    verdict_of,
)

pytestmark = pytest.mark.usefixtures("real_schema_registry")

GUIDANCE = "Type water basil, then type report."
TURNS = [
    {"choice": "shell_command", "command": "python book.py"},
    {"choice": "send_input", "text": "water basil\n"},
    {"choice": "send_input", "text": "report\n"},
    {"choice": "close", "reason": "seen"},
    {"choice": "close", "reason": "seen"},
]


def which_code() -> str:
    """The code the runs are said to be made on: these tests may run from an export."""
    return "the code under test"


class Server:
    """The model: a charter, the tester's turns, a verdict."""

    def __init__(
        self,
        *,
        up: bool = True,
        met: bool = True,
        charter: str = "Start the book and try it.",
    ):
        self.up, self.met, self.charter = up, met, charter
        self.levels = {10: 20, 50: 50}
        self.calls: list[tuple] = []
        self.last_point = self.charter_point = None
        self.turns: dict[str, int] = {}
        self.prompts: list[str] = []

    def _said(self, text: str) -> InferenceResult:
        return InferenceResult(
            text=text,
            tokens_generated=10,
            generated_tokens=10,
            reasoning_tokens=4,
            fresh_prefill_tokens=100,
            finished=True,
            request_id="r",
            session_turn_id=1,
            end_reason="stop",
        )

    def _verdict(self) -> str:
        said = {"goal_met": self.met, "headline": "it was tried", "summary": "s"}
        return json.dumps(said)

    def _asked(self, prompt: str, settings: dict | None) -> None:
        step = get_step_context() or {"flow": "", "step": ""}
        self.last_point = self.levels.get((settings or {}).get("effort"))
        if step["step"] == "plan_interaction" and step["flow"] == "interact":
            self.charter_point = self.last_point
        self.calls.append((step["flow"], step["step"], prompt, dict(settings or {})))

    async def run_inference(self, prompt, config_overrides=None, **__):
        if prompt == "Say yes.":
            self._asked(prompt, config_overrides)
            said = self._said("yes")
            said.prompt_tokens = 100 + (self.last_point or 0)
            return said
        self._asked(prompt, config_overrides)
        self.prompts.append(prompt)
        if "---TEST OBJECTIVE---" in prompt:
            return self._said(self.charter)
        return self._said(self._verdict() if "goal_met" in prompt else "none")

    async def start_session(self, *_, **__):
        name = f"s{len(self.turns)}"
        self.turns[name] = 0
        return name

    async def session_turn(self, session_id, prompt, config_overrides=None, **__):
        self._asked(prompt, config_overrides)
        number = self.turns[session_id]
        self.turns[session_id] += 1
        if number >= len(TURNS):
            return self._said(self._verdict())
        return self._said(json.dumps(TURNS[number]))

    async def end_session(self, *_, **__):
        return True

    async def cache_health(self):
        return {"nCtxSeq": 100_000} if self.up else {}

    async def pool_health(self):
        return {}

    async def token_count(self, texts, model=""):
        return [len(t) // 4 for t in texts]

    async def fetch_thinking(self, request_id=""):
        return ""

    async def close(self):
        pass


class Client:
    """One effects' own client of a server that several share."""

    def __init__(self, server: Server):
        self.server = server
        self.last_point = self.charter_point = None

    def __getattr__(self, name):
        return getattr(self.server, name)

    async def run_inference(self, *args, **kw):
        result = await self.server.run_inference(*args, **kw)
        self.last_point = self.server.last_point
        self.charter_point = self.server.charter_point or self.charter_point
        self.server.charter_point = None
        return result


class Effects(LocalEffects):
    """LocalEffects with a canned terminal that says where it was started."""

    terminal_up = True

    async def mcp_connect(self, server_name, server_command=None):
        if not self.terminal_up:
            raise RuntimeError("no such server")
        return "t1"

    async def mcp_call_tool(self, connection_id, tool_name, arguments=None, timeout=60):
        if tool_name == "create_session":
            self.started_in = arguments["working_directory"]
            return {"session_id": "pty1"}
        typed = str((arguments or {}).get("text", "")).strip()
        return {
            "output": f"{self.started_in}> {typed}: written down",
            "status": "prompt_detected",
            "interactive_child": True,
        }

    async def mcp_disconnect_all(self):
        pass


def making(server: Server, made: list | None = None, **attributes):
    """A MakeEffects over ``server``."""

    def make(
        workspace: Path, endpoint: str, history: str, charter: str | None = None
    ) -> Effects:
        effects = Effects(
            str(workspace),
            llmvp_endpoint=endpoint,
            history_mode=history,
            history_snapshot=False,
            inference_factory=replay.answering(lambda **_: Client(server), charter),
        )
        for name, value in attributes.items():
            setattr(effects, name, value)
        if made is not None:
            made.append(effects)
        return effects

    return make


def goal(number: int, **fields) -> GoalRecord:
    return GoalRecord(
        id=f"g{number}",
        description=f"The report names plant {number} once it is watered",
        type="functional",
        interaction_mode="exploratory",
        test_guidance=GUIDANCE,
        **fields,
    )


def store_run(
    root: Path, goals: list[GoalRecord], tests: list[tuple[str, str]], run_met=True
) -> Path:
    """A workspace whose history holds ``tests``, (goal id, what came before) each."""
    root.mkdir(parents=True)
    (root / "book.py").write_text("print('as it was then')\n")
    (root / "notes.md").write_text(f"Run it in {root}\n")
    files = PersistenceManager(str(root))
    files.init_agent_dir()
    mission = MissionState(
        objective="A watering book",
        status="active",
        goals=goals,
        config=MissionConfig(working_directory=str(root)),
    )
    files.save_mission(mission)
    (root / ".agent" / "env.json").write_text('{"interactive_prompt": "> "}')

    async def live() -> None:
        effects = Effects(
            str(root),
            history_mode="full",
            inference_factory=lambda **_: Server(
                met=run_met, charter=f"Try it.\nStart the book in {root}."
            ),
        )
        effects.history_open(mission.id)
        for cycle, (goal_id, after) in enumerate(tests):
            saved = await effects.load_mission()
            saved.notes = []
            saved.pending_directive = f"cycle {cycle}"
            await effects.save_mission(saved)
            where = {"flow": "mission_control", "step": "functional_sweep_next"}
            await effects.history_checkpoint("step_end", "", {**where, "cycle": cycle})
            left = await _dispatch_in_cycle(effects, goal_id, after, cycle)
            event = CycleEnd(
                mission_id=mission.id,
                cycle=cycle,
                flow="interact",
                outcome="tail_call",
                cycle_duration_ms=30_000.0,
            )
            await effects.emit_trace(event)
            saved = await effects.load_mission()
            of = next(g for g in saved.goals if g.id == goal_id)
            of.reports.append(DirectiveReport(**left["report"]))
            await effects.save_mission(saved)
            (root / "book.py").write_text(f"print('edited after test {cycle}')\n")
            where = {"flow": "file_ops", "step": "write", "cycle": 50 + cycle}
            await effects.history_checkpoint("step_end", "", where)
        # What came after the tests must not be restored.
        (root / "book.py").write_text("print('changed since')\n")
        await effects.history_checkpoint("step_end", "", {"cycle": 99})
        await drain_effects(effects)

    asyncio.run(live())
    return root / ".agent"


async def _dispatch_in_cycle(effects, goal_id, after, cycle):
    """replay.dispatch, its inputs saying which cycle of the run this is."""
    original = replay.execute_flow

    async def in_cycle(*, inputs, **kw):
        return await original(inputs={**inputs, "_trace_cycle": cycle}, **kw)

    replay.execute_flow = in_cycle
    try:
        return await replay.dispatch(effects, goal_id, after)
    finally:
        replay.execute_flow = original


@pytest.fixture(autouse=True)
def renderers():
    init_renderers()


@pytest.fixture
def stored(tmp_path) -> Path:
    """Two goals: the first tested twice with one guidance, the second once."""
    veto = "deterministic-check veto (the session's behaviour PASSED)"
    return store_run(
        tmp_path / "greenhouse",
        [goal(1), goal(2, origin="quality_gate")],
        [("g1", "fix"), ("g1", veto), ("g2", "fix")],
    )


@pytest.fixture
def planned(tmp_path, stored) -> Store:
    store = Store(tmp_path / "out")
    runs = [read_tests(stored)]
    store.write_choice(replay.choose(runs, set(), seed=1, size=10, later=1), seed=1)
    return store


def go(store: Store, server: Server | None = None, made=None, **attributes) -> None:
    make = making(server or Server(), made, **attributes)
    asyncio.run(
        replay.run(
            store, "some-model", "http://x/graphql", make_effects=make, code=which_code
        )
    )


# ── what is stored ────────────────────────────────────────────────────


def test_the_guided_tests_are_read_with_their_use_verdict_and_cost(stored):
    tests = read_tests(stored)
    assert [(t.cycle, t.goal_id, t.use) for t in tests] == [
        (0, "g1", 1),
        (1, "g1", 2),
        (2, "g2", 1),
    ]
    assert {t.guidance for t in tests} == {GUIDANCE}
    assert {t.verdict for t in tests} == {Verdict.PASSED}
    assert tests[0].cost.seconds == 30
    assert tests[0].cost.written == 10 * tests[0].cost.calls > 0


def test_the_state_is_the_one_before_the_test_and_builds_its_directive(stored):
    for test in read_tests(stored):
        state = State(test)
        state.check()
        assert state.mission.pending_directive == f"cycle {test.cycle}"
    assert State(read_tests(stored)[1]).after.startswith("deterministic-check veto")


def test_a_state_that_builds_another_directive_is_refused(stored):
    state = State(read_tests(stored)[0])
    state.goal.test_guidance = "Something else."
    with pytest.raises(StoredError, match="another directive"):
        state.check()


@pytest.mark.parametrize(
    "report, verdict",
    [
        (None, Verdict.LOST),
        ({"status": "success"}, Verdict.PASSED),
        ({"status": "failed"}, Verdict.FAILED),
        ({"status": "failed", "acceptance_vetoed": True}, Verdict.REFUSED),
        ({"status": "failed", "verdict_lost": True}, Verdict.LOST),
    ],
)
def test_a_report_is_one_verdict(report, verdict):
    assert verdict_of(report) is verdict


# ── restoring ─────────────────────────────────────────────────────────


def test_a_restored_workspace_is_as_it_was_and_names_only_itself(stored, tmp_path):
    state = State(read_tests(stored)[0])
    restore(state, tmp_path / "w", endpoint="http://x", guided=True)
    assert (tmp_path / "w/book.py").read_text() == "print('as it was then')\n"
    for path in (tmp_path / "w").rglob("*"):
        if path.is_file():
            assert str(stored.parent) not in path.read_text()
    mission = PersistenceManager(str(tmp_path / "w")).load_mission()
    assert mission.config.working_directory == str(tmp_path / "w")
    assert mission.config.llmvp_endpoint == "http://x"


def test_the_arms_differ_in_the_goals_guidance_and_in_nothing_else(stored, tmp_path):
    state = State(read_tests(stored)[0])
    trees = []
    for guided in (True, False):
        target = tmp_path / str(guided)
        restore(state, target, endpoint="http://x", guided=guided)
        files = {
            str(p.relative_to(target)): p.read_text().replace(str(target), "W")
            for p in target.rglob("*")
            if p.is_file()
        }
        trees.append(files)
    missions = [json.loads(files.pop(".agent/mission.json")) for files in trees]
    assert trees[0] == trees[1]
    assert missions[0]["goals"][0].pop("test_guidance") == GUIDANCE
    assert missions[1]["goals"][0].pop("test_guidance") == ""
    assert missions[0] == missions[1]


def test_nothing_is_written_into_the_stored_run(stored, planned):
    def seen():
        return {
            p: (p.stat().st_mtime_ns, p.stat().st_size)
            for p in stored.parent.rglob("*")
        }

    before = seen()
    go(planned)
    assert seen() == before


# ── the cases ─────────────────────────────────────────────────────────


def test_every_miss_is_a_case_and_the_rest_are_one_a_goal(stored):
    runs = [read_tests(stored)]
    missed = {runs[0][0].key}
    choice = replay.choose(runs, missed, seed=1, size=10, later=1)
    assert [(c.cycle, c.known_not_arrived) for c in choice.cases] == [
        (0, True),
        (2, False),
    ]
    assert list(choice.left_out.values()) == ["its goal has a case already"]


def test_later_uses_are_drawn_before_first_ones(stored):
    runs = [read_tests(stored)]
    choice = replay.choose(runs, set(), seed=1, size=2, later=1)
    assert [(c.goal_id, c.use) for c in choice.cases] == [("g1", 2), ("g2", 1)]


def test_another_run_gives_only_its_misses(stored, tmp_path):
    other = store_run(tmp_path / "other", [goal(7), goal(8)], [("g7", "fix"), ("g8", "fix")])  # fmt: skip
    runs = [read_tests(stored), read_tests(other)]
    choice = replay.choose(runs, {runs[1][0].key}, seed=1, size=10, later=1)
    assert [c.goal_id for c in choice.cases if c.agent_dir == str(other)] == ["g7"]
    assert "its run gives only the tests that did not arrive" in (
        choice.left_out.values()
    )


def test_the_choice_is_the_same_each_time(stored, planned):
    before = (planned.root / "cases.json").read_text()
    again = replay.choose([read_tests(stored)], set(), seed=1, size=10, later=1)
    planned.write_choice(again, seed=1)
    assert (planned.root / "cases.json").read_text() == before


def test_the_plan_prices_two_runs_a_case(stored, planned):
    runs = [read_tests(stored)]
    choice = replay.choose(runs, set(), seed=1, size=10, later=1)
    text = replay.plan_text(choice, runs, 2)
    assert "PRICE: 7 play tests" in text
    assert re.search(r"low_effort\s*2 tests", text)
    assert "GUESS" in text
    assert re.search(r"reused\s+1 test", text)
    assert "1 of the 2 cases have an earlier charter" in text
    assert "2 cases of 2 goals" in text
    assert "its goal has a case already" in text


# ── running ───────────────────────────────────────────────────────────


def test_both_arms_are_run_by_production_and_only_one_sees_the_guidance(planned):
    server = Server()
    made: list[Effects] = []
    go(planned, server, made)
    for job in planned.jobs():
        got = planned.result(job)
        assert got["verdict"] == "passed"
        assert (GUIDANCE in got["directive"]) is (job.arm is Arm.GUIDED)
        assert got["typed"][0] == "python book.py"
        assert "written down" in got["transcript"]
        if job.arm is not Arm.REUSED:
            assert got["charter"] == "Start the book and try it."
        assert got["cost"]["written"] > 0
    asked = [p for p in server.prompts if "---TEST OBJECTIVE---" in p]
    assert [GUIDANCE in p for p in asked].count(True) == 2
    assert len(asked) == 6
    started = [e.started_in for e in made if hasattr(e, "started_in")]
    assert len(set(started)) == 7
    assert not re.search("guided|reused|effort", " ".join(started))


def test_the_return_to_the_controller_is_not_followed(planned):
    go(planned)
    for job in planned.jobs():
        saved = PersistenceManager(str(planned.workspace(job))).load_mission()
        goal = next(g for g in saved.goals if g.id == job.case.goal_id)
        assert goal.status == "incomplete"


def test_a_finished_run_is_not_made_again(planned):
    go(planned)
    server = Server()
    go(planned, server)
    assert server.prompts == []


def test_a_dead_endpoint_stops_the_run_before_it_starts(planned):
    with pytest.raises(ReplayError, match="endpoint"):
        go(planned, Server(up=False))


def test_a_dead_terminal_stops_the_run_before_it_starts(planned):
    with pytest.raises(ReplayError, match="terminal"):
        go(planned, terminal_up=False)


def test_a_server_that_dies_under_a_run_leaves_no_result(planned):
    class Dying(Server):
        async def start_session(self, *a, **kw):
            self.up = False
            return await super().start_session()

        def _verdict(self):
            return ""

        async def session_turn(self, *a, **kw):
            return InferenceResult(text="", tokens_generated=0, finished=False, error="down")  # fmt: skip

    with pytest.raises(ReplayError):
        go(planned, Dying())
    assert not any(planned.result(job) for job in planned.jobs())


def test_a_directory_takes_one_model(planned):
    go(planned)
    make = making(Server())
    with pytest.raises(ReplayError, match="is a run of"):
        asyncio.run(
            replay.run(
                planned, "another", "http://x", make_effects=make, code=which_code
            )
        )


def test_the_directory_lies_outside_the_repository():
    with pytest.raises(ReplayError, match="outside"):
        Store(replay.ROOT / "dev" / "out")


def test_show_sets_the_arms_beside_the_stored_verdict(planned):
    go(planned, Server(met=False))
    text = replay.show(planned)
    assert re.search(r"c01\s+passed\s+failed\s+failed\s+failed", text)
    assert re.search(r"c02\s+passed\s+failed\s+failed\s+no earlier charter", text)
    assert "guided    2 runs: 0 passed" in text


# ── reading ───────────────────────────────────────────────────────────


@pytest.fixture
def packed(planned, tmp_path):
    go(planned)
    reading.write_pack(planned, tmp_path / "pack", tmp_path / "key.json", seed=3)
    return tmp_path / "pack", tmp_path / "key.json"


def test_the_pack_names_no_arm_and_splits_each_pair(packed, planned):
    pack, key = packed
    for path in pack.rglob("*.md"):
        text = path.read_text()
        assert not re.search("guided|reused|effort|GUIDANCE", text)
        assert str(planned.root) not in text
    entries = json.loads(key.read_text())["items"]
    assert len(entries) == 7
    for part in ("part1", "part2", "part3", "part4"):
        cases = [e["case"] for e in entries if f"/{part}/" in e["item"]]
        assert "c01" in cases and len(cases) == len(set(cases))


def answer(pack: Path, key: Path, reached) -> Path:
    for entry in json.loads(key.read_text())["items"]:
        said = reached(entry)
        data = {
            "id": entry["id"],
            "reached": said,
            "line": "/project> water basil: written down",
            "arrived_at": 1 if said == "yes" else None,
            "why": "" if said == "yes" else "strayed",
        }
        (pack / "verdicts" / f"{entry['id']}.json").write_text(json.dumps(data))
    return pack / "verdicts"


def test_the_tally_counts_by_arm_and_by_pair(packed):
    pack, key = packed
    verdicts = answer(
        pack, key, lambda e: "yes" if e["arm"] == "guided" or e["case"] == "c01" else "no"  # fmt: skip
    )
    text = reading.tally(key, verdicts)
    every = text.split("\n\nTHE OTHER CASES")[0]
    row = r"arrived \(higher is better\)\s+2 of 2 .*\s1 of 2 .*\s1 of 1"
    assert re.search(row, every)
    assert re.search(r"guided against unguided +1 +1 +0 +0 +2 +1.000", every)
    assert re.search(r"reused against unguided +1 +0 +0 +0 +1 +1.000", every)
    assert re.search(r"reused against guided +1 +0 +0 +0 +1 +1.000", every)
    assert re.search(r"low_effort against unguided +1 +0 +0 +1 +2 +1.000", every)
    assert re.search(r"PASSED.*\n(.*\n){3}low_effort against unguided +2 +0", every)
    assert re.search(r"strayed \(lower is better\)\s+0 of 2 .*\s1 of 2", every)
    with_route = text.split("WRITTEN WITH GUIDANCE")[1].split("\n\nWHAT")[0]
    assert re.search(r"arrived \(higher is better\)\s+1 of 1", with_route)
    assert "WRITTEN WITHOUT" not in text
    assert "quote a line" not in text


def test_an_answer_that_is_missing_or_no_answer_is_refused(packed):
    pack, key = packed
    verdicts = answer(pack, key, lambda e: "yes")
    (verdicts / "q001.json").write_text('{"id": "q001", "reached": "maybe"}')
    with pytest.raises(ReplayError, match="maybe"):
        reading.tally(key, verdicts)
    (verdicts / "q001.json").unlink()
    with pytest.raises(ReplayError, match="missing"):
        reading.tally(key, verdicts)


def test_a_line_the_item_does_not_have_is_named(packed):
    pack, key = packed
    verdicts = answer(pack, key, lambda e: "yes")
    said = {"id": "q001", "reached": "yes", "line": "never printed", "arrived_at": 1}
    (verdicts / "q001.json").write_text(json.dumps(said))
    assert "q001" in reading.tally(key, verdicts).splitlines()[-1]


@pytest.mark.parametrize("where", [None, 3, "1", True])
def test_an_arrival_names_a_turn_of_the_session(packed, where):
    pack, key = packed
    verdicts = answer(pack, key, lambda e: "yes")
    said = {"id": "q001", "reached": "yes", "line": "x", "arrived_at": where}
    (verdicts / "q001.json").write_text(json.dumps(said))
    with pytest.raises(ReplayError, match="arrived_at"):
        reading.tally(key, verdicts)


# ── what the walk costs ───────────────────────────────────────────────


def test_a_run_keeps_each_turns_clock_tokens_and_typing(planned):
    go(planned)
    for job in planned.jobs():
        got = planned.result(job)["walk"]
        turns = got["turns"]
        assert [(t["turn"], t["action"], t["typed"]) for t in turns] == [
            (0, "shell_command", "python book.py"),
            (1, "send_input", "water basil"),
            (2, "send_input", "report"),
        ]
        assert {(t["written"], t["reasoning"]) for t in turns} == {(10, 4)}
        clock = [at for t in turns for at in (t["started"], t["ended"])]
        assert clock == sorted(clock)
        assert got["planning"]["written"] == (0 if job.arm is Arm.REUSED else 10)
        assert got["closing"]["written"] == 20  # the close, and the close confirmed
        assert got["judging"]["written"] >= 10
        whole = planned.result(job)["cost"]["written"]
        phases = ("planning", "closing", "judging")
        assert whole == 30 + sum(got[p]["written"] for p in phases)


def event(at: int, kind: str, flow: str, step: str, **more) -> dict:
    stamp = {"run_id": "r", "seq": at, "ts_ms": at}
    return {"event_type": kind, "flow": flow, "step": step, "_history": stamp, **more}


def one_turn(at: int, tokens: int, *, decision="plan_interaction", sent=True):
    """The events of one tester turn: 10 ms of writing and 5 ms of the terminal."""
    flow, plan, act = "run_session", "plan_interaction", "execute_interaction"
    return [
        event(at, "step_start", flow, plan),
        event(at + 10, "inference_call", flow, plan, generated_tokens=tokens),
        event(at + 11, "step_start", flow, act),
        *([event(at + 12, "mcp_tool_call", flow, act)] if sent else []),
        event(at + 15, "step_end", flow, act, resolver_decision=decision),
    ]


def typed(*lines: str) -> list[dict]:
    return [
        {"action": "send_input", "input": line, "status": "settled"} for line in lines
    ]


def test_a_refused_close_is_part_of_the_next_turn():
    events = [
        event(0, "inference_call", "interact", "plan_interaction", generated_tokens=7),
        *one_turn(100, 5),
        event(200, "step_start", "run_session", "plan_interaction"),
        event(
            210, "inference_call", "run_session", "plan_interaction", generated_tokens=3
        ),
        *one_turn(300, 5),
    ]
    got = walk.read_walk(events, typed("a", "b"))
    assert [(t["started"], t["ended"], t["written"]) for t in got["turns"]] == [
        (100, 115, 5),
        (200, 315, 8),
    ]
    assert got["planning"]["seconds"] == 0.1


def test_a_turn_the_session_did_not_book_is_part_of_the_closing():
    stuck = one_turn(200, 9, decision="close_session", sent=False)
    got = walk.read_walk([*one_turn(100, 5), *stuck], typed("a"))
    assert len(got["turns"]) == 1
    assert got["closing"]["written"] == 9


def test_records_that_do_not_fit_the_session_are_refused():
    with pytest.raises(walk.WalkError, match="2 turns"):
        walk.read_walk(one_turn(100, 5), typed("a", "b"))


def test_a_session_without_a_turn_has_only_planning():
    events = [
        event(0, "inference_call", "interact", "plan_interaction", generated_tokens=7)
    ]
    got = walk.read_walk(events, [])
    assert got["turns"] == [] and got["planning"]["written"] == 7


def test_commands_are_the_lines_typed_into_the_program():
    turns = [
        {"action": "shell_command", "typed": "python book.py"},
        {"action": "send_input", "typed": "water basil\nreport"},
        {"action": "send_input", "typed": ""},
    ]
    assert walk.commands(turns) == 3


def test_a_route_is_known_by_its_stored_test(tmp_path):
    file = tmp_path / "routes.json"
    file.write_text('{"routes": [["r", 4, 9, "loops"]]}')
    assert routes.read(file) == {("r", 4): routes.Route(9, routes.Kind.LOOPS)}


def test_every_known_miss_has_its_route_read():
    assert replay.known_not_arrived() <= set(routes.read())


def test_the_tally_prices_the_walk_by_arm_and_by_pair(packed):
    pack, key = packed
    entries = json.loads(key.read_text())
    for e in entries["items"]:
        slow = {"guided": 1, "unguided": 3, "reused": 2, "low_effort": 4}[e["arm"]]
        for turn in e["walk"]["turns"]:
            turn["written"] = 100 * slow
        e["walk"]["planning"]["written"] = {1: 5000, 2: 0, 3: 1600, 4: 300}[slow]
        e["route"] = {"commands": 2, "kind": "complete"}
    key.write_text(json.dumps(entries))
    text = reading.tally(key, answer(pack, key, lambda e: "yes"), tps=[100, 2])
    cells = [r"200 \(n 2\)", r"600 \(n 2\)", r"400 \(n 1\)", r"800 \(n 2\)"]
    gaps = [
        r"-400 \(n 2, less in 2\)",
        r"-200 \(n 1, less in 1\)",
        r"\+200 \(n 1, less in 0\)",
        r"\+200 \(n 2, less in 0\)",
    ]
    assert re.search(r"\s+".join(["tokens written", *cells, *gaps]), text)
    planned = ["tokens written", r"5,000 \(n 2\)", r"1,600 \(n 2\)", r"0 \(n 1\)"]
    assert re.search(r"to plan.*\n  " + r"\s+".join(planned), text)
    assert re.search(r"to plan.*\n.*300 \(n 2\).*-1,300 \(n 2, less in 2\)", text)
    assert "lower is better" in text
    minutes = "1.7 min guided, 5.0 min unguided, 3.3 min reused, 6.7 min low_effort"
    assert f"at 2 tokens a second: {minutes}" in text
    assert re.search(r"complete\s+2\s+2 \(n 2\)\s+2 \(n 2\)\s+2 \(n 1\)", text)


def test_sessions_that_did_not_arrive_are_priced_apart(packed):
    pack, key = packed
    verdicts = answer(pack, key, lambda e: "yes" if e["arm"] == "guided" else "no")
    text = reading.tally(key, verdicts)
    missed = text.split("DID NOT ARRIVE, the whole session")[1]
    assert re.search(r"turns\s+none\s+3 \(n 2\)\s+3 \(n 1\)", missed)


# ── the charter of the test before ────────────────────────────────────


def test_a_test_knows_the_charter_its_goal_had_before(stored):
    first, second, other = read_tests(stored)
    assert first.previous is None and other.previous is None
    assert second.previous.cycle == 0
    assert second.previous.guided and not second.previous.explored
    assert second.edits_since == 1
    assert second.previous.text == f"Try it.\nStart the book in {stored.parent}."
    assert (second.previous.written, second.previous.reasoning) == (10, 4)
    assert second.planning.written == 10


def test_the_reused_arm_takes_the_earlier_charter_and_asks_for_none(planned):
    jobs = [job for job in planned.jobs() if job.arm is Arm.REUSED]
    assert [job.case.goal_id for job in jobs] == ["g1"]
    server = Server()
    go(planned, server)
    got = planned.result(jobs[0])
    assert got["charter"] == f"Try it.\nStart the book in {got['workspace']}."
    spent = {k: v for k, v in got["walk"]["planning"].items() if k != "seconds"}
    assert spent == {"calls": 0, "written": 0, "reasoning": 0}
    assert GUIDANCE not in got["directive"]
    assert got["charter_effort"] == {"asked": None, "served": None}
    # Two cases, each asked for a charter in the three arms that write one.
    assert sum("---TEST OBJECTIVE---" in p for p in server.prompts) == 6


@pytest.mark.parametrize(
    "flow, step, said",
    [
        ("interact", "plan_interaction", "the old one"),
        ("run_session", "plan_interaction", "the new one"),
        ("interact", "evaluate_outcome", "the new one"),
        ("interact", "derive_acceptance", "the new one"),
    ],
)
def test_only_the_charter_step_is_answered(flow, step, said):
    async def ask() -> str:
        server = Server(charter="the new one")
        client = replay.answering(lambda **_: server, "the old one")()
        with step_context("m", 0, flow, step):
            return (await client.run_inference("---TEST OBJECTIVE---")).text

    assert asyncio.run(ask()) == said


def test_the_cases_are_settled_once_a_run_has_begun(stored, planned):
    choice = replay.choose([read_tests(stored)], set(), seed=2, size=1, later=1)
    planned.write_choice(choice, seed=2)
    go(planned)
    with pytest.raises(ReplayError, match="other cases"):
        planned.write_choice(choice, seed=3)


# ── the charters of the stored run ────────────────────────────────────


def test_show_tells_of_the_stored_charters_before_anything_has_run(planned):
    text = replay.show(planned)
    assert re.search(r"10 tokens: 4 of reasoning and 6 of the charter", text)
    assert "effort 50" in text
    assert re.search(r"lines: +median 100 %", text)


def test_the_likeness_is_the_share_of_the_new_charter_the_old_one_had():
    old, new = "Water the basil.\n\nRead the report.", "Read  the report.\nStop."
    assert charters.shared_lines(old, new) == 0.5
    assert charters.shared_lines(new, new) == 1.0
    assert charters.shared_phrases("a b c d e f", "a b c d e x") == 0.5


# ── the effort of the charter step ────────────────────────────────────


def test_the_low_effort_arm_differs_in_the_charter_calls_effort_alone(planned):
    """Byte for byte the same prompts and the same settings, but for that one."""
    asked = {}
    for arm in (Arm.UNGUIDED, Arm.LOW_EFFORT):
        server = Server()
        for job in [j for j in planned.jobs() if j.arm is arm]:
            state = replay._states([job.case])[job.case.name]
            workspace = planned.workspace(job)
            asyncio.run(
                replay.replay(job, state, workspace, "http://x", making(server))
            )
            for call in server.calls:
                flow, step, prompt, settings = call
                prompt = re.sub("/work/[0-9a-f]+", "/work/W", prompt)
                asked.setdefault(arm, []).append((flow, step, prompt, settings))
            server.calls.clear()
    plain, low = asked[Arm.UNGUIDED], asked[Arm.LOW_EFFORT]
    assert len(plain) == len(low) > 10
    changed = [(a, b) for a, b in zip(plain, low) if a != b]
    assert [a[:2] for a, _ in changed] == [("interact", "plan_interaction")] * 2
    for a, b in changed:
        assert a[2] == b[2]
        assert a[3]["effort"] == 50 and b[3] == {**a[3], "effort": 10}


def test_the_effort_asked_and_the_one_served_are_kept(planned):
    go(planned)
    for job in planned.jobs():
        effort = planned.result(job)["charter_effort"]
        if job.arm is Arm.LOW_EFFORT:
            assert effort == {"asked": 10, "served": 20}
        elif job.arm is not Arm.REUSED:
            assert effort == {"asked": 50, "served": 50}
    assert "low_effort: 2 charters asked for at effort 10, served at 20" in (
        replay.show(planned)
    )


def go_at(store: Store, server: Server, **how) -> None:
    make = making(server)
    asyncio.run(
        replay.run(store, "m", "http://x", make_effects=make, code=which_code, **how)
    )


@pytest.mark.parametrize(
    "levels, why",
    [
        ({10: 100, 50: 100}, "serves effort 10 at 100 and 50 at 100"),
        ({}, "does not say"),
    ],
)
def test_a_server_that_does_not_follow_the_effort_is_refused(planned, levels, why):
    server = Server()
    server.levels = levels
    with pytest.raises(ReplayError, match=why):
        go_at(planned, server)
    assert not (planned.root / "run.json").exists()


def test_two_efforts_of_one_text_are_refused(planned):
    class OneText(Server):
        async def run_inference(self, prompt, config_overrides=None, **more):
            said = await super().run_inference(prompt, config_overrides, **more)
            said.prompt_tokens = 100
            return said

    with pytest.raises(ReplayError, match="the unguided arm again"):
        go_at(planned, OneText())


def test_every_call_can_be_held_at_one_effort_but_the_low_charter(planned):
    server = Server()
    server.levels = {10: 10, 100: 100}
    go_at(planned, server, effort=100)
    efforts = [(c[1], c[3].get("effort")) for c in server.calls if c[0]]
    low = [e for e in efforts if e[1] != 100]
    assert low == [("plan_interaction", 10)] * 2


def test_an_arm_can_be_left_out(planned):
    server = Server()
    server.levels = {}
    go_at(planned, server, arms=[Arm.GUIDED, Arm.UNGUIDED])
    assert {job.arm for job in planned.jobs()} == {Arm.GUIDED, Arm.UNGUIDED}
    assert re.search(r"c02.*no earlier charter\s+not made", replay.show(planned))


def test_the_client_asks_for_the_point_and_changes_nothing_else():
    sent = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        said = {"text": "yes", "tokensGenerated": 1, "finished": True}
        return httpx.Response(
            200, json={"data": {"completion": {**said, "effortPoint": 20}}}
        )

    async def ask(client):
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        with step_context("m", 0, "interact", "plan_interaction"):
            await client.run_inference("Say yes.", {"effort": 10, "max_tokens": 1})
        await client.close()
        return client

    client = asyncio.run(ask(served.PointClient(endpoint="http://x/graphql")))
    asyncio.run(ask(InferenceEffect(endpoint="http://x/graphql")))
    assert (client.last_point, client.charter_point) == (20, 20)
    pointed, plain = sent
    assert pointed["query"].replace(" effortPoint", "") == plain["query"]
    for body in sent:
        request = body["variables"]["request"]
        request.pop("requestId"), request["askedBy"].pop("turnId")
    assert pointed["variables"] == plain["variables"]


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
    assert replay.code_version(checkout) == commit
    (checkout / "a.py").write_text("two\n")
    assert replay.code_version(checkout) == commit + " with changes"


def test_a_tree_that_is_no_checkout_is_refused(checkout):
    """An export of a commit, alone or inside another repository."""
    export = checkout / "export"
    export.mkdir()
    for tree in (export, checkout.parent):
        with pytest.raises(ReplayError, match="not a git checkout.*git worktree add"):
            replay.code_version(tree)


def test_the_refusal_comes_before_anything_is_asked_or_written(planned):
    def none() -> str:
        raise ReplayError("no checkout")

    server = Server()
    with pytest.raises(ReplayError, match="no checkout"):
        asyncio.run(
            replay.run(planned, "m", "http://x", make_effects=making(server), code=none)
        )
    assert server.calls == [] and not (planned.root / "run.json").exists()
