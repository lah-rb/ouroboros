"""dev/guidance_replay: stored play tests run again with and without their guidance.

The stored run is made here, by production's own flow, on a small made-up program (a
watering book for a greenhouse) with a canned server and a canned terminal. No endpoint
and no terminal is started."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import pytest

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
from agent.trace import CycleEnd
from dev.guidance_replay import reading, replay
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


class Server:
    """The model: a charter, the tester's turns, a verdict."""

    def __init__(self, *, up: bool = True, met: bool = True):
        self.up, self.met = up, met
        self.turns: dict[str, int] = {}
        self.prompts: list[str] = []

    def _said(self, text: str) -> InferenceResult:
        return InferenceResult(
            text=text,
            tokens_generated=10,
            generated_tokens=10,
            fresh_prefill_tokens=100,
            finished=True,
            request_id="r",
            session_turn_id=1,
            end_reason="stop",
        )

    def _verdict(self) -> str:
        said = {"goal_met": self.met, "headline": "it was tried", "summary": "s"}
        return json.dumps(said)

    async def run_inference(self, prompt, *_, **__):
        self.prompts.append(prompt)
        if "---TEST OBJECTIVE---" in prompt:
            return self._said("Start the book and try it.")
        return self._said(self._verdict() if "goal_met" in prompt else "none")

    async def start_session(self, *_, **__):
        name = f"s{len(self.turns)}"
        self.turns[name] = 0
        return name

    async def session_turn(self, session_id, prompt, *_, **__):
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

    def make(workspace: Path, endpoint: str, history: str) -> Effects:
        effects = Effects(
            str(workspace),
            llmvp_endpoint=endpoint,
            history_mode=history,
            history_snapshot=False,
            inference_factory=lambda **_: server,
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
            inference_factory=lambda **_: Server(met=run_met),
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
    asyncio.run(replay.run(store, "some-model", "http://x/graphql", make_effects=make))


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


def test_the_choice_is_the_same_each_time_and_is_not_replaced(stored, planned):
    runs = [read_tests(stored)]
    again = replay.choose(runs, set(), seed=1, size=10, later=1)
    planned.write_choice(again, seed=1)
    with pytest.raises(ReplayError, match="other cases"):
        planned.write_choice(again, seed=2)


def test_the_plan_prices_two_runs_a_case(stored, planned):
    runs = [read_tests(stored)]
    choice = replay.choose(runs, set(), seed=1, size=10, later=1)
    text = replay.plan_text(choice, runs, 2)
    assert "PRICE: 4 play tests" in text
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
        assert got["charter"] == "Start the book and try it."
        assert got["cost"]["written"] > 0
    charters = [p for p in server.prompts if "---TEST OBJECTIVE---" in p]
    assert sorted(GUIDANCE in p for p in charters) == [False, False, True, True]
    started = [e.started_in for e in made if hasattr(e, "started_in")]
    assert len(set(started)) == 4
    assert not re.search("guided", " ".join(started))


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
        asyncio.run(replay.run(planned, "another", "http://x", make_effects=make))


def test_the_directory_lies_outside_the_repository():
    with pytest.raises(ReplayError, match="outside"):
        Store(replay.ROOT / "dev" / "out")


def test_show_sets_the_arms_beside_the_stored_verdict(planned):
    go(planned, Server(met=False))
    text = replay.show(planned)
    assert re.search(r"c01\s+passed\s+failed\s+failed", text)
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
        assert "guided" not in text and "GUIDANCE" not in text
        assert str(planned.root) not in text
    entries = json.loads(key.read_text())["items"]
    for part in ("part1", "part2"):
        cases = [e["case"] for e in entries if f"/{part}/" in e["item"]]
        assert sorted(cases) == ["c01", "c02"]


def answer(pack: Path, key: Path, reached) -> Path:
    for entry in json.loads(key.read_text())["items"]:
        said = reached(entry)
        data = {
            "id": entry["id"],
            "reached": said,
            "line": "/project> water basil: written down",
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
    assert re.search(r"arrived \(higher is better\)\s+2 of 2 .*\s1 of 2", every)
    assert "both arrived        1 of 2" in every
    assert "only the guided     1 of 2" in every
    assert re.search(r"strayed \(lower is better\)\s+0 of 2 .*\s1 of 2", every)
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
    said = {"id": "q001", "reached": "yes", "line": "never printed"}
    (verdicts / "q001.json").write_text(json.dumps(said))
    assert "q001" in reading.tally(key, verdicts).splitlines()[-1]
