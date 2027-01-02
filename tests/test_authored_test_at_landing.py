"""The authored regression test runs the moment a fix lands.

THE INCIDENTS (tier_20260924-191710 — FIX_LIST §1.1, §5.1, §12.2).
§1: the test authored for "Command parser accepts examine" asserted a
room name's case at line 56, BEFORE the fixed code was reached. It was red
at that assertion before commit 6131 and red at it after; the first signal
came three behavioural rounds later, after it had vetoed a working feature
twice and been quarantined — and the follow-up diagnosis, sent without the
test's source, invented what it asserted. §5: a later fix (commit
5dec44440ffc) turned a green authored test red, and `reconcile` counted that
as evidence against the TEST. §12.2: a fix "passed" on syntax and startup
while the behaviour it targeted was unchanged.

One hook answers all three. After a file_ops success, before the retest,
the sweep runs the goal's authored test:
  - green → the behavioural check 12.2 wanted; on to the retest;
  - red at the SAME node, site and message as the stored red → the test
    never reached what the fix changed: dropped (advisory + relocated),
    the retest proceeds without the veto (1.1);
  - red, and green on the program as the edit found it → the fix regressed
    it: the tree is restored through the history store where it can be, the
    attempt is booked as a regression, and the next diagnosis gets the
    failure (5.1);
  - any other red → the play-test decides.

What the test said before the edit is read from the record of runs. It was a
mark that only this hook wrote, so a green of days ago stood for "green before
this edit" while the sweeps saw the test red (seven of the seven reversals
stored by 2027-01-01; 23 rounds of edits went with them).
"""

from __future__ import annotations

import pytest

from agent.actions.mission_actions import action_functional_sweep_next
from agent.actions.pipeline_actions import _failure_signature, _same_failure
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    GoalRecord,
    MissionConfig,
    MissionState,
)

TEST_PATH = "tests/test_command_parser_accepts_examine.py"
CMD = f"python -m pytest -q --no-header {TEST_PATH}"
SH = f"/bin/sh -c {CMD}"
NODE = f"{TEST_PATH}::test_examine_keeps_the_room_name"

# The stored red, as the arming probe captured it (whole output).
RED_LINE_56 = (
    "F                                                                    [100%]\n"
    "=================================== FAILURES ===================================\n"
    f"{TEST_PATH}:56: AssertionError\n"
    "E   assert 'ruined bell tower' in 'Ruined Bell Tower'\n"
    f"FAILED {NODE} - AssertionError: assert 'ruined bell tower' in 'Ruined Bell Tower'\n"
    "1 failed in 0.13s\n"
)
# Red at a different assertion: the fix moved what the test hits.
RED_LINE_71 = (
    f"{TEST_PATH}:71: AssertionError\n"
    "E   assert 'You see nothing special.' not in output\n"
    f"FAILED {NODE} - AssertionError: assert 'You see nothing special.' not in output\n"
    "1 failed in 0.11s\n"
)
GREEN = ".                                                                    [100%]\n1 passed in 0.09s\n"


def _ran(passed: bool) -> dict:
    return {"command": SH, "passed": passed}


def _edit(round_: str, *paths: str, by: str = "patch", before: str = "") -> dict:
    """A recorded change of the workspace (agent/history/reader.py)."""
    changed = {"changed": list(paths), "first": False, "by": by, "round": round_}
    return {**changed, "before": before or f"the tree before {round_}"}


#: The diagnosis wrote the test, and the probe that armed it saw it fail.
ARMED = [_edit("1", TEST_PATH, by="diagnose_issue"), _ran(False)]
#: Every save_mission is a commit that moved only the mission's file.
SAVED = _edit("9", ".agent/mission.json", by="mission_control")
#: The round that lands in these tests: two files, by two of file_ops' flows.
LANDED = [
    _edit("8", "engine.py", before="c0"),
    _edit("8", "verbs.py", by="rewrite", before="c1"),
    SAVED,
]


def _goal(*, last_result: str = "") -> GoalRecord:
    rec = {
        "path": TEST_PATH,
        "command": CMD,
        "language": "python",
        "red_rc": 1,
        "red_nodes": [NODE],
        "red_evidence": RED_LINE_56,
        "timeout": 30,
    }
    if last_result:
        rec["last_result"] = last_result
    return GoalRecord(
        id="g1",
        description="Command parser accepts examine",
        type="functional",
        status="incomplete",
        origin="design",
        interaction_mode="exploratory",
        authored_test=rec,
        acceptance_checks=[
            {
                "name": "authored regression test",
                "command": CMD,
                "required": True,
                "source": "authored",
                "timeout": 30,
            }
        ],
        reports=[
            DirectiveReport(
                flow="interact", status="failed", summary="examine printed nothing"
            ),
            DirectiveReport(
                flow="file_ops",
                status="success",
                summary="patched engine.py:GameEngine._look",
                files_affected=["engine.py"],
                target_symbol="GameEngine._look",
            ),
        ],
    )


def _mission(goal: GoalRecord) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        goals=[goal],
        config=MissionConfig(working_directory="/tmp/x"),
    )


class HistoryEffects(MockEffects):
    """A MockEffects that can restore a tree, and records what it was asked."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.restored: list[tuple[str, str]] = []

    async def history_restore(self, commit_sha: str, trigger: str = "") -> bool:
        self.restored.append((commit_sha, trigger))
        return True


def _effects(
    mission, run_output: str, rc: int, log=(*ARMED, *LANDED), cls=HistoryEffects
) -> MockEffects:
    return cls(
        mission=mission,
        workspace_log=None if log is None else list(log),
        commands={
            SH: CommandResult(return_code=rc, stdout=run_output, stderr="", command=SH)
        },
    )


def _sweep(effects, mission) -> StepInput:
    return StepInput(
        context={"mission": mission},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="functional_sweep_next"),
        effects=effects,
    )


def _authored_check(goal) -> dict:
    return next(c for c in goal.acceptance_checks if c.get("source") == "authored")


# ── green: the behavioural check, then the retest ───────────────────────


@pytest.mark.asyncio
async def test_a_green_authored_test_is_recorded_and_the_retest_proceeds():
    g = _goal()
    m = _mission(g)
    fx = _effects(m, GREEN, 0)

    out = await action_functional_sweep_next(_sweep(fx, m))

    assert out.result.get("needs_test") is True
    assert out.context_updates["dispatch_config"]["flow"] == "interact"
    assert g.authored_test["last_result"] == "green"
    assert _authored_check(g)["required"] is True
    assert [c.args["command"][0] for c in fx.calls_to("run_command")] == ["/bin/sh"]


# ── 1.1: red at the same assertion before and after → dropped ───────────


@pytest.mark.asyncio
async def test_red_at_the_same_assertion_as_before_the_fix_drops_the_test():
    g = _goal()
    m = _mission(g)
    fx = _effects(m, RED_LINE_56, 1)

    out = await action_functional_sweep_next(_sweep(fx, m))

    # The retest still runs — without the veto.
    assert out.result.get("needs_test") is True
    assert _authored_check(g)["required"] is False
    assert g.authored_test.get("quarantined")
    assert any("dropped" in n.tags for n in m.notes)
    # ...and no diagnosis was opened about the test.
    assert out.context_updates["dispatch_config"]["flow"] == "interact"


@pytest.mark.asyncio
async def test_a_test_that_passed_once_reaches_the_code_and_is_not_dropped():
    g = _goal()
    m = _mission(g)
    log = [*ARMED, _ran(True), _ran(False), *LANDED]
    fx = _effects(m, RED_LINE_56, 1, log)

    out = await action_functional_sweep_next(_sweep(fx, m))

    assert out.result.get("needs_test") is True
    assert _authored_check(g)["required"] is True
    assert "quarantined" not in g.authored_test


@pytest.mark.asyncio
async def test_red_for_a_new_reason_stays_armed_and_the_play_test_decides():
    g = _goal()
    m = _mission(g)
    fx = _effects(m, RED_LINE_71, 1)

    out = await action_functional_sweep_next(_sweep(fx, m))

    assert out.result.get("needs_test") is True
    assert _authored_check(g)["required"] is True
    assert "quarantined" not in g.authored_test
    assert g.authored_test["last_result"] == "red"


# ── 5.1: green before the fix, red after → the fix is rejected ──────────

#: An earlier round, after which the test was seen green.
GREEN_SINCE = [*ARMED, _edit("5", "engine.py"), _ran(True)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "between",
    [[], [_edit("6", "README.md", by="patch")], [_edit("6", "save.json", by="probe")]],
    ids=["nothing", "a round that left the program alone", "a play test's save"],
)
async def test_the_round_that_broke_the_test_is_taken_back_alone(between):
    g = _goal(last_result="green")
    m = _mission(g)
    m.observed_transient_files = ["save.json"]
    log = [*GREEN_SINCE, *between, *LANDED]
    fx = _effects(m, RED_LINE_71, 1, log)

    out = await action_functional_sweep_next(_sweep(fx, m))

    assert out.result.get("needs_fix") is True
    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"
    assert dc["error_output"].startswith(f"$ {CMD}")
    assert RED_LINE_71.strip() in dc["error_output"]
    assert "c0" in dc["what_happened"]  # the commit the tree went back to
    assert fx.restored == [("c0", f"authored test {TEST_PATH} regressed")]
    assert TEST_PATH in g.failed_attempts[-1].reason
    # Never quarantined for a regression: the test is right, the fix is wrong.
    assert "quarantined" not in g.authored_test
    assert _authored_check(g)["required"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log",
    [
        [*GREEN_SINCE, _ran(False), *LANDED],
        [*GREEN_SINCE, _edit("6", "engine.py"), *LANDED],
        [*GREEN_SINCE, _edit("8", "tests/test_other.py"), SAVED],
        [*GREEN_SINCE, *LANDED, _edit("9", "engine.py", by="mission_control")],
        None,
    ],
    ids=[
        "it was red before the edit",
        "another round changed the program since",
        "the edit changed nothing it speaks of",
        "the last change is no edit's",
        "no record is kept",
    ],
)
async def test_an_edit_that_is_not_known_to_have_broken_the_test_stays(log):
    """And no diagnosis is told that it did."""
    g = _goal(last_result="green")
    m = _mission(g)
    fx = _effects(m, RED_LINE_71, 1, log)

    out = await action_functional_sweep_next(_sweep(fx, m))

    assert fx.restored == []
    assert out.context_updates["dispatch_config"]["flow"] == "interact"
    assert "regressed" not in g.failed_attempts[-1].reason
    assert g.authored_test["last_result"] == "red"


@pytest.mark.asyncio
async def test_an_edit_that_cannot_be_taken_back_is_still_diagnosed():
    g = _goal(last_result="green")
    m = _mission(g)
    fx = _effects(m, RED_LINE_71, 1, [*GREEN_SINCE, *LANDED], cls=MockEffects)

    out = await action_functional_sweep_next(_sweep(fx, m))

    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"
    assert "still in place" in dc["what_happened"]


# ── no authored test, or one that cannot run → unchanged ────────────────


@pytest.mark.asyncio
async def test_a_goal_without_an_authored_test_is_untouched():
    g = _goal()
    g.authored_test = {}
    g.acceptance_checks = []
    m = _mission(g)
    fx = MockEffects(mission=m)

    out = await action_functional_sweep_next(_sweep(fx, m))

    assert out.result.get("needs_test") is True
    assert fx.calls_to("run_command") == []


@pytest.mark.asyncio
async def test_a_test_that_is_settled_apart_is_not_run_for_this_goal():
    """It lost its veto and is another goal's matter (authored_test_settled_apart)."""
    g = _goal()
    _authored_check(g)["required"] = False
    m = _mission(g)
    fx = _effects(m, RED_LINE_56, 1)

    out = await action_functional_sweep_next(_sweep(fx, m))

    assert out.context_updates["dispatch_config"]["flow"] == "interact"
    assert fx.calls_to("run_command") == [] and m.notes == []


@pytest.mark.asyncio
async def test_a_test_that_cannot_run_is_left_unjudged():
    g = _goal(last_result="green")
    m = _mission(g)
    fx = MockEffects(mission=m)  # no command configured → "could not be run"

    out = await action_functional_sweep_next(_sweep(fx, m))

    assert out.result.get("needs_test") is True  # neither rejected nor dropped
    assert g.authored_test["last_result"] == "green"


@pytest.mark.asyncio
async def test_an_unrunnable_check_is_counted_not_read_from_the_report():
    from agent.actions.pipeline_actions import _run_authored_checks

    got = await _run_authored_checks(
        None, None, [{"command": "pytest -q t.py"}], snapshot=None
    )
    assert got["passed"] is False and got["unrun"] == 1
    fx = MockEffects()
    ran = await _run_authored_checks(
        fx, None, [{"command": "echo '(could not be run'"}], snapshot=None
    )
    assert ran["unrun"] == 0, "a check's own output never counts as unrun"


# ── the failure signature ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "before, after, same",
    [
        (RED_LINE_56, RED_LINE_56, True),
        (RED_LINE_56, RED_LINE_71, False),
        (RED_LINE_56, GREEN, False),
        ("", RED_LINE_56, False),
    ],
)
def test_same_failure_compares_node_site_and_message(before, after, same):
    assert _same_failure(before, after) is same


def test_failure_signature_reads_the_site_and_the_first_e_line():
    node, site, e_line = _failure_signature(RED_LINE_56)
    assert node == NODE
    assert site == f"{TEST_PATH}:56: AssertionError"
    assert e_line == "assert 'ruined bell tower' in 'Ruined Bell Tower'"
    assert _failure_signature(GREEN) == ("", "", "")


# ── a repair goal: the collection floor, then the repo's own suite ──────
#
# A repair goal (a checkout with its own tests) re-tests a landed fix on the
# repo's suite, after a cheap `--collect-only` floor: an edit that breaks
# imports (the astropy `str | None` on py3.9) fails the whole suite at
# collection, which reads as an unparseable grade. A broken collection goes
# straight back to diagnosis with the import error; a clean one re-tests
# deterministically on the suite's command.

REPAIR_CMD = "python -m pytest -q tests/test_dirfs.py"
COLLECT_SH = "/bin/sh -c python -m pytest --collect-only -q tests/test_dirfs.py"
BROKEN_COLLECTION = (
    "ImportError while importing test module 'tests/test_dirfs.py'.\n"
    "E   TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'\n"
    "!!!!!!!!!!!!!!!!!!!! Interrupted: 1 error during collection !!!!!!!!!!!!!!!!!!!!\n"
    "1 error in 0.21s\n"
)
_COLLECTIONS = {
    "the fix broke collection": (2, BROKEN_COLLECTION, "diagnose_issue"),
    "collection is clean": (0, "3 tests collected in 0.05s\n", "interact"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_COLLECTIONS))
async def test_a_repair_fix_is_floored_on_collection_then_retested_on_the_suite(case):
    rc, collect_out, flow = _COLLECTIONS[case]
    g = GoalRecord(
        id="g1",
        description="open_async returns a file",
        type="functional",
        status="incomplete",
        repair_tests={
            "command": REPAIR_CMD,
            "test_files": ["tests/test_dirfs.py"],
            "collect_ok": True,
        },
        reports=[
            DirectiveReport(flow="interact", status="failed", summary="1 failed"),
            DirectiveReport(
                flow="file_ops",
                status="success",
                summary="patched fsspec/dirfs.py",
                files_affected=["fsspec/dirfs.py"],
            ),
        ],
    )
    m = _mission(g)
    fx = MockEffects(
        mission=m,
        commands={
            COLLECT_SH: CommandResult(
                return_code=rc, stdout=collect_out, stderr="", command=COLLECT_SH
            )
        },
    )
    out = await action_functional_sweep_next(_sweep(fx, m))
    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == flow
    if flow == "diagnose_issue":
        assert out.result.get("needs_fix") is True
        assert BROKEN_COLLECTION in dc["error_output"]
    else:
        assert out.result.get("needs_test") is True
        assert dc["interaction_mode"] == "deterministic"
        assert dc["run_command"] == REPAIR_CMD
