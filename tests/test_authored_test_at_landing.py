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
  - red after having been green → the fix regressed it: the tree is
    restored through the history store where it can be, the attempt is
    booked as a regression, and the next diagnosis gets the failure (5.1);
  - red for a new reason, never green → the play-test decides.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.actions import mission_actions
from agent.actions.mission_actions import (
    _fix_round_parent,
    action_functional_sweep_next,
)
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


def _effects(mission, run_output: str, rc: int, cls=MockEffects) -> MockEffects:
    return cls(
        mission=mission,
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
    assert "never reached what the fix changed" in g.authored_test["quarantined"]
    assert any("DROPPED at fix landing" in n.content for n in m.notes)
    # ...and no diagnosis was opened about the test.
    assert out.context_updates["dispatch_config"]["flow"] == "interact"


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


class HistoryEffects(MockEffects):
    """A MockEffects with a history store surface: a working dir for the
    commit reader and a restore that records what it was asked."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.history = SimpleNamespace(working_dir="/tmp/x")
        self.restored: list[tuple[str, str]] = []

    async def history_restore(self, commit_sha: str, trigger: str = "") -> bool:
        self.restored.append((commit_sha, trigger))
        return True


COMMITS = [
    {
        "commit_sha": "c0",
        "parent_sha": "p0",
        "flow": "interact",
        "workspace_changed": True,
    },
    {
        "commit_sha": "c1",
        "parent_sha": "c0",
        "flow": "patch",
        "workspace_changed": True,
    },
    {
        "commit_sha": "c2",
        "parent_sha": "c1",
        "flow": "rewrite",
        "workspace_changed": True,
    },
    # Every save_mission is a commit that moved only .agent/mission.json.
    {
        "commit_sha": "c3",
        "parent_sha": "c2",
        "flow": "file_ops",
        "workspace_changed": False,
    },
    {
        "commit_sha": "c4",
        "parent_sha": "c3",
        "flow": "mission_control",
        "workspace_changed": False,
    },
]


@pytest.mark.asyncio
async def test_a_regressed_test_rejects_the_fix_and_restores_the_tree(monkeypatch):
    monkeypatch.setattr(mission_actions, "_load_fix_commits", lambda effects: COMMITS)
    g = _goal(last_result="green")
    m = _mission(g)
    fx = _effects(m, RED_LINE_71, 1, cls=HistoryEffects)

    out = await action_functional_sweep_next(_sweep(fx, m))

    assert out.result.get("needs_fix") is True
    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"
    assert dc["error_output"].startswith(f"$ {CMD}")
    assert RED_LINE_71.strip() in dc["error_output"]
    assert "regressed the authored test" in dc["what_happened"]
    assert "restored to the tree before the edit (commit c0" in dc["what_happened"]
    assert fx.restored == [("c0", f"authored test {TEST_PATH} regressed")]
    assert g.failed_attempts[-1].reason.startswith("regressed the authored test")
    # Never quarantined for a regression: the test is right, the fix is wrong.
    assert "quarantined" not in g.authored_test
    assert _authored_check(g)["required"] is True


@pytest.mark.asyncio
async def test_without_a_history_store_the_edit_stays_and_the_diagnosis_is_told():
    g = _goal(last_result="green")
    m = _mission(g)
    fx = _effects(m, RED_LINE_71, 1)

    out = await action_functional_sweep_next(_sweep(fx, m))

    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"
    assert "The edit is still in place" in dc["what_happened"]


def test_the_fix_round_parent_is_the_tree_before_the_trailing_fix_commits():
    assert _fix_round_parent(COMMITS) == "c0"
    # A non-fix workspace change at the tail: nothing to revert to.
    assert (
        _fix_round_parent(
            COMMITS[:3]
            + [
                {
                    "commit_sha": "x",
                    "parent_sha": "c2",
                    "flow": "interact",
                    "workspace_changed": True,
                }
            ]
        )
        == ""
    )
    assert _fix_round_parent([]) == ""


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

    got = await _run_authored_checks(None, [{"command": "pytest -q t.py"}])
    assert got["passed"] is False and got["unrun"] == 1
    fx = MockEffects()
    ran = await _run_authored_checks(fx, [{"command": "echo '(could not be run'"}])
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
