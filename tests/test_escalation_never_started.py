"""An escalation that never started is not an escalation.

THE INCIDENT (tier_20260924-191710 — FIX_LIST §11.1, the remainder). The
stuck-goal gate books an escalation BEFORE it runs: escalation_count rises,
last_escalation_attempts moves, and a retest streak that triggered it is
reset. Five times in the run the escalation's session then could not open
("All inference instances are busy" — the seat was held by a leaked tester
session, §11.2) and the flow ended at `deferred_no_session` without a single
inference. It was counted all the same, and the goal's findings were
overwritten with "(escalation produced no summary)". Goal 40ab721a spent all
three of its escalations that way — the third being the forced boss consult,
which never ran — and goal b7754a9a lost a 4-round retest streak to it.

Now the escalation says whether it started (`escalation_started`, published
by open_escalation_session and returned by the flow), the gate publishes what
the goal held before it booked (`escalation_prior`), and
store_goal_search_findings restores that when the escalation never started.
The signal is positive: an escalation that started and then crashed publishes
nothing, and stays booked.
"""

from __future__ import annotations

import pytest

from agent.actions.diagnosis_session_actions import (
    _RETEST_STREAK_ESCALATE,
    action_goal_search_gate,
    action_store_goal_search_findings,
)
from agent.actions.escalation_actions import action_open_escalation_session
from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    FailedAttempt,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from agent.runtime import execute_flow
from tests.conftest import compiled_flows, load_compiled_flow
from tests.conftest import gives, reads

BUSY = (
    "All inference instances are busy [default] — try again later (active=1, limit=1)"
)
EARLIER = "the venv was rebuilt; the check now imports"


class BusyEffects(MockEffects):
    """The pool is at its limit: no session can open."""

    async def start_inference_session(self, *a, **kw) -> str:
        raise RuntimeError(f"Start session failed: {BUSY}")


def _attempt() -> FailedAttempt:
    return FailedAttempt(
        target_file="engine.py",
        target_symbol="GameEngine._look",
        flow="file_ops",
        reason="fix did not hold",
        diagnosis_summary="",
    )


def _goal(*, attempts: int = 2, streak: int = 0, count: int = 0, last_at: int = 0):
    return GoalRecord(
        id="g1",
        description="Hollow Bishop is vulnerable to the Sun-Blackened Chalice",
        type="functional",
        status="incomplete",
        failed_attempts=[_attempt() for _ in range(attempts)],
        retest_streak=streak,
        escalation_count=count,
        last_escalation_attempts=last_at,
        search_findings=EARLIER,
        search_findings_source="common-cause escalation",
    )


def _mission(goal: GoalRecord) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        goals=[goal],
        config=MissionConfig(working_directory="/tmp/x"),
    )


def _step(effects, step_id: str, **context) -> StepInput:
    return StepInput(
        context=dict(context),
        inputs={"goal_id": "g1"},
        params={},
        meta=FlowMeta(flow_name="diagnose_issue", step_id=step_id, attempt=1),
        effects=effects,
    )


# ── the gate says what it booked over ───────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "goal, prior",
    [
        (
            _goal(attempts=4, count=2, last_at=2),
            {"escalation_count": 2, "last_escalation_attempts": 2, "retest_streak": 0},
        ),
        (
            _goal(attempts=1, streak=_RETEST_STREAK_ESCALATE, count=1, last_at=0),
            {
                "escalation_count": 1,
                "last_escalation_attempts": 0,
                "retest_streak": _RETEST_STREAK_ESCALATE,
            },
        ),
    ],
    ids=["attempts-cadence", "retest-streak"],
)
async def test_the_gate_publishes_what_the_goal_held_before_it_booked(goal, prior):
    m = _mission(goal)

    out = await action_goal_search_gate(_step(MockEffects(mission=m), "search_gate"))

    assert out.result["should_search"] is True
    assert out.context_updates["escalation_prior"] == prior
    # ...and it has booked, as it always did.
    assert goal.escalation_count == prior["escalation_count"] + 1
    assert goal.retest_streak == 0


# ── the store un-books an escalation that never started ─────────────────


@pytest.mark.asyncio
async def test_an_escalation_that_never_started_is_not_counted():
    """Goal 40ab721a's third escalation: the forced consult, refused 'busy'."""
    goal = _goal(attempts=6, count=2, last_at=4)
    m = _mission(goal)
    fx = MockEffects(mission=m)
    gate = await action_goal_search_gate(_step(fx, "search_gate"))
    assert goal.escalation_count == 3 and gate.context_updates["force_consult"] is True

    out = await action_store_goal_search_findings(
        _step(
            fx,
            "store_search_findings",
            mission=m,
            escalation_started=False,
            escalation_prior=gate.context_updates["escalation_prior"],
        )
    )

    assert out.result == {"stored": False, "escalation_unbooked": True}
    assert goal.escalation_count == 2  # the consult is still owed
    assert goal.last_escalation_attempts == 4  # so the gate fires again next time
    # The earlier escalation's findings are not replaced by a sentinel.
    assert goal.search_findings == EARLIER
    assert goal.search_findings_source == "common-cause escalation"
    again = await action_goal_search_gate(_step(fx, "search_gate"))
    assert again.result["should_search"] is True
    assert again.context_updates["force_consult"] is True


@pytest.mark.asyncio
async def test_a_retest_streak_survives_an_escalation_that_never_started():
    """Goal b7754a9a: the streak reached 4, the escalation could not open,
    and the streak was reset to nothing."""
    goal = _goal(attempts=1, streak=_RETEST_STREAK_ESCALATE, count=1)
    m = _mission(goal)
    fx = MockEffects(mission=m)
    gate = await action_goal_search_gate(_step(fx, "search_gate"))

    await action_store_goal_search_findings(
        _step(
            fx,
            "store_search_findings",
            mission=m,
            escalation_started=False,
            escalation_prior=gate.context_updates["escalation_prior"],
        )
    )

    assert goal.retest_streak == _RETEST_STREAK_ESCALATE
    assert goal.escalation_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context, findings",
    [
        ({"escalation_started": True, "escalation_summary": "found it"}, "found it"),
        # Started, then concluded nothing: counted, and the sentinel says so.
        ({"escalation_started": True}, "(escalation produced no summary)"),
        # No signal at all — a crash inside the loop, or an older caller.
        ({"escalation_summary": "found it"}, "found it"),
        ({}, "(escalation produced no summary)"),
    ],
    ids=["started", "started-no-summary", "no-signal", "no-signal-no-summary"],
)
async def test_an_escalation_that_ran_stays_booked(context, findings):
    goal = _goal(attempts=4, count=1, last_at=2)
    m = _mission(goal)
    fx = MockEffects(mission=m)
    gate = await action_goal_search_gate(_step(fx, "search_gate"))

    await action_store_goal_search_findings(
        _step(
            fx,
            "store_search_findings",
            mission=m,
            escalation_prior=gate.context_updates["escalation_prior"],
            **context,
        )
    )

    assert goal.escalation_count == 2
    assert goal.last_escalation_attempts == 4
    assert goal.search_findings == findings
    assert goal.search_findings_source == "stuck-goal escalation"


# ── the escalation says whether it started ──────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "effects, started",
    [(BusyEffects(), False), (MockEffects(), True)],
    ids=["busy", "opened"],
)
async def test_opening_the_session_publishes_whether_it_started(effects, started):
    out = await action_open_escalation_session(
        StepInput(
            context={},
            inputs={"failure_evidence": "x", "expected_outcome": "y"},
            params={},
            meta=FlowMeta(flow_name="escalate", step_id="start_session", attempt=1),
            effects=effects,
        )
    )

    assert out.result["session_started"] is started
    assert out.context_updates["escalation_started"] is started


@pytest.mark.asyncio
async def test_the_escalate_flow_hands_the_signal_to_its_caller():
    """Through the real compiled flow: a busy pool ends at deferred_no_session
    and the caller can read that no session ever opened."""
    result = await execute_flow(
        flow_def=load_compiled_flow("escalate"),
        inputs={
            "failure_evidence": "the chalice does nothing",
            "expected_outcome": "the weakness is exposed",
            "invoking_flow": "diagnose_issue (stuck goal)",
        },
        action_registry=build_action_registry(),
        effects=BusyEffects(),
    )

    assert result.status == "deferred"
    assert result.steps_executed == ["start_session", "deferred_no_session"]
    assert result.context["escalation_started"] is False


# ── compiled flow graph ─────────────────────────────────────────────────


def test_the_signal_and_the_prior_counters_are_declared_end_to_end():
    flows = compiled_flows()
    escalate = flows["escalate"]
    assert "escalation_started" in gives(escalate["steps"]["start_session"])
    assert "escalation_started" in escalate["returns"]
    steps = flows["diagnose_issue"]["steps"]
    assert "escalation_prior" in gives(steps["search_gate"])
    assert "escalation_started" in gives(steps["do_escalate"])
    optional = reads(steps["store_search_findings"])
    assert "escalation_started" in optional and "escalation_prior" in optional
