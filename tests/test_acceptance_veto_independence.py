"""The behavioural evaluator must never see the acceptance-check results.

Found live on the hy3 run-to-completion (2026-08-06). The `examine` goal was
regression-reopened carrying a check derived from an earlier pass:

    examine sword  ->  'Rusty Sword: a weapon, +15 attack.' in output

A later fix edited world.json and moved the sword, so the check now tests a
STALE WORLD-LAYOUT ASSUMPTION, not the examine capability. The designed
wear-out path is reconcile_acceptance: behaviour passes, check fails, the
per-check conflict counter increments, and at K the check disarms.

It could never fire. evaluate_outcome's prompt included the check results as
an "Acceptance checks" evidence block, and the evaluator dutifully folded the
failed check into its verdict — answering goal_met=false while its own
headline said "Examine works but sword description format fails acceptance
check". reconcile's route requires goal_met==true AND acceptance_ok==false,
so the DOUBLE-VETO made it unreachable: acceptance_conflicts stayed {} across
every round and the stale check held the goal hostage.

The ops rule is "checks pass AND judge confirms" — two INDEPENDENT signals,
ANDed in the resolver. Feeding one signal into the other makes them dependent
and silently disables the only self-healing path a grounded check has.

These tests pin the compiled flow graph, not the CUE text, so a refactor that
reintroduces the coupling fails here regardless of how it is spelled.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.resolvers.rule import resolve_rule
from tests.conftest import StubStepOutput

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def interact():
    compiled = json.loads((ROOT / "flows" / "compiled.json").read_text())
    return compiled["interact"]


class TestTheEvaluatorIsIndependent:
    def test_no_prompt_section_references_the_check_results(self, interact):
        """The whole fix: the evaluator judges SESSION BEHAVIOUR alone."""
        step = interact["steps"]["evaluate_outcome"]
        refs = json.dumps(step.get("turn", {}).get("sections", []))
        assert "acceptance_summary" not in refs, (
            "feeding the deterministic verdict to the behavioural evaluator "
            "recreates the double-veto and starves the staleness counter"
        )

    def test_the_summary_is_not_even_in_its_context(self, interact):
        ctx = interact["steps"]["evaluate_outcome"].get("context", {})
        declared = (ctx.get("required") or []) + (ctx.get("optional") or [])
        assert "acceptance_summary" not in declared

    def test_the_summary_is_no_longer_published(self, interact):
        """Its only consumer was the prompt; unconsumed it would be a dead
        publish, and republishing it invites the next coupling."""
        pubs = interact["steps"]["acceptance_verdict"].get("publishes") or []
        assert "acceptance_summary" not in pubs
        assert "acceptance_ok" in pubs, "the deterministic veto signal must survive"


# The interact verdict, resolved by the real rule resolver over the compiled
# rules: (the evaluator's result, the deterministic check's context) -> where
# the flow goes. "Checks pass AND judge confirms" is success; reconcile (the
# disarm counter) is reached only when the behaviour passed and a check
# failed; a behavioural failure never reaches it, which is what makes
# disarming safe.
_VERDICTS = {
    "both pass": (
        {"goal_met": True},
        {"acceptance_ok": True},
        "end_eval_session_success",
    ),
    "no checks stored": ({"goal_met": True}, {}, "end_eval_session_success"),
    "behaviour passed, a check failed": (
        {"goal_met": True},
        {"acceptance_ok": False},
        "reconcile_acceptance",
    ),
    "behaviour failed, the checks pass": (
        {"goal_met": False},
        {"acceptance_ok": True},
        "end_eval_session_failure",
    ),
    "both failed": (
        {"goal_met": False},
        {"acceptance_ok": False},
        "end_eval_session_failure",
    ),
    "no verdict parsed": ({}, {"acceptance_ok": True}, "end_eval_session_failure"),
}


@pytest.mark.parametrize("case", list(_VERDICTS))
def test_the_deterministic_veto_still_gates(case, interact):
    """Removing the prompt coupling must NOT weaken the gate itself."""
    result, context, expected = _VERDICTS[case]
    resolver = interact["steps"]["parse_evaluation"]["resolver"]
    assert resolve_rule(resolver, StubStepOutput(result), context, {}) == expected
