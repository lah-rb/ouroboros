"""A structural goal completes from its write report only when nothing blocks.

A structural goal must not auto-complete while a real import bug is
unaddressed, but it must NOT loop forever on an import that can't be fixed yet
(an expected first-pass cross-module import). The gate surfaces the import
failure to the model for exactly one fix-or-defer pass, then accepts. Lint
keeps the same contract since 2026-07-27 (tests/test_lint_gate.py has the
history: an unasked F821 auto-completed engine.py and shipped into the
functional phase).

What a failed check means is one table (agent/check_policy.py), pinned in
tests/test_check_policy.py on the write flow, the sweep and the
re-certification, and in tests/test_lint_gate_serial_batch_parity.py for its
precedence. This file pins the fourth reader, the report attachment
(``_maybe_complete_goal``), which the three-site table does not drive.
"""

import pytest

from agent import check_policy
from agent.actions.reporting_actions import _maybe_complete_goal
from agent.persistence.models import CheckFinding, DirectiveReport, GoalRecord


def _goal(checks_failed, reviewed=(), *, gtype="structural") -> GoalRecord:
    """A goal whose last report is a successful file_ops write that recorded
    ``checks_failed``, with the passes of ``reviewed`` already spent."""
    g = GoalRecord(description="loads world", type=gtype)
    check_policy.spend(g, reviewed)
    g.reports.append(
        DirectiveReport(
            flow="file_ops",
            status="success",
            summary="",
            checks_failed=checks_failed,
            check_findings=[
                CheckFinding(kind=k, file=f)
                for k, f in (n.split(": ", 1) for n in checks_failed)
            ],
        )
    )
    return g


_COMPLETION = {
    "clean": ([], (), "structural", "complete"),
    # An unreviewed import bug must not auto-complete...
    "import, unasked": (["import: main.py"], (), "structural", "incomplete"),
    # ...and a reviewed one is accepted: no infinite loop.
    "import, asked": (["import: main.py"], ("import",), "structural", "complete"),
    # Syntax blocks whatever has been asked.
    "syntax, all asked": (
        ["syntax: main.py"],
        ("import", "lint"),
        "structural",
        "incomplete",
    ),
    # The regression that shipped F821 into the functional phase.
    "lint, unasked": (["lint: main.py"], (), "structural", "incomplete"),
    # Asked once is the bound: never a loop.
    "lint, asked": (["lint: main.py"], ("lint",), "structural", "complete"),
    # Functional goals complete via interact, never here.
    "a functional goal": ([], (), "functional", "incomplete"),
}


@pytest.mark.parametrize("case", list(_COMPLETION))
def test_a_write_report_completes_the_goal_only_when_nothing_blocks(case):
    checks_failed, reviewed, gtype, status = _COMPLETION[case]
    g = _goal(checks_failed, reviewed, gtype=gtype)
    _maybe_complete_goal(g)
    assert g.status == status
