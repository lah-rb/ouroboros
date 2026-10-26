"""The tester's inference session is released on EVERY evaluation exit.

THE INCIDENT (tier_20260924-191710, 24 times — FIX_LIST §11.2). The tester's
plan turn was refused at the window (262,715 of 262,144 tokens); run_session
closed the PTY and handed the inference session up for the evaluation, by
design; the evaluation was refused too, and its `no_answer` edge went to
`flush_transient_failure` — past `end_eval_session_failure`, the step that
ends the session. The seat stayed held. The report compiler then waited the
server's 180 s and failed "busy", the next diagnosis waited another 180 s and
failed the same way, and the server's TTL freed the seat only minutes later.
Sessions started 377, ended 353.

The fix is an invariant on the compiled graph, pinned here: nothing that can
run inside the tester's session hands off to the flush steps directly. Every
evaluation exit, including a lost verdict, passes through the close first (a
no-op when the session was already released).
"""

from __future__ import annotations

from tests.conftest import compiled_flows

CLOSE = "end_eval_session_failure"
FLUSH = ("flush_transient_failure", "flush_transient_success")


def _interact_steps() -> dict:
    return compiled_flows()["interact"]["steps"]


def test_a_lost_verdict_closes_the_session_before_the_failure_path():
    steps = _interact_steps()
    for name in ("evaluate_in_session", "evaluate_outcome"):
        assert steps[name]["turn"]["transitions"]["no_answer"] == CLOSE, name
    close = steps[CLOSE]
    assert close["action"] == "end_inference_session"
    assert close["resolver"]["rules"][0]["transition"] == "flush_transient_failure"


def test_no_inference_turn_in_interact_reaches_a_flush_without_the_close():
    """The invariant behind the fix. A turn's default, no_answer and option
    transitions may lead anywhere except straight to a flush step — the
    session a turn may be running in has to be closed on the way."""
    steps = _interact_steps()
    offenders = []
    for name, step in steps.items():
        transitions = (step.get("turn") or {}).get("transitions") or {}
        options = transitions.get("options") or {}
        targets = [transitions.get("default"), transitions.get("no_answer")]
        targets += list(options.values()) if isinstance(options, dict) else []
        if any(t in FLUSH for t in targets if t):
            offenders.append(name)
    assert offenders == []
