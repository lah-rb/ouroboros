"""interact's replies: the evaluation verdict, parsed and routed, and the
send step's menu choice.

``interact.parse_evaluation`` runs ``action_parse_inference_json`` on the
evaluator's reply with the step's own ``required_fields`` (goal_met,
headline), and its resolver decides success, reconcile or failure for every
behavioural goal. Tests elsewhere read that resolver
(test_acceptance_veto_independence.py); here the parser that feeds it runs on
the step's compiled params and its output goes through the compiled resolver
(found unrun by any test in the 2026-12-13 audit).
"""

from __future__ import annotations

import pytest

from agent.actions.pipeline_actions import action_parse_inference_json
from agent.models import FlowMeta, StepInput
from agent.resolvers.rule import resolve_rule
from tests.conftest import StubStepOutput, compiled_flow

_STEP = compiled_flow("interact")["steps"]["parse_evaluation"]

_MET = '```json\n{"goal_met": true, "headline": "the drop works", "summary": "s"}\n```'
_NOT_MET = '```json\n{"goal_met": false, "headline": "drop crashed"}\n```'

# (reply, the deterministic checks' verdict in context, parsed fields, route)
_ROWS = {
    "met, checks pass": (_MET, True, {"goal_met": True}, "end_eval_session_success"),
    "met, a check failed": (_MET, False, {"goal_met": True}, "reconcile_acceptance"),
    "not met": (_NOT_MET, True, {"goal_met": False}, "end_eval_session_failure"),
    "no headline": (
        '```json\n{"goal_met": true}\n```',
        True,
        {"parsed": False, "missing_fields": ["headline"]},
        "end_eval_session_failure",
    ),
    "prose, no JSON": (
        "The player dropped the lamp and it worked.",
        True,
        {"parsed": False},
        "end_eval_session_failure",
    ),
    # JSON, but not an object: nothing to read the verdict from.
    "a JSON list": (
        '```json\n["goal_met", "headline"]\n```',
        True,
        {"parsed": False},
        "end_eval_session_failure",
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_ROWS))
async def test_the_reply_is_parsed_and_routed(case):
    reply, acceptance_ok, fields, route = _ROWS[case]
    out = await action_parse_inference_json(
        StepInput(
            context={"inference_response": reply},
            params=_STEP["params"],
            meta=FlowMeta(flow_name="interact", step_id="parse_evaluation"),
        )
    )
    if fields.get("parsed") is False:
        assert out.result == fields  # nothing published from a refused reply
        assert not out.context_updates
    else:
        assert fields.items() <= out.result.items()
    if out.result.get("parsed"):
        assert out.context_updates["headline"] == out.result["headline"]
    context = {"acceptance_ok": acceptance_ok, **(out.context_updates or {})}
    assert (
        resolve_rule(
            _STEP["resolver"],
            step_output=StubStepOutput(out.result),
            context=context,
            meta={},
        )
        == route
    )


def test_send_interaction_parser_reads_choice_not_action() -> None:
    """Regression: Step C menu_compound schema emits
    ``{"choice": "shell_command", "command": "..."}``. Before this fix,
    agent/actions/interactive_actions.py read ``action_data["action"]``
    which was never set, so send_interaction returned command_sent=False
    and run_session closed in 0ms on every iteration — all 13 interact
    cycles in the a85 trace failed this way.

    The fix is clean-break: consumer reads "choice" only. No legacy
    "action" fallback. This test pins the parser's accepted shape.
    """
    from agent.actions.interactive_actions import _parse_interaction_action

    # Current Step C shape: "choice" + arg field. Should parse.
    result = _parse_interaction_action(
        '{"choice": "shell_command", "command": "python main.py"}'
    )
    assert result is not None
    assert result["choice"] == "shell_command"
    assert result["command"] == "python main.py"

    # Legacy "action" shape — no longer supported. Clean break per
    # post-a85 design decision: don't carry the legacy.
    legacy = _parse_interaction_action(
        '{"action": "shell_command", "command": "python main.py"}'
    )
    assert legacy is None, (
        "Parser must NOT accept the legacy 'action' key — Step C migrated "
        "to 'choice' and we don't carry the old shape."
    )

    # Non-JSON, non-dict, missing choice — all None.
    assert _parse_interaction_action("not json") is None
    assert _parse_interaction_action('{"other": "field"}') is None
    assert _parse_interaction_action("[]") is None
