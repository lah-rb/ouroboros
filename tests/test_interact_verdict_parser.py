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

import asyncio
import json
import re

import pytest

from agent.actions.pipeline_actions import action_parse_inference_json
from agent.actions.registry import build_action_registry
from agent.effects.mock import MockEffects
from agent.models import AMBIENT_CONTEXT_KEYS, FlowDefinition, FlowMeta, StepInput
from agent.resolvers.rule import resolve_rule
from agent.runtime import execute_flow
from tests.conftest import StubStepOutput, compiled_flow, compiled_flows, entered_with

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


# ── The reply writes only the fields the step names ───────────────────


def _flow_owned_keys() -> set[str]:
    """Every context key a step of interact publishes, declares or routes on,
    apart from the fields parse_evaluation reads off the reply."""
    steps = compiled_flow("interact")["steps"]
    keys = set(AMBIENT_CONTEXT_KEYS)
    for step in steps.values():
        context = step.get("context") or {}
        keys |= set(step.get("publishes") or [])
        keys |= set(context.get("required") or []) | set(context.get("optional") or [])
        for rule in (step.get("resolver") or {}).get("rules") or []:
            keys |= set(re.findall(r"context\.get\('(\w+)'", rule["condition"]))
    return keys - {"goal_met", "headline", "summary"}


def _run_parse_evaluation(reply: dict, held: dict):
    """The real step under the real runtime, its routes ending the flow."""
    targets = {r["transition"] for r in _STEP["resolver"]["rules"]}
    ends = {t: {"action": "noop", "description": t, "terminal": True, "status": t}
            for t in targets}  # fmt: skip
    flow = FlowDefinition.model_validate(
        {
            "flow": "interact",
            "version": 1,
            "description": "parse_evaluation alone",
            "input": {"required": [], "optional": []},
            "steps": {"parse_evaluation": _STEP, **ends},
            "entry": "parse_evaluation",
        }
    )
    return asyncio.run(
        execute_flow(
            flow_def=entered_with(flow, *held, "inference_response"),
            inputs={**held, "inference_response": json.dumps(reply)},
            action_registry=build_action_registry(),
            effects=MockEffects(),
        )
    )


_VERDICT = {"goal_met": True, "headline": "the drop works", "summary": "s"}


def test_a_reply_cannot_lift_a_failed_acceptance_check():
    """The evaluator's reply is a model's text. Every top-level key of it was
    merged into the context, so ``acceptance_ok: true`` in the reply overrode
    the check the flow had just run and the goal completed."""
    result = _run_parse_evaluation(
        {**_VERDICT, "acceptance_ok": True}, {"acceptance_ok": False}
    )
    assert result.status == "reconcile_acceptance"
    assert result.context["acceptance_ok"] is False


def test_a_reply_cannot_write_any_key_the_flow_owns():
    owned = _flow_owned_keys() - {"inference_response"}
    assert {"acceptance_ok", "validation_results", "mission"} <= owned
    held = {key: f"the flow's {key}" for key in owned} | {"acceptance_ok": False}
    planted = {key: "the model's" for key in owned} | {"acceptance_ok": True}

    result = _run_parse_evaluation({**planted, **_VERDICT, "parsed": False}, held)

    assert {k: result.context[k] for k in owned} == held
    # goal_met is only routed on, and stays in the result.
    told = {k: v for k, v in _VERDICT.items() if k != "goal_met"}
    assert {k: result.context[k] for k in told} == told
    assert result.status == "reconcile_acceptance"


def test_every_step_that_parses_a_reply_names_its_fields():
    """The action publishes the fields its step names; a step that names none
    would publish nothing, so it is refused when it runs and found here."""
    callers = {
        f"{flow}.{name}": step["params"]
        for flow, definition in compiled_flows().items()
        for name, step in definition.get("steps", {}).items()
        if step["action"] == "parse_inference_json"
    }
    assert callers
    for where, params in callers.items():
        assert params.get("required_fields"), where


@pytest.mark.asyncio
async def test_a_step_that_names_no_field_is_refused():
    with pytest.raises(ValueError, match="required_fields"):
        await action_parse_inference_json(
            StepInput(
                context={"inference_response": json.dumps(_VERDICT)},
                params={},
                meta=FlowMeta(flow_name="some_flow", step_id="some_step"),
            )
        )
