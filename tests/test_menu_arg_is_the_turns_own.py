"""A menu reply's argument is that turn's own.

menu_compound replies are `{"choice": "<key>", "<arg_name>": "<value>"}`; the
runtime publishes the choice under `publish_selection` and the argument under
`<publish_selection>_arg`. A reply that left the argument out published no
`_arg`, so the PREVIOUS turn's value stayed in the context: a send_input with
no text resent the last input (lane h1's finding). Now a reply that omits its
option's required argument is rejected (the menu-rejection note and the
retry), an option with no argument clears the key, and an explicit empty
string is a value (a bare Enter). An argument declared `optional: true` (the
sessions' close reason) may be left out: it reads as "" for that turn, never
as the previous turn's value.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent.effects.protocol import InferenceResult
from agent.models import FlowDefinition, TurnDefinition
from agent.runtime import _extract_menu_arg, _missing_menu_arg, execute_flow
from tests.conftest import compiled_flow, compiled_flows

pytestmark = pytest.mark.usefixtures("real_schema_registry")


def _flow(retries: int) -> FlowDefinition:
    end = {"action": "noop", "description": "end", "terminal": True}
    return FlowDefinition.model_validate(
        {
            "flow": "plan_probe",
            "description": "a plan menu like run_session's",
            "steps": {
                "pick": {
                    "action": "inference",
                    "description": "pick",
                    "context": {"optional": ["planned_action_arg"]},
                    "turn": {
                        "response_shape": "menu_compound",
                        "sections": [
                            {"type": "instruction", "literal": "Next action?"},
                            {"type": "options"},
                            {"type": "envelope"},
                        ],
                        "response": {
                            "options": {
                                "send_input": {
                                    "key": "send_input",
                                    "description": "Type into the program",
                                    "arg": {"name": "text", "description": "text"},
                                },
                                "relaunch": {
                                    "key": "relaunch",
                                    "description": "Start it again",
                                },
                                "close": {
                                    "key": "close",
                                    "description": "End the session",
                                    "arg": {
                                        "name": "reason",
                                        "description": "why",
                                        "optional": True,
                                    },
                                },
                            },
                            "publish_selection": "planned_action",
                        },
                        "transitions": {"default": "sent", "no_answer": "unanswered"},
                        "retries": retries,
                    },
                },
                "sent": {**end, "status": "sent"},
                "unanswered": {**end, "status": "unanswered"},
            },
            "entry": "pick",
        }
    )


class _Replies:
    """Stateless inference answering from a script; keeps every prompt."""

    def __init__(self, *replies: dict):
        self.replies = [json.dumps(r) for r in replies]
        self.prompts: list[str] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.prompts.append(prompt)
        return InferenceResult(text=self.replies.pop(0), tokens_generated=5)


def _run(fx, retries=1, previous="look\n"):
    from agent.actions.registry import build_action_registry

    return asyncio.run(
        execute_flow(
            flow_def=_flow(retries),
            inputs={"planned_action": "send_input", "planned_action_arg": previous},
            action_registry=build_action_registry(),
            effects=fx,
        )
    )


def test_a_reply_without_its_argument_is_rejected_and_retried():
    fx = _Replies({"choice": "send_input"}, {"choice": "send_input", "text": "north\n"})
    result = _run(fx)
    assert result.status == "sent"
    assert result.context["planned_action_arg"] == "north\n"
    assert len(fx.prompts) == 2
    assert "chose 'send_input' without its 'text' argument" in fx.prompts[1]


def test_it_never_takes_the_previous_turns_argument():
    """The reply named send_input and no text, and no retry is left: the turn
    has no answer. Before: it was accepted, `planned_action_arg` was not
    published, and the previous "look\\n" would have been sent again."""
    result = _run(_Replies({"choice": "send_input"}), retries=0)
    assert result.status == "unanswered"


def test_an_explicit_empty_string_is_a_value():
    fx = _Replies({"choice": "send_input", "text": ""})
    result = _run(fx)
    assert result.status == "sent"
    assert result.context["planned_action_arg"] == ""
    assert len(fx.prompts) == 1


def test_an_option_without_an_argument_clears_the_previous_one():
    result = _run(_Replies({"choice": "relaunch"}))
    assert result.context["planned_action"] == "relaunch"
    assert result.context["planned_action_arg"] is None


def test_an_optional_argument_left_out_is_accepted_and_reads_as_empty():
    """A bare close is accepted on the first reply, and its reason is this
    turn's empty value, not the previous turn's "look\\n"."""
    fx = _Replies({"choice": "close"})
    result = _run(fx, retries=0)
    assert result.status == "sent"
    assert result.context["planned_action"] == "close"
    assert result.context["planned_action_arg"] == ""
    assert len(fx.prompts) == 1


def test_an_optional_argument_given_is_read():
    result = _run(_Replies({"choice": "close", "reason": "all exercised"}))
    assert result.context["planned_action_arg"] == "all exercised"


# Every menu_compound turn of the flows code_core runs: each option that
# declares a required argument rejects a reply without it, none rejects one
# with it, and an optional argument left out reads as "".
CODE_CORE_MENUS = [
    ("diagnose_issue", "investigate"),
    ("diagnose_issue", "author_prepare"),
    ("rewrite", "offer_context_menu"),
    ("interact", "offer_world_menu"),
    ("escalate", "work"),
    ("classify", "explore"),
    ("run_session", "plan_interaction"),
    ("consumer_session", "plan_interaction"),
]


@pytest.mark.parametrize("flow, step", CODE_CORE_MENUS)
def test_every_code_core_menu_requires_its_options_arguments(flow, step):
    turn = TurnDefinition.model_validate(compiled_flow(flow)["steps"][step]["turn"])
    options = turn.response.options or {}
    with_arg = {k: o.arg for k, o in options.items() if o.arg is not None}
    assert with_arg, f"{flow}.{step} has no option with an argument"
    for key, arg in with_arg.items():
        bare = json.dumps({"choice": key})
        full = json.dumps({"choice": key, arg.name: "x"})
        if arg.optional:
            assert _missing_menu_arg(turn, key, bare, {}) is None, (flow, step, key)
            assert _extract_menu_arg(turn, key, bare, {}) == "", (flow, step, key)
        else:
            assert _missing_menu_arg(turn, key, bare, {}) == arg.name, (flow, step, key)
        assert _missing_menu_arg(turn, key, full, {}) is None, (flow, step, key)
        assert _extract_menu_arg(turn, key, full, {}) == "x", (flow, step, key)
    for key in set(options) - set(with_arg):
        assert _missing_menu_arg(turn, key, json.dumps({"choice": key}), {}) is None


# The arguments a flow declares optional (`optional: true` in the option's
# arg): each is commentary whose substance reaches the caller another way.
# A close's report follows in the same memoryful session; a proposal's fenced
# block names its file. Every other declared argument is required.
OPTIONAL_ARGS = {
    ("run_session", "plan_interaction", "close"),
    ("consumer_session", "plan_interaction", "close"),
    ("escalate", "work", "propose_fix"),
}


def test_only_the_listed_arguments_are_optional():
    found = set()
    for flow, compiled in compiled_flows().items():
        for step, body in (compiled.get("steps") or {}).items():
            options = ((body.get("turn") or {}).get("response") or {}).get("options")
            for key, opt in (options or {}).items():
                if (opt.get("arg") or {}).get("optional"):
                    found.add((flow, step, key))
    assert found == OPTIONAL_ARGS


def test_a_bare_session_close_is_accepted_and_a_bare_send_input_is_not():
    for flow in ("run_session", "consumer_session"):
        turn = TurnDefinition.model_validate(
            compiled_flow(flow)["steps"]["plan_interaction"]["turn"]
        )
        close = json.dumps({"choice": "close"})
        send = json.dumps({"choice": "send_input"})
        assert _missing_menu_arg(turn, "close", close, {}) is None, flow
        assert _extract_menu_arg(turn, "close", close, {}) == "", flow
        assert _missing_menu_arg(turn, "send_input", send, {}) == "text", flow
