"""A menu reply's argument is that turn's own.

menu_compound replies are `{"choice": "<key>", "<arg_name>": "<value>"}`; the
runtime publishes the choice under `publish_selection` and the argument under
`<publish_selection>_arg`. A reply that left the argument out published no
`_arg`, so the PREVIOUS turn's value stayed in the context: a send_input with
no text resent the last input (lane h1's finding). Now a reply that omits its
option's argument is rejected (the menu-rejection note and the retry), an
option with no argument clears the key, and an explicit empty string is a
value (a bare Enter).
"""

from __future__ import annotations

import asyncio
import json

import pytest

from agent.effects.protocol import InferenceResult
from agent.models import FlowDefinition, TurnDefinition
from agent.runtime import _missing_menu_arg, execute_flow
from tests.conftest import compiled_flow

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


# Every menu_compound turn of the flows code_core runs: each option that
# declares an argument rejects a reply without it, and none rejects one with it.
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
    with_arg = {k: o.arg.name for k, o in options.items() if o.arg is not None}
    assert with_arg, f"{flow}.{step} has no option with an argument"
    for key, name in with_arg.items():
        bare = json.dumps({"choice": key})
        full = json.dumps({"choice": key, name: "x"})
        assert _missing_menu_arg(turn, key, bare, {}) == name, (flow, step, key)
        assert _missing_menu_arg(turn, key, full, {}) is None, (flow, step, key)
    for key in set(options) - set(with_arg):
        assert _missing_menu_arg(turn, key, json.dumps({"choice": key}), {}) is None
