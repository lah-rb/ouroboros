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
from tests.conftest import compiled_flow, compiled_flows, entered_with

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
                            {
                                "type": "instruction",
                                "literal": "Next action?",
                                "required": True,
                            },
                            {"type": "options", "required": True},
                            {"type": "envelope", "required": True},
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
            flow_def=entered_with(
                _flow(retries), "planned_action", "planned_action_arg"
            ),
            inputs={"planned_action": "send_input", "planned_action_arg": previous},
            action_registry=build_action_registry(),
            effects=fx,
        )
    )


def test_a_reply_without_its_argument_is_rejected_and_retried():
    """The argument is published under `<publish_selection>_arg`, so the step
    after the menu need not reparse inference_response. The a85f381e trace
    showed why: diagnose_issue.pick_action replied
    `{"choice": "__run_command__", "command": "grep foo"}`, the runtime
    published only the choice, and execute_investigation_tool found no
    command and did nothing."""
    fx = _Replies({"choice": "send_input"}, {"choice": "send_input", "text": "north\n"})
    result = _run(fx)
    assert result.status == "sent"
    assert result.context["planned_action_arg"] == "north\n"
    assert len(fx.prompts) == 2
    # the retry's note names the choice and the argument it left out
    assert "'send_input'" in fx.prompts[1] and "'text'" in fx.prompts[1]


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


def _option_args() -> dict[tuple[str, str, str], dict]:
    """Every option in the compiled flows that declares an argument:
    (flow, step, option key) -> its ``arg``."""
    found = {}
    for flow, compiled in compiled_flows().items():
        for step, body in (compiled.get("steps") or {}).items():
            options = ((body.get("turn") or {}).get("response") or {}).get("options")
            for key, opt in (options or {}).items():
                if opt.get("arg"):
                    found[(flow, step, key)] = opt["arg"]
    return found


# Every menu turn of the compiled flows with an option that takes an
# argument: each option that declares a required argument rejects a reply
# without it, none rejects one with it, and an optional argument left out
# reads as "".
MENUS_WITH_ARGUMENTS = sorted({(flow, step) for flow, step, _ in _option_args()})


@pytest.mark.parametrize("flow, step", MENUS_WITH_ARGUMENTS)
def test_every_menu_requires_its_options_arguments(flow, step):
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
# A close's report follows in the same memoryful session. Every other declared
# argument is required, a proposal's path among them (operator, 2026-12-13).
OPTIONAL_ARGS = {
    ("run_session", "plan_interaction", "close"),
    ("consumer_session", "plan_interaction", "close"),
}


# The sessions' send_input carries its text: a reply without it resent the
# previous turn's input (lane h1), so the option must keep declaring it. A
# pick that names a file whose text the next turn gives (propose_fix,
# write_file) carries the path: the text is recorded or written under it.
REQUIRED_ARGS = {
    ("run_session", "plan_interaction", "send_input"): "text",
    ("consumer_session", "plan_interaction", "send_input"): "text",
    ("escalate", "work", "propose_fix"): "path",
    ("run_session", "plan_interaction", "write_file"): "path",
}


def test_only_the_listed_arguments_are_optional():
    args = _option_args()
    assert {k for k, arg in args.items() if arg.get("optional")} == OPTIONAL_ARGS
    for key, name in REQUIRED_ARGS.items():
        assert key in args and args[key]["name"] == name, key
        assert not args[key].get("optional"), key
