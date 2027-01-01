"""Stage S1a of the flow contract: nothing undeclared passes.

A step asks for the context keys it lists and the params it states, returns
the keys it lists, and a flow is handed the inputs it declares. Until now an
undeclared key was filtered out on the way in and merged on the way out, so a
missing declaration read as an empty value and nobody was told.
"""

from __future__ import annotations

import asyncio

from agent.effects.mock import MockEffects
from agent.models import FlowDefinition, StepInput, StepOutput
from agent.runtime import execute_flow


def _rule(target: str) -> dict:
    return {"type": "rule", "rules": [{"condition": "true", "transition": target}]}


def _flow(step: dict, **over) -> dict:
    """``dig`` runs ``step`` (action ``act``) and ends."""
    return {
        "flow": "dig",
        "context_tier": "session_task",
        "entry": "act",
        "steps": {
            "act": {"action": "act", "resolver": _rule("done"), **step},
            "done": {"action": "noop", "terminal": True, "status": "done"},
        },
        **over,
    }


async def _noop(step_input):
    return StepOutput()


def _run(flow: dict, act, inputs: dict | None = None, **actions):
    return asyncio.run(
        execute_flow(
            FlowDefinition.model_validate(flow),
            inputs or {},
            {"noop": _noop, "act": act, **actions},
            effects=MockEffects(),
        )
    )


# ── what a shared action asks ────────────────────────────────────────


def test_a_shared_action_asks_what_its_step_lists():
    asked = {}

    async def act(step_input):
        for key in ("depth", "made", "session_injections", "soil"):
            asked[key] = (step_input.declares(key), step_input.publishes(key))
        return StepOutput()

    _run(
        _flow(
            {
                "context": {"optional": ["depth"]},
                "pre_compute": [
                    {
                        "formatter": "value_text",
                        "output_key": "made",
                        "params": {"source": "x"},
                    }
                ],
                "publishes": ["soil"],
            }
        ),
        act,
    )
    assert asked == {
        "depth": (True, False),
        "made": (True, False),
        "session_injections": (True, True),
        "soil": (False, True),
    }


def test_an_input_built_by_hand_lists_nothing_and_refuses_nothing():
    made = StepInput(context={"depth": 1})
    assert made.declares("anything") and made.publishes("anything")
