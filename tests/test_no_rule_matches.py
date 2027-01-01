"""A step none of whose rules matches ends its flow with a flow error, which the
loop books as a failed cycle, not with an exception that ends the run."""

from __future__ import annotations

import asyncio

import pytest

from agent.errors import FlowRuntimeError
from agent.models import FlowDefinition, StepOutput
from agent.runtime import execute_flow


@pytest.mark.parametrize("condition", ["result.dug == true", "result.dug >"])
def test_no_rule_that_can_be_taken_is_a_flow_error(condition):
    async def act(step_input):
        return StepOutput(result={"dug": False})

    flow = FlowDefinition.model_validate(
        {
            "flow": "dig",
            "context_tier": "session_task",
            "entry": "act",
            "steps": {
                "act": {
                    "action": "act",
                    "resolver": {
                        "type": "rule",
                        "rules": [{"condition": condition, "transition": "done"}],
                    },
                },
                "done": {"action": "act", "terminal": True, "status": "done"},
            },
        }
    )
    with pytest.raises(FlowRuntimeError, match="act"):
        asyncio.run(execute_flow(flow, {}, {"act": act}))
