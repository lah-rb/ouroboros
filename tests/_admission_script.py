"""The goal admission step answered from a script: what the model replies on each
proposal, by the words its request shows it."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable

from agent.actions.admission_actions import action_admit_proposals
from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult
from agent.models import FlowMeta, StepInput, StepOutput

NEW = {"about": "a", "verdict": "new", "why": "It is another behaviour."}

_LISTED = re.compile(r"^- (\S+) \((?:functional|quality), ", re.M)
#: The first goal shown in full: its id, and the line after it, its sentence.
_IN_FULL = re.compile(r"^=== GOAL (\S+) [^\n]*\n([^\n]+)", re.M)


def proposal_of(prompt: str) -> str:
    """The part of a request that shows what is proposed."""
    return prompt.split("## The proposal\n", 1)[1].split("\n## The ", 1)[0]


def verdict_on_first(verdict: str, **fields: str | None) -> Callable[[str], dict]:
    """A verdict naming the goal the request shows first, and quoting its sentence."""
    if verdict == "same":
        fields = {"failing": None, **fields}

    def reply(prompt: str) -> dict:
        goal, sentence = _IN_FULL.search(prompt).groups()
        named = {"goal": goal, "requirement": sentence}
        return {"about": "a", "verdict": verdict, **named, **fields}

    return reply


class AdmissionScript(MockEffects):
    """``replies``: words of a proposal -> the decision on it: the reply, a function of
    the prompt, or a list of replies one an asking. A proposal no words match is new.
    The first turn names the goal whose list line holds ``near`` (words of the proposal
    -> words of the goal), else the first listed."""

    def __init__(self, replies=None, near=None, **kw):
        super().__init__(**kw)
        self.replies = dict(replies or {})
        self.near = near or {}
        self.asked: list[str] = []

    async def run_inference(self, prompt, *a, static_prefix="", **kw):
        if "## The proposal\n" not in prompt:
            return await super().run_inference(prompt, *a, **kw)
        self.asked.append(prompt)
        reply = self._reply(prompt)
        if isinstance(reply, InferenceResult):
            return reply
        text = reply if isinstance(reply, str) else json.dumps(reply)
        return InferenceResult(text=text, tokens_generated=1)

    def _reply(self, prompt: str):
        shown = proposal_of(prompt)
        if "## The goals the project has\n" in prompt:
            for words, goal in self.near.items():
                if words in shown:
                    line = next(
                        x for x in prompt.splitlines() if _LISTED.match(x) and goal in x
                    )
                    return {"candidates": [_LISTED.match(line).group(1)]}
            return {"candidates": [_LISTED.search(prompt).group(1)]}
        for words, reply in self.replies.items():
            if words in shown:
                if isinstance(reply, list):
                    reply = reply.pop(0)
                return reply(prompt) if callable(reply) else reply
        return NEW


def step_input(mission, effects, **context) -> StepInput:
    return StepInput(
        context={"mission": mission, **context},
        params={},
        meta=FlowMeta(flow_name="mission_control", step_id="s"),
        effects=effects,
    )


def admit(mission, effects=None) -> StepOutput:
    """Run the admission step on what waits; every proposal is new without a script."""
    effects = effects or AdmissionScript(mission=mission)
    return asyncio.run(action_admit_proposals(step_input(mission, effects)))


def then_admitted(action):
    """``action``, and after it the admission of what it proposed, each as new: for a
    test of what a step proposes that is not about the comparison."""

    async def run(given: StepInput) -> StepOutput:
        out = await action(given)
        mission = given.context.get("mission")
        if mission is not None:
            effects = AdmissionScript(mission=mission)
            await action_admit_proposals(step_input(mission, effects))
        return out

    return run
