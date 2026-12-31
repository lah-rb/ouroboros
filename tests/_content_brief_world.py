"""One tea guide, planned by a fake model: what the content-brief tools' tests share."""

from __future__ import annotations

import json

from agent.effects.mock import MockEffects
from agent.effects.protocol import InferenceResult

OBJECTIVE = "Build a tea guide with at least five teas."

DESIGN = {
    "execution": {"run_command": "python main.py", "import_scheme": "flat"},
    "modules": [
        {
            "file": "timer.py",
            "responsibility": "Steeps a tea; warns after 4 minutes. Knows Night Shift.",
            "defines": ["SteepTimer"],
            "imports_from": {},
        }
    ],
    "interfaces": [],
    "data_shapes": [
        {
            "file": "teas.yaml",
            "consumed_by": "timer.py",
            "structure": "teas: list of {id: str, name: str, steep_seconds: int}",
            "example": "teas:\n  - id: night_shift\n    name: Night Shift\n"
            "    steep_seconds: 240\n  - id: silver_needle\n    name: Silver Needle\n"
            "    steep_seconds: 300\n",
        }
    ],
    "state_shapes": [
        {"name": "Shelf.opened", "owner": "timer.py", "structure": "{tea_id: int}"}
    ],
    "notes": "Small.",
}
DECISIONS = [
    {"idea": "Silver Needle", "decision": "kept", "owner": "teas.yaml"},
    {"idea": "Bitter warnings", "decision": "declined", "reason": "no clock"},
]
BRIEF = "Night Shift steeps for 180 seconds. The guide adds Harbour Fog."
RECONCILED = "Silver Needle is pale. `night_shift` is sold to bakers."
CONCEPT = "The guide sells Silver Needle and Harbour Fog."


def fake_reply(prompt: str) -> str:
    """The fake model: told apart by the texts the calls are built from."""
    if "## Content Concept" in prompt:
        return json.dumps({**DESIGN, "concept_decisions": DECISIONS})
    if "FROM THE CONCEPT" in prompt:
        return json.dumps({"briefs": {"teas.yaml": RECONCILED}, "proposals": []})
    if '"proposals"' in prompt:
        return json.dumps(
            {
                "briefs": {"teas.yaml": BRIEF + " It suits bakers."},
                "proposals": [{"idea": "Hard water", "needs": "a water setting"}],
            }
        )
    if "CONTENT CONCEPT" in prompt:
        return CONCEPT
    if "CONTENT BRIEF" in prompt:
        return json.dumps({"teas.yaml": BRIEF})
    return json.dumps(DESIGN)


class FakeEndpoint:
    """InferenceEffect's surface as the tool uses it."""

    def __init__(self, reply=fake_reply, served: str = "fake-model") -> None:
        self.calls: list[dict] = []
        self._reply = reply
        self._served = served

    async def active_model(self) -> str:
        return self._served

    async def run_inference(
        self, prompt, config_overrides=None, static_prefix=None, flow_key=None
    ) -> InferenceResult:
        whole = (static_prefix or "") + prompt
        self.calls.append({"prompt": whole, "config": config_overrides})
        out = self._reply(whole)
        if isinstance(out, InferenceResult):
            return out
        return InferenceResult(
            text=out,
            tokens_generated=30,
            generated_tokens=30,
            reasoning_tokens=10,
            request_id=f"r{len(self.calls)}",
        )


class Capture(MockEffects):
    """Keeps whole requests (MockEffects shortens the prompts it records)."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.requests: list[dict] = []

    async def run_inference(self, prompt, config_overrides=None, **kw):
        self.requests.append(
            {"prompt": prompt, "config_overrides": config_overrides, **kw}
        )
        return await super().run_inference(prompt, config_overrides)
