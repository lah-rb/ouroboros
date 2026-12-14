"""The session persona heads each session's seed turn, once.

Four actions open a memoryful session and queue their persona at the head of
the seed injection (diagnosis, router, escalation, interactive). The session
itself carries no persona prefix: the session flow-fork that pinned one went
with LLMVP's pool mode, and no session path renders a static prefix, so the
persona is in the token stream exactly once.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from agent.effects.mock import MockEffects
from agent.models import StepInput

# (module, its session-opening action, the persona it seeds, the step's
# params). interactive_actions' persona is a per-call parameter (the consumer
# voice for the polish phase); a call that names none seeds the operator.
SEED_SITES = {
    "diagnosis": (
        "diagnosis_session_actions",
        "action_start_diagnosis_session",
        "SYSTEM_PROMPT",
        {},
    ),
    "router": ("router_actions", "action_open_router_session", "SYSTEM_PROMPT", {}),
    "escalation": (
        "escalation_actions",
        "action_open_escalation_session",
        "SYSTEM_PROMPT",
        {},
    ),
    "interactive": (
        "interactive_actions",
        "action_start_interactive_session",
        "OPERATOR_PERSONA",
        {"session_goal": "Build a warrior at my_warrior.red and verify it wins."},
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("site", list(SEED_SITES))
async def test_the_persona_heads_the_seed_once(site):
    """Runs the action that opens the session. (This used to search each
    module's source with regular expressions, which a list built another way
    would fail and a `[SYSTEM_PROMPT, ...]` that is not the seed would pass,
    the 2026-12-13 audit.)"""
    module_name, action_name, persona_name, params = SEED_SITES[site]
    module = importlib.import_module(f"agent.actions.{module_name}")
    persona = getattr(module, persona_name)
    assert persona.strip(), f"{module_name}.{persona_name} is empty"
    effects = MockEffects()
    effects._state["mcp_tool_responses"] = {"create_session": {"session_id": "pty"}}

    out = await getattr(module, action_name)(
        StepInput(params=params, context={}, effects=effects)
    )

    queued = out.context_updates.get("session_injections") or []
    assert queued, f"{action_name} queued no seed"
    assert queued[0].startswith(persona), f"{action_name}: the persona is not first"
    assert sum(q.count(persona) for q in queued) == 1


def test_no_session_path_renders_the_static_prefix():
    """The session flow-fork was the one session path that rendered
    ``flow_static_prefix + prompt``; without a dedup the persona was read
    twice there. If a session path ever renders the prefix again, dedup it
    first."""
    sm = (
        Path(__file__).resolve().parent.parent / "llmvp" / "core" / "session_manager.py"
    ).read_text()
    tree = ast.parse(sm)
    names = {
        n.name
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "_resident_session_flow_fork" not in names
    reads = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute)
        and n.attr == "flow_static_prefix"
        and isinstance(n.ctx, ast.Load)
    ]
    assert not reads, "a session path reads flow_static_prefix again"
