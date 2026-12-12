"""The session persona heads each session's seed turn, once.

Four actions open a memoryful session and queue their persona at the head of
the seed injection (diagnosis, router, escalation, interactive). The session
itself carries no persona prefix: the session flow-fork that pinned one went
with LLMVP's pool mode, and no session path renders a static prefix, so the
persona is in the token stream exactly once.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ACTIONS = Path(__file__).resolve().parent.parent / "agent" / "actions"

# (module, the NAME of the persona text it seeds)
#
# interactive_actions' persona is the local `_persona_text`: a per-call
# parameter (the consumer voice for the polish phase; every caller that passes
# nothing still resolves to the operator).
SEED_SITES = [
    ("diagnosis_session_actions", "SYSTEM_PROMPT"),
    ("router_actions", "SYSTEM_PROMPT"),
    ("escalation_actions", "SYSTEM_PROMPT"),
    ("interactive_actions", "_persona_text"),
]


@pytest.mark.parametrize("module,const", SEED_SITES, ids=[m for m, _ in SEED_SITES])
def test_the_persona_heads_the_seed(module, const):
    src = (ACTIONS / f"{module}.py").read_text()
    # Two seeding shapes in the tree: a list whose head is the constant
    # (diagnose/router/escalate) and an f-string that opens with it
    # (interact). Both put the persona first in the queued injection.
    seeded = (
        re.search(rf"\[\s*{const}\s*,", src)
        or re.search(rf"parts\s*(?::[^=]*)?=\s*\[\s*{const}\b", src)
        or re.search(rf'f"\{{{const}\}}', src)
    )
    assert seeded, f"{module} no longer seeds {const} at the head of the session"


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
