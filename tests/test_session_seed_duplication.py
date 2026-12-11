"""Pins a live hazard we chose to MEASURE before fixing (operator, 2026-08-05).

Four actions open a session with `static_prefix=<persona>` AND queue that
same persona at the head of the seed injection:

    diagnosis_session_actions.py:375 + :406
    router_actions.py:146          + :158
    escalation_actions.py:113      + :123
    interactive_actions.py:173     + :198

The stateless path strips a duplicated head (llmvp/core/inference.py:399).
The SESSION path does not — it renders `flow_static_prefix + prompt` with no
dedup — so on a flow-fork-enabled resident server the persona is in the token
stream twice, while on a plain server it appears once because start_session
ignores static_prefix.

SINCE 2026-12-11 THE DUPLICATION CANNOT HAPPEN: the session flow-fork went
with LLMVP's pool mode (the fork-drop plan's stage 3), so every server ignores
static_prefix in a session and the persona is read once. The agent-side shape
below is unchanged, and the tests keep it visible.

Removing the duplication changes what four flows feed the model, mid-campaign,
and no test covered it: MockEffects has recorded `_last_session_static_prefix`
and `_last_session_flow_key` all along (agent/effects/mock.py:429) and NOTHING
has ever read them. So these tests assert today's shape rather than the shape
we want — a later fix then shows up as a deliberate, visible edit to this file
instead of silent drift.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ACTIONS = Path(__file__).resolve().parent.parent / "agent" / "actions"

# (module, the NAME passed as static_prefix)
#
# interactive_actions moved from the constant OPERATOR_PERSONA to the local
# `_persona_text` on 2026-08-23, when the session persona became a per-call
# parameter (the consumer voice for the polish phase; every caller that passes
# nothing still resolves to the operator). What these tests actually protect is
# the INVARIANT, not the identifier: whatever is sent as static_prefix must be
# the same text the flow_key hashes, or a cache HIT can mean the pinned KV does
# not match the prefix being sent.
SEED_SITES = [
    ("diagnosis_session_actions", "SYSTEM_PROMPT"),
    ("router_actions", "SYSTEM_PROMPT"),
    ("escalation_actions", "SYSTEM_PROMPT"),
    ("interactive_actions", "_persona_text"),
]


@pytest.mark.parametrize("module,const", SEED_SITES, ids=[m for m, _ in SEED_SITES])
def test_the_persona_is_both_static_prefix_and_seed_head(module, const):
    """Today's shape: passed as static_prefix AND placed in the seed."""
    src = (ACTIONS / f"{module}.py").read_text()
    assert re.search(rf"static_prefix\s*=\s*{const}\b", src), (
        f"{module} no longer passes {const} as static_prefix — if that was "
        f"the intended fix, update this file's docstring too"
    )
    # Two seeding shapes in the tree: a list whose head is the constant
    # (diagnose/router/escalate) and an f-string that opens with it
    # (interact). Both put the persona first in the queued injection.
    seeded = (
        re.search(rf"\[\s*{const}\s*,", src)
        or re.search(rf"parts\s*(?::[^=]*)?=\s*\[\s*{const}\b", src)
        or re.search(rf'f"\{{{const}\}}', src)
    )
    assert seeded, (
        f"{module} no longer seeds {const} at the head — that is the "
        f"duplication fix; it changes model input, so record the decision"
    )


@pytest.mark.parametrize("module,const", SEED_SITES, ids=[m for m, _ in SEED_SITES])
def test_the_flow_key_is_keyed_on_the_persona_text(module, const):
    """md5 of the text, so editing the persona invalidates the KV pin
    instead of silently reusing one built from the old bytes."""
    src = (ACTIONS / f"{module}.py").read_text()
    assert re.search(rf"md5\(\s*{const}\.encode", src), (
        f"{module} no longer keys its flow_key on md5({const}) — a cache HIT "
        f"could then mean the pinned KV does NOT match the prefix being sent"
    )


def test_no_session_path_renders_the_static_prefix():
    """The asymmetry is gone with the session flow-fork (2026-12-11): it was
    the one session path that rendered ``flow_static_prefix + prompt``, and
    without a dedup the persona was read twice there. If a session path ever
    renders the prefix again, the duplication is back: dedup it first."""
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
