"""The localizer names a place and leaves the change out (a cut reply): the
change the diagnosis asked for stands, or the patch is told nothing to change."""

from __future__ import annotations

import pytest

from agent.actions.frame_actions import action_localize_fix_target
from agent.effects.mock import MockEffects
from agent.models import StepInput


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "said, change",
    [("", "Count the spare key."), ("Count it twice.", "Count it twice.")],
)
async def test_the_diagnosed_change_stands_in(said, change):
    reply = f'{{"target_symbol": "count", "scope": "symbol", "change_spec": "{said}"}}'
    given = StepInput(
        context={
            "symbol_table": [{"name": "count", "kind": "function"}],
            "target_file": {"content": "def count(): return 1\n"},
        },
        params={
            "target_file_path": "keys.py",
            "named_target": "the spare key",
            "change_spec": "Count the spare key.",
        },
        effects=MockEffects(inference_responses=[reply]),
    )
    out = await action_localize_fix_target(given)
    assert out.result["localized_symbol_in_ast"]
    assert out.context_updates["localized_change_spec"] == change
