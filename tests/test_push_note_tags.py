"""Regression tests for action_push_note — tag handling and content filtering.

Motivating context: ``flows/code_core/file_ops.cue``'s ``report_bail`` step was
extended to include ``{$ref: "input.target_file_path", default: ""}`` in
its tags list so that bail notes become findable by per-file note
projections (``_filter_notes_for_file`` in ``agent/projections.py``).
When a bail runs on a flow that wasn't given a target file, the ``$ref``
resolves to the default empty string — which would otherwise leak into
``note.tags`` as ``""`` and quietly match every substring query.

``action_push_note`` drops empty-string tags at the boundary. These
tests lock that contract in.
"""

from __future__ import annotations

import pytest

from agent.actions.refinement_actions import action_push_note
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput


def _build_step_input(
    effects: MockEffects,
    *,
    context: dict | None = None,
    params: dict | None = None,
) -> StepInput:
    return StepInput(
        context=dict(context or {}),
        params=dict(params or {}),
        meta=FlowMeta(
            flow_name="file_ops",
            step_id="report_bail",
            attempt=1,
        ),
        effects=effects,
    )


#: (case, the tags a flow passes, the tags saved). Empty strings (a CUE $ref
#: with default "" that resolved to nothing) would match substring queries on
#: note.tags by accident; a real target_file_path ("engine.py") must survive
#: so _filter_notes_for_file can match on it, beside three other tags; a $ref
#: may resolve to a number or a bool: falsy values drop, the rest become text
#: so code that treats tags as str[] does not crash.
TAG_ROWS = [
    ("ref_default_empty", ["bail", "wrong_target", "unchanged", ""],
     ["bail", "wrong_target", "unchanged"]),
    ("file_path_kept", ["bail", "wrong_target", "unchanged", "engine.py"],
     ["bail", "wrong_target", "unchanged", "engine.py"]),
    ("mixed_types", ["real", 0, False, 42, "", None], ["real", "42"]),
]  # fmt: skip


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tags, saved", [r[1:] for r in TAG_ROWS], ids=[r[0] for r in TAG_ROWS]
)
async def test_push_note_saves_the_tags_a_reader_can_match(tags, saved):
    effects = MockEffects()
    step_input = _build_step_input(
        effects,
        context={"bail_reason": "This file has no relevant business logic"},
        params={
            "content_key": "bail_reason",
            "category": "approach_rejected",
            "tags": tags,
            "source_flow": "file_ops",
        },
    )

    output = await action_push_note(step_input)

    assert output.result.get("note_saved") is True
    (call,) = effects.calls_to("push_note")
    assert call.args["tags"] == saved


@pytest.mark.asyncio
async def test_push_note_empty_content_is_skipped():
    """If the content_key resolves to an empty/whitespace string,
    no note is saved and no effect is called. Locks in existing
    behavior so the new tag filter doesn't accidentally alter it."""
    effects = MockEffects()
    step_input = _build_step_input(
        effects,
        context={"bail_reason": "   "},
        params={
            "content_key": "bail_reason",
            "category": "approach_rejected",
            "tags": ["bail", "engine.py"],
            "source_flow": "file_ops",
        },
    )

    output = await action_push_note(step_input)

    assert output.result.get("note_saved") is False
    assert effects.call_count("push_note") == 0
