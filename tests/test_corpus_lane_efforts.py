"""The corpus lanes' efforts reach the model (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md).

Until then no curate turn sent an effort: `_curate_turn` and `_session_text`
built their config with temperature and max_tokens only, so every review, pack
window and ambiguity grade served the server's default_effort (100 on
gemma-4-31b). These pin the wiring: an effort given is sent, none given sends
none, and each turn carries its own value.
"""

from __future__ import annotations

import json

import pytest

import agent.actions.curation_actions as CA
from agent.effects.mock import MockEffects
from tests.conftest import databank_files


def _sent(fx: MockEffects, method: str) -> list[dict]:
    return [c.args["config_overrides"] or {} for c in fx.calls_to(method)]


def test_turn_config_sends_an_effort_only_when_given():
    assert "effort" not in CA._turn_config(4096, None)
    assert CA._turn_config(4096, 0) == {
        "max_tokens": 4096,
        "temperature": "t*0.4",
        "effort": 0,
    }


@pytest.mark.asyncio
async def test_curate_turn_passes_its_effort_and_defaults_to_none():
    fx = MockEffects(inference_responses=["{}", "{}"])
    await CA._curate_turn(fx, "p", 100)
    await CA._curate_turn(fx, "p", 100, effort=10)
    first, second = _sent(fx, "run_inference")
    assert "effort" not in first, "callers that pass none keep today's request"
    assert second["effort"] == 10


@pytest.mark.asyncio
async def test_session_text_passes_its_effort_and_defaults_to_none():
    fx = MockEffects(inference_responses=["{}", "{}"])
    sid = await fx.start_inference_session({})
    await CA._session_text(fx, sid, "p", 1024)
    await CA._session_text(fx, sid, "p", 1024, effort=0)
    first, second = _sent(fx, "session_inference")
    assert "effort" not in first
    assert second["effort"] == 0


@pytest.mark.asyncio
async def test_the_ambiguity_review_grades_at_10():
    """The other turns' efforts are checked where they are sent: the drain's
    review and pack (test_curate_drain.py), the charter turns (test_charters.py)
    and the verdict re-ask (test_curation_actions.py)."""
    data = {"cells": [1.606, 1.729]}
    doc = "Distances: 1,606 1,729 1,664.\n"
    quality = CA.ambiguity_fields({}, CA.grounding_check(data, doc)["ambiguous"])
    assert quality["ambiguous_values"], "the fixture must flag a value"
    rec = {"paper_key": "p", "title": "T", "extraction_status": "extracted",
           "figure_count": 0, "review_status": "accepted", "pack_status": "packed",
           "dataset_path": "databank/dataset/p.json", "pack_quality": quality}  # fmt: skip
    fx = MockEffects(
        files={**databank_files([rec]), "databank/markdown/p.md": doc,
               "databank/dataset/p.json": json.dumps({"paper_key": "p", "data": data})},
        inference_responses=[json.dumps({"verdicts": [{"i": 0, "reading": "decimal"}]})],
    )  # fmt: skip
    CA._AMBIGUITY_DECLINED.discard("p")
    await CA.resolve_ambiguous_values(fx, "p")
    (grade,) = _sent(fx, "run_inference")
    assert grade["effort"] == 10
