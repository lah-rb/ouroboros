"""The corpus lanes' efforts reach the model (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md).

Until then no curate turn sent an effort: `_curate_turn` and `_session_text`
built their config with temperature and max_tokens only, so every review, pack
window and ambiguity grade served the server's default_effort (100 on
gemma-4-31b). These pin the wiring: an effort given is sent, none given sends
none, and the curate drain's review and pack turns carry their own values.
"""

from __future__ import annotations

import json

import pytest

import agent.actions.curation_actions as CA
from agent.actions.curation_actions import action_curate_drain_batch
from agent.actions.synth_actions import DEFAULTS as SYNTH_DEFAULTS
from agent.effects.mock import MockEffects
from tests.test_curate_drain import (
    _bank_files,
    _clear_state,
    _rec,
    _si,
    _three_section_doc,
)


def _sent(fx: MockEffects, method: str) -> list[dict]:
    return [c.args["config_overrides"] or {} for c in fx.calls_to(method)]


def test_the_curate_efforts_are_the_approved_values():
    assert (CA._REVIEW_EFFORT, CA._CHARTER_EFFORT, CA._PACK_EFFORT) == (10, 0, 0)
    assert (CA._AMBIGUITY_EFFORT, CA._REASK_EFFORT) == (10, 0)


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
async def test_the_drain_reviews_at_10_and_packs_at_0(monkeypatch):
    _clear_state()
    monkeypatch.delenv("OUROBOROS_PACK_WINDOW_TOKENS", raising=False)
    fx = MockEffects(
        files=_bank_files([_rec("p1")], {"p1": _three_section_doc()}),
        pool_health={"kvPoolTokens": 65536},
        inference_responses=[
            json.dumps({"verdict": "accept", "summary": "ok", "issues": []}),
            json.dumps({"laser_nm": 532, "raman_peak_wavenumber_cm-1": [465, 1091]}),
        ],
    )
    out = await action_curate_drain_batch(_si(fx))
    assert out.result["attempted"] == 1
    review, pack = _sent(fx, "run_inference")[:2]
    assert (review["max_tokens"], review["effort"]) == (4096, 10)
    assert (pack["max_tokens"], pack["effort"]) == (8192, 0)
    _clear_state()


def test_synth_units_default_to_a_glance():
    assert SYNTH_DEFAULTS["effort"] == 10
