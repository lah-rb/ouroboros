"""agent/actions/cloud_escalation.py: the code_core boss call for pipeline actions, with a
provider-limit latch, a daily cap and per-purpose accounting (operator, 2026-10-12)."""

from __future__ import annotations

import asyncio
import json

from agent.actions import cloud_escalation as ce
from agent.effects.mock import MockEffects


def _run(fx, **kw):
    return asyncio.run(
        ce.escalate(
            fx, "judge this", purpose="screen", daily_cap=kw.pop("cap", 5), **kw
        )
    )


def test_a_call_goes_to_the_boss_model_and_is_counted():
    fx = MockEffects(inference_responses=["FIT: yes"])
    out = _run(fx)
    assert out.ok and out.text == "FIT: yes" and not out.limited
    call = [c for c in fx.calls if c.method == "run_inference"][0]
    assert call.args["config_overrides"]["model"] == "boss-sonnet"
    st = json.loads(fx._files[ce.STATE_PATH])
    assert sum(st["calls"]["screen"].values()) == 1


def test_a_limit_in_the_reply_is_not_a_verdict_and_latches_the_purpose():
    fx = MockEffects(
        inference_responses=["You've hit your usage limit. Resets at 5pm.", "FIT: yes"]
    )
    out = _run(fx)
    assert not out.ok and out.limited
    again = _run(fx)  # inside the cooldown: no call at all
    assert again.limited and again.skipped.startswith("latched")
    assert len([c for c in fx.calls if c.method == "run_inference"]) == 1
    # another purpose is not latched by this one
    other = asyncio.run(ce.escalate(fx, "x", purpose="cut_plan", daily_cap=5))
    assert other.ok


def test_a_long_answer_that_mentions_a_rate_limit_is_still_an_answer():
    body = (
        "FIT: no\nREASON: a thesis on API rate limit design for web services. "
        + "x" * 700
    )
    fx = MockEffects(inference_responses=[body])
    assert _run(fx).ok


def test_the_daily_cap_stops_calls():
    fx = MockEffects(inference_responses=["a", "b", "c"])
    assert _run(fx, cap=2).ok and _run(fx, cap=2).ok
    third = _run(fx, cap=2)
    assert third.limited and "daily cap" in third.skipped
