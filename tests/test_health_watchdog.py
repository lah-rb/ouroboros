"""Inference health watchdog — the only bound on a hanging request.

Agent inference runs with `httpx timeout=None`. That is deliberate (a long
prefill on a big prompt is not an error), but it means the watchdog is the
ONLY thing that can end a wedged request. 237 consecutive lines of it were
uncovered — the classic "only runs when something is already going wrong"
path, where nobody exercises it by hand.

BOTH failure directions are expensive, which is why each decision needs
pinning rather than just "it cancels eventually":

* too AGGRESSIVE — the 2026-07-23 incident recorded in the source: a fixed
  300s eval cancel discarded NINE completed generations at 90%+, and each
  cancel briefly wedged the single instance for the retry. Dense mistral
  prefills ~45 tok/s, so a 15k prompt legitimately needs ~335s.
* too LAX — an infinite hang. Nothing else is watching.

Enabled by two changes in agent/effects/inference.py: the watchdog was a
NESTED CLOSURE (unreachable from a test) and is now a method, and its three
timing constants were function-local (unshrinkable) and are now instance
attributes, which is what TESTING.md already asks for. Tests drive the real
decision loop with scripted health payloads through the `_poll_health` seam —
no HTTP, no server.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.effects.inference import InferenceEffect
from tests.conftest import run_watchdog, watchdog_effects


def _gen(**kw):
    """A generating-health payload with sane defaults."""
    base = {
        "generationActive": True,
        "tokensGenerated": 10,
        "secondsSinceLastToken": 0,
        "generationPhase": "generating",
        "promptTokens": 100,
        "elapsedSeconds": 5,
    }
    base.update(kw)
    return base


# ── decision 1: runaway token ceiling ─────────────────────────────────────


@pytest.mark.asyncio
async def test_cancels_a_runaway_generation_past_the_ceiling():
    """Tokens still ADVANCING, so stall detection can never fire on this —
    a repetition loop is only catchable by the ceiling."""
    fx = watchdog_effects([_gen(tokensGenerated=9999)])
    assert await run_watchdog(fx, ceiling=500) is True


@pytest.mark.asyncio
async def test_does_not_cancel_below_the_ceiling():
    fx = watchdog_effects([_gen(tokensGenerated=100)])
    assert await run_watchdog(fx, ceiling=500) is False


@pytest.mark.asyncio
async def test_no_ceiling_means_no_runaway_cancel():
    """A request type without a ceiling must not inherit one."""
    fx = watchdog_effects([_gen(tokensGenerated=10**6)])
    assert await run_watchdog(fx, ceiling=None) is False


# ── decision 2: eval phase stuck ──────────────────────────────────────────


def _eval(elapsed, **kw):
    """A health payload of a request still evaluating its prompt."""
    return _gen(generationPhase="eval", tokensGenerated=0, elapsedSeconds=elapsed, **kw)


# The limits below are not the knob's default (300 s): until 2026-12-13 the
# watchdog read only OURO_EVAL_STUCK_S and ignored _watchdog_eval_stuck_s, the
# override its comment documents, and these tests set 300 and passed by the
# coincidence (the 2026-12-13 audit).


@pytest.mark.asyncio
async def test_cancels_when_eval_exceeds_the_limit():
    fx = watchdog_effects([_eval(150)], eval_stuck=100)
    assert await run_watchdog(fx) is True


@pytest.mark.asyncio
async def test_slow_eval_under_the_limit_is_left_alone():
    """The 2026-07-23 incident direction: a legitimately slow prefill must
    NOT be cancelled."""
    fx = watchdog_effects([_eval(400)], eval_stuck=1000)
    assert await run_watchdog(fx) is False


@pytest.mark.asyncio
async def test_without_an_override_the_knob_is_the_limit(monkeypatch):
    monkeypatch.setenv("OURO_EVAL_STUCK_S", "100")
    assert await run_watchdog(watchdog_effects([_eval(150)])) is True
    monkeypatch.setenv("OURO_EVAL_STUCK_S", "1000")
    assert await run_watchdog(watchdog_effects([_eval(400)])) is False


@pytest.mark.asyncio
async def test_server_advertised_expected_eval_raises_the_limit():
    """When the server offers expectedEvalSeconds (its measured worst case for
    THIS prompt), it gets 2x headroom — the server owns model-speed knowledge.
    400s elapsed would trip the 100s limit but must not trip 2 x 250s."""
    fx = watchdog_effects([_eval(400, expectedEvalSeconds=250)], eval_stuck=100)
    assert await run_watchdog(fx) is False


# ── decision 3: token stall ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_cancels_when_tokens_stop_advancing():
    """Same token count twice AND the server confirms the stall."""
    stalled = _gen(tokensGenerated=42, secondsSinceLastToken=120)
    fx = watchdog_effects([stalled, stalled])
    assert await run_watchdog(fx) is True


@pytest.mark.asyncio
async def test_advancing_tokens_reset_the_stall_tracking():
    """A slow but live generation must survive indefinitely."""
    fx = watchdog_effects(
        [_gen(tokensGenerated=n, secondsSinceLastToken=1) for n in (10, 20, 30, 40)]
    )
    assert await run_watchdog(fx) is False


@pytest.mark.asyncio
async def test_stall_below_threshold_does_not_cancel():
    stalled = _gen(tokensGenerated=42, secondsSinceLastToken=5)
    fx = watchdog_effects([stalled, stalled])
    assert await run_watchdog(fx) is False


# ── decision 4: finish, and the degradation paths ─────────────────────────


@pytest.mark.asyncio
async def test_returns_quietly_once_generation_finishes():
    """Not a cancel: the watchdog stands down and lets the request land."""
    fx = watchdog_effects(
        [_gen(tokensGenerated=10), {"generationActive": False, "tokensGenerated": 10}]
    )
    assert await run_watchdog(fx) is False


@pytest.mark.asyncio
async def test_a_failing_health_poll_never_kills_the_request():
    """A health-check error is OUR problem, not the generation's — killing a
    healthy request over it would be the worst possible trade."""
    fx = InferenceEffect(endpoint="http://unused")
    fx._watchdog_grace_s = 0
    fx._watchdog_poll_s = 0

    async def _boom(query):
        raise RuntimeError("health endpoint down")

    fx._poll_health = _boom  # type: ignore[method-assign]
    assert await run_watchdog(fx) is False


@pytest.mark.asyncio
async def test_empty_health_keeps_the_watchdog_polling():
    """An empty health payload is no verdict: the watchdog keeps polling — a
    silent no-op watchdog is an unbounded request."""
    fx = watchdog_effects([{}, {}, _gen(tokensGenerated=5)])
    await run_watchdog(fx, turns=10)
    assert fx.polls == 10, "watchdog stopped polling after an empty health payload"


@pytest.mark.asyncio
async def test_a_cancel_of_the_caller_propagates_and_is_no_watchdog_abort():
    """A pool stop cancels the lane's task mid-request. Read as the watchdog's
    abort, it was swallowed and the unit went on (2026-10-16)."""
    from agent.effects.inference import InferenceEffect

    fx = InferenceEffect(endpoint="http://unused")
    started = asyncio.Event()

    class _C:
        async def post(self, *a, **kw):
            started.set()
            await asyncio.Event().wait()

    async def quiet_watchdog(task, ceiling, request_id=None):
        await asyncio.Event().wait()

    fx._health_watchdog = quiet_watchdog  # type: ignore[method-assign]
    caller = asyncio.create_task(
        fx._request_once_with_watchdog(_C(), {"query": "q", "variables": {}})
    )
    await started.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller

    # ...while the watchdog's own cancel of the request is still an abort result
    async def cancelling_watchdog(task, ceiling, request_id=None):
        await started.wait()
        task.cancel()

    started.clear()
    fx._health_watchdog = cancelling_watchdog  # type: ignore[method-assign]
    res = await fx._request_once_with_watchdog(_C(), {"query": "q", "variables": {}})
    assert "watchdog" in (res.error or "")
