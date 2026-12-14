"""The watchdog acts on ITS request's numbers, and relays the server's verdict.

WHY THIS EXISTS. On 2026-07-28 a qwen3.6-35b arm lost 28 of its 61 minutes to
the health watchdog. Seven cancels; ONE was a real long generation and six were
requests that had produced nothing at all.

The generation tracker is a single-slot singleton, and health published
``tokensGenerated`` / ``generationActive`` without ever saying WHOSE. So when a
cancelled batch kept decoding server-side, every request queued behind it polled
health, read the orphan's counter, and killed itself — ``52,120`` reported
identically four times in a row, then ``54,250``. The run log line
``Content batch: 0/4 data files in 60s`` is four of those, 60s being exactly the
watchdog grace period: they burned their grace waiting in the queue and then
judged themselves on the first poll they got.

The one real cancel was worse. That generation was 57,003 tokens — ~46k of
chain-of-thought followed by a complete, correct eleven-file batch. It was
cancelled at 49,987 against a blind 49,152 ceiling, 200 seconds before the
server delivered the artifact. Nobody received it.

The ceiling was written for the Qwen3-Next repetition hang. LLMVP now catches
that itself, better: RepetitionGuard aborts token-level collapse within tens of
tokens and the long-cycle guard catches paragraph orbits every ~2k tokens, both
naming a reason and dumping the specimen. So the watchdog's job is liveness —
"has the server stopped making progress on MY request" — and content judgement
belongs to the server, whose verdict it now carries out to the flow instead of
approximating with a token count.

The numbers in these tests are the real ones from that run.
"""

from __future__ import annotations

import logging

import pytest

from agent.effects.inference import (
    COMPLETION_RUNAWAY_TOKEN_CEILING,
    InferenceEffect,
    _request_identity,
)
from agent.effects.protocol import FailureKind
from tests.conftest import run_watchdog, watchdog_effects

MINE = "ouro-mine"
THEIRS = "ouro-someone-else"


def _gen(**kw):
    """A generating-health payload that CARRIES IDENTITY (the new server)."""
    base = {
        "generationActive": True,
        "tokensGenerated": 10,
        "secondsSinceLastToken": 0,
        "generationPhase": "generating",
        "promptTokens": 100,
        "elapsedSeconds": 5,
        "requestId": MINE,
        "thinkingComplete": False,
        "engineActiveStreams": 1,
    }
    base.update(kw)
    return base


# ── the six collateral cancels ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_another_requests_runaway_does_not_cancel_mine():
    """THE bug. Health describes someone else's generation, 52,120 tokens deep
    — past the old ceiling — while my request has generated nothing. Six
    requests died this way in one run."""
    fx = watchdog_effects([_gen(requestId=THEIRS, tokensGenerated=52_120)])
    cancelled = await run_watchdog(
        fx, ceiling=COMPLETION_RUNAWAY_TOKEN_CEILING, request_id=MINE
    )
    assert cancelled is False


@pytest.mark.asyncio
async def test_another_requests_stall_does_not_cancel_mine():
    """A stalled neighbour is not evidence about my request either."""
    stalled = _gen(requestId=THEIRS, tokensGenerated=42, secondsSinceLastToken=600)
    fx = watchdog_effects([stalled, stalled, stalled])
    assert await run_watchdog(fx, request_id=MINE) is False


@pytest.mark.asyncio
async def test_queueing_behind_another_request_does_not_start_my_stall_clock():
    """The 60,027 ms cancels: a queued request used to burn its grace period
    waiting for the instance, then judge itself on its first poll. Time spent
    unidentified must not count toward MY stall."""
    theirs = _gen(requestId=THEIRS, tokensGenerated=9_000, secondsSinceLastToken=900)
    mine_live = _gen(requestId=MINE, tokensGenerated=5, secondsSinceLastToken=1)
    fx = watchdog_effects([theirs, theirs, theirs, mine_live])
    assert await run_watchdog(fx, request_id=MINE) is False
    assert fx.polls >= 4, "watchdog stopped polling while queued"


@pytest.mark.asyncio
async def test_an_interleaved_foreign_poll_does_not_re_arm_my_stall_tracking():
    """The near-miss. Skipping a foreign snapshot must not RESET our stall
    state: `tokens > last_token_count` is how the loop decides the generation
    is advancing, so resetting the count to -1 makes the next matched poll take
    the advancing branch unconditionally and never look at the stall. A real
    stall would then be masked for as long as another request kept appearing.
    """
    mine_stalled = _gen(tokensGenerated=42, secondsSinceLastToken=120)
    theirs = _gen(requestId=THEIRS, tokensGenerated=9_000)
    # ALTERNATING, and ending on theirs (the helper repeats the last payload
    # forever). A reset would re-arm on every foreign poll, so the stall would
    # never be reached — whereas a single interleave only DELAYS the cancel by
    # one poll and would let the bug through.
    fx = watchdog_effects([mine_stalled, theirs] * 3)
    assert await run_watchdog(fx, request_id=MINE) is True


# ── the one real cancel: a long generation is not a runaway ───────────────


@pytest.mark.asyncio
async def test_my_long_generation_past_the_ceiling_is_not_cancelled(caplog):
    """57,003 tokens, identified as mine, server guards silent. The server owns
    the degeneration verdict and has not called this degenerate — so it is a
    long generation, not a loop. Cancelling it discarded eleven complete
    files."""
    fx = watchdog_effects([_gen(tokensGenerated=57_003, thinkingComplete=False)])
    with caplog.at_level(logging.WARNING):
        cancelled = await run_watchdog(
            fx, ceiling=COMPLETION_RUNAWAY_TOKEN_CEILING, request_id=MINE
        )
    assert cancelled is False
    assert "NOT " in caplog.text and "cancelling" in caplog.text, (
        "crossing the advisory ceiling must still be VISIBLE in the run log — "
        "silently ignoring it trades one blind spot for another"
    )


@pytest.mark.asyncio
async def test_the_advisory_is_logged_once_not_every_poll():
    """A 25-minute generation polls ~50 times. One line, not fifty."""
    fx = watchdog_effects([_gen(tokensGenerated=57_000 + n) for n in range(6)])
    records = []
    handler = logging.Handler()
    handler.emit = records.append  # type: ignore[method-assign]
    logger = logging.getLogger("agent.effects.inference")
    logger.addHandler(handler)
    try:
        await run_watchdog(
            fx, ceiling=COMPLETION_RUNAWAY_TOKEN_CEILING, request_id=MINE
        )
    finally:
        logger.removeHandler(handler)
    advisories = [r for r in records if "advisory ceiling" in r.getMessage()]
    assert len(advisories) == 1, f"expected one advisory, got {len(advisories)}"


# ── liveness still bites, on MY numbers ──────────────────────────────────


@pytest.mark.asyncio
async def test_my_stalled_generation_is_still_cancelled():
    """The watchdog's irreducible job: a wedged server cannot report its own
    death, so nothing server-side can replace this."""
    stalled = _gen(tokensGenerated=42, secondsSinceLastToken=120)
    fx = watchdog_effects([stalled, stalled])
    assert await run_watchdog(fx, request_id=MINE) is True


@pytest.mark.asyncio
async def test_my_stuck_eval_is_still_cancelled():
    """Its limit (100 s) is not the knob's default, so the test sees whether
    the watchdog reads the limit it was given (2026-12-13)."""
    fx = watchdog_effects(
        [_gen(generationPhase="eval", tokensGenerated=0, elapsedSeconds=150)],
        eval_stuck=100,
    )
    assert await run_watchdog(fx, request_id=MINE) is True


@pytest.mark.asyncio
async def test_my_slow_but_advancing_generation_survives():
    fx = watchdog_effects(
        [
            _gen(tokensGenerated=n, secondsSinceLastToken=1)
            for n in (10, 5_000, 20_000, 45_000)
        ]
    )
    assert await run_watchdog(fx, request_id=MINE) is False


# ── batched mode: the numbers belong to no single request ────────────────


@pytest.mark.asyncio
async def test_batched_blend_is_not_treated_as_mine():
    """Every interleaved start() resets the shared
    status, so with >1 stream live the counter belongs to no one request (see
    GenerationTracker.finish's quiet=True note). The batched engine owns
    per-stream abandonment and force-windowing, so staying quiet loses nothing
    — but acting on a blended stall would kill a healthy stream."""
    blended = _gen(
        tokensGenerated=42,
        secondsSinceLastToken=600,
        engineActiveStreams=4,
    )
    fx = watchdog_effects([blended, blended, blended])
    assert await run_watchdog(fx, request_id=MINE) is False


@pytest.mark.asyncio
async def test_batched_with_a_single_stream_is_still_mine():
    """One stream in batched mode is not a blend — the shared status is
    accurate and the stall must still be caught."""
    stalled = _gen(
        tokensGenerated=42,
        secondsSinceLastToken=600,
        engineActiveStreams=1,
    )
    fx = watchdog_effects([stalled, stalled])
    assert await run_watchdog(fx, request_id=MINE) is True


# ── fallback: no identity available means the old heuristic ──────────────


@pytest.mark.asyncio
async def test_no_request_id_of_our_own_keeps_the_token_ceiling():
    """Identity works only if BOTH sides have one. With nothing to match on we
    must not silently match everything."""
    fx = watchdog_effects([_gen(requestId=THEIRS, tokensGenerated=60_000)])
    assert await run_watchdog(fx, ceiling=49_152, request_id="") is True


# ── identity: what we send, and what we match on ─────────────────────────


class TestRequestIdentity:
    def test_a_completion_is_stamped_with_a_fresh_id(self):
        body = {"query": "q", "variables": {"request": {"prompt": "hi"}}}
        rid = _request_identity(body)
        assert rid
        assert body["variables"]["request"]["requestId"] == rid

    def test_two_completions_get_different_ids(self):
        a = _request_identity({"variables": {"request": {"prompt": "x"}}})
        b = _request_identity({"variables": {"request": {"prompt": "x"}}})
        assert a != b

    def test_a_session_turn_matches_on_its_session_id(self):
        """The server labels session generations with the session id rather
        than inventing a second key — turns are sequential and single-driver.
        Stamping our own id here would match nothing, silently disabling the
        gate for every session turn."""
        body = {"variables": {"request": {"sessionId": "sess-7", "prompt": "hi"}}}
        assert _request_identity(body) == "sess-7"
        assert "requestId" not in body["variables"]["request"]

    def test_an_unrecognised_body_yields_no_identity(self):
        """No id rather than a guessed one: a wrong match is worse than none."""
        assert _request_identity({"variables": {"config": {}}}) == ""
        assert _request_identity({}) == ""

    def test_a_vision_request_is_not_stamped(self):
        """VisionCompletionRequest declares no requestId: GraphQL rejects the
        whole request for one undeclared field."""
        body = {"variables": {"request": {"prompt": "p", "images": []}}}
        assert _request_identity(body, vision=True) == ""
        assert "requestId" not in body["variables"]["request"]


# ── the verdict relay ────────────────────────────────────────────────────


class TestVerdictReachesTheResult:
    """Drives the real request path, not a reimplementation of it."""

    @staticmethod
    def _effect_returning(payload):
        fx = InferenceEffect(endpoint="http://unused")
        fx._watchdog_grace_s = 10  # watchdog must not interfere

        class _Resp:
            def raise_for_status(self):
                return None

            def json(self):
                return payload

        class _Client:
            async def post(self, *a, **kw):
                return _Resp()

        async def _no_poll(query):
            return {}

        fx._poll_health = _no_poll  # type: ignore[method-assign]
        return fx, _Client()

    @pytest.mark.asyncio
    async def test_a_guard_abort_arrives_classified(self):
        fx, client = self._effect_returning(
            {
                "errors": [
                    {
                        "message": "cycle period 4 x 12 (aborted after 48 generated tokens)",
                        "extensions": {
                            "code": "DEGENERATE",
                            "reason": "cycle period 4 x 12",
                            "tokens_generated": 48,
                        },
                    }
                ]
            }
        )
        result = await fx._request_once_with_watchdog(
            client, {"query": "q", "variables": {"request": {"prompt": "p"}}}
        )
        assert result.failure is FailureKind.DEGENERATE
        assert result.degenerate is True
        assert result.degenerate_reason == "cycle period 4 x 12"
        assert result.degenerate_tokens == 48
        assert result.error, "the raw error must still be carried"

    @pytest.mark.asyncio
    async def test_an_ordinary_graphql_error_is_not_classified(self):
        fx, client = self._effect_returning(
            {"errors": [{"message": "Unknown field 'nope'"}]}
        )
        result = await fx._request_once_with_watchdog(
            client, {"query": "q", "variables": {"request": {"prompt": "p"}}}
        )
        assert result.failure is FailureKind.OTHER
        assert result.degenerate is False
        assert result.degenerate_reason == ""
        assert result.degenerate_tokens is None

    @pytest.mark.asyncio
    async def test_the_message_decides_nothing(self):
        """A guard's wording in an uncoded error is not a verdict: the code is."""
        fx, client = self._effect_returning(
            {
                "errors": [
                    {
                        "message": "cycle period 4 x 12 (aborted after 9 generated tokens)"
                    }
                ]
            }
        )
        result = await fx._request_once_with_watchdog(
            client, {"query": "q", "variables": {"request": {"prompt": "p"}}}
        )
        assert result.degenerate is False
        assert result.degenerate_tokens is None

    @pytest.mark.asyncio
    async def test_a_successful_completion_is_not_classified(self):
        fx, client = self._effect_returning(
            {
                "data": {
                    "completion": {
                        "text": "hello",
                        "tokensGenerated": 2,
                        "finished": True,
                    }
                }
            }
        )
        result = await fx._request_once_with_watchdog(
            client, {"query": "q", "variables": {"request": {"prompt": "p"}}}
        )
        assert result.text == "hello"
        assert result.degenerate is False

    @pytest.mark.asyncio
    async def test_the_servers_truncated_flag_reaches_the_result(self):
        """LLMVP marks a generation that used its whole token budget
        (`truncated`): an empty `text` is then "cut off before the content
        began", not "the model chose to say nothing". No test fed the flag
        through the request path, so reading it as False passed the whole
        suite (the 2026-12-13 audit)."""
        for sent, read in ((True, True), (None, False)):
            completion = {"text": "", "tokensGenerated": 2048, "finished": True}
            if sent is not None:
                completion["truncated"] = sent
            fx, client = self._effect_returning({"data": {"completion": completion}})
            result = await fx._request_once_with_watchdog(
                client, {"query": "q", "variables": {"request": {"prompt": "p"}}}
            )
            assert result.truncated is read, completion
