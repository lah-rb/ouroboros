"""Transient infrastructure failures must not kill a mission.

THE INCIDENT (2026-07-26). A mistral boss run died five minutes in, with zero
goals, on this:

    [design_initial] Inference error: All inference instances are busy
                     (active=1, limit=1)
    [failed] Failed to design architecture and derive goals

A pressure probe had leaked a server-side prefill — its client timed out but
never cancelled, so a 57k-token eval kept the only seat. The boss asked for
that seat at the wrong moment and the mission ended. The seat was free minutes
later; the relaunch ran for hours.

WHY IT WAS FATAL rather than a lost cycle: `design_initial`'s resolver is

    {condition: "result.tokens_generated > 0", transition: "parse_architecture"},
    {condition: "true",                        transition: "failed"},   // terminal

"We never got an instance" and "the model generated nothing" both arrive with
tokens_generated == 0, so both route to a TERMINAL step. Five planning steps
share that shape (design_and_plan x2, replan x2, plan_research x1) — precisely
the steps whose failure kills the whole mission rather than one cycle.

The retry lives in the effect layer, not the flows: capacity is infrastructure,
not flow semantics, and requiring every flow author to handle "busy" is how one
gets missed.
"""

from __future__ import annotations

import time

import pytest

from agent.effects.inference import InferenceEffect, InferenceResult
from agent.effects.protocol import FailureKind


def _busy() -> InferenceResult:
    return InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error="GraphQL errors: All inference instances are busy [default] — "
        "try again later (active=1, limit=1)",
        failure=FailureKind.BUSY,
    )


def _retriable(message: str = "engine shut down") -> InferenceResult:
    return InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error=f"GraphQL errors: {message}",
        failure=FailureKind.RETRIABLE,
    )


def _ok(text: str = "architecture") -> InferenceResult:
    return InferenceResult(text=text, tokens_generated=42, finished=True)


def _effects(scripted: list[InferenceResult], retries: int = 3) -> InferenceEffect:
    fx = InferenceEffect(endpoint="http://unused")
    fx._transient_retries = retries
    fx._TRANSIENT_BACKOFF_S = (0.0, 0.0, 0.0)  # no real waiting in tests
    fx.attempts = 0
    seq = list(scripted)

    async def _once(client, body, response_key="completion", ceiling=None):
        fx.attempts += 1
        return seq[min(fx.attempts - 1, len(seq) - 1)]

    fx._request_once_with_watchdog = _once  # type: ignore[method-assign]
    return fx


async def _run(fx):
    return await fx._request_with_health_watchdog(None, {"query": "x"})


# ── the incident ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_busy_seat_that_frees_up_does_not_kill_the_request():
    """THE regression. Busy once, then the seat frees — the caller must see
    success, not a terminal failure."""
    fx = _effects([_busy(), _ok()])
    result = await _run(fx)
    assert result.error is None
    assert result.tokens_generated == 42
    assert fx.attempts == 2


@pytest.mark.asyncio
async def test_retries_are_bounded_and_the_last_error_is_returned():
    """Persistent capacity failure must still terminate — with the real error
    surfaced, not swallowed."""
    fx = _effects([_busy()], retries=3)
    result = await _run(fx)
    assert fx.attempts == 4  # initial + 3
    assert "busy" in (result.error or "").lower()


@pytest.mark.asyncio
async def test_connection_errors_retry_too():
    fx = _effects(
        [
            InferenceResult(
                text="",
                tokens_generated=0,
                finished=False,
                error="Connection error: [Errno 61] Connection refused",
                failure=FailureKind.TRANSPORT,
                connect_failed=True,
            ),
            _ok(),
        ]
    )
    assert (await _run(fx)).tokens_generated == 42
    assert fx.attempts == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "engine shut down",
        "model swap in progress (draining) — retry shortly",
        "KV pool cannot seat this request and nothing is running to free cells",
        "seq 6 KV ends at 1854: the seat disagreed with the cache; retry lands "
        "on a clean seat",
    ],
)
async def test_a_refusal_llmvp_calls_retriable_is_retried(message):
    """class-audit-textmatch-2: LLMVP's RETRIABLE refusals (an engine stall,
    eviction or rebuild, a model swap) matched no retry marker, so a lane's
    call failed at once on a condition the server says a retry cures."""
    fx = _effects([_retriable(message), _ok()])
    result = await _run(fx)
    assert result.error is None
    assert fx.attempts == 2


@pytest.mark.asyncio
async def test_a_connection_lost_mid_request_is_not_retried():
    """The request reached the server (an OOM-killed LLMVP under a pack turn,
    2026-10-01): re-sending it could kill the server again."""
    lost = InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error="Transport error (RemoteProtocolError): Server disconnected",
        failure=FailureKind.TRANSPORT,
    )
    fx = _effects([lost])
    await _run(fx)
    assert fx.attempts == 1


# ── what must NOT retry ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_genuinely_empty_generation_is_not_retried():
    """The distinction the resolver could not make. An empty generation with
    no error is a REAL result — retrying it would burn budget re-asking a
    model that already answered."""
    empty = InferenceResult(text="", tokens_generated=0, finished=True)
    fx = _effects([empty])
    result = await _run(fx)
    assert fx.attempts == 1
    assert result.tokens_generated == 0


@pytest.mark.asyncio
async def test_watchdog_aborts_are_not_retried():
    """A watchdog cancel is a considered decision (stall or runaway). Retrying
    it would re-run the exact generation the watchdog just judged pathological."""
    aborted = InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error="Generation aborted by watchdog (stall or runaway)",
        failure=FailureKind.TRANSPORT,
    )
    fx = _effects([aborted])
    await _run(fx)
    assert fx.attempts == 1


@pytest.mark.asyncio
async def test_timeouts_are_not_retried():
    """Deliberate: on a timeout the server may STILL be working, and retrying
    stacks load onto a busy box — that is exactly how the orphaned prefill
    which caused the incident came to exist."""
    timed_out = InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error="Timeout: read timed out",
        failure=FailureKind.TRANSPORT,
    )
    fx = _effects([timed_out])
    await _run(fx)
    assert fx.attempts == 1


@pytest.mark.asyncio
async def test_graphql_schema_errors_are_not_retried():
    """A schema error is a bug, not weather — retrying just delays the report."""
    bad = InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error='GraphQL errors: Unknown field "nonsense" on type "Health"',
    )
    fx = _effects([bad])
    await _run(fx)
    assert fx.attempts == 1


@pytest.mark.asyncio
async def test_retries_can_be_disabled():
    fx = _effects([_busy(), _ok()], retries=0)
    result = await _run(fx)
    assert fx.attempts == 1
    assert "busy" in (result.error or "").lower()


# ── self-deadlock: the seat we are waiting for is one we hold ─────────────
#
# A memoryful session CHECKS OUT its backend instance and keeps it across
# turns, by design (llama_cpp_backend.acquire_instance: "a checkout — e.g. a
# session pinned between turns — is not GPU work"). A stateless call issued
# inside that session's lifetime, against a pool at its limit, is therefore
# waiting for a seat nobody will ever release: the mission blocks on itself.
#
# Live on 2026-08-24 (qwen3.8 polish run): a diagnosis session finished turn 4
# and kept its pin; the fix path dispatched data_patch, whose translation is a
# stateless completion. It burned the full ladder over ~10 minutes and gave up
# 52ms before that same session's turn 5 began — one in three data_patch
# dispatches that night. Retrying was never going to work, and the fallback
# (defer to the full rewrite) was correct and available the whole time.


@pytest.mark.asyncio
async def test_holding_a_session_fails_fast_instead_of_waiting_on_itself():
    fx = _effects([_busy()], retries=3)
    fx._open_sessions.add("3c433fac850a4fd4")

    result = await _run(fx)

    assert fx.attempts == 1  # no ladder — the seat is ours
    assert "busy" in (result.error or "")


@pytest.mark.asyncio
async def test_no_session_held_still_rides_out_real_contention():
    """The 07-26 incident had NO session open — that seat really did free.
    The guard must not touch this path."""
    fx = _effects([_busy(), _ok()], retries=3)
    assert not fx._open_sessions

    result = await _run(fx)

    assert fx.attempts == 2
    assert result.tokens_generated == 42


@pytest.mark.asyncio
async def test_connection_errors_retry_even_while_a_session_is_held():
    """A dropped connection is real weather, not self-contention — holding a
    session says nothing about it, so the ladder must still run."""
    dropped = InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error="Connection error: reset",
        failure=FailureKind.TRANSPORT,
        connect_failed=True,
    )
    fx = _effects([dropped, _ok()], retries=3)
    fx._open_sessions.add("sess-a")

    result = await _run(fx)

    assert fx.attempts == 2
    assert result.tokens_generated == 42


@pytest.mark.asyncio
async def test_ending_a_session_releases_the_claim_even_when_teardown_fails():
    """A stale claim would fail-fast every later stateless call for the rest
    of the run, so the claim drops before the mutation is even attempted."""
    import httpx

    fx = InferenceEffect(endpoint="http://unused")
    fx._open_sessions.add("sess-a")

    async def _boom(*a, **kw):
        raise httpx.ConnectError("server gone")

    class _C:
        post = staticmethod(_boom)

    async def _client():
        return _C()

    fx._get_client = _client  # type: ignore[method-assign]

    ok = await fx.end_session("sess-a")

    assert ok is False  # teardown genuinely failed
    assert not fx._open_sessions  # ...and the claim still went


@pytest.mark.asyncio
async def test_a_session_the_server_lost_drops_its_claim():
    """A session can die server-side with nobody calling end_session — expiry,
    eviction, a bounce. The seat went with it, so holding the claim would make
    every later stateless call fail fast on a lie."""
    fx = InferenceEffect(endpoint="http://unused")
    fx._open_sessions.add("sess-a")

    async def _client():
        return object()

    async def _gone(*a, **kw):
        return InferenceResult(
            text="",
            tokens_generated=0,
            finished=False,
            error="Session sess-a not found",
            failure=FailureKind.SESSION_GONE,
        )

    fx._get_client = _client  # type: ignore[method-assign]
    fx._request_with_health_watchdog = _gone  # type: ignore[method-assign]

    await fx.session_turn("sess-a", "hello")

    assert not fx._open_sessions


# ── a claim expires with the server's reaper (FIX_LIST tier_20260924 §11.2) ──
#
# tier_20260924-191710: a flow edge skipped the close and leaked 24 tester
# sessions. The server reaped each one 300–600 s later; the client's claim
# never went — the STALENESS ESCAPE needs a later turn on that id, and a leaked
# id is never spoken to again — so from the first leak to the end of the run,
# eight days later, every "busy" failed fast on a seat nobody held.


@pytest.mark.asyncio
async def test_a_claim_idle_past_the_reaper_bound_no_longer_fails_fast():
    fx = _effects([_busy(), _ok()], retries=3)
    fx._open_sessions.add("sess-leaked")
    fx._claim_live_until["sess-leaked"] = time.monotonic() - 1.0

    result = await _run(fx)

    assert fx.attempts == 2  # the ladder ran: the seat was not ours any more
    assert result.tokens_generated == 42
    assert not fx._open_sessions  # ...and the dead claim is gone


@pytest.mark.asyncio
async def test_a_turn_in_flight_keeps_its_claim_however_long_it_runs():
    """A generation longer than the reaper bound is not idleness: the seat
    is busy with OUR turn, and a stateless call beside it must still fail
    fast rather than wait the ladder on itself."""
    fx = _effects([_busy()], retries=3)
    fx._open_sessions.add("sess-live")
    fx._claim_live_until["sess-live"] = float("inf")

    await _run(fx)

    assert fx.attempts == 1


def test_a_claim_is_trusted_for_twice_its_ttl_plus_one_reaper_sweep():
    fx = InferenceEffect(endpoint="http://unused")
    assert fx._claim_bound(300) == 660.0
    assert fx._claim_bound(120) == 300.0


@pytest.mark.asyncio
async def test_a_session_turn_renews_its_claim():
    fx = InferenceEffect(endpoint="http://unused")
    fx._open_sessions.add("sess-a")
    fx._claim_bound_s["sess-a"] = fx._claim_bound(300)
    fx._claim_live_until["sess-a"] = time.monotonic() - 1.0  # about to lapse

    async def _client():
        return object()

    async def _turn(*a, **kw):
        return _ok("fine")

    fx._get_client = _client  # type: ignore[method-assign]
    fx._request_with_health_watchdog = _turn  # type: ignore[method-assign]

    await fx.session_turn("sess-a", "hello")

    assert fx._claim_live_until["sess-a"] > time.monotonic() + 600
    assert "sess-a" in fx._open_sessions
