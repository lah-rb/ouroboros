"""Server-side retirement of abandoned non-streaming completions.

THE GAP (Block E1, 2026-07-30): a POST client that abandoned a non-streaming
`completion` was invisible — the server decoded to completion for nobody. E1
demonstrated it at scale: a 10-minute client timeout left all 64 generations
running to the end. The STREAMING path never had this gap; non-streaming just
never LEARNED of the disconnect.

The fix polls ``request.is_disconnected()`` and cancels the work task, landing
the cancellation in machinery that already exists (shielded ``agen.aclose()`` →
bridge ``closed`` → ``_retire_abandoned``). Scoping is deliberate and each
boundary has a test: absent-info stands down (direct-call tests, older shims).
"""

from __future__ import annotations

import asyncio

import pytest

from api.graphql_api import _run_retiring_on_disconnect

#: The watcher's poll interval here (production polls every 2 s).
POLL_S = 0.02


class _Req:
    def __init__(self, disconnect_after: int = 10**9):
        self.polls = 0
        self._after = disconnect_after

    async def is_disconnected(self) -> bool:
        self.polls += 1
        return self.polls > self._after


class _Info:
    def __init__(self, request):
        self.context = {"request": request}


@pytest.mark.asyncio
async def test_disconnect_cancels_the_work():
    """The E1 shape: client gone mid-generation → the work task is CANCELLED
    (which is what reaches _retire_abandoned) and the resolver raises."""
    cancelled = asyncio.Event()

    async def slow_work():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "never"

    req = _Req(disconnect_after=0)  # gone on the first poll
    with pytest.raises(RuntimeError, match="retired server-side"):
        await _run_retiring_on_disconnect(_Info(req), slow_work, poll_s=POLL_S)
    assert cancelled.is_set(), "the generation must actually be cancelled"
    assert req.polls == 1


@pytest.mark.asyncio
async def test_fast_completion_returns_before_any_poll_matters():
    async def quick():
        return "done"

    req = _Req()
    assert await _run_retiring_on_disconnect(_Info(req), quick, poll_s=POLL_S) == "done"


@pytest.mark.asyncio
async def test_absent_info_stands_down():
    async def work():
        return "ok"

    assert await _run_retiring_on_disconnect(None, work) == "ok"


@pytest.mark.asyncio
async def test_poll_failure_never_kills_the_work():
    """A broken is_disconnected (test double, proxy quirk) must be read as
    'still connected' — the poll is advisory, the WORK is the point."""

    class _BrokenReq:
        polls = 0

        async def is_disconnected(self):
            self.polls += 1
            raise OSError("transport gone weird")

    async def work():
        await asyncio.sleep(10 * POLL_S)
        return "survived"

    req = _BrokenReq()
    out = await _run_retiring_on_disconnect(_Info(req), work, poll_s=POLL_S)
    assert out == "survived"
    # the broken poll FIRED mid-work (with no poll, the gone=True mutant
    # survived untested)
    assert req.polls >= 1


@pytest.mark.asyncio
async def test_work_exception_propagates_unchanged():
    async def bad():
        raise ValueError("model said no")

    with pytest.raises(ValueError, match="model said no"):
        await _run_retiring_on_disconnect(_Info(_Req()), bad, poll_s=POLL_S)


@pytest.mark.asyncio
async def test_resolver_cancellation_takes_the_work_down():
    """Server shutdown cancels the resolver — the work must not be orphaned
    (that would recreate the exact gap this closes, one level up)."""
    cancelled = asyncio.Event()

    async def slow_work():
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    req = _Req()
    outer = asyncio.create_task(
        _run_retiring_on_disconnect(_Info(req), slow_work, poll_s=POLL_S)
    )
    await asyncio.sleep(5 * POLL_S)
    outer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outer
    assert cancelled.is_set()
