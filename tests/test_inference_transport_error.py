"""A server that dies mid-request is a transport error RESULT, not an exception (2026-10-01).

The 3060 box's LLMVP was OOM-killed under a pack turn; httpx raised
RemoteProtocolError ("Server disconnected without sending a response"), which
the completion path did not catch. It escaped run_inference, so _curate_turn's
transport-fault path (decline the round, keep the paper) never ran and the
caller crashed. ConnectError, timeouts and HTTP status errors already came back
as results; every other httpx transport failure now does too, as a TRANSPORT
failure the lanes never count against a paper.
"""

from __future__ import annotations

import httpx
import pytest

from agent.effects.inference import InferenceEffect
from agent.effects.protocol import FailureKind


def _effect_raising(exc: Exception):
    fx = InferenceEffect(endpoint="http://unused")
    fx._watchdog_grace_s = 10  # the watchdog must not interfere

    class _Client:
        async def post(self, *a, **kw):
            raise exc

    async def _no_poll(query):
        return {}

    fx._poll_health = _no_poll  # type: ignore[method-assign]
    return fx, _Client()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc",
    [
        httpx.RemoteProtocolError("Server disconnected without sending a response."),
        httpx.ReadError("connection reset by peer"),
    ],
)
async def test_a_dropped_connection_comes_back_as_an_error_result(exc):
    fx, client = _effect_raising(exc)
    result = await fx._request_once_with_watchdog(
        client, {"query": "q", "variables": {"request": {"prompt": "p"}}}
    )
    assert result.text == "" and not result.finished
    assert result.error.startswith("Transport error (")
    assert type(exc).__name__ in result.error


@pytest.mark.asyncio
async def test_it_is_a_transport_failure_the_lanes_never_bank():
    fx, client = _effect_raising(
        httpx.RemoteProtocolError("Server disconnected without sending a response.")
    )
    result = await fx._request_once_with_watchdog(
        client, {"query": "q", "variables": {"request": {"prompt": "p"}}}
    )
    assert result.failure is FailureKind.TRANSPORT
    assert result.failure.server_side
    assert not result.connect_failed  # the request reached the server: no retry


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exc, kind, connect",
    [
        (httpx.ConnectError("All connection attempts failed"), "TRANSPORT", True),
        (httpx.ReadTimeout("timed out"), "TRANSPORT", False),
    ],
)
async def test_each_transport_arm_names_its_kind(exc, kind, connect):
    fx, client = _effect_raising(exc)
    result = await fx._request_once_with_watchdog(
        client, {"query": "q", "variables": {"request": {"prompt": "p"}}}
    )
    assert result.failure is FailureKind[kind]
    assert result.connect_failed is connect


@pytest.mark.asyncio
@pytest.mark.parametrize("status, kind", [(503, "TRANSPORT"), (400, "OTHER")])
async def test_an_http_status_is_the_servers_only_when_5xx(status, kind):
    request = httpx.Request("POST", "http://unused")
    response = httpx.Response(status, request=request)
    exc = httpx.HTTPStatusError("status", request=request, response=response)
    fx, client = _effect_raising(exc)
    result = await fx._request_once_with_watchdog(
        client, {"query": "q", "variables": {"request": {"prompt": "p"}}}
    )
    assert result.failure is FailureKind[kind]
