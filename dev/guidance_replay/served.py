"""LLMVP's client, told at which effort the server served a completion.

LLMVP answers ``effortPoint``, the level a call's effort was resolved to, and the agent's
query does not ask for it: the history has the effort that was requested. This client asks
for it beside the usual fields. The request itself is the same."""

from __future__ import annotations

from typing import Any

from agent.effects.inference import InferenceEffect
from agent.effects.protocol import InferenceResult
from agent.trace import get_step_context
from dev.guidance_replay.stored import is_charter

LAST_FIELD = "noTokenRecord"


class _Reading:
    """An HTTP client that keeps the effort point of what it was answered."""

    def __init__(self, client: Any):
        self._client = client
        self.point: int | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    async def post(self, *args: Any, **kw: Any) -> Any:
        response = await self._client.post(*args, **kw)
        if response.status_code == 200:
            data = response.json().get("data") or {}
            self.point = (data.get("completion") or {}).get("effortPoint")
        return response


class PointClient(InferenceEffect):
    """``last_point``: that of the last completion; ``charter_point``: that of the last
    one made from a play test's charter step."""

    last_point: int | None = None
    charter_point: int | None = None

    async def _request_with_health_watchdog(
        self,
        client: Any,
        request_body: dict,
        response_key: str = "completion",
        runaway_token_ceiling: int | None = None,
    ) -> InferenceResult:
        if response_key != "completion":
            return await super()._request_with_health_watchdog(
                client, request_body, response_key, runaway_token_ceiling
            )
        query = request_body["query"]
        assert query.count(LAST_FIELD) == 1
        query = query.replace(LAST_FIELD, f"{LAST_FIELD} effortPoint")
        reading = _Reading(client)
        result = await super()._request_with_health_watchdog(
            reading,
            {**request_body, "query": query},
            response_key,
            runaway_token_ceiling,
        )
        self.last_point = reading.point
        if is_charter(get_step_context() or {"flow": "", "step": ""}):
            self.charter_point = reading.point
        return result
