"""OpenAI-compatible chat provider: any base-URL /chat/completions server.

Covers hosted APIs and — the quiet win — LOCAL cross-process servers:
an LMStudio-hosted boss model is just a registry entry pointing at
http://localhost:1234/v1, decoding concurrently with LLMVP's own model
in the proven-clean separate-process regime (the P0.b escape hatch).

API key: resolved from the ENV VAR named in the entry's api_key_env at
call time; never stored, never logged.

EFFORT (2026-12-04, operator: "Yes accept it the same way OpenAI API accepts a
reasoning level and plot the levels on our line as a part of the shim"). A
request's effort (0-100) is sent as the Chat Completions top-level string
``reasoning_effort``, at one of OpenAI's levels placed on the line by
OPENAI_EFFORT below (none 0, minimal 5, low 10, medium 50, high 75, xhigh 100).
Which levels a model takes varies (GPT-5: minimal | low | medium | high; later
models add none and xhigh; LM Studio's gpt-oss: low | medium | high), so an
entry lists its server's levels in ``reasoning_efforts`` and a request resolves
among THOSE only, through the one resolver (formats/effort.resolve_effort:
nearest point, a tie to the higher). Unset, the list is
DEFAULT_REASONING_EFFORTS (low, medium, high: the most widely accepted set);
``[]`` says the model does not reason, and the field is never sent.

As for claude_cli: a request without an effort, on an entry without
``default_effort``, sends NO ``reasoning_effort``, so the server's default
applies.

A server may refuse the field (a model without reasoning, or a level it does
not take) with an HTTP 400 (422 on servers that validate bodies with FastAPI)
whose error names ``reasoning_effort``. The call is then retried ONCE without
the field, and this adapter stops sending it (one WARNING). Adapters are
rebuilt when the entry's file changes (core/remote_router.get_adapter), so
fixing the entry's ``reasoning_efforts`` clears that memory. Every other error
passes through unchanged.

The entry fields are documented in configs/boss/boss_reference.yaml.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import httpx

from formats.effort import ResolvedEffort, parse_effort
from formats.schema import EffortPoint, EffortSpec

from .base import RemoteCompletion, RemoteProviderError
from .native_effort import resolve_remote_effort

log = logging.getLogger("llm-mvp")

#: OpenAI's reasoning levels on the effort line, declared the way a format
#: family declares its points (formats/*.yaml `effort:`) and claude_cli its
#: CLAUDE_EFFORT. ``line`` is the Chat Completions ``reasoning_effort`` value.
#: "none" turns reasoning off (think false); every other level reasons.
#: Placement: none at 0, minimal just above it at 5, the default table for low
#: 10 / medium 50 / high 75, and xhigh at 100, because it is OpenAI's top level
#: (Claude's xhigh sits at 90 only because Claude has max above it). With every
#: level accepted, nearest point and a tie to the higher: 0-2 none, 3-7
#: minimal, 8-29 low, 30-62 medium, 63-87 high, 88-100 xhigh. An entry serves
#: the subset its server accepts (openai_effort_spec).
OPENAI_EFFORT = EffortSpec(
    points=[
        EffortPoint(at=0, think=False, line="none"),
        EffortPoint(at=5, think=True, line="minimal"),
        EffortPoint(at=10, think=True, line="low"),
        EffortPoint(at=50, think=True, line="medium"),
        EffortPoint(at=75, think=True, line="high"),
        EffortPoint(at=100, think=True, line="xhigh"),
    ]
)

#: Every level the shim knows, in line order: the names an entry's
#: ``reasoning_efforts`` may list.
OPENAI_LEVELS: tuple[str, ...] = tuple(p.line for p in OPENAI_EFFORT.points)

#: An entry's levels when it lists none: the set most servers accept (GPT-5
#: adds minimal, later models none and xhigh; LM Studio's gpt-oss takes these).
DEFAULT_REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "high")


def check_reasoning_efforts(levels: Any) -> Optional[list[str]]:
    """THE rule for an entry's ``reasoning_efforts`` (core/config's
    RemoteModelConfig validates with it, and so does the adapter): None
    (unset: DEFAULT_REASONING_EFFORTS), or a list of distinct names from
    OPENAI_LEVELS. ``[]`` is the opt-out: the model does not reason. Anything
    else raises ValueError."""
    if levels is None:
        return None
    if not isinstance(levels, (list, tuple)):
        raise ValueError(
            f"reasoning_efforts must be a list of level names {list(OPENAI_LEVELS)} "
            f"([] = the model does not reason), got {levels!r}"
        )
    out: list[str] = []
    for level in levels:
        if not isinstance(level, str) or level not in OPENAI_LEVELS:
            raise ValueError(
                f"reasoning_efforts: unknown level {level!r}; the levels are "
                f"{list(OPENAI_LEVELS)}"
            )
        if level in out:
            raise ValueError(f"reasoning_efforts: {level!r} is listed twice")
        out.append(level)
    return out


def openai_effort_spec(levels: Any = None) -> Optional[EffortSpec]:
    """OPENAI_EFFORT cut to the levels an entry's server accepts (None:
    DEFAULT_REASONING_EFFORTS). None for ``[]``: the model does not reason, so
    no level is ever sent."""
    checked = check_reasoning_efforts(levels)
    accepted = set(DEFAULT_REASONING_EFFORTS if checked is None else checked)
    points = [p for p in OPENAI_EFFORT.points if p.line in accepted]
    return EffortSpec(points=points) if points else None


def _refuses_reasoning_effort(resp: httpx.Response) -> bool:
    """The server refused the field itself: an HTTP 400 (422 from servers that
    validate request bodies with FastAPI) whose error names reasoning_effort."""
    return resp.status_code in (400, 422) and "reasoning_effort" in resp.text.lower()


class OpenAICompatProvider:
    #: Where OpenAI's reasoning levels sit on the effort line (all of them; an
    #: adapter serves the subset its entry's ``reasoning_efforts`` accepts).
    EFFORT = OPENAI_EFFORT

    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key_env: Optional[str] = None,
        timeout_s: float = 300.0,
        default_effort: Optional[int] = None,
        reasoning_efforts: Optional[list[str]] = None,
    ):
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._timeout_s = timeout_s
        # The entry's effort for a request that sends none (None = send no
        # reasoning_effort: the server's default). Validated here, at build.
        self._default_effort = parse_effort(default_effort)
        # OPENAI_EFFORT cut to the levels this server accepts; None = the model
        # does not reason (reasoning_efforts: []), so nothing is ever sent.
        self._effort_spec = openai_effort_spec(reasoning_efforts)
        # Set when the server refused the field: this adapter never sends it
        # again (the entry's next edit rebuilds the adapter).
        self._reasoning_effort_refused = False
        self._effort_dropped_noted = False

    def resolve_effort(self, effort: Any = None) -> Optional[ResolvedEffort]:
        """The request's effort on this entry's accepted levels, or None when no
        ``reasoning_effort`` is sent: none requested and no default_effort, or
        an entry whose model does not reason. ``.line`` is the level, ``.at``
        the point served. (A server's refusal is applied in ``complete``.)"""
        requested = parse_effort(effort)  # junk raises even when nothing is sent
        if self._effort_spec is None:
            return None
        return resolve_remote_effort(
            self._effort_spec, requested, default_effort=self._default_effort
        )

    async def _post(self, body: dict, headers: dict) -> httpx.Response:
        try:
            async with httpx.AsyncClient(timeout=self._timeout_s) as client:
                return await client.post(
                    f"{self._base_url}/chat/completions", json=body, headers=headers
                )
        except httpx.HTTPError as exc:
            raise RemoteProviderError(
                f"openai_compat request failed ({self._base_url}): {exc}"
            ) from exc

    async def complete(
        self,
        prompt: str,
        *,
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        effort: Optional[int] = None,
    ) -> RemoteCompletion:
        served = self.resolve_effort(effort)
        if served is not None and self._reasoning_effort_refused:
            served = None  # the server refused the field once: not sent again
        if (
            self._effort_spec is None
            and effort is not None
            and not self._effort_dropped_noted
        ):
            # Once per adapter, so a caller expecting depth control can find
            # out why it has none.
            self._effort_dropped_noted = True
            log.info(
                "openai_compat %s (%s): effort %s not forwarded (the entry's "
                "reasoning_efforts is [], a model that does not reason)",
                self._model,
                self._base_url,
                effort,
            )

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {"model": self._model, "messages": messages}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        if served is not None:
            # PER REQUEST: the request's effort (else the entry's
            # default_effort) at its nearest accepted level; absent both, no
            # field and the server's own default.
            body["reasoning_effort"] = served.line

        headers = {}
        if self._api_key_env:
            key = os.environ.get(self._api_key_env, "")
            if key:
                headers["Authorization"] = f"Bearer {key}"

        resp = await self._post(body, headers)
        if served is not None and _refuses_reasoning_effort(resp):
            # Retry ONCE without the field and remember: a model without
            # reasoning, or a level the server does not take.
            if not self._reasoning_effort_refused:
                self._reasoning_effort_refused = True
                log.warning(
                    "openai_compat %s (%s): the server refused reasoning_effort "
                    "%r (HTTP %s: %s); retrying without it, and this adapter "
                    "sends it no more. If the server takes other levels, list "
                    "them in the entry's reasoning_efforts ([] for a model that "
                    "does not reason); an edit to the entry rebuilds the adapter "
                    "(configs/boss/boss_reference.yaml)",
                    self._model,
                    self._base_url,
                    served.line,
                    resp.status_code,
                    resp.text[:300],
                )
            del body["reasoning_effort"]
            served = None
            resp = await self._post(body, headers)

        if resp.status_code != 200:
            raise RemoteProviderError(
                f"openai_compat HTTP {resp.status_code} ({self._base_url}): "
                f"{resp.text[:300]}"
            )

        try:
            data = resp.json()
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, ValueError) as exc:
            raise RemoteProviderError(
                f"openai_compat unexpected response shape: {resp.text[:300]}"
            ) from exc

        usage = data.get("usage") or {}
        return RemoteCompletion(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            model=str(data.get("model", self._model)),
            raw=data,
            effort_point=served.at if served is not None else None,
            native_effort=served.line if served is not None else "",
        )
