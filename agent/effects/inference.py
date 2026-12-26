"""Inference via LLMVP GraphQL API.

Pure HTTP client that constructs GraphQL queries, sends them to the LLMVP
endpoint via httpx.AsyncClient, and parses responses. Ouroboros does NOT
import anything from LLMVP.

Also handles relative temperature resolution: "t*0.5" style values are
parsed and resolved against a configured model default temperature.
"""

from __future__ import annotations

import logging
import asyncio
import inspect
import time
import re
import uuid
from typing import Any

import httpx

from agent.knobs import knob
from agent.effects.protocol import (
    FailureKind,
    InferenceResult,
    Oversize,
    TokenRecordRef,
)
from agent.effort import coerce_effort, reasoning_off
from agent.formatters import bound_head_tail
from agent.lean import coerce_lean
from agent.paths import DEFAULT_LLMVP_ENDPOINT, pdf_extract_lib
from agent.trace import new_turn_id, step_fields

logger = logging.getLogger(__name__)


# The response fields of a completion and of a session turn. `temperature` is
# the sampling temperature LLMVP ACTUALLY used: LLMVP owns the model's
# parameters (it floors, deepens and re-drives), so the number a turn record
# carries is the server's, not the one this client asked for.
_COMPLETION_FIELDS = """
        text
        tokensGenerated
        finished
        truncated
        promptTokens
        cachedPrefixTokens
        freshPrefillTokens
        generatedTokens
        reasoningTokens
        cacheHit
        flowKey
        prefillMs
        decodeMs
        temperature
        lean
        tokenRecord { path sha256 tokens }
        noTokenRecord"""

# Non-streaming completion
COMPLETION_QUERY = (
    "query Completion($request: CompletionRequest!) {\n"
    "    completion(request: $request) {" + _COMPLETION_FIELDS + "\n    }\n}\n"
)

# Vision completion. A MUTATION, not a query, and a separate pipeline from
# `completion`: the mtmd handler builds its own prompt from the model's chat
# template, so the server deliberately does not overload createCompletion.
#
# `model` routes to a HOT SECONDARY (loadModel) — this is how paddle-ocr-vl is
# reached without a second server or a private llama-server process.
#
# NOTE for callers: WITHOUT an `effort` (formerly a `reasoning` level) the
# vision path forces the content channel, so a prompt that invites deliberation
# gets deliberation in `text` -- ask that mode to TRANSCRIBE or DESCRIBE. WITH
# one (batched path, 2026-10-02) the model thinks in its own channel and `text`
# is the final channel only, as on the text path.
#
# The mutation text is tools/pdf_extract/llmvp_wire.py's, which the host tools
# that cannot import the agent post with: one definition for both.
VISION_MUTATION = pdf_extract_lib("llmvp_wire").VISION_MUTATION

# The watchdog's health poll: generation progress, WHOSE generation it is
# (requestId), how many streams the numbers span (engineActiveStreams), and the
# server's advisory expectedEvalSeconds (worst-case prefill estimate for the
# in-flight prompt).
HEALTH_QUERY_WATCHDOG = """
query Health {
    health {
        generationActive
        tokensGenerated
        elapsedSeconds
        secondsSinceLastToken
        generationPhase
        promptTokens
        evalDuration
        expectedEvalSeconds
        requestId
        thinkingComplete
        engineActiveStreams
    }
}
"""

# Pool-sizing facts the swarm admission gate needs (kvPoolTokens = the
# server's real KV token budget). pool_health() reads any failure as "server
# doesn't report" and callers fall back to their static budget.
POOL_HEALTH_QUERY = """
query Health {
    health {
        status
        kvPoolTokens
    }
}
"""

# The CACHE/FEATURE register. Everything here lives ONLY in health and was
# never persisted into a run artifact, so a finished run could not answer the
# questions it was most useful for: did the flow cache actually fire, what
# strategy did this model land on, and did a context refresh wipe the caches
# mid-run (which makes two runs incomparable).
#
# The strategy triple is the load-bearing part: `resident_seq_cache` is a
# REQUEST that memory_can_shift() can refuse, so the effective strategy is
# knowable only from here — which is exactly what OPEN_TASKS §12 needs to tag
# a tier arm with the substrate it actually ran on.
CACHE_HEALTH_QUERY = """
query Health {
    health {
        status
        sessionStrategy
        sessionCanShift
        residentRequested
        residentActive
        nCtxSeq
        flowBuilds
        flowHits
        flowEvicts
        flowCacheEntries
        contextRefreshes
        runawayCaptures
        decodeTpsRecent
        prefillTpsRecent
        memSystemWiredMb
        kvPoolTokens
    }
}
"""

# Session mutations and queries
START_SESSION_MUTATION = """
mutation StartSession($config: SessionConfig!) {
    startSession(config: $config) {
        sessionId
        ttlSeconds
    }
}
"""

END_SESSION_MUTATION = """
mutation EndSession($sessionId: String!) {
    endSession(sessionId: $sessionId)
}
"""

SESSION_SNAPSHOT_MUTATION = """
mutation SessionSnapshot($sessionId: String!, $key: String!) {
    sessionSnapshot(sessionId: $sessionId, key: $key) {
        key
        tokens
        resident
        turnCount
    }
}
"""

PURGE_SNAPSHOT_MUTATION = """
mutation PurgeSnapshot($key: String!) {
    purgeSnapshot(key: $key)
}
"""

# The server's models and which one is active (the admin view of a host).
# LLMVP's models query, the host tools' (one source of its text and its states).
MODELS_QUERY = pdf_extract_lib("llmvp_wire").MODELS_QUERY

# Hot-swap the served model; the name and the drain are variables, never
# interpolated into the document.
SWAP_MODEL_MUTATION = """
mutation SwapModel($name: String!, $drainS: Float!) {
  swapModel(name: $name, drainS: $drainS) { ok name previous rolledBack error }
}
"""

# A session turn: the completion fields plus the turn's identity and why it
# stopped.
SESSION_COMPLETION_QUERY = (
    "query SessionCompletion($request: SessionTurnRequest!) {\n"
    "    sessionCompletion(request: $request) {" + _COMPLETION_FIELDS + """
        sessionTurnId
        endReason""" + "\n    }\n}\n"
)

REWIND_SESSION_TURN_MUTATION = """
mutation RewindSessionTurn($sessionId: String!, $turnId: Int!) {
    rewindSessionTurn(sessionId: $sessionId, turnId: $turnId) {
        ok
        reason
        turnCount
        tokens
    }
}
"""

# GraphQL query for chain-of-thought content from thinking models
THINKING_QUERY = """
query Thinking($requestId: String) {
    thinking(requestId: $requestId) {
        requestId
        content
        complete
        active
    }
}
"""

RUNAWAY_CAPTURE_QUERY = """
query RunawayCapture($requestId: String!) {
    runawayCapture(requestId: $requestId) {
        found
        reason
        text
        responseText
        tokensGenerated
        elidedBytes
    }
}
"""


class InferenceError(Exception):
    """Raised when an inference call fails. ``failure`` is what it failed on
    (as InferenceResult.failure): OTHER unless the raiser knew."""

    def __init__(self, message: str, failure: FailureKind = FailureKind.OTHER):
        super().__init__(message)
        self.failure = failure


# graphql-core quotes the offending request value inside a variable-coercion
# error ("Variable '$input' got invalid value {...}; Field 'x' is not
# defined"), so one refused request can echo a whole prompt or a base64 image
# into the logs. A message longer than this keeps its head and its tail (where
# the reason is) and says how much was cut.
_ERROR_MESSAGE_MAX = 600
_ERROR_MESSAGE_HEAD = 200


def _bounded(message: str) -> str:
    if len(message) <= _ERROR_MESSAGE_MAX:
        return message
    tail = _ERROR_MESSAGE_MAX - _ERROR_MESSAGE_HEAD
    cut = len(message) - _ERROR_MESSAGE_MAX
    return (
        f"{message[:_ERROR_MESSAGE_HEAD]} [... {cut} chars cut ...] {message[-tail:]}"
    )


def _join_errors(errors: list) -> str:
    """A GraphQL ``errors`` list as one line of messages, each bounded."""
    return "; ".join(_bounded(str(e.get("message", e))) for e in errors)


def _failure_of(errors: list) -> tuple[FailureKind, dict]:
    """What a GraphQL ``errors`` list failed on, and the ``extensions`` that
    say so: the first error carrying LLMVP's code decides
    (llmvp/core/errors.py); an error list without one is OTHER."""
    for e in errors:
        ext = e.get("extensions") if isinstance(e, dict) else None
        if isinstance(ext, dict) and ext.get("code"):
            return FailureKind.from_code(ext["code"]), ext
    return FailureKind.OTHER, {}


def _token_record(ref: dict | None) -> TokenRecordRef | None:
    """A reply's ``tokenRecord``, or an error's ``extensions.token_record``."""
    return TokenRecordRef(**ref) if ref else None


def _refused(errors: list) -> InferenceResult:
    """The result of a call LLMVP answered with GraphQL errors: the kind and
    the numbers from the error's extensions, the messages as ``error``."""
    kind, ext = _failure_of(errors)
    result = InferenceResult(
        text="",
        tokens_generated=0,
        finished=False,
        error=f"GraphQL errors: {_join_errors(errors)}",
        failure=kind,
        token_record=_token_record(ext.get("token_record")),
    )
    if kind is FailureKind.DEGENERATE:
        result.degenerate_reason = str(ext.get("reason") or "")
        # The generation produced no usable text but really did burn these
        # tokens; keeping them out of the record made degenerating models look
        # token-efficient. None when the server reports no count.
        tokens = ext.get("tokens_generated")
        result.degenerate_tokens = int(tokens) if tokens else None
    elif kind is FailureKind.OVERSIZE:
        result.oversize = Oversize(
            scope=str(ext.get("scope") or ""),
            prompt_tokens=int(ext.get("prompt_tokens") or 0),
            limit=int(ext.get("limit") or 0),
            min_generation=int(ext.get("min_generation") or 0),
            pinned=int(ext.get("pinned") or 0),
        )
    return result


def graphql_sync(
    endpoint: str,
    query: str,
    variables: dict | None = None,
    timeout: float | None = None,
) -> dict:
    """POST one GraphQL request synchronously; the decoded envelope verbatim
    (``data`` and/or ``errors``). HTTP status and transport errors raise
    (httpx.HTTPError). ``timeout`` None waits as long as the server takes (a
    model swap holds the request open while weights load)."""
    resp = httpx.post(
        endpoint, json={"query": query, "variables": variables or {}}, timeout=timeout
    )
    resp.raise_for_status()
    return resp.json()


#: The warning logged when LLMVP aborts a generation as degenerate. The tier
#: runner counts these lines in an arm's log (agent/tier/runner.py).
DEGENERATE_ABORT_LOG = "Server aborted the generation as degenerate"


def resolve_temperature(
    value: Any,
    model_default: float = 0.7,
) -> float | None:
    """Resolve a temperature value, supporting relative notation.

    Args:
        value: Temperature value — either a float, a string like "t*0.5",
               or None.
        model_default: The model's default temperature (used as 't' in
                       relative expressions).

    Returns:
        Resolved float temperature, or None if value is None.

    Examples:
        >>> resolve_temperature(0.1)
        0.1
        >>> resolve_temperature("t*0.5", model_default=0.7)
        0.35
        >>> resolve_temperature("t*1.2", model_default=0.7)
        0.84
        >>> resolve_temperature(None)
    """
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    if isinstance(value, str):
        # Match "t*{float}" pattern
        match = re.match(r"^t\*(\d+\.?\d*)$", value.strip())
        if match:
            multiplier = float(match.group(1))
            resolved = model_default * multiplier
            logger.debug(
                "Resolved relative temperature: t*%s = %s * %s = %s",
                multiplier,
                model_default,
                multiplier,
                resolved,
            )
            return resolved
        # Try parsing as a plain float string
        try:
            return float(value)
        except ValueError:
            raise InferenceError(
                f"Invalid temperature value: {value!r}. "
                f"Expected a float or 't*{{multiplier}}' format."
            )

    raise InferenceError(f"Invalid temperature type: {type(value).__name__}")


def _request_identity(request_body: dict, *, vision: bool = False) -> str:
    """The id the server will publish on health for this request.

    Two shapes, because the server derives the id differently per path:

    * **Session turns** are already identified by their session id — turns are
      sequential and only one driver issues them, so LLMVP labels the
      generation with the session id rather than inventing a second key. We
      must match on the SAME value, so read it out rather than stamping.
    * **Stateless completions** carry no natural key, so mint one and stamp it
      into the request variables as ``requestId``.

    Returns "" if the body has neither shape (nothing to match on, so the
    watchdog stays in fallback mode rather than matching on a guess), and for
    a ``vision`` request.
    """
    variables = (request_body or {}).get("variables") or {}
    request_vars = variables.get("request")
    if not isinstance(request_vars, dict):
        return ""
    session_id = request_vars.get("sessionId")
    if session_id:
        return str(session_id)
    # VISION TAKES NO requestId. `VisionCompletionRequest` is deliberately
    # narrower than `CompletionRequest`, and GraphQL rejects the WHOLE
    # request for one undeclared field — every vision call failed with
    # "Field 'requestId' is not defined by type 'VisionCompletionRequest'"
    # until this check existed. Fall back to id-less watchdog mode, which
    # this function already documents as the honest answer when there is
    # nothing to match on.
    if vision:
        return ""
    request_id = f"ouro-{uuid.uuid4().hex[:16]}"
    request_vars["requestId"] = request_id
    return request_id


def _asked_by() -> dict | None:
    """Whose generation the next call is, for its token record: the bound
    step's mission and place, and the id its history row will have (minted
    here, so that the server's file names the turn even when no reply ever
    comes back). None outside a mission's step."""
    ctx = step_fields()
    if ctx is None or not ctx["mission_id"]:
        return None
    return {
        "missionId": str(ctx["mission_id"]),
        "turnId": new_turn_id(),
        "cycle": int(ctx["cycle"] or 0),
        "flow": str(ctx["flow"] or ""),
        "step": str(ctx["step"] or ""),
    }


def _requested_effort(config_overrides: dict | None) -> int | None:
    """The effort a call asks for, or None (the server's default_effort).

    `effort` is the field; a legacy `reasoning` name still arriving in a
    config dict (a dev script, an old history row) is read through the same
    fixed table LLMVP uses for its deprecated alias, so the request goes out
    in one form. OURO_REASONING_OFF=1 drops it either way.
    """
    if not config_overrides or reasoning_off():
        return None
    value = config_overrides.get("effort")
    if value is None:
        value = config_overrides.get("reasoning")
    try:
        return coerce_effort(value)
    except ValueError as e:
        raise InferenceError(str(e)) from e


# FALLBACK-ONLY ceilings on tokens a single generation may produce before the
# health watchdog cancels it as a runaway. They bound the Qwen3-Next repetition
# bug (unclamped Gated-DeltaNet decay) which otherwise generates to max_tokens
# (262k) — observed as both a ~79-min session hang AND a ~20-min completion
# (whole-file rewrite) runaway. The stall watchdog can't catch those: a
# repetition loop keeps tokens *advancing*, so only a token ceiling stops it.
#
# Two tiers because legitimate output sizes differ:
#   - session turns (diagnosis menus ~64 tok, conclude ~1-2k, AST symbol edits
#     a few k) never approach 32k.
#   - completions (whole-file rewrites, multi-file scaffolds) legitimately reach
#     ~10-24k, so the ceiling sits higher with headroom — still far below 262k.
#
# WHY FALLBACK-ONLY (2026-07-28). LLMVP now detects degeneration itself, and far
# better than a token count can: RepetitionGuard aborts token-level collapse
# within tens of tokens, and the long-cycle guard catches paragraph-scale orbits
# every ~2k tokens — the latter built for THIS exact Qwen3-Next failure, whose
# post-mortem records "130k+ tokens, 43 watchdog cancellations, text discarded".
# Both name a reason and dump the specimen. A blind token count cannot tell
# 46k tokens of chain-of-thought from 46k tokens of loop, and on 2026-07-28 it
# guessed wrong: a qwen3.6-35b batch turn was cancelled at 49,987 tokens, 200s
# before the server delivered a complete, correct eleven-file artifact.
#
# So when health names the request (LLMVP, tracker-served) the server owns the
# degeneration verdict and these are advisory only. They still CANCEL where no
# verdict is available — a remote-provider passthrough that never touches the
# tracker, or a call that carries no id to match on.
SESSION_RUNAWAY_TOKEN_CEILING = 32768
COMPLETION_RUNAWAY_TOKEN_CEILING = 49152
# Guard G1 — last-resort prompt-size backstop. The per-source fits
# (agent/context_fit.py) keep every prompt inside the window; if one slips
# through, the dynamic prompt is bounded, a LOUD warning is logged and a
# PromptBackstop row is recorded, rather than crashing the server (the
# llama_decode code -1 / 29M-token overflow). Since 2026-09-26 it is sized to
# the SERVING window (health.nCtxSeq) less what the context already holds and
# the turn's output reserve, and it covers session turns. This fixed character
# ceiling is only the fallback when the server does not report a window, or
# the call targets a named registry model the local health does not describe.
PROMPT_CHAR_CEILING = 480_000
# The serving window is re-read at most this often — it changes only when
# the served model does.
_WINDOW_TTL_S = 60.0


_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1", "[::1]")


def _image_part(endpoint: str, image_path: str) -> dict:
    """The visionCompletion image part for `image_path` on `endpoint`.

    A path for a server on this host; a base64 data URL for any other host
    (2026-09-29: the ocr lane routed to the 3060 box at 192.168.1.76, which
    cannot open /home/... paths on this machine).
    """
    import base64
    import mimetypes
    from urllib.parse import urlparse

    host = (urlparse(endpoint).hostname or "localhost").lower()
    if host in _LOCAL_HOSTS:
        return {"path": image_path}
    mime = mimetypes.guess_type(image_path)[0] or "image/png"
    with open(image_path, "rb") as fh:
        data = base64.b64encode(fh.read()).decode("ascii")
    return {"url": f"data:{mime};base64,{data}"}


class InferenceEffect:
    """GraphQL client for LLMVP inference.

    Constructs GraphQL queries, sends HTTP requests to the LLMVP endpoint,
    and parses responses into InferenceResult.

    Args:
        endpoint: The LLMVP GraphQL endpoint URL.
        model_default_temperature: Default temperature for the model
            (used to resolve relative temperature values like "t*0.5").
        model: Optional LLMVP registry model name for ALL completions
            from this effect (a remote provider entry or the active
            local config). Per-call config_overrides["model"] wins.
    """

    def __init__(
        self,
        endpoint: str = DEFAULT_LLMVP_ENDPOINT,
        model_default_temperature: float = 0.7,
        model: str | None = None,
    ) -> None:
        self._endpoint = endpoint
        self._model_default_temperature = model_default_temperature
        self._model = model
        self._client: httpx.AsyncClient | None = None
        # Serving window cache for the prompt backstop (see fit_prompt).
        self._window: int = 0
        self._window_at: float = 0.0
        # Called with the PromptBackstop fields when the backstop fires;
        # LocalEffects records it as a history event.
        self.on_backstop: Any = None
        # Session ids this client currently holds open. A memoryful session
        # CHECKS OUT its backend instance and keeps it across turns (seq 0
        # stays resident so the next turn skips prefill) — see the checkout
        # comment in llama_cpp_backend.acquire_instance. So while this set is
        # non-empty we are holding a seat, and a "busy" verdict on any other
        # call may be us blocking ourselves. Used by _is_self_deadlock.
        self._open_sessions: set[str] = set()
        # How long each claim can be TRUSTED (FIX_LIST tier_20260924 §11.2).
        # The server reaps a session idle past its TTL — the TTL monitor
        # between TTL and 2×TTL after the last turn, the orphan reaper at
        # 2×TTL on a 60 s sweep — and nothing tells this client when it
        # does: the STALENESS ESCAPE in session_turn needs a later turn on
        # that id, and a session a flow leaked is never spoken to again. 24
        # such claims by the end of one run made every later "busy" fail
        # fast for a week. So a claim carries the moment the server can no
        # longer be holding its seat (`inf` while a turn is in flight — a
        # live generation is the opposite of idle, however long it runs) and
        # its bound in seconds; _live_claims drops the ones past it. A claim
        # with no stamp (set directly) is trusted: pessimism is the cheap
        # side, as _is_self_deadlock explains.
        self._claim_live_until: dict[str, float] = {}
        self._claim_bound_s: dict[str, float] = {}
        # Health-watchdog timing. INSTANCE attributes, not function-local
        # constants, so tests can shrink them (TESTING.md: "timing knobs used
        # by drains/settles should be instance attributes"). The watchdog is
        # the ONLY bound on a request — inference runs with httpx
        # timeout=None — so its decisions have to be exercisable, and with
        # 60s/30s baked in nothing could reach them in a test.
        self._watchdog_grace_s: float = 60  # don't poll during the first 60s
        self._watchdog_poll_s: float = 30  # health check interval
        self._watchdog_stall_s: float = 60  # cancel after this long with no tokens
        # Explicit override for the eval-phase ceiling. None keeps the shipped
        # behavior: OURO_EVAL_STUCK_S (default 300s), raised to 2x the
        # server-advertised expectedEvalSeconds when it offers one.
        self._watchdog_eval_stuck_s: float | None = None
        # Retries for TRANSIENT infrastructure failures (capacity/connection).
        # Instance attribute so tests can drive the loop without waiting on the
        # real backoff, same rule as the watchdog knobs above.
        self._transient_retries: int = knob("OURO_TRANSIENT_RETRIES")

    @staticmethod
    def _put_effort(request_vars: dict, effort: int | None) -> None:
        """Put ``effort`` on the request. None sends nothing (LLMVP applies
        the serving config's default_effort). 0 is a real request — "no
        thinking where the model can switch it off" — so never test it for
        truth."""
        if effort is not None:
            request_vars["effort"] = int(effort)

    def _sampling_vars(self, config_overrides: dict | None) -> dict[str, Any]:
        """The request variables a call's config asks for: temperature
        (relative values resolved against the model default), maxTokens,
        grammar, the reasoning effort and the routing lean."""
        out: dict[str, Any] = {}
        overrides = config_overrides or {}
        if "temperature" in overrides:
            temp = resolve_temperature(
                overrides["temperature"], self._model_default_temperature
            )
            if temp is not None:
                out["temperature"] = temp
        if overrides.get("max_tokens") is not None:
            out["maxTokens"] = int(overrides["max_tokens"])
        if overrides.get("grammar") is not None:
            out["grammar"] = overrides["grammar"]
        # Reasoning EFFORT (0-100, the effort line): the server resolves it to
        # the serving format's nearest setting for this request only -- a
        # pinned head on head-swap families (spliced mid-session), the think
        # gate on gate families. None/absent -> the config's default_effort.
        self._put_effort(out, _requested_effort(config_overrides))
        # The routing lean of a streamed model (agent/lean.py). None/absent ->
        # the config's; 0 is a request, the model's own routing.
        try:
            lean = coerce_lean(overrides.get("lean"))
        except ValueError as e:
            raise InferenceError(str(e)) from e
        if lean is not None:
            out["lean"] = lean
        return out

    async def _post(
        self, query: str, variables: dict | None, timeout: float | None
    ) -> dict:
        """POST one GraphQL operation on the shared client; the decoded
        envelope. ``timeout`` None = the client's (none: the watchdog bounds
        inference). HTTP status and transport errors raise."""
        client = await self._get_client()
        body: dict[str, Any] = {"query": query}
        if variables is not None:
            body["variables"] = variables
        kw = {} if timeout is None else {"timeout": timeout}
        response = await client.post(self._endpoint, json=body, **kw)
        response.raise_for_status()
        return response.json()

    async def _graphql(
        self,
        query: str,
        variables: dict | None = None,
        *,
        timeout: float | None = 10.0,
    ) -> tuple[dict, str]:
        """(the ``data`` object or {}, the joined error messages or "") of
        one operation. HTTP status and transport errors raise; each caller
        keeps its own policy for them and for an ``errors`` envelope."""
        envelope = await self._post(query, variables, timeout)
        errors = envelope.get("errors")
        return envelope.get("data") or {}, _join_errors(errors) if errors else ""

    async def _get_client(self) -> httpx.AsyncClient:
        """Lazy-initialize the HTTP client.

        No fixed timeout — the health polling watchdog handles
        stall detection. This prevents killing productive long
        generations (e.g., 25K token multi-file output).
        """
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=None)
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def cache_health(self) -> dict:
        """The cache/feature register, or {} if the server does not report it.

        Best-effort by construction: GraphQL errors, a timeout or a transport
        blip must never fail a run for a telemetry read. Callers treat {} as
        "not reported" and record nothing rather than recording a zero — a
        zero here would be indistinguishable from "the flow cache never
        fired", which is the exact question this exists to answer.
        """
        try:
            data, err = await self._graphql(CACHE_HEALTH_QUERY)
        except Exception:  # noqa: BLE001 — telemetry never breaks a run
            return {}
        return {} if err else data.get("health") or {}

    async def pool_health(self) -> dict:
        """Fetch the pool-sizing health facts (status, kvPoolTokens).

        Returns {} on ANY failure — connection error, GraphQL errors, or
        empty data — so callers fall back to their static budget without
        exception handling. A sizing hint must never fail a fan-out.
        """
        try:
            data, err = await self._graphql(POOL_HEALTH_QUERY)
        except Exception:  # noqa: BLE001 — downgrade to "not reported"
            return {}
        return {} if err else data.get("health") or {}

    async def token_count(
        self, texts: list[str], model: str = "", timeout: float = 15.0
    ) -> list[int]:
        """Exact token counts from the SERVING model's own tokenizer.

        Returns [] on any failure — an empty result means "size it the old
        way", so a caller degrades to its estimate instead of blocking on
        a sizing hint. Batched because the question is usually asked about
        a whole fan-out at once.
        """
        query = (
            "query TokenCount($texts:[String!]!,$model:String!)"
            "{ tokenCount(texts:$texts, model:$model)"
            "{ counts total nVocab error } }"
        )
        try:
            data, err = await self._graphql(
                query, {"texts": list(texts), "model": model}, timeout=timeout
            )
            if err:
                return []
            tc = data.get("tokenCount") or {}
            if tc.get("error"):
                logger.debug("token_count server error: %s", tc["error"])
                return []
            counts = tc.get("counts") or []
            return [int(c) for c in counts]
        except Exception as e:  # noqa: BLE001 — a sizing hint never fails a caller
            logger.debug("token_count failed: %s", e)
            return []

    async def raw_graphql(
        self, query: str, timeout: float = 10.0, variables: dict | None = None
    ) -> dict:
        """POST a query and return the decoded envelope verbatim.

        Unlike pool_health this does NOT swallow `errors`: a caller that
        needs to tell "the server refused this" from "the server is
        unreachable" (a transient worth retrying) cannot do it from an empty
        dict. Raises on transport failure for the same reason.
        """
        return await self._post(query, variables, timeout)

    async def model_states(self, timeout: float = 30.0) -> dict[str, str]:
        """{registry name: state} from the models query (llmvp_wire.MODEL_STATES:
        active, hot, unloaded, cold). Raises on transport failure
        (raw_graphql)."""
        data = await self.raw_graphql(MODELS_QUERY, timeout=timeout)
        models = ((data or {}).get("data") or {}).get("models") or []
        return {str(m["name"]): str(m.get("state")) for m in models if m.get("name")}

    async def active_model(self, timeout: float = 30.0) -> str | None:
        """The name of the server's active model, None when none is active.
        Raises on transport failure (raw_graphql)."""
        states = await self.model_states(timeout=timeout)
        return next((name for name, s in states.items() if s == "active"), None)

    async def swap_model(
        self, name: str, drain_s: float, timeout: float = 1800.0
    ) -> dict:
        """swapModel to `name`, its lanes given `drain_s` to finish: the
        decoded envelope verbatim (data.swapModel {ok name previous rolledBack
        error}, or errors). Raises on transport failure (raw_graphql)."""
        return await self.raw_graphql(
            SWAP_MODEL_MUTATION,
            timeout=timeout,
            variables={"name": name, "drainS": float(drain_s)},
        )

    async def fetch_thinking(self, request_id: str = "") -> str:
        """Fetch chain-of-thought content from the last inference call.

        Returns the thinking/CoT content captured by the LLMVP generation
        tracker. Available when the model uses a thinking delimiter.

        Args:
            request_id: Optional correlation ID. If empty, returns thinking
                        from the most recent generation.

        Returns:
            The thinking content string, or empty string if unavailable.
        """
        variables = {"requestId": request_id} if request_id else {}
        try:
            data, err = await self._graphql(THINKING_QUERY, variables, timeout=5.0)
        except Exception as e:
            logger.debug("Failed to fetch thinking: %s", e)
            return ""
        if err:
            logger.debug("Thinking query errors: %s", err)
            return ""
        return (data.get("thinking") or {}).get("content", "")

    async def fetch_runaway_capture(self, request_id: str) -> dict | None:
        """Fetch the server's partial-text capture of an aborted generation.

        When the server kills a generation as degenerate it discards the
        stream but dumps the partial text to its runaway-capture log,
        keyed by the correlation id we minted. The batch slicer uses this
        to salvage completed FILE blocks out of an aborted mega-turn
        instead of regenerating everything serially.

        Returns {"response", "text", "reason", "tokens_generated",
        "elided_bytes"} or None when no capture matched (capture rotation, or
        a dump that failed server-side). Never raises.

        "response" is the part of the capture OUTSIDE the model's reasoning,
        and the only part to salvage from: a code block inside reasoning is a
        working draft (DeepSeek-V4.1, tier_20261205-234225: five "files"
        sliced out of a batch turn that never left its think block, two of
        them sketches abbreviated with ``...``). It is "" when the generation
        never left its reasoning and None when the server could not tell the
        two apart. "text" is the whole raw stream, for logs only.
        """
        if not request_id:
            return None
        try:
            data, err = await self._graphql(
                RUNAWAY_CAPTURE_QUERY, {"requestId": request_id}, timeout=15.0
            )
            if err:
                logger.debug("Runaway capture query errors: %s", err)
                return None
            cap = data.get("runawayCapture") or {}
            if not cap.get("found"):
                return None
            return {
                "response": cap.get("responseText"),
                "text": cap.get("text", "") or "",
                "reason": cap.get("reason", "") or "",
                "tokens_generated": int(cap.get("tokensGenerated") or 0),
                "elided_bytes": int(cap.get("elidedBytes") or 0),
            }
        except Exception as e:  # noqa: BLE001 — salvage is best-effort
            logger.debug("Failed to fetch runaway capture: %s", e)
            return None

    @staticmethod
    def _guard_prompt_size(prompt: str, static_prefix: str | None) -> str:
        """Last-resort prompt-size backstop (Guard G1). The per-source guards keep
        prompts well under the context window; an over-ceiling prompt HERE means an
        upstream guard missed — so bound the dynamic tail (keep the cacheable static
        prefix intact) and LOG LOUDLY. Never a silent truncation: visibility is the
        point, because the model would otherwise misread a quietly-cut prompt."""
        budget = PROMPT_CHAR_CEILING - len(static_prefix or "")
        if budget <= 0 or len(prompt) <= budget:
            return prompt
        logger.warning(
            "PROMPT-SIZE BACKSTOP fired: static=%d + dynamic=%d chars exceeds the "
            "%d ceiling — an upstream context guard (G2 scan / G3 terminal / G4 "
            "session) missed this. Bounding the dynamic tail; investigate the source.",
            len(static_prefix or ""),
            len(prompt),
            PROMPT_CHAR_CEILING,
        )
        return bound_head_tail(
            prompt,
            budget,
            lambda omitted: f"\n\n… [BACKSTOP: {omitted} chars bounded — an "
            "upstream guard missed this; re-query a narrower slice] …\n\n",
        )

    async def _serving_window(self) -> int:
        """The per-sequence window LLMVP reports (``health.nCtxSeq``), cached
        for _WINDOW_TTL_S. 0 when the server does not say, or when this
        effect targets a named registry model — the local health does not
        describe a remote model's window."""
        if self._model:
            return 0
        now = time.monotonic()
        if self._window and now - self._window_at < _WINDOW_TTL_S:
            return self._window
        try:
            n = int((await self.cache_health()).get("nCtxSeq") or 0)
        except Exception:  # noqa: BLE001 — the guard never fails a call
            n = 0
        self._window, self._window_at = n, now
        return n

    async def fit_prompt(
        self,
        prompt: str,
        static_prefix: str | None = None,
        *,
        used: int = 0,
        config_overrides: dict | None = None,
        session_id: str = "",
    ) -> str:
        """Guard G1 against the serving window. The prompt unchanged when it
        fits beside ``used`` (what the context already holds — a session's
        occupancy) and the output reserve (the turn's max_tokens, else
        context_fit.OUTPUT_RESERVE); otherwise its dynamic part bounded
        head + tail with an in-band marker, a loud warning, and a
        PromptBackstop report. The static prefix is never cut (it is the
        cacheable part). Unknown window → the fixed character ceiling.

        Cheap on the common path: a token covers at least one character for
        the tokenizers served, so a prompt with fewer characters (x the
        chat-template margin) than free tokens fits without asking the
        server to count."""
        from agent.context_fit import OUTPUT_RESERVE, UNKNOWN_WINDOW, measure
        from agent.scheduler.capacity_model import TOKENIZE_MARGIN

        overrides = config_overrides or {}
        mt = overrides.get("max_tokens")
        reserve = int(mt) if mt else OUTPUT_RESERVE
        static = static_prefix or ""
        upper = (len(prompt) + len(static)) * TOKENIZE_MARGIN
        # Fits even the smallest window any configured model serves: no need
        # to ask the server which window this one is.
        if upper + int(used or 0) + reserve <= UNKNOWN_WINDOW:
            return prompt
        window = 0 if overrides.get("model") else await self._serving_window()
        if window <= 0:
            return self._guard_prompt_size(prompt, static_prefix)
        free = window - int(used or 0) - reserve
        if upper <= free:
            return prompt
        (static_tok, prompt_tok), how = await measure(self, [static, prompt])
        if static_tok + prompt_tok <= free:
            return prompt
        report = {
            "session_id": session_id,
            "window": window,
            "used": int(used or 0),
            "reserve": reserve,
            "static_tokens": static_tok,
            "prompt_tokens": prompt_tok,
            "prompt_chars": len(prompt),
            "how": how,
        }
        budget_tok = free - static_tok
        if budget_tok <= 0:
            logger.warning(
                "PROMPT-SIZE BACKSTOP: the context is already full — %d used + "
                "%d reserve + %d static of a %d window. Sending the %d-token "
                "prompt as it is; the server will refuse it. An upstream fit "
                "missed: investigate the source.",
                int(used or 0),
                reserve,
                static_tok,
                window,
                prompt_tok,
            )
            await self._report_backstop(
                {**report, "kept_chars": len(prompt), "bounded": False}
            )
            return prompt
        marker_chars = 200
        keep = max(0, int(len(prompt) * budget_tok / max(prompt_tok, 1)) - marker_chars)
        omitted = len(prompt) - keep
        logger.warning(
            "PROMPT-SIZE BACKSTOP fired: a %d-token prompt (%s) beside %d used, "
            "%d static and %d reserve in a %d window — bounding %d chars of the "
            "dynamic part. An upstream fit missed: investigate the source.",
            prompt_tok,
            how,
            int(used or 0),
            static_tok,
            reserve,
            window,
            omitted,
        )
        bounded = bound_head_tail(
            prompt,
            keep,
            lambda n: f"\n\n… [BACKSTOP: {n} chars bounded to fit the {window:,}-token "
            "window — an upstream fit missed this; re-query a narrower slice] …\n\n",
        )
        await self._report_backstop({**report, "kept_chars": keep, "bounded": True})
        return bounded

    async def _report_backstop(self, fields: dict) -> None:
        cb = self.on_backstop
        if cb is None:
            return
        try:
            r = cb(fields)
            if inspect.isawaitable(r):
                await r
        except Exception:  # noqa: BLE001 — a report never fails the call
            logger.debug("backstop report failed", exc_info=True)

    async def run_inference(
        self,
        prompt: str,
        config_overrides: dict | None = None,
        static_prefix: str | None = None,
        flow_key: str | None = None,
    ) -> InferenceResult:
        """Send a completion request to LLMVP.

        Uses a health-polling watchdog for long-running generations:
        the HTTP request uses a moderate initial timeout, and if the
        generation is still actively producing tokens (verified via
        the health endpoint), the request is retried with an extended
        timeout. This avoids killing productive long generations while
        still catching stuck instances.

        Args:
            prompt: The prompt text.
            config_overrides: Optional dict with 'temperature', 'max_tokens',
                'effort' (int 0-100; 0 = no thinking, absent = the server's
                default_effort), 'lean' (agent/lean.py), etc.

        Returns:
            InferenceResult with the model's response.
        """
        client = await self._get_client()

        # Last-resort prompt-size backstop (Guard G1), sized to the serving
        # window — keep the static prefix intact, bound only the dynamic part
        # if an upstream fit missed.
        prompt = await self.fit_prompt(
            prompt, static_prefix, config_overrides=config_overrides
        )

        # Build the request variables
        request_vars: dict[str, Any] = {"prompt": prompt}

        # Per-flow KV cache (opt-in server-side). Sent only when both are
        # present; the server ignores them unless flow_kv_cache is enabled.
        if static_prefix and flow_key:
            request_vars["staticPrefix"] = static_prefix
            request_vars["flowCacheKey"] = flow_key
        request_vars.update(self._sampling_vars(config_overrides))

        # Registry model routing (multi-model Phase 4): per-call override
        # beats the effect-level default; absent -> the server's resident
        # model, exactly as before.
        model = (config_overrides or {}).get("model") or self._model
        if model:
            request_vars["model"] = str(model)
        asked_by = _asked_by()
        if asked_by:
            request_vars["askedBy"] = asked_by

        request_body = {
            "query": COMPLETION_QUERY,
            "variables": {"request": request_vars},
        }

        # Use the watchdog-backed request for non-session inference. The
        # completion ceiling is the FALLBACK bound for calls the server cannot
        # name; where LLMVP can, its repetition and long-cycle guards own
        # runaways and the watchdog only checks liveness.
        result = await self._request_with_health_watchdog(
            client,
            request_body,
            runaway_token_ceiling=COMPLETION_RUNAWAY_TOKEN_CEILING,
        )
        result.temperature_sent = request_vars.get("temperature")
        result.turn_id = asked_by["turnId"] if asked_by else ""
        return result

    async def run_vision(
        self,
        prompt: str,
        image_path: str,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        effort: int | None = None,
    ) -> InferenceResult:
        """One image + text in, completion out, over the SAME transport.

        `image_path` is sent as a PATH to a server on this host: it reads the
        file only when it resolves under model.vision_image_roots, so the
        workspace has to live under one of those roots — and when it does, a
        page render costs no encode/decode round-trip. A server on ANOTHER
        host cannot read this host's paths, so it gets the image inline as a
        data URL (_image_part), the form the OCR tool already sends remotely.

        `model` routes to a hot secondary (e.g. "paddle-ocr-vl" for OCR).

        `effort` (0-100, formerly a `reasoning` level) is DECLARED BY THE
        CALLER (D1, operator 2026-12-04: "have the callers set the effort they
        expect and leave default_effort the global default"):
          * 0 -- no thinking wherever the server can switch it off: muse's
            content channel is forced, a gate family's gate closed. The
            answer is raw, so a prompt that invites deliberation gets it in
            `text`; give this mode transcription/description work (every
            figure and OCR reader sends 0).
          * > 0 -- the model thinks in its own channel and `text` is the final
            channel only (the text path's FSM; LLMVP 2026-10-02): judging.
          * None -- the serving config's default_effort (muse rests at 10,
            which thinks).
        """
        client = await self._get_client()
        request_vars: dict[str, Any] = {
            "prompt": prompt,
            "images": [_image_part(self._endpoint, image_path)],
        }
        if max_tokens is not None:
            request_vars["maxTokens"] = int(max_tokens)
        if temperature is not None:
            request_vars["temperature"] = float(temperature)
        # The ROUTE'S model, as the text path does (per-call override first).
        # Without it a routed vision call was answered by whatever the remote
        # host had resident -- silently, if that was a different model. LLMVP
        # refuses a named model that is not loaded ("a completion never loads
        # weights"), which turns that silent swap into a declined round.
        model = model or self._model
        if model:
            request_vars["model"] = str(model)
        # `is not None`, never truth: 0 is a real request (no thinking).
        try:
            self._put_effort(request_vars, coerce_effort(effort))
        except ValueError as e:
            raise InferenceError(str(e)) from e
        request_body = {
            "query": VISION_MUTATION,
            "variables": {"request": request_vars},
        }
        return await self._request_with_health_watchdog(
            client, request_body, response_key="visionCompletion"
        )

    # Backoff between attempts. The server has ALREADY waited backend_timeout
    # (180s) before reporting busy, so an instant retry is pointless — these
    # are chosen to ride out a long generation finishing on the other seat.
    _TRANSIENT_BACKOFF_S = (5.0, 15.0, 45.0)

    @staticmethod
    def _is_transient(result: InferenceResult) -> bool:
        """The infrastructure could not take this request right now, as
        opposed to "the model produced nothing": no free seat (BUSY), a
        refusal LLMVP says a retry may cure (RETRIABLE: an engine stall,
        eviction or rebuild, a model swap), or a connection that could not be
        made. ONLY these retry. Deliberately NOT included: a connection lost
        mid-request or a timeout (the server may still be working, and
        retrying stacks load — that is how the 07-26 orphan prefill was made),
        watchdog aborts (already a considered decision), and GraphQL schema
        errors (a bug, not weather). Each kind's answer is FailureKind.retried
        (agent/effects/protocol.py _READINGS, every kind stated): a model not
        loaded, or deliberately unloaded, is refused the same way again."""
        return (
            result.failure is not None and result.failure.retried
        ) or result.connect_failed

    def _is_self_deadlock(self, result: InferenceResult) -> bool:
        """True when the seat we are waiting for is one we are holding.

        A memoryful session checks its instance out and keeps it BETWEEN
        turns, by design. When a stateless call is issued inside that
        session's lifetime and the pool is at its limit, the only seat is
        ours and no amount of waiting frees it: the mission blocks on itself.

        Live on 2026-08-24 (qwen3.8 polish run): a diagnosis session finished
        turn 4 and kept its pin; the fix path dispatched data_patch, whose
        translation is a STATELESS completion; it burned the whole 4-attempt
        ladder over ~10 minutes and gave up 52ms before the session's own
        turn 5 began. One in three data_patch dispatches that night.

        Deliberately keyed on capacity only ("busy"), never on connection
        errors — a dropped connection is real weather and must still retry.

        Slightly pessimistic when the pool has been scaled past one seat and
        the exhaustion is genuinely someone else's: we then skip a retry that
        might have worked. That trade is deliberate. The cost of failing fast
        is one cheap fallback (data_patch defers to the full rewrite, which
        already carries the repair); the cost of waiting on ourselves is
        minutes of wall-clock per occurrence and, under an event-driven wait
        rather than a bounded ladder, a hang with no fallback at all.
        """
        if not self._live_claims():
            return False
        return result.failure is FailureKind.BUSY

    # The server's defaults for a session's life: the TTL a start sends when
    # the caller names none (SessionConfig.ttl_seconds), and the orphan
    # reaper's sweep period (core/session_manager._orphan_reaper), which
    # force-ends anything idle past 2×TTL.
    _DEFAULT_SESSION_TTL_S = 300.0
    _SESSION_REAPER_SWEEP_S = 60.0

    def _claim_bound(self, ttl_seconds: float) -> float:
        """Seconds of idleness after which the server has certainly released
        the seat: the orphan reaper's 2×TTL plus one sweep."""
        return 2.0 * float(ttl_seconds) + self._SESSION_REAPER_SWEEP_S

    def _stamp_claim(self, session_id: str, *, in_flight: bool = False) -> None:
        """Mark the claim live: indefinitely while its turn runs, else until
        the server's reaper bound from now. A no-op for an id we never
        claimed."""
        if session_id not in self._open_sessions:
            return
        if in_flight:
            self._claim_live_until[session_id] = float("inf")
            return
        bound = self._claim_bound_s.get(
            session_id, self._claim_bound(self._DEFAULT_SESSION_TTL_S)
        )
        self._claim_live_until[session_id] = time.monotonic() + bound

    def _drop_claim(self, session_id: str) -> None:
        self._open_sessions.discard(session_id)
        self._claim_live_until.pop(session_id, None)
        self._claim_bound_s.pop(session_id, None)

    def _live_claims(self) -> set[str]:
        """The session ids the server can still be holding a seat for. A
        claim idle past its bound is dropped here, with a note: the server
        reaped it without telling us."""
        now = time.monotonic()
        for sid in list(self._open_sessions):
            until = self._claim_live_until.get(sid)
            if until is not None and until <= now:
                logger.info(
                    "Session claim %s dropped: idle past the server's reaper "
                    "bound (%.0fs), so the seat is no longer ours",
                    sid,
                    self._claim_bound_s.get(
                        sid, self._claim_bound(self._DEFAULT_SESSION_TTL_S)
                    ),
                )
                self._drop_claim(sid)
        return set(self._open_sessions)

    async def _request_with_health_watchdog(
        self,
        client: httpx.AsyncClient,
        request_body: dict,
        response_key: str = "completion",
        runaway_token_ceiling: int | None = None,
    ) -> InferenceResult:
        """Run the request, retrying TRANSIENT infrastructure failures.

        Why this exists (2026-07-26): a mistral boss run died five minutes in
        because a leaked prefill held the single seat, the request came back
        "All inference instances are busy", and design_initial's resolver
        cannot tell that from "the model generated nothing" — both have
        tokens_generated == 0, and its catch-all routes to a TERMINAL failure.
        A seven-hour mission ended on a condition that cleared by itself
        moments later. Five planning steps share that resolver shape.

        The retry belongs HERE rather than in each flow: capacity is
        infrastructure, not flow semantics, and asking every flow author to
        handle "busy" is how one gets missed. Each attempt carries its own
        watchdog, so a slow generation is still bounded normally.
        """
        attempts = self._transient_retries + 1
        result = None
        for i in range(attempts):
            result = await self._request_once_with_watchdog(
                client, request_body, response_key, runaway_token_ceiling
            )
            if not self._is_transient(result):
                return result
            if self._is_self_deadlock(result):
                # ERROR, not warning: this is a structural condition (a call
                # shape that cannot be served while we hold a session), not
                # capacity weather, and the caller's fallback is about to be
                # taken on the strength of it.
                live = self._live_claims()
                logger.error(
                    "Inference refused and NOT retried: the pool is at its "
                    "limit and this client holds %d open session(s) (%s) — "
                    "the seat is ours, so waiting cannot free it. Failing "
                    "fast to the caller's fallback. %s",
                    len(live),
                    ", ".join(sorted(live))[:120],
                    result.error,
                )
                return result
            if i < attempts - 1:
                delay = self._TRANSIENT_BACKOFF_S[
                    min(i, len(self._TRANSIENT_BACKOFF_S) - 1)
                ]
                # WARNING, not debug: a silent retry is indistinguishable from
                # a healthy call, and this whole class of bug hides in that gap.
                logger.warning(
                    "Transient inference failure (attempt %d/%d): %s — "
                    "retrying in %.0fs",
                    i + 1,
                    attempts,
                    result.error,
                    delay,
                )
                await asyncio.sleep(delay)
        logger.error(
            "Transient inference failure persisted after %d attempts: %s",
            attempts,
            result.error if result else "no result",
        )
        return result

    async def _request_once_with_watchdog(
        self,
        client: httpx.AsyncClient,
        request_body: dict,
        response_key: str = "completion",
        runaway_token_ceiling: int | None = None,
    ) -> InferenceResult:
        """Execute an inference request with a health-polling LIVENESS watchdog.

        Strategy:
        1. Fire the request with no fixed timeout (httpx timeout=None).
        2. Concurrently run a watchdog that polls LLMVP health every 30s.
        3. Act ONLY on health that names this request (``requestId``). The
           tracker is a single-slot singleton, so an unmatched snapshot is
           somebody else's generation and says nothing about ours.
        4. Cancel on LIVENESS failures against our own numbers: tokens stalled
           past the threshold, prompt eval overrunning the server's own
           estimate, zero tokens and stalled. A wedged server cannot report its
           own death — this is the part no server-side detector can replace.
        5. Leave CONTENT judgement to the server. LLMVP's repetition and
           long-cycle guards abort degenerate generations themselves, name the
           reason and dump the specimen; the watchdog relays that verdict
           instead of guessing at it from a token count.
        6. Fall back to the historical token-ceiling behavior only where no
           identity is available (a vision call, remote-provider passthrough).

        ``response_key`` selects the GraphQL payload field — "completion" for
        normal completions, "sessionCompletion" for memoryful session turns.

        Productive long generations are never killed; stuck ones still are.
        """

        async def _do_request() -> InferenceResult:
            """The actual HTTP request."""
            try:
                response = await client.post(self._endpoint, json=request_body)
                response.raise_for_status()
                data = response.json()

                if "errors" in data:
                    refused = _refused(data["errors"])
                    if refused.degenerate:
                        # The server caught a loop and named it. This is the
                        # verdict the watchdog used to approximate with a token
                        # ceiling; log it as such rather than burying it in the
                        # generic GraphQL-error line.
                        logger.warning(
                            DEGENERATE_ABORT_LOG + ": %s",
                            _join_errors(data["errors"]),
                        )
                    else:
                        logger.error(
                            "GraphQL inference errors (%s): %s",
                            refused.failure.value,
                            _join_errors(data["errors"]),
                        )
                    return refused

                completion = data["data"][response_key]
                # VisionCompletionResponse is deliberately NARROWER than
                # CompletionResponse — no tokensGenerated, no finished, no
                # cache fields (a zero there would read as a cache MISS,
                # which is a different and false claim from "this path has
                # no cache"). Read the two required fields tolerantly so one
                # response shape does not need a second parser.
                return InferenceResult(
                    text=completion["text"],
                    tokens_generated=int(
                        completion.get("tokensGenerated")
                        or completion.get("generatedTokens")
                        or 0
                    ),
                    finished=bool(completion.get("finished", True)),
                    truncated=completion.get("truncated", False),
                    # Cache-aware counts — .get with defaults so a server that
                    # doesn't yet return these degrades to whitespace fallback.
                    prompt_tokens=completion.get("promptTokens", 0) or 0,
                    cached_prefix_tokens=completion.get("cachedPrefixTokens", 0) or 0,
                    fresh_prefill_tokens=completion.get("freshPrefillTokens", 0) or 0,
                    generated_tokens=completion.get("generatedTokens", 0) or 0,
                    reasoning_tokens=completion.get("reasoningTokens", 0) or 0,
                    cache_hit=bool(completion.get("cacheHit", False)),
                    flow_key=completion.get("flowKey", "") or "",
                    prefill_ms=completion.get("prefillMs", 0.0) or 0.0,
                    decode_ms=completion.get("decodeMs", 0.0) or 0.0,
                    session_turn_id=completion.get("sessionTurnId"),
                    end_reason=completion.get("endReason", "") or "",
                    temperature=completion.get("temperature"),
                    lean=completion.get("lean"),
                    token_record=_token_record(completion.get("tokenRecord")),
                    no_token_record=completion.get("noTokenRecord"),
                )

            except httpx.ConnectError as e:
                logger.error("Cannot connect to LLMVP at %s: %s", self._endpoint, e)
                return InferenceResult(
                    text="",
                    tokens_generated=0,
                    finished=False,
                    error=f"Connection error: {e}",
                    failure=FailureKind.TRANSPORT,
                    connect_failed=True,
                )
            except httpx.TimeoutException as e:
                logger.error("LLMVP inference timed out: %s", e)
                return InferenceResult(
                    text="",
                    tokens_generated=0,
                    finished=False,
                    error=f"Timeout: {e}",
                    failure=FailureKind.TRANSPORT,
                )
            except httpx.HTTPStatusError as e:
                # A 5xx is the server breaking; a 4xx is this request refused.
                logger.error("LLMVP HTTP error: %s", e)
                return InferenceResult(
                    text="",
                    tokens_generated=0,
                    finished=False,
                    error=f"HTTP error: {e}",
                    failure=(
                        FailureKind.TRANSPORT
                        if e.response.status_code >= 500
                        else FailureKind.OTHER
                    ),
                )
            except httpx.TransportError as e:
                # The server went away MID-REQUEST (RemoteProtocolError "Server
                # disconnected without sending a response", ReadError): the
                # machinery failed, not the prompt. This used to escape as an
                # exception, skipping every caller's transport-fault path — the
                # 3060 box's LLMVP was OOM-killed under a pack turn (2026-10-01)
                # and the caller crashed instead of declining the round.
                logger.error("LLMVP transport error: %s: %s", type(e).__name__, e)
                return InferenceResult(
                    text="",
                    tokens_generated=0,
                    finished=False,
                    error=f"Transport error ({type(e).__name__}): {e}",
                    failure=FailureKind.TRANSPORT,
                )

        import asyncio

        # Label this request so health can tell the watchdog whether the numbers
        # it is reading are ours. A call with no id (vision) runs the watchdog
        # in fallback mode.
        request_id = _request_identity(
            request_body, vision=response_key == "visionCompletion"
        )

        # Run the request with the watchdog
        request_task = asyncio.create_task(_do_request())
        watchdog_task = asyncio.create_task(
            self._health_watchdog(request_task, runaway_token_ceiling, request_id)
        )

        try:
            result = await request_task
        except asyncio.CancelledError:
            # A cancellation of THIS task (a pool stop, a retire past its grace)
            # is the caller's, not the watchdog's: it must propagate. Converted
            # into a watchdog abort, every shutdown's in-flight units carried on
            # as if a request had stalled -- curate lanes kept reviewing past a
            # pause for minutes and triage booked transport faults (2026-10-16).
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
            # Watchdog cancelled us — the server stopped making progress on OUR
            # request. Note the server may still be decoding: cancelling drops
            # the consumer, not the generation.
            logger.error("Inference cancelled by health watchdog (no progress)")
            result = InferenceResult(
                text="",
                tokens_generated=0,
                finished=False,
                error="Generation aborted by watchdog (no progress)",
                failure=FailureKind.TRANSPORT,
            )
        finally:
            watchdog_task.cancel()
            try:
                await watchdog_task
            except asyncio.CancelledError:
                pass

        # Stamp the correlation id on every outcome. On a degenerate abort
        # this is what lets the caller fetch the server's runaway capture
        # (partial text) for salvage — see fetch_runaway_capture.
        result.request_id = request_id
        return result

    async def _poll_health(self, query: str) -> dict:
        """One health poll. Its own method so tests can drive the watchdog's
        DECISIONS with scripted payloads instead of standing up an HTTP
        server — the health JSON is the only input the loop reads."""
        envelope = await self._post(query, None, 10.0)
        return (envelope.get("data") or {}).get("health") or {}

    def _identify(self, health: dict, request_id: str) -> tuple[bool, str]:
        """Whose generation does this health snapshot describe?

        Returns ``(usable, why)``:

        * ``(True, "mine")`` — health names our request. Its numbers are ours.
        * ``(True, "unidentified")`` — we never got an id to match on (a vision
          call carries none). Usable only in the historical, heuristic sense,
          and the caller keeps the token ceiling for it.
        * ``(False, …)`` — the snapshot is someone else's, or is a blend. Not
          evidence about our request.

        The blend case is real: the tracker's single status slot is reset by
        every interleaved ``start()``, so with more than one stream live the
        token count belongs to no single request (see GenerationTracker.finish's
        note on ``quiet=True``). The batched engine reports truthful per-stream
        numbers at retirement, and owns abandonment and force-windowing per
        stream — so staying quiet there loses nothing.
        """
        if not request_id:
            return True, "unidentified"  # nothing to match on — heuristic
        reported = health.get("requestId") or ""
        if reported != request_id:
            return False, f"requestId={reported or '(none)'}"
        if (health.get("engineActiveStreams") or 0) > 1:
            return False, "batched blend (numbers span multiple streams)"
        return True, "mine"

    async def _health_watchdog(
        self,
        request_task: asyncio.Task,
        runaway_token_ceiling: int | None = None,
        request_id: str = "",
    ) -> None:
        """Monitor OUR generation's liveness and cancel if it stops progressing.

        Acts only on health snapshots that name ``request_id``. The generation
        tracker is a single-slot singleton, so an unmatched snapshot describes
        somebody else's work and is not evidence about ours — reading it as
        ours is how six requests were cancelled by an orphan's token count on
        2026-07-28, each having generated nothing at all.

        The grace and stall clocks therefore start when health first CONFIRMS
        our generation, not when the request was issued. A request queued behind
        a busy instance used to burn its grace period waiting and then judge
        itself on the first poll (the 60,027 ms cancels in that same run).

        When no identity is available — a vision call, or a remote-provider
        passthrough that never touches the tracker — the loop falls back to the
        historical behavior including ``runaway_token_ceiling``.
        """
        import asyncio as _asyncio

        poll_interval = self._watchdog_poll_s
        stall_threshold = self._watchdog_stall_s

        await _asyncio.sleep(self._watchdog_grace_s)

        last_token_count = -1
        advisory_logged = False

        while not request_task.done():
            try:
                health = await self._poll_health(HEALTH_QUERY_WATCHDOG)

                gen_active = health.get("generationActive", False)
                tokens = health.get("tokensGenerated", 0)
                stall_secs = health.get("secondsSinceLastToken")
                phase = health.get("generationPhase", "unknown")
                prompt_toks = health.get("promptTokens", 0)
                elapsed = health.get("elapsedSeconds", 0)
                eval_dur = health.get("evalDuration")
                expected_eval = health.get("expectedEvalSeconds")

                identified, why = self._identify(health, request_id)
                if not identified:
                    # Not our numbers. Someone else holds the instance, or the
                    # server cannot attribute the generation. Either way there
                    # is nothing here to judge — no cancel branch is reached, so
                    # waiting in a queue is free however long it takes.
                    #
                    # Deliberately NOT resetting last_token_count: an
                    # interleaved foreign snapshot must not re-arm our stall
                    # tracking. Resetting it to -1 would make the next matched
                    # poll take the "tokens advancing" branch unconditionally
                    # (anything > -1) and skip the stall check — masking a real
                    # stall for as long as another request keeps appearing.
                    # Stall is decided by the server's secondsSinceLastToken
                    # anyway, which our polling gaps cannot distort.
                    logger.debug(
                        "Health watchdog: health is not ours (%s) — waiting", why
                    )
                    await _asyncio.sleep(poll_interval)
                    continue

                # Heuristic mode only: no server verdict is available for this
                # request, so the blind token ceiling is still the best bound
                # there is. When the server DOES own the verdict its repetition
                # and long-cycle guards abort the turn themselves, far earlier
                # and with the reason named.
                ceiling_applies = why == "unidentified" and runaway_token_ceiling

                if gen_active:
                    if ceiling_applies and tokens > runaway_token_ceiling:
                        # Tokens still advancing, but past the sane ceiling
                        # for this request type — a runaway/repetition loop
                        # (stall detection alone never fires on these).
                        logger.warning(
                            "Health watchdog: runaway generation — %d tokens "
                            "exceeds ceiling %d (phase=%s) — cancelling request",
                            tokens,
                            runaway_token_ceiling,
                            phase,
                        )
                        request_task.cancel()
                        return
                    if (
                        runaway_token_ceiling
                        and not ceiling_applies
                        and tokens > runaway_token_ceiling
                        and not advisory_logged
                    ):
                        # Past where the old ceiling would have fired. The
                        # server's guards have NOT called this degenerate, so it
                        # is a long generation, not a loop — keep the signal for
                        # post-run analysis and let it finish.
                        advisory_logged = True
                        logger.warning(
                            "Health watchdog: long generation — %d tokens past "
                            "the advisory ceiling %d (phase=%s, thinking_done=%s"
                            "). Server guards have not flagged it; NOT "
                            "cancelling.",
                            tokens,
                            runaway_token_ceiling,
                            phase,
                            health.get("thinkingComplete"),
                        )
                    if tokens > last_token_count:
                        # Model is actively generating — reset stall tracking
                        last_token_count = tokens
                        logger.info(
                            "Health watchdog: phase=%s, %d tokens generated, "
                            "%.0fs elapsed, prompt=%d tok",
                            phase,
                            tokens,
                            elapsed or 0,
                            prompt_toks,
                        )
                    elif phase == "eval":
                        # Still evaluating prompt — log but don't cancel yet
                        logger.info(
                            "Health watchdog: still in eval phase, "
                            "%.0fs elapsed, prompt=%d tok, eval_dur=%s",
                            elapsed or 0,
                            prompt_toks,
                            eval_dur,
                        )
                        # Cancel if eval takes unreasonably long. The
                        # floor is _watchdog_eval_stuck_s, or when that is
                        # None OURO_EVAL_STUCK_S (default 300s);
                        # when the server advertises expectedEvalSeconds
                        # (its measured worst-case prefill estimate for
                        # THIS prompt), honor it with 2x headroom — the
                        # server owns model-speed knowledge, we just
                        # consume it. Guards against the fixed-limit doom
                        # loop of 2026-07-23: dense mistral prefills
                        # ~45 tok/s, so a 15k prompt needs ~335s and a
                        # hardcoded 300s cancel discarded nine COMPLETED
                        # generations at 90%+ (each cancel also briefly
                        # wedges the single instance for the retry).
                        _eval_limit = self._watchdog_eval_stuck_s
                        if _eval_limit is None:
                            _eval_limit = knob("OURO_EVAL_STUCK_S")
                        if expected_eval:
                            _eval_limit = max(_eval_limit, 2.0 * float(expected_eval))
                        if elapsed and elapsed > _eval_limit:
                            logger.warning(
                                "Health watchdog: eval phase stuck for %.0fs "
                                "— cancelling request",
                                elapsed,
                            )
                            request_task.cancel()
                            return
                    elif stall_secs is not None and stall_secs > stall_threshold:
                        # Tokens haven't advanced and LLMVP confirms stall
                        logger.warning(
                            "Health watchdog: generation stalled for %.0fs "
                            "at %d tokens (phase=%s) — cancelling request",
                            stall_secs,
                            tokens,
                            phase,
                        )
                        request_task.cancel()
                        return
                elif not gen_active and last_token_count > 0:
                    # Generation ended — request should complete soon
                    logger.info("Health watchdog: generation finished")
                    return

            except Exception as e:
                # Health check failed — don't kill the request over a health check error
                logger.debug("Health watchdog poll failed: %s", e)

            await _asyncio.sleep(poll_interval)

    # ── Memoryful session methods ─────────────────────────────────

    async def start_session(
        self,
        config: dict | None = None,
        from_snapshot: str | None = None,
    ) -> str:
        """Start a memoryful session via GraphQL mutation.

        ``from_snapshot`` forks the session from a pinned semi-permanent
        snapshot (see session_snapshot) — unknown keys error server-side
        before any state is touched.

        Returns:
            session_id string.
        """
        client = await self._get_client()
        ttl = (config or {}).get("ttl_seconds", 300)
        cfg: dict[str, Any] = {"ttlSeconds": ttl}
        if from_snapshot:
            cfg["fromSnapshot"] = from_snapshot
        # Named persona (multi-persona pooling): the session pins a seat
        # carrying that persona's static head (SOUL) — e.g. "user_sim",
        # "tau_boss". Absent/None → the default persona, exactly as before.
        if (config or {}).get("persona"):
            cfg["persona"] = str(config["persona"])

        request = asyncio.ensure_future(
            client.post(
                self._endpoint,
                json={
                    "query": START_SESSION_MUTATION,
                    "variables": {"config": cfg},
                },
            )
        )
        try:
            try:
                response = await asyncio.shield(request)
            except asyncio.CancelledError:
                await self._end_orphaned_start(request)
                raise
            response.raise_for_status()
            data = response.json()

            if "errors" in data:
                raise InferenceError(
                    f"Start session failed: {_join_errors(data['errors'])}",
                    _failure_of(data["errors"])[0],
                )

            session_id = data["data"]["startSession"]["sessionId"]
            self._open_sessions.add(session_id)
            self._claim_bound_s[session_id] = self._claim_bound(ttl)
            self._stamp_claim(session_id)
            return session_id

        except httpx.ConnectError as e:
            raise InferenceError(
                f"Cannot connect to LLMVP: {e}", FailureKind.TRANSPORT
            ) from e

    async def _end_orphaned_start(self, request: "asyncio.Future") -> None:
        """A start cancelled in flight -- a shutdown's grace ran out mid-request.

        The server may already have opened the session, and its id never
        reaches this client: no `finally` and no teardown sweep can end it, so
        its seat stays held for the whole TTL (2026-10-16: every pause left
        sessions opened in its last second, four local seats held after two
        pauses). Let the request finish and end what it opened. Bounded, and
        never raises -- the caller re-raises the cancellation."""
        try:
            response = await asyncio.wait_for(request, timeout=15.0)
            data = response.json() or {}
            sid = ((data.get("data") or {}).get("startSession") or {}).get("sessionId")
        except BaseException:  # noqa: BLE001 -- teardown of a cancelled start
            request.cancel()
            return
        if sid:
            try:
                await asyncio.wait_for(self.end_session(sid), timeout=10.0)
                logger.info(
                    "ended session %s, opened by a start cancelled in flight", sid
                )
            except BaseException:  # noqa: BLE001
                logger.warning(
                    "session %s, opened by a cancelled start, was not ended", sid
                )

    async def session_turn(
        self,
        session_id: str,
        prompt: str,
        config_overrides: dict | None = None,
        *,
        session_used: int = 0,
    ) -> InferenceResult:
        """Run a turn within a memoryful session via GraphQL query.

        ``session_used`` is what the session already holds (prompt +
        generated after its last turn); the prompt backstop sizes the new
        turn against what is left of the window. Session turns had no
        backstop before 2026-09-26 — and the overflow that lost a verdict
        (262,715 of a 262,144 window) was a session turn.

        Returns:
            InferenceResult with the model's response.
        """
        client = await self._get_client()
        prompt = await self.fit_prompt(
            prompt,
            used=session_used,
            config_overrides=config_overrides,
            session_id=session_id,
        )

        request_vars: dict[str, Any] = {
            "sessionId": session_id,
            "prompt": prompt,
        }
        request_vars.update(self._sampling_vars(config_overrides))
        asked_by = _asked_by()
        if asked_by:
            request_vars["askedBy"] = asked_by
        request_body = {
            "query": SESSION_COMPLETION_QUERY,
            "variables": {"request": request_vars},
        }

        # Route through the same health watchdog as completions. The session
        # path previously fired a raw POST on the timeout=None client with no
        # guard, so a stuck or runaway turn (e.g. the Qwen3-Next long-context
        # decay-clamp repetition loop) could hang the agent indefinitely until
        # an external kill. Stall detection bounds stuck instances; the ceiling
        # is the fallback bound where the request cannot be matched (see its
        # definition) — LLMVP's own guards own runaways otherwise. The
        # session id is what health publishes for these turns, so the watchdog
        # matches on it without anything extra being sent.
        self._stamp_claim(session_id, in_flight=True)
        result = await self._request_with_health_watchdog(
            client,
            request_body,
            response_key="sessionCompletion",
            runaway_token_ceiling=SESSION_RUNAWAY_TOKEN_CEILING,
        )
        result.temperature_sent = request_vars.get("temperature")
        result.turn_id = asked_by["turnId"] if asked_by else ""
        # The turn is over: the server's idle clock starts now, and so does
        # the claim's (see _claim_live_until).
        self._stamp_claim(session_id)
        # STALENESS ESCAPE. A session can die server-side without anyone
        # calling end_session — expiry, an eviction, a server bounce. The seat
        # went with it, so a claim we still hold is a lie, and _is_self_deadlock
        # would fail-fast every stateless call for the rest of the run on the
        # strength of it. The server's refusal of a session it no longer has
        # (SESSION_GONE) is the signal.
        if result.failure is FailureKind.SESSION_GONE:
            self._drop_claim(session_id)
        return result

    async def rewind_session_turn(self, session_id: str, turn_id: int) -> dict:
        """Take back the session's last turn (by the id the turn returned).

        Best-effort by contract: any failure comes back as
        ``{"ok": False, "reason": ...}``, never an exception, so a caller's
        retry proceeds as if no rewind had been asked for. A control request,
        bounded like the others (``_graphql``'s timeout): it ran with none,
        and no watchdog covers it, so a server that never answered held the
        retry forever (the 2026-12-13 audit)."""
        try:
            data, err = await self._graphql(
                REWIND_SESSION_TURN_MUTATION,
                {"sessionId": session_id, "turnId": int(turn_id)},
            )
            if err:
                return {"ok": False, "reason": f"errors: {err}"[:300]}
            r = data["rewindSessionTurn"]
            return {
                "ok": bool(r.get("ok")),
                "reason": str(r.get("reason", "")),
                "turn_count": int(r.get("turnCount", 0) or 0),
                "tokens": int(r.get("tokens", 0) or 0),
            }
        except Exception as e:  # noqa: BLE001 — best-effort by contract
            return {"ok": False, "reason": f"error: {e}"[:300]}

    async def end_session(self, session_id: str) -> bool:
        """End a memoryful session via GraphQL mutation."""
        # Drop the seat claim FIRST and unconditionally. If the mutation fails
        # we no longer know that we hold it, and a stale claim would make
        # _is_self_deadlock fail-fast every later stateless call for the rest
        # of the run — turning a lost teardown into a permanent capability
        # loss. Over-claiming costs one wrong fail-fast; under-claiming costs
        # the whole run.
        self._drop_claim(session_id)

        try:
            data, err = await self._graphql(
                END_SESSION_MUTATION, {"sessionId": session_id}, timeout=None
            )
            if err:
                logger.error("End session errors: %s", err)
                return False
            return data["endSession"]
        except Exception as e:
            logger.error("End session error: %s", e)
            return False

    async def session_snapshot(self, session_id: str, key: str) -> dict:
        """Pin the session's current context as a semi-permanent snapshot.

        Raises InferenceError on server rejection (capacity/budget/duplicate)
        — the caller must know the snapshot does NOT exist rather than
        proceeding to fork from a phantom.
        """
        data, err = await self._graphql(
            SESSION_SNAPSHOT_MUTATION,
            {"sessionId": session_id, "key": key},
            timeout=None,
        )
        if err:
            raise InferenceError(f"Session snapshot failed: {err}")
        snap = data["sessionSnapshot"]
        return {
            "key": snap["key"],
            "tokens": snap["tokens"],
            "resident": snap["resident"],
            "turn_count": snap["turnCount"],
        }

    async def purge_snapshot(self, key: str) -> bool:
        """Free a pinned semi-permanent snapshot. False = didn't exist."""
        try:
            data, err = await self._graphql(
                PURGE_SNAPSHOT_MUTATION, {"key": key}, timeout=None
            )
            if err:
                logger.error("Purge snapshot errors: %s", err)
                return False
            return bool(data["purgeSnapshot"])
        except Exception as e:
            logger.error("Purge snapshot error: %s", e)
            return False
