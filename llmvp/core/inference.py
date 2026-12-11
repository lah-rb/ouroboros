#!/usr/bin/env python3
"""
Shared Inference Module

Core LLM inference logic shared between REST and GraphQL APIs.
This module provides a single source of truth for all LLM operations.

Now uses the pluggable backend system for backend-agnostic inference.
"""

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncGenerator, List, Optional, Tuple

# Local imports
from core.config import ActiveConfigView, get_config
from inference.backends.factory import get_backend, initialize_backend_async
from inference.repetition import DegenerateGenerationError
from preprocessing.static_tokens import manager as static_tokens_manager
from inference.tokenizer import (
    get_cached_tokenizer,
    tokenize_segments,
    build_full_prompt,
    flow_head_tokens,
)
from core.interaction_logger import log_interaction
from formats.effort import request_effort
from core.pair_times import PairTimes
from formats.registry import get_renderer as _get_format_renderer

# Live view, not a snapshot — a snapshot here outlives a model swap.
config = ActiveConfigView()
log = logging.getLogger("llm-mvp")


@dataclass
class CompletionOutcome:
    """run_completion result with cache-aware token telemetry.

    ``generated_tokens`` is the REAL completion token count (the legacy
    ``tokens_generated`` was a char approximation). ``cached_prefix_tokens`` =
    KV the model skipped prefilling (global static + flow head for stateless;
    full restored occupancy for sessions); ``fresh_prefill_tokens`` = tokens
    actually prefilled this request. All read-only — surfaced from values the
    backend already computed. Defaults are zero so the tool path (no cache
    accounting) and any error path degrade cleanly."""

    text: str
    tokens_generated: int
    prompt_tokens: int = 0
    cached_prefix_tokens: int = 0
    fresh_prefill_tokens: int = 0
    generated_tokens: int = 0
    # Of `generated_tokens`, how many were chain-of-thought rather than the
    # answer the flow consumes. Tokenized from the FSM-extracted thinking span
    # with the model's own tokenizer, so it is comparable to the other counts.
    # 0 means UNKNOWN (no thinking extracted, or the count failed) — it does not
    # prove the model did not reason. content_tokens = generated - reasoning.
    reasoning_tokens: int = 0
    cache_hit: bool = False
    flow_key: str = ""
    # Precise phase timing (server-measured): prefill = prompt-eval (start ->
    # first token), decode = generation (first token -> end). Lets the trace
    # split inference time into prefill vs decode per call. 0 when unavailable.
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    # Why generation stopped. "" for an ordinary stop. Set to
    # "kv_pressure_truncated" when the batched engine force-windowed the stream
    # to relieve KV pressure — that cut lands BELOW max_tokens, so the derived
    # "tokens_generated >= max_tokens" truncation test cannot see it, and a
    # caller checking only that flag would treat a severed response as complete.
    end_reason: str = ""
    # The sampling temperature the backend ACTUALLY used — after the global
    # floor and any retry recipe. None when the backend did not report it.
    temperature: Optional[float] = None
    # THE EFFORT LINE (2026-12-04): the request's own effort (None = it sent
    # none) and the point it was served at — the resolved point's `at`, or
    # the native value inside a range (DeepSeek-V4.1). None when unresolved.
    requested_effort: Optional[int] = None
    effort_point: Optional[int] = None

    @property
    def truncated_by_engine(self) -> bool:
        """The response was cut short by the engine, not by the model.

        Covers BOTH engine-side cuts, because the caller cannot detect either
        one from token counts: the engine's budget may be lower than the
        caller's ``max_tokens`` (admission sizes against free KV cells), so a
        cut at that budget stops below the caller's number, and a KV-pressure
        force-window stops below it too.
        """
        return self.end_reason in ("kv_pressure_truncated", "length")


# Held back from the computed generation budget: the window must still admit
# the token being decoded plus a little slack for off-by-one in the prefill
# accounting. Small on purpose — this is a rounding guard, not a policy knob.
_GENERATION_SLACK = 64
# Below this a "generation" is not worth starting; the caller gets a clear
# error instead of a stream that emits two tokens and stops.
_MIN_GENERATION_TOKENS = 128


def resolve_max_tokens(requested: "int | None", prepopulated: int = 0) -> int:
    """Canonical request→config→256 max_tokens chain (single source of truth;
    previously copy-pasted at every completion entry point).

    ``prepopulated`` is the context the window already owes before a single
    token is generated — static prefix + rendered dynamic prompt. Pass it and
    the budget is clamped so PROMPT + GENERATION fits the per-stream ceiling.

    WHY THIS EXISTS. The prompt-length guard downstream checks that the prompt
    fits. NOTHING checked that prompt + max_tokens fits, so a config with
    ``max_tokens_default`` equal to ``n_ctx`` (which is what "no artificial
    cap" naturally produces) lets a request ask for more window than exists:
    on 2026-07-27 a 21,085-token prompt was granted a 65,536-token budget
    against a 65,536-token window. Generation then runs until the KV pool
    evicts the stream — and eviction DISCARDS EVERYTHING, so a batch that had
    already emitted 15 complete files returned nothing at all. Clamping turns
    that into an ordinary truncation, which keeps the work.

    Keyed off ``stream_context_limit``, never raw ``n_ctx`` — see the property's
    own docstring: a large pool must not admit a single stream beyond the
    model's trained range.

    NOT SUFFICIENT ALONE under batched decode, where ``n_ctx`` budgets the SUM
    of live streams: this bounds one stream against the whole window, but it
    cannot see the others. Admission-time clamping against live free cells is
    the companion fix.
    """
    want = requested or config.generation.max_tokens_default or 256
    if prepopulated <= 0:
        return want  # caller cannot measure the prompt — unchanged behaviour

    headroom = config.model.stream_context_limit - prepopulated - _GENERATION_SLACK
    if headroom < _MIN_GENERATION_TOKENS:
        raise ValueError(
            f"No room to generate: prompt occupies {prepopulated} of "
            f"{config.model.stream_context_limit} tokens, leaving {headroom} "
            f"after slack — below the {_MIN_GENERATION_TOKENS}-token floor."
        )
    if headroom < want:
        log.info(
            "✂️ max_tokens %d → %d (prompt %d of %d)",
            want,
            headroom,
            prepopulated,
            config.model.stream_context_limit,
        )
        return headroom
    return want


def resolve_temperature(requested: "float | None", label: str = "Completion") -> float:
    """Canonical temperature chain + the global per-model floor (a refusal to
    sample below the configured value for ANY request kind — see
    GenerationConfig). Logs when the floor engages.

    None-checked, not truthiness-checked: an explicit 0.0 means greedy
    and must survive (``requested or default`` silently swallowed it —
    found by the cross-process decode probe, whose local leg could never
    produce a deterministic baseline)."""
    from core.session_manager import _global_temperature_floor

    if requested is None:
        temperature = config.generation.temperature_default or 0.7
    else:
        temperature = requested
    floored = _global_temperature_floor(temperature, config.generation)
    if floored != temperature:
        log.info(
            "🌡️ %s: global temperature floor %.2f -> %.2f", label, temperature, floored
        )
    return floored


def _get_delimiter() -> str:
    """Get the delimiter pattern from the format schema."""
    return _get_format_renderer(config.model.family).delimiter_pattern()


def _serving_model_cfg(backend: Any = None) -> Any:
    """The model config block of the backend serving a text request (Phase
    2a: every backend carries its own config).

    ``backend`` None means the primary, which serves every text path
    (``_get_backend()`` with no model). Returns None when the backend carries
    no config (a test double) or none is up yet; callers then resolve against
    the active config, the behaviour before 2026-12-04."""
    if backend is None:
        backend = get_backend()
    return getattr(getattr(backend, "config", None), "model", None)


def _text_renderer(backend: Any = None):
    """The format renderer for a text request, its effort resolutions BOUND
    to the serving backend's model config (dev/effort_line/EXPLAINED.md D14,
    operator 2026-12-04).

    The static heads (preprocessing/builder.py) and vision resolve against
    the serving model's own config. Until 2026-12-04 the text path resolved
    against the ACTIVE config, which is right only while the primary serves
    every text request: a co-resident text model with its own default_effort,
    policy or effort_points would get its own head but the primary's gate.
    The gate, the think-hold, the FSM's prefilled-think hint and the served
    point of one request all go through this renderer, so they agree. Falls
    back to the active config's family, unbound, when the backend carries no
    config."""
    mcfg = _serving_model_cfg(backend)
    family = getattr(mcfg, "family", None) or config.model.family
    return _get_format_renderer(family).for_config(mcfg)


def _with_question_notes(prompt: str) -> str:
    """The user's turn as the model is given it on the tool paths: ``prompt``
    and, under it, what the registered tools have to say of it
    (tools/registry.py question_notes), when the config asks for that
    (tools.question_notes). The pair's log line and the interaction log keep
    the question as it was asked; the lines added are logged here.

    Best-effort by construction: a failure here must never fail a request.
    """
    if not prompt or not getattr(config.tools, "question_notes", False):
        return prompt
    try:
        from tools.registry import get_registry

        notes = get_registry().question_notes(prompt)
    except Exception:  # noqa: BLE001
        log.debug("question notes failed", exc_info=True)
        return prompt
    if not notes:
        return prompt
    log.info("🗒️ question notes: %s", " | ".join(notes))
    return prompt.rstrip() + "\n\n" + "\n".join(notes)


def _resolve_think_hold(effort: "int | None", renderer: Any) -> "dict | None":
    """Request-level think-hold payload (see inference/think_hold.py), or None.

    ``renderer``: the request's ``_text_renderer``, so the hold follows the
    same resolution as the gate. Best-effort by construction: a failure here
    must never fail a request.
    """
    try:
        from inference.think_hold import resolve_think_hold_kwargs
        from inference.tokenizer import get_cached_tokenizer

        return resolve_think_hold_kwargs(renderer, get_cached_tokenizer(), effort)
    except Exception:  # noqa: BLE001
        log.debug("think_hold resolution failed", exc_info=True)
        return None


def _resolve_think_shut(effort: "int | None", renderer: Any) -> "dict | None":
    """Request-level think-shut payload (see inference/think_shut.py), or None:
    on a family that declares it, the close tag cannot be sampled while no
    thought is open, when the generation prompt rendered at ``effort`` opens
    none. Pass the SAME effort and renderer the prompt was rendered with (None
    for the chat and tool paths).

    Best-effort by construction: a failure here must never fail a request.
    """
    try:
        from inference.think_shut import resolve_think_shut_kwargs

        return resolve_think_shut_kwargs(renderer, get_cached_tokenizer(), effort)
    except Exception:  # noqa: BLE001
        log.debug("think_shut resolution failed", exc_info=True)
        return None


def _with_think_shut(
    gen_kwargs: dict, effort: "int | None" = None, renderer: Any = None
) -> dict:
    """``gen_kwargs`` with this request's think-shut payload, when it has one.
    The key is left out otherwise: a backend is not sent what it need not read.
    ``renderer`` None = the primary's bound renderer (``_text_renderer()``)."""
    shut = _resolve_think_shut(
        effort, renderer if renderer is not None else _text_renderer()
    )
    return {**gen_kwargs, "think_shut": shut} if shut else gen_kwargs


def _prefills_think(effort: "int | None", renderer: Any) -> bool:
    """Whether a generation prompt rendered at ``effort`` ended with the
    think opener — the FSM hint that keeps an unterminated think from being
    read as the answer (see ``fsm_labeller.label_atoms``). Pass the SAME effort
    and renderer the prompt was rendered with: None for the chat/tool paths,
    which render the generation prompt at the default."""
    return renderer.prefills_think_opener(effort)


def _effort_report(effort: "int | None", model_cfg: Any = None) -> tuple:
    """(requested effort, served point) for responses and telemetry — the
    request's own value and the resolved point's ``at`` (or the native value
    inside a range), through THE resolution (formats/effort.py). Never raises:
    telemetry must not fail a request; (effort, None) when unresolvable."""
    try:
        from formats.effort import resolve_effort

        mcfg = model_cfg if model_cfg is not None else config.model
        point = resolve_effort(
            _get_format_renderer(mcfg.family).s, effort, model_cfg=mcfg
        )
        return point.requested, point.at
    except Exception:  # noqa: BLE001
        log.debug("effort report unavailable", exc_info=True)
        return effort, None


def _with_prefilled_header(text: str) -> str:
    """``text`` with the answer header the generation prompt already supplied
    put back in front of it (formats/renderer.py prefilled_content_header).

    Only a channel family whose thinking-off form opens the answer message in
    the prompt has one (inkling). Its stream begins inside the answer, and the
    extraction — which finds the answer by its header — returned nothing at
    all for it. The chat and tool paths render the generation prompt at the
    default level, which is the level asked here.
    """
    try:
        head = _get_format_renderer(config.model.family).prefilled_content_header(None)
    except Exception:  # noqa: BLE001 — a renderer without it has no such form
        return text
    if head and not text.startswith(head):
        return head + text
    return text


def _tool_messages_as_text(text: str) -> str:
    """``text`` with a tool call the model put in a message of its own
    rewritten as the tools protocol's text in an answer message
    (formats/renderer.py tool_messages_as_text). For the tool loops only:
    where no tool can run, a call is not something to show the asker."""
    try:
        return _get_format_renderer(config.model.family).tool_messages_as_text(text)
    except Exception:  # noqa: BLE001 — a renderer without it has no such form
        return text


def _get_fsm_family() -> str:
    """Return the model family name to drive FSM phase transitions.

    The family determines the FSM's initial phase (Harmony/ChatML start
    in DELIM and transition on channel markers; Tekken/Mistral start
    directly in CONTENT since their generation stream has no thinking
    markers). Read live, never cached — a model swap can change it.
    """
    return config.model.family


def _strip_delimiter(
    text: str, prefilled_think: bool | None = None, tool_calls: bool = False
) -> str:
    """Strip delimiter tokens from model output using the FSM labeller.

    The FSM walks the atom stream produced by ``training.featurizer``
    and emits a D/T/C/E label per atom based on the current phase.
    Content atoms (phase = CONTENT) are concatenated and returned;
    thinking atoms (phase = THINKING) are forwarded to the generation
    tracker side-channel.

    Unlike the previous CRF-based implementation, the FSM is:
      - Deterministic: same input always produces the same output.
      - Grammar-correct: <|end|> always resets to DELIM, so multi-turn
        rambling cannot leak analysis prose into content.
      - Zero-dependency at inference time: no model file to load,
        no training artifact to ship.

    Args:
        text: Raw model output.
        prefilled_think: Whether the generation prompt ended with the think
            opener (``renderer.prefills_think_opener``). None keeps the FSM's
            stream-content inference; True lets it label an UNTERMINATED
            prefilled think as thinking rather than content — see
            ``fsm_labeller.label_atoms``.
        tool_calls: The caller runs tools: a call the model wrote in a
            message of its own is read as the tools protocol's text
            (``_tool_messages_as_text``). False leaves such a message out of
            the content, as it always was.

    Returns:
        Cleaned response text (content phase only). Empty string if no
        content phase was detected.
    """
    # (The gemma rsplit bypass that lived here 2026-08-03→08-21 is gone: the
    # FSM now models the inverted channel form (_ThinkShape.INV_CHANNEL), so
    # gemma rides the generic path below like every other family — which is
    # also what forwards its CoT to the tracker and makes reasoningTokens
    # real for this family for the first time.)
    delim = _get_delimiter()
    if not delim:
        # No delimiter pattern configured for this family — nothing to
        # strip. Return as-is after basic whitespace trim.
        return text.strip()

    try:
        from core.fsm_labeller import fsm_extract_phases
        from core.generation_tracker import get_tracker

        family = _get_fsm_family()
        text = _with_prefilled_header(text)
        if tool_calls:
            text = _tool_messages_as_text(text)
        phases = fsm_extract_phases(
            text, family=family, prefilled_think=prefilled_think
        )
        content = phases.get("C", "").strip()
        thinking = phases.get("T", "").strip()
        if prefilled_think and not content and thinking:
            # The model never left its prefilled think — a turn cut off
            # mid-thought. Before the hint, this whole deliberation came back
            # as the ANSWER. Loud, because the caller now gets "" instead.
            log.warning(
                "🧠 unterminated prefilled think: %d chars routed to thinking, "
                "content empty (the turn never closed its reasoning)",
                len(thinking),
            )

        log.debug(
            "FSM extraction: input=%r → content=%r thinking=%r",
            text[:80] if len(text) > 80 else text,
            content[:80] if len(content) > 80 else content,
            thinking[:40] if len(thinking) > 40 else thinking,
        )

        if thinking:
            tracker = get_tracker()
            # Dual-path: streaming inference calls append_thinking
            # during the stream (while ``active`` is True), then
            # finish() promotes thinking_content to _last_thinking.
            # Session inference yields raw chunks unchanged and
            # reaches this FSM extraction AFTER finish() has already
            # run, so _last_thinking was captured empty. promote_thinking
            # writes the FSM-extracted text directly to _last_thinking
            # so the GraphQL thinking endpoint returns it. We still
            # append here for live status queries that happen between
            # FSM extraction and the next generation's start() call.
            tracker.append_thinking(thinking)
            tracker.mark_thinking_complete()
            tracker.promote_thinking(thinking)

        return content

    except Exception as e:
        # FSM failures are unexpected — the labeller is deterministic
        # and shouldn't raise on well-formed or even malformed input.
        # If it does, log prominently and return raw text so the caller
        # can still see something rather than silently empty output.
        log.error("❌ FSM extraction failed: %s — returning raw text", e)
        return text.strip()


#: A stream's phases are re-read at every marker boundary, and otherwise only
#: every this-many chunks: the FSM walks the whole text each time.
_PHASE_EVERY_CHUNKS = 8

#: ... or, once the answer's text has begun, when this many seconds have
#: passed since the last read, whatever the count. Eight chunks are a short
#: wait at 30 tokens a second and most of a second at 10: under load the
#: reader got the answer in bursts of five or six words, 800 ms apart (Kippa,
#: 2026-12-02, four askers). A read costs 2 to 5 ms for an answer of some
#: thousands of characters, its reasoning included, so this holds a stream
#: to about ten a second; while the model is still reasoning nothing is read
#: early (the end of a thought is a marker, which is read at once).
_PHASE_EVERY_SECONDS = 0.1
_phase_clock = time.monotonic


def _content_so_far(raw: str, prefilled_think: bool | None = None) -> str:
    """The CONTENT phase of a stream that is still being written.

    The same extraction ``_strip_delimiter`` gives a finished completion,
    for the streaming tool loop: reasoning and structural markers never
    reach the reader, and a tool call is looked for in the answer, not in
    the model's thoughts about making one. Leading whitespace is dropped
    (the gap a model leaves after closing its reasoning); the tail is left
    as it is, so that successive calls extend one another.

    A family without a delimiter has nothing to strip and gets its text
    back unchanged.
    """
    if not _get_delimiter():
        return raw
    try:
        from core.featurizer import featurize
        from core.fsm_labeller import label_atoms

        family = _get_fsm_family()
        labelled = label_atoms(
            featurize(
                _tool_messages_as_text(_with_prefilled_header(raw)), family=family
            ),
            family=family,
            prefilled_think=prefilled_think,
        )
        return "".join(text for text, label in labelled if label == "C").lstrip()
    except Exception as e:  # noqa: BLE001 — as _strip_delimiter: show something
        log.error("❌ FSM extraction failed mid-stream: %s — passing raw text", e)
        return raw


def _approximate_token_count(text: str) -> int:
    """
    Approximate token count from generated text.

    This is a rough estimate - actual token count depends on the tokenizer.

    Args:
        text: Generated text

    Returns:
        int: Approximate token count
    """
    # Rough approximation: ~4 characters per token on average
    return max(1, len(text) // 4)


async def _get_backend(model: Optional[str] = None):
    """
    Get or initialize the backend instance.

    ``model`` names a HOT SECONDARY (Phase 2b resident registry) to serve
    this request instead of the primary. Absent or naming the active config
    means the primary, which is every pre-existing caller — so the eight
    call sites that pass nothing keep their exact behaviour.

    Under normal operation the backend is already initialized by
    ``startup_event`` in the API layer.  This fallback exists only
    as a safety-net (e.g. during tests) — it properly **awaits**
    the async initializer so the pool is fully ready before
    returning.

    Returns:
        The backend instance

    Raises:
        RuntimeError: If initialization fails
    """
    from core.model_swap import ModelSwapInProgress, swap_in_progress

    state = swap_in_progress()
    if state is not None:
        # Reject retriably: agent-side dispatch retries failed inferences
        # unchanged (proven through the KV-eviction and restart windows),
        # so the request succeeds once the swap gate reopens.
        raise ModelSwapInProgress(f"model swap in progress ({state}) — retry shortly")

    if model:
        from core.remote_router import resolve_local_backend

        secondary = resolve_local_backend(model)
        if secondary is not None:
            return secondary

    backend = get_backend()
    if backend is None:
        log.warning(
            "⚠️ Backend not yet initialized — triggering async "
            "initialization from inference layer (should only happen "
            "in tests or unusual startup sequences)"
        )
        backend = await initialize_backend_async(get_config())
    return backend


async def _take_instance(backend, times: PairTimes) -> Any:
    """backend.acquire_instance(), with the wait for it counted in the pair's
    times (core/pair_times.py), and the stage told to whoever listens: why
    the seat will not come at once, if it will not."""
    outlook = None
    seat_outlook = getattr(backend, "seat_outlook", None)
    if callable(seat_outlook):
        try:
            outlook = seat_outlook()
        except Exception:  # noqa: BLE001 — only ever a word for the asker
            outlook = None
    times.stage("asking", outlook=outlook)
    asked = time.monotonic()
    instance = await backend.acquire_instance()
    times.seat_taken(backend, time.monotonic() - asked)
    return instance


def _generation_over(
    times: PairTimes,
    backend: Any,
    target: Any,
    raw: str,
    wrote_from: Optional[float],
    already: Any = None,
) -> Any:
    """Fold a generation that has just closed into its pair's times.

    ``target`` is what the backend leaves its token count on (the instance,
    or the backend itself); ``wrote_from`` is when the generation's first
    token came, None if none did. ``already`` is the count a previous round on
    the same seat was counted by: a round that left no count of its own is
    estimated from ``raw``, never counted by its predecessor's. Returns the
    count this round was counted by, for the next round's ``already``."""
    tokens = getattr(target, "_last_completion_tokens", None)
    if tokens is already:
        tokens = None
    seconds = time.monotonic() - wrote_from if wrote_from is not None else 0.0
    if tokens is None:
        times.generation(_approximate_token_count(raw), seconds, estimated=bool(raw))
    else:
        times.generation(len(tokens), seconds)
    times.seats(backend)
    return already if tokens is None else tokens


def _whole_generation_over(
    times: PairTimes,
    backend: Any,
    target: Any,
    raw: str,
    started: float,
    already: Any = None,
) -> Any:
    """_generation_over for a generation that came back whole. Its writing is
    the span the backend measured (a batched seat keeps one), else all the
    time since ``started``; its first token is placed where the writing
    began."""
    wrote = float(getattr(target, "_last_decode_s", 0) or 0) or (
        time.monotonic() - started
    )
    times.token(ago=wrote)
    return _generation_over(
        times, backend, target, raw, time.monotonic() - wrote, already
    )


async def _pair_stream(
    pieces: AsyncGenerator[Tuple[str, bool], None], times: PairTimes, own: bool
) -> AsyncGenerator[Tuple[str, bool], None]:
    """A completion's stream handed on, with the pair's first text marked.

    When the pair is this completion's own (``own``), its line is written
    here: BEFORE the last piece is handed over, because a consumer that has
    its answer need not come back for more, or when the stream ends any other
    way. Whatever ends this stream, the inner one is closed here and in
    order, not left for the collector."""
    try:
        async for text, is_complete in pieces:
            if text.strip():
                times.text()
            if is_complete and own:
                times.log()
            yield (text, is_complete)
        if own:
            times.log()
    except Exception:
        if own:
            times.log("failed")
        raise
    finally:
        await pieces.aclose()
        if own:
            times.log("asker left")


async def run_completion(
    prompt: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    grammar: Optional[str] = None,
    static_prefix: Optional[str] = None,
    flow_key: Optional[str] = None,
    reasoning: Optional[str] = None,
    request_id: Optional[str] = None,
    effort: Optional[int] = None,
    times: Optional[PairTimes] = None,
) -> Tuple[str, int]:
    """
    Run a non-streaming completion.

    Args:
        prompt: User prompt text
        max_tokens: Maximum tokens to generate (uses config default if None)
        temperature: Sampling temperature (uses config default if None)
        effort: Reasoning effort 0-100 (formats/effort.py); None = the
            config's default_effort. Reaches the think gate in the prompt
            build and the per-request head-swap.
        reasoning: DEPRECATED alias for ``effort`` (a legacy level name or a
            digit string, through LEGACY_NAMES); ``effort`` wins.
        request_id: Caller correlation id, published on the health endpoint
            for the life of this generation. The single-slot generation
            tracker cannot otherwise tell a polling client whose numbers it
            is reading. None -> "" (unknown), the pre-existing behavior.

    Returns:
        Tuple of (generated_text, approximate_token_count)

    Raises:
        RuntimeError: If static buffer not loaded
        ValueError: If prompt is empty or exceeds context window
    """
    # The line this question and its answer leave in the log: ours to
    # write unless the caller keeps the pair's times itself.
    own_times = times is None
    times = times or PairTimes(prompt or "", "whole")

    if not prompt:
        raise ValueError("`prompt` must be a non-empty string")
    effort = request_effort(effort, reasoning)  # raises on an invalid value

    max_tokens = resolve_max_tokens(max_tokens)
    temperature = resolve_temperature(temperature)

    static_tokens = static_tokens_manager.get_static_tokens()

    # DOUBLE-INCLUDE GUARD (2026-07-30). The contract is: `static_prefix` is the
    # invariant head, `prompt` is the DYNAMIC TAIL ONLY — the server
    # concatenates. A client that also leads its prompt with the head text gets
    # the head TWICE: the flow cache then skips the pinned copy and dutifully
    # prefills the duplicate, so a "HIT" costs MORE than a cold call while
    # reporting cacheHit=true — measured live on the 2026-07-30 flow pilot
    # (hit fresh 3,906 ≈ cold 3,907, each hit 2.3s SLOWER, total_ctx 7,947 =
    # static 1,786 + head 2,255 + duplicated head+tail 3,906). Heal it loudly:
    # the model seeing the head twice is wrong on the UNCACHED path too.
    if static_prefix and prompt.startswith(static_prefix):
        log.warning(
            "🧩 static_prefix DUPLICATED at the head of `prompt` (%d chars) — "
            "stripping the copy. The contract: prompt is the dynamic tail only; "
            "the server prepends static_prefix. A duplicated head makes a flow "
            "HIT cost more than a cold call while reporting cacheHit=true.",
            len(static_prefix),
        )
        prompt = prompt[len(static_prefix) :]

    # The serving backend comes BEFORE the prompt build: its model config is
    # what this request's effort resolves against (D14). The instance is still
    # acquired only after the build (pool hold time). ONE resolution serves the
    # gate (build_full_prompt passes a ResolvedEffort through), the think-hold,
    # the FSM hint and the served-point report, so they cannot disagree.
    backend = await _get_backend()
    renderer = _text_renderer(backend)
    point = renderer.resolve(effort)

    # Build complete prompt BEFORE acquiring instance to minimize pool hold time
    tokenizer = get_cached_tokenizer()
    flow_kwargs: dict = {}
    if getattr(config.model, "flow_kv_cache", False) and flow_key and static_prefix:
        # Render the full turn once — the token sequence is IDENTICAL to the
        # non-cached path, so output is unchanged; caching only splits where the
        # KV gets computed. Then find the stable token prefix determined solely
        # by static_prefix (not by what follows) via two probes with different
        # tails — robust to tokenizer boundary merges. That prefix (after the
        # global static buffer) is what the backend pins per flow_key.
        dynamic_ids = build_full_prompt(static_prefix + prompt, tokenizer, effort=point)
        n = len(flow_head_tokens(static_prefix, tokenizer, confirm_with=dynamic_ids))
        if n > 0:
            flow_kwargs = {
                "flow_key": flow_key,
                "flow_prefix_len": len(static_tokens) + n,
            }
    else:
        # static_prefix carries the per-flow cache:true sections (instructions,
        # OUTPUT FORMAT, examples). The client sends it separately from `prompt`
        # UNCONDITIONALLY, expecting the server to prepend it. With flow_kv_cache
        # off (or no flow_key) we don't PIN its KV, but we must still INCLUDE it —
        # otherwise the model runs on the global static buffer + dynamic tail only
        # and never sees the per-flow instructions (e.g. design then invents a
        # schema because "there is no output format in the prompt"). Prepending it
        # uncached makes the token sequence identical to the cached path; only the
        # KV-reuse differs. (Regression introduced with the static-prefix split.)
        dynamic_ids = build_full_prompt(
            (static_prefix or "") + prompt, tokenizer, effort=point
        )
    total_len = len(static_tokens) + len(dynamic_ids)

    if total_len > config.model.stream_context_limit:
        raise ValueError(
            f"Combined prompt length ({total_len}) exceeds the model's "
            f"per-stream context limit of {config.model.stream_context_limit} tokens."
        )

    # The prompt fits; now make the GENERATION fit alongside it. Re-resolving
    # is idempotent for the default chain and only ever lowers the budget.
    max_tokens = resolve_max_tokens(max_tokens, prepopulated=total_len)

    full_prompt = list(static_tokens) + dynamic_ids

    # Acquire an instance (if backend uses manual pooling)
    instance = None

    if backend.capabilities.manual_pooling:
        instance = await _take_instance(backend, times)

    try:
        # Build extra kwargs for grammar support
        gen_kwargs = {}
        if grammar:
            gen_kwargs["grammar"] = grammar
        gen_kwargs.update(flow_kwargs)
        if request_id:
            gen_kwargs["request_id"] = str(request_id)
        # Per-request reasoning HEAD-SWAP for stateless completions. Skipped
        # when a flow prefix is pinned this request — that KV was computed
        # above the DEFAULT head, so swapping under it would misalign.
        # `is not None`: effort 0 asks for no thinking, it is not an absence.
        if effort is not None and not flow_kwargs:
            gen_kwargs["effort"] = effort

        # Think-hold (inference/think_hold.py): when this request's genprompt
        # prefills an advisory think opener (laguna), ban the close tag for
        # the first N tokens. No-op for every other family/effort.
        _hold = _resolve_think_hold(point, renderer)
        if _hold:
            gen_kwargs["think_hold"] = _hold
        # Think-shut (inference/think_shut.py), its mirror: when the genprompt
        # opens no thought, the close tag cannot be sampled until one is open.
        gen_kwargs = _with_think_shut(gen_kwargs, point, renderer)

        # Use backend's async generation. gen_target is where the backend
        # stashes per-request cache telemetry (_last_*) — the pooled instance,
        # or the backend itself when not manually pooled.
        gen_target = instance or backend
        started = time.monotonic()
        answer = await backend.generate_async(
            instance=gen_target,
            prompt_tokens=full_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            **gen_kwargs,
        )

        _whole_generation_over(times, backend, gen_target, answer, started)

        # Capture raw output for training before any post-processing
        from core.interaction_logger import log_raw_generation

        log_raw_generation(
            raw_text=answer,
            tokens_generated=_approximate_token_count(answer),
            stop_reason="completion",
            prompt_text=prompt,
        )

        # Strip delimiter if configured
        # Right before _strip_delimiter
        log.info(
            "run_completion: raw answer len=%d, first100=%r", len(answer), answer[:100]
        )
        answer = _strip_delimiter(
            answer, prefilled_think=_prefills_think(point, renderer)
        )
        log.info(
            "run_completion: after strip len=%d, first100=%r", len(answer), answer[:100]
        )

        # Cache-aware token telemetry from the backend stash (read-only). The
        # real generated count replaces the char approximation. Falls back to
        # the approximation if the stash is absent (e.g. a backend that doesn't
        # set _last_*), so behavior degrades cleanly.
        real_gen = len(getattr(gen_target, "_last_completion_tokens", []) or [])
        cached_prefix = int(getattr(gen_target, "_last_kv_base", 0) or 0)
        fresh_prefill = int(getattr(gen_target, "_last_dynamic_len", 0) or 0)
        tokens_generated = real_gen or _approximate_token_count(answer)

        # Precise phase timing from the generation tracker (just-finished gen).
        from core.generation_tracker import get_tracker

        _diag = get_tracker().get_last_diagnostics()

        # Log interaction (non-streaming). Attach the FSM-extracted thinking
        # (promoted to the tracker moments ago) — the stripped `answer` alone
        # lost every long CoT (OLMo's 21k-token design think, 2026-07-23).
        # Capped to bound file growth on marathon thinks.
        _think = (get_tracker().get_thinking() or {}).get("content", "") or ""
        log_interaction(
            prompt=prompt,
            response=answer,
            mode="non-stream",
            extra={"thinking": _think[:200_000]} if _think else None,
        )

        # ── CoT vs AGENT-TURN SPLIT ──────────────────────────────────
        # generated_tokens alone cannot distinguish a model that reasoned for
        # 12k tokens and answered in 300 from one that wrote 12k of content, and
        # on a heavy-thinking fleet that is the difference that matters. The
        # glm-4.7-flash arm spent 82% of its output on thought (471,573 raw
        # chars -> 85,746 content) and that had to be derived by hand from
        # server-log character counts after the fact.
        #
        # TOKENIZED, NOT ESTIMATED. `_approximate_token_count` is whitespace
        # splitting; mixing it into a register set that is otherwise exact
        # backend counts is how a figure gets quoted as measured when it is not.
        # Best-effort: any failure leaves 0, and the field is documented as
        # "0 = unknown", never "0 = no reasoning".
        reasoning_tokens = 0
        if _think:
            try:
                reasoning_tokens = len(backend.tokenize(_think, special=False))
            except Exception:  # noqa: BLE001 — telemetry must never fail a call
                log.debug("reasoning-token count unavailable", exc_info=True)
        if real_gen and reasoning_tokens:
            log.info(
                "🧠 CoT split: %d reasoning + %d content = %d generated (%.0f%% thought)",
                reasoning_tokens,
                max(0, real_gen - reasoning_tokens),
                real_gen,
                reasoning_tokens * 100.0 / real_gen,
            )

        if answer.strip():
            times.text()
        if own_times:
            times.log()
        # The served point: the resolution the gate rendered at.
        _req_effort, _effort_point = point.requested, point.at
        return CompletionOutcome(
            text=answer,
            tokens_generated=tokens_generated,
            prompt_tokens=cached_prefix + fresh_prefill,
            cached_prefix_tokens=cached_prefix,
            fresh_prefill_tokens=fresh_prefill,
            generated_tokens=real_gen,
            reasoning_tokens=reasoning_tokens,
            cache_hit=bool(getattr(gen_target, "_last_cache_hit", False)),
            flow_key=str(getattr(gen_target, "_last_flow_key", "") or ""),
            end_reason=str(getattr(gen_target, "_last_end_reason", "") or ""),
            temperature=getattr(gen_target, "_last_temperature", None),
            requested_effort=_req_effort,
            effort_point=_effort_point,
            # Prefer the per-stream wall spans (batched seats stash them —
            # concurrency-accurate); fall back to the global tracker's
            # single-generation timing for the pool path.
            prefill_ms=round(
                (
                    getattr(gen_target, "_last_prefill_s", 0)
                    or _diag.get("eval_duration", 0)
                    or 0
                )
                * 1000,
                1,
            ),
            decode_ms=round(
                (
                    getattr(gen_target, "_last_decode_s", 0)
                    or _diag.get("generation_duration", 0)
                    or 0
                )
                * 1000,
                1,
            ),
        )

    except Exception:
        if own_times:
            times.log("failed")
        raise
    finally:
        if backend.capabilities.manual_pooling and instance is not None:
            await backend.release_instance(instance)
        if own_times:
            times.log("asker left")


async def run_raw_completion(
    prompt: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    grammar: Optional[str] = None,
    reasoning: Optional[str] = None,
    effort: Optional[int] = None,
) -> Tuple[str, int]:
    """
    Run a non-streaming completion that returns raw model output.

    Identical to run_completion but SKIPS delimiter stripping.
    Returns the full model output including channel markers, thinking
    text, and delimiter tokens. Used for training data collection.

    ``effort`` (``reasoning``: its DEPRECATED alias) applies the same
    per-request head-swap AND think gate run_completion does. The gate was
    missing here until 2026-12-04 — the generation prompt rendered at the
    default while the head swapped — so a gate family (gemma, deepseek41)
    took the head's effort with the wrong prefill.

    ``reasoning`` was MISSING here entirely until 2026-07-26, and the
    omission was silent: the
    GraphQL CompletionRequest advertises a `reasoning` field, the raw resolver
    accepted it, and then dropped it on the floor. Anything driving level
    comparisons through rawCompletion therefore got N identical copies while
    believing it had N levels — which is exactly what happened to the
    adaptive_thinking counterfactual corpus regeneration (4,107 requests, three
    "levels", CoT lengths 764/779/781 = noise).

    Args:
        prompt: User prompt text
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        grammar: Optional grammar constraint
        effort: Reasoning effort 0-100 (None = the config's default)
        reasoning: DEPRECATED alias for ``effort``

    Returns:
        Tuple of (raw_text, approximate_token_count)
    """
    if not prompt:
        raise ValueError("`prompt` must be a non-empty string")
    effort = request_effort(effort, reasoning)  # raises on an invalid value

    max_tokens = resolve_max_tokens(max_tokens)
    temperature = resolve_temperature(temperature)

    static_tokens = static_tokens_manager.get_static_tokens()

    # The serving backend's config resolves the effort, as run_completion (D14).
    backend = await _get_backend()
    renderer = _text_renderer(backend)
    point = renderer.resolve(effort)

    tokenizer = get_cached_tokenizer()
    dynamic_ids = build_full_prompt(prompt, tokenizer, effort=point)
    total_len = len(static_tokens) + len(dynamic_ids)

    if total_len > config.model.stream_context_limit:
        raise ValueError(
            f"Combined prompt length ({total_len}) exceeds the model's "
            f"per-stream context limit of {config.model.stream_context_limit} tokens."
        )

    # The prompt fits; now make the GENERATION fit alongside it. Re-resolving
    # is idempotent for the default chain and only ever lowers the budget.
    max_tokens = resolve_max_tokens(max_tokens, prepopulated=total_len)

    full_prompt = list(static_tokens) + dynamic_ids

    instance = None

    if backend.capabilities.manual_pooling:
        instance = await backend.acquire_instance()

    try:
        gen_kwargs = {}
        if grammar:
            gen_kwargs["grammar"] = grammar
        # Per-request reasoning HEAD-SWAP, mirroring run_completion. There is
        # no flow-prefix case on the raw path, so no pinned-KV guard is needed.
        if effort is not None:
            gen_kwargs["effort"] = effort
        _hold = _resolve_think_hold(point, renderer)
        if _hold:
            gen_kwargs["think_hold"] = _hold
        gen_kwargs = _with_think_shut(gen_kwargs, point, renderer)

        answer = await backend.generate_async(
            instance=instance or backend,
            prompt_tokens=full_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            **gen_kwargs,
        )

        # NO delimiter stripping — return raw output
        tokens_generated = _approximate_token_count(answer)

        log_interaction(prompt=prompt, response=answer, mode="raw-capture")
        return answer, tokens_generated

    finally:
        if backend.capabilities.manual_pooling and instance is not None:
            await backend.release_instance(instance)


def stream_completion(
    prompt: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    grammar: Optional[str] = None,
    effort: Optional[int] = None,
    reasoning: Optional[str] = None,
    times: Optional[PairTimes] = None,
) -> AsyncGenerator[Tuple[str, bool], None]:
    """
    Run a streaming completion.

    Args:
        prompt: User prompt text
        max_tokens: Maximum tokens to generate (uses config default if None)
        temperature: Sampling temperature (uses config default if None)
        effort: Reasoning effort 0-100 (None = the config's default) — the
            think gate and the per-request head-swap, as run_completion. The
            streaming path took no level at all until 2026-12-04.
        reasoning: DEPRECATED alias for ``effort``
        times: The pair's times, when the caller keeps them and writes the
            pair's log line itself (core/pair_times.py); else made and
            written here.

    Yields:
        Tuple of (text_chunk, is_complete)

    Raises:
        RuntimeError: If static buffer not loaded
        ValueError: If prompt is empty or exceeds context window
    """
    effort = request_effort(effort, reasoning)  # raises on an invalid value
    own = times is None
    times = times or PairTimes(prompt or "", "stream")
    return _pair_stream(
        _stream_plain(prompt, max_tokens, temperature, grammar, effort, times),
        times,
        own,
    )


async def _stream_plain(
    prompt: str,
    max_tokens: Optional[int],
    temperature: Optional[float],
    grammar: Optional[str],
    effort: Optional[int],
    times: PairTimes,
) -> AsyncGenerator[Tuple[str, bool], None]:
    """stream_completion's stream, before the pair's line is seen to.
    ``effort``: already parsed by the caller (formats/effort.py request_effort)."""
    if not prompt:
        raise ValueError("`prompt` must be a non-empty string")

    max_tokens = resolve_max_tokens(max_tokens)
    temperature = resolve_temperature(temperature)

    static_tokens = static_tokens_manager.get_static_tokens()

    # The serving backend's config resolves the effort, as run_completion (D14).
    backend = await _get_backend()
    renderer = _text_renderer(backend)
    point = renderer.resolve(effort)

    # Build complete prompt BEFORE acquiring instance to minimize pool hold time
    tokenizer = get_cached_tokenizer()
    dynamic_ids = build_full_prompt(prompt, tokenizer, effort=point)
    total_len = len(static_tokens) + len(dynamic_ids)

    if total_len > config.model.stream_context_limit:
        raise ValueError(
            f"Combined prompt length ({total_len}) exceeds the model's "
            f"per-stream context limit of {config.model.stream_context_limit} tokens."
        )

    # The prompt fits; now make the GENERATION fit alongside it. Re-resolving
    # is idempotent for the default chain and only ever lowers the budget.
    max_tokens = resolve_max_tokens(max_tokens, prepopulated=total_len)

    full_prompt = list(static_tokens) + dynamic_ids

    # Acquire an instance (if backend uses manual pooling)
    instance = None

    if backend.capabilities.manual_pooling:
        instance = await _take_instance(backend, times)

    wrote_from = None  # when the first token came
    written: List[str] = []  # every chunk, reasoning too
    try:
        delim = _get_delimiter()
        buffer = ""
        started = False
        captured_chunks: List[str] = []

        # Import tracker for thinking capture
        thinking_tracker = None
        if delim:
            from core.generation_tracker import get_tracker

            thinking_tracker = get_tracker()

        # Per-request head-swap + think-hold, as run_completion (no flow
        # prefix on this path). Grammar is still not forwarded here.
        stream_kwargs: dict = {}
        if effort is not None:
            stream_kwargs["effort"] = effort
        _hold = _resolve_think_hold(point, renderer)
        if _hold:
            stream_kwargs["think_hold"] = _hold

        # Use backend's async streaming generation
        async for chunk in backend.generate_stream_async(
            instance=instance or backend,
            prompt_tokens=full_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            **_with_think_shut(stream_kwargs, point, renderer),
        ):
            if wrote_from is None:
                wrote_from = time.monotonic()
                times.token()
            written.append(chunk)
            if not delim:
                # No delimiter, yield everything
                if chunk:
                    captured_chunks.append(chunk)
                yield (chunk, False)
                continue

            if not started:
                # Still looking for delimiter — accumulate as thinking
                buffer += chunk
                if thinking_tracker:
                    thinking_tracker.append_thinking(chunk)
                idx = buffer.find(delim)
                if idx != -1:
                    started = True
                    if thinking_tracker:
                        thinking_tracker.mark_thinking_complete()
                    after = buffer[idx + len(delim) :]
                    if after:
                        captured_chunks.append(after)
                        yield (after, False)
                    buffer = ""  # Clear buffer after finding delimiter
            else:
                # Delimiter found, yield everything
                if chunk:
                    captured_chunks.append(chunk)
                yield (chunk, False)

        # Handle case where delimiter was never found
        if delim and not started and buffer:
            log.warning(
                f"⚠️ Delimiter token {delim!r} never appeared during streaming."
            )
            captured_chunks.append(buffer.strip())
            yield (buffer.strip(), False)

        # Capture raw output for training (full text including thinking)
        from core.interaction_logger import log_raw_generation

        full_raw = (
            buffer + "".join(captured_chunks) if delim else "".join(captured_chunks)
        )
        if full_raw:
            log_raw_generation(
                raw_text=full_raw,
                stop_reason="stream",
                prompt_text=prompt,
            )

        # Signal completion. Thinking attached for the same reason as the
        # non-stream site: the joined chunks are post-strip, and the raw
        # capture lives in a separate file most analyses never open.
        if captured_chunks:
            from core.generation_tracker import get_tracker as _get_tracker

            _think = (_get_tracker().get_thinking() or {}).get("content", "") or ""
            log_interaction(
                prompt=prompt,
                response="".join(captured_chunks),
                mode="stream",
                extra={"thinking": _think[:200_000]} if _think else None,
            )
        yield ("", True)

    finally:
        _generation_over(
            times, backend, instance or backend, "".join(written), wrote_from
        )
        if backend.capabilities.manual_pooling and instance is not None:
            await backend.release_instance(instance)


# ------------------------------------------------------------------
# Tool-augmented inference
# ------------------------------------------------------------------


def _build_messages_tokens(messages: list, tokenizer, renderer: Any) -> list:
    """Tokenize a multi-turn message list using the format renderer.

    Built from (text, is_framing) segments so structural framing tokenizes as
    canonical special tokens while message content stays plain text.

    ``renderer``: the request's ``_text_renderer``, so the generation prompt's
    gate (at the default effort) resolves against the serving backend's config.
    """
    segments: list = []
    for msg in messages:
        role = msg.get("role", "user")
        content = str(msg.get("content", ""))
        if role == "system":
            segments += renderer.render_message_segments("system", content)
        elif role == "assistant":
            segments += renderer.render_assistant_history_segments(content)
        elif role == "tool":
            # Tool results rendered as user messages for simplicity
            segments += renderer.render_user_segments(content)
        else:
            segments += renderer.render_user_segments(content)
    segments += renderer.render_generation_prompt_segments()
    return tokenize_segments(tokenizer, segments)


async def run_chat_completion(
    messages: list,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    grammar: Optional[str] = None,
) -> Tuple[str, int]:
    """Run a non-streaming completion from an OpenAI-style ``messages`` list.

    Renders the full conversation (system/user/assistant/tool turns) through the
    model's format renderer — the same path as the multi-turn/tool loop — so
    external agents that speak OpenAI chat (e.g. terminal-bench's Terminus) can
    drive the model. Prepends the static-knowledge prefix like every other path;
    run the server with ``--skip-knowledge`` for a bare model (no SOUL.md
    persona) when the external scaffold supplies its own system prompt.

    Returns: (generated_text, approximate_token_count).
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("`messages` must be a non-empty list")

    max_tokens = resolve_max_tokens(max_tokens)
    temperature = resolve_temperature(temperature)
    temperature = resolve_temperature(temperature, label="ChatCompletion")

    # The serving backend's config resolves the default effort (D14).
    backend = await _get_backend()
    renderer = _text_renderer(backend)

    # Build complete prompt BEFORE acquiring instance (mirror run_completion /
    # run_tool_completion: static knowledge prefix + rendered conversation).
    static_tokens = static_tokens_manager.get_static_tokens()
    tokenizer = get_cached_tokenizer()
    dynamic_ids = _build_messages_tokens(messages, tokenizer, renderer)
    full_prompt = list(static_tokens) + dynamic_ids
    if len(full_prompt) > config.model.stream_context_limit:
        raise ValueError(
            f"Combined prompt length ({len(full_prompt)}) exceeds the model's "
            f"per-stream context limit of {config.model.stream_context_limit} tokens."
        )

    instance = None
    if backend.capabilities.manual_pooling:
        instance = await backend.acquire_instance()
    try:
        gen_kwargs = _with_think_shut(
            {"grammar": grammar} if grammar else {}, None, renderer
        )
        answer = await backend.generate_async(
            instance=instance or backend,
            prompt_tokens=full_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            **gen_kwargs,
        )
        answer = _strip_delimiter(
            answer, prefilled_think=_prefills_think(None, renderer)
        )
        tokens_generated = _approximate_token_count(answer)
        log_interaction(prompt=str(messages)[:500], response=answer, mode="chat")
        return answer, tokens_generated
    finally:
        if backend.capabilities.manual_pooling and instance is not None:
            await backend.release_instance(instance)


# ── The seat a tool-using answer runs on ─────────────────────────────────
#
# Until 2026-11-25 every round of a tool loop was a request of its own: the
# seat was given back when a call was read, and the next round took a seat
# again and read the question, the model's call and the tool's result from
# the head up. Three costs, all seen on Kippa that day: about a fifth of what
# a lookup-heavy run read was read a second time; between rounds a
# half-answered asker went to the back of the line behind new arrivals; and
# the hand-back in the middle of an answer is where a seat was once lost for
# good (2026-11-21).
#
# Now the answer keeps its seat from its first generation to its last. After
# a round whose turn ended cleanly, the next round APPENDS to what the seat
# holds: the close of the model's turn, the tool's result as a user turn, and
# the generation prompt. The model's turn stays as it wrote it, reasoning
# included. When the seat cannot be shown to end exactly on the model's turn
# (the loop cut the stream short, the model wrote past its call, a stop that
# was more than one token), the seat is put back to its head and the round is
# read in full, as every round used to be: slower, never wrong. A recurrent
# model's state can be added to but not cut back, which is why nothing here
# cuts: it appends, or it starts the seat over.
#
# Only seats of the batched engine are kept (they can be put back to their
# head, SeqSlot.purge_to). A pool instance is taken and returned round by
# round as before, and a backend that pools for itself has nothing to keep.

#: Structural markers of the channel families (<|end_message|> and the like):
#: not counted when a round's writing is measured.
_STRUCTURAL_MARKER_RE = re.compile(r"<\|[^|<>]{1,40}\|>")

#: Chunks read after a call's closer on a kept seat, waiting for the turn to
#: end itself (a model writes its end-of-turn right after the closer, in a
#: token or two). More than this and it is writing on: the stream is cut.
_AFTER_CALL_CHUNKS = 6


def _one_token_stops(backend) -> set:
    """The stop strings of the active family that are ONE token. A turn that
    ends on one of them leaves nothing of it in the cache (the token that
    stops a stream is never fed); a stop of several tokens leaves its first
    tokens behind."""
    out = set()
    tokenize = getattr(backend, "tokenize", None)
    if tokenize is None:
        return out
    for text in _get_format_renderer(config.model.family).stop_tokens():
        try:
            ids = tokenize(text, special=True)
        except Exception:  # noqa: BLE001 — a stop that cannot be read is not one token
            continue
        if len(ids) == 1:
            out.add(int(ids[0]))
    return out


def _seat_ends_on_the_turn(seat, backend) -> bool:
    """Whether the seat's cache ends exactly where the model's turn ended:
    every token the model wrote is in it, and nothing of what stopped it.
    Decided on the engine's own count of what was sampled and what was fed
    (SeqSlot._last_* and n_tokens), not on the text."""
    try:
        if getattr(seat, "dead", False) or getattr(
            seat, "_needs_context_refresh", False
        ):
            return False
        if getattr(seat, "_last_end_reason", "") != "completed":
            return False
        written = list(getattr(seat, "_last_completion_tokens", None) or [])
        start = getattr(seat, "_last_gen_start_pos", None)
        if start is None or not written:
            return False
        fed = int(seat.n_tokens) - int(start)
        if fed == len(written):
            return True  # stopped on an end-of-generation token
        if fed == len(written) - 1:
            return int(written[-1]) in _one_token_stops(backend)
        return False
    except Exception:  # noqa: BLE001 — any doubt reads the round in full
        return False


def _tool_result_turn_tokens(result_text: str, tokenizer, renderer: Any = None) -> list:
    """What is appended to a seat that ends on the model's turn: the close of
    that turn, the tool's result as a user turn, the generation prompt. The
    same three pieces a session's next turn is built from. ``renderer``: the
    round's ``_text_renderer`` (None = the primary's), so the generation
    prompt is the one the first round's prompt was built with."""
    if renderer is None:
        renderer = _text_renderer()
    segments: list = []
    segments += renderer.render_turn_transition_segments()
    segments += renderer.render_user_segments(result_text)
    segments += renderer.render_generation_prompt_segments()
    return tokenize_segments(tokenizer, segments)


def _nothing_after_call(tail: str) -> bool:
    """Whether the answer held nothing after its call but the closing of a
    code fence the call was written in."""
    tail = tail.strip()
    return not tail or tail == "```"


def _unopened_think_close(raw: str, prefilled_think: bool) -> int:
    """Where ``raw`` closes a thought that was never opened, or -1.

    A model whose thinking is off sometimes writes its answer, or its tool
    call, then the mark that closes a thought, then an answer (Qwen 3.8 with
    its thinking prefilled closed: 6 of Kippa's 175 answers, raw text read
    2026-11-27). Four times the answer came twice over, word for word; once
    it came again in other words; once a card lookup was written, then the
    mark, then an answer saying the card could not be found.

    By the format's grammar a closer with no opener in the stream means the
    opener was in the prompt, so all that came before it is thought
    (fsm_labeller, _chatml_start_phase). Here the caller knows the prompt
    opened none (``prefilled_think`` is False: a thinking-off config, a think
    prefilled closed), so what came before the mark was written as the
    answer: it has been sent to the reader as it came, and a call in it was
    meant. The streaming tool loop reads the two sides of the mark apart.

    Only the tag-shaped families have such a mark.
    """
    if prefilled_think:
        return -1
    try:
        thinking = _get_format_renderer(config.model.family).s.thinking
    except Exception:  # noqa: BLE001 — a family that cannot be read has none
        return -1
    if thinking.style != "inline_tags" or not thinking.close_tag:
        return -1
    close_at = raw.find(thinking.close_tag)
    if close_at == -1:
        return -1
    opened = raw.find(thinking.open_tag) if thinking.open_tag else -1
    return close_at if opened == -1 or opened > close_at else -1


def _second_writing_from(
    shown: str, text: str, firm: int, call_at: int
) -> Optional[int]:
    """Where the reader stands in ``text``, a SECOND writing of an answer
    whose first writing they have already been sent (``shown``): what a model
    wrote after closing a thought it never opened (_unopened_think_close).

    The first writing has been sent as it came and cannot be taken back.
    Sending the second from the length already sent, as this loop did until
    2026-11-27, spliced the two wherever they differed ("What would you
    l.cards/using_the_binder#kippa)"), and left the first eleven characters
    short where the second was the shorter ("...game_rules/index.h").

    ``firm`` is how much of ``text`` could be sent were it a first writing
    (the rest is held back: a marker or a call may be in the making);
    ``call_at`` is where a tool call opens in it, or -1.

    Returns the index up to which ``text`` is what the reader has, for the
    loop to go on from: the second writing goes on from the first, or makes a
    call (the words before a call are not sent a second time). -1: it says
    the same again so far, wait. None: it says something else, so the first
    writing stands and nothing more of this one is for the reader.
    """
    if call_at != -1:
        return len(shown) if text[:call_at].startswith(shown) else call_at
    said = text[:firm]
    if said.startswith(shown):
        return len(shown)
    if shown.startswith(said):
        return -1
    return None


class _ToolSeat:
    """The seat (or pool instance) of one tool-using answer."""

    def __init__(self, times: Optional[PairTimes] = None) -> None:
        self.backend: Any = None
        self.instance: Any = None
        # The pair's times (core/pair_times.py). Kept by whoever asked; a
        # seat nobody keeps times for has its own, which are never written.
        self.times = times or PairTimes("", "seat")
        self._counted: Any = None  # the token count the last round left
        self.kept = False  # a batched seat: ours until the answer is done
        self._append: Optional[list] = None  # next round's tokens, on top
        self.rounds_appended = 0
        self.rounds_reread = 0

    async def take(self, backend) -> Any:
        """The instance this round generates on (None when the backend pools
        for itself)."""
        self.backend = backend
        if self.instance is None and backend.capabilities.manual_pooling:
            self.instance = await _take_instance(backend, self.times)
            self.kept = hasattr(self.instance, "purge_to")
            self._append = None
            self._counted = None
        return self.instance

    def round_written(self, raw: str, wrote_from: Optional[float]) -> None:
        """A streamed round is closed: fold it into the pair's times. Called
        BEFORE round_over, which may give the instance and its count back."""
        target = self.instance if self.instance is not None else self.backend
        self._counted = _generation_over(
            self.times, self.backend, target, raw, wrote_from, self._counted
        )

    def whole_round_written(self, raw: str, started: float) -> None:
        """round_written for a round that came back whole."""
        target = self.instance if self.instance is not None else self.backend
        self._counted = _whole_generation_over(
            self.times, self.backend, target, raw, started, self._counted
        )

    def prompt(
        self, static_tokens, messages: list, tokenizer, renderer: Any = None
    ) -> tuple:
        """(prompt tokens, generate kwargs, tokens the stream will hold).
        ``renderer``: the round's ``_text_renderer`` (None = the primary's)."""
        if self._append is not None:
            total = int(self.instance.n_tokens) + len(self._append)
            return self._append, {"static_in_prompt": False}, total
        full = list(static_tokens) + _build_messages_tokens(
            messages,
            tokenizer,
            renderer if renderer is not None else _text_renderer(),
        )
        return full, {}, len(full)

    async def round_over(self) -> None:
        """A round's generation is closed. An instance that is not kept goes
        back now, as it always did."""
        if self.instance is not None and not self.kept:
            await self.release()

    async def next_round(self, result_text: str, clean: bool, tokenizer) -> None:
        """Make the kept seat ready for the round that reads ``result_text``:
        append to it when it ends on the model's turn, else put it back to
        its head."""
        self._append = None
        seat = self.instance
        if seat is None or not self.kept:
            return
        if clean and _seat_ends_on_the_turn(seat, self.backend):
            self._append = _tool_result_turn_tokens(
                result_text, tokenizer, _text_renderer(self.backend)
            )
            self.rounds_appended += 1
            log.info(
                "🪑 tool seat seq %s kept: next round appends %d tokens to %d",
                getattr(seat, "seq", "?"),
                len(self._append),
                int(seat.n_tokens),
            )
            return
        self.rounds_reread += 1
        log.info(
            "🪑 tool seat seq %s kept, started over: %s",
            getattr(seat, "seq", "?"),
            (
                "the turn did not end on its call"
                if not clean
                else f"the cache does not end on the turn "
                f"({getattr(seat, '_last_end_reason', '?')})"
            ),
        )
        from fastapi.concurrency import run_in_threadpool

        try:
            await run_in_threadpool(seat.purge_to, int(seat.static_len))
            fresh = (
                int(seat.n_tokens) == int(seat.static_len)
                and not getattr(seat, "_needs_context_refresh", False)
                and not getattr(seat, "dead", False)
            )
        except (
            Exception
        ) as exc:  # noqa: BLE001 — a seat that cannot be reset is returned
            log.warning("⚠️ seat could not be put back to its head: %s", exc)
            fresh = False
        if not fresh:
            # Not a seat to build on: return it and take another next round.
            await self.release()

    async def release(self) -> None:
        instance, self.instance = self.instance, None
        self._append = None
        if instance is not None:
            await self.backend.release_instance(instance)


async def run_tool_completion(
    prompt: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    grammar: Optional[str] = None,
    request_id: Optional[str] = None,
    times: Optional[PairTimes] = None,
) -> Tuple[str, int]:
    """
    Run a completion with tool-call support.

    If the model emits ``<tool_call>...</tool_call>`` in its response the
    server executes the tool, injects the result, and re-prompts the model.
    Loops up to ``config.tools.max_iterations`` times.

    Falls back to plain ``run_completion()`` when tools are disabled.

    ``request_id`` labels EVERY iteration of the loop — they are all the same
    logical request from the caller's side, so a polling client stays matched
    across the tool round-trips rather than losing its identity mid-turn.
    """
    tools_cfg = config.tools
    if not tools_cfg.enabled:
        return await run_completion(
            prompt, max_tokens, temperature, request_id=request_id, times=times
        )

    own_times = times is None
    times = times or PairTimes(prompt or "", "tool")
    max_tokens = resolve_max_tokens(max_tokens)
    temperature = resolve_temperature(temperature)

    # Start with the user's original prompt
    messages: list = [{"role": "user", "content": _with_question_notes(prompt)}]
    seat = _ToolSeat(times)
    try:
        outcome = await _run_tool_rounds(
            prompt, messages, seat, max_tokens, temperature, request_id
        )
        if outcome.text.strip():
            times.text()
        if own_times:
            times.log()
        return outcome
    except Exception:
        if own_times:
            times.log("failed")
        raise
    finally:
        await seat.release()
        if own_times:
            times.log("asker left")


async def _run_tool_rounds(
    prompt: str,
    messages: list,
    seat: "_ToolSeat",
    max_tokens: int,
    temperature: float,
    request_id: Optional[str],
) -> "CompletionOutcome":
    """run_tool_completion's rounds, on one seat (see _ToolSeat)."""
    from tools.protocol import (
        bare_call_as_tagged,
        parse_tool_call,
        has_tool_call,
        format_tool_result,
        strip_tool_calls,
        unreadable_bare_call_from,
    )
    from tools.registry import get_registry

    tools_cfg = config.tools
    registry = get_registry()
    total_tokens = 0
    json_calls = getattr(tools_cfg, "call_format", "markup") == "json"

    for iteration in range(tools_cfg.max_iterations):
        # The serving backend's config resolves the default effort (D14).
        backend = await _get_backend()
        renderer = _text_renderer(backend)

        # Build full token sequence: static knowledge + conversation
        static_tokens = static_tokens_manager.get_static_tokens()
        tokenizer = get_cached_tokenizer()
        instance = await seat.take(backend)
        prompt_tokens, gen_kwargs, held = seat.prompt(
            static_tokens, messages, tokenizer, renderer
        )
        gen_kwargs = _with_think_shut(gen_kwargs, None, renderer)

        if held > config.model.stream_context_limit:
            raise ValueError(
                f"Combined prompt length ({held}) exceeds "
                f"per-stream context limit ({config.model.stream_context_limit})."
            )

        started = time.monotonic()
        whole = ""  # the round as the model wrote it
        try:
            answer = await backend.generate_async(
                instance=instance or backend,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                **gen_kwargs,
                **({"request_id": str(request_id)} if request_id else {}),
            )
            whole = answer
            prefilled = _prefills_think(None, renderer)

            def content_of(text: str) -> str:
                return bare_call_as_tagged(
                    _strip_delimiter(text, prefilled_think=prefilled, tool_calls=True),
                    anywhere=json_calls,
                )

            answer = content_of(whole)
            # A thought closed that was never opened (_unopened_think_close).
            # Nothing has been sent here, so what follows the mark is the
            # answer, as the grammar has it, with two exceptions: a call
            # written before the mark is made (what follows it answers a
            # result the model was never given), and text that nothing
            # follows is the answer.
            close_at = _unopened_think_close(whole, prefilled)
            if close_at != -1:
                first = content_of(whole[:close_at])
                if has_tool_call(first) or not answer.strip():
                    answer = first
            total_tokens += _approximate_token_count(answer)
        finally:
            seat.whole_round_written(whole, started)
            await seat.round_over()

        # Check for a tool call in the output
        if not has_tool_call(answer):
            # No tool call — we're done. What set out to be a call without
            # tags and cannot be read is not the answer: the reader gets the
            # words before it (tools/protocol.py, unreadable_bare_call_from).
            cut = unreadable_bare_call_from(answer, anywhere=json_calls)
            if cut != -1:
                log.warning("⚠️ Unreadable tool call (no tags) — answering without it")
                log.info("🔧 unreadable call as written: %r", answer[cut:][-360:])
                answer = answer[:cut].rstrip()
            log_interaction(prompt=prompt, response=answer, mode="tool")
            return CompletionOutcome(
                text=answer,
                tokens_generated=total_tokens,
                generated_tokens=total_tokens,
            )

        tc = parse_tool_call(answer)
        if tc is None or iteration + 1 == tools_cfg.max_iterations:
            # A call that cannot be run: unreadable, or made in the last
            # round, where no generation is left to read its result (running
            # it would be work nobody sees). The reader gets the words before
            # it and NEVER the markup — until 2026-11-22 both cases returned
            # the raw <tool_call> text as the answer.
            if tc is None:
                log.warning("⚠️ Unreadable tool call — answering without it")
                log.info("🔧 unreadable call as written: %r", whole[-360:])
            else:
                log.warning(
                    "⚠️ Tool loop hit max iterations (%d)", tools_cfg.max_iterations
                )
            answer = strip_tool_calls(answer)
            log_interaction(
                prompt=prompt,
                response=answer,
                mode="tool" if tc is None else "tool-max-iter",
            )
            return CompletionOutcome(
                text=answer,
                tokens_generated=total_tokens,
                generated_tokens=total_tokens,
            )

        # Execute the tool
        log.info("🔧 Tool call [iter %d]: %s(%s)", iteration + 1, tc.name, tc.params)
        try:
            result_json = registry.execute(tc.name, tc.params)
        except KeyError:
            result_json = f'{{"error": "Unknown tool: {tc.name}"}}'
        except Exception as exc:
            result_json = f'{{"error": "{exc}"}}'

        # Build the next conversation turn
        # Strip everything after the tool call from the assistant message
        at = answer.index(tc.raw_match)
        pre_call = answer[:at].strip()
        assistant_msg = f"{pre_call}\n{tc.raw_match}" if pre_call else tc.raw_match
        # The round that reads this result is the last: it is told so.
        result_text = format_tool_result(
            tc.name, result_json, last=iteration + 2 == tools_cfg.max_iterations
        )
        messages.append({"role": "assistant", "content": assistant_msg})
        messages.append({"role": "user", "content": result_text})
        # A whole generation always ends by itself: the seat can be built on
        # when the call was the last thing in the answer. (Not when the turn
        # closed a thought it never opened: what it wrote after the mark is
        # in the seat too.)
        await seat.next_round(
            result_text,
            clean=close_at == -1
            and _nothing_after_call(answer[at + len(tc.raw_match) :]),
            tokenizer=tokenizer,
        )

    # Not reached while max_iterations >= 1: the last round returns above.
    # Kept so that a configuration of zero rounds still answers in the shape
    # the GraphQL resolver reads (.text) instead of falling off the end.
    log.warning(
        "⚠️ Tool loop ran no round (max_iterations=%d)", tools_cfg.max_iterations
    )
    return CompletionOutcome(text="", tokens_generated=0, generated_tokens=0)


def stream_tool_completion(
    prompt: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    grammar: Optional[str] = None,
    times: Optional[PairTimes] = None,
) -> AsyncGenerator[Tuple[str, bool], None]:
    """
    Streaming completion with inline tool detection.

    Streams tokens to the client in real-time.  A parallel buffer is
    scanned for ``<tool_call>`` markers.  If one appears mid-stream:

    1. Tokens before the marker have already been yielded (natural UX).
    2. The marker + JSON payload are accumulated silently.
    3. The tool is executed server-side.
    4. A new generation is started with the tool result injected, and
       its tokens resume streaming to the client.

    Falls back to plain ``stream_completion()`` when tools are disabled.

    ``times``: the pair's times, when the caller keeps them and writes the
    pair's log line itself (core/pair_times.py); else made and written here.
    """
    own = times is None
    times = times or PairTimes(prompt or "", "stream-tool")
    return _pair_stream(
        _stream_tool(prompt, max_tokens, temperature, times), times, own
    )


async def _stream_tool(
    prompt: str,
    max_tokens: Optional[int],
    temperature: Optional[float],
    times: PairTimes,
) -> AsyncGenerator[Tuple[str, bool], None]:
    """stream_tool_completion's stream, before the pair's line is seen to."""
    tools_cfg = config.tools
    if not tools_cfg.enabled:
        plain = stream_completion(prompt, max_tokens, temperature, times=times)
        try:
            async for chunk in plain:
                yield chunk
        finally:
            await plain.aclose()
        return

    max_tokens = resolve_max_tokens(max_tokens)
    temperature = resolve_temperature(temperature)

    # Conversation turns for multi-round tool use
    messages: list = [{"role": "user", "content": _with_question_notes(prompt)}]
    seat = _ToolSeat(times)
    rounds = _stream_tool_rounds(prompt, messages, seat, max_tokens, temperature)
    try:
        async for piece in rounds:
            yield piece
    finally:
        # Whatever ends the answer (its last round, an error, the asker
        # hanging up), the seat goes back once, here: AFTER the rounds are
        # closed. An asker who hangs up leaves a round suspended with its
        # generation still open; closing the rounds closes that first, so the
        # seat is never given back with a stream alive on it.
        await rounds.aclose()
        await seat.release()


async def _stream_tool_rounds(
    prompt: str,
    messages: list,
    seat: "_ToolSeat",
    max_tokens: int,
    temperature: float,
) -> AsyncGenerator[Tuple[str, bool], None]:
    """stream_tool_completion's rounds, on one seat (see _ToolSeat)."""
    from tools.protocol import (
        TOOL_CALL_START,
        TOOL_CALL_END,
        bare_call_as_tagged,
        bare_call_hold_from,
        open_call_is_whole,
        open_fence_start,
        parse_tool_call,
        format_tool_result,
        strip_tool_calls,
        unreadable_bare_call_from,
    )
    from tools.registry import get_registry

    tools_cfg = config.tools
    registry = get_registry()
    # The JSON call format: a call is fenced JSON, read wherever it starts a
    # line. Under markup only a call the answer opens with is read that way.
    json_calls = getattr(tools_cfg, "call_format", "markup") == "json"

    for iteration in range(tools_cfg.max_iterations):
        # The serving backend's config resolves the default effort (D14).
        backend = await _get_backend()
        renderer = _text_renderer(backend)

        # Build token sequence
        static_tokens = static_tokens_manager.get_static_tokens()
        tokenizer = get_cached_tokenizer()
        instance = await seat.take(backend)
        prompt_tokens, gen_kwargs, held = seat.prompt(
            static_tokens, messages, tokenizer, renderer
        )
        gen_kwargs = _with_think_shut(gen_kwargs, None, renderer)

        if held > config.model.stream_context_limit:
            raise ValueError(
                f"Combined prompt length ({held}) exceeds "
                f"per-stream context limit ({config.model.stream_context_limit})."
            )

        stream = None
        ended = False  # the stream ran to its own end (we did not cut it)
        wrote_from = None  # when this round's first token came
        try:
            raw = ""  # Everything the model wrote, reasoning and markers too
            accumulated = ""  # Its CONTENT phase so far — all a reader sees
            yielded_up_to = 0  # How much of that we've already sent
            shown = ""  # This round's text as it was sent
            # A thought closed that was never opened (_unopened_think_close):
            marked = False  # ... has been seen in this round
            second = False  # ... after text was sent: what follows rewrites it
            parted = False  # ... and says something else than what was sent
            unsent = ""  # ... before any was sent: the answer, if none follows
            found_tool = False
            unread = 0  # Chunks since the phases were last read
            last_read = _phase_clock()  # ... and when they were
            after_call = 0  # Chunks read past a closed call, on a kept seat
            prefilled = _prefills_think(None, renderer)
            # Held back from the reader at the end of what has been read: a
            # marker or a call's opener may be arriving across chunks.
            safety = len(TOOL_CALL_START)

            def content_of(text: str) -> str:
                return bare_call_as_tagged(
                    _content_so_far(text, prefilled), anywhere=json_calls
                )

            stream = backend.generate_stream_async(
                instance=instance or backend,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                **gen_kwargs,
            )
            async for chunk in stream:
                if wrote_from is None:
                    wrote_from = time.monotonic()
                    seat.times.token()
                raw += chunk
                if found_tool:
                    # The call is closed and the seat is kept: nothing more
                    # is for the reader. Wait for the turn to end itself, so
                    # that the seat ends on it; a model that writes on is cut.
                    after_call += 1
                    if after_call > _AFTER_CALL_CHUNKS:
                        break
                    continue
                unread += 1
                # CONTENT ONLY (2026-11-22). This loop used to stream the raw
                # text, which was right for the one model it had ever served
                # (no reasoning). A thinking model's whole deliberation, and
                # markers like <|end_message|>, went to the reader with it.
                # Markers arrive as whole tokens, so a chunk without a marker
                # character cannot change the phase: those are batched, and
                # once the answer's text has begun, read again as often as
                # _PHASE_EVERY_SECONDS allows (see there).
                if (
                    unread < _PHASE_EVERY_CHUNKS
                    and not any(c in chunk for c in "<>[]")
                    and not (
                        accumulated
                        and _phase_clock() - last_read >= _PHASE_EVERY_SECONDS
                    )
                ):
                    continue
                unread = 0
                last_read = _phase_clock()
                accumulated = content_of(raw)
                if not marked:
                    close_at = _unopened_think_close(raw, prefilled)
                    if close_at != -1:
                        # The model closed a thought it never opened. What
                        # it wrote before the mark was written as its answer.
                        marked = True
                        first = content_of(raw[:close_at])
                        call_at = first.find(TOOL_CALL_START)
                        log.warning(
                            "🧠 a thought closed that was never opened, after "
                            "%d characters (%d of them sent): %s",
                            len(first),
                            len(shown),
                            (
                                "they hold a call, which is made"
                                if call_at != -1
                                else (
                                    "they stand, and what follows is read "
                                    "against them"
                                    if shown
                                    else "what follows is the answer"
                                )
                            ),
                        )
                        if call_at != -1:
                            # A call: it is made. What follows the mark
                            # answers a result the model has not been given.
                            accumulated = first
                            if call_at > yielded_up_to:
                                cut = open_fence_start(first[:call_at])
                                pre = first[yielded_up_to : max(cut, yielded_up_to)]
                                if pre:
                                    yield (pre, False)
                            found_tool = True
                            break
                        if shown:
                            # The reader has most of it: they are sent the
                            # rest now, and what the model writes next is
                            # read against it (_second_writing_from).
                            second = True
                            rest = ""
                            if first.startswith(shown):
                                rest = first[len(shown) :].rstrip()
                            if rest:
                                yield (rest, False)
                                shown += rest
                        else:
                            unsent = first
                if not second and len(accumulated) < yielded_up_to:
                    continue  # a marker took back what was held; wait
                # What may yet be a call with no tags is not shown until it
                # is one, or is not (tools/protocol.py, bare_call_hold_from).
                hold_from = bare_call_hold_from(accumulated, anywhere=json_calls)

                # Check if we've started seeing a tool call marker
                start_idx = accumulated.find(TOOL_CALL_START)
                if second:
                    firm = max(0, min(len(accumulated) - safety, hold_from))
                    at = _second_writing_from(shown, accumulated, firm, start_idx)
                    if at is None:
                        parted = True
                        break
                    if at < 0:
                        continue
                    yielded_up_to = at
                if start_idx != -1:
                    # Yield everything BEFORE the marker that hasn't
                    # been yielded yet — but not a code fence opened for
                    # the call (tools/protocol.py, open_fence_start)
                    if start_idx > yielded_up_to:
                        cut = open_fence_start(accumulated[:start_idx])
                        pre = accumulated[yielded_up_to : max(cut, yielded_up_to)]
                        if pre:
                            yield (pre, False)
                            shown += pre
                        yielded_up_to = start_idx

                    # Check if the closing marker has arrived
                    end_idx = accumulated.find(TOOL_CALL_END, start_idx)
                    if end_idx != -1:
                        # Full tool call captured — stop streaming. On a kept
                        # seat the stream is read to the turn's own end (see
                        # the top of this loop); elsewhere it is cut here.
                        found_tool = True
                        if seat.kept:
                            continue
                        break
                    # A second call opened after a first one with a body and
                    # no closer: the first is the call (tools/protocol.py,
                    # _TOOL_CALL_RE), and nothing written after it is read.
                    body_from = start_idx + len(TOOL_CALL_START)
                    next_idx = accumulated.find(TOOL_CALL_START, body_from)
                    if next_idx != -1 and accumulated[body_from:next_idx].strip():
                        found_tool = True
                        break
                    # The call is whole though no closer has come. A model
                    # that ends its turn there (a native tool message has no
                    # closer of ours) does so within a token or two, and on a
                    # kept seat that end is waited for; one that writes on is
                    # making up a result, and is cut: at once where the seat
                    # is not kept, after the wait where it is.
                    if open_call_is_whole(accumulated[start_idx:]):
                        found_tool = True
                        if seat.kept:
                            continue
                        break
                    # else: keep accumulating until </tool_call> arrives
                else:
                    # No tool call marker yet — safe to yield new text
                    if len(accumulated) > yielded_up_to:
                        new_text = accumulated[yielded_up_to:]
                        # Hold back a small buffer in case TOOL_CALL_START
                        # is being received across chunk boundaries (the
                        # same buffer keeps a marker's first character
                        # back until the FSM has seen the rest of it)
                        upto = min(len(accumulated) - safety, hold_from)
                        if upto > yielded_up_to:
                            emit = accumulated[yielded_up_to:upto]
                            yield (emit, False)
                            shown += emit
                            yielded_up_to += len(emit)
            else:
                ended = True
            if found_tool and ended:
                # Read to the turn's end: what came after the closer counts.
                accumulated = content_of(raw)
                if TOOL_CALL_START not in accumulated:
                    # ... unless it was the mark that closes a thought, the
                    # turn ending on it: read whole, the call is thought.
                    close_at = _unopened_think_close(raw, prefilled)
                    if close_at != -1:
                        marked = True
                        accumulated = content_of(raw[:close_at])
            if not found_tool and not parted:
                # The stream ended: read its phases one last time. A call
                # still open here is a call all the same — the model ended
                # its turn on it and left the closer off (Flint, 2026-11-22;
                # until then the open call was flushed to the reader as text).
                accumulated = content_of(raw)
                if second:
                    # All of it is firm now. A second writing that ended
                    # short of the first, or on other last words, adds nothing.
                    at = _second_writing_from(
                        shown,
                        accumulated,
                        len(accumulated),
                        accumulated.find(TOOL_CALL_START),
                    )
                    parted = at is None or at < 0
                    if not parted:
                        yielded_up_to = at
                elif unsent and not accumulated.strip():
                    # Nothing followed the mark: what came before it is the
                    # answer, where the grammar alone gives none at all.
                    accumulated = unsent
            if second:
                log.info(
                    "🧠 the second writing %s",
                    (
                        "made a call"
                        if found_tool
                        else (
                            "said something else and was cut"
                            if parted and not ended
                            else (
                                "added nothing"
                                if parted or len(accumulated) <= len(shown)
                                else "went on from the first"
                            )
                        )
                    ),
                )
            if parted:
                # The first writing is the answer: the reader has all of it.
                accumulated = shown
                yielded_up_to = len(shown)
            elif not found_tool:
                start_idx = accumulated.find(TOOL_CALL_START)
                if start_idx != -1:
                    found_tool = True
                    if start_idx > yielded_up_to:
                        cut = open_fence_start(accumulated[:start_idx])
                        pre = accumulated[
                            yielded_up_to : max(cut, yielded_up_to)
                        ].rstrip()
                        if pre:
                            yield (pre, False)
                    yielded_up_to = max(yielded_up_to, start_idx)
        finally:
            # A tool call ends the loop above while the model may still be
            # writing. Close the stream HERE, before the seat or instance is
            # given back and before the next iteration opens a stream. Left
            # to lazy asyncgen finalization, the abandoned stream's release
            # reached a batched seat the engine still held as live: the clear
            # was refused and the seat was never issued again (2026-11-21,
            # Kippa under decode_mode batched: one seat lost for good per
            # tool call the model wrote past).
            _close = getattr(stream, "aclose", None)
            if _close is not None:
                await _close()
            seat.round_written(raw, wrote_from)
            await seat.round_over()
            # What the model wrote this round and how much of it the reader
            # is given: the rest is reasoning. Logged because a thinking
            # setting is judged by exactly this.
            log.info(
                "🧠 round written: %d characters, %d of them answer",
                len(_STRUCTURAL_MARKER_RE.sub("", raw)),
                len(accumulated),
            )

        if not found_tool:
            # No tool call — flush remaining buffer and finish. The seat goes
            # back FIRST: what is left to send needs no seat, and a consumer
            # is not obliged to come back for it promptly (a socket that has
            # its answer may leave this generator suspended at its last yield
            # until it is collected; 24 seats were held that way by 16 askers,
            # 2026-11-25).
            await seat.release()
            # What was held back as a call that may yet come, and at the end
            # is one that cannot be read, is not sent: the reader has the
            # words before it (tools/protocol.py, unreadable_bare_call_from).
            cut = unreadable_bare_call_from(accumulated, anywhere=json_calls)
            if cut != -1:
                log.warning(
                    "⚠️ Unreadable tool call (no tags) in stream — ending without it"
                )
                # As written, as a readable call's is: which form a model
                # falls into is what the reading is mended by.
                log.info("🔧 unreadable call as written: %r", accumulated[cut:][-360:])
                accumulated = accumulated[:cut]
            if len(accumulated) > yielded_up_to:
                remaining = accumulated[yielded_up_to:].rstrip()
                if remaining:
                    yield (remaining, False)
            log_interaction(
                prompt=prompt, response=accumulated.strip(), mode="stream-tool"
            )
            yield ("", True)
            return

        # ── Tool call detected — execute it ──────────────────
        tc = parse_tool_call(accumulated)
        if tc is None or iteration + 1 == tools_cfg.max_iterations:
            # A call that cannot be run: unreadable, or made in the last
            # round, where no generation is left to read its result. The
            # words before it have been sent; the markup never is.
            await seat.release()  # before the last yield, as above
            if tc is None:
                log.warning("⚠️ Unreadable tool call in stream — ending without it")
                log.info("🔧 unreadable call as written: %r", raw[-360:])
            else:
                log.warning(
                    "⚠️ Stream tool loop hit max iterations (%d)",
                    tools_cfg.max_iterations,
                )
            log_interaction(
                prompt=prompt,
                response=strip_tool_calls(accumulated),
                mode="stream-tool",
            )
            yield ("", True)
            return

        log.info(
            "🔧 Stream tool call [iter %d]: %s(%s)", iteration + 1, tc.name, tc.params
        )
        # As the model wrote it, markers and all: which form a model falls
        # into is what a call format is chosen by.
        log.info("🔧 call as written: %r", raw[-360:])
        notice_for = getattr(registry, "notice_for", None)
        seat.times.stage(
            "tool",
            tool=tc.name,
            notice=notice_for(tc.name, tc.params) if notice_for else "",
        )
        try:
            result_json = registry.execute(tc.name, tc.params)
        except KeyError:
            result_json = f'{{"error": "Unknown tool: {tc.name}"}}'
        except Exception as exc:
            result_json = f'{{"error": "{exc}"}}'

        # Build next conversation turn
        at = accumulated.index(tc.raw_match)
        pre_call = accumulated[:at].strip()
        assistant_msg = f"{pre_call}\n{tc.raw_match}" if pre_call else tc.raw_match
        # The round that reads this result is the last: it is told so.
        result_text = format_tool_result(
            tc.name, result_json, last=iteration + 2 == tools_cfg.max_iterations
        )
        messages.append({"role": "assistant", "content": assistant_msg})
        messages.append({"role": "user", "content": result_text})
        # The seat is built on when the stream ended by itself with the call
        # as the last thing in the answer; otherwise it starts over. (A turn
        # that closed a thought it never opened is not one to build on: the
        # mark stays out of what the next round reads.)
        await seat.next_round(
            result_text,
            clean=ended
            and not marked
            and _nothing_after_call(accumulated[at + len(tc.raw_match) :]),
            tokenizer=tokenizer,
        )
        # Loop continues — next iteration streams the tool-augmented response

    # Not reached while max_iterations >= 1 (the last round returns above).
    yield ("", True)


def get_health_status() -> dict:
    """
    Get health status information.

    Returns:
        dict with status, pool_size, and available_instances
    """
    backend = get_backend()
    if backend is None:
        return {
            "status": "initializing",
            "pool_size": config.working_seats,
            "available_instances": 0,
        }

    return backend.get_health_status()


async def refresh_context(reason: str = "manual") -> dict:
    """Trigger an in-process llama.cpp context refresh.

    Drops + rebuilds the inference context (keeping weights loaded) to clear the
    LLMVP-process-level output rot ("souring") without a process restart or reboot.
    Returns the backend's status dict; a no-op on backends that don't support it.
    """
    backend = get_backend()
    if backend is None:
        return {"refreshed": 0, "reason": reason, "status": "not_initialized"}
    if not hasattr(backend, "refresh_context"):
        return {"refreshed": 0, "reason": reason, "status": "unsupported"}
    return await backend.refresh_context(reason)


# ══════════════════════════════════════════════════════════════════════
# Vision (mtmd) — a deliberately separate path
#
# This does NOT reuse _build_messages_tokens. That function flattens each
# message to `str(msg.get("content"))`, which turns a list-of-parts into
# "[{'type': 'text'...}]" with no error, and the whole text stack downstream
# is typed `prompt_tokens: List[int]` — image embeddings are not token ids and
# cannot cross that boundary. So vision hands `messages` to the mtmd handler,
# which builds its own prompt from the model's chat template.
#
# What that means, stated plainly so nobody looks for it later: the vision path
# has NO static prefix (SOUL.md), NO resident-seq cache, NO flow cache, and NO
# FSM extraction. Its response therefore reports no cache telemetry rather than
# reporting zeros that would read as cache misses.
# ══════════════════════════════════════════════════════════════════════


_VISION_BATCHED_SEM: Optional[Any] = None  # asyncio.Semaphore, lazy


def _vision_batched_semaphore(mcfg) -> Any:
    global _VISION_BATCHED_SEM
    if _VISION_BATCHED_SEM is None:
        import asyncio

        _VISION_BATCHED_SEM = asyncio.Semaphore(
            max(1, int(getattr(mcfg, "vision_batched_max_streams", 3) or 3))
        )
    return _VISION_BATCHED_SEM


#: How long a vision stream waits for a batched seat when the pool fallback
#: cannot exist (tensor split). See _acquire_vision_seat.
_VISION_SEAT_WAIT_S = 900.0
_VISION_SEAT_RETRY_PAUSE_S = 1.0


async def _acquire_vision_seat(backend, mcfg):
    """A batched seat for one vision stream.

    A seat wait that timed out used to end the batched attempt, and the caller
    then falls back to the dedicated vision pool. Under tensor split that pool
    cannot exist: one llama context per model, and the backend refuses to
    build a second. So the fallback only turned a busy server into a failed
    request. On 2026-10-01, run v50g, all 8 seats held curate/translate turns
    and figure reads failed "All inference instances are busy [vision]",
    then "cannot build a vision context". With no pool to fall back to, keep
    waiting for a seat: text turns release one every minute or so. The wait is
    capped at _VISION_SEAT_WAIT_S, after which the busy error stands. Any
    other split keeps the old one-wait-then-fallback behaviour.
    """
    import asyncio
    import time as _t

    split = str(getattr(mcfg, "split_mode", "none") or "none").lower()
    if split != "tensor":
        return await backend.acquire_instance(persona="vision")
    deadline = _t.monotonic() + _VISION_SEAT_WAIT_S
    while True:
        try:
            return await backend.acquire_instance(persona="vision")
        except RuntimeError as exc:
            if "busy" not in str(exc).lower() or _t.monotonic() >= deadline:
                raise
            log.info(
                "batched vision: every seat busy — still waiting (tensor split "
                "has no pool to fall back to)"
            )
            await asyncio.sleep(_VISION_SEAT_RETRY_PAUSE_S)


def _vision_media_wrappers(family: str) -> Tuple[str, str]:
    """The family's media wrappers (paddleocr: <|IMAGE_START|>…<|IMAGE_END|>).
    The mtmd marker itself must stay bare for mtmd_tokenize to find; the
    wrappers are ordinary template text around it."""
    try:
        from formats.registry import load_schema

        tok = load_schema(family).tokens
        return (
            getattr(tok, "media_open", "") or "",
            getattr(tok, "media_close", "") or "",
        )
    except Exception:  # noqa: BLE001 — no schema, no wrappers
        return "", ""


def _vision_media_first(family: str) -> bool:
    """Whether the family's template renders every image ahead of the text
    (PaddleOCR-VL); False for an unknown family (the request's part order)."""
    try:
        from formats.registry import load_schema

        return bool(getattr(load_schema(family).tokens, "media_first", False))
    except Exception:  # noqa: BLE001 — no schema, part order
        return False


def _vision_intake(
    messages: list,
    mcfg,
    marker: str,
    media_open: str,
    media_close: str,
    media_first: bool = False,
):
    """(system_text, user_text, images) for the request shape the RENDERER-
    DRIVEN paths serve -- one user message (text + images) and an optional
    system message -- or None for anything else (multi-turn, assistant
    history, unknown parts), which keeps the mtmd handler path. Images come
    back as raw BYTES (the encoder wants buffers, not data URIs); the media
    marker stands where each image sat. ImageIntakeError raises straight
    through: it is the shared 4xx shape.

    ONE intake for the batched and the private path (2026-10-06): the two
    used to be written separately, and a fix landed in only one of them."""
    from inference.vision_images import resolve_image_part

    roots = list(getattr(mcfg, "vision_image_roots", []) or [])
    limit = int(getattr(mcfg, "vision_max_image_bytes", 33_554_432))
    system_text = ""
    user_text_parts: list = []
    media_parts: list = []  # media_first: the images, ahead of the text
    images: list = []
    user_seen = False
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if role == "system" and isinstance(content, str):
            system_text = content
            continue
        if role != "user":
            return None
        if user_seen:
            return None
        user_seen = True
        if isinstance(content, str):
            user_text_parts.append(content)
            continue
        for part in content or []:
            ptype = (part or {}).get("type")
            if ptype in ("image_url", "image_path"):
                images.append(resolve_image_part(part, roots, limit))
                (media_parts if media_first else user_text_parts).append(
                    media_open + marker + media_close
                )
            elif ptype == "text":
                user_text_parts.append(str(part.get("text") or ""))
            else:
                return None
    if not images or not user_seen:
        return None
    if media_first:  # the template's own concatenation: images, then text, no separator
        return system_text, "".join(media_parts) + "".join(user_text_parts), images
    return system_text, " ".join(user_text_parts), images


def _vision_answer(raw: str, family: str, think: bool, *, fsm: bool) -> str:
    """THE ONE place a vision reply becomes the caller's text, on EVERY path.

    ``think``: the resolved request let the model think (VisionEffort.think),
    so it thought in its own channel, and the text path's FSM
    (_strip_delimiter) keeps the content phase only -- forwarding the
    reasoning to the tracker, exactly as run_completion does. Then
    vision_clean strips whatever scaffolding still arrives. `fsm` is False
    for a hot secondary: _strip_delimiter reads the ACTIVE config's family.

    Keyed on the RESOLUTION, not on whether an effort was sent (2026-12-04):
    an absent effort may resolve to a thinking default, and an explicit 0 on
    muse forces the content channel -- a stream the FSM labels all-delimiter,
    so splitting it returned "" for every figure read.

    Before 2026-10-06 the FSM step lived only in the batched path; the pool
    path returned muse's reasoning as the answer (the Mac, table triage)."""
    from inference.vision_text import clean as vision_clean

    if think and fsm:
        raw = _strip_delimiter(raw)
    return vision_clean(raw, family)


async def _run_vision_private(
    backend,
    mcfg,
    messages: list,
    effort: Optional[int],
    stops: list,
    resolved_max: int,
    resolved_temp: float,
    *,
    fsm: bool = True,
):
    """THE RENDERER-DRIVEN PRIVATE PATH (2026-10-06): the batched path's
    prompt, install and generation, on a private vision context instead of an
    engine seat. Returns a VisionOutcome, or None to fall back to the mtmd
    handler path -- same contract as _run_vision_batched.

    ``backend`` may be a HOT SECONDARY's (2026-12-11): everything here reads
    the serving backend and ``mcfg``, except the FSM split, which reads the
    active config's family -- ``fsm`` is False for a secondary, as on the
    handler path (_vision_answer).

    WHY. The pool path handed the whole request to llama-cpp-python's MTMD
    handler: ITS prompt (the GGUF chat template), ITS decode loop (stopping on
    any end-of-generation token) and only vision_clean on the way out. So a
    reasoning request opened the model's thinking and nothing brought it back
    out: muse on the Mac reasoned its way to the right table defects, ended
    "Let's produce final." -- and stopped. Here the prompt comes from the
    repo's OWN family renderer (render_vision_prompt: effort heads, forced
    or open content channel, gemma's pre-closed thought), the media go in
    through the instance's own mtmd context, and generate_sync drives the
    decode with the family's stop text and guards. Only WHERE the tokens
    decode differs from the batched path.

    The handler's mtmd context is ADOPTED, not duplicated: each private
    vision instance owns one handler (one projector copy), and the instance
    checkout makes it exclusive."""
    import time as _time

    from fastapi.concurrency import run_in_threadpool

    from inference.vision_batched import (
        MediaChunk,
        MtmdEncoder,
        VisionInstallError,
        render_vision_prompt,
        resolve_vision_effort,
    )
    from inference.vision_images import ImageIntakeError

    if not hasattr(backend, "acquire_vision_instance") or not hasattr(
        backend, "generate_sync"
    ):
        return None
    # ``effort``: run_vision_completion's VisionEffort (or a bare effort);
    # one resolution serves the prompt and the reply's FSM split below.
    try:
        vis = resolve_vision_effort(mcfg.family, effort, mcfg)
    except Exception:  # noqa: BLE001 — never worse than the handler path
        log.exception("private vision: effort resolution failed — handler fallback")
        return None
    stats = getattr(backend, "_vision_private_stats", None)
    if stats is None:
        stats = {"served": 0, "fallbacks": 0, "install_ms_last": 0.0}
        backend._vision_private_stats = stats

    t0 = _time.time()
    try:
        async with backend.acquire_vision_instance() as inst:
            handler = getattr(inst, "chat_handler", None)
            own = getattr(inst, "_private_mtmd", None)  # ouro: the instance's own mtmd
            if own is None and (
                handler is None or not hasattr(handler, "_init_mtmd_context")
            ):
                return None
            # THE WHOLE REQUEST IS GPU WORK, so the guard covers all of it --
            # mtmd init, the install's llama_decode calls, generation and the
            # scrub -- exactly as the handler path's does. Refreshes and latch
            # heals drain on _active_generations alone; an unguarded install
            # was invisible to them, and a proactive refresh freed Metal under
            # a live decode: SIGSEGV in llama_decode on the Mac, 2026-10-06
            # 07:48Z, 2 s after `ggml_metal_free` (the first overlap, at
            # 00:08:45, happened to survive).
            async with backend.generation_guard():
                enc = own
                if enc is None:
                    await run_in_threadpool(handler._init_mtmd_context, inst)
                    enc = MtmdEncoder(str(mcfg.mmproj_path))
                    enc._ctx = handler.mtmd_ctx
                    enc._marker = handler.media_marker
                    inst._private_mtmd = enc
                media_open, media_close = _vision_media_wrappers(mcfg.family)
                intake = _vision_intake(
                    messages,
                    mcfg,
                    enc.marker,
                    media_open,
                    media_close,
                    media_first=_vision_media_first(mcfg.family),
                )
                if intake is None:
                    return None
                system_text, user_text, images = intake
                prompt_text = render_vision_prompt(
                    mcfg.family,
                    system_text,
                    user_text,
                    enc.marker,
                    len(images),
                    effort=vis,
                    model_cfg=mcfg,
                )
                n_embd = int(inst._model.n_embd_inp())
                n_batch = int(getattr(inst, "n_batch", 512) or 512)

                def _scrub() -> None:
                    inst._ctx.memory_seq_rm(0, 0, -1)
                    inst.n_tokens = 0

                def _install() -> List[int]:
                    _scrub()  # a fresh request on a single-seq private context
                    split = enc.split_prompt(prompt_text, images, True)
                    try:
                        for seg in split.pre:
                            if isinstance(seg, MediaChunk):
                                embd = enc.encode(seg, n_embd)
                                before = int(inst.n_tokens)
                                # The atomic helper serves causal, non-causal and
                                # M-RoPE media alike and returns the position
                                # authority (paddle: 1,240 cells move n_past 40).
                                new_past = enc.decode_image_atomic(
                                    inst._ctx, seg, embd, before, 0, n_batch
                                )
                                if new_past <= before:
                                    raise VisionInstallError(
                                        f"image decode moved n_past {before} -> {new_past}"
                                    )
                                inst.input_ids[before:new_past] = 0  # media sentinels
                                inst.n_tokens = new_past
                            elif seg:
                                inst.eval(list(seg))
                        return list(split.text2)
                    finally:
                        split.free()

                try:
                    text2 = await run_in_threadpool(_install)
                    stats["install_ms_last"] = round((_time.time() - t0) * 1000.0, 1)
                    prompt_tokens_total = int(inst.n_tokens) + len(text2)
                    answer = await run_in_threadpool(
                        lambda: backend.generate_sync(
                            inst,
                            text2,
                            resolved_max,
                            resolved_temp,
                            stop_texts=list(stops) if stops else None,
                            static_in_prompt=False,
                        )
                    )
                    generated = len(
                        getattr(inst, "_last_completion_tokens", None) or []
                    )
                finally:
                    try:
                        await run_in_threadpool(_scrub)  # never hand on a used context
                    except Exception:  # noqa: BLE001
                        log.exception("private vision: context scrub failed")
        text = _vision_answer(answer or "", mcfg.family, vis.think, fsm=fsm)
        stats["served"] += 1
        return VisionOutcome(
            text=text,
            generated_tokens=generated,
            prompt_tokens=int(prompt_tokens_total),
            image_count=len(images),
            vision_model=mcfg.name,
            handler="private-renderer",
            decode_ms=round((_time.time() - t0) * 1000.0, 1),
        )
    except (DegenerateGenerationError, ImageIntakeError):
        raise
    except VisionInstallError as exc:
        log.warning("private vision install failed (%s) — handler fallback", exc)
        stats["fallbacks"] += 1
        return None
    except Exception:  # noqa: BLE001 — never worse than the handler path
        log.exception("private vision failed — handler fallback")
        stats["fallbacks"] += 1
        return None


async def _run_vision_batched(
    backend,
    mcfg,
    messages: list,
    max_tokens: Optional[int],
    temperature: Optional[float],
    effort: Optional[int],
    stops: list,
    resolved_max: int,
    resolved_temp: float,
):
    """The engine-resident vision path (model.vision_batched). Returns a
    VisionOutcome, or None to fall back to the dedicated pool path (the
    fallback is the CONTRACT: any install-side failure must cost this
    request a slower answer, never an error the pool path would not have
    produced). ImageIntakeError propagates — it is the shared 4xx shape.
    DegenerateGenerationError propagates too: it is a verdict on the
    GENERATION, not the install. The pool would only replay the same loop,
    and under tensor split there is no pool -- the fallback turned a looped
    table transcription into "cannot build a vision context" (2026-10-02).

    v1 scope: the primary model only, one user message (text + images),
    an optional system message. Anything else falls back."""
    import time as _time

    from fastapi.concurrency import run_in_threadpool

    from inference.vision_batched import (
        MediaChunk,
        MtmdEncoderPool,
        VisionInstallError,
        install_multimodal_prefix,
        render_vision_prompt,
        resolve_vision_effort,
    )

    engine = getattr(backend, "_engine", None)
    if engine is None:
        return None
    stats = getattr(backend, "_vision_batched_stats", None)
    if stats is None:
        stats = {
            "served": 0,
            "fallbacks": 0,
            "install_ms_last": 0.0,
            "active": 0,
            # Lease-acquire wait: the direct read on whether
            # vision_batched_encoders is set high enough — sustained
            # tens-of-ms here at load means encode is queueing again.
            "encoder_wait_ms_last": 0.0,
        }
        backend._vision_batched_stats = stats

    enc_pool = getattr(backend, "_vision_batched_encoder_pool", None)
    if enc_pool is None:
        enc_pool = MtmdEncoderPool(
            mmproj_path=str(mcfg.mmproj_path),
            size=int(getattr(mcfg, "vision_batched_encoders", 1) or 1),
            projector_device=getattr(mcfg, "vision_projector_device", None),
            use_gpu=bool(getattr(mcfg, "vision_projector_gpu", True)),
            image_max_tokens=getattr(mcfg, "vision_image_max_tokens", None),
        )
        backend._vision_batched_encoder_pool = enc_pool
    try:
        await enc_pool.ensure(backend._primary_instance._model)
    except Exception:  # noqa: BLE001 — encoder init failure => pool path
        log.exception("batched vision: encoder init failed — pool fallback")
        stats["fallbacks"] += 1
        return None
    marker = enc_pool.marker
    media_open, media_close = _vision_media_wrappers(mcfg.family)
    intake = _vision_intake(
        messages,
        mcfg,
        marker,
        media_open,
        media_close,
        media_first=_vision_media_first(mcfg.family),
    )
    if intake is None:
        return None
    system_text, user_text, images = intake

    from inference.vision_phases import TRACKER as _PHASES
    from inference.vision_phases import RequestPhases

    sem = _vision_batched_semaphore(mcfg)
    # Where this request's time goes (inference/vision_phases.py): every
    # phase below is opened by `begin` and the finally at the bottom closes
    # whichever is open, so a cancelled request never leaves a live count.
    phases = RequestPhases()
    phases.begin("sem_wait")
    try:
        async with sem:
            phases.begin("seat_wait")
            stats["active"] += 1
            instance = None
            t0 = _time.time()
            try:
                # ``effort``: run_vision_completion's VisionEffort (or a bare
                # effort); one resolution serves the prompt and the FSM split.
                vis = resolve_vision_effort(mcfg.family, effort, mcfg)
                prompt_text = render_vision_prompt(
                    mcfg.family,
                    system_text,
                    user_text,
                    marker,
                    len(images),
                    effort=vis,
                    model_cfg=mcfg,
                )
                instance = await _acquire_vision_seat(backend, mcfg)
                # Visible to the seat reaper for the whole install window —
                # without this the reaper reclaims the seat mid-install (19
                # double-checkouts on 2026-08-27; see _seat_reaper_sweep).
                backend._vision_installing.add(id(instance))
                # THE LEASE COVERS tokenize+encode+install, then releases
                # BEFORE generation: the encoder is only needed while media
                # moves, and holding it through a 30-60 s muse figure
                # description would serialize the whole pool behind decode.
                t_lease = _time.time()
                phases.begin("encoder_wait")
                async with enc_pool.lease() as encoder:
                    phases.begin("install")
                    stats["encoder_wait_ms_last"] = round(
                        (_time.time() - t_lease) * 1000.0, 1
                    )
                    split = await run_in_threadpool(
                        encoder.split_prompt,
                        prompt_text,
                        images,
                        instance.n_tokens == 0,
                    )
                    try:
                        n_embd_inp = backend._primary_instance._model.n_embd_inp()
                        await install_multimodal_prefix(
                            engine,
                            encoder,
                            instance,
                            split,
                            n_embd_inp,
                            int(getattr(backend._primary_instance, "n_batch", 512)),
                        )
                        install_ms = (_time.time() - t0) * 1000.0
                        stats["install_ms_last"] = round(install_ms, 1)
                        prompt_tokens_total = instance.n_tokens + len(split.text2)
                        text2 = list(split.text2)
                        image_tokens = sum(
                            seg.n_tokens
                            for seg in getattr(split, "pre", ())  # telemetry only
                            if isinstance(seg, MediaChunk)
                        )
                    finally:
                        split.free()
                phases.begin("decode")
                answer = await backend.generate_async(
                    instance=instance,
                    prompt_tokens=text2,
                    max_tokens=resolved_max,
                    temperature=resolved_temp,
                    stop_texts=list(stops) if stops else None,
                    static_in_prompt=False,
                )
                phases.end()
                text = _vision_answer(answer or "", mcfg.family, vis.think, fsm=True)
                generated = len(
                    getattr(instance, "_last_completion_tokens", None) or []
                )
                stats["served"] += 1
                _PHASES.served()
                log.info(
                    "👁  vision phases: %s | gen %d, max_gen %d, image tokens %d",
                    phases.summary(),
                    generated,
                    resolved_max,
                    image_tokens,
                )
                return VisionOutcome(
                    text=text,
                    generated_tokens=generated,
                    prompt_tokens=int(prompt_tokens_total),
                    image_count=len(images),
                    vision_model=mcfg.name,
                    handler="batched-engine",
                    decode_ms=round((_time.time() - t0) * 1000.0, 1),
                )
            except DegenerateGenerationError:
                raise
            except VisionInstallError as exc:
                log.warning("batched vision install failed (%s) — pool fallback", exc)
                stats["fallbacks"] += 1
                return None
            except Exception:  # noqa: BLE001 — never worse than the pool path
                log.exception("batched vision failed — pool fallback")
                stats["fallbacks"] += 1
                return None
            finally:
                stats["active"] -= 1
                if instance is not None:
                    backend._vision_installing.discard(id(instance))
                    # A partial install leaves media KV on the seq; prepare_seat
                    # through the engine strips it back to the bare vision head
                    # before the seat returns to the pool.
                    try:
                        import asyncio as _aio

                        await _aio.wrap_future(
                            engine.control(
                                lambda: engine.prepare_seat(instance, "vision")
                            )
                        )
                    except Exception:  # noqa: BLE001
                        log.exception("batched vision: seat scrub failed")
                    await backend.release_instance(instance)
    finally:
        phases.end()


@dataclass
class VisionOutcome:
    """Result of one vision completion. Deliberately narrower than
    CompletionOutcome — the fields it omits are ones the vision path cannot
    honestly populate."""

    text: str
    generated_tokens: int = 0
    prompt_tokens: int = 0
    image_count: int = 0
    vision_model: str = ""
    handler: str = ""
    decode_ms: float = 0.0
    # The request's effort and the point it was served at (see
    # CompletionOutcome). None/None when the request asked for no effort.
    requested_effort: Optional[int] = None
    effort_point: Optional[int] = None


async def run_vision_completion(
    messages: list,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    model: Optional[str] = None,
    reasoning: Optional[str] = None,
    effort: Optional[int] = None,
) -> VisionOutcome:
    """Run one image+text completion through the mtmd handler.

    ``effort``: reasoning effort 0-100; None = the serving config's
    default_effort, as on the text path; 0 = no thinking wherever the path can
    switch it off (muse: the content channel forced; a gate family: the gate
    closed) -- see inference.vision_batched.resolve_vision_effort (D1,
    2026-12-04). ``reasoning``: its DEPRECATED alias.

    ``messages`` is the OpenAI shape with content PARTS; image parts may be a
    base64 data URI (``image_url``) or a local path (``image_path``) under a
    configured root — see inference/vision_images.resolve_image_part, which is
    also where the path allowlist is enforced.

    ``model`` routes to a HOT SECONDARY (Phase 2b). Vision is the path where
    that works with almost no surgery, and the reason is structural: unlike
    ``run_completion`` it never touches ``static_tokens_manager`` or
    ``get_cached_tokenizer`` — the mtmd handler builds the prompt from the
    model's OWN chat template. The text path resolves its tokenizer and static
    buffer through the ACTIVE config, so routing text to a secondary would
    tokenize with the primary's tokenizer and prepend the primary's static
    head: silently wrong tokens, no error. De-globalizing that is the Phase 2
    "de-globalize the request path" work and is NOT done here.
    """
    import time as _time
    from pathlib import Path

    from fastapi.concurrency import run_in_threadpool

    from inference.vision_images import (
        ImageIntakeError,
        resolve_image_part,
        to_data_uri,
    )
    from inference.vision_text import clean as vision_clean
    from inference.vision_text import stop_strings as vision_stop_strings

    effort = request_effort(effort, reasoning)  # raises on an invalid value

    # Resolve the SERVING backend first, then read its own config — not the
    # global ActiveConfigView, which is the primary's. Cheap for a resident
    # secondary (a dict lookup); the expensive lazy vision-context build is
    # still below every intake check, so bad input fails before Metal moves.
    backend = await _get_backend(model)
    serving = getattr(backend, "config", None) or config
    mcfg = serving.model
    if not getattr(mcfg, "mmproj_path", None):
        raise RuntimeError(
            f"vision is not configured for {mcfg.name!r}: set model.mmproj_path"
        )

    roots = list(getattr(mcfg, "vision_image_roots", []) or [])
    limit = int(getattr(mcfg, "vision_max_image_bytes", 33_554_432))

    # Normalise every image part to a data URI up front, so intake errors
    # surface as a clean 4xx-shaped failure BEFORE the model is touched.
    prepared: list = []
    image_count = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            prepared.append(msg)
            continue
        parts = []
        for part in content:
            ptype = (part or {}).get("type")
            if ptype in ("image_url", "image_path"):
                data = resolve_image_part(part, roots, limit)  # may raise
                parts.append(
                    {"type": "image_url", "image_url": {"url": to_data_uri(data)}}
                )
                image_count += 1
            else:
                parts.append(part)
        prepared.append({**msg, "content": parts})

    if image_count == 0:
        raise ImageIntakeError(
            "no image parts in the request — use the text endpoint for text-only"
        )

    # The request's effort, resolved ONCE against the SERVING model's config
    # (a hot secondary has its own policy, points and default), and handed to
    # every site: the batched and private prompts, the system block below,
    # the reply's FSM split and the outcome's report. An absent effort is the
    # config's default_effort, as on text (D1, 2026-12-04).
    _vis = None
    try:
        from inference.vision_batched import resolve_vision_effort

        _vis = resolve_vision_effort(mcfg.family, effort, mcfg)
    except Exception:  # noqa: BLE001 — a dial failure must not kill the request
        log.debug("vision effort resolution failed", exc_info=True)
    # What the batched/private paths receive: the resolution, or (failed) the
    # bare effort, which they resolve themselves and fall back on failure.
    _path_effort = _vis if _vis is not None else effort

    def _stamp(outcome: VisionOutcome) -> VisionOutcome:
        from dataclasses import replace as _dc_replace

        return _dc_replace(
            outcome,
            requested_effort=effort,
            effort_point=_vis.point if _vis is not None else None,
        )

    # ── THE REASONING DIAL, VIA THE SYSTEM BLOCK ────────────────────────
    # The mtmd handler builds its prompt from the MODEL'S OWN chat template,
    # so the renderer's generation-prompt gate never runs here and a caller
    # had no way to ask for a depth at all — the vision path served whatever
    # the family's resting default was, silently. Every family that has a
    # dial already declares it as SYSTEM-BLOCK text (harmony's
    # `Reasoning strength: low`, qwen38's effort sentence via
    # reasoning_prefix), and the template does accept a system message, so
    # the resolved point's line is delivered the way the family spells it.
    #
    # Segments [0] and [-1] are the ROLE WRAPPER, which the template will
    # supply itself; everything between is the system body. Slicing that way
    # rather than filtering on is_framing is deliberate — qwen38's effort
    # sentence is marked framing (it comes from reasoning_prefix), so a
    # content-only filter drops exactly the directive being requested.
    #
    # A family with no dial renders an empty body and is left alone, and so
    # does a no-thinking request with nothing to say (VisionEffort.renders_head:
    # muse at 0, whose template closes the channel itself; gemma's blank 0).
    if _vis is not None and _vis.renders_head:
        _resolved = _vis.resolved
        try:
            _r = _get_format_renderer(mcfg.family)
            # RENDER THE SYSTEM BLOCK THE WAY THE TEXT PATH DOES — persona and
            # tools included (preprocessing/builder.py). A stripped-down block
            # is not a smaller version of the same prompt, it is a DIFFERENT
            # prompt: measured 2026-08-23, qwen3.8 given only
            # "Reasoning effort is set to low…" plus a bare identity emitted a
            # stop token as its FIRST token (finish_reason='stop', raw_len=0)
            # on every budget from 300 to 4096, while the same model at high —
            # and the same model on the text path, where the persona is
            # present — answered normally.
            _persona_text = ""
            _pf = getattr(serving.prompt, "persona_file", "") or ""
            if _pf:
                _pp = Path(_pf).expanduser().resolve()
                if _pp.is_file():
                    _persona_text = _pp.read_text(encoding="utf-8")
            _tools_text = ""
            _tf = getattr(serving.prompt, "tools_file", "") or ""
            if _tf:
                _tp = Path(_tf).expanduser().resolve()
                if _tp.is_file():
                    _tools_text = _tp.read_text(encoding="utf-8")
            _segs = _r.render_system_segments(
                persona=_persona_text, effort=_resolved, tools=_tools_text
            )
            if len(_segs) > 2:
                _body = "".join(t for t, _fr in _segs[1:-1]).strip()
                if _body and not any(m.get("role") == "system" for m in prepared):
                    prepared = [{"role": "system", "content": _body}] + prepared
                    log.info(
                        "👁  vision %s -> system block (%d chars)",
                        _vis.describe(),
                        len(_body),
                    )
        except Exception:  # noqa: BLE001 — a dial failure must not kill the request
            log.debug("vision effort injection failed", exc_info=True)

    if not hasattr(backend, "acquire_vision_instance"):
        raise RuntimeError("the active backend does not support vision")

    # Budget defaults follow the SERVING model too — resolve_* read the active
    # config, which is the wrong model's generation block for a secondary.
    if max_tokens is None and serving is not config:
        resolved_max = int(serving.generation.max_tokens_default)
    else:
        resolved_max = resolve_max_tokens(max_tokens)
    if temperature is None and serving is not config:
        resolved_temp = float(serving.generation.temperature_default)
    else:
        resolved_temp = resolve_temperature(temperature)

    # SEAL THE TURN WITH THE FAMILY'S OWN TERMINATOR. The mtmd handler builds
    # its prompt from the model's chat template and never consults the FSM, so
    # without this a family that reopens the assistant role between messages
    # simply re-answers — measured on muse, which emitted
    # `<|start|>assistant to=user<|message|>` mid-answer and started again.
    # Honouring the terminator the model itself emits is what the text path
    # has always done; it is not a cap and costs nothing when the model stops
    # correctly on its own.
    stops = vision_stop_strings(mcfg.family)

    # ── BATCHED VISION (model.vision_batched) ───────────────────────────
    # The engine-resident path: encode once, decode as an ordinary stream
    # in the shared batched context. Primary model only (the engine is the
    # primary's); every failure inside falls back to the pool path below,
    # so a broken install costs latency, never a new error shape.
    if bool(getattr(mcfg, "vision_batched", False)) and not model:
        outcome = await _run_vision_batched(
            backend,
            mcfg,
            messages,
            max_tokens,
            temperature,
            _path_effort,
            stops,
            resolved_max,
            resolved_temp,
        )
        if outcome is not None:
            return _stamp(outcome)

    # ── THE RENDERER-DRIVEN PRIVATE PATH (model.vision_path) ──────────────
    # The batched path's prompt, install and generation on a private vision
    # context; the mtmd handler path below is its fallback. A hot secondary
    # too (2026-12-11): its backend has its own config and vision contexts.
    # Until then a secondary went straight to the handler path, which on
    # ouro_llama raises -- the OCR backup loop's secondary among them. Only
    # the FSM split reads the active config, so a secondary skips it.
    is_primary = (not model) or backend is await _get_backend(None)
    if str(getattr(mcfg, "vision_path", "auto") or "auto") != "handler":
        outcome = await _run_vision_private(
            backend,
            mcfg,
            messages,
            _path_effort,
            stops,
            resolved_max,
            resolved_temp,
            fsm=is_primary,
        )
        if outcome is not None:
            return _stamp(outcome)

    # TWO DIFFERENT GUARDS, doing two different jobs — the comment here used
    # to say this "serializes with text generation", which is wrong and was
    # worth catching: generation_guard is a COUNTING guard. It holds off drains,
    # JIT scaling and swap teardown while GPU work is live, and deliberately
    # lets generations run CONCURRENTLY. It never excluded anything from this
    # call. The exclusion that matters — one owner per vision context, so
    # concurrent requests cannot race on the handler's token ledger — comes
    # from the checkout below.
    from inference.llama_compat import is_ouro

    if is_ouro():
        # The handler path is the fork's Python chat handler; ouro has the
        # renderer-driven private path (above) and batched vision only.
        raise RuntimeError(
            "vision: the private path did not serve this request and the handler "
            "path is fork-only (llama_backend 'ouro'); see the log for why"
        )
    t0 = _time.time()
    async with backend.acquire_vision_instance() as inst:
        # Read while we still OWN the instance. Once the checkout closes the
        # context belongs to the next request, and reaching back into it for
        # telemetry is how a harmless-looking read becomes a race later.
        handler = type(getattr(inst, "chat_handler", None)).__name__
        async with backend.generation_guard():
            result = await run_in_threadpool(
                lambda: inst.create_chat_completion(
                    messages=prepared,
                    max_tokens=resolved_max,
                    temperature=resolved_temp,
                    **({"stop": stops} if stops else {}),
                )
            )
    decode_ms = (_time.time() - t0) * 1000.0

    choice = (result.get("choices") or [{}])[0]
    msg_out = choice.get("message") or {}
    # Then repair what still arrives: a stop string fires on an exact match,
    # and a family with two closers has more than one way to leak.
    text = _vision_answer(
        msg_out.get("content") or "",
        mcfg.family,
        bool(_vis is not None and _vis.think),
        fsm=is_primary,
    )
    usage = result.get("usage") or {}
    generated = int(usage.get("completion_tokens") or 0)

    # A zero-token vision response is a BUDGET symptom on some models, not a
    # broken model: qwen3.6-35b-a3 returns nothing at max_tokens 1400 and
    # answers fine at 300 (measured 2026-08-12, dev/VL_BAKEOFF_2026-08-11.md).
    # Say so, because "" with no explanation sent the last diagnosis of this
    # exact symptom down a two-day wrong path.
    if generated == 0 and not text:
        log.warning(
            "vision returned ZERO tokens at max_tokens=%d — some models fail at "
            "large budgets and answer fine at smaller ones; try lowering it "
            "before suspecting the model or the projector",
            resolved_max,
        )

    return _stamp(
        VisionOutcome(
            text=text,
            generated_tokens=generated,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            image_count=image_count,
            vision_model=mcfg.name,
            handler=handler,
            decode_ms=round(decode_ms, 1),
        )
    )
