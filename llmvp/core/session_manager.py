"""Session Manager — memoryful inference sessions.

Each session pins a batched seat for its lifetime. Two turn-state
mechanisms exist: the resident cache (cache_strategy batched, when the
backend grants it — the session appends to a live resident sequence, no
re-prefill) and full replay (otherwise — the token history is re-prefilled
on the pristine static head each turn).

THE TEMPLATE'S HISTORY (2026-12-14, ~/tmp/test_audit/apply/
s-rollback_design.md §4.1, §4.4-4.5). A model whose format family's chat
template writes an earlier answer without its reasoning
(core.config.drops_prior_reasoning) ends EVERY turn, thinking off included,
with the session holding that form: the turn's prompt up to its boundary
(``answer_boundary``: in practice the end of the assistant header), then the
replay R (``answer_replay``: the family's form of the answer the FSM
extracted). The seat goes back to the boundary (a resident seat by the exact
tail cut, a replay seat by restoring the spare sequence the engine copied it
to inside the turn: SeqSlot.rollback_to), and the next turn prefills R ahead
of its own tokens. Only the answer is decoded twice; the reasoning leaves
the context. Every other model keeps each turn as it was decoded.

That is the default, thinking-off turns included, because the empty
reasoning form left in history is not harmless on every model: gemma-4-12b
on the 3060 (2026-12-15, the scripted 24-turn session; records ~/tmp/r4/nr
there), its turns that held no reasoning kept as decoded, wrote 22.5k, 13.7k
(ended at turn 22 on an error) and 24.5k tokens at effort 100 and ended at
turns 11 and 19 on errors at effort 0; with every turn put back, five
sessions of five finished all 24 turns at 5.0k-7.1k tokens. The rig's 3090s
showed the same before the put-back existed: 5 of 6 sessions ended on the
repetition abort, 0 of 6 after it.

A MODEL CONFIG MAY KEEP ITS UNREASONED TURNS AS DECODED (operator,
2026-12-15): ``model.unreasoned_turns: as_decoded``, read only through
core.config.keeps_unreasoned_turns and set only with the session-history
gate's unreasoned arm's record beside it. Then a turn in which the FSM found
no reasoning is committed as decoded (``_commit_as_decoded``), its empty
reasoning form included, and a turn that reasoned is still put back. Why: a
thinking-off turn's empty reasoning form sits at the START of its tail (Qwen
3.5's prefilled ``<think>\\n\\n</think>\\n\\n``, inkling's empty reasoning
message), so the tail shares nothing with R and the put-back decodes the
whole answer a second time. On the Mac, inkling-2-mini-26b at effort 0
re-read 61,449 tokens of its own answers (1,014 s of a 4,185 s 24-turn
session) to drop 838; its prefill there falls from 427 tok/s at 2.5k deep to
33-58 tok/s past 50k. (On CUDA the same re-read costs seconds: the 3060,
21.5k tokens in 12 s.) A turn reasoned when the format's FSM, reading the
finished turn, found reasoning text in it (core/inference.py
``Extraction.reasoning``, handed out of ``_hand_thinking_to_tracker``): not
the turn's effort or gate (a turn whose gate was closed and reasoned anyway
is put back), never the reasoningTokens telemetry (0 there means unknown).
Every turn takes its checkpoint either way, since only the finished turn
says whether it reasoned. Such a session may mix the two: a kept turn leaves
the seat holding exactly the session (its checkpoint dropped, nothing to
replay), so the next turn appends its own tokens, on either profile; rewound
on a replay seat, it is replayed from the head, as a turn of a model that
keeps its turns is (no checkpoint lies behind it).

Sessions have a TTL. Expiry behavior:
- If an active subscription listener exists: push a SessionEvent.
- If no listener: silently release the instance.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, AsyncGenerator, Optional

from starlette.concurrency import run_in_threadpool

from core.config import drops_prior_reasoning, keeps_unreasoned_turns
from core.errors import SessionGone
from core.interaction_logger import log_interaction
from inference.tokenizer import get_cached_tokenizer, tokenize_segments
from inference.repetition import DegenerateGenerationError
from formats.effort import effective_spec, parse_effort
from formats.registry import get_renderer as _get_format_renderer

if TYPE_CHECKING:
    from core.inference import Extraction

log = logging.getLogger("llm-mvp")

# Resident windowing reserves at most this much generation headroom when deciding
# whether a deep session must slide its window — NOT the full requested max_tokens.
# Session turns (esp. thinking models) often pass max_tokens ≈ n_ctx for headroom;
# reserving all of it would fire windowing every turn and gut the session memory.
# The backend caps the ACTUAL generation to the remaining context regardless, so
# this is just the minimum free headroom we keep before dropping the oldest turns.
#
# The reserve is additionally capped at n_ctx // 4 at the decision site: a flat
# 16384 against a 32k context is HALF the window, and it evicts on speculation.
# Measured (muse-glimmer structural session, 2026-08-15): windowing fired at
# pos 18.9k of 32.8k — 13.8k genuinely free, largest real generation in the
# session 3.5k — and the drop evicted the earlier files of a session walk, so
# every later file generated blind ("0 sibling(s) binding"). At n_ctx ≥ 64k
# the quarter-cap is ≥ 16384 and nothing changes.
_WINDOW_GEN_RESERVE = 16384


def _turn_effort_point(backend: Any, effort: Optional[int]) -> Optional[int]:
    """The served point (``at``, or the native value inside a range) of a
    session turn's effort, resolved against the backend's own model config.
    Telemetry: never raises; None when unresolvable."""
    try:
        from formats.effort import resolve_effort

        mcfg = backend.config.model
        return resolve_effort(
            _get_format_renderer(mcfg.family).s, effort, model_cfg=mcfg
        ).at
    except Exception:  # noqa: BLE001
        return None


def _common_prefix(a: list, b: list) -> int:
    """How many leading tokens ``a`` and ``b`` share."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def answer_boundary(renderer: Any, tokenizer: Any) -> int:
    """How many tokens of a turn's generation prompt the template's form of
    the turn keeps (L, design s-rollback §4.1): the longest token prefix
    that the history form's header (``prior_answer_segments`` up to its
    content: the assistant frame and the family's empty form) shares with
    EVERY generation prompt ``renderer`` renders, one per effort point of its
    model (and the ends of its range). In practice the assistant header. The
    same at every effort on purpose: a turn put back to its boundary and sent
    again at another effort appends from there.

    ``renderer`` is bound to the serving model's config (``for_config``), so
    its points are that model's (``model.effort_points`` included) and its
    policy decides which generation prompts it can render."""
    segments = renderer.prior_answer_segments("")
    content_at = next(i for i, (_, framing) in enumerate(segments) if not framing)
    header = tokenize_segments(tokenizer, segments[:content_at])
    spec = effective_spec(renderer.s, renderer.bound_config)
    efforts = {p.at for p in spec.points}
    if spec.range is not None:
        efforts |= {spec.range.lo, spec.range.hi}
    return min(
        _common_prefix(
            header,
            tokenize_segments(
                tokenizer, renderer.render_generation_prompt_segments(effort)
            ),
        )
        for effort in sorted(efforts)
    )


def answer_replay(renderer: Any, tokenizer: Any, content: str, boundary: int) -> list:
    """The replay R of an answer (design s-rollback §4.1): its history form
    (``prior_answer_segments``: the header, the content as plain text, the
    part of the closer the model writes before its stop token), from the
    boundary on. Tokenized segment by segment, as every turn is, so the
    session's history is the tokenization of the conversation's history
    form."""
    return tokenize_segments(tokenizer, renderer.prior_answer_segments(content))[
        boundary:
    ]


@dataclass
class TurnMark:
    """What it takes to take one session turn back (rewind_turn)."""

    turn_id: int
    pre_turn_pos: int  # KV length before the turn — the rollback boundary
    history_len: int  # len(token_history) before the turn (replay sessions)
    turn_count: int  # turn_count before the turn
    committed: bool = False
    rewound: bool = False


@dataclass
class SessionState:
    """Internal state for an active memoryful session."""

    instance: Any  # the pinned seat
    last_assistant_text: str = ""  # Captured generation for next turn prefix
    ttl: int = 300
    listener: Optional[asyncio.Queue] = None  # For expiry event push
    created_at: float = field(default_factory=time.monotonic)
    last_turn_at: float = field(default_factory=time.monotonic)
    turn_count: int = 0
    # Turns currently generating. `last_turn_at` only advances when a turn
    # COMPLETES, so a turn that runs longer than the TTL leaves the idle clock
    # frozen at its start and the TTL monitor reaps the session out from under
    # its own live generation. Observed 2026-08-09 on hy3: a 1056s symbol
    # rewrite was expired at 600s with `turns=0` while still decoding; the
    # generation then finished into a dead session and the four queued symbols
    # after it all returned "Session not found" — a 5-symbol patch silently
    # became a 1-symbol patch. The orphan reaper below already refuses to
    # reclaim while GPU work is in flight; this is the same rule, per session.
    in_flight: int = 0
    # Full replay (the resident cache inactive): the exact dynamic
    # token sequence of every completed turn (turn segments + generated
    # tokens), re-prefilled on top of the pristine static snapshot each
    # turn instead of save/load state surgery. A degenerate turn simply
    # never enters the history.
    token_history: list = field(default_factory=list)
    # Full-replay APPEND FAST PATH (2026-08-18). The replay stream is
    # append-only — turn N+1 is exactly turn N plus new tokens — so a session
    # whose KV still matches token_history can CONTINUE forward instead of
    # restoring the static snapshot and re-feeding everything. Measured on
    # qwen3.8 (memory_can_shift=False), 2026-08-18:
    # depth 8 → 6.3x fewer tokens fed, depth 24 → 17.4x (3.8x prefill wall),
    # needle recalled at both depths in both paths. `memory_can_shift` gates
    # REMOVAL and SHIFTING (seq_rm/seq_cp/windowing); continuing forward needs
    # neither, and the recurrent state after [0,N) is exactly what extends.
    # kv_dirty means the live KV may no longer match token_history — a
    # degenerate or abandoned turn left its span resident while the history
    # never took it. The AUTHORITY is the verified invariant (backend
    # session_kv_prefix); the flag is the reason. Repair is a
    # restore-and-replay. A bare
    # n_tokens rewind is never a repair: on a hybrid
    # it leaves the recurrent state past the rewind and dies at the next decode.
    kv_dirty: bool = False
    # Semi-permanent snapshot linkage. snapshot_key: this session TOOK a
    # snapshot (its live cells are shared with the pinned seq until the
    # session ends). snapshot_forked: this session STARTED from one. Either
    # way windowing is forbidden — memory_seq_add would shift shared cells
    # and corrupt the snapshot (see SessionSnapshotOverflow).
    snapshot_key: Optional[str] = None
    snapshot_forked: bool = False
    # Whether the LAST turn's generation prompt prefilled the think opener
    # (renderer.prefills_think_opener at that turn's effort). The FSM needs
    # it to tell an unterminated think from an answer: the opener is in the
    # prompt, so the output stream can only show a closer — and a turn cut
    # off mid-thought shows none.
    last_prefilled_think: Optional[bool] = None
    # Whether the LAST turn's resolved effort point opened thinking (the
    # effort line's `think`, formats/effort.py). None = no turn rendered yet.
    last_think: Optional[bool] = None
    # The LAST completed turn as the FSM read it when it handed the turn's
    # reasoning to the tracker (session_turn): its content, so a non-streamed
    # turn need not run the FSM over the same text again, and its reasoning,
    # whose presence decides, on a config that keeps unreasoned turns, whether
    # the turn was put back (module doc). None: no turn read yet, or the
    # hand-off failed.
    last_extraction: Optional[Extraction] = None
    # Monotonic turn ids (every session_turn call, committed or not) and the
    # LAST turn's mark. A caller rewinds by id, so a blind "take back the last
    # turn" after a server-side drop can never erase the good turn before it.
    turn_seq: int = 0
    last_turn: Optional[TurnMark] = None
    # A resident session of a model that drops earlier reasoning (module
    # doc): the seat position its replay record (token_history) continues
    # from. A turn put back to its template's form leaves the seat at
    # replay_at and the rest of its replay R in the record, which the next
    # turn prefills ahead of its own (and a snapshot flushes before it pins).
    # Pending while kv_dirty, even with the record empty: the seat must be
    # cut back to replay_at first. None = the record continues from the
    # seat's head (a cold snapshot fork, a seat whose cells a rebuild
    # dropped).
    replay_at: Optional[int] = None
    # What the LAST committed turn did to the session's history (module doc;
    # telemetry): tokens of the turn that left it (its reasoning and the
    # framing the template does not keep) and tokens of its replay R that the
    # next turn prefills. Both 0 for a turn kept whole.
    history_tokens_dropped: int = 0
    history_replay_tokens: int = 0
    # The effort point whose system head the seat held when the LAST turn's
    # stream started (backend.reasoning_head_point; telemetry, the session
    # completion's headEffortPoint, 2026-12-15): with the head swap, the
    # turn's own point unless the turn kept its head (HeadKept). None when the
    # backend cannot say.
    last_head_point: Optional[int] = None


class SessionSnapshotOverflow(RuntimeError):
    """A snapshot-linked session outgrew the context window.

    Windowing is the normal deep-session escape hatch, but it position-
    shifts KV cells the session SHARES with a pinned snapshot seq —
    corrupting the snapshot. Snapshot-linked sessions are sized to fit
    (paper + passes ≪ n_ctx); overflow means the request is wrong, and
    the caller's correct move is a smaller ask or a fresh fork, never
    silent context loss.
    """


def _global_temperature_floor(requested: float, gen_cfg: Any) -> float:
    """Apply the per-model global temperature floor (any request kind).

    A refusal to sample below ``generation.temperature_floor``: requests
    under the floor are raised to it. Distinct from the session-depth
    floor below, which applies on top for deep turns.
    """
    floor = gen_cfg.temperature_floor
    if floor and requested < floor:
        return float(floor)
    return requested


def _effective_session_temperature(
    requested: float, turn_count: int, gen_cfg: Any
) -> float:
    """Apply the session temperature floor for deep turns.

    Deep multi-turn sessions are repetition attractors — low requested
    temperatures compound across accumulated KV until the sampler locks
    into a token cycle (live-observed at turn 5-6 even on models not
    otherwise predisposed; sparse MoEs hit it earliest). When the config
    declares ``session_temp_floor``, turns at depth >=
    ``session_temp_floor_after_turn`` sample at no less than the floor.
    Shallow turns and plain completions keep the requested temperature
    untouched.
    """
    floor = gen_cfg.session_temp_floor
    if not floor:
        return requested
    if turn_count >= gen_cfg.session_temp_floor_after_turn and requested < floor:
        return float(floor)
    return requested


def _retry_recipe(gen_cfg: Any) -> tuple:
    """(temperature, sampler overrides) of the degeneration retry
    (session_turn_complete): the vendor's own fix for the Qwen3
    endless-repetition failure (temperature 1.0 + presence 1.5), with the
    penalties' lookback window widened so presence sees a paragraph-scale
    cycle. The values are ``gen_cfg``'s degen_retry_* settings; the overrides
    are in SamplingParams' names."""
    return float(gen_cfg.degen_retry_temperature), {
        "presence_penalty": float(gen_cfg.degen_retry_presence_penalty),
        "penalty_last_n": int(gen_cfg.degen_retry_penalty_last_n),
    }


@dataclass
class SessionInfo:
    """Returned when a session is created."""

    session_id: str
    ttl_seconds: int


@dataclass
class SessionEvent:
    """Push notification for session lifecycle events."""

    session_id: str
    event_type: str  # "expired" | "closed" | "error"
    message: str


def _generate_session_id() -> str:
    return uuid.uuid4().hex[:16]


def _hand_thinking_to_tracker(
    raw: str, prefilled_think, prefilled_header: str
) -> Optional[Extraction]:
    """Give a finished turn's reasoning to the generation tracker (advisory:
    never a turn's failure). ``_extract`` reads the turn with the format's FSM
    and promotes its reasoning to the tracker's last-thinking field. Returns
    what it read: the content ("" for an empty turn) and the reasoning ("" when
    the FSM found none: on a config that keeps unreasoned turns, the turn is
    then kept as decoded, module doc). None if the hand-off failed
    (the FSM's failure included: its raw-text fallback is not content, and a
    turn put back to its template's form must not take it for content).

    ``prefilled_header``: the answer header THIS turn's generation prompt
    ended with (renderer.prefilled_content_header at the turn's effort:
    inkling's thinking-off form), put back in front of the stream, which
    starts inside the answer. The FSM's own restore of it reads the DEFAULT
    effort's prompt (core/inference.py _with_prefilled_header), so until
    2026-12-14 an inkling turn at effort 0 on a config whose default thinks
    returned an empty answer."""
    from core.inference import Extraction, _extract

    if not raw:
        return Extraction("", "")
    if prefilled_header and not raw.startswith(prefilled_header):
        raw = prefilled_header + raw
    try:
        return _extract(raw, prefilled_think=prefilled_think, raise_on_failure=True)
    except Exception:  # noqa: BLE001
        log.debug("thinking hand-off to the tracker failed", exc_info=True)
        return None


class SessionManager:
    """Manages memoryful inference sessions: each pins a batched seat for its
    life, and its turns append to the seat's resident sequence or replay
    its token history (see the module docstring)."""

    def __init__(self, backend: Any):
        self._backend = backend
        # Context auto-refresh straggler hook: the backend force-expires
        # sessions that outlive the refresh drain window through the normal
        # expiry path (listener event + end_session), not by yanking seats.
        setattr(backend, "_session_expirer", self.expire_all_sessions)
        self._sessions: dict[str, SessionState] = {}
        self._expiry_tasks: dict[str, asyncio.Task] = {}
        # Crash-proof backstop for the per-session TTL monitors (see _orphan_reaper).
        # Lazily started on the first session; reclaims a pinned instance even if a
        # monitor task dies, so a standard client kill (pkill) cannot leak it.
        self._orphan_reaper_task: Optional[asyncio.Task] = None
        # The orphan reaper's sweep interval (tests shrink it).
        self._orphan_sweep_s = 60.0
        # answer_boundary of this manager's model, computed at its first turn
        # that needs it (the backend's config does not change under it: a
        # model swap builds a new manager).
        self._answer_boundary: Optional[int] = None
        # Turns of a model that drops earlier reasoning whose seat could not
        # be put back to the template's form (the next turn replays), and
        # turns committed as decoded because the FSM gave no content.
        self.h_history_rollback_failures = 0
        self.h_history_raw_commits = 0
        # ... reported in the backend's health (get_health_status)
        setattr(backend, "_session_counters", self.history_counters)

    def history_counters(self) -> dict:
        """The turn-history counters, as the backend's health reports them."""
        return {
            "history_rollback_failures": self.h_history_rollback_failures,
            "history_raw_commits": self.h_history_raw_commits,
        }

    def _turn_renderer(self) -> Any:
        """The format renderer for this manager's turns, its effort
        resolutions BOUND to the backend's own model config.

        Phase 2a bound the session layer to its backend; the renderer still
        resolved against the ACTIVE config until 2026-12-04
        (dev/effort_line/EXPLAINED.md D14). Correct only while the primary
        serves every turn: a co-resident text model would get its own head
        but the primary's gate and think-hold. Every resolution of a turn
        (the gate, ``last_think``, ``last_prefilled_think``, the think-hold,
        the flow fork's suffix) goes through this one renderer."""
        mcfg = self._backend.config.model
        return _get_format_renderer(mcfg.family).for_config(mcfg)

    def _generation_guard(self):
        """The backend's GPU-work guard, or a no-op for backends/fakes
        that don't implement it (e.g. test doubles).

        Session seq operations and turns are GPU work: a context refresh or
        a latch heal drains on the guard before it rebuilds the context.
        """
        guard = getattr(self._backend, "generation_guard", None)
        if guard is None:
            return contextlib.nullcontext()
        return guard()

    @contextlib.asynccontextmanager
    async def _turn_in_flight(self, session: "SessionState"):
        """Mark a session as actively generating for the duration of a turn.

        A LIVE GENERATION IS NOT IDLENESS. Without this the TTL monitor
        measures idleness from `last_turn_at`, which only advances on turn
        COMPLETION — so the first turn of a session is "idle" for its entire
        duration and any turn longer than the TTL destroys its own session
        mid-decode (see SessionState.in_flight for the incident).

        Stamping `last_turn_at` on exit is what makes the window honest: the
        idle clock starts when the turn ENDS, including when it ends by
        raising, so a failed turn cannot leave a session immortal either.
        """
        session.in_flight += 1
        try:
            yield
        finally:
            session.in_flight -= 1
            session.last_turn_at = time.monotonic()

    async def start_session(
        self,
        ttl_seconds: int = 300,
        flow_key: Optional[str] = None,
        static_prefix: Optional[str] = None,
        from_snapshot: Optional[str] = None,
        persona: Optional[str] = None,
    ) -> SessionInfo:
        """Acquire a seat, pin it, return session info.

        ``flow_key`` + ``static_prefix`` are accepted and not used: every
        session prefills its own preamble (the session flow-fork went with
        pool mode on 2026-12-11).

        ``from_snapshot`` forks the new session from a pinned snapshot (see
        session_snapshot): hot = seq_cp (~zero prefill), cold/replay = re-
        prefill from the registry's token list. turn_count is seeded from the
        snapshot so the first turn renders the turn transition — the captured
        KV holds a CLOSED prior turn. Unknown key raises KeyError before any
        state is touched.

        ``persona`` forks that persona's pinned head onto the seat
        (session-scoped — the whole session speaks as that persona). None →
        the default persona.
        """
        snap_entry = None
        if from_snapshot:
            registry = getattr(self._backend, "_snap_registry", {})
            snap_entry = registry[from_snapshot]  # KeyError = unknown snapshot

        instance = await self._backend.acquire_instance(persona=persona)
        if hasattr(instance, "pinned"):
            # Batched seat: mark it session-pinned so the engine's
            # KV-pressure ladder never evicts a live session's seq.
            instance.pinned = True
        session_id = _generate_session_id()

        # Resident-live sessions keep their seq live across turns
        # (acquire_instance already forked the pristine static onto it);
        # full-replay sessions restore the pristine static and re-prefill
        # history per turn.
        resident = bool(getattr(self._backend, "_resident_active", False))

        session = SessionState(
            instance=instance,
            ttl=ttl_seconds,
            created_at=time.monotonic(),
            last_turn_at=time.monotonic(),
        )

        if snap_entry is not None:
            # THE SEAT MUST SURVIVE A FAILED FORK. Everything from here to
            # registration can raise (the fork's persona guard). The instance
            # was acquired above and, on a batched
            # seat, already marked `pinned` — so an escaping exception left it
            # leased with no session to release it, and the seat reaper skips
            # pinned seats by design. That is one seat of 128 gone
            # permanently, per call.
            mode = "resident" if resident else "replay"
            try:
                session.snapshot_forked = True
                session.turn_count = int(snap_entry.get("turn_count") or 0)
                if resident:
                    # Hot fork (~zero prefill); a cold miss (after a refresh)
                    # replays with the first turn (below).
                    async with self._generation_guard():
                        got = await run_in_threadpool(
                            self._backend.fork_snapshot_seq, instance, from_snapshot
                        )
                        if got is None:
                            # COLD ON A BATCHED SEAT (2026-12-11). The pool's
                            # rebuild evaluates on the instance, which a seat
                            # cannot, so it raised here -- and every context
                            # refresh demotes every pin to cold. The seat
                            # holds its static head only: seed the history
                            # and let the first turn prefill it with its own
                            # prompt (session_turn), a stream like any other.
                            session.token_history = list(snap_entry["dyn_tokens"])
                            session.kv_dirty = True
                            mode = "replay (cold, batched)"
                else:
                    # Replay fallback (recurrent models / resident off): seed
                    # the history; turn 1 re-prefills it on the static base.
                    # The KV holds only the static here — it does NOT match the
                    # seeded history, and before the invariant check the append
                    # path took "non-empty history + non-empty KV" for a match
                    # and silently never prefilled the snapshot.
                    session.token_history = list(snap_entry["dyn_tokens"])
                    session.kv_dirty = True
            except BaseException:
                # Unpin FIRST: release_instance on a still-pinned seat is a
                # no-op in the batched backend, which would re-leak it.
                if hasattr(instance, "pinned"):
                    instance.pinned = False
                with contextlib.suppress(Exception):
                    await self._backend.release_instance(instance)
                log.error(
                    "🌱 Session %s fork from snapshot %r FAILED — seat released "
                    "(a leaked seat is permanent; the reaper skips pinned seats)",
                    session_id,
                    from_snapshot,
                )
                raise
            log.info(
                "🌱 Session %s forked from snapshot %r (turn_count=%d, mode=%s)",
                session_id,
                from_snapshot,
                session.turn_count,
                mode,
            )

        self._sessions[session_id] = session

        # Start TTL expiry timer + ensure the crash-proof orphan reaper is running.
        self._expiry_tasks[session_id] = asyncio.create_task(
            self._ttl_monitor(session_id, ttl_seconds)
        )
        self._ensure_orphan_reaper()

        log.info(
            "📌 Session %s started (ttl=%ds, pinned instance)",
            session_id,
            ttl_seconds,
        )

        return SessionInfo(
            session_id=session_id,
            ttl_seconds=ttl_seconds,
        )

    async def session_turn(
        self,
        session_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        grammar: str | None = None,
        raw: bool = False,
        sampling_overrides: dict | None = None,
        effort: int | None = None,
        asked_by: Any = None,
        lean: float | None = None,
    ) -> AsyncGenerator[str, None]:
        """Execute a turn within a memoryful session (streaming).

        ``effort`` (0-100) is THIS turn's think gate, and triggers the
        reasoning HEAD-SWAP for a non-flow session
        (backend.reasoning_head_swap): at turn 0 the head its resolved
        point renders is forked onto the live seq; later turns SPLICE the head
        span. No-op unless enabled + a line other than the installed one.
        None = the config's default_effort, for the gate AND the head: at turn
        0 acquire's fork already holds the default head; later turns splice
        back to it (2026-12-04; it used to mean "no head swap", which left a
        sticky head under a default gate). On a gated family a non-thinking
        point keeps the current head and the gate closes the turn (until
        2026-12-04 gate families never swapped heads in a session at all).

        ``lean`` is THIS turn's routing lean (core/routing_lean.py; None = the
        config's). A session may span leans: the head and the earlier turns
        keep the cells they have, written at theirs.

        1. Establish the turn's KV base: resident keeps seq 0 live;
           full replay restores the pristine static and re-prefills the
           token history.
        2. Build continuation tokens: [close previous assistant turn] +
           [new user turn] + [generation prompt].
        3. Generate with reset=False (KV cache preserved).
        4. Persist the turn: resident leaves KV live; full replay extends
           token_history.
        5. Yield tokens as they're generated.

        IMPORTANT: The established KV base already contains the
        previous turn's generation.  We must NOT re-inject it as a
        message — that would duplicate it in the context.  Instead,
        for continuation turns (turn_count > 0), we only emit the
        transition tokens that close the previous assistant turn and
        open the new user turn.

        All delimiter/thinking extraction is handled by the FSM labeller
        in session_turn_complete(), which collects the full raw output
        and runs FSM-based phase labeling on the complete text.
        This streaming generator always yields raw chunks — no
        inline delimiter detection.
        """
        effort = parse_effort(effort)  # raises on an invalid value
        session = self._sessions.get(session_id)
        if session is None:
            log.error(
                "❌ Session %s not found (active sessions: %s)",
                session_id,
                list(self._sessions.keys()),
            )
            raise SessionGone(f"Session {session_id} not found")

        instance = session.instance

        # The entire turn — KV-base restore, generation, commit — is one
        # continuous span of GPU work. Hold ONE generation guard around all
        # of it (the backend's generate wrapper re-enters the guard; nested
        # entries are counter-only) so a context refresh can neither
        # interleave with the turn nor start mid-turn.
        #
        # _turn_in_flight rides the same span so the TTL monitor cannot reap
        # this session while the turn it is waiting on is still decoding.
        async with self._generation_guard(), self._turn_in_flight(session):
            # Bound to the backend this manager serves, not the global —
            # correct by construction across model swaps (Phase 2a).
            config = self._backend.config
            # THE TEMPLATE RULES (module doc): a model whose family's template
            # drops an earlier turn's reasoning ends this turn with its
            # template's form of it (_put_back), unless its config keeps a
            # turn with no reasoning as decoded and this one has none
            # (_commit_as_decoded); every such turn takes its checkpoint,
            # since only the finished turn says which. Every other model keeps
            # the turn as decoded, on exactly the path below that it always
            # took.
            drops = drops_prior_reasoning(config.model)
            keep_unreasoned = drops and keeps_unreasoned_turns(config.model)
            # Two session strategies.
            # Resident-live takes precedence: seq 0 already holds static + every
            # prior turn (left live from last turn) — NO restore, NO re-prefill.
            # We only capture the live position so a degenerate turn can be
            # purged back to it. Otherwise full replay: restore the PRISTINE
            # static snapshot — the one whole-state op recurrent/hybrid
            # architectures support — and re-prefill the accumulated token
            # history below.
            resident = bool(getattr(self._backend, "_resident_active", False))
            pre_turn_pos = 0
            append_ok = False
            # A context rebuild dropped the seat's cells (its cells_lost
            # mark): the head comes back and what the seat held becomes the
            # replay record below.
            await self._take_back_lost_cells(session_id, session, instance, resident)
            # A cold snapshot fork on a batched seat (start_session), or a seat
            # whose cells a rebuild dropped, left a history the seat does not
            # hold: this turn prefills it ahead of its own tokens, onto the
            # bare static head -- anything an earlier, unfinished attempt left
            # above the head is dropped first. Cleared when the turn commits;
            # until then every turn starts over. A turn put back to its
            # template's form left the seat at replay_at and the rest of its
            # replay R in the record: the seat is cut back there (a no-op
            # unless that turn's cut failed) and R goes ahead of this turn.
            replay_history: list = []
            replaying = resident and self._replay_pending(session)
            if replaying:
                replay_history = list(session.token_history)
                await run_in_threadpool(
                    instance.purge_to,
                    (
                        int(instance.static_len)
                        if session.replay_at is None
                        else session.replay_at
                    ),
                )
                if instance.cells_lost is not None:
                    # A cut the last turn's put-back left to this one found the
                    # seat's window gone: the record is merged now.
                    await self._take_back_lost_cells(
                        session_id, session, instance, resident
                    )
                    replaying = self._replay_pending(session)
                    replay_history = list(session.token_history)
            swap = bool(getattr(self._backend, "_reasoning_head_swap", False))
            if resident:
                if swap:
                    await self._swap_head(session, instance, effort)
                pre_turn_pos = int(getattr(instance, "n_tokens", 0) or 0)
            elif drops:
                # A turn that did not commit (abandoned, cancelled,
                # degenerate, failed) left the seat's checkpoint armed: the
                # seat goes back to that turn's boundary first, and the prefix
                # check (_replay_base, once this turn's tokens exist) decides
                # what this turn appends. A degenerate retry of the same
                # prompt appends from the boundary instead of replaying.
                if instance.checkpoint is not None:
                    await self._restore_stale_checkpoint(session_id, instance)
                # The head swap comes after that restore (its spare holds the
                # seat under the head it was captured on) and before the
                # prefix check: what the seat holds above its head stays
                # (stale) under the turn's head, and the replay R a put-back
                # left pending is in the history the check appends from, so it
                # is decoded under the new head and nothing is lost.
                if swap:
                    await self._swap_head(session, instance, effort)
            else:
                if swap:
                    # Before the check: a seat whose KV holds its session takes
                    # the new head under its body, and one that does not is
                    # restored on the head the swap left (the exact route).
                    await self._swap_head(session, instance, effort)
                # Append fast path: continue from the live KV when it still
                # holds exactly [its head] + token_history — VERIFIED, not
                # remembered (see backend.session_kv_prefix). (append_ok is
                # pre-bound above so the later `not resident and not append_ok`
                # never depends on short-circuit evaluation to stay defined.)
                # Turn 0 keeps the restore: cheap, and a known-good base.
                append_ok = bool(session.token_history) and self._replay_kv_matches(
                    instance, session
                )
                if append_ok and session.kv_dirty:
                    # A failure BEFORE anything was evaluated (a context-window
                    # refusal) sets the flag without touching the KV.
                    log.info(
                        "🧩 Session %s: dirty flag set but the KV verifies "
                        "clean — appending",
                        session_id,
                    )
                if not append_ok:
                    # the head the session runs on: its persona's, or the level
                    # a head swap installed (backend.restore_session_static)
                    await run_in_threadpool(
                        self._backend.restore_session_static, instance
                    )
                    if session.token_history:
                        log.info(
                            "🧩 Session %s: KV %s — restored static and "
                            "replaying %d history tokens",
                            session_id,
                            "was dirty" if session.kv_dirty else "diverged",
                            len(session.token_history),
                        )
                    # kv_dirty is NOT cleared here: it clears when this turn
                    # COMMITS. Cleared up front, a replay that failed after the
                    # restore left a static-only KV marked clean, and the next
                    # turn appended onto a session with no history in it.

            # Build turn tokens — different paths for first turn vs continuation.
            # Bound to the backend's config: the gate, last_think and the
            # think-hold below resolve against it (D14).
            renderer = self._turn_renderer()

            # Global per-model floor first (any request kind), then the
            # session-depth floor on top — deep turns are repetition
            # attractors; see _effective_session_temperature.
            gen_cfg = config.generation
            globally_floored = _global_temperature_floor(temperature, gen_cfg)
            if globally_floored != temperature:
                log.info(
                    "🌡️ Session %s turn %d: global floor %.2f -> %.2f",
                    session_id,
                    session.turn_count + 1,
                    temperature,
                    globally_floored,
                )
                temperature = globally_floored
            floored = _effective_session_temperature(
                temperature, session.turn_count, gen_cfg
            )
            if floored != temperature:
                # NB: this module's logger is `log`, not `logger` — the
                # original NameError here detonated only when the floor
                # first APPLIED (gpt-oss's sub-floor turn temps), killed
                # the turn mid-guard, and leaked the pinned session:
                # active=1/limit=1 deadlocked every session flow after.
                log.info(
                    "🌡️ Session %s turn %d: temperature floored %.2f -> %.2f",
                    session_id,
                    session.turn_count + 1,
                    temperature,
                    floored,
                )
                temperature = floored

            # Build the turn as (text, is_framing) segments so structural framing
            # tokenizes as canonical special tokens while the user prompt stays
            # plain text. Continuation turns (turn_count > 0) first emit the
            # transition that closes the previous assistant turn in the KV cache;
            # the first turn has no prior assistant output to close.
            session.last_prefilled_think = renderer.prefills_think_opener(effort)
            session.last_think = renderer.resolve(effort).think
            segments: list = []
            if session.turn_count > 0:
                segments += renderer.render_turn_transition_segments()
            segments += renderer.render_user_segments(prompt)
            # Per-turn effort reaches the think GATE here (the resolved
            # point's `think`: gemma's / deepseek41's 0 closes it for
            # this turn).
            generation_prompt = renderer.render_generation_prompt_segments(effort)
            segments += generation_prompt

            tokenizer = get_cached_tokenizer()
            turn_tokens = tokenize_segments(tokenizer, segments)
            turn_only = turn_tokens
            # The turn's boundary (module doc): where its template's form
            # leaves the prompt it was decoded with -- the turn up to its
            # generation prompt, then the part of it that every generation
            # prompt of the family shares with the history form. The engine
            # checkpoints the seat there (checkpoint_at, an offset into the
            # tokens submitted).
            b_turn = 0
            checkpoint_at = None
            if drops:
                b_turn = (
                    len(turn_only)
                    - len(tokenize_segments(tokenizer, generation_prompt))
                    + self._turn_boundary(renderer, tokenizer)
                )
            if not resident and drops:
                turn_tokens, checkpoint_at = await self._replay_base(
                    session_id, session, instance, turn_only, b_turn
                )
            elif not resident and not append_ok:
                # Full replay: re-prefill everything this session has ever
                # evaluated, then this turn — identical token stream to
                # what the KV would have held under state splicing, rebuilt
                # exactly. (Resident keeps the KV live, so it appends
                # turn_only only; the append fast path above does the same
                # for full-replay sessions whose KV is still trustworthy.)
                turn_tokens = list(session.token_history) + turn_only
            elif replay_history:
                turn_tokens = replay_history + turn_only
            if resident and drops:
                checkpoint_at = len(replay_history) + b_turn

            # Resident windowing: if this turn + its generation won't fit in the
            # context, slide the window (drop the oldest turns, keep the static
            # head + recent turns) instead of letting the backend raise at the
            # context-window guard. Update pre_turn_pos so a degenerate purge
            # targets the post-window position.
            if resident:
                n_ctx = int(getattr(instance, "_n_ctx", 0) or 0)
                # Preserve the resident static head, so windowing never shaves
                # off the agent preamble.
                n_keep = int(getattr(self._backend, "_resident_static_len", 0) or 0)
                # Reserve only a BOUNDED generation headroom (not the full
                # max_tokens — a thinking-turn's max_tokens is often ~n_ctx, which
                # would window every turn). The backend caps real generation to the
                # remaining context anyway; this just keeps a slice free. Never
                # more than a quarter of the context: see _WINDOW_GEN_RESERVE.
                gen_reserve = min(int(max_tokens or 0), _WINDOW_GEN_RESERVE, n_ctx // 4)
                if n_ctx and pre_turn_pos + len(turn_tokens) + gen_reserve >= n_ctx:
                    if session.snapshot_key or session.snapshot_forked:
                        # Windowing position-shifts (memory_seq_add) KV cells
                        # this seq SHARES with a pinned snapshot — corruption,
                        # not relief. Snapshot sessions are sized to fit;
                        # overflow means the ask is wrong. Fail loudly.
                        raise SessionSnapshotOverflow(
                            f"session {session_id} is snapshot-linked "
                            f"(key={session.snapshot_key or 'forked'}) and hit the "
                            f"context window ({pre_turn_pos} + {len(turn_tokens)} "
                            f"+ {gen_reserve} reserve >= {n_ctx}) — windowing is "
                            f"forbidden; use a smaller pass or a fresh fork"
                        )
                    if replaying and session.replay_at is None:
                        # The seat holds its head alone: there is nothing to
                        # slide, and a replay that does not fit cannot run.
                        # (A record that continues from replay_at follows a
                        # seat that holds the session: that seat slides.)
                        await self._end_unreplayable(
                            session_id,
                            f"its context ({len(replay_history)} tokens to "
                            f"replay) and this turn no longer fit the window "
                            f"({pre_turn_pos} + {len(turn_tokens)} + "
                            f"{gen_reserve} reserve >= {n_ctx})",
                        )
                    pre_turn_pos = await run_in_threadpool(
                        self._backend._window_resident_seq, instance, n_keep
                    )
            # The replayed history is part of the session, not of this turn: a
            # degenerate purge or a rewind of this turn keeps it.
            pre_turn_pos += len(replay_history)

            # Generation options: the grammar and THIS turn's think-hold /
            # think-shut payloads (its generation prompt was rendered at
            # ``effort``), built as the text paths build them
            # (core/inference.py _gen_options). The turn's head swap is done
            # above, so no effort is sent. The fields below are the session
            # turn's own.
            from core.inference import _gen_options

            base = _gen_options(effort, renderer, grammar=grammar, tokenizer=tokenizer)

            # Session-mode stops. NOTE: these do NOT include the fake-
            # assistant-turn opener — stopping on <|start|>assistant cut the
            # legitimate analysis→final reopen mid-turn (the e75 46%-empty
            # regression; see renderer.stop_tokens' design note). Post-answer
            # rambling (the a7ff pathology: the model chains fake turns after
            # its final answer) is instead neutralized at extraction by the
            # FSM labeller's single_turn seal (first non-empty content phase
            # wins), with the repetition guard as the backstop when a ramble
            # degenerates (astropy-2 runaway capture 20260703T152322).
            options = replace(
                base,
                # This is a session turn: the backend arms the format's
                # final-channel stop and leaves peek's split hint to the FSM.
                session=True,
                stop_texts=tuple(renderer.stop_tokens(mode="session")),
                # turn_tokens are PURELY incremental — the restored KV already
                # holds the static prefix + prior turns. Without this flag the
                # backend's completion-path slice skipped the first n_static
                # tokens of the TURN whenever the turn was longer than the
                # static prefix, silently amputating the prompt head (the
                # model saw only the tail).
                static_in_prompt=False,
                # We already hold this turn's generation guard — the
                # wrapper's own guard entry must only balance the counter, not
                # re-wait the admission gate (deadlock against a draining
                # refresh).
                nested_guard=True,
                # Publish WHOSE generation this is on the health endpoint. The
                # session id is the natural identity: turns are sequential and
                # only this session's driver issues them, so "session X is
                # generating" unambiguously means "the caller polling for
                # session X". Without it, a client polling health during its
                # own turn cannot tell its numbers from another seat's — which
                # is how six requests were cancelled by an orphan's token
                # count on 2026-07-28.
                request_id=session_id,
                asked_by=asked_by,
                lean=lean,
                # Degeneration-retry recipe (session_turn_complete):
                # per-request sampler settings (SamplingParams' names), merged
                # over the config's in the backend.
                sampling_overrides=(
                    dict(sampling_overrides) if sampling_overrides else None
                ),
                # The turn's boundary in turn_tokens (None: a model that keeps
                # its turns as decoded takes no checkpoint).
                checkpoint_at=checkpoint_at,
            )

            # A replay session's turn boundary is the KV right before this
            # turn's prompt.
            session.last_extraction = None
            session.history_tokens_dropped = 0
            session.history_replay_tokens = 0
            if not resident and hasattr(self._backend, "session_base_len"):
                pre_turn_pos = self._backend.session_base_len(instance) + len(
                    session.token_history
                )
            head_point = getattr(self._backend, "reasoning_head_point", None)
            session.last_head_point = (
                head_point(instance) if head_point is not None else None
            )
            session.turn_seq += 1
            mark = TurnMark(
                turn_id=session.turn_seq,
                pre_turn_pos=int(pre_turn_pos),
                history_len=len(session.token_history),
                turn_count=session.turn_count,
            )
            session.last_turn = mark

            # Collect generated text for next turn's assistant prefix
            generated_parts: list[str] = []
            # Set on commit. Anything else leaving the try — an error, OR the
            # consumer abandoning this generator (GeneratorExit at the yield,
            # which no except clause below sees) — leaves a replay session's
            # KV holding a span its history never took.
            completed = False

            # Generate (the seat's KV holds the full prior context). If the
            # turn degenerates (e.g. the Gemma-4 repetition collapse), the backend
            # raises DegenerateGenerationError — we PURGE and re-raise so the failure
            # surfaces cleanly (GraphQL error → no_answer → mission_control) instead
            # of hanging until max_tokens.
            try:
                async for chunk in self._backend.generate_stream_async(
                    instance=instance,
                    prompt_tokens=turn_tokens,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    options=options,
                ):
                    generated_parts.append(chunk)
                    yield chunk

                # The turn's thinking for the tracker's last-thinking channel (the
                # GraphQL thinking endpoint, reasoningTokens' source). A streamed
                # turn yields raw chunks, so nothing else extracts it. The
                # prior-turn strip did this as a by-product on the configs that had
                # it on (muse-glimmer-30b-cuda among them); the strip went with
                # pool mode on 2026-12-11 and the hand-off stays, for every
                # streamed turn.
                extraction = _hand_thinking_to_tracker(
                    "".join(generated_parts),
                    getattr(session, "last_prefilled_think", None),
                    renderer.prefilled_content_header(effort),
                )
                session.last_extraction = extraction

                if resident:
                    if replaying:  # the seat holds it now (see above)
                        session.token_history = []
                        session.kv_dirty = False
                        session.replay_at = None
                    # Resident-live: the KV stays live on the seat — NO
                    # token_history. (The in-place prior-turn CoT strip went
                    # with pool mode on 2026-12-11.)
                if not drops:
                    if not resident:
                        # Full replay — commit EXACTLY what the live KV now
                        # holds. See _commit_replay_turn.
                        await self._commit_replay_turn(session, instance, turn_only)
                elif extraction is None:
                    # The FSM read nothing: its raw-text fallback is not
                    # content, so no R can be built. An error, counted.
                    await self._commit_as_decoded(
                        session, instance, turn_only, resident
                    )
                    self.h_history_raw_commits += 1
                    log.error(
                        "🧷 Session %s: the FSM gave no content for this turn — "
                        "committed as decoded, reasoning included (raw commit #%d)",
                        session_id,
                        self.h_history_raw_commits,
                    )
                elif extraction.reasoning or not keep_unreasoned:
                    # The template's form (module doc).
                    await self._put_back(
                        session_id,
                        session,
                        instance,
                        renderer,
                        tokenizer,
                        turn_only,
                        b_turn,
                        resident,
                        turn_pos=pre_turn_pos,
                        content=extraction.content,
                    )
                else:
                    # No reasoning, on a config that keeps such a turn as
                    # decoded (module doc).
                    await self._commit_as_decoded(
                        session, instance, turn_only, resident
                    )
                session.last_assistant_text = "".join(generated_parts)
                session.last_turn_at = time.monotonic()
                session.turn_count += 1
                mark.committed = True
                completed = True

                log.info(
                    "Session %s turn %d complete (%d chars generated)",
                    session_id,
                    session.turn_count,
                    len(session.last_assistant_text),
                )
            except DegenerateGenerationError as e:
                if resident:
                    # Purge the degenerate span from the live seq: drop its KV
                    # from pre_turn_pos to the end and rewind the position. All
                    # prior turns survive (they sit below pre_turn_pos). No blob.
                    # Batched seats expose purge_to (per-seq, routed through the
                    # decode thread).
                    await run_in_threadpool(instance.purge_to, pre_turn_pos)
                    if replaying:
                        # A verdict on sampled tokens: the replayed history
                        # was prefilled, and the purge kept it.
                        session.token_history = []
                        session.kv_dirty = False
                        session.replay_at = None
                    log.warning(
                        "🛑 Session %s degenerate generation (%s) — resident, "
                        "purged turn span back to pos %d",
                        session_id,
                        e.reason,
                        pre_turn_pos,
                    )
                    raise
                # Full replay: the history was never extended, so the
                # degenerate span does not exist as far as a re-prefill is
                # concerned — but it IS resident in the live KV, so the append
                # fast path can no longer continue from it. Mark the session
                # dirty: the next turn restores the static snapshot and replays
                # the (clean) history once, then resumes appending. (A model
                # that drops earlier reasoning left its checkpoint armed: the
                # next turn restores that, and the retry of the same prompt
                # appends from the turn's boundary.)
                session.kv_dirty = True
                log.warning(
                    "🛑 Session %s degenerate generation (%s) — full-replay "
                    "mode, degenerate turn dropped from history; KV marked "
                    "dirty (next turn restores + replays)",
                    session_id,
                    e.reason,
                )
                raise
            except RuntimeError:
                # Fatal decode (llama_decode -3/-2) on the shared context: the
                # engine rebuilds it, and the seat lost its cells. Marked
                # (cells_lost, set before the stream failed): the session lives
                # on and its next turn replays what the seat held before this
                # turn (this turn never entered it). Flagged without a mark,
                # the engine parked instead of rebuilding: end the session.
                if instance.cells_lost is not None:
                    log.warning(
                        "💥 Session %s: the context was rebuilt under this turn "
                        "— the turn fails, the session replays its context at "
                        "its next turn",
                        session_id,
                    )
                elif getattr(instance, "_needs_context_refresh", False):
                    log.error(
                        "💥 Session %s fatal decode on a latched context — "
                        "scheduling session teardown + slot heal",
                        session_id,
                    )

                    # Deferred, NOT inline: at this point the failed turn's
                    # generator chain has not unwound, so its generation_guard
                    # is still counted in-flight — an inline end_session would
                    # stall the heal's drain until the 180s timeout (observed
                    # live). A task after a short delay runs once the stack
                    # has unwound and the guard is released.
                    async def _teardown(sid: str) -> None:
                        await asyncio.sleep(0.5)
                        try:
                            await self.end_session(sid)
                        except Exception:  # noqa: BLE001 — best-effort teardown
                            log.exception("deferred session teardown failed")

                    asyncio.get_running_loop().create_task(_teardown(session_id))
                raise
            finally:
                if not completed and not resident:
                    # Synchronous on purpose: this also runs under
                    # GeneratorExit, where awaiting is not an option. The next
                    # turn's invariant check does the actual repair.
                    session.kv_dirty = True

    async def _swap_head(
        self, session: SessionState, instance: Any, effort: Optional[int]
    ) -> None:
        """The turn's reasoning HEAD-SWAP (backend.reasoning_head_swap), on
        either profile, before the turn's prompt is built on the seat.

        THE HEAD FOLLOWS THE TURN (2026-12-04, option (e) of
        dev/effort_line/HEAD_SWAP.md). A turn without an effort renders its
        gate at default_effort, so its head must be the default point's too.
        Until then a turn swapped only `elif effort is not None`: such a turn
        kept whatever head the last effort left — after a turn-0 off head, an
        open gate on a head that cannot think, the 2026-08-21 gemma failure (0
        thoughts in 117 calls). A gated family's non-thinking point keeps the
        current head and lets the gate close the turn (option (b), in the
        backend). `is not None`: effort 0 is a request.

        Turn 0: override acquire's default-static fork with the requested
        point's pinned head (a whole-seq install, sound only before any turn
        sits above the head; exact on a hybrid too). Without an effort there
        is nothing to do: the fork already holds the default point's head.
        Later turns: put the head under the body (the backend's splice: the
        attention splice on the full profile, the stale-body splice on the
        restricted one, 2026-12-15); effort None resolves to the default
        point, a no-op when its head is already installed."""
        if session.turn_count == 0:
            if effort is not None:
                await run_in_threadpool(
                    self._backend._install_reasoning_head, instance, effort
                )
            return
        await run_in_threadpool(self._backend._splice_reasoning_head, instance, effort)

    def _replay_kv_matches(self, instance: Any, session: SessionState) -> bool:
        """Whether a replay session's live KV is [its head] + history (the
        persona's head, or the level's a head swap installed).

        Backend doubles without the invariant fall back to the old heuristic
        (non-empty KV and no dirty flag)."""
        prefix = getattr(self._backend, "session_kv_prefix", None)
        if prefix is None:
            return (
                int(getattr(instance, "n_tokens", 0) or 0) > 0 and not session.kv_dirty
            )
        return prefix(instance, session.token_history) == len(session.token_history)

    @staticmethod
    def _replay_pending(session: SessionState) -> bool:
        """A resident session's seat does not hold all of its context yet: a
        replay record (token_history) waits to be prefilled ahead of the next
        turn, or a turn put back to its template's form left the seat to be
        cut back to replay_at (module doc)."""
        return session.kv_dirty and (
            bool(session.token_history) or session.replay_at is not None
        )

    def _turn_boundary(self, renderer: Any, tokenizer: Any) -> int:
        """answer_boundary of this manager's model, computed once."""
        if self._answer_boundary is None:
            self._answer_boundary = answer_boundary(renderer, tokenizer)
            log.info(
                "🧷 %s drops earlier reasoning: every session turn goes back to "
                "%d token(s) into its generation prompt, and the next turn "
                "prefills the answer's history form%s",
                self._backend.config.model.family,
                self._answer_boundary,
                (
                    " (a turn with no reasoning stays as decoded: this config "
                    "keeps its unreasoned turns)"
                    if keeps_unreasoned_turns(self._backend.config.model)
                    else ""
                ),
            )
        return self._answer_boundary

    async def _restore_stale_checkpoint(self, session_id: str, instance: Any) -> None:
        """Put a replay seat back to the checkpoint a turn that never committed
        left armed (design s-rollback §5: abandoned, cancelled, degenerate or
        failed). A control op inside the turn's outer generation guard. When
        it cannot (a restore that did not verify scrubs the seat), the prefix
        check that follows restores the head and replays."""
        pos = int(instance.checkpoint.pos)
        ok = await run_in_threadpool(instance.rollback_to, pos)
        if ok:
            log.info(
                "🧷 Session %s: the last turn did not commit — seat put back to "
                "its boundary at %d",
                session_id,
                pos,
            )
        else:
            log.warning(
                "🧷 Session %s: the last turn did not commit and its checkpoint "
                "at %d did not restore — the turn's base is checked from scratch",
                session_id,
                pos,
            )

    async def _replay_base(
        self,
        session_id: str,
        session: SessionState,
        instance: Any,
        turn_only: list,
        b_turn: int,
    ) -> tuple:
        """(the tokens a replay turn of a model that drops earlier reasoning
        submits, its checkpoint offset in them), design s-rollback §4.4 step 2.

        The seat may hold any prefix of [history + this turn] up to the turn's
        boundary: all of the history (a turn kept whole); less than it (the
        last turn put back to its boundary, the rest of its replay R still to
        prefill); the history and this turn up to its boundary (the same
        prompt sent again after a degenerate turn or a rewind, the seat put
        back to that turn's boundary). The turn appends what the seat lacks
        (backend.session_kv_prefix, VERIFIED, not remembered). A seat that
        holds anything else -- or this turn past its boundary, where no
        checkpoint can be taken behind it -- is put back on its persona head
        and the whole history replays. So is a seat that already holds the
        WHOLE turn, which happens when the turn's boundary is the end of its
        prompt (inkling at a thinking effort: the boundary is the one token
        the history header and every generation prompt share) and the same
        prompt is sent again after a rewind, an abandoned turn or a
        degenerate one: there is nothing left to append, a decode needs a
        token, and recurrent state cannot give its last one back. Until
        2026-12-15 that turn was submitted empty and the engine refused it
        ("empty dynamic prompt")."""
        history = session.token_history
        target = history + turn_only
        limit = len(history) + b_turn
        held = self._backend.session_kv_prefix(instance, target)
        if held is None or held > limit or held >= len(target):
            await run_in_threadpool(self._backend.restore_session_static, instance)
            if history:
                log.info(
                    "🧩 Session %s: KV %s — restored static and replaying %d "
                    "history tokens",
                    session_id,
                    "was dirty" if session.kv_dirty else "diverged",
                    len(history),
                )
            held = 0
        return target[held:], limit - held

    async def _put_back(
        self,
        session_id: str,
        session: SessionState,
        instance: Any,
        renderer: Any,
        tokenizer: Any,
        turn_only: list,
        b_turn: int,
        resident: bool,
        turn_pos: int,
        content: str,
    ) -> None:
        """Commit a finished turn of a model that drops earlier reasoning in
        its template's form (module doc; design s-rollback §4.4): the session
        holds the turn up to its boundary, then its replay R of ``content``
        (the FSM's).

        ``turn_pos``: the seat position the turn's prompt (``turn_only``)
        starts at (the turn's pre_turn_pos, on either profile). The kept tail (the turn past its boundary and the
        generated ids the KV holds) stays when R starts with it; then only the
        rest of R is pending. Otherwise the seat goes back: a resident seat
        to the boundary plus what the tail shares with R (the full profile's
        exact tail cut), a replay seat to the boundary (its spare's restore).
        A put-back that fails is logged and counted: a replay session's next
        turn replays its history, a resident session's next turn cuts the
        seat back first (or merges the lost cells, _take_back_lost_cells)."""
        generated = self._generated_in_kv(instance)
        replay = answer_replay(
            renderer, tokenizer, content, self._turn_boundary(renderer, tokenizer)
        )
        tail = turn_only[b_turn:] + generated
        shared = _common_prefix(tail, replay)
        kept = shared if (resident or shared == len(tail)) else 0
        boundary = turn_pos + b_turn + kept
        if kept == len(tail):
            await run_in_threadpool(instance._engine_ref.drop_checkpoint_sync, instance)
            ok = True
        else:
            ok = await run_in_threadpool(instance.rollback_to, boundary)
        # How many fewer tokens the session holds for the turn than the seat
        # decoded (its reasoning and the framing the template does not keep),
        # and how many of R the next turn prefills.
        session.history_tokens_dropped = max(0, len(tail) - len(replay))
        session.history_replay_tokens = len(replay) - kept
        if resident:
            pending = replay[kept:]
            if ok and not pending:
                session.token_history = []
                session.replay_at = None
                session.kv_dirty = False
            else:
                session.token_history = pending
                session.replay_at = boundary
                session.kv_dirty = True
        else:
            session.token_history.extend(turn_only[:b_turn])
            session.token_history.extend(replay)
            session.kv_dirty = not ok
        if not ok:
            self.h_history_rollback_failures += 1
            log.warning(
                "🧷 Session %s: the seat could not be put back to %d (put-back "
                "failure #%d) — the session holds the template's form, and its "
                "next turn %s",
                session_id,
                boundary,
                self.h_history_rollback_failures,
                (
                    "replays it"
                    if not resident
                    else (
                        "replays its context"
                        if instance.cells_lost is not None
                        else "cuts the seat back first"
                    )
                ),
            )

    async def _take_back_lost_cells(
        self, session_id: str, session: SessionState, instance: Any, resident: bool
    ) -> None:
        """A context rebuild (a proactive refresh, a latch heal) dropped every
        cell of this session's seat, or the seat was emptied because a cut left
        it without its window: its ``cells_lost`` mark (BatchedEngine.lose_cells,
        _cut_held) holds what the seat held. A resident
        session gets its head back from the re-pinned heads, and what the seat
        held above the head becomes its replay record (``token_history`` +
        ``kv_dirty``, as a cold snapshot fork leaves it): the turn prefills it
        ahead of its own tokens, and the record clears when the turn commits.
        A record already pending (a replay no turn has committed yet) stays:
        the seat held only part of it. A record that continues from
        ``replay_at`` (a turn put back to its template's form) is merged: what
        the seat held up to replay_at, then the record (design s-rollback
        §4.4 step 4). A replay session keeps its own history,
        which its turn restores and replays (the seat's count no longer
        matches it). A seat that cannot be replayed (media rows, ids missing,
        turns with nothing recorded) ends the session: SessionGone."""
        lost = instance.cells_lost
        if lost is None or not resident:
            return
        pending = self._replay_pending(session)
        held: list = []
        if not pending or session.replay_at is not None:
            if pending:
                lost = lost.cut(session.replay_at)
            if not lost.replayable or (session.turn_count and not lost.history):
                await self._end_unreplayable(
                    session_id, "its seat's cells were lost and cannot be replayed"
                )
            held = lost.history
        await run_in_threadpool(self._backend.restore_session_static, instance)
        session.token_history = held + (session.token_history if pending else [])
        session.replay_at = None
        session.kv_dirty = bool(session.token_history)
        log.warning(
            "🧼 Session %s: its seat's cells were lost %s — "
            "head re-forked, replaying %d tokens with this turn",
            session_id,
            lost.why,
            len(session.token_history),
        )

    async def _end_unreplayable(self, session_id: str, why: str) -> None:
        """End a session whose context cannot be rebuilt, and refuse the turn
        (SessionGone): never a turn on a seat that lacks its history."""
        log.error("💥 Session %s ended: %s", session_id, why)
        await self.end_session(session_id)
        raise SessionGone(f"session {session_id} ended: {why}")

    async def _commit_as_decoded(
        self, session: SessionState, instance: Any, turn_only: list, resident: bool
    ) -> None:
        """Commit a finished turn of a model that drops earlier reasoning as
        it was decoded, as a model that keeps its turns commits every turn
        (module doc): the checkpoint the turn took goes
        (BatchedEngine.drop_checkpoint_sync: a replay seat's spare is
        emptied), a replay seat's history takes the turn as its KV holds it
        (_commit_replay_turn), a resident seat keeps its live KV. Nothing is
        left pending, and the turn's history counters stay 0. Two callers in
        session_turn: a turn with no reasoning on a config that keeps such
        turns (module doc), and a turn the FSM could not read (an error,
        counted there)."""
        await run_in_threadpool(instance._engine_ref.drop_checkpoint_sync, instance)
        if not resident:
            await self._commit_replay_turn(session, instance, turn_only)

    async def _commit_replay_turn(
        self, session: SessionState, instance: Any, turn_only: list
    ) -> None:
        """Commit a finished replay turn to token_history — as whatever the
        live KV now holds: the turn's prompt and the generated ids the KV
        took (_generated_in_kv)."""
        gen_in_kv = self._generated_in_kv(instance)
        session.token_history.extend(turn_only)
        session.token_history.extend(gen_in_kv)
        session.kv_dirty = False

    @staticmethod
    def _generated_in_kv(instance: Any) -> list:
        """The generated ids the live KV actually holds.

        The binding's generate YIELDS a token and evaluates it only when the
        consumer resumes, so a loop that stops on the budget or a stop text
        leaves the last yielded token unevaluated. Committing it to history
        anyway made token_history one token longer than the KV, and every
        later append sat at the wrong position relative to a replay of the
        same history."""
        gen = list(getattr(instance, "_last_completion_tokens", None) or [])
        start = getattr(instance, "_last_gen_start_pos", None)
        if start is None or not isinstance(getattr(instance, "n_tokens", None), int):
            return gen
        in_kv = int(instance.n_tokens) - int(start)
        if in_kv in (len(gen), len(gen) - 1) and in_kv >= 0:
            return gen[:in_kv]
        log.warning(
            "🧩 generated span mismatch: %d generated, %d in KV — committing "
            "the generated ids; the next turn's invariant check will replay",
            len(gen),
            in_kv,
        )
        return gen

    def last_token_record(self, session_id: str) -> Any:
        """The token record's reference of the session's last turn
        (token_record.TokenRecordRef), or None: the streamed turn's closing
        chunk carries it, as the whole turn's reply does (stash_telemetry)."""
        session = self._sessions.get(session_id)
        return getattr(getattr(session, "instance", None), "_last_token_record", None)

    def last_lean(self, session_id: str) -> Any:
        """The routing lean the session's last turn ran at, likewise."""
        session = self._sessions.get(session_id)
        return getattr(getattr(session, "instance", None), "_last_lean", None)

    async def session_turn_complete(
        self,
        session_id: str,
        prompt: str,
        max_tokens: int,
        temperature: float,
        grammar: str | None = None,
        effort: int | None = None,
        asked_by: Any = None,
        lean: float | None = None,
    ) -> tuple[str, int, dict]:
        """Non-streaming session turn — returns full response.

        ``effort``: see session_turn. ``asked_by``: whose turn it is
        (token_record.AskedBy), for its token record.
        The returned dict reports ``requested_effort`` and ``effort_point``
        (the resolved point's ``at``, or the native value inside a range).

        Collects raw output from the streaming generator, then runs
        the FSM-based _strip_delimiter on the full text. This gives
        the labeller complete context for accurate phase labeling.

        Handles two model behaviors:
          A) thinking <delimiter> response  → return response, capture thinking
          B) response <delimiter>           → return response (delimiter is end-of-turn)

        Returns:
            Tuple of (generated_text, generated_token_count). The token
            count is the number of chunks yielded by the streaming
            backend — each chunk corresponds to one generated token
            before FSM/delimiter stripping. This is the right signal
            for the caller to detect truncation (count >= max_tokens
            means the generation budget was reached), distinct from
            the post-strip character-based approximation that previous
            versions of this method returned.
        """
        effort = parse_effort(effort)  # raises on an invalid value
        raw_parts: list[str] = []
        gen_cfg = self._backend.config.generation
        attempt = 0
        while True:
            try:
                overrides = None
                turn_temp = temperature
                if attempt == 1:
                    # The degenerate span is gone before this re-drive
                    # decodes — purged in place (resident) or replayed to the
                    # turn boundary at the retry's start (replay) — so the
                    # SAME turn re-runs on clean pre-turn state, at the
                    # recovery recipe.
                    turn_temp, overrides = _retry_recipe(gen_cfg)
                async for chunk in self.session_turn(
                    session_id,
                    prompt,
                    max_tokens,
                    turn_temp,
                    grammar,
                    effort=effort,
                    sampling_overrides=overrides,
                    asked_by=asked_by,
                    lean=lean,
                ):
                    raw_parts.append(chunk)
                break
            except DegenerateGenerationError as e:
                if attempt >= 1 or not gen_cfg.degen_retry_enabled:
                    raise
                attempt += 1
                raw_parts.clear()
                retry_temp, retry_overrides = _retry_recipe(gen_cfg)
                log.warning(
                    "🔁 Session %s degenerate turn (%s) — retrying once at "
                    "recovery recipe (temp=%.2f, presence=%.2f, window=%d)",
                    session_id,
                    e.reason,
                    retry_temp,
                    retry_overrides["presence_penalty"],
                    retry_overrides["penalty_last_n"],
                )

        raw_text = "".join(raw_parts)
        generated_tokens = len(raw_parts)

        # Cache-aware token telemetry from the session instance's per-request
        # stash (read-only; core/inference.py stash_telemetry, as the stateless
        # path reads it): cached_prefix = full restored KV occupancy (static +
        # all prior turns — what the model skipped prefilling this turn);
        # fresh_prefill = the new turn's prefilled tokens; generated_tokens the
        # REAL completion count (vs the chunk-count proxy returned for
        # truncation); end_reason the engine-side stop (a KV-pressure
        # force-window ends the turn BELOW max_tokens); temperature the one the
        # turn ACTUALLY sampled at (global floor, session-depth floor and
        # degenerate-retry recipe all applied).
        from core.inference import is_truncated, stash_telemetry

        _sess = self._sessions.get(session_id)
        _inst = getattr(_sess, "instance", None)
        cache = {
            **stash_telemetry(_inst),
            # The budget the ENGINE enforced (min(max_tokens, context left)) and,
            # on a budget stop, which of the two bound — "context" means the
            # session itself ran out of window, not the caller's allowance.
            "effective_max": getattr(_inst, "_last_effective_max", None),
            "length_cause": str(getattr(_inst, "_last_length_cause", "") or ""),
            # The id a caller passes to rewindSessionTurn to take this turn back.
            "turn_id": getattr(getattr(_sess, "last_turn", None), "turn_id", None),
            # THE EFFORT LINE: what the turn asked for and the point it got
            # (the gate's); and the point whose system head the seat held as
            # the turn ran (the reasoning head swap, 2026-12-15: the turn's
            # own point unless it kept its head).
            "requested_effort": effort,
            "effort_point": _turn_effort_point(self._backend, effort),
            "head_effort_point": getattr(_sess, "last_head_point", None),
            # The reasoning the FSM read in the turn, in tokens (0: none read,
            # or the hand-off failed): a session turn's reasoningTokens.
            "reasoning_tokens": self._reasoning_tokens(_sess),
            # What the turn did to the session's history (SessionState; 0 for a
            # turn kept whole): tokens that left it, and tokens of its replay
            # the next turn prefills.
            "history_tokens_dropped": getattr(_sess, "history_tokens_dropped", 0),
            "history_replay_tokens": getattr(_sess, "history_replay_tokens", 0),
        }
        # Truncation flag — distinguishes "empty response because the model
        # chose to say nothing" from "empty response because the budget ran
        # out mid-analysis and the FSM stripped the unfinished reasoning".
        # The chunk count against max_tokens is only HALF the test: the
        # engine's budget is min(max_tokens, context remaining), so a turn cut
        # at the context ceiling stops far below max_tokens and only the
        # engine's end_reason can say so (2026-09-22: 78,120 of 262,144, logged
        # untruncated, and its unfinished thinking was mined for a file).
        cache["truncated"] = is_truncated(
            generated_tokens, max_tokens, cache["end_reason"]
        )

        # Capture raw output for training before any post-processing
        from core.interaction_logger import log_raw_generation

        log_raw_generation(
            raw_text=raw_text,
            tokens_generated=generated_tokens,
            stop_reason="session_turn",
            prompt_text=prompt,
        )

        config = self._backend.config
        delim = _get_format_renderer(config.model.family).delimiter_pattern()
        if not delim:
            # No thinking channel: the content is the raw text. The turn is
            # still logged below, as every stateless completion is
            # (delimiter_configured False says which kind it was).
            text = raw_text.strip()
        else:
            # The content phase of the full raw output: session_turn's
            # hand-off already ran the FSM over it (D/T/C/E labels; the
            # thinking went to the GenerationTracker), so it is not run a
            # second time. Only when that hand-off left nothing (the session
            # gone, the hand-off failed) is the FSM run here.
            extraction = getattr(_sess, "last_extraction", None)
            text = extraction.content if extraction is not None else None
            if text is None:
                from core.inference import _strip_delimiter

                text = _strip_delimiter(
                    raw_text,
                    prefilled_think=getattr(_sess, "last_prefilled_think", None),
                )

        log.info(
            "Session %s turn complete: raw=%d chars / %d tokens → content=%d chars",
            session_id,
            len(raw_text),
            generated_tokens,
            len(text) if text else 0,
        )

        # Log the session interaction so it appears in interactions.jsonl.

        # The FSM forwarded thinking to the tracker a few lines above; read it
        # back the same way the stateless path does (core/inference.py). Without
        # this, EVERY session turn logs `thinking` absent while the stateless
        # path logs it populated — a split by CODE PATH, not by model behaviour.
        # It reads exactly like a model that stopped emitting a thinking
        # channel, and on 2026-09-22 it was analysed as one: a qwen4exp walk
        # turn whose 151,595 chars of CoT were sitting in `raw_text` the whole
        # time got written up as "the model reasons in the open content
        # channel". The channel was fine; the log was half-blind.
        #
        # raw_length now decomposes: closed thinking gives
        # raw == thinking + content, while an UNTERMINATED thinking phase gives
        # thinking absent against a large raw — the two are finally
        # distinguishable from the log alone, which is the case that matters
        # (a turn that never closes its phase hands its whole deliberation to
        # the file extractor).
        from core.generation_tracker import get_tracker

        _think = (
            (get_tracker().get_thinking() or {}).get("content", "") or ""
            if delim
            else ""
        )
        _extra = {
            "raw_text": raw_text,
            "raw_length": len(raw_text),
            "extracted_length": len(text),
            "generated_tokens": generated_tokens,
            "max_tokens": max_tokens,
            "truncated": cache["truncated"],
            "end_reason": cache["end_reason"],
            "effective_max": cache["effective_max"],
            "length_cause": cache["length_cause"],
            "delimiter_configured": bool(delim),
            "history_tokens_dropped": cache["history_tokens_dropped"],
            "history_replay_tokens": cache["history_replay_tokens"],
        }
        if _think:
            # Same 200k cap as the stateless path — bounds file growth on
            # marathon thinks without losing the shape of one.
            _extra["thinking"] = _think[:200_000]
        log_interaction(
            prompt=prompt,
            response=text,
            mode=f"session:{session_id}:turn{_sess.turn_count if _sess else '?'}",
            extra=_extra,
            asked_by=asked_by,
        )

        return text, generated_tokens, cache

    def _reasoning_tokens(self, session: Optional[SessionState]) -> int:
        """Tokens of the reasoning the FSM read in the session's last turn
        (session_turn's hand-off; the stateless path counts its own the same
        way, core/inference.py). 0 when it read none or the hand-off failed,
        which CompletionResponse.reasoning_tokens reads as unknown."""
        extraction = getattr(session, "last_extraction", None)
        reasoning = getattr(extraction, "reasoning", "") or ""
        if not reasoning:
            return 0
        try:
            return len(self._backend.tokenize(reasoning, special=False))
        except Exception:  # noqa: BLE001 — telemetry never fails a turn
            log.debug("reasoning token count failed", exc_info=True)
            return 0

    async def rewind_turn(self, session_id: str, turn_id: int) -> dict:
        """Take the session's LAST turn back, by id — one level of undo.

        Replay sessions truncate the history and the next turn replays it.
        Resident sessions purge the turn's span from the seat. A dropped or
        already-rewound turn is "already_absent" — nothing to take back.
        Refused while a turn is generating, and for any id but the last."""
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionGone(f"Session {session_id} not found")

        def result(ok: bool, reason: str) -> dict:
            return {
                "ok": ok,
                "reason": reason,
                "turn_count": session.turn_count,
                "tokens": len(session.token_history),
            }

        if session.in_flight:
            return result(False, "in_flight")
        mark = session.last_turn
        if mark is None or mark.turn_id != int(turn_id):
            return result(False, "not_last_turn")
        if mark.rewound or not mark.committed:
            return result(True, "already_absent")

        instance = session.instance
        resident = bool(getattr(self._backend, "_resident_active", False))
        async with self._generation_guard():
            if resident:
                if self._replay_pending(session):
                    # A replay is pending (the seat's cells were lost and no
                    # turn has prefilled them since, or the turn was put back
                    # to its template's form): the turn comes off the record
                    # the next turn replays, which continues from the head or
                    # from replay_at. A record that is all the rewound turn's
                    # (it continues past the turn's start) goes whole.
                    start = (
                        self._backend.session_base_len(instance)
                        if session.replay_at is None
                        else session.replay_at
                    )
                    del session.token_history[max(0, mark.pre_turn_pos - start) :]
                    if session.replay_at is not None and (
                        session.replay_at >= mark.pre_turn_pos
                    ):
                        session.replay_at = None
                # (A seat whose cells were lost has its record cut instead:
                # BatchedEngine._purge_seat.)
                await run_in_threadpool(instance.purge_to, mark.pre_turn_pos)
                how = "rolled_back"
            else:
                # (No turn rollback: its checkpoint went with pool mode on
                # 2026-12-11, so the history is truncated and replayed.)
                del session.token_history[mark.history_len :]
                session.kv_dirty = True  # the next turn restores + replays
                how = "history_truncated"
            session.turn_count = mark.turn_count
            mark.rewound = True
        log.info(
            "⏪ Session %s: turn %d rewound (%s) — turn_count=%d",
            session_id,
            mark.turn_id,
            how,
            session.turn_count,
        )
        return result(True, how)

    async def session_snapshot(self, session_id: str, key: str) -> dict:
        """Pin the session's current context under ``key`` (semi-permanent).

        Survives session end and TTL expiry; freed only by purge_snapshot.
        Resident backends pin the live KV seq (hot fork source) AND record
        the token stream (cold rebuild source); non-resident/recurrent
        backends record the token history only — from_snapshot then pays a
        re-prefill, same API. The session becomes snapshot-linked: windowing
        is forbidden from here on (shared cells).
        """
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionGone(f"unknown session {session_id}")
        resident = bool(getattr(self._backend, "_resident_active", False))
        pending = resident and self._replay_pending(session)
        if resident and (
            (pending and session.replay_at is None)
            or session.instance.cells_lost is not None
        ):
            # A cold batched fork whose history no turn has prefilled yet
            # (start_session), or a seat whose cells a context rebuild dropped:
            # the seat does not hold the session's context, and a pin of it
            # would be a snapshot without its content.
            raise RuntimeError(
                f"session {session_id}'s seat does not hold its context yet (a "
                "cold snapshot fork, or a context rebuild) — snapshot it after "
                "its next turn"
            )
        async with self._generation_guard():
            if pending:
                # The last turn was put back to its template's form and the
                # rest of its replay waits for the next turn: the seat takes
                # it now, so the pin holds the whole context.
                await self._flush_replay(session)
            if resident:
                info = await run_in_threadpool(
                    self._backend.snapshot_working_seq, session.instance, key
                )
            else:
                info = self._backend.register_replay_snapshot(
                    key, list(session.token_history)
                )
        # The captured KV/history ends at a CLOSED turn — record the depth so
        # forked sessions render the turn transition correctly.
        self._backend._snap_registry[key]["turn_count"] = session.turn_count
        session.snapshot_key = key
        log.info(
            "📸 Session %s snapshotted as %r (%d tokens, turn %d, %s)",
            session_id,
            key,
            info.get("tokens", 0),
            session.turn_count,
            "resident" if info.get("resident") else "replay",
        )
        return {
            "key": key,
            "tokens": int(info.get("tokens", 0)),
            "resident": bool(info.get("resident")),
            "turn_count": session.turn_count,
        }

    @staticmethod
    async def _flush_replay(session: SessionState) -> None:
        """Prefill a resident session's pending replay onto its seat (design
        s-rollback §4.4 step 6): the seat is cut back to replay_at, then the
        record is decoded onto it, each a control op on the engine's thread.
        The caller holds the generation guard. Q13: the decode stalls the
        other seats for the record's length. RuntimeError where the cut finds
        the seat's window gone: the next turn replays, as after a rebuild."""
        instance = session.instance
        await run_in_threadpool(instance.purge_to, session.replay_at)
        if instance.cells_lost is not None:
            raise RuntimeError(
                "the session's seat does not hold its context (its cells were lost "
                f"{instance.cells_lost.why}) — snapshot it after its next turn"
            )
        record = list(session.token_history)
        if record:
            engine = instance._engine_ref
            await asyncio.wrap_future(
                engine.control(lambda: engine.eval_tokens_on_slot(instance, record))
            )
        session.token_history = []
        session.replay_at = None
        session.kv_dirty = False

    async def purge_snapshot(self, key: str) -> bool:
        """Free a pinned snapshot everywhere (the explicit-release call)."""
        async with self._generation_guard():
            return await run_in_threadpool(self._backend.purge_snapshot, key)

    def list_snapshots(self) -> list:
        return self._backend.list_snapshots()

    async def expire_all_sessions(self, reason: str) -> int:
        """Force-expire every live session through the normal expiry path.

        Used by the context auto-refresh when sessions outlive the drain
        window: listeners get an "expired" event (so agent-side session
        machinery sees a clean expiry, not a vanished seat) and the seat is
        released via end_session. Returns the number expired.
        """
        ids = list(self._sessions.keys())
        for sid in ids:
            session = self._sessions.get(sid)
            if session is None:
                continue
            log.warning("⏰ Session %s force-expired (%s)", sid, reason)
            if session.listener is not None:
                await session.listener.put(
                    SessionEvent(
                        session_id=sid,
                        event_type="expired",
                        message=f"Session expired: {reason}",
                    )
                )
            await self.end_session(sid)
        return len(ids)

    async def end_session(self, session_id: str) -> bool:
        """Release the pinned instance and clean up."""
        session = self._sessions.pop(session_id, None)
        if session is None:
            return False

        # Cancel TTL timer
        task = self._expiry_tasks.pop(session_id, None)
        if task:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Wake any session_events subscriber with a terminal event — the
        # normal explicit-end path previously pushed nothing, parking the
        # subscription task on queue.get() for the websocket's lifetime
        # (memory audit: per-session task + queue accumulation).
        if session.listener is not None:
            with contextlib.suppress(Exception):
                session.listener.put_nowait(
                    SessionEvent(
                        session_id=session_id,
                        event_type="closed",
                        message="session ended",
                    )
                )

        # Give the seat back
        await self._backend.release_instance(session.instance)

        log.info(
            "📌 Session %s ended (turns=%d, duration=%.1fs)",
            session_id,
            session.turn_count,
            time.monotonic() - session.created_at,
        )
        return True

    async def register_listener(self, session_id: str) -> Optional[asyncio.Queue]:
        """Register a listener queue for session events (TTL expiry)."""
        session = self._sessions.get(session_id)
        if session is None:
            return None
        queue: asyncio.Queue = asyncio.Queue()
        session.listener = queue
        return queue

    async def _ttl_monitor(self, session_id: str, ttl: int) -> None:
        """Monitor session TTL. Notify if listener exists, else silent cleanup."""
        try:
            while True:
                await asyncio.sleep(ttl)
                session = self._sessions.get(session_id)
                if session is None:
                    return

                # A turn in flight is the opposite of idle. Skip and re-arm:
                # the next sleep gives the turn another full TTL, and the
                # in_flight exit stamps last_turn_at so the window that
                # actually decides expiry starts when the turn ENDS.
                if session.in_flight:
                    continue

                elapsed = time.monotonic() - session.last_turn_at
                if elapsed >= ttl:
                    log.warning(
                        "⏰ Session %s expired (TTL=%ds, idle=%.1fs, turns=%d)",
                        session_id,
                        ttl,
                        elapsed,
                        session.turn_count,
                    )
                    if session.listener is not None:
                        event = SessionEvent(
                            session_id=session_id,
                            event_type="expired",
                            message=f"Session expired after {ttl}s inactivity",
                        )
                        await session.listener.put(event)
                    await self.end_session(session_id)
                    return
        except asyncio.CancelledError:
            return

    def _ensure_orphan_reaper(self) -> None:
        """Start the orphan reaper if not already running. Lazily started from
        start_session (it needs a running event loop, unlike __init__)."""
        if self._orphan_reaper_task is None or self._orphan_reaper_task.done():
            self._orphan_reaper_task = asyncio.create_task(self._orphan_reaper())

    async def _orphan_reaper(self) -> None:
        """Crash-proof backstop for the per-session TTL monitors.

        Each session's _ttl_monitor reclaims its instance after ~TTL of inactivity,
        but it is a fire-and-forget task guarded only against CancelledError — an
        unexpected exception in its body would kill it silently and leak the pinned
        instance forever. This central sweep (every 60s) force-ends any session idle
        beyond 2x its TTL — the unambiguous signal that its monitor died — so a
        standard client kill (pkill) can never permanently hold a seat.

        Reclaim-safe: 2x TTL (>= 240s) far exceeds any single generation (tens of
        seconds), and it additionally skips the sweep whenever the backend reports an
        active generation, so it never releases an instance that is mid-decode.
        """
        try:
            while True:
                await asyncio.sleep(self._orphan_sweep_s)
                # Never reclaim while GPU work is in flight. (Single-instance: a held
                # dead session blocks all generation, so this reads 0 and we proceed.)
                if getattr(self._backend, "_active_generations", 0) > 0:
                    continue
                now = time.monotonic()
                for sid, session in list(self._sessions.items()):
                    # Per-session belt to the backend-wide braces above: a
                    # batched seat can decode for this session while
                    # _active_generations reads 0 for another.
                    if session.in_flight:
                        continue
                    idle = now - session.last_turn_at
                    if idle > 2 * session.ttl:
                        log.warning(
                            "🧹 Orphan reaper: session %s idle %.0fs > 2x TTL (%ds) "
                            "— TTL monitor likely died; force-releasing instance",
                            sid,
                            idle,
                            session.ttl,
                        )
                        try:
                            await self.end_session(sid)
                        except Exception:
                            log.exception("Orphan reaper failed to end session %s", sid)
                # Crash insurance for the semi-permanent tier: snapshots
                # survive session end/TTL/refresh by design, so a client
                # that dies between snapshot and purge would hold its
                # registry entry (and capacity slot) forever. Sweep by
                # age (config: model.session_snapshot_ttl_s; 0 = never).
                sweep = getattr(self._backend, "sweep_stale_snapshots", None)
                if sweep is not None:
                    try:
                        ttl = float(self._backend.config.model.session_snapshot_ttl_s)
                        sweep(ttl)
                    except Exception:
                        log.exception("stale-snapshot sweep failed")
        except asyncio.CancelledError:
            return

    async def shutdown(self) -> None:
        """End all active sessions during server shutdown."""
        if self._orphan_reaper_task is not None:
            self._orphan_reaper_task.cancel()
            try:
                await self._orphan_reaper_task
            except asyncio.CancelledError:
                pass
            self._orphan_reaper_task = None
        for sid in list(self._sessions.keys()):
            await self.end_session(sid)
