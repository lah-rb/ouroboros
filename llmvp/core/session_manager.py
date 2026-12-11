"""Session Manager — memoryful inference sessions.

Each session pins a pool instance (or batched seat) for its lifetime. Two
turn-state mechanisms exist, selected by config: session_full_replay (the
safe default — re-prefill the token history from the pristine static
snapshot each turn) and resident_seq_cache (the production path — the
session appends to a live resident sequence, no re-prefill). The legacy
save_state/load_state per-turn snapshot splice was deleted 2026-07-30
(unreachable: config validation refuses session_full_replay: false; rap
sheet in dev/caching/CORPUS.md).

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
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Optional

from starlette.concurrency import run_in_threadpool

from core.interaction_logger import log_interaction
from inference.tokenizer import get_cached_tokenizer, tokenize_segments
from inference.repetition import DegenerateGenerationError
from formats.effort import request_effort
from formats.registry import get_renderer as _get_format_renderer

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


@dataclass
class TurnMark:
    """What it takes to take one session turn back (rewind_turn)."""

    turn_id: int
    pre_turn_pos: int  # KV length before the turn — the rollback boundary
    history_len: int  # len(token_history) before the turn (replay sessions)
    turn_count: int  # turn_count before the turn
    committed: bool = False
    dropped: bool = False  # rolled out at commit (an answerless turn)
    rewound: bool = False


@dataclass
class SessionState:
    """Internal state for an active memoryful session."""

    instance: Any  # Pinned pool instance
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
    # Full-replay mode (model.session_full_replay): the exact dynamic
    # token sequence of every completed turn (turn segments + generated
    # tokens), re-prefilled on top of the pristine static snapshot each
    # turn instead of save/load state surgery. A degenerate turn simply
    # never enters the history.
    token_history: list = field(default_factory=list)
    # Full-replay APPEND FAST PATH (2026-08-18). The replay stream is
    # append-only — turn N+1 is exactly turn N plus new tokens — so a session
    # whose KV still matches token_history can CONTINUE forward instead of
    # restoring the static snapshot and re-feeding everything. Measured on
    # qwen3.8 (memory_can_shift=False), dev/append_continuation_probe.py:
    # depth 8 → 6.3x fewer tokens fed, depth 24 → 17.4x (3.8x prefill wall),
    # needle recalled at both depths in both paths. `memory_can_shift` gates
    # REMOVAL and SHIFTING (seq_rm/seq_cp/windowing); continuing forward needs
    # neither, and the recurrent state after [0,N) is exactly what extends.
    # kv_dirty means the live KV may no longer match token_history — a
    # degenerate or abandoned turn left its span resident while the history
    # never took it. The AUTHORITY is the verified invariant (backend
    # session_kv_matches); the flag is the reason. Repair is a
    # restore-and-replay (the pool's turn rollback went 2026-12-11). A bare
    # n_tokens rewind is never a repair: on a hybrid
    # it leaves the recurrent state past the rewind and dies at the next decode.
    kv_dirty: bool = False
    # The session's flow key and preamble, recorded from start_session; the
    # session flow-fork that read them went with pool mode on 2026-12-11.
    # static_base is the resident head length to PRESERVE on windowing (it
    # was the flow head's when forked; 0 = the global static len).
    flow_key: Optional[str] = None
    flow_static_prefix: Optional[str] = None
    static_base: int = 0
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
    # A resident purge the memory refused: the live seq still holds a span no
    # turn committed, and there is no sound way back. Further turns raise
    # instead of decoding on it. (Only the pool's seq-0 purge could set it.)
    kv_lost: bool = False
    # What happened to the LAST turn at commit: its reasoning stripped, or —
    # no answer — rolled out. Both were the pool's turn rollback (removed
    # 2026-12-11) and stay False; the turn result still reports them.
    last_turn_stripped: bool = False
    last_turn_dropped: bool = False
    # Monotonic turn ids (every session_turn call, committed or not) and the
    # LAST turn's mark. A caller rewinds by id, so a blind "take back the last
    # turn" after a server-side drop can never erase the good turn before it.
    turn_seq: int = 0
    last_turn: Optional[TurnMark] = None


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
    floor = getattr(gen_cfg, "temperature_floor", None)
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
    ``session_temp_floor_after_turn`` (default 2 — the third turn
    onward) sample at no less than the floor. Shallow turns and plain
    completions keep the requested temperature untouched.
    """
    floor = getattr(gen_cfg, "session_temp_floor", None)
    if not floor:
        return requested
    after = getattr(gen_cfg, "session_temp_floor_after_turn", None)
    after = 2 if after is None else after
    if turn_count >= after and requested < floor:
        return float(floor)
    return requested


@dataclass
class SessionInfo:
    """Returned when a session is created."""

    session_id: str
    instance_index: int
    ttl_seconds: int


@dataclass
class SessionEvent:
    """Push notification for session lifecycle events."""

    session_id: str
    event_type: str  # "expired" | "closed" | "error"
    message: str


def _generate_session_id() -> str:
    return uuid.uuid4().hex[:16]


def _hand_thinking_to_tracker(raw: str, prefilled_think) -> None:
    """Give a finished turn's reasoning to the generation tracker (advisory:
    never a turn's failure). ``_strip_delimiter`` extracts it with the format's
    FSM and promotes it to the tracker's last-thinking field."""
    if not raw:
        return
    try:
        from core.inference import _strip_delimiter

        _strip_delimiter(raw, prefilled_think=prefilled_think)
    except Exception:  # noqa: BLE001
        log.debug("thinking hand-off to the tracker failed", exc_info=True)


class SessionManager:
    """Manages memoryful inference sessions.

    Each session pins a pool instance and maintains a per-turn
    KV cache state snapshot.
    """

    def __init__(self, backend: Any):
        self._backend = backend
        # Context auto-refresh straggler hook: the backend force-expires
        # sessions that outlive the refresh drain window through the normal
        # expiry path (listener event + end_session), not by yanking seats.
        setattr(backend, "_session_expirer", self.expire_all_sessions)
        self._sessions: dict[str, SessionState] = {}
        self._expiry_tasks: dict[str, asyncio.Task] = {}
        self._turn_transition_cache: str | None = None
        # Crash-proof backstop for the per-session TTL monitors (see _orphan_reaper).
        # Lazily started on the first session; reclaims a pinned instance even if a
        # monitor task dies, so a standard client kill (pkill) cannot leak it.
        self._orphan_reaper_task: Optional[asyncio.Task] = None

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    def get_session_ids(self) -> list[str]:
        return list(self._sessions.keys())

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

    def _get_turn_transition(self) -> str:
        """Get the tokens that close a previous assistant turn.

        Derived from the format schema — no template probing needed.
        The result is cached for the lifetime of the SessionManager.
        """
        if self._turn_transition_cache is not None:
            return self._turn_transition_cache

        config = self._backend.config
        renderer = _get_format_renderer(config.model.family)
        self._turn_transition_cache = renderer.render_turn_transition()
        log.info(
            "Session turn transition from schema: %r (%d chars)",
            self._turn_transition_cache[:60],
            len(self._turn_transition_cache),
        )
        return self._turn_transition_cache

    def _generation_guard(self):
        """The backend's GPU-work guard, or a no-op for backends/fakes
        that don't implement it (e.g. test doubles).

        Session state operations (load_state/save_state) and turns are
        GPU work — they must never run concurrently with a JIT scaling
        operation's spawn/warm-up/teardown.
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
        """Acquire instance, save initial state, return session info.

        ``flow_key`` + ``static_prefix`` are accepted and recorded on the
        session; nothing reads them since the session flow-fork went with pool
        mode (2026-12-11): every session prefills its own preamble.

        ``from_snapshot`` forks the new session from a pinned snapshot (see
        session_snapshot): hot = seq_cp (~zero prefill), cold/replay = re-
        prefill from the registry's token list. turn_count is seeded from the
        snapshot so the first turn renders the turn transition — the captured
        KV holds a CLOSED prior turn. Unknown key raises KeyError before any
        state is touched.

        ``persona`` leases the pool slot carrying that persona's SOUL
        (multi-persona pooling; session-scoped — the whole session speaks as
        that persona). None → the default persona's slot.
        """
        snap_entry = None
        if from_snapshot:
            registry = getattr(self._backend, "_snap_registry", {})
            snap_entry = registry[from_snapshot]  # KeyError = unknown snapshot

        try:
            instance = await self._backend.acquire_instance(persona=persona)
        except TypeError:
            # Backend double without persona routing (tests) — legacy path.
            instance = await self._backend.acquire_instance()
        if hasattr(instance, "pinned"):
            # Batched seat: mark it session-pinned so the engine's
            # KV-pressure ladder never evicts a live session's seq.
            instance.pinned = True
        session_id = _generate_session_id()

        # Resident-live sessions keep seq 0 live across turns (acquire_instance
        # already forked the pristine static onto it); full-replay sessions
        # restore the pristine static and re-prefill history per turn. Neither
        # takes an initial snapshot — the legacy save_state splice (and its
        # multi-GB per-session save_state here) was deleted 2026-07-30; the
        # validator refuses session_full_replay: false, so no loadable config
        # can reach that path.
        resident = bool(getattr(self._backend, "_resident_active", False))

        session = SessionState(
            instance=instance,
            ttl=ttl_seconds,
            created_at=time.monotonic(),
            last_turn_at=time.monotonic(),
            flow_key=flow_key,
            flow_static_prefix=static_prefix,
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
            instance_index=0,  # We don't expose internal index
            ttl_seconds=ttl_seconds,
        )

    async def session_turn(
        self,
        session_id: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        grammar: str | None = None,
        raw: bool = False,
        reasoning: str | None = None,
        sampling_overrides: dict | None = None,
        effort: int | None = None,
    ) -> AsyncGenerator[str, None]:
        """Execute a turn within a memoryful session (streaming).

        ``effort`` (0-100; ``reasoning`` is its DEPRECATED alias) is THIS
        turn's think gate, and triggers the reasoning HEAD-SWAP for a non-flow
        session (backend.reasoning_head_swap): at turn 0 the head its resolved
        point renders is forked onto the live seq; later turns SPLICE the head
        span. No-op unless enabled + a line other than the installed one.
        None = the config's default_effort, for the gate AND the head: at turn
        0 acquire's fork already holds the default head; later turns splice
        back to it (2026-12-04; it used to mean "no head swap", which left a
        sticky head under a default gate). On a gated family a non-thinking
        point keeps the current head and the gate closes the turn (until
        2026-12-04 gate families never swapped heads in a session at all).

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
        effort = request_effort(effort, reasoning)  # raises on an invalid value
        session = self._sessions.get(session_id)
        if session is None:
            log.error(
                "❌ Session %s not found (active sessions: %s)",
                session_id,
                list(self._sessions.keys()),
            )
            raise ValueError(f"Session {session_id} not found")

        instance = session.instance
        if session.kv_lost:
            raise RuntimeError(
                f"Session {session_id} lost its KV (a resident purge was refused "
                "by the memory) — end it and start a new session"
            )

        # The entire turn — KV-base restore, generation, reasoning strip —
        # is one continuous span of GPU work. Hold ONE
        # generation guard around all of it (the backend's generate
        # wrapper re-enters the guard; nested entries are counter-only)
        # so a JIT scaling operation can neither interleave with the
        # turn nor start mid-turn.
        #
        # _turn_in_flight rides the same span so the TTL monitor cannot reap
        # this session while the turn it is waiting on is still decoding.
        async with self._generation_guard(), self._turn_in_flight(session):
            # Bound to the backend this manager serves, not the global —
            # correct by construction across model swaps (Phase 2a).
            config = self._backend.config
            # Two session strategies remain (the legacy save_state/load_state
            # per-turn splice was deleted 2026-07-30 — the validator refuses
            # session_full_replay: false, so no loadable config reached it;
            # its rap sheet lives in dev/caching/CORPUS.md).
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
            # A cold snapshot fork on a batched seat (start_session) seeded a
            # history the seat does not hold: this turn prefills it ahead of
            # its own tokens, onto the bare static head -- anything an earlier,
            # unfinished attempt left above the head is dropped first. Cleared
            # when the turn commits; until then every turn starts over.
            replay_history: list = []
            if resident and session.kv_dirty and session.token_history:
                replay_history = list(session.token_history)
                await run_in_threadpool(instance.purge_to, int(instance.static_len))
            if resident:
                if getattr(self._backend, "_reasoning_head_swap", False):
                    # THE HEAD FOLLOWS THE TURN (2026-12-04, option (e) of
                    # dev/effort_line/HEAD_SWAP.md). A turn without an effort
                    # renders its gate at default_effort (below), so its head
                    # must be the default point's too. Until then this branch
                    # ran only `elif effort is not None`: such a turn kept
                    # whatever head the last effort left — after a turn-0 off
                    # head, an open gate on a head that cannot think, the
                    # 2026-08-21 gemma failure (0 thoughts in 117 calls).
                    # A gated family's non-thinking point keeps the current
                    # head and lets the gate close the turn (option (b), in
                    # the backend). `is not None`: effort 0 is a request.
                    if session.turn_count == 0:
                        # Reasoning HEAD-SWAP: override acquire's default-static
                        # fork with the requested point's pinned head. Whole-seq
                        # install is sound only before any turn sits above the
                        # head. Without an effort there is nothing to do: the
                        # fork already holds the default point's head.
                        if effort is not None:
                            await run_in_threadpool(
                                self._backend._install_reasoning_head,
                                instance,
                                effort,
                            )
                    else:
                        # Mid-session: SPLICE only the head span, body stays live —
                        # the adaptive router's per-turn actuator. effort None
                        # resolves to the default point: a splice back to the
                        # default head, a no-op when it is already installed.
                        await run_in_threadpool(
                            self._backend._splice_reasoning_head, instance, effort
                        )
                pre_turn_pos = int(getattr(instance, "n_tokens", 0) or 0)
            else:
                # Append fast path: continue from the live KV when it still
                # holds exactly [persona static] + token_history — VERIFIED, not
                # remembered (see backend.session_kv_matches). (append_ok is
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
                    await self._restore_replay_static(instance)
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
            gen_cfg = getattr(config, "generation", None)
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
            segments += renderer.render_generation_prompt_segments(effort)

            tokenizer = get_cached_tokenizer()
            turn_tokens = tokenize_segments(tokenizer, segments)
            turn_only = turn_tokens
            if not resident and not append_ok:
                # Full replay: re-prefill everything this session has ever
                # evaluated, then this turn — identical token stream to
                # what the KV would have held under state splicing, rebuilt
                # exactly. (Resident keeps the KV live, so it appends
                # turn_only only; the append fast path above does the same
                # for full-replay sessions whose KV is still trustworthy.)
                turn_tokens = list(session.token_history) + turn_only
            elif replay_history:
                turn_tokens = replay_history + turn_only

            # Resident windowing: if this turn + its generation won't fit in the
            # context, slide the window (drop the oldest turns, keep the static
            # head + recent turns) instead of letting the backend raise at the
            # context-window guard. Update pre_turn_pos so a degenerate purge
            # targets the post-window position.
            if resident:
                n_ctx = int(getattr(instance, "_n_ctx", 0) or 0)
                # Preserve the session's actual resident head — the flow head when a
                # flow-fork session pinned one, else the global static — so windowing
                # never shaves off the agent preamble.
                n_keep = int(
                    session.static_base
                    or getattr(self._backend, "_resident_static_len", 0)
                    or 0
                )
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
                    pre_turn_pos = await run_in_threadpool(
                        self._backend._window_resident_seq, instance, n_keep
                    )
            # The replayed history is part of the session, not of this turn: a
            # degenerate purge or a rewind of this turn keeps it.
            pre_turn_pos += len(replay_history)

            # Build generation kwargs
            gen_kwargs = {}
            if grammar:
                gen_kwargs["grammar"] = grammar

            # Session-mode stops. NOTE: these do NOT include the fake-
            # assistant-turn opener — stopping on <|start|>assistant cut the
            # legitimate analysis→final reopen mid-turn (the e75 46%-empty
            # regression; see renderer.stop_tokens' design note). Post-answer
            # rambling (the a7ff pathology: the model chains fake turns after
            # its final answer) is instead neutralized at extraction by the
            # FSM labeller's single_turn seal (first non-empty content phase
            # wins), with the repetition guard as the backstop when a ramble
            # degenerates (astropy-2 runaway capture 20260703T152322).
            gen_kwargs["stop_texts"] = renderer.stop_tokens(mode="session")

            # turn_tokens are PURELY incremental — the restored KV already holds
            # the static prefix + prior turns. Without this flag the backend's
            # completion-path slice skipped the first n_static tokens of the TURN
            # whenever the turn was longer than the static prefix, silently
            # amputating the prompt head (the model saw only the tail).
            gen_kwargs["static_in_prompt"] = False

            # Think-hold: when THIS turn's genprompt prefills the think opener
            # on a family that treats the opener as advisory (laguna), ban the
            # close tag for the first N tokens so the model commits to the
            # thinking branch instead of closing under persona pressure. See
            # inference/think_hold.py; no-op for every other family/level.
            from inference.think_hold import resolve_think_hold_kwargs

            _hold = resolve_think_hold_kwargs(renderer, get_cached_tokenizer(), effort)
            if _hold:
                gen_kwargs["think_hold"] = _hold

            # Think-shut, its mirror: when THIS turn's genprompt opens no
            # thought on a family that declares the ban, the close tag cannot
            # be sampled until the model opens one. See
            # inference/think_shut.py; no-op for every other family/level.
            from inference.think_shut import resolve_think_shut_kwargs

            _shut = resolve_think_shut_kwargs(renderer, get_cached_tokenizer(), effort)
            if _shut:
                gen_kwargs["think_shut"] = _shut

            # We already hold this turn's generation guard — the wrapper's
            # own guard entry must only balance the counter, not re-wait
            # the scaling gate (deadlock against a draining scaler).
            gen_kwargs["_nested_guard"] = True

            # Publish WHOSE generation this is on the health endpoint. The
            # session id is the natural identity: turns are sequential and only
            # this session's driver issues them, so "session X is generating"
            # unambiguously means "the caller polling for session X". Without
            # it, a client polling health during its own turn cannot tell its
            # numbers from another seat's — which is how six requests were
            # cancelled by an orphan's token count on 2026-07-28.
            gen_kwargs["request_id"] = session_id

            # Degeneration-retry recipe (session_turn_complete): per-request
            # Llama.generate sampling overrides, merged over the config
            # defaults in the backend.
            if sampling_overrides:
                gen_kwargs["sampling_overrides"] = dict(sampling_overrides)

            # A replay session's turn boundary is the KV right before this
            # turn's prompt. (The turn checkpoint taken there for a rollback
            # went with pool mode on 2026-12-11; stripped / dropped stay False.)
            session.last_turn_dropped = False
            session.last_turn_stripped = False
            if not resident and hasattr(self._backend, "session_base_len"):
                pre_turn_pos = self._backend.session_base_len(instance) + len(
                    session.token_history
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

            # Generate (KV cache has full prior context from load_state). If the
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
                    **gen_kwargs,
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
                _hand_thinking_to_tracker(
                    "".join(generated_parts),
                    getattr(session, "last_prefilled_think", None),
                )

                if resident:
                    if replay_history:  # the seat holds it now (see above)
                        session.token_history = []
                        session.kv_dirty = False
                    # Resident-live: the KV stays live on the seat — NO
                    # token_history. (The in-place prior-turn CoT strip went
                    # with pool mode on 2026-12-11.)
                else:
                    # Full replay — commit EXACTLY what the live KV now holds.
                    # See _commit_replay_turn.
                    await self._commit_replay_turn(
                        session_id,
                        session,
                        instance,
                        turn_only,
                        "".join(generated_parts),
                        pre_turn_pos,
                        config,
                    )
                session.last_assistant_text = "".join(generated_parts)
                session.last_turn_at = time.monotonic()
                if not session.last_turn_dropped:
                    session.turn_count += 1
                mark.committed = True
                mark.dropped = session.last_turn_dropped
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
                    if replay_history:
                        # A verdict on sampled tokens: the replayed history
                        # was prefilled, and the purge kept it.
                        session.token_history = []
                        session.kv_dirty = False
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
                # the (clean) history once, then resumes appending.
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
                # Fatal decode (llama_decode -3/-2): the backend marked the
                # instance — its Metal backend is LATCHED and cannot decode
                # again until the context is rebuilt, which also destroys this
                # session's live KV. A pinned session never reaches
                # release_instance, so heal HERE: end the session (release →
                # targeted context refresh → slot rejoins the pool healthy).
                # The caller gets the error + a dead session; a NEW session on
                # this slot works immediately. One turn lost, not the slot.
                if getattr(instance, "_needs_context_refresh", False):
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

    def _replay_kv_matches(self, instance: Any, session: SessionState) -> bool:
        """Whether a replay session's live KV is [persona static] + history.

        Backend doubles without the invariant fall back to the old heuristic
        (non-empty KV and no dirty flag)."""
        check = getattr(self._backend, "session_kv_matches", None)
        if check is None:
            return (
                int(getattr(instance, "n_tokens", 0) or 0) > 0 and not session.kv_dirty
            )
        return bool(check(instance, session.token_history))

    async def _restore_replay_static(self, instance: Any) -> None:
        """Restore the instance's own persona static (see
        backend.restore_session_static); doubles without it reset the
        instance (the pool's static state blob went 2026-12-11)."""
        restore = getattr(self._backend, "restore_session_static", None)
        if restore is not None:
            await run_in_threadpool(restore, instance)
            return
        await run_in_threadpool(instance.reset)

    async def _commit_replay_turn(
        self,
        session_id: str,
        session: SessionState,
        instance: Any,
        turn_only: list,
        raw: str,
        pre_turn_pos: int,
        config: Any,
    ) -> None:
        """Commit a finished replay turn to token_history — as whatever the
        live KV now holds: the turn's prompt and the generated ids the KV
        took (_generated_in_kv). (The pool's turn checkpoint, which let an
        answerless turn be rolled out and a reasoning turn be stripped, went
        with pool mode on 2026-12-11.)
        """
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

    async def session_turn_complete(
        self,
        session_id: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        grammar: str | None = None,
        reasoning: str | None = None,
        effort: int | None = None,
    ) -> tuple[str, int, dict]:
        """Non-streaming session turn — returns full response.

        ``effort``: see session_turn (``reasoning`` is its DEPRECATED alias).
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
        effort = request_effort(effort, reasoning)  # raises on an invalid value
        raw_parts: list[str] = []
        gen_cfg = self._backend.config.generation
        attempt = 0
        while True:
            try:
                overrides = None
                turn_temp = temperature
                if attempt == 1:
                    # Recovery recipe: the vendor's own fix for the Qwen3
                    # endless-repetition failure (temp 1.0 + presence 1.5),
                    # with the penalty window widened so presence actually
                    # sees a paragraph-scale cycle. The degenerate span is gone
                    # before this re-drive decodes — purged in place (resident)
                    # or rolled back to the turn boundary at the retry's start
                    # (replay: a checkpoint restore, else a replay) — so the
                    # SAME turn re-runs on clean pre-turn state.
                    turn_temp = float(gen_cfg.degen_retry_temperature or 1.0)
                    overrides = {
                        "present_penalty": float(
                            gen_cfg.degen_retry_presence_penalty or 1.5
                        ),
                        "penalty_last_n": int(gen_cfg.penalty_last_n or 2048),
                    }
                async for chunk in self.session_turn(
                    session_id,
                    prompt,
                    max_tokens,
                    turn_temp,
                    grammar,
                    effort=effort,
                    sampling_overrides=overrides,
                ):
                    raw_parts.append(chunk)
                break
            except DegenerateGenerationError as e:
                if attempt >= 1 or not gen_cfg.degen_retry_enabled:
                    raise
                attempt += 1
                raw_parts.clear()
                log.warning(
                    "🔁 Session %s degenerate turn (%s) — retrying once at "
                    "recovery recipe (temp=%.2f, presence=%.2f, window=%d)",
                    session_id,
                    e.reason,
                    float(gen_cfg.degen_retry_temperature or 1.0),
                    float(gen_cfg.degen_retry_presence_penalty or 1.5),
                    int(gen_cfg.penalty_last_n or 2048),
                )

        raw_text = "".join(raw_parts)
        generated_tokens = len(raw_parts)

        # Cache-aware token telemetry from the session instance's per-request
        # stash (read-only). cached_prefix = full restored KV occupancy (static
        # + all prior turns — what the model skipped prefilling this turn);
        # fresh_prefill = the new turn's prefilled tokens. generated_tokens here
        # is the REAL completion count (vs the chunk-count proxy returned for
        # truncation). Empty when the instance didn't stash (degrades cleanly).
        _sess = self._sessions.get(session_id)
        _inst = getattr(_sess, "instance", None)
        _cached = int(getattr(_inst, "_last_kv_base", 0) or 0)
        _fresh = int(getattr(_inst, "_last_dynamic_len", 0) or 0)
        from core.generation_tracker import get_tracker

        _diag = get_tracker().get_last_diagnostics()
        cache = {
            "prompt_tokens": _cached + _fresh,
            "cached_prefix_tokens": _cached,
            "fresh_prefill_tokens": _fresh,
            "generated_tokens": len(
                getattr(_inst, "_last_completion_tokens", []) or []
            ),
            "cache_hit": bool(getattr(_inst, "_last_cache_hit", False)),
            "flow_key": str(getattr(_inst, "_last_flow_key", "") or ""),
            # Engine-side stop reason. A KV-pressure force-window ends the turn
            # BELOW max_tokens, so the caller's `tokens >= max_tokens` test
            # cannot see it and would read a severed turn as complete.
            "end_reason": str(getattr(_inst, "_last_end_reason", "") or ""),
            # The temperature the turn ACTUALLY sampled at (global floor,
            # session-depth floor and degenerate-retry recipe all applied).
            "temperature": getattr(_inst, "_last_temperature", None),
            # The budget the ENGINE enforced (min(max_tokens, context left)) and,
            # on a budget stop, which of the two bound — "context" means the
            # session itself ran out of window, not the caller's allowance.
            "effective_max": getattr(_inst, "_last_effective_max", None),
            "length_cause": str(getattr(_inst, "_last_length_cause", "") or ""),
            # Replay sessions with turn rollback: this turn's reasoning was
            # stripped from the context, or — it produced no answer — the whole
            # turn was rolled back out of it (and never entered history).
            "turn_stripped": bool(getattr(_sess, "last_turn_stripped", False)),
            "turn_dropped": bool(getattr(_sess, "last_turn_dropped", False)),
            # The id a caller passes to rewindSessionTurn to take this turn back.
            "turn_id": getattr(getattr(_sess, "last_turn", None), "turn_id", None),
            # THE EFFORT LINE: what the turn asked for and the point it got.
            "requested_effort": effort,
            "effort_point": _turn_effort_point(self._backend, effort),
            # Prefer the per-stream wall spans (batched seats stash them —
            # concurrency-accurate); the global tracker's single-generation
            # timing is only correct when one stream runs at a time (pool).
            # Mirrors run_completion; without this, batched SESSION turns
            # reported another stream's phase timing under concurrency.
            "prefill_ms": round(
                (
                    getattr(_inst, "_last_prefill_s", 0)
                    or _diag.get("eval_duration", 0)
                    or 0
                )
                * 1000,
                1,
            ),
            "decode_ms": round(
                (
                    getattr(_inst, "_last_decode_s", 0)
                    or _diag.get("generation_duration", 0)
                    or 0
                )
                * 1000,
                1,
            ),
        }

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
            text = raw_text.strip()
            return text, generated_tokens, cache

        # FSM-based delimiter stripping on the full raw output.
        # The FSM labels each atom as D/T/C/E based on current phase
        # and extracts only the content phase. Thinking is forwarded to
        # the GenerationTracker side-channel.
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

        # Truncation flag — distinguishes "empty response because the model
        # chose to say nothing" from "empty response because the budget ran
        # out mid-analysis and the FSM stripped the unfinished reasoning".
        # The chunk count against max_tokens is only HALF the test: the
        # engine's budget is min(max_tokens, context remaining), so a turn cut
        # at the context ceiling stops far below max_tokens and only the
        # engine's end_reason can say so (2026-09-22: 78,120 of 262,144, logged
        # untruncated, and its unfinished thinking was mined for a file).
        truncated = generated_tokens >= max_tokens or cache["end_reason"] in (
            "length",
            "kv_pressure_truncated",
        )
        cache["truncated"] = truncated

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

        _think = (get_tracker().get_thinking() or {}).get("content", "") or ""
        _extra = {
            "raw_text": raw_text,
            "raw_length": len(raw_text),
            "extracted_length": len(text),
            "generated_tokens": generated_tokens,
            "max_tokens": max_tokens,
            "truncated": truncated,
            "end_reason": cache["end_reason"],
            "effective_max": cache["effective_max"],
            "length_cause": cache["length_cause"],
            "turn_stripped": cache["turn_stripped"],
            "turn_dropped": cache["turn_dropped"],
            "delimiter_configured": bool(delim),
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
        )

        return text, generated_tokens, cache

    async def rewind_turn(self, session_id: str, turn_id: int) -> dict:
        """Take the session's LAST turn back, by id — one level of undo.

        Replay sessions truncate the history and the next turn replays it.
        Resident sessions purge the turn's span from the seat. A dropped or
        already-rewound turn is "already_absent" — nothing to take back.
        Refused while a turn is generating, and for any id but the last."""
        session = self._sessions.get(session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found")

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
        if mark.dropped or mark.rewound or not mark.committed:
            return result(True, "already_absent")

        instance = session.instance
        resident = bool(getattr(self._backend, "_resident_active", False))
        async with self._generation_guard():
            if resident:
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
            raise KeyError(f"unknown session {session_id}")
        resident = bool(getattr(self._backend, "_resident_active", False))
        if resident and session.kv_dirty and session.token_history:
            # A cold batched fork whose history no turn has prefilled yet
            # (start_session): the seat holds the static head alone, and a pin
            # of it would be a snapshot without its content.
            raise RuntimeError(
                f"session {session_id} was forked from a cold snapshot and has not "
                "run a turn yet — snapshot it after its first turn"
            )
        async with self._generation_guard():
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

        # Release instance back to pool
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
        standard client kill (pkill) can never permanently wedge the pool.

        Reclaim-safe: 2x TTL (>= 240s) far exceeds any single generation (tens of
        seconds), and it additionally skips the sweep whenever the backend reports an
        active generation, so it never releases an instance that is mid-decode.
        """
        try:
            while True:
                await asyncio.sleep(60)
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
                        ttl = float(
                            getattr(
                                self._backend.config.model,
                                "session_snapshot_ttl_s",
                                7200,
                            )
                            or 0
                        )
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
