#!/usr/bin/env python3
"""
Llama.cpp Backend Implementation

One context serves every stream: the batched decode engine
(inference/batched_engine.py) decodes N working sequences per step.
Private vision contexts share the primary's weights. (Pool decode mode
-- N contexts, JIT scaling -- was removed on 2026-12-11.)
"""

import asyncio
import contextlib
import ctypes
import dataclasses
import logging
from core.config import resolve_working_seats
import os
import time
from collections import OrderedDict
from typing import Any, AsyncGenerator, Dict, Iterator, List, Optional, Tuple

import anyio
import numpy as np

from starlette.concurrency import run_in_threadpool

from .base import BaseBackend, BackendCapabilities
from inference import chaos
from inference.head_graft import (
    DEFAULT_WINDOW as GRAFT_DEFAULT_WINDOW,
    GraftPlan,
    build_grafted_head,
    plan_graft,
)
from inference.llama_compat import (
    KV_ROWS_DISABLE,
    apply_kv_rows,
    bundle_lib_dir,
    kv_rows_known,
    soft_reset,
)
from inference.repetition import DegenerateGenerationError, RepetitionGuard
from inference.decode_constants import BUFFER_MODE_MAX_TOKENS, END_LENGTH
from inference.token_pipeline import TokenPipeline, build_capture_meta

log = logging.getLogger("llm-mvp")

# The seq a head is evaluated on before it is copied onto its band seq
# (_pin_batched_heads): seq 0, idle at warmup and at a rebuild. Defined in
# inference/seq_layout.py (the pool band layout) until that went with pool
# mode on 2026-12-11.
SEQ_WORKING = 0


# The binding's automatic hybrid checkpoint FIFO (Llama(ctx_checkpoints=...)).
# Zero disables every save site — see the comment at the Llama() call in
# _create_primary_instance for why nothing here would ever read them.
_FORK_CTX_CHECKPOINTS = 0


@dataclasses.dataclass
class InstanceMeta:
    """Per-instance lifecycle metadata for LRU reaping and health output."""

    created_at: float
    last_released_at: float
    warmup_seconds: float = 0.0
    is_primary: bool = False


# ── ggml/llama.cpp native log forwarding ──────────────────────────────
# verbose=False installs a NULL llama.cpp log callback, which SWALLOWS the
# Metal backend's own error lines — including `command buffer failed with
# status 5 (Insufficient Memory)` and the sticky-latch notice `backend is in
# error state from a previous command buffer failure` that explain every
# llama_decode -3. Forward native logs into our logger instead so production
# is never blind to the first failure of an episode. Module-level refs keep
# the ctypes callback alive (GC'd callbacks segfault the C side).
_GGML_LOG_LEVELS = {2: logging.INFO, 3: logging.WARNING, 4: logging.ERROR}
_ggml_log_cb = None  # ctypes CFUNCTYPE ref — MUST outlive the process
_ggml_line_buf: dict = {"buf": ""}

# Fraction of physical memory a KV+weights allocation may claim.
#
# MEASURED, on four models across three architectures and four quants
# (2026-07-29, `--probe-context`). Each was walked to the largest n_ctx that
# would load AND decode, then its weights + live KV expressed as a fraction of
# the 137.4GB physical:
#
#     gemma-4-31b       119.7GB   0.871      dense, Q4_K_XL
#     laguna-poolside   120.6GB   0.878      MoE, Q4_K_M
#     step-3.7-flash    120.8GB   0.879      MoE, IQ4_XS
#
# Three architectures landing inside 0.008 of each other is a real constant,
# not a coincidence, and 0.87 sits at or just below the lowest of them.
#
# The first value here was 0.90, inferred from a single crash (a computed
# 143.7GB against 137.4 physical hard rebooted the machine). That was too
# generous by exactly the margin the probes then found: every opening rung
# computed at 0.90 FAILED, on all four models, by 6-10%.
_PHYSICAL_SAFETY_FRACTION = float(os.environ.get("OURO_PHYSICAL_SAFETY", "0.87"))


def _physical_memory_gb() -> float:
    """Physical RAM in DECIMAL GB — the same units _kv_preflight compares in.

    Sizing a budget from the binary figure lands ~7% short, which on this
    machine is larger than the entire margin between a clean load and a reboot.
    """
    try:
        import psutil

        return psutil.virtual_memory().total / 1e9
    except Exception:  # noqa: BLE001 — fall back rather than skip the guard
        try:
            import subprocess

            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return int(out.stdout.strip()) / 1e9
        except Exception:  # noqa: BLE001
            # Unknown physical memory must not silently disable the ceiling.
            # 128GB is this fleet's floor; a wrong-but-present bound beats none.
            log.warning(
                "⚠️ could not read physical memory — KV preflight "
                "ceiling assuming 128GB"
            )
            return 128.0


def _install_ggml_log_forwarding() -> None:
    global _ggml_log_cb
    if _ggml_log_cb is not None:
        return  # once per process
    import ctypes

    from inference.llama_compat import binding_note, is_ouro

    note = binding_note()
    note = f"; {note}" if note else ""

    def _cb(level: int, text: bytes, _user_data) -> None:
        try:
            frag = (text or b"").decode("utf-8", errors="replace")
            _ggml_line_buf["buf"] += frag
            while "\n" in _ggml_line_buf["buf"]:
                line, _ggml_line_buf["buf"] = _ggml_line_buf["buf"].split("\n", 1)
                if line.strip():
                    # CONT fragments arrive as level 5 — the buffered line's
                    # severity rides on the level of its final fragment; treat
                    # unknown levels as DEBUG so noise stays out of prod logs.
                    log.log(
                        _GGML_LOG_LEVELS.get(level, logging.DEBUG),
                        "ggml: %s",
                        line.strip(),
                    )
        except Exception:  # noqa: BLE001 — a log hook must never throw into C
            pass

    if is_ouro():
        from inference.llama_compat import ouro_module

        _ggml_log_cb = _cb
        bundle = ouro_module().loaded()
        bundle.set_log(
            lambda level, text: _cb(level, text.encode("utf-8", errors="replace"), None)
        )
        log.info("🔎 ggml native log forwarding installed (ouro_llama)")
        # Which llama.cpp this process runs: a config that names no bundle
        # takes the machine's default, so the answer is not in the config.
        man = getattr(bundle, "manifest", None) or {}
        log.info(
            "🧩 llama.cpp binding: ouro_llama, bundle %s (%s @ %s, built %s%s)",
            getattr(getattr(bundle, "path", None), "name", "?"),
            man.get("tree", "?"),
            str(man.get("commit", "?"))[:12],
            man.get("built", "?"),
            note,
        )
        return
    import llama_cpp

    _ggml_log_cb = llama_cpp.ggml_log_callback(_cb)
    llama_cpp.llama_log_set(_ggml_log_cb, ctypes.c_void_p(0))
    log.info("🔎 ggml native log forwarding installed (llama_log_set)")
    log.info(
        "🧩 llama.cpp binding: the llama-cpp-python fork %s (model.llama_backend fork%s)",
        getattr(llama_cpp, "__version__", "?"),
        note,
    )


def _pool_cells(allocation: int, seq_window: int) -> int:
    """The cells a batched engine's streams SHARE: the per-seq window llama.cpp
    reports (under kv_unified it IS the whole allocation; split, a seq can
    never reach past its own share), else the allocation. Never clamped by
    model_max_context -- that bounds ONE stream, not the pool (2026-10-12:
    the clamp shrank muse's 327,680-cell pool to 131,072 in admission)."""
    return int(seq_window or allocation or 0)


class LlamaCppBackend(BaseBackend):
    """
    Llama.cpp backend implementation (the ouro_llama bindings, or the
    llama-cpp-python fork until it is dropped).

    One primary ``Llama`` instance loads the model weights and owns the
    ONE context the batched decode engine runs every seat on (ONE
    context, N working seqs, one llama_decode per step — the
    llama-server slot pattern; see inference/batched_engine.py). Private
    vision contexts share the same weights. Hybrid/recurrent models run
    the restricted profile (model.hybrid_batched).
    """

    def __init__(self, config: Any):
        self._primary_instance: Any = None  # Owns the model weights
        self._pool_queue: Optional[asyncio.Queue] = None
        self._pool_size = resolve_working_seats(config.resources)
        self._engine: Any = None  # the BatchedEngine (initialize)
        # DFlash drafter (inference/speculative_dflash) when the config asks
        # for model.speculative_type: dflash; attached to the batched context.
        self._spec: Any = None
        self._engine_seats: List[Any] = []  # SeqSlot seats (batched mode)
        self._batched_map: Any = None  # memoized SeqMap (batched mode)
        self._all_instances: List[Any] = []  # For shutdown cleanup
        # The mtmd vision instance, built on first vision request. NOT in
        # _all_instances and NOT in any queue — it must never be handed out as
        # a pool slot (see _create_vision_instance for why that would silently
        # corrupt the text path's KV bands). Shutdown closes it explicitly.
        self._vision_instance: Optional[Any] = None
        # The vision POOL: N private single-seq contexts, checked out one
        # owner at a time. None until the first vision request builds it.
        self._vision_instances: list = []
        self._vision_pool: Optional[asyncio.Queue] = None
        self._llama_module = None
        self._tokenizer = None
        # Hybrid/recurrent model support
        self._is_hybrid = False
        self._swa_window = 0  # windowed sliding-window caches (initialize)
        # Idle-instance queues per persona. "default" aliases _pool_queue so
        # every legacy path keeps working; named personas get their own queue
        # and acquire_instance(persona=...) routes to it.
        self._persona_queues: Dict[str, asyncio.Queue] = {}
        # (The M8 save_state-blob flow cache — self._flow_states — was deleted
        # 2026-07-30; the seq-ops mechanisms below are the only flow caches.)
        # Resident in-context sequence cache (opt-in: config.model.resident_seq_cache).
        # When active, the pristine static prefix lives on SEQ_STATIC and is forked
        # (memory_seq_cp) onto SEQ_WORKING=0 per request instead of load_state'd from a
        # blob. _resident_active is set in initialize() after the can_shift gate (forced
        # off for pure-recurrent models, which lack memory_can_shift()).
        self._resident_requested = bool(
            getattr(getattr(config, "model", None), "resident_seq_cache", False)
        )
        self._resident_active = False
        # Whether the ARCH can host the resident cache, asked at load whether or
        # not we requested it. None = not yet asked / unaskable.
        #
        # WHY UNCONDITIONALLY: the can_shift gate below used to run only when
        # resident was REQUESTED, so a config with resident_seq_cache: false
        # produced no evidence either way and the answer stayed unknown. hy3 sat
        # in that state through a full tier arm, paying O(n^2) session re-prefill
        # (60.8% of run wall at 58min) while nobody could say whether the flat
        # path was even available to it. An unasked question is not a measurement.
        self._session_can_shift: Optional[bool] = None
        self._resident_static_len = 0
        self._resident_static_tokens: List[int] = []
        # The stateless flow band's size (flow_kv_cache_max): each flow's
        # [static + flow head] pinned on a band seq of the batched seq map.
        self._flow_hot_set = int(
            getattr(getattr(config, "model", None), "flow_kv_cache_max", 8) or 8
        )
        # Health/degradation counters (cumulative for the server's lifetime),
        # surfaced via get_health_status for long-run monitoring. Flow-cache
        # churn + fallbacks indicate KV-cache pressure/instability; runaway
        # captures indicate generation pathologies. A rising fallback rate on a
        # box under memory pressure is the signature of the Apple-Silicon
        # unified-memory KV/weight eviction failure mode.
        self._h_flow_builds = 0
        self._h_flow_hits = 0
        self._h_flow_evicts = 0
        self._h_flow_fallbacks = 0
        self._h_runaway_captures = 0
        # Fatal decode failures (llama_decode -3/-2 — the Metal error latch)
        # and the targeted context-refresh heals that recover the slot.
        self._h_decode_failures = 0
        self._h_latch_heals = 0
        # CONSECUTIVE fatal decodes that a context rebuild did NOT fix. This is
        # the number that distinguishes a healable fault from an unservable
        # configuration, and it is the crash predictor.
        #
        # -3 has several causes and most of them heal: SWA-boundary corruption
        # on a pinned prefix, save_state churn, a one-off command-buffer
        # failure. A context rebuild clears the latch, work
        # resumes. Killing on the FIRST -3 would take the server down for
        # conditions it currently recovers from.
        #
        # What does NOT heal is a configuration whose decode cannot fit. On
        # 2026-07-28 the Hy3 ladder saw exactly that at n_ctx 49152 and 65536 —
        # both loaded, both reported healthy, both failed EVERY decode with -3 —
        # and the next rung up rebooted the machine while holding 108 GB of
        # weights. A heal-then-fail-again loop is that state, and it is a
        # LEADING indicator: it appeared two rungs before the crash, while the
        # machine was still entirely healthy.
        self._consecutive_unhealed_decode_failures = 0
        self._unservable = False
        # Harmony final-channel dynamic stop (see inference/final_channel_stop):
        # how many session turns ended at a non-empty final close rather than the
        # (history-form-shadowed) <|return|>. Non-zero confirms the stop is doing
        # real work; a spike alongside short turns would flag premature firing.
        self._h_final_channel_stops = 0
        # In-process context-refresh accounting. The vanilla-compare verdict proved
        # the long-run output rot ("souring": the model emits short JSON action-stubs
        # instead of full files) is LLMVP-PROCESS-level — it clears with a fresh
        # llama.cpp context but NOT with a process/machine reboot, and it accumulates
        # by inference VOLUME (~200 forks in observation). _requests_since_refresh
        # drives the periodic refresh; _context_refreshes is the cumulative count.
        self._h_context_refreshes = 0
        self._h_requests_since_refresh = 0
        # Semi-permanent session snapshots (config.model.session_snapshot_max).
        # Registry is backend-level (survives session end; refresh demotes hot →
        # cold in ONE place): key -> {dyn_tokens, static_len, turn_count,
        # created_at, resident}. Hot presence is per-instance (inst._snap_seqs).
        self._snapshot_max = int(
            getattr(getattr(config, "model", None), "session_snapshot_max", 2) or 0
        )
        self._snap_registry: "OrderedDict[str, dict]" = OrderedDict()
        # Batched snapshot band: key -> snapshot seq id on the single context.
        # (Pool mode uses per-instance inst._snap_seqs instead.)
        self._batched_snap_seqs: Dict[str, int] = {}
        self._h_snapshot_rebuilds = 0
        # Per-request reasoning HEAD-SWAP (config.model.reasoning_head_swap). Pin a
        # system head per distinct effort-point LINE on a band ABOVE the
        # snapshot band; a session turn carrying `effort` forks the head its
        # point renders onto the live seq at turn 0, and later turns splice
        # the head span (a turn without an effort back to the default point's
        # head since 2026-12-04, see the gate note below). Family-general since
        # 2026-08-16 (muse-glimmer was the first port beyond harmony — its
        # Reasoning-strength line lives in the cached system head, the same
        # slot harmony swaps). The default point (default_effort; it was
        # thinking_mode's level) reuses SEQ_STATIC, so only the OTHER lines get
        # a pinned head. Per-instance presence (_reasoning_seqs).
        #
        # THE EFFORT LINE (2026-12-04): every key below is a resolved point's
        # LINE TEXT, from formats/effort.resolve_effort — the same resolution
        # the renderer, the gate and vision use. Pins were already deduped by
        # rendered text (a BIMODAL family collapses: Gemma-4's two points,
        # one extra head); keying by the text too retires the name lookups
        # whose mismatch was the 2026-08-03 gemma silent-off bug (see
        # _reasoning_head_source).
        _model_cfg = getattr(config, "model", None)
        _fam = getattr(_model_cfg, "family", "") or ""
        self._effort_schema = None
        try:
            from formats.registry import get_renderer as _get_renderer

            self._effort_schema = _get_renderer(_fam).s
        except Exception:  # noqa: BLE001 — a missing/invalid spec just means no dial
            self._effort_schema = None
        # line text -> a representative effort that resolves to it (the
        # point's `at`), in point order: what the warmup builds each head at.
        self._reasoning_pins: Dict[str, int] = {}
        self._reasoning_default_line: str = ""
        # Lines that only NON-thinking points render (gemma's padded off
        # line, hy3's no_think, qwen38's empty sentence). A line a thinking
        # point also renders is not quiet: chatml's off point reuses "low",
        # and that head thinks whenever the gate opens. Read by the edge
        # warning in _warn_thinking_lost.
        self._reasoning_quiet_lines: set = set()
        _distinct_lines: set = set()
        _gated = False
        _slot = False
        if self._effort_schema is not None and getattr(
            self._effort_schema, "effort", None
        ):
            from formats.effort import effective_spec, resolve_effort

            try:
                self._reasoning_default_line = resolve_effort(
                    self._effort_schema, None, model_cfg=_model_cfg
                ).line
                _spec = effective_spec(self._effort_schema, _model_cfg)
                _quiet: set = set()
                _thinking: set = set()
                for _pt in _spec.points:
                    _res = resolve_effort(
                        self._effort_schema, _pt.at, model_cfg=_model_cfg
                    )
                    _line = _res.line
                    _distinct_lines.add(_line)
                    (_thinking if _res.think else _quiet).add(_line)
                    if _line != self._reasoning_default_line:
                        self._reasoning_pins.setdefault(_line, _pt.at)
                self._reasoning_quiet_lines = _quiet - _thinking
                _gated = bool(_spec.gated)
                _slot = bool(self._effort_schema.effort_slot)
            except Exception as exc:  # noqa: BLE001 — a bad config: no head-swap
                log.warning("effort points unresolvable (%s) — head-swap off", exc)
                self._reasoning_pins = {}
                self._reasoning_quiet_lines = set()
                _distinct_lines = set()
        # The pinned lines, in point order — the seq map's reasoning band keys.
        self._reasoning_pin_levels = list(self._reasoning_pins)
        # Head-swap needs the reasoning steer to live in the CACHED system head:
        # a slot the line renders into (harmony's inline "Reasoning: <line>",
        # a reasoning_prefix, a post_system block) AND at least two distinct
        # lines. Until 2026-12-04 the test was "harmony, or a reasoning.levels
        # map" — which pinned identical heads for map families with no slot
        # (mimo2). The mid-session splice independently verifies equal head
        # length and refuses a mismatched swap, so a badly-padded line set
        # degrades to "no swap".
        self._reasoning_head_swap = (
            self._resident_requested
            and bool(getattr(_model_cfg, "reasoning_head_swap", False))
            and _slot
            and len(_distinct_lines) > 1
        )
        # GATE families (gemma, deepseek41, hy3, chatml, qwen38, ...): their
        # points disagree on `think` (EffortSpec.gated), so the PER-TURN
        # generation-prompt gate can close a turn whatever head sits above it.
        #
        # History. 2026-08-21 (gemma-4-31b gate arm): plan_interaction routes
        # explicit low at turn 0 of every session, and the arm produced 0 CoT
        # emissions in 117 calls where the 08-02 pre-head-swap arm thought 36
        # times. gemma's head carries the activation token itself, so a
        # session that baked the off head at turn 0 lost <|think|> for its
        # whole life. The fix then was a STAND-DOWN: on gate families,
        # sessions never swapped heads at all (install and splice returned
        # False), and only the gate moved per turn.
        #
        # 2026-12-04 (dev/effort_line/HEAD_SWAP.md, operator-approved options
        # (e) + (b)) replaced the stand-down. The cause was the STICKY head: a
        # turn without an effort kept whatever head the last effort left,
        # while its gate rendered at default_effort (session_manager spliced
        # only `elif effort is not None`). The stand-down cost per-turn depth
        # on families whose head only sets depth, and missed ungated families
        # with the same sticky head (muse, tekken). Now:
        #   (e) the head follows the turn — a session turn without an effort
        #       splices to the default point's head, as its gate already
        #       renders at the default (session_manager);
        #   (b) a gated family never installs a NON-thinking point's head in a
        #       session — the turn keeps its current head and the gate closes
        #       it (a closed gate silenced every turn on a thinking head:
        #       gemma-4-12b 0/12, Qwen3.8-27B 0/8). tekken declares think True
        #       at "none" (no gate), so its "none" head still installs.
        # Stateless and batched completions are unaffected: they install the
        # requested point's head per request, off heads included, so head and
        # gate agree as in the official template.
        self._reasoning_gated = _gated
        # SHORT-WINDOW GRAFT PINS (2026-12-04, inference/head_graft.py): the
        # pin summaries already logged at INFO, so a pool of N slots and every
        # refresh say which method built the heads once (later at debug).
        self._reasoning_pin_logged: set = set()
        self._h_reasoning_swaps = 0
        self._h_refresh_deferred = 0
        # One builder of the vision contexts at a time (_build_vision_pool).
        self._spawn_lock: asyncio.Lock = asyncio.Lock()
        # Proactive in-process context refresh (see _refresh_loop). Pre-empts the
        # LLMVP-process rot — BOTH stub-emission AND no-task-confusion thrashing —
        # before it spoils a run; a premature ~0.85s refresh beats a spoiled mission.
        self._refresh_loop_task: Optional[asyncio.Task] = None
        # Batched seat reaper (see _seat_reaper_loop): backstop that reclaims
        # seats whose consumer vanished without releasing. _reaper_reclaimed
        # holds seat ids reclaimed by the reaper so a late duplicate release
        # (GC-finalized consumer) is ignored instead of double-requeueing.
        self._seat_reaper_task: Optional[asyncio.Task] = None
        self._reaper_reclaimed: set = set()
        # Releases dropped because the engine refused the clear (a live
        # holder still had the seat) -- each one is a seat that would
        # otherwise have been issued twice. Reported in health.
        self._h_stale_seat_releases = 0
        # Requeues refused because the seat was already waiting in the pool
        # (2026-12-04): a second copy in the pool is a seat issued twice.
        self._h_duplicate_requeues = 0
        # Seats currently inside a batched-vision install window (acquire ->
        # stream submit). Mutated only on the event loop (core/inference);
        # read by the reaper sweep on the same loop.
        self._vision_installing: set = set()
        self._refresh_interval = int(
            getattr(getattr(config, "model", None), "context_refresh_interval", 75)
            or 75
        )
        # Time-based backstop for the refresh loop. The request-count + idle gate alone
        # can starve under CONTINUOUS load: a long mission never goes idle, so the
        # opportunistic refresh waited ~665 requests / 1h40m for a gap and a run soured
        # in the meantime. This wall-clock cap fires the refresh even while busy (the
        # graceful drain just lets the in-flight generation finish — real work, not
        # overhead). Default 30 min.
        self._refresh_seconds = int(
            getattr(getattr(config, "model", None), "context_refresh_seconds", 1800)
            or 1800
        )
        # Drain window for refreshing under load (0 = legacy defer-while-busy,
        # which starves forever under continuous multi-mission load). When set,
        # the admission gate below closes, in-flight work gets drain_s to
        # finish, stragglers are force-cleared (sessions expire via their
        # normal listener path; streams retire retriable), then the context
        # rebuilds. See core/config.ModelConfig.context_refresh_drain_s.
        self._refresh_drain_s = float(
            getattr(getattr(config, "model", None), "context_refresh_drain_s", 0.0)
            or 0.0
        )
        # Admission gate — cleared while a drain-refresh is in progress so
        # acquire_instance() waiters queue instead of keeping the pool busy.
        self._refresh_admission_gate: asyncio.Event = asyncio.Event()
        self._refresh_admission_gate.set()
        # Set by SessionManager at construction (soft DI): force-expires all
        # live sessions through the normal expiry path at the drain deadline.
        self._session_expirer = None
        # Post-force-clear settle window (tests shrink it).
        self._refresh_settle_s = 30.0
        self._last_refresh_monotonic: Optional[float] = None
        # Quiet period before a proactive refresh (0 = none). See
        # core/config.ModelConfig.context_refresh_quiet_s. The last request's
        # arrival and the last time the refresh loop saw the pool busy are
        # what "quiet" is measured from.
        self._refresh_quiet_s = float(
            getattr(getattr(config, "model", None), "context_refresh_quiet_s", 0.0)
            or 0.0
        )
        self._last_request_monotonic: Optional[float] = None
        self._last_busy_monotonic: Optional[float] = None
        # Readiness gate — blocks acquire_instance() until initialize() completes
        self._ready_event: asyncio.Event = asyncio.Event()
        # One context rebuild at a time: a recovery refresh and the proactive
        # loop must not rebuild the shared context under each other.
        self._scaling_lock: asyncio.Lock = asyncio.Lock()
        # Generation accounting: _active_generations counts GPU work
        # units (generate/eval/load_state/save_state spans inside
        # generation_guard). Scaling drains wait on THIS, so a pinned
        # but idle session never blocks a scale-up. _checked_out counts
        # pool membership only (health/logging) — a session holds a
        # checkout for its whole life, which must not look like GPU work.
        self._active_generations: int = 0
        self._checked_out: int = 0
        self._drain_event: asyncio.Event = asyncio.Event()
        self._drain_event.set()  # Initially "drained" (no generations)
        # Per-instance lifecycle metadata, keyed by id(instance).
        self._instance_meta: dict[int, InstanceMeta] = {}
        super().__init__(config)

    @property
    def backend_name(self) -> str:
        return "llama_cpp"

    # ── Full-replay session KV: base, invariant, restore ───────────────
    #
    # A replay session's KV is trustworthy iff it holds EXACTLY the persona
    # static followed by the session's token history. That one check is the
    # authority for "may this turn append?" — it catches every way the live KV
    # has been seen to drift from token_history (a degenerate span left
    # resident, an abandoned turn's ghost span, a replay that failed after the
    # restore, a snapshot seeded into history but never prefilled), none of
    # which could all be tracked by remembering to set a flag.

    def _batched_seat(self, instance: Any) -> bool:
        """A batched SeqSlot (not a private vision context): its static is a
        pinned head on the seq map."""
        return hasattr(instance, "static_len")

    def session_base_len(self, instance: Any) -> int:
        """KV length of the instance's pristine persona static (0 if none)."""
        if self._batched_seat(instance):
            head = getattr(self._engine, "_persona_heads", {}).get(
                getattr(instance, "persona", "default")
            )
            return int(head.n_tokens) if head is not None else 0
        return 0  # no pinned head (the pool's static blob went 2026-12-11)

    def session_kv_matches(self, instance: Any, history: List[int]) -> bool:
        """True iff the live KV is exactly [persona static] + ``history``."""
        ids = getattr(instance, "input_ids", None)
        if ids is None:
            return False
        base = self.session_base_len(instance)
        n = int(getattr(instance, "n_tokens", 0) or 0)
        if n != base + len(history):
            return False
        if not history:
            return True
        # a seat's input_ids is a list; a pool instance's is a numpy array
        return bool(np.array_equal(np.asarray(ids[base:n]), np.asarray(history)))

    def restore_session_static(self, instance: Any) -> None:
        """Whole-state restore of the instance's OWN persona static.

        `static_state` is the DEFAULT persona's blob; restoring it onto a
        user_sim slot handed that session the wrong SOUL on turn 0 and on
        every replay after a dirty turn.
        """
        if self._batched_seat(instance):
            # FULL REPLAY ON A SEAT (hybrid batched; a resident batched session
            # never restores): clear the seq and re-fork the persona head --
            # whole-seq ops, on the decode thread. soft_reset only rewound the
            # cursor, so the replay started at 0 over the last turn's cells
            # (seq 0 ended at 1,926: the engine's agreement check failed it).
            persona = getattr(instance, "persona", "default") or "default"
            self._engine.control(
                lambda: self._engine.prepare_seat(instance, persona)
            ).result(timeout=30)
            return
        soft_reset(instance)  # no static blob (the pool's went 2026-12-11)

    def _detect_capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            streaming=True,
            batching=False,
            async_api=False,  # llama.cpp is sync-only
            chat_template=True,
            quantization=True,
            gpu_acceleration=True,
            manual_pooling=True,
        )

    def _get_llama_class(self):
        """Lazy import Llama class: the fork's, or ouro_llama's compat Llama (model.llama_backend)."""
        if self._llama_module is None:
            from inference.llama_compat import llama_class

            self._llama_module = llama_class()
        return self._llama_module

    # Map the human-readable flash_attn_type config to the llama.cpp enum.
    # llama.cpp LLAMA_SPLIT_MODE_*: 0 NONE, 1 LAYER, 3 TENSOR. Mapped by NAME
    # in config because a bare integer in YAML is unreviewable.
    #
    # ROW (2) is deliberately absent: the CUDA backend no longer provides split
    # buffers, so a row-split load fails outright ("device CUDA0 does not support
    # split buffers", measured 2026-09-28). TENSOR is llama.cpp's tensor
    # parallelism, which replaces it. On 2x RTX 3090 with NVLink it decoded
    # +48 % (qwen3.8-27B IQ4_XS) and +60 % (muse 30B) against one card, while
    # LAYER only matched one card. LAYER's pipelined prefill won in
    # llama-batched-bench, yet through this backend's unified pool TENSOR was
    # 20-25 % faster on every muse shape (2026-09-29).
    # ModelConfig validates the name, so an unknown mode never reaches here.
    _SPLIT_MODES = {"none": 0, "layer": 1, "tensor": 3}

    _FLASH_ATTN = {"auto": -1, "off": 0, "on": 1}

    def _placement_kwargs(self) -> dict:
        """DEVICE PLACEMENT kwargs for Llama(...). Passed only when the config
        asks for them, so a single-GPU host and every existing config keep
        llama.cpp's defaults byte for byte. `main_gpu` names the device; to pin
        a model to it, `split_mode` must ALSO be "none", or a LAYER / TENSOR
        split still spreads the model over every visible card and the pin
        does nothing."""
        placement: dict = {}
        _main_gpu = getattr(self.config.model, "main_gpu", None)
        if _main_gpu is not None:
            placement["main_gpu"] = int(_main_gpu)
        _split = getattr(self.config.model, "split_mode", None)
        if _split is not None:
            placement["split_mode"] = self._SPLIT_MODES[str(_split).lower()]
        _tsplit = getattr(self.config.model, "tensor_split", None)
        if _tsplit:
            # Deterministic per-device proportions (see config.py): the
            # free-VRAM-proportional default moves with whatever else is
            # resident at load, which makes an OOM ladder unrepeatable.
            placement["tensor_split"] = [float(x) for x in _tsplit]
        return placement

    def _stream_kwargs(self) -> dict:
        """MoE expert streaming kwargs (ouro + a streaming bundle only; the config
        refuses them otherwise), and the bundle loader's environment, which must be
        in place before the model loads."""
        m = self.config.model
        env = dict(getattr(m, "ouro_env", None) or {})
        lean = getattr(m, "moe_stream_lean", None)
        if lean is not None:  # NOT exact: see core/config.py moe_stream_lean
            env["LLAMA_MOE_STREAM_ROUTE_LEAN"] = env[
                "LLAMA_MOE_STREAM_LOOKAHEAD_LEAN"
            ] = f"{float(lean):g}"
        if env:
            os.environ.update({str(k): str(v) for k, v in env.items()})
            log.info(
                "🌊 bundle environment: %s",
                " ".join(f"{k}={v}" for k, v in env.items()),
            )
        if not getattr(m, "moe_stream", False):
            return {}
        out: dict = {"moe_stream": True}
        if getattr(m, "moe_stream_slots", None):
            out["moe_stream_slots"] = int(m.moe_stream_slots)
        if getattr(m, "moe_stream_io_threads", None):
            out["moe_stream_io_threads"] = int(m.moe_stream_io_threads)
        if getattr(m, "moe_stream_direct", False):
            out["moe_stream_direct"] = True
        return out

    def _create_primary_instance(self) -> Any:
        """Create the primary Llama instance that owns the model weights."""
        Llama = self._get_llama_class()

        placement = self._placement_kwargs()
        placement.update(self._stream_kwargs())

        # model.kv_rows: llama.cpp reads the switch from the environment when
        # it makes a context, so it is set here, before the first one.
        asked = getattr(self.config.model, "kv_rows", None)
        if not apply_kv_rows(asked) and bool(
            getattr(self.config.model, "kv_unified", False)
        ):
            source = (
                "model.kv_rows"
                if asked is False
                else f"{KV_ROWS_DISABLE} in the environment"
            )
            if kv_rows_known(bundle_lib_dir()) is False:
                # A tree older than kv_rows ignores the switch without a word
                # (2026-12-11: the box's fork-b11372, measured with muse).
                log.warning(
                    "🔧 kv_rows off was asked for (%s), but this bundle's "
                    "llama.cpp predates kv_rows: the setting does nothing here",
                    source,
                )
            else:
                log.info(
                    "🔧 kv_rows off (%s): one attention over the whole cache for "
                    "every row of a pass, not a slice a sequence",
                    source,
                )

        # model.kv_overrides: GGUF metadata over the file's own (config.py).
        overrides = getattr(self.config.model, "kv_overrides", None)
        if overrides:
            placement["kv_overrides"] = dict(overrides)
            log.info("🔧 GGUF metadata overridden: %s", dict(overrides))

        return Llama(
            model_path=str(self.config.model.path),
            n_ctx=self.config.model.n_ctx,
            n_gpu_layers=self.config.model.n_gpu_layers,
            **placement,
            # flash_attn (bool) was a silent no-op; flash_attn_type is the real param
            # (-1 AUTO / 0 OFF / 1 ON). Default "auto" == the prior effective behavior.
            flash_attn_type=self._FLASH_ATTN.get(
                str(getattr(self.config.model, "flash_attn_type", "auto")).lower(), -1
            ),
            # Retain full KV for SWA layers so save_state/flow_kv_cache is sound on
            # sliding-window models (gpt-oss); kv_unified bounds the memory cost.
            swa_full=bool(getattr(self.config.model, "swa_full", False)),
            kv_unified=bool(getattr(self.config.model, "kv_unified", False)),
            # The batched layout: W working seats + persona heads + reasoning
            # heads (see inference/batched_engine.plan_seq_map).
            n_seq_max=self._batched_seq_map().n_seq_max,
            seed=self.config.model.seed,
            verbose=self.config.model.verbose,
            n_threads=self.config.resources.cpu_threads,
            # batch_size was a silent no-op; n_batch is the real param (the prior
            # effective value was the 2048 default).
            n_batch=int(getattr(self.config.model, "n_batch", 2048) or 2048),
            # n_ubatch only when a config sets it (model.n_ubatch: the non-causal
            # vision lever); unset keeps the binding's default, byte for byte.
            **(
                {"n_ubatch": int(self.config.model.n_ubatch)}
                if getattr(self.config.model, "n_ubatch", None)
                else {}
            ),
            # (No draft_model: the n-gram draft went with pool mode, 2026-12-11.)
            # The binding's own hybrid checkpoints OFF. On a hybrid/recurrent model
            # (and on SWA without swa_full) it snapshots the recurrent state twice
            # per generate (an N-1 split + the finally) and periodically inside
            # long evals — ~113 MiB GPU->host each on qwen4exp, up to 16 retained
            # (~1.8 GiB of unified memory per instance). Nothing here consumes
            # them: every generate passes reset=False, which bypasses the
            # binding's prefix-match restore, and draft models are skipped on
            # hybrids.
            # ONE source for the value (_ctx_checkpoints): the 2026-10-04 merge
            # kept this default AND the config knob's **kwargs, so every config
            # that set the knob (all three 3060 text configs) died in Llama()
            # with "got multiple values for keyword argument" and the box could
            # swap to nothing but paddle.
            ctx_checkpoints=self._ctx_checkpoints(),
            # RoPE/YaRN overrides — omitted entirely unless a config sets them,
            # so the default path is byte-identical to before this existed.
            **self._rope_kwargs(),
            # The recurrent rollback ring: only for a hybrid model with a
            # drafter (see _rs_ring), omitted otherwise.
            **self._ring_kwargs(),
        )

    def _rs_ring(self) -> int:
        """Recurrent-state snapshots a sequence the context is asked to keep
        (llama.cpp ``n_rs_seq``), or 0. Only the restricted profile with a DFlash
        drafter asks (before the model is loaded: on a windowed model without
        recurrent state llama.cpp grants none and none is needed, see where the
        engine is set up). A verify step writes a stream's last token and up to
        ``speculative_n_max`` drafts in one batch, and the rows past the last
        accepted one are cut again; recurrent state accepts that cut only
        inside its ring, and only for rows of the last decode
        (dev/rs_rollback_probe.py). One more than n_max, so that the whole
        block can go back when the step's decode has to be undone."""
        m = self.config.model
        if not getattr(m, "hybrid_batched", False):
            return 0
        if getattr(m, "speculative_type", None) != "dflash":
            return 0
        return int(getattr(m, "speculative_n_max", 3) or 3) + 1

    def _ring_kwargs(self) -> dict:
        n = self._rs_ring()
        return {"n_rs_seq": n} if n > 0 else {}

    def _granted_ring(self, primary: Any) -> int:
        """The ring the context actually has: llama.cpp clamps it to 0 on an
        architecture whose recurrent state cannot be rolled back."""
        from inference.llama_compat import n_rs_seq

        return n_rs_seq(primary._ctx)  # binding-neutral; unaskable reads as no ring

    def _ctx_checkpoints(self) -> int:
        """The binding's hybrid checkpoint FIFO depth: the config's
        ``ctx_checkpoints`` when set (core/config.py; the 3060 configs set 0
        for the 10 GB VM's host RAM), else _FORK_CTX_CHECKPOINTS (0 —
        nothing here reads them)."""
        n = getattr(self.config.model, "ctx_checkpoints", None)
        if n is None:
            return _FORK_CTX_CHECKPOINTS
        log.info("🧷 hybrid context checkpoints: %d (config)", int(n))
        return int(n)

    # RoPE/YaRN params llama.cpp accepts. Each maps a config field of the same
    # name to the Llama() kwarg; unset (None) means "don't pass it", which
    # leaves llama.cpp's own resolution — GGUF metadata plus its defaults —
    # exactly as it was.
    _ROPE_FIELDS = (
        "rope_scaling_type",
        "rope_freq_base",
        "rope_freq_scale",
        "yarn_ext_factor",
        "yarn_attn_factor",
        "yarn_beta_fast",
        "yarn_beta_slow",
        "yarn_orig_ctx",
    )

    def _rope_kwargs(self) -> dict:
        """Explicit RoPE/YaRN overrides, and a record of what is in force.

        WHY THIS EXISTS. Laguna's GGUF declares
        ``rope.scaling.yarn_attn_factor = 1.4852`` while poolside's own guidance
        is 1.0, and llama-cpp-python's default is also 1.0 — so which value the
        model actually ran under was not merely unset, it was UNOBSERVABLE: we
        never passed the parameter and nothing logged the resolved value. The
        same GGUF asks for a 128x YaRN stretch (8192 -> 1M) that we never use at
        our working contexts.

        Both halves are fixed here: the params become settable, and the ones the
        GGUF declares are logged at load whether or not we override them, so the
        question "what is attn_factor right now" always has an answer.
        """
        out: dict = {}
        for field in self._ROPE_FIELDS:
            val = getattr(self.config.model, field, None)
            if val is not None:
                out[field] = val
        if out:
            log.info(
                "🧭 RoPE/YaRN overrides: %s",
                ", ".join(f"{k}={v}" for k, v in sorted(out.items())),
            )
        else:
            log.info(
                "🧭 RoPE/YaRN: no overrides — llama.cpp resolves from GGUF "
                "metadata and its own defaults"
            )
        return out

    def _refuse_second_context_on_tensor_split(self, what: str) -> None:
        """Raise before llama.cpp aborts the whole process.

        split_mode 'tensor' holds ONE context per model: the tensor-parallel
        ("meta") backend fails GGML_ASSERT(meta_buf_ctx->bufs[i]) building a
        second one (measured 2026-09-29, qwen3.8-27b 2 x 131072 with ~13 GB
        free a card — not memory). An assert is SIGABRT: no exception, the
        server and every in-flight request die. Refusing here turns a would-be
        crash (say, the vision pool fallback on tensor-split muse) into one
        failed request. Rebuilds are unaffected: they close the old context
        before creating the new one.
        """
        mode = str(getattr(self.config.model, "split_mode", "none") or "none")
        if mode.lower() == "tensor":
            raise RuntimeError(
                f"{self.config.model.name}: cannot build {what} — split_mode "
                f"'tensor' holds one llama context per model (llama.cpp aborts "
                f"on a second). Serve it from the batched engine, or use "
                f"split_mode 'layer'."
            )

    # ------------------------------------------------------------------
    # Vision (mtmd) — a private single-seq instance, never in the pool
    # ------------------------------------------------------------------

    def _create_vision_instance(self, primary: Any) -> Any:
        """A private instance carrying the mtmd chat handler.

        WHY THIS IS NOT A POOL SLOT, AND MUST NEVER BECOME ONE.
        ``MTMDChatHandler.__call__`` is hard-coded to ``seq_id=0`` and, on a
        prefix mismatch, calls ``llama._ctx.memory_clear(True)`` — which clears
        EVERY sequence, not just its own. On a pooled instance that single call
        destroys SEQ_STATIC, the flow band, the snapshot band and every pinned
        reasoning head, and the text path keeps running afterwards producing
        wrong output with no error at all. Nothing downstream would catch it.

        Giving vision its own context with ``n_seq_max=1`` makes the handler's
        assumption TRUE instead of dangerous: seq 0 is the only sequence it
        can reach, and clearing it destroys nothing else.

        Weights are shared with the primary (``model=primary._model``) — the
        projector binds the MODEL, not a context (mtmd_init_from_file), so this
        costs one small context plus the mmproj, never a second weight load.

        The handler is attached HERE and never to the primary: pool slots are
        shallow copies of the primary (``_create_shared_instance``), which do
        not reset ``chat_handler`` — it would be aliased into every slot with a
        single-owner ``close()``.
        """
        self._refuse_second_context_on_tensor_split("a vision context")
        from inference.llama_compat import is_ouro

        mcfg = self.config.model
        n_ctx = int(getattr(mcfg, "vision_n_ctx", 8192) or 8192)
        if is_ouro():
            return self._create_vision_instance_ouro(primary, n_ctx)
        from llama_cpp import internals

        from inference.vision_handlers import load_handler_class

        # SHALLOW CLONE, explicitly — NOT copy.copy. On builds where Llama
        # defines __setstate__, copy.copy routes through the pickle reduce
        # protocol and RELOADS THE MODEL FROM DISK before we ever overwrite
        # the context: a second 19.6 GB weight upload that failed instantly
        # on the 24 GB card (muse vision 500s, 2026-08-16) and silently
        # doubled paddle's footprint per vision context. Unified-memory
        # mmap made the same reload invisible on the M1. Everything this
        # instance must own is overwritten right below; everything else —
        # the model above all — is deliberately shared.
        inst = object.__new__(type(primary))
        inst.__dict__.update(primary.__dict__)
        inst._stack = contextlib.ExitStack()

        # Own params: our own window AND a single sequence.
        params = type(primary.context_params).from_buffer_copy(primary.context_params)
        params.n_ctx = n_ctx
        params.n_seq_max = 1
        inst.context_params = params

        inst._ctx = internals.LlamaContext(
            model=primary._model, params=params, verbose=False
        )
        inst._n_ctx = n_ctx
        inst._n_ctx_seq = n_ctx
        inst._persona_n_ctx = None
        inst._batch = internals.LlamaBatch(
            n_tokens=primary.n_batch, embd=0, n_seq_max=1, verbose=False
        )
        inst.input_ids = np.ndarray((n_ctx,), dtype=np.intc)
        logits_rows = n_ctx if primary._logits_all else 1
        inst.scores = np.ndarray((logits_rows, primary._n_vocab), dtype=np.single)
        inst._candidates = internals.LlamaTokenDataArray(n_vocab=primary._n_vocab)
        inst.n_tokens = 0
        inst._mirostat_mu = ctypes.c_float(2.0 * 5.0)
        inst._sampler = None
        inst._sampling_ctx = None
        inst.cache = None
        inst._hybrid_cache_mgr = None
        # Speculative decoding is off for vision: the draft model has no
        # projector and the handler drives its own decode loop.
        inst.draft_model = None

        handler_cls = load_handler_class(
            mcfg.family, getattr(mcfg, "vision_handler", None)
        )
        # ONLY Generic takes chat_format. The family handlers carry a fixed
        # CHAT_FORMAT class attribute and REJECT the kwarg with a TypeError —
        # their __init__ is (force_reasoning, add_vision_id, **kwargs) over a
        # base of (mmproj_path, verbose, use_gpu, image_min/max_tokens).
        # PLACEMENT. The handler's signature carries only use_gpu — a bool, no
        # device index — so by default mtmd allocates on device 0 whatever
        # main_gpu says. But clip.cpp consults MTMD_BACKEND_DEVICE via getenv
        # at every mtmd_init_from_file and resolves it with
        # ggml_backend_init_by_name, so exporting it around construction is
        # per-model projector placement: paddle's projector can sit on CUDA1
        # beside its weights while muse keeps the default. use_gpu false keeps
        # the projector in host RAM. resident_models.footprint_by_device
        # charges whichever device this selects.
        handler_kwargs: dict = {
            "mmproj_path": str(mcfg.mmproj_path),
            "verbose": False,
            "use_gpu": bool(getattr(mcfg, "vision_projector_gpu", True)),
        }
        if getattr(mcfg, "vision_image_max_tokens", None):
            handler_kwargs["image_max_tokens"] = int(mcfg.vision_image_max_tokens)
        if handler_cls.__name__ == "GenericMTMDChatHandler":
            handler_kwargs["chat_format"] = None
        proj_dev = getattr(mcfg, "vision_projector_device", None)
        if proj_dev and handler_kwargs["use_gpu"]:
            prior = os.environ.get("MTMD_BACKEND_DEVICE")
            os.environ["MTMD_BACKEND_DEVICE"] = str(proj_dev)
            try:
                inst.chat_handler = handler_cls(**handler_kwargs)
                # EAGER, AND INSIDE THE ENV SCOPE, because construction does
                # not touch mtmd at all: _init_mtmd_context runs on the FIRST
                # VISION REQUEST (it needs the Llama object), long after a
                # construction-scoped env var is restored. The first version
                # of this scoped only the constructor, and the projector
                # landed on device 0 anyway — caught by per-process nvidia-smi
                # attribution (+1.3 GB on CUDA0), not by any error. The init
                # is guarded (`if self.mtmd_ctx is not None: return`), so the
                # request-path call becomes a no-op. Eager also matches the
                # governor, which charges the projector at admission rather
                # than at first use.
                init = getattr(inst.chat_handler, "_init_mtmd_context", None)
                if callable(init):
                    init(inst)
            finally:
                # Restore, never leak: the env var is process-wide and the
                # NEXT model's projector must not inherit this one's device.
                if prior is None:
                    os.environ.pop("MTMD_BACKEND_DEVICE", None)
                else:
                    os.environ["MTMD_BACKEND_DEVICE"] = prior
        else:
            inst.chat_handler = handler_cls(**handler_kwargs)
        log.info(
            "👁  Vision instance ready — handler=%s n_ctx=%d mmproj=%s",
            handler_cls.__name__,
            n_ctx,
            os.path.basename(str(mcfg.mmproj_path)),
        )
        return inst

    def _create_vision_instance_ouro(self, primary: Any, n_ctx: int) -> Any:
        """The private vision instance on the ouro binding: a second context on the
        primary's weights (n_seq_max 1, vision_n_ctx) with its OWN mtmd context
        (the projector binds the model), so the renderer-driven private path runs
        exactly as it does on the fork, minus the fork's chat handler (which on
        the fork only lends the private path its mtmd context, and is the
        handler fallback; neither exists here)."""
        from inference.vision_batched import MtmdEncoder

        mcfg = self.config.model
        inst = primary.sibling(n_ctx=n_ctx, n_seq_max=1)
        inst._n_ctx_seq = n_ctx
        inst._persona_n_ctx = None
        inst.chat_handler = None
        enc = MtmdEncoder(
            str(mcfg.mmproj_path),
            projector_device=getattr(mcfg, "vision_projector_device", None),
            use_gpu=bool(getattr(mcfg, "vision_projector_gpu", True)),
            image_max_tokens=getattr(mcfg, "vision_image_max_tokens", None),
        )
        enc.ensure(inst._model)
        inst._private_mtmd = enc
        log.info(
            "👁  Vision instance ready — ouro_llama private context n_ctx=%d mmproj=%s",
            n_ctx,
            os.path.basename(str(mcfg.mmproj_path)),
        )
        return inst

    async def _build_vision_pool(self) -> None:
        """Build the vision contexts on first use (idempotent).

        Lazy so a config that declares a projector pays nothing until a vision
        request actually arrives. Built under BOTH the spawn lock (one builder)
        and the generation guard — creating a context while a generation is
        live on the same Metal device crashes ggml, which is the same reason
        _jit_batch_scale_up drains first.
        """
        if self._vision_pool is not None:
            return
        if not getattr(self.config.model, "mmproj_path", None):
            raise RuntimeError(
                "vision is not configured: set model.mmproj_path for "
                f"{self.config.model.name!r}"
            )

        async with self._spawn_lock:
            if self._vision_pool is not None:  # re-check under the lock
                return
            width = max(1, int(getattr(self.config.model, "vision_pool_size", 1) or 1))
            pool: asyncio.Queue = asyncio.Queue()
            built: list = []
            async with self.generation_guard():
                for _ in range(width):
                    inst = self._create_vision_instance(self._primary_instance)
                    built.append(inst)
                    pool.put_nowait(inst)
            self._vision_instances = built
            # Back-compat: single-instance callers and the teardown path.
            self._vision_instance = built[0]
            self._vision_pool = pool
            log.info(
                "👁️  vision pool ready: %d context(s) @ n_ctx %d",
                width,
                int(getattr(self.config.model, "vision_n_ctx", 8192) or 8192),
            )

    @contextlib.asynccontextmanager
    async def acquire_vision_instance(self):
        """Check out ONE vision context for the life of a request.

        THE EXCLUSION IS THE POINT, not just the concurrency. Before this,
        every vision request shared one instance and nothing serialized them:
        ``generation_guard`` is a COUNTING guard (it holds off drains and
        scaling, and deliberately lets generations run together), so two
        concurrent vision calls landed on the same Llama object and raced on
        the handler's own token ledger — ``n_tokens`` and ``input_ids`` — plus
        its KV. It never fired only because every caller so far is sequential:
        fig_review loops figures one at a time. A queue gives exactly one
        owner per context, so the race is gone at width 1 and the pool is
        genuinely parallel above it.

        The instance is returned even when the request raises; losing one to
        an exception would shrink the pool silently until vision deadlocked.
        """
        await self._build_vision_pool()
        assert self._vision_pool is not None
        inst = await self._vision_pool.get()
        try:
            yield inst
        finally:
            # CLEAR THE CONTEXT BEFORE THE NEXT OWNER TAKES IT. A vision
            # request is one image and one answer — there is no prefix worth
            # carrying over — but the handler's token ledger and KV persist on
            # the instance, and for a DEEPSTACK projector (qwen3vl_merger,
            # clip.vision.is_deepstack_layers) the position accounting drifts
            # across the image-embedding splice. Measured 2026-08-23 on
            # qwen3.8-27b: request 1 answered, requests 2+ died with
            # `find_slot: non-consecutive token position` ->
            # `mtmd_helper_eval_chunk_single: Media evaluation failed with
            # error code -1`, permanently, for the life of the process. Muse
            # tolerates the carry-over, which is why this went unseen: every
            # caller so far served one family.
            #
            # reset() alone is NOT enough — it zeroes the counter and leaves
            # the KV cells (same lesson as the session restart path), so the
            # memory is cleared explicitly where the binding exposes it.
            try:
                soft_reset(inst)
                _ctx = getattr(inst, "_ctx", None)
                _clear = getattr(_ctx, "memory_clear", None)
                if callable(_clear):
                    _clear(True)
            except Exception:  # noqa: BLE001 — never lose an instance to cleanup
                log.debug("vision context clear failed", exc_info=True)
            self._vision_pool.put_nowait(inst)

    async def get_vision_instance(self) -> Any:
        """One vision instance, built on first use.

        RETAINED FOR CALLERS THAT DO NOT CHECK OUT. It hands back a shared
        instance with no exclusion, which is safe only for a caller that
        guarantees it is the sole in-flight vision request. Prefer
        ``acquire_vision_instance()``; this exists so the pre-pool signature
        keeps working.
        """
        await self._build_vision_pool()
        return self._vision_instance

    # ------------------------------------------------------------------
    # Model architecture detection (informational)
    # ------------------------------------------------------------------

    @staticmethod
    def _check_is_hybrid(llm_inst: Any) -> bool:
        """Detect whether the loaded model has hybrid or recurrent layers.

        Used for informational logging only — the state-snapshot warm-up
        strategy is used for *all* model architectures.
        """
        try:
            from inference.llama_compat import model_is_hybrid_or_recurrent

            return model_is_hybrid_or_recurrent(llm_inst._model)
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Batched decode mode (decode_mode: "batched")
    # ------------------------------------------------------------------

    def _batched_seq_map(self) -> Any:
        """The single batched context's seq layout (memoized — n_seq_max is
        baked into the context at creation)."""
        if self._batched_map is None:
            from inference.batched_engine import plan_seq_map

            persona_names = sorted(getattr(self.config, "personas", {}) or {})
            # HYBRID BATCHED: no snapshot, flow or reasoning band. Their features
            # are resident-only (forced off for this profile) and every reserved
            # seq costs a whole recurrent state (50-80 MB) in the context.
            hybrid = bool(getattr(self.config.model, "hybrid_batched", False))
            reserve = self._swa_reserve_ids(persona_names) if hybrid else 0
            self._batched_map = plan_seq_map(
                self._pool_size,
                persona_names,
                (
                    self._reasoning_pin_levels
                    if self._reasoning_head_swap and not hybrid
                    else []
                ),
                snapshots=0 if hybrid else self._snapshot_max,
                # The stateless flow cache under batched (2026-07-30): band
                # sized by flow_kv_cache_max iff the flag is on. Under
                # kv_unified (a batched requirement) the band divides nothing.
                flow_slots=(
                    self._flow_hot_set
                    if getattr(self.config.model, "flow_kv_cache", False) and not hybrid
                    else 0
                ),
                swa_reserve=reserve,
            )
        return self._batched_map

    def _header_n_swa(self) -> int:
        """The sliding window from the GGUF header (0 = none), readable before any
        context exists -- the seq map is planned before the model loads."""
        try:
            from gguf import GGUFReader

            r = GGUFReader(str(self.config.model.path))
            f = r.get_field("general.architecture")
            arch = f.contents() if f is not None else None
            w = r.get_field(f"{arch}.attention.sliding_window")
            return int(w.contents()) if w is not None else 0
        except Exception:  # noqa: BLE001 — no header, no window
            return 0

    # Architectures whose cache keeps a window STREAM PER SEQUENCE even under
    # kv_unified: llama.cpp's llama-kv-cache-dsv4.cpp ("Keep DSV4 KV/state streams
    # per sequence even when public KV mode is unified", unified_raw = false). No
    # cell is shared between seqs, so the window-reserve ids below hold nothing --
    # and each one costs a full set of that architecture's caches. Measured
    # 2026-12-04 on DeepSeek-V4.1 (window 128, a ~4,900-token persona -> ~38
    # reserve ids): ~5.5 GB a card more than llama.cpp's own tool at 64k.
    _PER_SEQ_WINDOW_STREAM_ARCHS = frozenset({"deepseek4", "deepseek41"})

    def _header_arch(self) -> str:
        """general.architecture from the GGUF header ('' when unreadable)."""
        try:
            from gguf import GGUFReader

            f = GGUFReader(str(self.config.model.path)).get_field(
                "general.architecture"
            )
            return str(f.contents()) if f is not None else ""
        except Exception:  # noqa: BLE001 — no header, no architecture
            return ""

    def _per_seq_window_streams(self) -> bool:
        """True when this model's cache keeps a window stream per sequence (see
        _PER_SEQ_WINDOW_STREAM_ARCHS): window-reserve ids buy nothing there."""
        cached = getattr(self, "_per_seq_window_streams_cached", None)
        if cached is None:
            cached = self._header_arch() in self._PER_SEQ_WINDOW_STREAM_ARCHS
            self._per_seq_window_streams_cached = cached
        return cached

    def _swa_reserve_ids(self, persona_names: list) -> int:
        """Window-reserve ids (SeqMap.swa_reserve) for a windowed sliding-window
        model on the restricted profile; 0 otherwise. Sized from the pinned
        heads' lengths, checked again when they are pinned."""
        if bool(getattr(self.config.model, "swa_full", False)):
            return 0
        n_swa = self._header_n_swa()
        if n_swa <= 0:
            return 0
        if self._per_seq_window_streams():
            self._swa_reserve_cells = 0
            log.info(
                "🪟 Windowed cache with per-sequence window streams (%s): no "
                "window-reserve ids (they would hold nothing and cost a full stream each)",
                self._header_arch(),
            )
            return 0
        from inference.batched_engine import swa_reserve_for
        from preprocessing.static_tokens import get_static_tokens

        lengths = [
            len(get_static_tokens(p, config=self.config))
            for p in dict.fromkeys(["default", *persona_names])
        ]
        reserve = swa_reserve_for(lengths, n_swa)
        self._swa_reserve_cells = reserve * n_swa
        log.info(
            "🪟 Windowed sliding-window cache: window %d, pinned heads %s -> %d "
            "reserve seq id(s) for their out-of-window cells",
            n_swa,
            lengths,
            reserve,
        )
        return reserve

    def _pin_batched_heads(self) -> tuple:
        """Eval + pin every persona static head (and reasoning heads) on the
        batched seq map's bands. Runs on whichever thread OWNS the context:
        the init threadpool at warmup, the decode thread at latch rebuild.
        Returns (persona_heads, reasoning_heads)."""
        from inference.batched_engine import PersonaHead
        from preprocessing.static_tokens import get_static_tokens

        primary = self._primary_instance
        ctx = primary._ctx
        seq_map = self._batched_seq_map()

        heads: Dict[str, PersonaHead] = {}
        if bool(getattr(self.config.model, "vision_batched", False)):
            # BATCHED VISION: a synthetic persona with an EMPTY head.
            # prepare_seat skips the memory_seq_cp entirely when a head
            # holds zero tokens, so no band seq is consumed (seq=-1 is
            # never dereferenced) and the seq map is untouched — a vision
            # stream starts from a genuinely bare seq and its whole
            # prompt (rendered by the FAMILY renderer, not SOUL.md) is
            # installed by inference/vision_batched.py.
            heads["vision"] = PersonaHead(name="vision", seq=-1, tokens=[])
        for persona, head_seq in seq_map.persona_seqs.items():
            # The bin's ids (raw): a head with images is expanded by its pin,
            # and a re-pin must start from the slots again.
            raw = list(get_static_tokens(persona, config=self.config, raw=True))
            started = time.perf_counter()
            ctx.memory_seq_rm(SEQ_WORKING, 0, -1)
            soft_reset(primary)
            tokens, debt = raw, 0
            if raw:
                tokens, debt = self._eval_head(primary, raw, persona)
                ctx.memory_seq_rm(head_seq, 0, -1)
                ctx.memory_seq_cp(SEQ_WORKING, head_seq, -1, -1)
            if tokens is not raw:
                from preprocessing.static_tokens import manager as static_manager

                # Requests are built on the head as pinned.
                static_manager.set_expanded(persona, self.config, tokens)
            heads[persona] = PersonaHead(
                name=persona, seq=head_seq, tokens=tokens, cell_debt=debt
            )
            if tokens:
                # Seed the cold-prefill rate (health's expectedEvalSeconds) from
                # this genuine cache-free eval, as the pool path does. Without it
                # a batched server had no estimate until its first request
                # finished, and a client watchdog judged a slow model's first
                # long prompt (MiMo streamed: ~20-25 tok/s) as stalled.
                try:
                    from core.generation_tracker import get_tracker

                    get_tracker().seed_prefill_rate(
                        len(tokens), time.perf_counter() - started
                    )
                except Exception:  # noqa: BLE001 — advisory only, never block boot
                    pass
            window = int(getattr(self, "_swa_window", 0) or 0)
            # per-sequence window streams (dsv4): the heads' out-of-window cells
            # live in the head's own stream, so there is no reserve to check
            if window > 0 and not self._per_seq_window_streams():
                from inference.batched_engine import swa_reserve_for

                need = swa_reserve_for([len(h.tokens) for h in heads.values()], window)
                planned = int(getattr(self, "_swa_reserve_cells", 0) or 0)
                if need * window > planned:
                    # Pressure on every request otherwise: the heads' out-of-window
                    # cells would fill the window cache (M3d). Refused loudly.
                    raise RuntimeError(
                        f"windowed sliding-window cache: the pinned heads "
                        f"{[len(h.tokens) for h in heads.values()]} need {need} reserve "
                        f"seq id(s) at window {window}, but the context was planned with "
                        f"{planned} reserve cells (from the GGUF header's window and the "
                        "heads' lengths at planning) -- a head grew, or the header has no "
                        "sliding_window key; restart to re-plan"
                    )
            log.info(
                "🧩 Pinned persona head [%s] — %d tokens on seq %d in %.2fs",
                persona,
                len(tokens),
                head_seq,
                time.perf_counter() - started,
            )
            if persona == "default":
                # Legacy backend-level readers (windowing, session paths).
                self._resident_static_len = len(tokens)
                self._resident_static_tokens = list(tokens)
                primary._static_len = len(tokens)
                primary._static_tokens = list(tokens)
        # Reasoning heads (head-swap band): built for the DEFAULT persona,
        # same eval-then-pin pattern. The default point itself reuses the
        # default persona head at install time. Keyed by the point's LINE.
        # SHORT-WINDOW GRAFT (2026-12-04, inference/head_graft.py): where the
        # conditions hold (_reasoning_graft_refusal), a head is assembled from
        # the default persona head's band seq instead of a full eval, and
        # shares that head's cells outside its window.
        reasoning_heads: Dict[str, Any] = {}
        if self._reasoning_head_swap and seq_map.reasoning_seqs:
            from preprocessing.builder import build_static_tokens

            source = heads.get("default")
            refusal = self._reasoning_graft_refusal(primary)
            if refusal is None and (
                source is None or source.n_tokens == 0 or source.seq < 0
            ):
                refusal = "no pinned default persona head"
            if refusal is None and getattr(source, "cell_debt", 0):
                # Head images (preprocessing/head_images.py): the head's cells are
                # not position-dense, which the graft's cell arithmetic assumes.
                refusal = "the default persona head holds image cells"
            window = self._reasoning_graft_window()
            built: list = []
            started = time.perf_counter()
            try:
                for line, seq in seq_map.reasoning_seqs.items():
                    at = self._reasoning_pins[line]
                    toks = list(
                        build_static_tokens(self.config, effort=at, persona="default")
                    )
                    how = refusal or plan_graft(source.tokens, toks, window)
                    debt = 0
                    if isinstance(how, GraftPlan):
                        build_grafted_head(primary, ctx, source.seq, toks, how)
                    else:
                        ctx.memory_seq_rm(SEQ_WORKING, 0, -1)
                        soft_reset(primary)
                        if toks:
                            toks, debt = self._eval_head(primary, toks, "default")
                    if toks:
                        ctx.memory_seq_rm(seq, 0, -1)
                        ctx.memory_seq_cp(SEQ_WORKING, seq, -1, -1)
                    reasoning_heads[line] = PersonaHead(
                        name=f"effort@{at}", seq=seq, tokens=toks, cell_debt=debt
                    )
                    built.append((f"effort@{at}", len(toks), how))
                self._log_reasoning_pins(built, window, "batched band", started)
            except Exception as exc:  # noqa: BLE001 — head-swap off, stay safe
                log.warning(
                    "reasoning head pin failed (%s) — head-swap off (batched)",
                    exc,
                )
                reasoning_heads = {}
        ctx.memory_seq_rm(SEQ_WORKING, 0, -1)
        soft_reset(primary)
        return heads, reasoning_heads

    def _eval_head(self, primary: Any, tokens: List[int], persona: str) -> tuple:
        """Evaluate a static head onto seq 0 (rewound by the caller). A head
        whose persona marks images (knowledge.images) has them evaluated into
        the KV through the projector. Returns (the head as pinned, its media
        cell debt)."""
        from preprocessing.head_images import IMAGE_SLOT

        if IMAGE_SLOT not in tokens:
            primary.eval(tokens)
            return tokens, 0
        from inference.batched_engine import BatchedEngine
        from inference.vision_head import eval_head_with_images
        from preprocessing.head_images import persona_images

        persona_file = self.config.resolve_persona(persona).persona_file
        pinned, debt, info = eval_head_with_images(
            primary,
            tokens,
            persona_images(persona_file),
            self._head_image_encoder(),
            BatchedEngine.MEDIA_SENTINEL,
        )
        for row in info:
            log.info(
                "🖼  head image [%s] %s at %d: %d cells over %d positions%s, %.2fs",
                persona,
                row["image"],
                row["at"],
                row["cells"],
                row["positions"],
                " (non-causal)" if row["non_causal"] else "",
                row["seconds"],
            )
        return pinned, debt

    def _head_image_encoder(self) -> Any:
        """The projector for head images, made on first use and kept: a re-pin
        (latch rebuild, refresh) needs it again. It binds the model, not a
        context, and holds the projector's weights (about 1 GB) meanwhile."""
        enc = getattr(self, "_head_encoder", None)
        if enc is None:
            from inference.vision_batched import MtmdEncoder

            mcfg = self.config.model
            enc = MtmdEncoder(
                str(mcfg.mmproj_path),
                projector_device=getattr(mcfg, "vision_projector_device", None),
                use_gpu=bool(getattr(mcfg, "vision_projector_gpu", True)),
                image_max_tokens=self.config.knowledge.image_max_tokens,
            )
            self._head_encoder = enc
        return enc

    def _make_drafter(self, primary: Any) -> Any:
        """The DFlash drafter, or None (plain decoding). A drafter that fails
        to load never takes the server down with it: the engine serves plain."""
        mcfg = self.config.model
        if getattr(mcfg, "speculative_type", None) != "dflash":
            return None
        try:
            from inference.speculative_dflash import DFlashDrafter

            return DFlashDrafter(
                primary,
                str(mcfg.speculative_draft_model),
                n_max=int(getattr(mcfg, "speculative_n_max", 3) or 3),
                cache_type=str(
                    getattr(mcfg, "speculative_draft_cache_type", "q8_0") or "q8_0"
                ),
                kv_overrides=getattr(mcfg, "speculative_draft_kv_overrides", None),
            )
        except Exception:  # noqa: BLE001
            log.exception(
                "🚫 DFlash drafter failed to load — serving WITHOUT speculation"
            )
            return None

    def _rebuild_batched_context(self) -> None:
        """Latch recovery for the batched engine: drop + rebuild the shared
        llama_context (fresh Metal backend clears the sticky error latch),
        then re-pin every head. Runs ON the decode thread (via the engine's
        rebuild hook) or with the engine paused (refresh) — never while a
        step is in flight."""
        from inference.llama_compat import is_ouro

        primary = self._primary_instance
        started = time.perf_counter()
        # Memory black box (2026-08-03). The swarm kill died 2.5s into this
        # exact window with nothing recorded; the sampler runs for the life of
        # the rebuild so a transient between close and allocate cannot hide.
        # Best-effort by construction — instrumentation must never be what
        # breaks a rebuild.
        _memwatch = None
        try:
            from core.mem_probe import RebuildWatch

            _memwatch = RebuildWatch("batched", backend=self)
            _memwatch.__enter__()
        except Exception:  # noqa: BLE001
            _memwatch = None
        # The drafter's context points at the target's (ctx_other): free it
        # FIRST, and rebuild it against the new target context below.
        if self._spec is not None:
            try:
                self._spec.release_ctx()
            except Exception:  # noqa: BLE001
                log.exception("⚠️ DFlash drafter release FAILED during rebuild")
        if is_ouro():
            # the compat Llama drops and rebuilds its context + batch from the same options
            primary.rebuild_context()
            if _memwatch is not None:
                _memwatch.mark("allocated")
        else:
            from llama_cpp import internals

            try:
                if primary._ctx is not None:
                    primary._ctx.close()
            except Exception:
                log.exception("⚠️ context close FAILED during batched rebuild")
            try:
                if primary._batch is not None:
                    primary._batch.close()
            except Exception:
                log.exception("⚠️ batch close FAILED during batched rebuild")
            if _memwatch is not None:
                _memwatch.mark("closed")
            primary._ctx = internals.LlamaContext(
                model=primary._model, params=primary.context_params, verbose=False
            )
            primary._batch = internals.LlamaBatch(
                n_tokens=primary.n_batch,
                embd=0,
                n_seq_max=primary.context_params.n_seq_max,
                verbose=False,
            )
            if _memwatch is not None:
                _memwatch.mark("allocated")
            primary.input_ids = np.ndarray((primary._n_ctx,), dtype=np.intc)
            logits_rows = primary._n_ctx if primary._logits_all else 1
            primary.scores = np.ndarray(
                (logits_rows, primary._n_vocab), dtype=np.single
            )
            primary._candidates = internals.LlamaTokenDataArray(
                n_vocab=primary._n_vocab
            )
            primary.n_tokens = 0
            primary._sampler = None
            primary._sampling_ctx = None
        if self._spec is not None:
            try:
                self._spec.create_ctx(primary._ctx)
            except (
                Exception
            ) as exc:  # noqa: BLE001 — serve plain, never fail the rebuild
                log.exception("⚠️ DFlash drafter rebuild FAILED — speculation off")
                self._spec.disable(f"rebuild failed: {exc}")
        heads, reasoning_heads = self._pin_batched_heads()
        if self._engine is not None:
            self._engine._persona_heads = heads
            self._engine._reasoning_heads = reasoning_heads
        self._demote_batched_snapshots()
        # Flow pins die with the context too — clear so the next use BUILDs
        # fresh instead of forking dead cells.
        _eng = getattr(self, "_engine", None)
        if _eng is not None and getattr(_eng, "_flow_pins", None):
            _n = len(_eng._flow_pins)
            _eng._flow_pins.clear()
            log.info("🔁 batched rebuild cleared %d flow pin(s)", _n)
        self._h_context_refreshes += 1
        log.info(
            "🧼 batched context rebuilt + heads re-pinned in %.2fs",
            time.perf_counter() - started,
        )
        if _memwatch is not None:
            _memwatch.__exit__(None, None, None)

    def _table_token_ids(self) -> tuple:
        """(bare-table-markup ids, whitespace-only ids) of the primary model,
        for the repetition guard's empty-cell allowance
        (inference/repetition.py). Built once per loaded model (~0.25 s over
        muse's 202k vocab); an unreadable vocab yields empty sets, i.e. the
        strict guard."""
        from inference.repetition import table_token_classes

        model = getattr(self._primary_instance, "_model", None)
        if model is None:
            return frozenset(), frozenset()
        cached = getattr(self, "_table_ids", None)
        if cached is not None and cached[0] is model:
            return cached[1]
        try:
            ids = table_token_classes(
                model.n_vocab(),
                lambda t: model.token_to_piece(t).decode("utf-8", "replace"),
            )
        except Exception:  # noqa: BLE001 — the strict guard is the safe default
            log.exception("markup token scan failed — strict repetition guard")
            ids = (frozenset(), frozenset())
        self._table_ids = (model, ids)
        return ids

    def _warm_batched(self) -> None:
        """Warm the batched context: pin every persona's static head on its
        band seq, create the working seats, and start the decode engine.

        Runs in a threadpool during initialize(): each head is evaluated on
        seq 0 (a WORKING seat id in this layout) and pinned on the batched
        seq map's persona band."""
        from inference.batched_engine import BatchedEngine, SeqSlot

        primary = self._primary_instance
        seq_map = self._batched_seq_map()
        # The drafter attaches BEFORE the heads are pinned: every target decode
        # from here on (head evals included) must reach its KV.
        self._spec = self._make_drafter(primary)
        heads, reasoning_heads = self._pin_batched_heads()

        _flow_slots = len(seq_map.flow_seqs)
        if _flow_slots:
            log.info("flow band ACTIVE in batched mode (%d slots)", _flow_slots)
        elif getattr(self.config.model, "flow_kv_cache", False):
            log.warning(
                "⚠️ flow_kv_cache is ON but the batched seq map allocated NO "
                "flow slots — the stateless flow cache is inert this boot"
            )

        # Seats carry the per-STREAM ceiling (min of pool allocation and
        # trained range) — the pool may be far larger than any one stream
        # is allowed to grow (the swarm/model context split).
        _seat_ctx = self._stream_ctx_limit() or primary._n_ctx
        self._engine_seats = [
            SeqSlot(seq=i, _n_ctx=min(int(primary._n_ctx), int(_seat_ctx)))
            for i in range(self._pool_size)
        ]

        gen_cfg = self.config.generation
        capture_dir = getattr(getattr(self.config, "logging", None), "directory", None)
        engine = BatchedEngine(
            primary,
            seq_map,
            n_batch=int(getattr(self.config.model, "n_batch", 2048) or 2048),
            prefill_chunk=getattr(self.config.resources, "batched_prefill_chunk", None),
            persona_heads=heads,
            capture_dir=str(capture_dir or "./logs"),
            seats=self._engine_seats,
            rebuild_fn=self._rebuild_batched_context,
            memory_profile=(
                "hybrid"
                if getattr(self.config.model, "hybrid_batched", False)
                else "full"
            ),
        )
        engine.family = self.config.model.family
        engine.count_shared_head_once = bool(
            getattr(self.config.resources, "count_shared_head_once", False)
        )
        if engine.count_shared_head_once:
            log.info(
                "🧮 pool accounting: a seat's fork of a pinned head is counted "
                "ONCE, with the head (resources.count_shared_head_once)"
            )
        engine._long_cycle_enabled = gen_cfg.long_cycle_guard_enabled is not False
        if gen_cfg.repetition_guard_enabled is not False:
            from inference.repetition import (
                DEFAULT_MAX_CYCLE_PERIOD,
                DEFAULT_MAX_RUN,
                DEFAULT_MIN_CYCLE_REPS,
            )

            markup, space = self._table_token_ids()

            def _guard_factory() -> RepetitionGuard:
                return RepetitionGuard(
                    max_run=gen_cfg.repetition_max_run or DEFAULT_MAX_RUN,
                    max_cycle_period=(
                        gen_cfg.repetition_max_cycle_period or DEFAULT_MAX_CYCLE_PERIOD
                    ),
                    min_cycle_reps=gen_cfg.repetition_min_cycle_reps
                    or DEFAULT_MIN_CYCLE_REPS,
                    markup_tokens=markup,
                    space_tokens=space,
                )

            engine._repetition_guard_factory = _guard_factory
        else:
            engine._repetition_guard_factory = lambda: None
        engine._reasoning_heads = reasoning_heads
        engine._spec = self._spec
        # windowed sliding-window caches (0 = none): the rewind checks the window
        engine._swa_window = int(getattr(self, "_swa_window", 0) or 0)
        engine._spec_max_streams = getattr(
            self.config.model, "speculative_max_streams", None
        )
        scheme = getattr(self.config.model, "speculative_scheme", None)
        if scheme is not None and self._spec is not None:
            # Clamped to the drafter's own n_max (a DFlash block holds at most
            # block_size - 1 drafts), which may be below the config's.
            n = int(self._spec.n_max)
            engine.set_draft_scheme([min(int(k), n) for k in scheme])
            log.info(
                "🚀 drafting by load: %s drafts a stream for 1 .. %d streams "
                "writing, plainly from %d",
                list(engine._spec_scheme),
                len(scheme),
                len(scheme) + 1,
            )
        # The restricted profile without recurrent state (a sliding-window model
        # on windowed caches): rejected draft rows are plain attention cells, cut
        # inside the window and checked there (BatchedEngine._rewind_seq).
        engine._recurrent = bool(self._is_hybrid)
        asked = self._rs_ring()
        if asked and not self._is_hybrid:
            log.info(
                "🪟 drafter on windowed caches: no recurrent state, so no rollback "
                "ring -- each cut of rejected rows is checked against the window "
                "(%d) the sequence still holds",
                int(getattr(self, "_swa_window", 0) or 0),
            )
        elif asked:
            engine._rs_ring = self._granted_ring(primary)
            if engine._rs_ring >= asked:
                log.info(
                    "🪢 recurrent rollback ring: %d snapshots a sequence "
                    "(n_rs_seq), for the drafter's rejected rows",
                    engine._rs_ring,
                )
            else:
                log.warning(
                    "🪢 recurrent rollback ring: asked for %d, the context has %d "
                    "-- this architecture's recurrent state cannot be rolled "
                    "back, so the drafter will not draft",
                    asked,
                    engine._rs_ring,
                )
        # Cells the engine cannot see: the snapshot band lives in the backend's
        # registry, and under kv_unified those pins are free until their source
        # seat is cleared — then they are not. Admission over-reported free
        # cells by exactly this amount before 2026-08-25.
        engine.extra_occupancy_fn = self._batched_band_occupancy
        # per pin, so cells a seat shares with a pin count once (2026-12-01)
        engine.extra_occupancy_by_key_fn = self._batched_band_by_key
        for seat in self._engine_seats:
            seat._engine_ref = engine
        engine.start()
        self._engine = engine

    def _batched_band_occupancy(self) -> int:
        """Cells pinned on the snapshot band, for the engine's admission math.

        CALLED ON THE DECODE THREAD from _free_cells, so it reads CACHED INTS
        only — no ctypes, no _ctx dereference. Three server-killing SIGSEGVs
        are documented at the n_ctx_seq read below for exactly that reason,
        and test_n_ctx_seq_health_read.py enforces it.

        Live pins (_batched_snap_seqs), not registry flags: a refresh demotes
        pins while leaving registry entries behind, and counting the stale
        ones would shrink the pool permanently.
        """
        return sum(v["cells"] for v in self._batched_band_by_key().values())

    def _batched_band_by_key(self) -> Dict[str, dict]:
        """_batched_band_occupancy per pin key (cached ints only, decode thread):
        {key: {cells, static_len, persona}}. The engine subtracts the cells a
        pin shares with a live seat (SeqSlot.shared_pins) and with its persona
        head (the first static_len cells), so those count once."""
        out: Dict[str, dict] = {}
        for key in list(self._batched_snap_seqs):
            entry = self._snap_registry.get(key)
            if not entry:
                continue
            static_len = int(entry.get("static_len") or 0)
            out[key] = {
                "cells": static_len + len(entry.get("dyn_tokens") or ()),
                "static_len": static_len,
                "persona": entry.get("persona", "default"),
            }
        return out

    async def _drain_for_refresh(self, reason: str) -> bool:
        """Close admissions and drain the batched pool for a refresh.

        Phase 1 (finish period): new acquires queue on the admission gate;
        in-flight work gets ``_refresh_drain_s`` to finish naturally.
        Phase 2 (force-clear) — RECOVERY REASONS ONLY: remaining sessions
        are expired through the SessionManager's normal expiry path, then
        any still-live streams are retired with a retriable error.

        PROACTIVE refreshes are POLITE (operator, 2026-08-03): a rot-
        clearing rebuild is never worth killing live work. When the finish
        period expires with a generation still running, a proactive refresh
        DEFERS — returns False, the caller aborts, and the cap re-fires at
        the next request boundary, which on a sequential agent workload is
        the natural between-turns quiet point. The bartowski laguna run
        made the cost concrete: the 30-min cap evicted a 52k-token batch
        generation — coherent, win-path-analyzing work — 2/3 of the way
        through, and the retry was doomed to the same wall. Force-clear
        remains for recovery reasons (decode-fatal latch heal), where the
        context is already broken and there is no work worth preserving.

        A POLITE drain clears on ``_active_generations == 0`` ALONE — idle
        checked-out seats do NOT block it. A memoryful session holds its
        seat for its whole life, so requiring ``_checked_out == 0`` made
        the predicate unsatisfiable on any session workload: every drain
        was a guaranteed full-window admission blackout followed by a
        deferral, re-fired seconds later (bartowski retry, 2026-08-02:
        ~5min blocked per ~15s worked from 17:53 on, with the GPU idle
        long enough for Metal to unwire the weights each cycle). Held-but-
        idle seats are safe to rebuild under: the admission gate is closed
        and ``generation_guard`` waits on it BEFORE incrementing, so no
        new GPU work can start; session seq state demotes to cold and the
        next fork re-prefills (the same path the fatal latch-heal rebuild
        has always exercised mid-session). Recovery drains keep the full
        both-zero predicate — force-clear genuinely empties the pool.

        Returns True when the pool is clear (caller refreshes); the gate is
        REOPENED BY THE CALLER's finally, not here.
        """
        polite = reason.startswith("proactive")
        self._refresh_admission_gate.clear()
        log.info(
            "🧼 refresh drain (%s): admissions gated; %d seat(s) out, "
            "%d generation(s) live; window %.0fs",
            reason,
            self._checked_out,
            self._active_generations,
            self._refresh_drain_s,
        )
        deadline = time.monotonic() + self._refresh_drain_s
        while time.monotonic() < deadline:
            if self._active_generations == 0 and (polite or self._checked_out == 0):
                if polite and self._checked_out > 0:
                    log.info(
                        "🧼 polite drain clear with %d idle seat(s) held — "
                        "sessions demote to cold and re-fork after the rebuild",
                        self._checked_out,
                    )
                return True
            await asyncio.sleep(1.0)

        # Polite deferral: proactive refreshes never force. Live work wins;
        # the cap re-fires at the next request boundary.
        if polite:
            log.info(
                "🧼 refresh deferred (%s): %d seat(s) out, %d generation(s) "
                "live at the finish deadline — live work wins; retrying at "
                "the next quiet boundary",
                reason,
                self._checked_out,
                self._active_generations,
            )
            return False

        # Force-clear stragglers (recovery reasons only).
        if self._session_expirer is not None and self._checked_out > 0:
            try:
                n = await self._session_expirer(
                    f"context refresh drain deadline ({reason})"
                )
                log.warning("🧼 refresh drain: force-expired %d session(s)", n)
            except Exception:  # noqa: BLE001 — drain must not die on expiry
                log.exception("refresh drain: session expiry failed")
        if self._engine is not None and self._active_generations > 0:
            try:
                n = await run_in_threadpool(
                    self._engine.evict_all_streams,
                    "context refresh — stream retired; retry lands on the fresh context",
                )
                log.warning("🧼 refresh drain: evicted %d stream(s)", n)
            except Exception:  # noqa: BLE001
                log.exception("refresh drain: stream eviction failed")
        # Short settle for the releases to land.
        settle = time.monotonic() + self._refresh_settle_s
        while time.monotonic() < settle:
            if self._checked_out == 0 and self._active_generations == 0:
                return True
            await asyncio.sleep(1.0)
        log.error(
            "⚠️ refresh drain failed to clear the pool (%d out, %d live)",
            self._checked_out,
            self._active_generations,
        )
        return False

    async def refresh_context(self, reason: str = "manual") -> dict:
        """Drop + rebuild the shared ``llama_context`` in-process to clear the
        LLMVP-process-level output rot WITHOUT a process restart or reboot
        (_refresh_batched: the decode thread parked, heads re-pinned). Resets
        the refresh counter.
        """
        if self._primary_instance is None:
            return {"refreshed": 0, "reason": reason, "status": "not_initialized"}
        started = time.perf_counter()
        # One rebuild at a time (_scaling_lock): a recovery refresh and the
        # proactive loop must not rebuild the shared context under each other.
        async with self._scaling_lock:
            return await self._refresh_batched(reason, started)

    async def _refresh_batched(self, reason: str, started: float) -> dict:
        """refresh_context's batched branch; the caller holds _scaling_lock."""
        # Batched refresh: park the decode thread at a step boundary,
        # rebuild the shared context + re-pin heads, resume. Only sound
        # with no live streams; idle checked-out seats are fine (gate
        # closed + generation_guard means they cannot start work, and
        # session seq state demotes to cold / re-forks). When busy:
        # - drain disabled (legacy): defer — the caller retries later.
        # - drain enabled: close the admission gate, give in-flight work
        #   the drain window to finish, then force-clear stragglers
        #   (sessions expire through their normal listener path; streams
        #   retire RETRIABLE — the same client recovery as KV eviction)
        #   and refresh. This is what makes the timed cap actually land
        #   under continuous multi-mission load (2026-07-16 souring:
        #   two arms kept the pool busy for 8.5h and every refresh
        #   deferred while both wedged on stub rewrites).
        if self._checked_out > 0 or self._active_generations > 0:
            if self._refresh_drain_s <= 0:
                self._h_refresh_deferred += 1
                return {
                    "refreshed": 0,
                    "reason": reason,
                    "status": "deferred_busy",
                }
            drained = await self._drain_for_refresh(reason)
            if not drained:
                self._h_refresh_deferred += 1
                self._refresh_admission_gate.set()
                return {
                    "refreshed": 0,
                    "reason": reason,
                    "status": "drain_timeout",
                }
        engine = self._engine
        try:
            await run_in_threadpool(engine.pause)
            try:
                await run_in_threadpool(self._rebuild_batched_context)
                engine._batch = None  # re-allocate against the fresh context
                self._h_requests_since_refresh = 0
                self._last_refresh_monotonic = time.monotonic()
            finally:
                engine.resume()
        finally:
            # Reopen admissions whatever happened — queued acquirers
            # must never starve behind a failed refresh.
            self._refresh_admission_gate.set()
        elapsed = time.perf_counter() - started
        log.info(
            "✅ Batched context refresh #%d in %.2fs (reason=%s)",
            self._h_context_refreshes,
            elapsed,
            reason,
        )
        return {
            "refreshed": 1,
            "reason": reason,
            "status": "ok",
            "elapsed_s": round(elapsed, 3),
            "total_refreshes": self._h_context_refreshes,
        }

    async def _refresh_loop(self) -> None:
        """Proactively refresh the context to pre-empt the LLMVP-process rot (both
        stub-emission souring and the no-task-confusion thrashing that drove missions
        to 0 goals) BEFORE it spoils a run — a premature ~0.85s refresh beats a spoiled
        mission. Two triggers:

          (a) OPPORTUNISTIC — idle (no pinned session, no generation in flight) AND
              `requests_since_refresh >= interval`. Cheap (~0.85s, no drain) and lands
              at a natural session/mission gap. Preferred when it can fire.
          (b) TIME-BASED CAP — `>= refresh_seconds` since the last refresh, fired even
              while BUSY. This is the fix for continuous load: a long mission never goes
              idle, so (a) alone starved (~665 requests / 1h40m before a gap) and a run
              soured. refresh_context drains in-flight first, so the only "cost" is the
              current generation finishing normally (real work) + the ~0.85s rebuild.

        refresh_context closes the scaling gate + drains, so nothing sneaks in
        mid-rebuild either way.
        """
        self._last_refresh_monotonic = time.monotonic()
        while True:
            try:
                await asyncio.sleep(15)
                if self._primary_instance is None:
                    continue
                reason = self._refresh_decision()
                if reason:
                    log.info(
                        "🧼 proactive refresh (%s): %d req since last "
                        "(interval %d), cap %ds — rebuilding context",
                        reason,
                        self._h_requests_since_refresh,
                        self._refresh_interval,
                        self._refresh_seconds,
                    )
                    await self.refresh_context(reason=reason)
            except asyncio.CancelledError:
                return
            except Exception:
                # A refresh failure must NEVER kill this loop: the task
                # object is held forever, so a dead loop is SILENT (asyncio
                # only reports unretrieved exceptions at GC) and every future
                # auto-refresh is lost — the 2026-07-16 18:12 drain fired,
                # threw somewhere after its first phase, and the server ran
                # the evening with no anti-souring protection and no
                # traceback. Log loudly, back off, keep looping.
                log.exception("💥 proactive refresh attempt failed — loop continues")
                await asyncio.sleep(60)

    def _refresh_decision(self) -> Optional[str]:
        """Should the proactive refresh fire now? None = no.

        BOTH triggers require no instance checked out: a pinned session
        between turns would have its context rebuilt to static-only under
        it, silently vanishing every prior turn (refresh_context drains
        generations, not sessions — the original time-capped branch fired
        through pinned sessions). Deferral is bounded in practice: sessions
        end within minutes and the loop re-checks every 15s; the deferred
        counter makes starvation visible in health.
        """
        if self._scaling_lock.locked():
            # A heal, refresh or scale is rebuilding right now; its re-warm
            # is not counted below, so "idle" would be a lie. Re-check next
            # tick rather than queue a second rebuild behind it.
            return None
        idle = self._checked_out == 0 and self._active_generations == 0
        since = self._h_requests_since_refresh
        now = time.monotonic()
        elapsed = now - (self._last_refresh_monotonic or 0.0)
        if not idle:
            self._last_busy_monotonic = now
        if self._refresh_quiet_s > 0:
            # Neither trigger fires until the server has been quiet this long.
            last = max(
                self._last_request_monotonic or 0.0, self._last_busy_monotonic or 0.0
            )
            if not idle or (last and now - last < self._refresh_quiet_s):
                return None
        if idle and since >= self._refresh_interval:
            return "proactive-interval"
        if since > 0 and elapsed >= self._refresh_seconds:
            if self._checked_out > 0 or self._active_generations > 0:
                if self._refresh_drain_s > 0:
                    # Drain enabled: fire anyway — refresh_context gates
                    # admissions, drains the finish window, force-clears
                    # stragglers. This is the fix for continuous
                    # multi-mission load, where the busy check above
                    # deferred forever while the process soured.
                    return "proactive-timed-drain"
                self._h_refresh_deferred += 1
                return None
            return "proactive-timed"
        return None

    async def _seat_reaper_loop(self) -> None:
        """Backstop for leaked batched seats: a consumer that vanishes
        without releasing (lazily-finalized asyncgen chain after a watchdog
        cancel) strands its seat checked out forever — reproduced live as 30
        phantom seats / zero decode / terminal wedge. The deterministic
        drains (shielded aclose + cancel-proof release/acquire) make the
        common paths leak-free; this loop reclaims whatever still slips
        through.

        Every 60s: any LEASED, unpinned seat with no live engine stream
        accrues a strike; two consecutive strikes (>60s idle-while-leased,
        comfortably past the acquire→submit gap) → loud warning + reclaim
        through the normal release path. Two strikes count only when no
        stream was admitted onto the seat or retired from it between them,
        and a seat whose release is in flight takes no strike at all
        (2026-12-04: a 60 s answer put strike one in its lease's
        acquire→submit gap and strike two 17 ms after its retirement, while
        its consumer's release waited on the clear; the seat was requeued
        twice and every stream on it failed until the restart). Deliberately NOT gated on
        _active_generations — the session orphan reaper self-disabled on
        exactly that counter when the leak inflated it. Counter drift is
        reported log-only: a GC-finalized guard still decrements later, so
        auto-correcting _active_generations here would double-count.
        """
        strikes: Dict[int, int] = {}
        while True:
            try:
                await asyncio.sleep(60)
                await self._seat_reaper_sweep(strikes)
            except asyncio.CancelledError:
                return
            except Exception:
                log.exception("💥 seat reaper sweep failed — loop continues")
                await asyncio.sleep(60)

    async def _seat_reaper_sweep(self, strikes: Dict[int, int]) -> None:
        """One reaper pass (see _seat_reaper_loop). ``strikes`` carries the
        per-seat consecutive-miss count across sweeps."""
        engine = self._engine
        if engine is None:
            return
        # FOURTH LIVE STATE (2026-10-10, the seq-6 incident): callers lease
        # a seat and THEN wait the admission gates in generation_guard, so
        # while a refresh drain or a scaling op holds a gate closed, a lease
        # can sit blocked for minutes with no StreamState, no _waiting
        # entry and no install -- the reaper read it as leaked, reclaimed
        # it 107 s into a refresh, and the blocked holder then decoded on a
        # seat already handed to someone else. No sweep runs while a gate
        # is closed, and strikes restart afterwards: a genuinely leaked
        # seat is only reclaimed once the gates are open again.
        gates = (
            getattr(self, "_refresh_admission_gate", None),
            getattr(self, "_scaling_gate", None),
        )
        if any(g is not None and not g.is_set() for g in gates):
            strikes.clear()
            return
        from inference.batched_engine import StreamPhase

        try:
            # LIVE = admitted streams AND queued admissions. A request the
            # engine parked in _waiting (QUEUE verdict — not enough free
            # cells) holds its pre-acquired seat but has no StreamState yet,
            # so a snapshot of _streams alone calls its seat orphaned. That
            # false positive IS the seq-wedge (2026-08-19, X=1764/Y=9595):
            # the reaper reclaimed a parked large request's seat, its
            # clear_seat landed between the admitted stream's prefill
            # chunks, and the KV lost 7,830 positions mid-flight. Queue
            # waits under contention run minutes — far past two sweep
            # strikes — and only LARGE prompts queue, which is why every
            # capture involved a large-prompt handoff. Both sets are read
            # inside one control op: the decode thread owns _streams and
            # _waiting, so this is the only race-free vantage.
            # And each seat's stream count, read on the decode thread too:
            # a lease that served a stream since the last sweep was in use.
            seats = list(self._engine_seats)
            live, seen = await asyncio.wrap_future(
                engine.control(
                    lambda: (
                        {
                            id(s.slot)
                            for s in engine._streams.values()
                            if s.phase is not StreamPhase.DONE
                        }
                        | {id(r.slot) for r in engine._waiting if r.slot is not None},
                        {id(seat): getattr(seat, "streams_seen", 0) for seat in seats},
                    )
                )
            )
        except Exception:  # noqa: BLE001 — engine busy/parked, try next sweep
            return
        # THIRD LIVE STATE (2026-08-27 01:00-02:30, 19 false reclaims): a
        # batched-vision seat between acquire and stream submit — encode +
        # multimodal install, seconds to a minute under the encode lock —
        # has no StreamState and no _waiting entry. Same class as the
        # 2026-08-19 parked-admission wedge above; same fix shape: union
        # the installing registry (event-loop-mutated, race-free here).
        live = live | set(getattr(self, "_vision_installing", ()) or ())
        now = time.monotonic()
        for seat in list(self._engine_seats):
            leased = getattr(seat, "_leased_at", None)
            if (
                leased is None
                or seat.pinned
                or id(seat) in live
                or getattr(seat, "_releasing", False)
            ):
                strikes.pop(id(seat), None)
                continue
            # STRIKES ARE PER LEASE, not per seat: tonight's captures show
            # "leased 2s — reclaiming" because a fresh lease inherited the
            # PREVIOUS lease's strike. Key the count to the lease timestamp
            # and reset when it changes.
            # AND PER STRETCH OF IDLENESS (2026-12-04): a stream admitted
            # or retired between two sweeps means the seat was working, even
            # if neither sweep caught it at it. Start the count again.
            now_seen = seen.get(id(seat), 0)
            prev = strikes.get(id(seat))
            if prev is None or prev[0] != leased or prev[2:3] != (now_seen,):
                strikes[id(seat)] = (leased, 1, now_seen)
                continue
            strikes[id(seat)] = (leased, prev[1] + 1, now_seen)
            if strikes[id(seat)][1] < 2:
                continue
            strikes.pop(id(seat), None)
            log.warning(
                "🧹 seat reaper: seat seq %d leased %.0fs with no live "
                "stream — reclaiming (consumer cancelled without releasing?)",
                seat.seq,
                now - leased,
            )
            # Mark BEFORE releasing: a late duplicate release from the
            # leaked consumer (however it interleaves) hits the
            # _reaper_reclaimed guard in release_instance and is ignored;
            # acquire clears the mark on the next lease.
            self._reaper_reclaimed.add(id(seat))
            if not await self._release_seat(seat):
                # the engine refused the clear: the lease is live after all,
                # and its holder's own release must not be swallowed
                self._reaper_reclaimed.discard(id(seat))
        if self._active_generations > len(live) + len(strikes):
            log.warning(
                "⚠️ counter drift: _active_generations=%d vs engine "
                "active_streams=%d — a generation guard likely awaits GC "
                "finalization (log-only, self-corrects when the guard "
                "finalizes)",
                self._active_generations,
                len(live),
            )

    @staticmethod
    def _is_fatal_decode(exc: Exception) -> bool:
        """Codes that mean the CONTEXT is unusable, not that the caller erred.

        -3 (GGML_STATUS_FAILED) latches the Metal backend. -2 is an allocation
        failure. -1 is normally a caller bug — an empty or oversized batch — but
        it is included because it is what the SAME fault re-presents as after a
        rebuild: the Hy3 40960 rung failed -3 on its static eval, healed, then
        returned -1 "Invalid input batch (exceeding capacity)" on every attempt
        with an unchanged 1,800-token batch that fits n_batch 2048 comfortably.
        A batch that was valid before a rebuild and invalid after it is a
        context that cannot serve, not a malformed request.
        """
        s = str(exc)
        return any(f"code {c}" in s for c in ("-3", "-2", "-1"))

    def _mark_decode_failure(self, inst: Any, exc: Exception) -> None:
        """Record a fatal decode failure and flag the instance for a context
        refresh. The Metal backend's sticky error latch means THIS context
        will fail every subsequent decode. The failing turn still errors
        (caller sees it); a session on it is torn down (session_manager)."""
        self._h_decode_failures += 1
        # Already rebuilt since the last failure and failing again? Then the
        # rebuild is not the cure and repeating it just burns time while the
        # weights stay resident.
        if getattr(inst, "_healed_since_failure", False):
            self._consecutive_unhealed_decode_failures += 1
        inst._healed_since_failure = False
        inst._needs_context_refresh = True
        log.error(
            "💥 fatal decode failure #%d on instance [%s]: %s — context "
            "flagged for refresh (Metal error latch: this context cannot "
            "decode again until rebuilt; check preceding ggml lines for the "
            "root command-buffer failure, e.g. Insufficient Memory)",
            self._h_decode_failures,
            getattr(inst, "_persona", "default"),
            exc,
        )
        self._maybe_declare_unservable()

    # How many heal-then-fail-again cycles before the configuration is called
    # unservable. 2 means: rebuild once, fail again, rebuild once more, fail
    # again — no reasonable transient survives that.
    _UNHEALED_LIMIT = int(os.environ.get("OURO_UNHEALED_DECODE_LIMIT", "2"))

    def _maybe_declare_unservable(self) -> None:
        """Stop serving when rebuilding the context stops helping.

        THE PROCESS EXITS rather than merely refusing work, and that is the
        point: a server stuck in a heal/fail loop is holding its weights
        resident — 108 GB in the case that motivated this — while the decode
        that cannot fit keeps asking the allocator for more. On 2026-07-28 that
        state preceded a hard reboot by two rungs of a context ladder. Releasing
        the memory is the only action that protects the machine; refusing
        requests while still holding it does not.

        Exit is via SIGTERM to self so the normal shutdown path runs (the pool
        drains rather than leaking, which a hard kill does not do — see the
        single-instance pool leak of 2026-07-19).
        """
        if self._unservable:
            return
        if self._consecutive_unhealed_decode_failures < self._UNHEALED_LIMIT:
            return
        self._unservable = True
        log.error(
            "🛑 UNSERVABLE: %d fatal decodes survived a context rebuild. This "
            "is not a latch — the configuration cannot decode. Holding %s "
            "resident while retrying is what precedes a machine reboot, so "
            "this process is shutting down. Lower n_ctx (the last "
            "measured-decodable value belongs in the config) or reduce the "
            "model; raising kv_preflight_gb is how the guard gets bypassed, "
            "not how the load is made to fit.",
            self._consecutive_unhealed_decode_failures,
            getattr(getattr(self, "config", None), "model", None)
            and getattr(self.config.model, "name", "the model")
            or "the model",
        )
        try:
            import signal as _signal

            os.kill(os.getpid(), _signal.SIGTERM)
        except Exception:  # noqa: BLE001 — never mask the original decode error
            log.exception("could not signal self; the flag stays set")

    @staticmethod
    def _context_kv_unified(inst: Any) -> Optional[bool]:
        """Whether ``inst``'s context was BUILT with kv_unified, when it can
        say: ouro's compat keeps the options dict, the fork the ctypes params
        struct. None when it cannot tell (test doubles)."""
        params = getattr(inst, "context_params", None)
        if params is None:
            return None
        opts = getattr(params, "options", None)
        if isinstance(opts, dict):
            return bool(opts["kv_unified"]) if "kv_unified" in opts else None
        val = getattr(params, "kv_unified", None)
        return val if isinstance(val, bool) else None

    def _reasoning_graft_refusal(self, inst: Any = None) -> Optional[str]:
        """Why this boot cannot build reasoning heads as SHORT-WINDOW GRAFTS
        (inference/head_graft.py), or None when it can. Equal head lengths are
        checked per head (plan_graft); this covers what holds for every head:

        * model.reasoning_head_graft (default true: "supported where
          available", the operator 2026-12-04);
        * an attention-only model: a recurrent state cannot be assembled from
          pieces (dev/effort_line/HYBRID_CHECK.md);
        * ONE unified KV cell pool: across split streams llama.cpp's seq_cp
          ABORTS the process on a partial range (GGML_ASSERT "seq_cp() is only
          supported for full KV buffers") -- no exception would reach us, so
          an instance that reports anything but unified also refuses;
        * full-size SWA caches: no windowed cache, no per-sequence window
          streams (the dsv4 caches keep no shared cells).
        The effort spec's two or more lines are _reasoning_head_swap's own
        condition (no pins otherwise)."""
        mcfg = getattr(self.config, "model", None)
        if not bool(getattr(mcfg, "reasoning_head_graft", True)):
            return "model.reasoning_head_graft is false"
        if self._is_hybrid:
            return "hybrid/recurrent model: a recurrent state cannot be grafted"
        if not bool(getattr(mcfg, "kv_unified", False)):
            return "kv_unified is false: a partial cross-seq copy needs one cell pool"
        if inst is not None and self._context_kv_unified(inst) is False:
            return "the context was built without kv_unified"
        if int(getattr(self, "_swa_window", 0) or 0) > 0:
            return "windowed sliding-window cache (swa_full: false)"
        if self._per_seq_window_streams():
            return f"per-sequence window streams ({self._header_arch()})"
        return None

    def _reasoning_graft_window(self) -> int:
        """model.reasoning_head_graft_window: tokens recomputed after the last
        changed one (>= 1; the one-token graft fails, see head_graft)."""
        raw = getattr(
            getattr(self.config, "model", None),
            "reasoning_head_graft_window",
            GRAFT_DEFAULT_WINDOW,
        )
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            return GRAFT_DEFAULT_WINDOW

    def _log_reasoning_pins(
        self, built: list, window: int, where: str, started: float
    ) -> None:
        """The one pin-summary line: which method built each head, and why.
        ``built`` is [(name, n_tokens, GraftPlan | the full build's reason)].
        INFO the first time a method mix is seen (a pool's N slots and every
        refresh repeat it), DEBUG after."""
        grafted = [(n, k, h) for n, k, h in built if isinstance(h, GraftPlan)]
        full: Dict[str, list] = {}
        for name, n_tok, how in built:
            if not isinstance(how, GraftPlan):
                full.setdefault(how, []).append(f"{name} {n_tok} tok")
        parts = []
        if grafted:
            parts.append(
                f"graft (window {window}): "
                + ", ".join(
                    f"{n} {h.recomputed}/{k} tok recomputed" for n, k, h in grafted
                )
            )
        for why, heads in full.items():
            parts.append(f"full ({why}): " + ", ".join(heads))
        tail = [where, f"{1000 * (time.perf_counter() - started):.0f} ms"]
        if grafted:
            shared = sum(h.shared for _, _, h in grafted)
            tail.insert(0, f"{shared:,} head cells shared with the default head")
        key = (
            where,
            tuple((n, "graft" if isinstance(h, GraftPlan) else h) for n, _, h in built),
        )
        seen = getattr(self, "_reasoning_pin_logged", None)
        if seen is None:  # a backend assembled without __init__ (test doubles)
            seen = self._reasoning_pin_logged = set()
        level = logging.DEBUG if key in seen else logging.INFO
        seen.add(key)
        log.log(
            level,
            "🧠 pinned %d reasoning heads by %s | %s",
            len(built),
            " | ".join(parts),
            " | ".join(tail),
        )

    def _resolve_head(self, effort: Any):
        """THE ONE resolution (formats/effort.resolve_effort) of a request's
        effort against THIS backend's model config: the ResolvedEffort whose
        ``line`` keys the pinned heads. None when the family has no spec.

        Replaces _clamp_reasoning_level (2026-08-16, operator: a request for
        xhigh on a family whose map stops at high serves HIGH — "give the
        highest ceiling that exists" — rather than silently falling through
        to the default). The nearest-point rule does that for every site:
        100 resolves to the family's top point, and every point's line is
        either the default head's or pinned."""
        if self._effort_schema is None:
            return None
        from formats.effort import resolve_effort

        return resolve_effort(
            self._effort_schema, effort, model_cfg=getattr(self.config, "model", None)
        )

    def _current_reasoning_line(self, inst: Any) -> str:
        """The line of the head the instance holds now. None on the tracker
        means the default point's (a fresh seat or a restored static)."""
        cur = getattr(inst, "_reasoning_current", None)
        return self._reasoning_default_line if cur is None else cur

    def _session_keeps_head(self, inst: Any, point: Any) -> bool:
        """Option (b) of dev/effort_line/HEAD_SWAP.md (2026-12-04): a SESSION
        on a gated family never installs a non-thinking point's head. The
        turn keeps its current head and the gate closes it. A closed gate
        silenced every turn on a thinking head (gemma-4-12b 0/12, Qwen3.8-27B
        0/8; hy3's config records zero thought), so nothing is lost, and a
        later turn's open gate always finds a head that can think. Families
        whose points all think (tekken's "none", harmony, muse) have no gate
        to close a turn, so their heads still swap freely. Stateless
        completions never ask this: they install the requested point's head,
        off heads included (head and gate agree, as in the template)."""
        if not (self._reasoning_gated and not point.think):
            return False
        log.info(
            "🧠 reasoning head kept for %s: the gate closes this turn "
            "(a gated family never installs a non-thinking head; head %r stays)",
            point.describe(),
            self._current_reasoning_line(inst),
        )
        return True

    def _warn_thinking_lost(self, inst: Any, point: Any, why: str) -> None:
        """The one edge (b) leaves (HEAD_SWAP.md §6): the turn's point thinks,
        but the head stays on a NON-thinking point's head because the swap
        to a thinking head could not happen (a refused splice, unequal head
        lengths; a missing pin). Only a config whose default_effort rests on
        a non-thinking point can get here — (b) never installs one. The turn
        is not failed; the warning names what it loses."""
        cur = self._current_reasoning_line(inst)
        if not point.think or cur not in self._reasoning_quiet_lines:
            return
        log.warning(
            "🧠 THINKING LOST this turn: %s opens the gate, but the head stays "
            "on a non-thinking point's head (%r) — %s. On a family whose head "
            "carries the switch (gemma, hy3) the turn answers without thinking.",
            point.describe(),
            cur,
            why,
        )

    def _install_reasoning_head(
        self, inst: Any, effort: Any, *, session: bool = True
    ) -> bool:
        """Fork the pinned head for ``effort``'s resolved point onto the live
        seq — the reasoning HEAD-SWAP. Whole-seq replace, so it is sound only
        at request/turn START (nothing above the head yet); the session
        manager calls it at turn 0 (``session`` False is the stateless form:
        option (b) is a session rule, see _session_keeps_head).
        Returns True if a head was installed.

        Until 2026-12-04 this returned False on every gate family (the
        stand-down, see __init__): baking the low head here at turn 0 had
        cost gemma every CoT of a tier arm (2026-08-21). (b) keeps exactly
        that protection without blocking the thinking heads."""
        point = self._resolve_head(effort)
        if point is None:
            return False
        if session and self._session_keeps_head(inst, point):
            return False
        line = point.line
        # Per-seq head install via the decode thread (control op). The
        # default point reuses the seat's persona head.
        if line == self._reasoning_default_line:
            head = self._engine._persona_heads.get(getattr(inst, "persona", "default"))
        else:
            head = self._engine._reasoning_heads.get(line)
        if head is None:
            if session:
                self._warn_thinking_lost(inst, point, "no pinned head (batched)")
            return False
        self._engine.install_head_sync(inst, head)
        inst._reasoning_current = line
        self._h_reasoning_swaps += 1
        log.info(
            "🧠 reasoning head-swap → %s (seat seq %d, %d tok, batched)",
            point.describe(),
            inst.seq,
            head.n_tokens,
        )
        return True

    def _splice_reasoning_head(self, inst: Any, effort: Any) -> bool:
        """Mid-session reasoning HEAD-SWAP SPLICE — replace ONLY the head span
        [0, head_len) of the working seq with the head ``effort``'s resolved
        point renders, leaving the session body above it intact. The per-turn
        counterpart of _install_reasoning_head (whole-seq replace,
        turn-0-only). Mechanism validated 2026-06 (alternating spike + 54-min
        corewars full-agent run: 237 swaps, 0 corruption, 0.62 ms/swap), then
        reverted; re-applied here as the adaptive router's actuator (Phase F).

        Sound iff the current and target heads have the SAME token length (the
        line tokenizes identically), so the body positions stay aligned —
        verified per call; a mismatch refuses the splice (turn proceeds on the
        current head). Returns True if the splice happened.

        ``effort`` None is a turn without an effort: it resolves to the
        default point, so the head follows the turn back to the default
        (option (e), 2026-12-04 — the gate of such a turn already renders at
        default_effort; a no-op when the default head is installed). A
        gated family's non-thinking point keeps the current head (option
        (b), _session_keeps_head). Until 2026-12-04 a gate family returned
        False here unconditionally (the stand-down: "a low splice would strip
        the activation token mid-session"); (b) is that guard, narrowed to
        the non-thinking heads.

        NEVER ON A HYBRID (2026-12-04, dev/effort_line/HYBRID_CHECK.md): a
        recurrent state integrates the whole sequence, so replacing the head
        span under a live body does not leave the body "stale", it loses the
        body's state (§25(d) measured logits off by 4.8-8.3, growing with the
        history). The turn-0 install (a whole-sequence fork) stays exact and
        is still allowed; changing level mid-session on a hybrid needs a
        replay of the body, which this path does not do."""
        point = self._resolve_head(effort)
        if point is None:
            return False
        if self._is_hybrid:
            cur = (
                getattr(inst, "_reasoning_current", None)
                or self._reasoning_default_line
            )
            if point.line != cur:
                if not getattr(self, "_hybrid_splice_warned", False):
                    self._hybrid_splice_warned = True
                    log.warning(
                        "🧠 reasoning splice refused: hybrid/recurrent model — a "
                        "mid-session head splice would lose the body's recurrent "
                        "state; the session keeps its head (%s requested). "
                        "Further refusals log at debug.",
                        point.describe(),
                    )
                else:
                    log.debug("hybrid: splice to %s refused", point.describe())
            return False
        if self._session_keeps_head(inst, point):
            return False
        line = point.line
        cur = self._current_reasoning_line(inst)
        if line == cur:
            return False
        if line == self._reasoning_default_line:
            head = self._engine._persona_heads.get(getattr(inst, "persona", "default"))
        else:
            head = self._engine._reasoning_heads.get(line)
        if head is None:
            self._warn_thinking_lost(inst, point, "no pinned head (batched)")
            return False
        if not self._engine.splice_head_sync(inst, head):
            self._warn_thinking_lost(
                inst,
                point,
                f"the seat refused the splice ({head.n_tokens}-token head vs "
                f"its {getattr(inst, 'static_len', '?')}-token static)",
            )
            return False
        inst._reasoning_current = line
        self._h_reasoning_swaps += 1
        log.info(
            "🧠 reasoning head-splice → %s (seat seq %d, batched, body intact)",
            point.describe(),
            inst.seq,
        )
        return True

    def _window_resident_seq(self, inst: Any, n_keep: int) -> int:
        """Slide the resident session window: drop the oldest ~half of the live
        conversation — positions [n_keep, n_keep+n_discard) — and shift the recent
        tail down by n_discard, keeping the static head [0, n_keep) intact. Lets a
        deep session run PAST n_ctx (the oldest turns fall out of context) instead
        of the backend raising at the context-window guard. Only the tail BEYOND
        the static head is shifted, so the static-prefix positions (pos_min=0) are
        never touched (the seq_add corruption the reasoning strip warned about hit
        spans that included the head). Returns the new n_tokens."""
        return self._engine.window_seat_sync(inst, n_keep)

    # ------------------------------------------------------------------
    # Semi-permanent session snapshots (hot seq band + cold token list)
    # ------------------------------------------------------------------

    def _ask_can_shift(self) -> Optional[bool]:
        """Can this arch host the resident cache? Asked ALWAYS, acted on only
        when requested. Returns None when the question cannot be put (a test
        double, or a binding without the call) — None means UNKNOWN and must
        never be collapsed to False, which would read as a measured 'no'."""
        try:
            return bool(self._primary_instance._ctx.memory_can_shift())
        except Exception:  # noqa: BLE001 — a probe must not break a load
            log.debug("memory_can_shift() unavailable", exc_info=True)
            return None

    def _session_strategy(self) -> str:
        """Which per-turn KV mechanism this server will ACTUALLY use.

        Derived, never declared: `resident_seq_cache: true` in a config is a
        REQUEST that the can_shift gate may deny, and the denial silently lands
        on a different path. Naming the effective strategy is the difference
        between a fact and an inference."""
        if self._resident_active:
            return "resident"
        # Only two strategies exist. The legacy save_state splice was deleted
        # 2026-07-30 and the validator refuses `session_full_replay: false`, so
        # non-resident is full_replay by construction. Returning a third name
        # here put a dead value into the health register.
        return "full_replay"

    def _log_session_strategy(self) -> None:
        """One line, every load, whatever the flags.

        Costs nothing and closes a real forensic gap: hy3's session path had to
        be reverse-engineered from `static=0 tok` inside a generation log line,
        and its can_shift answer did not exist anywhere because the gate only
        ran when resident was requested."""
        strategy = self._session_strategy()
        try:
            params = self._primary_instance.context_params
            n_ctx = int(getattr(params, "n_ctx", 0) or 0)
            n_seq = max(1, int(getattr(params, "n_seq_max", 1) or 1))
            # The REAL per-seq window, asked of the context — not the display
            # arithmetic. The arithmetic misled once already (it assumed /2
            # for a config the stock bands split /12).
            seq_win = self._seq_ctx_limit(
                getattr(self._primary_instance, "_ctx", None), params
            )
        except Exception:  # noqa: BLE001
            n_ctx, n_seq, seq_win = 0, 1, 0

        shift = (
            "unknown"
            if self._session_can_shift is None
            else str(self._session_can_shift)
        )
        detail = ""
        if strategy != "resident" and self._session_can_shift is True:
            # THE ACTIONABLE CASE: a flat path is available and unused. This is
            # exactly hy3 — quadratic re-prefill by omission, not by necessity.
            detail = (
                " — resident AVAILABLE but not enabled; this model is "
                "paying full re-prefill per session turn"
            )

        log.info(
            "🧩 session strategy: %s (resident_requested=%s, memory_can_shift=%s, "
            "n_ctx=%d, n_seq_max=%d, n_ctx_seq=%d)%s",
            strategy,
            self._resident_requested,
            shift,
            n_ctx,
            n_seq,
            seq_win or (n_ctx // n_seq),
            detail,
        )

    @staticmethod
    def _guard_snapshot_persona(inst: Any, key: str, entry: dict) -> None:
        """Refuse a cross-persona snapshot restore: splicing persona-B's static
        head under persona-A's dynamic tokens silently corrupts the context."""
        snap_persona = entry.get("persona", "default")
        # Pool instances carry `_persona`; batched SeqSlots carry `persona`.
        inst_persona = getattr(inst, "_persona", None) or getattr(
            inst, "persona", "default"
        )
        if snap_persona != inst_persona:
            raise RuntimeError(
                f"snapshot {key!r} belongs to persona '{snap_persona}' but this "
                f"instance carries '{inst_persona}' — cross-persona restore refused"
            )

    def snapshot_working_seq(self, inst: Any, key: str) -> dict:
        """Pin the live working seq's KV under ``key`` (hot) and record the
        dynamic token stream (cold). The seq_cp shares cells (no copy); the
        snapshot owns them alone once the working seq moves on. Registry entry
        survives session end; only purge_snapshot frees it."""
        return self._snapshot_seat(inst, key)

    def fork_snapshot_seq(self, inst: Any, key: str) -> Optional[int]:
        """Fork snapshot ``key`` onto the seat. HOT (pinned on the band):
        pure seq_cp, ~zero cost. Cold miss: returns None — the session
        replays the entry with its first turn. Unknown key: KeyError."""
        return self._fork_snapshot_seat(inst, key)

    def _demote_batched_snapshots(self) -> int:
        """The rebuilt context holds NO snapshot cells: demote every hot pin
        to cold (registry survives; resident flag cleared) — the same demotion
        the pool refresh performs. Under batched, a fork from a cold entry
        replays its tokens with the session's first turn (session_manager,
        2026-12-11). Extracted from _rebuild_batched_context so it is testable
        without a context."""
        for _k in list(self._batched_snap_seqs):
            if _k in self._snap_registry:
                self._snap_registry[_k]["resident"] = False
        n = len(self._batched_snap_seqs)
        self._batched_snap_seqs.clear()
        if n:
            log.info("📸 batched rebuild demoted %d hot snapshot(s) to cold", n)
        return n

    def _snapshot_seat(self, seat: Any, key: str) -> dict:
        """Batched capture: pin a session seat's live KV on a snapshot-band seq.

        Was "pool-only in batched mode v1" (a hard raise — Block E2 measured
        the refusal clean, 2026-07-30); the band now exists in the seq map when
        ``session_snapshot_max > 0``. All KV surgery routes through the
        engine's control inbox, so it lands at a step boundary on the decode
        thread — the same contract as ``SeqSlot.purge_to``. Under kv_unified
        (a batched requirement) the band divides nothing; pinned cells accrue
        per token like any other seq."""
        engine = getattr(seat, "_engine_ref", None)
        if engine is None:
            raise RuntimeError("batched snapshot needs a seat-attached session")
        smap = self._batched_seq_map()
        if not len(smap.snap_seqs):
            raise RuntimeError(
                "session snapshots disabled: session_snapshot_max is 0 on this "
                "config (the batched band is sized from it)"
            )
        if key in self._snap_registry:
            raise RuntimeError(f"snapshot key {key!r} already exists — purge first")
        used = set(self._batched_snap_seqs.values())
        free = [q for q in smap.snap_seqs if q not in used]
        if not free:
            # Same contract as the pool band: capacity errors are the caller's
            # signal to purge — never silent eviction.
            raise RuntimeError(
                f"snapshot capacity ({len(smap.snap_seqs)}) reached — purge one first"
            )
        if getattr(seat, "has_media", False):
            # A multimodal install left image-embedding rows on this seq;
            # input_ids holds NEGATIVE sentinels for them. A snapshot's
            # dyn_tokens would capture those sentinels and a later restore
            # would replay them as real token ids — silent garbage. Vision
            # seats are stateless single turns by design; refuse loudly.
            raise RuntimeError(
                "refusing to snapshot a seat holding media rows "
                f"(seq {seat.seq}); vision streams are not session-resumable"
            )
        snap_seq = free[0]
        n_tokens = int(seat.n_tokens)
        static_len = int(getattr(seat, "static_len", 0) or 0)

        def _pin() -> None:
            ctx = self._primary_instance._ctx
            ctx.memory_seq_rm(snap_seq, 0, -1)
            ctx.memory_seq_cp(seat.seq, snap_seq, -1, -1)

        engine.control(_pin).result(timeout=30)
        # The source seat holds the very cells the pin does (seq_cp tags cells):
        # counted once while the session lives (SeqSlot.shared_pins).
        seat.shared_pins[key] = n_tokens
        self._batched_snap_seqs[key] = snap_seq
        self._snap_registry[key] = {
            "dyn_tokens": [int(t) for t in seat.input_ids[static_len:n_tokens]],
            "static_len": static_len,
            "persona": getattr(seat, "persona", "default"),
            "turn_count": 0,  # caller (session manager) overwrites
            "created_at": time.time(),
            "resident": True,
        }
        log.info(
            "📸 batched snapshot %r pinned: seq %d, %d tokens (%d dynamic)",
            key,
            snap_seq,
            n_tokens,
            n_tokens - static_len,
        )
        return {"tokens": n_tokens, "resident": True}

    def _fork_snapshot_seat(self, seat: Any, key: str) -> Optional[int]:
        """Batched hot fork: snapshot-band seq → this session's seat.

        Returns the forked position, or None on a cold entry: evaluating a
        30k-token history inside a control op would stall every live stream
        at that step boundary (the pool's cold rebuild evaluated on the
        instance, which a seat does not have). The session layer replays it instead, as the
        prefill of the session's first turn (start_session, 2026-12-11)."""
        entry = self._snap_registry[key]
        self._guard_snapshot_persona(seat, key, entry)
        snap_seq = self._batched_snap_seqs.get(key)
        if snap_seq is None or not entry.get("resident"):
            return None
        engine = getattr(seat, "_engine_ref", None)
        if engine is None:
            raise RuntimeError("batched snapshot fork needs a seat-attached session")
        static_len = int(entry["static_len"])
        n_total = static_len + len(entry["dyn_tokens"])
        _heads = getattr(getattr(self, "_engine", None), "_persona_heads", {}) or {}
        head = _heads.get(entry.get("persona", "default"))
        head_tokens = list(getattr(head, "tokens", []) or [])[:static_len]

        def _fork() -> None:
            ctx = self._primary_instance._ctx
            ctx.memory_seq_rm(seat.seq, 0, -1)
            ctx.memory_seq_cp(snap_seq, seat.seq, -1, -1)

        engine.control(_fork).result(timeout=30)
        seat.input_ids = list(head_tokens) + [int(t) for t in entry["dyn_tokens"]]
        seat.n_tokens = n_total
        # The forked seat holds the pin's cells (seq_cp tags, never copies):
        # admission counts them once (SeqSlot.shared_pins).
        seat.shared_pins.clear()
        seat.shared_pins[key] = n_total
        log.info(
            "🌿 batched snapshot %r forked onto seat seq %d (%d tokens)",
            key,
            seat.seq,
            n_total,
        )
        return n_total

    def purge_snapshot(self, key: str) -> bool:
        """Free ``key`` everywhere: its hot seq on the snapshot band + registry."""
        found = key in self._snap_registry
        self._snap_registry.pop(key, None)
        snap_seq = getattr(self, "_batched_snap_seqs", {}).pop(key, None)
        if snap_seq is not None and getattr(self, "_engine", None) is not None:
            with contextlib.suppress(Exception):
                self._engine.control(
                    lambda: self._primary_instance._ctx.memory_seq_rm(snap_seq, 0, -1)
                ).result(timeout=30)
        if found:
            log.info("🗑️ snapshot %r purged", key)
        return found

    def register_replay_snapshot(self, key: str, dyn_tokens: List[int]) -> dict:
        """Cold-only snapshot for the non-resident/recurrent fallback: no seq
        ops, just the token history — from_snapshot seeds a full re-prefill.
        Same registry, same purge, same API surface; telemetry marks the mode."""
        if key in self._snap_registry:
            raise RuntimeError(f"snapshot key {key!r} already exists — purge first")
        cap = max(8, self._snapshot_max * 4)
        if len(self._snap_registry) >= cap:
            raise RuntimeError(
                f"snapshot registry at capacity ({cap}) — purge stale keys "
                f"(each replay entry holds its full token history in RAM)"
            )
        self._snap_registry[key] = {
            "dyn_tokens": [int(t) for t in dyn_tokens],
            "static_len": 0,
            "turn_count": 0,
            "created_at": time.time(),
            "resident": False,
        }
        log.info(
            "📸 snapshot %r registered (replay mode, %d tok)", key, len(dyn_tokens)
        )
        return {"tokens": len(dyn_tokens), "resident": False}

    def sweep_stale_snapshots(self, max_age_s: float) -> int:
        """Purge snapshots older than max_age_s — crash insurance.

        Snapshots survive session end/TTL/refresh BY DESIGN; the only
        normal free path is an explicit purge. A mission that dies
        between snapshot and purge would otherwise hold the entry (and
        its capacity slot) for the server's lifetime. Called by the
        session manager's orphan reaper. 0 disables.
        """
        if not max_age_s:
            return 0
        cutoff = time.time() - max_age_s
        stale = [
            k
            for k, e in self._snap_registry.items()
            if float(e.get("created_at") or 0) < cutoff
        ]
        for key in stale:
            log.warning(
                "🧹 sweeping stale snapshot %r (older than %.0fs — "
                "crash-orphaned? normal paths purge explicitly)",
                key,
                max_age_s,
            )
            self.purge_snapshot(key)
        return len(stale)

    def list_snapshots(self) -> List[dict]:
        return [
            {
                "key": k,
                "tokens": e["static_len"] + len(e["dyn_tokens"]),
                "resident": bool(e.get("resident")),
                "turn_count": int(e.get("turn_count") or 0),
                "created_at": float(e.get("created_at") or 0.0),
            }
            for k, e in self._snap_registry.items()
        ]

    # ------------------------------------------------------------------
    # Shared JIT scaling helpers
    # ------------------------------------------------------------------

    def _register_instance(
        self, inst: Any, is_primary: bool = False, warmup_seconds: float = 0.0
    ) -> None:
        """Record lifecycle metadata for a pool instance (LRU + health)."""
        now = time.monotonic()
        self._instance_meta[id(inst)] = InstanceMeta(
            created_at=now,
            last_released_at=now,
            warmup_seconds=warmup_seconds,
            is_primary=is_primary,
        )

    async def _gate_generation(self) -> None:
        """Wait for the readiness + refresh-admission gates before starting
        GPU work. (The readiness budget keeps the default of the pool's
        ``scale_wait_timeout``, a key removed with pool mode on 2026-12-11.)
        """
        timeout = getattr(self.config.resources, "scale_wait_timeout", 600)
        if not self._ready_event.is_set():
            try:
                await asyncio.wait_for(self._ready_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                raise RuntimeError(
                    f"Backend did not become ready within {timeout}s "
                    "(scale_wait_timeout) — initialize() may have failed"
                )
        if not self._refresh_admission_gate.is_set():
            # A drain-refresh is in progress: queue here (a slow request, not
            # a failed step). Budget = the drain window + rebuild + margin.
            try:
                await asyncio.wait_for(
                    self._refresh_admission_gate.wait(),
                    timeout=self._refresh_drain_s + 120,
                )
            except asyncio.TimeoutError:
                raise RuntimeError(
                    "Context refresh did not complete within its drain window"
                )

    @contextlib.asynccontextmanager
    async def generation_guard(self, *, nested: bool = False):
        """Mark a span of GPU work (a generation, a seat's control op).

        Outer entry (``nested=False``) waits the gates (readiness, a
        drain-refresh's admission gate), then increments
        ``_active_generations``, the count a refresh drain waits on. (The
        pool's scaling gate and its post-increment re-check went with pool
        mode on 2026-12-11.)

        Nested entry (``nested=True`` — the generate wrappers when called
        from inside ``session_turn``'s own guard, signalled via the
        ``_nested_guard`` kwarg) increments WITHOUT waiting on the gates:
        the enclosing guard already waited. Nested entries only balance the
        counter.

        Nesting is an explicit flag rather than contextvar depth-tracking
        because async-generator steps execute in the CALLER's context — a
        stream iterated from more than one task (slow clients, handler
        handoffs) would corrupt contextvar tokens.
        """
        if not nested:
            await self._gate_generation()
            self._active_generations += 1
            self._drain_event.clear()
        else:
            self._active_generations += 1
            self._drain_event.clear()
        try:
            yield
        finally:
            self._active_generations = max(0, self._active_generations - 1)
            if self._active_generations == 0:
                self._drain_event.set()

    # ------------------------------------------------------------------
    # Pool lifecycle
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """Load the model, pin every head on the batched context and start
        the decode engine with ``max_concurrent_requests`` seats."""
        if self._primary_instance is not None:
            return  # Already initialized

        # Refuse arithmetically-impossible swa_full KV allocations BEFORE
        # any Metal work (reboot #3: no tripwire outraces a 451GB wiring
        # burst; the header math must gate the load).
        self._kv_preflight()

        # Forward llama.cpp/ggml native logs (Metal command-buffer failures,
        # the has_error latch notice, buffer sizes) into our logger — the
        # null callback verbose=False installs would swallow them.
        _install_ggml_log_forwarding()

        # Create the primary instance (loads model weights once).
        self._primary_instance = self._create_primary_instance()
        self._is_hybrid = self._check_is_hybrid(self._primary_instance)

        if self._is_hybrid:
            log.info("🧬 Hybrid/recurrent model detected")

        # Batched mode preconditions that need the loaded model: the whole
        # engine is built on resident seq forking + per-seq positions, which
        # recurrent/hybrid state does not support (per-turn state surgery
        # corrupts it — see dev/archive/docs/CACHE_STATE.md architecture matrix).
        hybrid_batched = bool(
            getattr(getattr(self.config, "model", None), "hybrid_batched", False)
        )
        # HYBRID BATCHED (dev/caching/HYBRID.md §4): a hybrid hosts N working
        # sequences in the restricted memory profile only (see
        # core/config.py hybrid_batched) -- and only when asked for.
        if self._is_hybrid and not hybrid_batched:
            raise RuntimeError(
                "decode_mode 'batched' on a hybrid/recurrent model needs "
                "model.hybrid_batched: true (the restricted stateless-subset "
                "profile, cache_strategy: hybrid_batched)"
            )
        # The restricted profile also serves a sliding-window model run with
        # WINDOWED caches (swa_full: false, operator 2026-12-01): its whole-seq
        # fork / append / clear ops are exact on a window, and the one tail cut
        # it keeps (the pressure rewind) is checked against the window first.
        from inference.llama_compat import model_n_swa

        n_swa = model_n_swa(self._primary_instance._model)
        self._swa_window = (
            n_swa if n_swa > 0 and not bool(self.config.model.swa_full) else 0
        )
        if hybrid_batched and not (self._is_hybrid or self._swa_window > 0):
            raise RuntimeError(
                "model.hybrid_batched is set but this model is neither "
                "hybrid/recurrent nor a sliding-window model on windowed caches "
                "(swa_full: false) — remove it (the full profile serves it)"
            )

        # Resident-seq gate: the seq ops (memory_seq_cp/rm) require memory_can_shift()
        # — true on SWA models with swa_full (+ kv_unified) and on can-shift
        # hybrids (Qwen3-Next); FALSE on interleaved-SWA models WITHOUT
        # swa_full (gpt-oss/OLMo 3/Gemma class) and on pure-recurrent state.
        # When false, force the resident path off and fall back to the legacy
        # save_state/full_replay path — AND un-fragment the context: it was
        # allocated with the resident seq-band n_seq_max, and llama.cpp splits
        # n_ctx per sequence (n_ctx_seq = n_ctx / n_seq_max), so the fallback
        # would otherwise run on a fraction of the configured window (observed
        # 2026-07-22: OLMo's 65k became 5,632/seq — the first design prompt
        # failed to decode at all; qwen3.5's 264k became 22k/seq).
        self._session_can_shift = self._ask_can_shift()
        if self._resident_requested:
            can_shift = bool(self._session_can_shift)
            # M-RoPE EXCEPTION (2026-08-29). can_shift served as a proxy for
            # "normal attention KV where seq ops work", and for every model
            # before paddle the two were the same fact. M-RoPE models return
            # can_shift=False for a DIFFERENT reason: shifting rotated
            # multi-section positions is ill-defined (llama-kv-cache.cpp
            # get_can_shift: n_pos_per_embd() > 1), while the cache itself is
            # ordinary — memory_seq_rm and multi-seq decode verified clean on
            # paddle hardware (probe_vision_kv_integrity.py, 2026-08-29:
            # neighbour KV byte-identical, joint step legal). So an M-RoPE
            # model may host the resident cache and the batched engine; the
            # shift-DEPENDENT features stay off via _session_can_shift=False
            # (session window slide refuses, media seats refuse in
            # window_seat_sync). Recurrent models still land in the else.
            mrope = False
            if not can_shift:
                try:
                    from inference.llama_compat import model_rope_is_mrope

                    mrope = model_rope_is_mrope(self._primary_instance._model)
                except Exception:  # noqa: BLE001 — unknowable => keep old gate
                    mrope = False
            # ...and the exception is for M-RoPE ATTENTION caches only. The GDN
            # qwens and qwen4exp are IMROPE too, but their can_shift=False sits
            # on a hybrid memory whose recurrent half refuses the tail seq_rm
            # the resident purge/strip/window rely on — the exception granted
            # there would hand a replay-only model the resident path.
            mrope = mrope and not self._is_hybrid
            self._resident_active = can_shift or mrope
            if mrope and not can_shift:
                log.info(
                    "🧩 Resident-seq cache ACTIVE via the M-RoPE exception "
                    "(memory_can_shift=False because positions are "
                    "multi-section, not because seq ops fail; KV shift "
                    "features stay disabled)"
                )
            elif can_shift:
                log.info("🧩 Resident-seq cache ACTIVE (memory_can_shift=True)")
            else:
                log.warning(
                    "🧩 resident_seq_cache requested but memory_can_shift=False "
                    "(interleaved-SWA without swa_full, or recurrent memory) — "
                    "falling back to FULL REPLAY, which re-prefills the whole "
                    "session every turn (measured 7.8-9.8x more prefill at "
                    "depth 16). For iSWA models (gpt-oss / OLMo 3 / Gemma "
                    "class) set swa_full: true + kv_unified: true to enable "
                    "the resident cache; recurrent/hybrid architectures "
                    "(qwen GDN class) are refused regardless of flags."
                )

        # Clamp the PRIMARY's per-stream ceiling by the true per-seq window:
        # its _n_ctx came from upstream Llama as the TOTAL allocation.
        try:
            _p = self._primary_instance
            _seq_lim = self._seq_ctx_limit(_p._ctx, _p.context_params)
            _lim = self._stream_ctx_limit()
            _p._n_ctx_seq = _seq_lim  # health register reads this, not the live ctx
            _p._n_ctx_pool = _pool_cells(int(_p._n_ctx), _seq_lim)
            _p._n_ctx = min(c for c in (int(_p._n_ctx), _lim, _seq_lim) if c)
        except Exception:  # noqa: BLE001 — test doubles without a real ctx
            log.debug("primary per-seq clamp skipped", exc_info=True)

        if hybrid_batched:
            # Sessions FULL-REPLAY on this profile: the resident cache's purge,
            # strip and window are tail / middle surgery on recurrent state.
            self._resident_active = False
            self._session_can_shift = False
            self._reasoning_head_swap = False
            log.info(
                "🧬 hybrid batched: restricted memory profile (fork / append / "
                "clear seats; sessions full-replay; no window, splice, flow pin, "
                "snapshot band or reasoning band)"
            )

        self._log_session_strategy()

        # ONE context, N working seqs, a decode thread — the pool
        # queue holds SeqSlot seats instead of Llama instances, so
        # acquire/release and every caller keep their shape.
        if not self._resident_active and not hybrid_batched:
            raise RuntimeError(
                "decode_mode 'batched' requires the resident-seq cache "
                "to be ACTIVE (memory_can_shift) — this model cannot "
                "host it (use cache_strategy: hybrid_batched)"
            )
        await run_in_threadpool(self._warm_batched)
        self._all_instances.append(self._primary_instance)
        self._register_instance(self._primary_instance, is_primary=True)
        self._pool_queue = asyncio.Queue(maxsize=self._pool_size)
        self._persona_queues = {"default": self._pool_queue}
        for seat in self._engine_seats:
            self._pool_queue.put_nowait(seat)
        log.info(
            "✅ Batched decode engine ready (%d seats, one context, "
            "personas=%s, n_seq_max=%d)",
            self._pool_size,
            sorted(self._engine._persona_heads),
            self._batched_seq_map().n_seq_max,
        )
        self._ready_event.set()
        # Proactive refresh loop: refresh_context's batched branch does
        # pause -> rebuild + re-pin -> resume, idle-gated by the same
        # _refresh_decision counters the pool uses.
        self._refresh_loop_task = asyncio.create_task(self._refresh_loop())
        # Seat reaper: reclaims seats leaked by cancelled consumers
        # (batched-only — pool instances release deterministically).
        self._seat_reaper_task = asyncio.create_task(self._seat_reaper_loop())
        return

    async def shutdown(self) -> None:
        """Clean up the engine, the vision contexts and the primary.

        The vision contexts are freed first, then the primary instance
        (which owns the model weights) is closed last to avoid
        use-after-free.
        """
        if self._refresh_loop_task is not None:
            self._refresh_loop_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._refresh_loop_task
            self._refresh_loop_task = None
        if self._seat_reaper_task is not None:
            self._seat_reaper_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._seat_reaper_task
            self._seat_reaper_task = None

        if self._engine is not None:
            # Stop the decode thread first: it owns all context operations,
            # and closing the context underneath a live step is a crash.
            await run_in_threadpool(self._engine.shutdown)
            self._engine = None
            self._engine_seats = []
        if self._spec is not None:
            # Before the target context goes: the drafter points at it.
            try:
                self._spec.close()
            except Exception:  # noqa: BLE001
                log.exception("DFlash drafter close failed at shutdown")
            self._spec = None

        pool_size = len(self._all_instances)

        # Free the vision instance FIRST — it holds a context over the shared
        # model plus an mtmd context of its own, and the primary's close() will
        # not free the handler because the handler lives here, not there.
        # EVERY vision context, not just the first. Each pool member owns its
        # own mtmd_ctx and its own llama_context; freeing only _vision_instance
        # would strand the rest — wired GPU memory with no handle left, which
        # is the leak class the factory's teardown latch exists for.
        for vinst in self._vision_instances or (
            [self._vision_instance] if self._vision_instance is not None else []
        ):
            handler = getattr(vinst, "chat_handler", None)
            if handler is not None:
                try:
                    handler.close()  # frees mtmd_ctx
                except Exception as exc:  # noqa: BLE001 — teardown must finish
                    log.warning(f"⚠️ Error closing vision handler: {exc}")
                vinst.chat_handler = None
            self._close_shared_context(vinst)
        self._vision_instances = []
        self._vision_pool = None
        self._vision_instance = None

        # Free the primary instance (model + context).
        if self._primary_instance is not None:
            try:
                self._primary_instance.close()
            except Exception as exc:
                log.warning(f"⚠️ Error closing primary instance: {exc}")

        self._all_instances.clear()
        self._instance_meta.clear()
        self._primary_instance = None
        self._pool_queue = None

        log.info(f"✅ Llama backend shutdown complete ({pool_size} instances cleared)")

    async def acquire_instance(self, persona: Optional[str] = None) -> Any:
        """Acquire a batched seat (async-safe).

        Waits the readiness and refresh-admission gates (_gate_generation),
        takes an idle seat (or waits ``backend_timeout`` for a release), and
        forks ``persona``'s pinned head onto it before handing it out. Any
        seat serves any persona.
        """
        timeout = self.config.app.backend_timeout

        # ── Readiness + refresh-admission gates ─────────────────────
        await self._gate_generation()

        if self._pool_queue is None:
            raise RuntimeError("Backend not initialized")

        persona_key = persona or "default"
        # Any seat serves any persona — the fork at handout stamps the
        # persona head onto the seat's seq (no per-persona queues, no
        # slot starvation by construction).
        if persona_key not in self._engine._persona_heads:
            raise RuntimeError(
                f"unknown persona '{persona_key}' — warmed personas: "
                f"{sorted(self._engine._persona_heads)}"
            )
        queue = self._pool_queue

        inst: Any = None

        # --- Fast path: grab an idle instance if available ----------
        try:
            inst = queue.get_nowait()
        except asyncio.QueueEmpty:
            pass

        # --- Slow path: wait for a release ---------------------------
        if inst is None:
            try:
                inst = await asyncio.wait_for(queue.get(), timeout=timeout)
            except asyncio.TimeoutError:
                active = len(self._all_instances)
                raise RuntimeError(
                    f"All inference instances are busy [{persona_key}] — try "
                    f"again later (active={active}, limit={self._pool_size})"
                )

        # From here the instance is off its queue: any exception — including
        # a consumer CancelledError landing in the heal/restore awaits below
        # — must put it back, or the slot is lost with no release ever
        # scheduled (every entry point acquires OUTSIDE its try).
        counted = False
        try:
            # Pool-membership accounting only. GPU-busy tracking lives in
            # generation_guard — a checkout (e.g. a session pinned between
            # turns) is not GPU work and must not block scaling drains.
            self._checked_out += 1
            counted = True

            # Fork the persona head onto the seat's seq via a control op (the
            # decode thread owns all KV surgery, applied between steps). Guard
            # it like any other GPU work.
            seat, engine = inst, self._engine
            async with self.generation_guard():
                await asyncio.wrap_future(
                    engine.control(lambda: engine.prepare_seat(seat, persona_key))
                )
            self._reaper_reclaimed.discard(id(seat))
            seat._leased_at = time.monotonic()
            log.debug(
                "🧩 Forked persona head [%s] → seat seq %d (batched)",
                persona_key,
                seat.seq,
            )

            log.debug(
                "🔧 Acquired instance [%s] (idle=%d, total=%d, checked_out=%d)",
                persona_key,
                queue.qsize(),
                len(self._all_instances),
                self._checked_out,
            )
            return inst
        except BaseException:
            if counted:
                self._checked_out = max(0, self._checked_out - 1)
            inst._leased_at = None
            with contextlib.suppress(Exception):
                queue.put_nowait(inst)
            raise

    @staticmethod
    def weights_bytes_total(path: str, split_count: Any = None) -> int:
        """Total on-disk weight bytes, summing EVERY shard of a split GGUF.

        ``os.path.getsize(path)`` sees only the shard it was handed, and large
        models ship split. Step-3.7-Flash currently ships as
        ``...-00001-of-00003.gguf`` at 5MB + 49.4GB + 45.9GB = 95.3GB
        (unsloth UD-IQ4_XS; the retired stepfun quant was ~2.7GB heavier).
        Measuring shard 1 alone would report 5MB against 95.3GB actual, in the
        one calculation whose entire job is refusing an allocation that would
        hard-reboot the machine.

        ``split.count`` comes from the GGUF header when available; the
        filename pattern is the fallback, since a header read that failed
        upstream still leaves the naming convention intact. Both paths verify
        each sibling exists before counting it, and a single-file model simply
        returns its own size.

        A sibling ``mmproj-*.gguf`` (the vision projector — 7.9GB next to
        Step-3.7, 2.3GB next to gemma-4) is correctly EXCLUDED, because it only
        matches by living in the same directory and not by the shard pattern.
        Anything that switches this to a directory glob must re-exclude it by
        name or it silently adds ~8GB to a budget measured in single-digit GB
        of headroom.

        NOTE this is FILE size, which is an upper bound on resident footprint,
        not a measurement of it: an MoE under mmap pages in only what it routes
        to. step-3.7 at its verified 138240 ceiling accounts to 146.3GB here
        against a 121.8GB peak RSS. That over-count is safe (it refuses early)
        but it is why `probe_verified_n_ctx` exists.
        """
        import glob as _glob
        import re as _re

        total = os.path.getsize(path)
        m = _re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
        if not m:
            return total  # not a split model

        try:
            n = int(split_count) if split_count else int(m.group(2))
        except (TypeError, ValueError):
            n = int(m.group(2))

        stem = path[: m.start()]
        suffix = m.group(2)
        shards = [f"{stem}-{i:05d}-of-{suffix}.gguf" for i in range(1, n + 1)]
        found = [s for s in shards if os.path.exists(s)]
        if len(found) < n:
            # Naming drifted from the convention — fall back to a glob so an
            # unusual layout still counts more than one shard.
            found = _glob.glob(f"{stem}-*-of-{suffix}.gguf") or [path]
        return sum(os.path.getsize(s) for s in found)

    @staticmethod
    def kv_bytes_from_header(
        n_ctx: int, kvh_per_layer: list, key_len: int, value_len: int
    ) -> int:
        """Full-KV (swa_full) byte cost for ``n_ctx`` cells from GGUF header
        facts: Σ_layers kv_heads_i × (key_len + value_len) × 2 bytes (f16 K+V)
        × n_ctx. Validated against measurement 2026-07-24: gpt-oss 72KB/tok
        (predicted wired to within ~3GB at every ladder rung), gemma-4
        1.68MB/tok (451GB @262k — reboot #3's arithmetic)."""
        per_tok = sum(
            int(h) * (int(key_len) + int(value_len)) * 2 for h in kvh_per_layer
        )
        return per_tok * int(n_ctx)

    def _stream_host_bytes(
        self, m: Any, path: str, split_count: Any, kv_bytes: int, file_bytes: int
    ) -> tuple:
        """(kv, weights) host bytes for an EXPERT-STREAMED model (M5, 2026-12-01).

        The routed experts never sit in host memory: they stream from disk into
        the cards' slot cache. The host holds the loader's RAM cache of expert
        slabs (LLAMA_MOE_STREAM_RAM_CACHE_GB in model.ouro_env). The always-
        resident weights and the KV join it only where device memory IS host
        memory (Apple's unified memory) or the model is not fully offloaded.
        Counting the file refused MiMo-V2.6-Pro (554 GB) at 557 GB, where it
        runs at ~100 GB of host memory on the box."""
        import sys as _sys

        env = dict(getattr(m, "ouro_env", None) or {})
        ram_cache = int(
            float(env.get("LLAMA_MOE_STREAM_RAM_CACHE_GB", 0) or 0) * 1024**3
        )
        ngl = int(getattr(m, "n_gpu_layers", 0) or 0)
        on_host = _sys.platform == "darwin" or not (ngl < 0 or ngl >= 99)
        resident = 0
        if on_host:
            resident = file_bytes - self._streamed_expert_bytes(path, split_count)
        log.info(
            "🧮 KV preflight (expert streaming): host = loader RAM cache %.1f GB%s",
            ram_cache / 1e9,
            (
                f" + resident weights {resident / 1e9:.1f} GB + KV {kv_bytes / 1e9:.1f} GB"
                if on_host
                else " (weights and KV on the cards)"
            ),
        )
        return (kv_bytes if on_host else 0), ram_cache + resident

    def _streamed_expert_bytes(self, path: str, split_count: Any) -> int:
        """Bytes of the routed-expert tensors (*_exps*) across every shard; 0 when
        unreadable, which keeps the whole file counted (the safe direction)."""
        try:
            import re as _re

            from gguf import GGUFReader

            n = int(split_count or 1)
            m = _re.search(r"-(\d{5})-of-(\d{5})\.gguf$", path)
            shards = (
                [
                    path[: m.start()] + f"-{i:05d}-of-{n:05d}.gguf"
                    for i in range(1, n + 1)
                ]
                if m and n > 1
                else [path]
            )
            total = 0
            for shard in shards:
                for t in GGUFReader(shard).tensors:
                    if "_exps" in t.name:
                        total += int(t.n_bytes)
            return total
        except Exception:  # noqa: BLE001 — preflight must never block a load
            return 0

    def _kv_preflight(self) -> None:
        """Refuse an arithmetically-impossible swa_full KV allocation BEFORE
        touching Metal. Three hard reboots (2026-07-24) were precomputable
        from the GGUF header; the memguard tripwire cannot outrace a
        hundreds-of-GB wiring burst, so the guard must run pre-allocation.
        Best-effort on header reads (never blocks a load on a read failure —
        only refuses on a CONFIRMED oversize); swa_full-only (windowed-SWA
        allocations are small by construction)."""
        import os

        m = getattr(self.config, "model", None)
        # RUNS FOR EVERY CONFIG as of 2026-07-29. It used to return here unless
        # swa_full was set, on the premise that "windowed-SWA allocations are
        # small by construction" — true for a real sliding-window model, and
        # simply false for one that has no sliding window at all. That left 7 of
        # 19 configs (glm-4.7-flash/deepseek2-MLA, hy3, gemma-4-26b-a4b,
        # laguna-xs, mistral-medium, qwen3.5-122b, qwen3.6-27b) allocating full
        # KV with no preflight whatsoever.
        #
        # The premise still earns something, so it survives as a BUDGET choice
        # rather than an on/off switch (see `budget_gb` below): swa_full configs
        # are held to their configured budget, non-swa_full configs only to the
        # physical ceiling. That catches the catastrophic case everywhere
        # without re-introducing the false refusals a tight formula produces on
        # genuinely windowed models.
        swa_full = bool(getattr(m, "swa_full", False))
        try:
            from gguf import GGUFReader

            path = str(m.path)
            r = GGUFReader(path)

            def _field(key: str):
                f = r.get_field(key)
                return f.contents() if f is not None else None

            arch = _field("general.architecture")
            n_layer = int(_field(f"{arch}.block_count") or 0)
            kvh = _field(f"{arch}.attention.head_count_kv")
            key_len = _field(f"{arch}.attention.key_length")
            value_len = _field(f"{arch}.attention.value_length") or key_len
            if key_len is None:
                emb = _field(f"{arch}.embedding_length")
                heads = _field(f"{arch}.attention.head_count")
                key_len = value_len = int(emb) // int(heads)
            kvh_list = (
                [int(h) for h in kvh]
                if hasattr(kvh, "__len__")
                else [int(kvh)] * n_layer
            )
            if not kvh_list or not key_len:
                return
            kv_bytes = self.kv_bytes_from_header(
                m.n_ctx, kvh_list, int(key_len), int(value_len)
            )
            # MEASURED override. The header formula assumes swa_full gives every
            # layer a full-size cache. On interleaved-SWA architectures that
            # over-predicts: gemma-4-31b measures 0.87 MB/token against a
            # formula ~1.72 — almost exactly 2x — so a config stable at ~81GB
            # peak got REFUSED at a computed 130.4GB and an unattended batch
            # lost the arm (2026-07-27).
            #
            # A config may therefore declare bytes/token it has actually
            # measured. The guard still runs — it is re-armed against real
            # geometry rather than disabled — which is the safe way to fix an
            # over-prediction. Raising kv_preflight_gb past physical memory
            # would silence the guard instead, and it exists because three
            # hard reboots were precomputable.
            measured = getattr(m, "kv_bytes_per_token_measured", None)
            if measured:
                kv_bytes = int(measured) * int(m.n_ctx)
                log.info(
                    "🧮 KV preflight: using MEASURED %.2f MB/token (config) "
                    "instead of the %.2f MB/token header formula",
                    int(measured) / 1e6,
                    self.kv_bytes_from_header(
                        m.n_ctx, kvh_list, int(key_len), int(value_len)
                    )
                    / int(m.n_ctx)
                    / 1e6,
                )
            split_count = _field("split.count")
            weights_bytes = self.weights_bytes_total(path, split_count)
            if getattr(m, "moe_stream", False):
                kv_bytes, weights_bytes = self._stream_host_bytes(
                    m, path, split_count, kv_bytes, weights_bytes
                )
        except Exception:  # noqa: BLE001 — preflight must never block a load
            return
        # ── THE HARD CEILING, WHICH NOTHING MAY RAISE ────────────────
        # Measured 2026-07-29: step-3.7 at n_ctx 262144 computed 143.7GB against
        # 137.4GB physical — 6.3GB over, 4.6% — and HARD-REBOOTED the machine
        # 2m51s into the load. llama.cpp emitted no error code at all: the
        # process died allocating, so the always-on decode-code guard never had
        # a call to return from. That crash required OURO_KV_PREFLIGHT_GB=9999
        # to produce, i.e. this guard was correct and had to be switched off.
        #
        # So the override may LOWER the budget or wave through a marginal case;
        # it may not authorise an allocation the machine cannot physically
        # satisfy. Note iogpu.wired_limit_mb is NOT a defence here — wired
        # peaked at 97.5GB against a 116GB cap while free memory sat at 0.06GB.
        physical_gb = _physical_memory_gb()
        hard_ceiling_gb = physical_gb * _PHYSICAL_SAFETY_FRACTION

        env_budget = os.environ.get("OURO_KV_PREFLIGHT_GB")
        cfg_budget = getattr(m, "kv_preflight_gb", None)
        if swa_full:
            asked_gb = float(env_budget or cfg_budget or hard_ceiling_gb)
        else:
            # Windowed SWA genuinely allocates less than this formula predicts
            # on a real sliding-window model, so do not hold it to a tight
            # configured budget — but the machine's physical limit is not a
            # matter of configuration.
            asked_gb = hard_ceiling_gb
        budget_gb = min(asked_gb, hard_ceiling_gb)
        clamped = budget_gb < asked_gb

        # VISION ADDS TO THE BUDGET, AND ONLY WHEN CONFIGURED.
        # weights_bytes_total() deliberately EXCLUDES a sibling mmproj-*.gguf
        # (see its docstring — a directory glob there would silently add ~8GB
        # to a budget measured in single-digit GB of headroom). That exclusion
        # is correct for a text-only load and must stay, so the projector is
        # added HERE instead, where we know we are actually going to load it.
        # Step-3.7's projector is 7.92GB, so under-counting is not academic.
        # The vision context's own KV rides along at n_seq_max=1.
        vision_bytes = 0
        mmproj = getattr(self.config.model, "mmproj_path", None)
        if mmproj:
            # TIMES THE ENCODER POOL. Each batched-vision encoder is its own
            # mtmd context with its own projector upload
            # (vision_batched_encoders; 1 for every config that predates the
            # 2026-08-29 pool). Same lesson as the vision-context width
            # under-count below: a preflight that prices one copy approves a
            # pool it cannot afford.
            enc_copies = 1
            if bool(getattr(self.config.model, "vision_batched", False)):
                enc_copies = max(
                    1,
                    int(getattr(self.config.model, "vision_batched_encoders", 1) or 1),
                )
            try:
                vision_bytes += os.path.getsize(str(mmproj)) * enc_copies
            except OSError as exc:
                log.warning("mmproj not readable for preflight (%s): %s", mmproj, exc)
            v_ctx = int(getattr(self.config.model, "vision_n_ctx", 8192) or 8192)
            text_ctx = int(getattr(self.config.model, "n_ctx", 0) or 0)
            # TIMES THE POOL WIDTH. _build_vision_pool builds vision_pool_size
            # private contexts, not one, and this counted a single context —
            # so a config asking for 4 was preflighted at a quarter of its
            # cost. Live: paddle at vision_pool_size 4 x vision_n_ctx 32768
            # preflighted "1.49GB OK" and then OOMed the process while
            # building the pool it had just approved.
            v_width = max(
                1, int(getattr(self.config.model, "vision_pool_size", 1) or 1)
            )
            if kv_bytes and text_ctx:
                vision_bytes += int(kv_bytes * (v_ctx / float(text_ctx))) * v_width

        total_gb = (kv_bytes + weights_bytes + vision_bytes) / 1e9
        if vision_bytes:
            log.info(
                "👁  Vision adds %.2fGB to the preflight "
                "(projector + %d x %d-token ctx)",
                vision_bytes / 1e9,
                max(1, int(getattr(self.config.model, "vision_pool_size", 1) or 1)),
                int(getattr(self.config.model, "vision_n_ctx", 8192) or 8192),
            )

        # ── A PROBE-VERIFIED CEILING OUTRANKS THE ARITHMETIC ─────────
        # This n_ctx has been observed to load AND decode on this machine, so a
        # formula that says otherwise is wrong about the formula, not about the
        # machine. Bound to the weights it was measured against: a requant
        # invalidates the measurement and drops us back to the estimate.
        verified = getattr(m, "probe_verified_n_ctx", None)
        verified_w = getattr(m, "probe_verified_weights_bytes", None)
        if verified and m.n_ctx <= int(verified):
            if verified_w and abs(int(verified_w) - weights_bytes) > 1_000_000:
                log.warning(
                    "⚠️ probe verification for n_ctx<=%d is STALE — weights are "
                    "%.1fGB now, %.1fGB when measured. Falling back to the "
                    "formula; re-run `--probe-context %s` to re-verify.",
                    int(verified),
                    weights_bytes / 1e9,
                    int(verified_w) / 1e9,
                    getattr(m, "name", "this model"),
                )
            else:
                log.info(
                    "🧮 KV preflight: n_ctx=%d is within the PROBE-VERIFIED "
                    "ceiling %d (measured to load and decode on this machine) "
                    "— arithmetic estimate %.1fGB not enforced",
                    m.n_ctx,
                    int(verified),
                    total_gb,
                )
                return

        if total_gb > budget_gb:
            measured = getattr(m, "kv_bytes_per_token_measured", None)
            basis = "MEASURED bytes/token" if measured else "the header FORMULA"
            hint = (
                ""
                if measured
                else (
                    " This estimate is the header formula, which has "
                    "over-predicted by ~2x on interleaved-SWA and MLA "
                    "architectures — if you have MEASURED this model's KV, set "
                    "kv_bytes_per_token_measured and the guard re-arms against "
                    "real geometry instead of being raised past it."
                )
            )
            raise RuntimeError(
                f"KV preflight REFUSED: n_ctx={m.n_ctx} needs "
                f"{kv_bytes / 1e9:.1f}GB KV + {weights_bytes / 1e9:.1f}GB "
                f"weights = {total_gb:.1f}GB > {budget_gb:.1f}GB "
                f"(physical {physical_gb:.1f}GB"
                f"{', budget CLAMPED to the physical ceiling' if clamped else ''})"
                f", computed from {basis}. An allocation past physical memory "
                f"hard-reboots this machine before any error code is returned "
                f"(measured 2026-07-29 at 4.6% over). Shrink n_ctx.{hint}"
            )
        log.info(
            "🧮 KV preflight: n_ctx=%d → %.1fGB KV + %.1fGB weights = %.1fGB "
            "(budget %.1fGB, physical %.1fGB, swa_full=%s)%s — OK",
            m.n_ctx,
            kv_bytes / 1e9,
            weights_bytes / 1e9,
            total_gb,
            budget_gb,
            physical_gb,
            swa_full,
            " [budget clamped to physical ceiling]" if clamped else "",
        )

    def _stream_ctx_limit(self) -> int:
        """The per-STREAM token ceiling (the swarm/model context split):
        min(pool allocation n_ctx, trained range model_max_context). 0 when
        the config doesn't carry either (bare test doubles)."""
        m = getattr(self.config, "model", None)
        lim = getattr(m, "stream_context_limit", None)
        if lim:
            return int(lim)
        return int(getattr(m, "n_ctx", 0) or 0)

    @staticmethod
    def _seq_ctx_limit(ctx_obj: Any, params: Any) -> int:
        """The TRUE per-sequence window of a built context. 0 = unknown.

        Under ``kv_unified: false`` llama.cpp splits the allocation:
        ``n_ctx_seq ≈ n_ctx / n_seq_max``. Every historical casualty of NOT
        knowing this was exactly the stock 12-seq band: OLMo 65,536 → 5,632,
        qwen3.5 264,192 → 22,016, and the 2026-07-29 hy3 sweep failure
        (32,768 → 2,730, BELOW its 1,793-token static prefix — decode failed
        outright). Every per-stream guard keyed off ``inst._n_ctx`` while
        believing it had ~12× the cells llama.cpp actually gave the seq, so
        the failure mode was a raw llama_decode error instead of a clean
        refusal or a well-placed window.

        Ask the context itself (``llama_n_ctx_seq``, exposed by the binding
        and correct in BOTH modes — it returns n_ctx under kv_unified); fall
        back to the arithmetic only when the call is unavailable (older
        binding, test double). 0 means "could not determine" and callers must
        not clamp on it — an unknown must never masquerade as a measurement.
        """
        try:
            n = int(ctx_obj.n_ctx_seq())
            if n > 0:
                return n
        except Exception:  # noqa: BLE001 — probe, then arithmetic
            pass
        try:
            n_ctx = int(getattr(params, "n_ctx", 0) or 0)
            n_seq = max(1, int(getattr(params, "n_seq_max", 1) or 1))
            if not n_ctx:
                return 0
            if bool(getattr(params, "kv_unified", False)):
                return n_ctx
            return n_ctx // n_seq
        except Exception:  # noqa: BLE001
            return 0

    async def _release_seat(self, seat: Any) -> bool:
        """Batched seat return: clear its seq (control op) and requeue. A
        dead seat (engine fatal) still requeues — the next prepare_seat
        re-forks onto a rebuilt context or errors loudly.

        A REFUSED clear is NOT requeued (2026-10-10): the engine refuses
        only when a live stream or a queued admission holds the seat, so
        this release is stale (a reaper false-positive or a co-holder of a
        seat that was already issued twice). Requeueing it hands the seat
        to a second request while the first still decodes on it -- the
        seq-6 incident ran 5.5 h that way (2,280 admits on one seat vs
        ~1,800 on the others, 645 refusals). The live holder's own release
        returns the seat, so dropping this one restores a single copy.
        Returns True when the seat was requeued.

        Cancellation-proof by design: the clear is shielded (a pending
        consumer CancelledError is a BaseException that would sail past
        ``except Exception`` and skip the requeue — the reproduced
        30-phantom-seat wedge), and the requeue + counter decrement run in a
        ``finally`` so they happen even when the clear fails — a dirty seat
        is safe to hand out again (prepare_seat starts with memory_seq_rm).
        """
        engine = self._engine
        cleared: Any = None
        # Releasing from here on: the reaper leaves the seat alone. On
        # 2026-12-04 its strike two landed while a release waited on this
        # clear; it reclaimed the seat and requeued it, and then this
        # release requeued it a second time.
        seat._releasing = True
        if (
            chaos.armed("race_reap")
            and seat._leased_at is not None
            and not getattr(seat, "_chaos_reaping", False)
            and chaos.take(
                "race_reap", f"seat seq {seat.seq} swept while its release is in flight"
            )
        ):
            await self._chaos_reap_now(seat)
        try:
            with anyio.CancelScope(shield=True):
                cleared = await asyncio.wrap_future(
                    engine.control(lambda: engine.clear_seat(seat))
                )
        except Exception as exc:  # noqa: BLE001 — return the seat regardless
            log.warning("⚠️ seat clear failed on release: %s", exc)
        finally:
            if cleared is False:  # refused: a live holder keeps the seat
                self._h_stale_seat_releases += 1
                log.warning(
                    "🛑 seat seq %d NOT requeued: its clear was refused (a "
                    "live stream still holds it) — stale release #%d dropped "
                    "so the seat is never issued twice",
                    seat.seq,
                    self._h_stale_seat_releases,
                )
            else:
                seat._leased_at = None
                if self._pool_queue is not None and self._seat_queued(seat):
                    # Already waiting in the pool: a second copy there is a
                    # seat issued twice, whatever released it twice.
                    self._h_duplicate_requeues += 1
                    log.warning(
                        "🛑 seat seq %d is already waiting in the pool -- "
                        "duplicate requeue #%d refused, so the seat is never "
                        "issued twice",
                        seat.seq,
                        self._h_duplicate_requeues,
                    )
                else:
                    if self._pool_queue is not None:
                        self._pool_queue.put_nowait(seat)
                    self._checked_out = max(0, self._checked_out - 1)
                    log.debug(
                        "🔧 Released seat seq %d (idle=%d, checked_out=%d)",
                        seat.seq,
                        self._pool_queue.qsize() if self._pool_queue else 0,
                        self._checked_out,
                    )
            seat._releasing = False
        return cleared is not False

    def _seat_queued(self, seat: Any) -> bool:
        """Whether the seat is waiting in the pool already (asyncio.Queue
        keeps its items in ``_queue``)."""
        waiting = getattr(self._pool_queue, "_queue", None)
        return waiting is not None and any(s is seat for s in waiting)

    async def _chaos_reap_now(self, seat: Any) -> None:
        """Chaos ``race_reap`` (inference/chaos.py): a reaper sweep in which
        this seat's strikes are already at one, so the sweep is its second."""
        seat._chaos_reaping = True
        try:
            await self._seat_reaper_sweep({id(seat): self._chaos_strike_one(seat)})
        finally:
            seat._chaos_reaping = False

    @staticmethod
    def _chaos_strike_one(seat: Any) -> tuple:
        """The reaper's record of one strike on the seat's current lease."""
        return (seat._leased_at, 1, getattr(seat, "streams_seen", 0))

    async def release_instance(self, inst: Any) -> None:
        """Return a seat to the pool (async-safe): its seq cleared on the
        decode thread, then requeued (_release_seat). Drain synchronisation
        is handled by generation_guard, not here. A decode-poisoned context
        heals through the engine's rebuild, not here."""
        seat = inst
        if chaos.armed("leak_seat") and chaos.take(
            "leak_seat",
            f"seat seq {seat.seq}'s release skipped: left for the reaper",
        ):
            return
        if id(seat) in self._reaper_reclaimed:
            # The seat reaper already reclaimed this lease (leaked by a
            # GC-deferred consumer whose finally fired late) — a second
            # requeue would seat two streams on one seq.
            self._reaper_reclaimed.discard(id(seat))
            log.debug(
                "🔧 Seat seq %d already reclaimed by reaper — duplicate "
                "release ignored",
                seat.seq,
            )
            return
        await self._release_seat(seat)
        return

    # ------------------------------------------------------------------
    # Context teardown (the private vision contexts)
    # ------------------------------------------------------------------

    def _close_shared_context(self, inst: Any) -> None:
        """Free the C-level resources of a shared instance.

        Resources are closed in reverse creation order so that
        objects referencing the context are released before the
        context itself is freed.
        """
        try:
            # Sampler resources (may be created during generate() calls)
            for attr in ("_sampler", "_sampling_ctx"):
                obj = getattr(inst, attr, None)
                if obj is not None:
                    with contextlib.suppress(Exception):
                        obj.close()
                    setattr(inst, attr, None)
            # Hybrid checkpoint manager references ctx — clear before
            # closing the context to avoid dangling pointers.
            inst._hybrid_cache_mgr = None
            if inst._ctx is not None:
                inst._ctx.close()
                inst._ctx = None
            if inst._batch is not None:
                inst._batch.close()
                inst._batch = None
        except Exception as exc:
            log.warning(f"⚠️ Error closing shared context: {exc}")

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _build_generate_kwargs(self, temperature: float) -> dict:
        """Build kwargs for the low-level ``Llama.generate()`` method.

        The ``generate()`` API uses different parameter names than
        ``create_completion()`` (e.g. ``temp`` instead of
        ``temperature``).  It also does **not** accept ``max_tokens``,
        ``stream``, or ``stop`` — those are handled by our own loop.
        """
        gen = self.config.generation

        def _set(value: Any, default: Any) -> Any:
            """Config value if PRESENT, else the default.

            `x or default` was the idiom here and it silently discarded every
            legitimate zero — and zero is the MEANINGFUL "disabled" value for
            two of these knobs, not an absence:

              * `top_k: 0` is llama.cpp's "no top-k limit". Six configs declare
                it (devstral, glm, both gpt-oss, hy3, mistral) and every one of
                them was being served a hard 40-token cutoff instead.
              * `min_p: 0.0` is the Gemma team's own canonical inference config
                (temp 1.0 / top_k 64 / top_p 0.95 / min_p 0.0). Seven configs
                declare it and all were silently raised to 0.05.

            So a config could record the vendor-recommended setting, pass
            review, and be overridden by the loader — the failure mode that
            broke glm's first run, one layer further down. Only `None` means
            "not configured"; `Optional[float]` in the schema already said so.

            Found 2026-07-31 while asking why gemma-4-31b and gemma-4-26b
            declared different penalty knobs. They did not differ in effect;
            this did.
            """
            return default if value is None else value

        kwargs: dict[str, Any] = {
            "temp": temperature,
            "top_p": _set(gen.top_p, 0.95),
            "top_k": _set(gen.top_k, 40),
            "min_p": _set(gen.min_p, 0.05),
            "present_penalty": _set(gen.presence_penalty, 0.0),
            # Neutral by default. If a model starts jamming on a token run,
            # a small bump (1.05-1.15) is the first lever to try before
            # anything structural — vendor guidance offers no default here,
            # only a remedial range once repetition is actually observed.
            "repeat_penalty": _set(gen.repeat_penalty, 1.0),
            "reset": False,  # Preserve static state loaded by acquire_instance
        }
        # Penalty lookback window — the library default (64 tokens) is blind
        # to paragraph-scale cycles; GDN-hybrid configs widen it so the
        # classic penalties can see an ~800-token orbit.
        if gen.penalty_last_n:
            kwargs["penalty_last_n"] = int(gen.penalty_last_n)
        # DRY sampler — long-period repetition breaker; only touched when a
        # config opts in, so every other model's sampler chain is unchanged.
        if gen.dry_multiplier and gen.dry_multiplier > 0:
            kwargs["dry_multiplier"] = float(gen.dry_multiplier)
            kwargs["dry_base"] = float(gen.dry_base or 1.75)
            kwargs["dry_allowed_length"] = int(gen.dry_allowed_length or 2)
            kwargs["dry_penalty_last_n"] = int(
                gen.dry_penalty_last_n if gen.dry_penalty_last_n is not None else -1
            )
        if gen.penalty_freq:
            kwargs["penalty_freq"] = float(gen.penalty_freq)
        # Reasoning budget / logit bias: batched-engine knobs (see
        # batched_engine._build_sampling_params). Emitted only when configured
        # so the pool path, which forwards this dict to Llama.generate(), never
        # sees a key it does not understand.
        if gen.reasoning_budget is not None:
            kwargs["reasoning_budget"] = int(gen.reasoning_budget)
            if gen.reasoning_start:
                kwargs["reasoning_start"] = str(gen.reasoning_start)
            if gen.reasoning_end:
                kwargs["reasoning_end"] = str(gen.reasoning_end)
        if gen.logit_bias:
            kwargs["logit_bias"] = dict(gen.logit_bias)
        return kwargs

    def generate_sync(
        self,
        instance: Any,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        **kwargs,
    ) -> str:
        """Synchronous text generation (delegates to streaming impl)."""
        parts: List[str] = []
        for chunk in self.generate_stream_sync(
            instance, prompt_tokens, max_tokens, temperature, **kwargs
        ):
            parts.append(chunk)
        return "".join(parts)

    def _peek_open(self, request_id: Any, effort: Any, session_mode: bool) -> Any:
        """Register a generation's live text with the peek registry
        (core/peek.py). Never raises: peek is telemetry.

        The split hint is the one the completion path hands the FSM at the end
        (``prefills_think_opener`` at the rendered effort). Session turns get
        None (the FSM infers): their flag lives in the session layer."""
        try:
            from core.peek import get_registry

            family = str(self.config.model.family or "")
            prefilled = None
            if not session_mode:
                try:
                    from formats.registry import get_renderer

                    # bound to THIS backend's config (D14, 2026-12-04): the hint
                    # must agree with the gate the request was rendered under
                    prefilled = bool(
                        get_renderer(family)
                        .for_config(self.config.model)
                        .prefills_think_opener(effort)
                    )
                except Exception:  # noqa: BLE001 — no hint: the FSM infers
                    prefilled = None
            return get_registry().open(
                str(request_id or ""), family=family, prefilled_think=prefilled
            )
        except Exception:  # noqa: BLE001
            log.debug("peek registration failed", exc_info=True)
            return None

    def generate_stream_sync(
        self,
        instance: Any,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        stop_texts: List[str] | None = None,
        **kwargs,
    ) -> Iterator[str]:
        """Synchronous streaming text generation (the pool path), registered
        with the peek registry as it streams. The generation itself is
        ``_generate_stream_sync_body`` (see its docstring)."""
        from core.peek import CANCELLED, COMPLETED, FAILED, get_registry

        peek = get_registry()
        live = self._peek_open(
            kwargs.get("request_id", ""),
            kwargs.get("effort"),
            stop_texts is not None,
        )
        end = CANCELLED
        inner = self._generate_stream_sync_body(
            instance, prompt_tokens, max_tokens, temperature, stop_texts, **kwargs
        )
        try:
            for chunk in inner:
                peek.append(live, chunk)
                yield chunk
            end = COMPLETED
        except GeneratorExit:
            raise
        except BaseException:
            end = FAILED
            raise
        finally:
            # Close the body NOW (its own finally releases per-request state),
            # not whenever the abandoned generator is collected.
            inner.close()
            peek.close(live, end)

    def _generate_stream_sync_body(
        self,
        instance: Any,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        stop_texts: List[str] | None = None,
        **kwargs,
    ) -> Iterator[str]:
        """Synchronous streaming text generation.

        Args:
            instance: Pre-acquired backend instance.
            prompt_tokens: Tokenized prompt (static + dynamic).
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            stop_texts: Optional override for stop-sequence detection.
                When None (default), uses ``renderer.stop_tokens()`` in
                completion mode. Session callers should pass
                ``renderer.stop_tokens(mode="session")`` to add the
                second-assistant-turn opener as a stop, which prevents
                multi-turn rambling.

        Uses the low-level ``Llama.generate()`` method with
        ``reset=False`` so the static-context state established by
        ``acquire_instance()`` is preserved.  Only the *dynamic*
        portion of the prompt (user message, chat template) is
        evaluated — the static knowledge tokens are already in the
        KV cache from the static fork (resident/batched) or
        ``load_state()`` (legacy).

        For short responses (max_tokens <= 16, e.g. grammar-constrained
        menu picks), the entire response is buffered before yielding.
        This prevents partial chat template delimiters (e.g. ``<|im``)
        from leaking into the response due to a race between token
        generation and stop-sequence detection.

        Integrates with the GenerationTracker for:
        - Health polling (token count progress + phase tracking)
        - Thinking stream capture (pre-delimiter content)
        - Diagnostics (eval duration, generation speed)
        """
        from core.generation_tracker import get_tracker
        from inference.llama_compat import is_eog as _is_eog

        tracker = get_tracker()

        # Per-request outcome stash, reset BEFORE anything can raise. Readers
        # (session_turn_complete, run_completion, the strip) consume it after
        # a success only — but a request that fails at the context guard or
        # mid-decode must not leave the PREVIOUS request's reason and tokens
        # behind for the next reader to take as its own.
        instance._last_end_reason = ""
        instance._last_effective_max = None
        instance._last_length_cause = ""
        instance._last_completion_tokens = None
        instance._last_gen_start_pos = None
        instance._last_temperature = None

        # Split prompt into static (already in KV cache) and dynamic parts.
        #
        # COMPLETION path: prompt_tokens = [static prefix] + [dynamic], so we
        # skip the prefix (already evaluated via load_state).
        # SESSION path: prompt_tokens are PURELY incremental (the restored KV
        # already holds static prefix + prior turns) — callers pass
        # static_in_prompt=False so nothing is skipped. Before this flag, any
        # session turn LONGER than the static prefix had its first n_static
        # tokens silently amputated (turns shorter than the prefix were saved
        # by the n_static > len fallback, which hid the bug): the model saw
        # only the prompt tail and produced blind rewrites/refusals
        # (45f031ac run, cycle-25 process_command placeholder splice).
        static_in_prompt = kwargs.pop("static_in_prompt", True)

        # Nothing of the prompt sits in the KV ahead of it: the flow pins and
        # the static state blob this read were the pool's (removed
        # 2026-12-11). The path's one caller since, the private vision path,
        # passes the whole prompt with static_in_prompt=False.
        flow_key = kwargs.pop("flow_key", None)
        flow_hit_telemetry = False
        n_static = 0
        dynamic_tokens = list(prompt_tokens[n_static:])

        # Context-window guard. For session turns (static_in_prompt=False)
        # the KV base is the instance's current occupancy — static prefix
        # plus all prior turns — not just the static prefix.
        kv_base = n_static
        if not static_in_prompt:
            kv_base = int(getattr(instance, "n_tokens", 0) or 0)
        total_ctx_used = kv_base + len(dynamic_tokens)
        if total_ctx_used >= instance._n_ctx:
            tracker.finish()
            raise ValueError(
                f"Prompt ({total_ctx_used} tokens) exceeds context "
                f"window ({instance._n_ctx})"
            )
        remaining_ctx = instance._n_ctx - total_ctx_used
        effective_max = min(max_tokens, remaining_ctx)

        # For short responses (grammar-constrained menus, single-letter
        # picks), buffer the entire output to prevent partial delimiter
        # tokens from leaking.  The stop-sequence holdback mechanism
        # works per-yield, but when max_tokens is tiny the model often
        # produces the answer token immediately followed by a chat
        # template closer (e.g. <|im_end|>).  Buffering ensures we
        # only yield after generation is fully complete and all stop
        # sequences are cleanly stripped.
        buffer_mode = effective_max <= BUFFER_MODE_MAX_TOKENS

        # Start tracker with full diagnostic context
        tracker.start(
            request_id=kwargs.get("request_id", ""),
            prompt_tokens=len(prompt_tokens),
        )
        log.info(
            "🔧 generate_stream_sync: dynamic=%d tok, static=%d tok, "
            "total_ctx=%d/%d, max_gen=%d%s",
            len(dynamic_tokens),
            n_static,
            total_ctx_used,
            instance._n_ctx,
            effective_max,
            " (buffered)" if buffer_mode else "",
        )

        gen_kwargs = self._build_generate_kwargs(temperature)
        # The temperature this generation ACTUALLY samples at — after the
        # caller's floors and any override. LLMVP owns the model's parameters;
        # clients only request, so this is what the response reports back.
        instance._last_temperature = float(gen_kwargs.get("temp", temperature))
        from formats.registry import get_renderer

        # Use caller-provided stops when given (session mode) — otherwise
        # default to completion-mode stops from the renderer.
        session_mode = stop_texts is not None
        if stop_texts is None:
            stop_texts = get_renderer(self.config.model.family).stop_tokens()

        # Final-channel completion detector (Harmony session mode only). Harmony
        # converts the <|return|> terminator to the history-form <|end|> once a
        # turn ages into the KV, so a deep session never sees <|return|> and the
        # model closes its answer with <|end|> and keeps generating (the
        # astropy-2 runaway). A stateless stop can't distinguish that close from
        # the legal analysis→final reopen; this stateful detector terminates the
        # turn when a NON-EMPTY final message closes. Off for completions (a
        # single final is the whole answer, and <|return|> fires normally) and
        # for non-Harmony families (their gen_stop has no history-form collision).
        final_stop = None
        if session_mode and self.config.model.family == "harmony":
            from inference.final_channel_stop import FinalChannelStop

            final_stop = FinalChannelStop()
        completion_tokens: List[int] = []
        is_first_token = True

        # Degenerate-repetition guard (off only if explicitly disabled per-config).
        gen_cfg = self.config.generation
        guard: Optional[RepetitionGuard] = None
        if gen_cfg.repetition_guard_enabled is not False:
            from inference.repetition import (
                DEFAULT_MAX_CYCLE_PERIOD,
                DEFAULT_MAX_RUN,
                DEFAULT_MIN_CYCLE_REPS,
            )

            guard = RepetitionGuard(
                max_run=gen_cfg.repetition_max_run or DEFAULT_MAX_RUN,
                max_cycle_period=(
                    gen_cfg.repetition_max_cycle_period or DEFAULT_MAX_CYCLE_PERIOD
                ),
                min_cycle_reps=gen_cfg.repetition_min_cycle_reps
                or DEFAULT_MIN_CYCLE_REPS,
                markup_tokens=self._table_token_ids()[0],
                space_tokens=self._table_token_ids()[1],
            )

        # Long-cycle guard + abnormal-exit capture (runaway_capture.py).
        # The RepetitionGuard sees 8-token cycles; paragraph-scale loops
        # sail under it (live: 130k-token menu runaways, text discarded).
        from inference import runaway_capture

        long_cycle_on = gen_cfg.long_cycle_guard_enabled is not False
        capture_dir = getattr(getattr(self.config, "logging", None), "directory", None)

        # Shared per-token state machine (inference/token_pipeline.py) — the
        # same class the batched engine binds per stream. This loop keeps
        # only what is caller-side by contract: EOG detection, tracker
        # marks, the max-tokens budget, and exception/telemetry policy.
        pipeline = TokenPipeline(
            instance,
            stop_texts,
            guard=guard,
            final_stop=final_stop,
            long_cycle_on=long_cycle_on,
            buffer_mode=buffer_mode,
            capture_dir=capture_dir or "./logs",
            capture_meta=lambda: build_capture_meta(
                instance, kwargs.get("request_id", ""), temperature, prompt_tokens
            ),
            initial_prior_tokens=prompt_tokens,
        )

        # Set when this generation ends for a known reason (normal stop,
        # degeneracy, long-cycle). Left None across an abnormal exit —
        # GeneratorExit from an abandoned consumer, i.e. the agent-side
        # watchdog cancelling a runaway — where the finally captures the
        # partial text instead of discarding the evidence.
        gen_end_reason: Optional[str] = None
        hit_cap = False  # stopped by effective_max (not EOG / stop-text)

        # KV position where generation begins: generate() evals dynamic_tokens
        # (reset=False) at [n_tokens, n_tokens+len), then samples from there.
        gen_start_pos = instance.n_tokens + len(dynamic_tokens)

        try:
            for token in instance.generate(dynamic_tokens, **gen_kwargs):
                # End-of-generation token check (caller-side by contract)
                if _is_eog(instance._model, token):
                    log.debug(
                        "🔧 EOG token received after %d tokens", len(completion_tokens)
                    )
                    break

                # Track first token (eval → generating transition)
                if is_first_token:
                    tracker.mark_first_token()
                    is_first_token = False

                completion_tokens.append(token)
                tracker.record_token()

                verdict = pipeline.feed(token)
                if verdict.degenerate:
                    # Guard/long-cycle/detok abort — capture the specimen and
                    # raise through the clean DegenerateGenerationError path.
                    gen_end_reason = verdict.degenerate
                    self._h_runaway_captures += 1
                    pipeline.dump_capture(verdict.degenerate)
                    raise DegenerateGenerationError(
                        verdict.degenerate,
                        tokens_generated=len(completion_tokens),
                    )

                if verdict.end_reason == "final_channel_close":
                    gen_end_reason = "final_channel_close"
                    self._h_final_channel_stops += 1
                    log.debug(
                        "🛑 final-channel stop: turn ended at non-empty final "
                        "close (%d tokens)",
                        len(completion_tokens),
                    )

                # Yield only the *new* bytes that form valid UTF-8 (pipeline
                # holds back incomplete multi-byte chars; buffer_mode holds
                # everything until flush).
                text = pipeline.pop_text()
                if text is not None:
                    yield text

                if verdict.stop or len(completion_tokens) >= effective_max:
                    hit_cap = (
                        not verdict.stop and len(completion_tokens) >= effective_max
                    )
                    break

            # Flush any remaining bytes (final multi-byte char or buffered-mode
            # content). Preserve a specific in-loop reason (e.g.
            # final_channel_close); a budget exit is "length", EOG/stop-text
            # "completed". The budget is effective_max — min(max_tokens,
            # context remaining) — so a turn cut at the CONTEXT ceiling stops
            # well below the caller's max_tokens, and "completed" there read as
            # a clean finish: the 2026-09-22 qwen4exp engine.py turn stopped at
            # 78,120 of a 262,144 request with no </think> and was logged
            # truncated=False. (The batched loop fixed the same hole 07-27.)
            if gen_end_reason is None:
                gen_end_reason = END_LENGTH if hit_cap else "completed"
            instance._last_end_reason = gen_end_reason
            instance._last_effective_max = int(effective_max)
            if hit_cap:
                instance._last_length_cause = (
                    "context" if effective_max < max_tokens else "max_tokens"
                )
            _tail = pipeline.flush()
            if _tail:
                yield _tail

            # Expose the generated token ids + the KV position where generation
            # began, so the session layer can locate the reasoning span for
            # in-place KV compaction (Factor 4 / strip_reasoning).
            instance._last_completion_tokens = list(completion_tokens)
            instance._last_gen_start_pos = gen_start_pos
            # Cache-aware token telemetry (read-only — what the run already
            # computed). kv_base = KV the model SKIPPED prefilling (global static
            # + flow head for stateless; full restored occupancy for sessions);
            # dynamic_tokens = tokens actually prefilled this request.
            instance._last_kv_base = int(kv_base)
            instance._last_dynamic_len = int(len(dynamic_tokens))
            instance._last_flow_hit = bool(flow_hit_telemetry)
            instance._last_flow_key = flow_key or ""
            # Honest cache_hit: did this request skip prefilling MORE than the
            # always-on global static fork? That captures resident-session reuse
            # (the ~89% of real work) and flow-pin hits alike. The old signal read
            # _last_flow_hit only — the flow-pin, which fires on the ~1/N stateless
            # completions — so it reported ~0% while the resident cache was doing
            # the heavy lifting. (_last_flow_hit is kept for flow-pin-specific stats.)
            instance._last_cache_hit = (
                bool(flow_hit_telemetry) or int(kv_base) > self._resident_static_len
            )
            # A decode completed, so whatever was wrong is no longer wrong.
            # Resetting here is what keeps the unservable escalation aimed at
            # a CONSECUTIVE heal/fail loop rather than at a slow drip of
            # unrelated transients accumulating over a long run.
            if self._consecutive_unhealed_decode_failures:
                log.info(
                    "✅ decode recovered after %d unhealed failure(s) — counter reset",
                    self._consecutive_unhealed_decode_failures,
                )
                self._consecutive_unhealed_decode_failures = 0
            instance._healed_since_failure = False
        except RuntimeError as e:
            # llama_decode -3 (GGML_STATUS_FAILED) latches the Metal backend:
            # ggml-metal sets a sticky has_error on any failed command buffer
            # and every later decode on this CONTEXT fails until it is
            # recreated. Mark the instance so release/acquire heals it via a
            # targeted context refresh; -2 (alloc failed) gets the same cure.
            if self._is_fatal_decode(e):
                self._mark_decode_failure(instance, e)
            raise
        finally:
            # Abnormal exit with substantial output and no recorded reason:
            # the consumer abandoned the stream — in practice the agent-side
            # health watchdog cancelling a runaway. Capture the partial text
            # the cancellation used to discard (live: 43 cancellations at up
            # to 130k tokens with zero forensic evidence).
            if (
                gen_end_reason is None
                and len(completion_tokens) >= runaway_capture.CHECK_INTERVAL
            ):
                pipeline.dump_capture(
                    "abandoned by consumer (watchdog cancel or disconnect)"
                )
            tracker.finish()

    async def generate_async(
        self,
        instance: Any,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        **kwargs,
    ) -> str:
        """Asynchronous text generation on the batched engine (_batched_stream).

        The async wrappers are the only sanctioned serving entry points:
        they hold generation_guard, whose count a refresh drain waits on.
        (generate_sync / generate_stream_sync drive a private vision
        context directly, outside the engine.)

        ``_nested_guard=True`` (popped, never forwarded) marks a call made
        from inside an enclosing generation_guard (session_turn) — the
        guard then only balances the counter instead of re-waiting the
        gates.
        """
        nested = kwargs.pop("_nested_guard", False)
        async with self.generation_guard(nested=nested):
            self._h_requests_since_refresh += 1  # drives the periodic context refresh
            self._last_request_monotonic = (
                time.monotonic()
            )  # the refresh's quiet period
            parts: List[str] = []
            agen = self._batched_stream(
                instance, prompt_tokens, max_tokens, temperature, **kwargs
            )
            try:
                async for chunk in agen:
                    parts.append(chunk)
            finally:
                # Deterministic finalization: a consumer cancel (agent
                # watchdog) abandons the delegated asyncgen mid-yield and
                # its finally (bridge.closed + engine.cancel) would defer
                # to GC — the engine keeps decoding into a dead bridge and
                # this guard never exits (the phantom in_flight wedge).
                # aclose() runs it NOW; shielded so a pending cancel can't
                # skip it (the pool branch's close-before-release pattern).
                with anyio.CancelScope(shield=True):
                    await agen.aclose()
            return "".join(parts)

    async def generate_stream_async(
        self,
        instance: Any,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Asynchronous streaming text generation on the batched engine.

        Holds generation_guard for the stream's lifetime. If a consumer
        abandons the stream (agent-side watchdog cancel, disconnect), the
        finally runs _batched_stream's own finally at once (shielded), so
        the engine retires the stream instead of decoding into a dead
        bridge.

        ``_nested_guard``: see generate_async.
        """
        nested = kwargs.pop("_nested_guard", False)
        async with self.generation_guard(nested=nested):
            self._h_requests_since_refresh += 1  # drives the periodic context refresh
            self._last_request_monotonic = (
                time.monotonic()
            )  # the refresh's quiet period
            agen = self._batched_stream(
                instance, prompt_tokens, max_tokens, temperature, **kwargs
            )
            try:
                async for chunk in agen:
                    yield chunk
            finally:
                # See generate_async: run _batched_stream's finally NOW,
                # shielded, instead of at GC. (If OUR consumer abandons
                # this generator lazily too, this still fires at its
                # finalization — the seat reaper backstops the gap.)
                with anyio.CancelScope(shield=True):
                    await agen.aclose()
            return

    async def _batched_stream(
        self,
        seat: Any,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        stop_texts: List[str] | None = None,
        **kwargs,
    ) -> AsyncGenerator[str, None]:
        """Batched-mode generation: submit a StreamRequest to the decode
        engine and relay its OutputBridge. Mirrors generate_stream_sync's
        request shaping (static/dynamic split, stop defaults, telemetry
        contract); the per-token loop itself lives in the engine.
        """
        from core.generation_tracker import get_tracker
        from core.peek import COMPLETED, FAILED, CANCELLED
        from core.peek import get_registry as _peek_registry
        from formats.registry import get_renderer
        from inference.batched_engine import OutputBridge, StreamRequest

        tracker = get_tracker()
        # The effort the prompt was RENDERED at (the head-swap below may refuse
        # it, but the generation prompt already carries it): peek's split hint.
        _peek_effort = kwargs.get("effort")

        static_in_prompt = kwargs.pop("static_in_prompt", True)
        # Stateless flow cache under batched (2026-07-30; was a documented
        # pool-only deferral). HIT = install the pinned [static + flow head]
        # onto this fresh seat and prefill only the tail; MISS = request a
        # BUILD — this stream prefills [head + tail] normally and, on a NORMAL
        # completion, the decode thread range-copies [0, prefix_len) onto the
        # flow band. Measured payout on glm (pool, same mechanism):
        # 3.51s/call = 49% of prefill at realistic head sizes.
        flow_key = kwargs.pop("flow_key", None)
        flow_prefix_len = int(kwargs.pop("flow_prefix_len", 0) or 0)
        flow_build = None
        flow_hit = False
        if (
            flow_key
            and static_in_prompt
            and 0 < flow_prefix_len <= len(prompt_tokens)
            and self._engine is not None
            and len(self._batched_seq_map().flow_seqs)
        ):
            _fresh_seat = int(seat.n_tokens or 0) == int(seat.static_len)
            _pin = self._engine._flow_pins.get(flow_key)
            if _pin is not None and _fresh_seat and _pin.n_tokens == flow_prefix_len:
                self._engine.install_flow_sync(seat, _pin)
                flow_hit = True
            elif _fresh_seat:
                flow_build = (
                    flow_key,
                    flow_prefix_len,
                    list(prompt_tokens[:flow_prefix_len]),
                )
        # Per-request sampling overrides (the degen-retry recipe: presence
        # penalty + a widened window), merged over the config's defaults below
        # as generate_stream_sync does. Dropped here until 2026-12-11, so a
        # batched retry ran at its temperature alone.
        _sampling_overrides = kwargs.pop("sampling_overrides", None)

        # Per-request reasoning effort for STATELESS completions (batched
        # parity with generate_stream_sync). Session turns never carry the
        # kwarg. Preconditions: fresh seat (only its head in KV — the same
        # contract the static split below already assumes), pinned point head
        # of equal length. Install head + swap prompt head tokens together so
        # the split stays exact; restore the persona head afterward so the
        # next request on this seat sees its contract intact.
        _effort = kwargs.pop("effort", None)
        _restore_head = None
        if flow_hit and _effort is not None:
            # Pool parity: the reasoning head-swap is refused under a pinned
            # flow prefix — the flow head REPLACED the seat's whole content and
            # a whole-seq reasoning install would throw the pin away.
            log.debug("completion effort=%s refused (flow prefix pinned)", _effort)
            _effort = None
        _point = self._resolve_head(_effort) if _effort is not None else None
        if _point is not None and _point.line != self._reasoning_default_line:
            _level = _point.describe()
            _persona_head = self._engine._persona_heads.get(
                getattr(seat, "persona", "default")
            )
            _level_head = self._engine._reasoning_heads.get(_point.line)
            if (
                self._reasoning_head_swap
                and static_in_prompt
                and _level_head is not None
                and _persona_head is not None
                and _level_head.n_tokens == seat.static_len
                and int(seat.n_tokens or 0) == int(seat.static_len)
                and len(prompt_tokens) >= seat.static_len
            ):
                self._engine.install_head_sync(seat, _level_head)
                prompt_tokens = list(_level_head.tokens) + list(
                    prompt_tokens[_level_head.n_tokens :]
                )
                _restore_head = _persona_head
                self._h_reasoning_swaps += 1
                log.info(
                    "🧠 completion head-swap → %s (seat seq %d, batched)",
                    _level,
                    seat.seq,
                )
            else:
                log.debug("completion %s refused (batched preconditions)", _level)

        if flow_hit:
            n_static = flow_prefix_len
        else:
            n_static = seat.static_len if static_in_prompt else 0
        if n_static > len(prompt_tokens):
            n_static = 0  # safety fallback (pool parity)
        dynamic_tokens = list(prompt_tokens[n_static:])
        kv_base = n_static if static_in_prompt else int(seat.n_tokens or 0)

        session_mode = stop_texts is not None
        if stop_texts is None:
            stop_texts = get_renderer(self.config.model.family).stop_tokens()

        sampling_kwargs = self._build_generate_kwargs(temperature)
        sampling_kwargs.pop("reset", None)
        if _sampling_overrides:
            sampling_kwargs.update(_sampling_overrides)
        # Think-hold: request-level close-tag ban for the first N tokens
        # (inference/think_hold.py). Consumed by _build_sampling_params as a
        # per-stream CustomSampler.
        _think_hold = kwargs.pop("think_hold", None)
        if _think_hold:
            sampling_kwargs["think_hold"] = dict(_think_hold)
        # Think-shut, likewise (inference/think_shut.py).
        _think_shut = kwargs.pop("think_shut", None)
        if _think_shut:
            sampling_kwargs["think_shut"] = dict(_think_shut)
        grammar = kwargs.pop("grammar", None)
        request_id = kwargs.get("request_id", "")

        tracker.start(request_id=request_id, prompt_tokens=len(prompt_tokens))
        bridge = OutputBridge(asyncio.get_running_loop())
        req = StreamRequest(
            prompt_tokens=dynamic_tokens,
            max_tokens=max_tokens,
            sampling_kwargs=sampling_kwargs,
            out=bridge,
            persona=getattr(seat, "persona", "default"),
            slot=seat,
            stop_texts=list(stop_texts),
            session_mode=session_mode,
            grammar=grammar,
            request_id=request_id,
            temperature=temperature,
            kv_base=kv_base,
            flow_build=flow_build,
            flow_hit=flow_hit,
            flow_key=str(flow_key or "") if (flow_build or flow_hit) else "",
        )
        stream_id = self._engine.submit(req)
        log.info(
            "🔧 batched stream %s: dynamic=%d tok, kv_base=%d, max_gen=%d "
            "[seq %d, %s]",
            stream_id,
            len(dynamic_tokens),
            kv_base,
            max_tokens,
            seat.seq,
            req.persona,
        )
        peek = _peek_registry()
        live = self._peek_open(request_id, _peek_effort, session_mode)
        peek_end = CANCELLED
        completed = False
        try:
            async for chunk in bridge:
                peek.append(live, chunk)
                yield chunk
            completed = True
            peek_end = COMPLETED
        except (GeneratorExit, asyncio.CancelledError):
            raise
        except BaseException:
            peek_end = FAILED
            raise
        finally:
            peek.close(live, peek_end)
            if not completed:
                # Consumer abandoned (watchdog cancel / disconnect) — the
                # engine retires the stream and captures the partial text.
                bridge.closed = True
                self._engine.cancel(stream_id)
            if _restore_head is not None:
                # Put the persona head back so the seat honors its fresh-seat
                # contract for the next request.
                try:
                    self._engine.install_head_sync(seat, _restore_head)
                except Exception:  # noqa: BLE001 — restore is best-effort
                    log.warning("persona head restore failed (seat seq %d)", seat.seq)
            # quiet: under batched concurrency the shared status blends
            # streams — the ENGINE reports the truthful per-stream
            # completion at retirement (batched_engine._retire →
            # report_completion). This finish only closes the liveness meter.
            tracker.finish(quiet=True)

    # ------------------------------------------------------------------
    # Health & tokenization
    # ------------------------------------------------------------------

    def seats_in_use(self) -> Optional[Tuple[int, int]]:
        """(seats held by a request, seats there are). A seat is held from
        its checkout to its release, so a session pinned between turns
        counts, as it does in health's ``checked_out``."""
        return (int(self._checked_out), int(self._pool_size))

    def seat_outlook(self, persona: Optional[str] = None) -> Optional[str]:
        """Why a seat asked for now would not be handed out at once:
        "warming" while the backend is starting or refreshing its context
        (acquire_instance's gates); "full" while every seat is held; None
        when one is free. Read just before acquire_instance, for the asker's
        sake only (core/pair_times.py, the "asking" stage): it decides
        nothing."""
        gates = (
            self._ready_event,
            getattr(self, "_refresh_admission_gate", None),
        )
        if any(gate is not None and not gate.is_set() for gate in gates):
            return "warming"
        queue = self._pool_queue
        if queue is None:
            return "warming"
        if queue.qsize() > 0:
            return None
        return "full"

    def get_health_status(self) -> dict:
        """Get backend health status.

        Reports ``"initializing"`` before startup completes and ``"ok"``
        when fully operational. The pool-era fields keep their names and
        mean, under batched: ``pool_size`` the seats, ``available_instances``
        the idle seats, ``active_instances`` the contexts (1), ``jit_enabled``
        always false, ``decode_mode`` always "batched".
        """
        ready = self._ready_event.is_set()
        # Sum across persona queues (single-persona: just _pool_queue).
        available = (
            sum(q.qsize() for q in self._persona_queues.values())
            if (self._persona_queues)
            else (self._pool_queue.qsize() if self._pool_queue else 0)
        )
        active = len(self._all_instances)

        if not ready:
            status = "initializing"
        else:
            status = "ok"

        now = time.monotonic()
        info = {
            "status": status,
            "pool_size": self._pool_size,
            "available_instances": available,
            # Per-persona idle counts (multi-persona pooling readiness).
            "personas": {
                name: q.qsize() for name, q in sorted(self._persona_queues.items())
            },
            "active_instances": active,
            # Active GENERATIONS (GPU-busy), not checkouts — a session
            # pinned between turns shows in_flight 0 / checked_out 1.
            "in_flight": self._active_generations,
            "checked_out": self._checked_out,
            "shared_model": True,
            "hybrid_model": self._is_hybrid,
            "jit_enabled": False,
            "instances": [
                {
                    "age_seconds": round(now - meta.created_at, 1),
                    "idle_seconds": round(now - meta.last_released_at, 1),
                    "warmup_seconds": round(meta.warmup_seconds, 2),
                    "is_primary": meta.is_primary,
                }
                for meta in self._instance_meta.values()
            ],
        }
        info["decode_mode"] = "batched"
        # Real KV token budget for client-side admission gates (the swarm
        # pool-fit gate): the SHARED pool. pool_size is the SEAT count;
        # without this field clients had to hardcode the geometry (the 48k
        # gemma pool was gated against gpt-oss's 131k).
        n_ctx = getattr(getattr(self.config, "model", None), "n_ctx", None)
        if n_ctx:
            info["kv_pool_tokens"] = int(n_ctx)
        # The OTHER context limit (the swarm/model split): the per-stream
        # trained ceiling every single stream is bounded by.
        stream_lim = self._stream_ctx_limit()
        if stream_lim:
            info["model_max_context"] = stream_lim
        if self._engine is not None:
            # Batched engine internals; a fatal latch flips overall status
            # so dashboards/soaks see the outage without new fields.
            engine_health = self._engine.health()
            info["batched_engine"] = engine_health
            # SEAT INTEGRITY (2026-10-10): a doubly-issued seat ran 5.5 h
            # with health "ok". Refused clears and dropped stale releases
            # are its fingerprints -- both stay near zero on a sound pool.
            info["seat_clear_refusals"] = int(
                (engine_health or {}).get("clear_refusals") or 0
            )
            info["stale_seat_releases"] = self._h_stale_seat_releases
            info["duplicate_seat_requeues"] = self._h_duplicate_requeues
        stats = getattr(self, "_vision_batched_stats", None)
        if stats:
            # health() is the free dict — NEVER capacity_fields() (a frozen
            # snapshot; an unknown key silently kills every publish).
            info["vision_batched"] = dict(stats)
            if engine_health.get("engine_fatal"):
                info["status"] = "error"

        # ── Deep-health: long-run degradation signals ──────────────────
        # Memory residency/pressure — the Apple-Silicon unified-memory KV/weight
        # eviction failure mode shows here as falling RSS / rising system %
        # while a long run is active (cf. flow-cache fallbacks below).
        try:
            import psutil

            vm = psutil.virtual_memory()
            info["mem_process_rss_mb"] = round(
                psutil.Process().memory_info().rss / 1e6, 1
            )
            info["mem_system_used_percent"] = vm.percent
            info["mem_system_available_mb"] = round(vm.available / 1e6, 1)
            # Wired (unevictable) bytes — on macOS a drop here while the model is
            # loaded means weights/KV got evicted to the compressor.
            wired = getattr(vm, "wired", None)
            if wired is not None:
                info["mem_system_wired_mb"] = round(wired / 1e6, 1)
        except Exception:
            pass
        # Rebuild memory black box (2026-08-03 swarm kill). The scalars above
        # are a spot reading; this is the windowed record around each context
        # rebuild — the one interval where a multi-GB free and a multi-GB
        # allocation happen back to back, and the only place a fatal transient
        # can hide. `headroom_low_mb_trend` is the load-bearing field: a floor
        # walking downward across rebuilds is the shape that precedes a death
        # and is invisible in any single record.
        try:
            from core.mem_probe import health_block

            info["rebuild_memory"] = health_block(self)
        except Exception:  # noqa: BLE001 — health must never fail on telemetry
            pass
        # Flow/resident KV-cache health: live size + cumulative churn. A rising
        # fallback rate is the canary for KV-cache instability under pressure.
        # flow_cache_entries = live seq-ops pins (per-instance pool hot-sets +
        # the batched band); the M8 blob registry this used to count was
        # deleted 2026-07-30.
        info["flow_cache_entries"] = sum(
            len(getattr(inst, "_flow_seqs", {}) or {}) for inst in self._all_instances
        ) + len(getattr(getattr(self, "_engine", None), "_flow_pins", {}) or {})
        info["resident_active"] = self._resident_active
        # Session KV strategy, readable without parsing the load log. The probe
        # needs the EFFECTIVE strategy and the arch answer separately: "requested
        # but denied" and "never requested" both leave resident inactive, and
        # only the first is a bug.
        info["session_strategy"] = self._session_strategy()
        info["session_can_shift"] = self._session_can_shift
        info["resident_requested"] = self._resident_requested
        # The TRUE per-seq window (0 = undetermined). Under kv_unified:false a
        # fragmented context gives each seq n_ctx/n_seq_max cells; a consumer
        # sizing work against n_ctx alone repeats the hy3 sweep failure.
        #
        # READ THE CACHE, NEVER THE LIVE CONTEXT (2026-08-09). This line used
        # to call _seq_ctx_limit(_p._ctx, ...) → llama_n_ctx_seq through
        # ctypes. n_ctx_seq is immutable for a built context, so the probe
        # bought nothing — and a health query landing mid-rebuild (refresh or
        # latch heal, which free the context before recreating it)
        # dereferenced the freed pointer and killed the SERVER: three
        # identical crash reports on the hy3 run, all
        # `libllama!llama_n_ctx_seq, KERN_INVALID_ADDRESS at 0xc`, each
        # ending a multi-hour arm. The try/except below is powerless against
        # a native SIGSEGV — it never caught one. Every build and rebuild
        # site now caches _n_ctx_seq; this reads that int.
        try:
            _p = self._primary_instance
            info["n_ctx_seq"] = int(getattr(_p, "_n_ctx_seq", 0) or 0)
        except Exception:  # noqa: BLE001
            info["n_ctx_seq"] = 0
        _eng = getattr(self, "_engine", None)
        info["flow_builds"] = self._h_flow_builds + getattr(_eng, "h_flow_builds", 0)
        info["flow_hits"] = self._h_flow_hits + getattr(_eng, "h_flow_hits", 0)
        info["flow_evicts"] = self._h_flow_evicts + getattr(_eng, "h_flow_evicts", 0)
        info["flow_fallbacks"] = self._h_flow_fallbacks
        info["runaway_captures"] = self._h_runaway_captures
        info["decode_failures"] = self._h_decode_failures
        info["unhealed_decode_failures"] = self._consecutive_unhealed_decode_failures
        info["unservable"] = self._unservable
        info["latch_heals"] = self._h_latch_heals
        info["final_channel_stops"] = self._h_final_channel_stops
        info["context_refreshes"] = self._h_context_refreshes
        info["requests_since_refresh"] = self._h_requests_since_refresh
        # Starvation visibility (2026-08-07): a 45h run deferred every
        # refresh invisibly — this makes the deferral count queryable.
        info["refresh_deferred"] = self._h_refresh_deferred
        return info

    def tokenize(self, text: str, special: bool = False) -> List[int]:
        """Tokenize text using the model's tokenizer.

        ``special`` parses special-token strings as canonical single tokens —
        pass True only for trusted structural framing (see tokenize_segments).
        """
        if self._primary_instance is not None:
            return self._primary_instance.tokenize(
                text.encode("utf-8"), add_bos=False, special=special
            )

        # Fallback: create temporary instance just for tokenization
        temp_inst = self._create_primary_instance()
        result = temp_inst.tokenize(
            text.encode("utf-8"), add_bos=False, special=special
        )
        del temp_inst
        return result

    def detokenize(self, tokens: List[int]) -> str:
        """Convert tokens back to text."""
        if self._primary_instance is not None:
            return self._primary_instance.detokenize(tokens)

        # Fallback: create temporary instance just for detokenization
        temp_inst = self._create_primary_instance()
        result = temp_inst.detokenize(tokens)
        del temp_inst
        return result
