#!/usr/bin/env python3
"""
Llama.cpp Backend Implementation

One context serves every stream: the batched decode engine
(inference/batched_engine.py) decodes N working sequences per step, vision
streams too (an image's cells on a seat; the private vision contexts went on
2026-12-21).
"""

import asyncio
import contextlib
import logging
from core.config import drops_prior_reasoning, resolve_working_seats
import os
import time
from collections import OrderedDict
from enum import Enum
from pathlib import Path
from typing import (
    Any,
    AsyncGenerator,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Tuple,
)

import anyio

from starlette.concurrency import run_in_threadpool

from inference import chaos
from inference.head_graft import (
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
from inference import gguf_sizes
from inference.attention_record import Asker, hold_to_record
from inference.load_options import (
    ROPE_FIELDS,
    context_options,
    model_options,
    bundle_environment,
    tier_environment,
)
from inference.batched_engine import (
    CacheProfile,
    EngineOptions,
    HeadSplice,
    shutdown_error,
)
from core.errors import PromptTooLarge, RetryShortly, SeatBusy
from inference.decode_constants import BUFFER_MODE_MAX_TOKENS, END_LENGTH
from inference.generate_options import PRIVATE_LOOP_FIELDS, GenerateOptions
from inference.token_pipeline import TokenPipeline, build_capture_meta
from inference.vision_phases import VisionPhases

log = logging.getLogger("llm-mvp")

#: The engine's turn-checkpoint health keys (BatchedEngine.health), which the
#: backend's health carries at its top level.
CHECKPOINT_HEALTH = (
    "checkpoint_spares",
    "checkpoint_captures",
    "checkpoint_restores",
    "checkpoint_restore_failures",
    "checkpoint_drops",
    "checkpoint_draft_cuts",
    "checkpoint_copy_cuts",
    "window_losses",
)


class HeadKept(Enum):
    """Why a session turn kept the head its seat holds instead of the head
    its effort resolves to (the reasoning head swap; logged with it, and
    counted in health as ``reasoning_head_kept_<value>``)."""

    #: Option (b) of dev/effort_line/HEAD_SWAP.md: a gated family's point that
    #: does not think (inkling's 0, gemma's off): the gate closes the turn.
    NOT_THINKING = "not_thinking"
    #: The point's head differs in token count from the seat's: a splice would
    #: misplace the body (inkling's 0 point, 10 tokens against 12).
    UNEQUAL_LENGTH = "unequal_length"
    #: No head is pinned for the point's line (a re-pin that failed).
    NO_PIN = "no_pin"
    #: No band holds the point's head. On a cache that keeps a stream per
    #: sequence (no reasoning band at all): a session's later turn on a
    #: bundle that cannot copy a body's tail between two streams
    #: (_seq_cp_tail). With the tail copy the head is read and goes under the
    #: body (2026-12-19), and a stateless request and a session's first turn
    #: read their head either way. On any other cache: a value inside a native
    #: range, which is never pinned.
    NO_BAND = "no_band"
    #: The cache copies whole sequences only (_copies_whole_sequences_only,
    #: Kimi K3.1's): no other head can go under a body there, so a session
    #: keeps the head its first turn installed (2026-12-29).
    NO_SPLICE = "no_splice"
    #: The restricted profile's copy did not verify: the seat was left as it
    #: was, or scrubbed and replayed on the head it held
    #: (BatchedEngine.splice_stale_body_sync).
    COPY_FAILED = "copy_failed"


#: The reasoning head swap's health keys (get_health_status): heads installed
#: whole (a session's turn 0, a stateless completion, a restricted seat that
#: held no body), heads spliced under a body, and the turns that kept their
#: head, by reason (HeadKept).
REASONING_HEAD_HEALTH = (
    "reasoning_head_installs",
    "reasoning_head_splices",
    # a head taken whole by a seat cleared for it, its session's history
    # replayed under it (HeadSplice.REPLAYED: a pending ring cut)
    "reasoning_head_replays",
    # a head READ by a seat that held no body, for a level with no pinned
    # head (a native range's value, a cache with no reasoning band)
    "reasoning_head_reads",
    *(f"reasoning_head_kept_{why.value}" for why in HeadKept),
)

# The seq a head is evaluated on before it is copied onto its band seq
# (_pin_batched_heads): seq 0, idle at warmup and at a rebuild.
SEQ_WORKING = 0

#: Seconds a request waits for initialize() to finish before it fails.
_READY_TIMEOUT_S = 600

#: A model's ``rope_type`` (ouro's Model.int) for M-RoPE / IM-RoPE attention, positions a K-shift cannot move
#: (llama.h: LLAMA_ROPE_TYPE_MROPE = GGML_ROPE_TYPE_MROPE 8, IMROPE = GGML_ROPE_TYPE_IMROPE 40).
_MROPE_ROPE_TYPES = (8, 40)


# ── ggml/llama.cpp native log forwarding ──────────────────────────────
# verbose=False installs a NULL llama.cpp log callback, which SWALLOWS the
# Metal backend's own error lines — including `command buffer failed with
# status 5 (Insufficient Memory)` and the sticky-latch notice `backend is in
# error state from a previous command buffer failure` that explain every
# llama_decode -3. Forward native logs into our logger instead so production
# is never blind to the first failure of an episode (ouro_llama's set_log
# keeps its own C callback alive; the ref here marks it installed).
_GGML_LOG_LEVELS = {2: logging.INFO, 3: logging.WARNING, 4: logging.ERROR}
_ggml_log_cb = None  # the installed callback: once per process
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


class _Placement(NamedTuple):
    """Where a load's bytes live, for the KV preflight
    (LlamaCppBackend._preflight_placement). ``cards``: the discrete GPUs that
    hold its layers (resident_models.gpu_devices entries), empty when every
    byte is held to host RAM; ``note``: why it is, for a refusal (empty on
    unified memory, where host RAM is what the GPU allocates from)."""

    cards: tuple
    note: str


class _RowGather(NamedTuple):
    """The buffer llama.cpp's row gather reserves for a load
    (LlamaCppBackend._row_gather_bytes), and what it is the product of beside
    the pool's cells; zeros where nothing is reserved."""

    bytes: int
    layer_bytes: int
    sequences: int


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
        "🧩 llama.cpp binding: ouro_llama, bundle %s (%s @ %s, built %s)",
        getattr(getattr(bundle, "path", None), "name", "?"),
        man.get("tree", "?"),
        str(man.get("commit", "?"))[:12],
        man.get("built", "?"),
    )
    return


def _pool_cells(allocation: int, seq_window: int) -> int:
    """The cells a batched engine's streams SHARE: the per-seq window llama.cpp
    reports (under kv_unified it IS the whole allocation; split, a seq can
    never reach past its own share), else the allocation. Never clamped by
    model_max_context -- that bounds ONE stream, not the pool (2026-10-12:
    the clamp shrank muse's 327,680-cell pool to 131,072 in admission)."""
    return int(seq_window or allocation or 0)


def _pin_on_band(ctx: Any, src: int, band_seq: int) -> None:
    """Make band seq ``band_seq`` hold exactly ``src``'s cells (a pinned head
    or a session snapshot): its old cells dropped, ``src``'s shared onto it
    (seq_cp tags cells, never copies). A band seq is never a seat, so no seat
    bookkeeping is involved; a seat is filled from a band through the engine
    (BatchedEngine._install_head, install_flow_sync, install_snapshot_sync)."""
    ctx.memory_seq_rm(band_seq, 0, -1)
    ctx.memory_seq_cp(src, band_seq, -1, -1)


class LlamaCppBackend:
    """
    LLMVP's backend, on the ouro_llama bindings.

    One primary ``Llama`` instance loads the model weights and owns the
    ONE context the batched decode engine runs every seat on (ONE
    context, N working seqs, one llama_decode per step — the
    llama-server slot pattern; see inference/batched_engine.py), vision
    streams included. Hybrid/recurrent models run the restricted profile
    (cache_strategy hybrid_batched).
    """

    #: The name the boot and shutdown logs give this backend.
    backend_name = "llama_cpp"

    def __init__(
        self,
        config: Any,
        *,
        primary: bool = False,
        resident_name: str = "",
        asker: Asker = Asker.SERVER,
    ):
        # Who loads this model: a server, or a tool that measures. Only what
        # an unproven attention means depends on it (_hold_attention_to_record).
        self.asker = asker
        # The process's primary model (factory.initialize_backend_async): the
        # one backend sessions are served on. A secondary
        # (core/resident_models.load) hosts none, so it plans no turn-checkpoint
        # spares (_turn_spares).
        self._is_primary = bool(primary)
        # A hot secondary's registry name, the one it was loaded under and
        # requests name it by (served_name). The primary has none: it is
        # reached by its own name or by none, and that name changes with a
        # swap while this backend does not.
        if primary and resident_name:
            raise ValueError(
                f"a backend is the primary or the secondary {resident_name!r}, "
                "not both"
            )
        self._resident_name = resident_name
        # Set as shutdown() begins, and never cleared: a backend is not
        # brought up again (a swap or a reload builds a new one). What a
        # request reaching it afterwards gets: no_engine_error. An event, so a
        # request waiting for a seat ends at once (_wait_for_seat).
        self._shut_down = asyncio.Event()
        self._primary_instance: Any = None  # Owns the model weights
        # the live split of a split model (inference/split_link.SplitWatch)
        self._split_watch: Any = None
        # A streamed model's routing lean (core/routing_lean.RoutingLean).
        self._routing_lean: Any = None
        # The idle seats (SeqSlot), handed out by acquire_instance. None until
        # initialize() has warmed the engine, and again after shutdown().
        self._pool_queue: Optional[asyncio.Queue] = None
        # When the seats were first queued (health's ``instances`` entry).
        self._serving_since: Optional[float] = None
        self._pool_size = resolve_working_seats(config.resources)
        self._engine: Any = None  # the BatchedEngine (initialize)
        # DFlash drafter (inference/speculative_dflash) when the config asks
        # for model.speculative_type: dflash; attached to the batched context.
        self._spec: Any = None
        self._engine_seats: List[Any] = []  # SeqSlot seats (batched mode)
        self._batched_map: Any = None  # memoized SeqMap (batched mode)
        # The vision paths (core.config.VISION_PATHS) this model has served a
        # request on, added by core/inference.py run_vision_completion: each
        # path's lazy buffers exist from its first request on (the encoder
        # pool), and the memory governor stops holding memory free for that
        # path (core/resident_models.py).
        self.vision_paths_served: set = set()
        # The batched vision path's counters, kept per model and filled by
        # core/inference.py (None until its first request; health reports
        # them from then on). The model's ONE pool of projector copies
        # (vision_encoders(), made at the first vision request). The
        # projector for head images (knowledge.images) is made at the first
        # pin. shutdown() closes the projectors. (The private vision path's
        # contexts, their pool and its counters went on 2026-12-21.)
        self._vision_batched_stats: Optional[dict] = None
        # The batched vision path's gate and phase record, this model's own
        # (core/inference.py _run_vision_batched): at most
        # model.vision_batched_max_streams of its vision requests inside the
        # path at once, and where their time goes (inference/vision_phases.py).
        # Until 2026-12-21 both were process-wide: one semaphore sized by the
        # first config that used it, and one record that would have blended a
        # hot secondary's requests into the primary's once secondaries served
        # batched. They go with the backend, so a swap starts both afresh.
        self.vision_streams = asyncio.Semaphore(config.model.vision_batched_max_streams)
        self.vision_phases = VisionPhases()
        self._vision_encoder_pool: Any = None
        self._head_encoder: Any = None
        self._tokenizer = None
        # Hybrid/recurrent model support
        self._is_hybrid = False
        self._swa_window = 0  # windowed sliding-window caches (initialize)
        self._full_window = 0  # the full profile's full-size ones (initialize)
        # (The M8 save_state-blob flow cache — self._flow_states — was deleted
        # 2026-07-30; the seq-ops mechanisms below are the only flow caches.)
        # Resident in-context sequence cache (asked for by cache_strategy batched,
        # the full profile). When active, the pristine static prefix lives on
        # SEQ_STATIC and is forked (memory_seq_cp) onto a working seq per request.
        # _resident_active is set in initialize() after the can_shift gate.
        self._resident_requested = not config.restricted_profile
        self._resident_active = False
        # Whether the ARCH can host the resident cache, asked at load whether or
        # not we requested it. None = not yet asked / unaskable.
        #
        # WHY UNCONDITIONALLY: the can_shift gate below used to run only when
        # resident was REQUESTED, so a config without the resident cache
        # produced no evidence either way and the answer stayed unknown. hy3 sat
        # in that state through a full tier arm, paying O(n^2) session re-prefill
        # (60.8% of run wall at 58min) while nobody could say whether the flat
        # path was even available to it. An unasked question is not a measurement.
        self._session_can_shift: Optional[bool] = None
        self._resident_static_len = 0
        # The stateless flow band's size (flow_kv_cache_max): each flow's
        # [static + flow head] pinned on a band seq of the batched seq map.
        self._flow_hot_set = config.model.flow_kv_cache_max
        # Health/degradation counters (cumulative for the server's lifetime),
        # surfaced via get_health_status for long-run monitoring (the flow
        # cache's are the engine's). Runaway captures indicate generation
        # pathologies.
        self._h_runaway_captures = 0
        # Fatal decode failures (llama_decode -3/-2 — the Metal error latch) in
        # the private generation loop (generate_stream_sync); the shared
        # context's, its heals and the heal-then-fail-again count are the
        # engine's (BatchedEngine._on_fatal).
        self._h_decode_failures = 0
        # Set once the engine's heal-then-fail-again count reached its limit
        # and the process was told to stop (_declare_unservable).
        self._unservable = False
        # Harmony final-channel dynamic stop (see inference/final_channel_stop):
        # how many session turns ended at a non-empty final close rather than the
        # (history-form-shadowed) <|return|>. Non-zero confirms the stop is doing
        # real work; a spike alongside short turns would flag premature firing.
        self._h_final_channel_stops = 0
        # Where this model's token records go (generation.token_record); made
        # with the engine, None when the config keeps none.
        self._token_records: Any = None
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
        self._snapshot_max = config.model.session_snapshot_max
        self._snap_registry: "OrderedDict[str, dict]" = OrderedDict()
        # Batched snapshot band: key -> snapshot seq id on the single context.
        self._batched_snap_seqs: Dict[str, int] = {}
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
        _model_cfg = config.model
        _fam = _model_cfg.family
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
        _gated = False
        _in_head = False
        if self._effort_schema is not None and getattr(
            self._effort_schema, "effort", None
        ):
            from formats.effort import (
                effective_spec,
                head_carries_level,
                resolve_effort,
            )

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
                    (_thinking if _res.think else _quiet).add(_line)
                    if _line != self._reasoning_default_line:
                        self._reasoning_pins.setdefault(_line, _pt.at)
                self._reasoning_quiet_lines = _quiet - _thinking
                _gated = bool(_spec.gated)
                _in_head = head_carries_level(self._effort_schema, _model_cfg)
            except Exception as exc:  # noqa: BLE001 — a bad config: no head-swap
                log.warning("effort points unresolvable (%s) — head-swap off", exc)
                self._reasoning_pins = {}
                self._reasoning_quiet_lines = set()
                _in_head = False
        # The pinned lines, in point order — the seq map's reasoning band keys.
        self._reasoning_pin_levels = list(self._reasoning_pins)
        # Head-swap needs the reasoning steer to live in the CACHED system head:
        # a slot the line renders into (harmony's inline "Reasoning: <line>",
        # a reasoning_prefix, a post_system block) AND at least two distinct
        # lines. Until 2026-12-04 the test was "harmony, or a reasoning.levels
        # map" — which pinned identical heads for map families with no slot
        # (mimo2). The mid-session splice independently verifies equal head
        # length and refuses a mismatched swap, so a badly-padded line set
        # degrades to "no swap". (formats.effort.head_carries_level: the one
        # answer, which the config's load check reads too.)
        # Both profiles since 2026-12-15: the restricted one swaps by the
        # stale-body splice (inference/batched_engine.py, HEAD SWAP ON THE
        # RESTRICTED PROFILE), refused once the model is loaded on a cache it
        # was not measured on (_settle_session_strategy).
        self._reasoning_head_swap = bool(_model_cfg.reasoning_head_swap and _in_head)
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
        # The swap's counters (REASONING_HEAD_HEALTH): heads installed whole,
        # heads spliced under a body, and turns that kept their head by reason.
        self._h_reasoning_installs = 0
        self._h_reasoning_splices = 0
        self._h_reasoning_replays = 0
        self._h_reasoning_head_reads = 0
        # Level heads this model READS (no band holds them: _reads_level_heads),
        # built once a (persona, line), and the effort each line was built at.
        self._read_heads: Dict[tuple, Any] = {}
        self._read_points: Dict[str, int] = {}
        self._h_reasoning_kept: Dict[HeadKept, int] = {why: 0 for why in HeadKept}
        self._h_refresh_deferred = 0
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
        self._refresh_interval = config.model.context_refresh_interval
        # Time-based backstop for the refresh loop. The request-count + idle gate alone
        # can starve under CONTINUOUS load: a long mission never goes idle, so the
        # opportunistic refresh waited ~665 requests / 1h40m for a gap and a run soured
        # in the meantime. This wall-clock cap fires the refresh even while busy (the
        # graceful drain just lets the in-flight generation finish — real work, not
        # overhead). Default 30 min.
        self._refresh_seconds = config.model.context_refresh_seconds
        # Drain window for refreshing under load (0 = legacy defer-while-busy,
        # which starves forever under continuous multi-mission load). When set,
        # the admission gate below closes, in-flight work gets drain_s to
        # finish, stragglers are force-cleared (sessions expire via their
        # normal listener path; streams retire retriable), then the context
        # rebuilds. See core/config.ModelConfig.context_refresh_drain_s.
        self._refresh_drain_s = float(config.model.context_refresh_drain_s)
        # Admission gate — cleared while a drain-refresh is in progress so
        # acquire_instance() waiters queue instead of keeping the pool busy.
        self._refresh_admission_gate: asyncio.Event = asyncio.Event()
        self._refresh_admission_gate.set()
        # Set by SessionManager at construction (soft DI): force-expires all
        # live sessions through the normal expiry path at the drain deadline.
        self._session_expirer = None
        # Set by SessionManager at construction, like the expirer: its
        # turn-history counters, merged into health (get_health_status).
        self._session_counters = None
        # Post-force-clear settle window (tests shrink it).
        self._refresh_settle_s = 30.0
        # How often the drain and the settle re-check the pool, and the
        # proactive loop's tick and its back-off after a failed attempt
        # (tests shrink them).
        self._refresh_poll_s = 1.0
        self._refresh_tick_s = 15.0
        self._refresh_backoff_s = 60.0
        # What a request held at the admission gate allows a refresh past its
        # drain window: the rebuild and a margin (tests shrink it).
        self._refresh_rebuild_margin_s = 120.0
        self._last_refresh_monotonic: Optional[float] = None
        # Quiet period before a proactive refresh (0 = none). See
        # core/config.ModelConfig.context_refresh_quiet_s. The last request's
        # arrival and the last time the refresh loop saw the pool busy are
        # what "quiet" is measured from.
        self._refresh_quiet_s = float(config.model.context_refresh_quiet_s)
        self._last_request_monotonic: Optional[float] = None
        self._last_busy_monotonic: Optional[float] = None
        # Readiness gate — blocks acquire_instance() until initialize() completes
        self._ready_event: asyncio.Event = asyncio.Event()
        # How long a request waits for it (the budget pool mode's
        # resources.scale_wait_timeout defaulted to, before that key went).
        self._ready_timeout_s: float = _READY_TIMEOUT_S
        # One context rebuild at a time: a recovery refresh and the proactive
        # loop must not rebuild the shared context under each other.
        self._rebuild_lock: asyncio.Lock = asyncio.Lock()
        # Generation accounting: _active_generations counts GPU work
        # units (generate/eval/load_state/save_state spans inside
        # generation_guard). A refresh drain waits on THIS, so a pinned
        # but idle session never blocks a refresh. _checked_out counts
        # checkouts only (health/logging) — a session holds a
        # checkout for its whole life, which must not look like GPU work.
        self._active_generations: int = 0
        # Consecutive reaper sweeps that found more stream guards than engine
        # streams (the counter-drift warning needs two).
        self._drift_sweeps: int = 0
        # The guards held around an engine stream (generate_async /
        # generate_stream_async: generation_guard(stream=True)), one per
        # stream. The seat reaper compares THIS with the engine's live streams
        # (counter drift): _active_generations is no measure of streams, since
        # a session turn holds its own guard around its stream's, a batched
        # vision request holds one around its install and its stream's, and
        # a seat's control op holds one and no stream.
        self._stream_guards: int = 0
        self._checked_out: int = 0
        self._drain_event: asyncio.Event = asyncio.Event()
        self._drain_event.set()  # Initially "drained" (no generations)
        self.config = config
        log.info(f"🔧 Initializing {self.backend_name} backend")

    # ── Full-replay session KV: base, invariant, restore ───────────────
    #
    # A replay session's KV is trustworthy iff it holds EXACTLY the persona
    # static followed by the session's token history. That one check is the
    # authority for "may this turn append?" — it catches every way the live KV
    # has been seen to drift from token_history (a degenerate span left
    # resident, an abandoned turn's ghost span, a replay that failed after the
    # restore, a snapshot seeded into history but never prefilled), none of
    # which could all be tracked by remembering to set a flag.

    def _session_head(self, instance: Any) -> Any:
        """The head the seat's session runs on: the head of the line it
        tracks (_current_reasoning_line; after a head swap, the level's:
        pinned, or one this model reads, _level_head), the seat's OWN persona
        head for the default line or for a line no head is pinned for any
        more (a re-pin that failed after a rebuild). None when there is
        none."""
        persona = self._engine._persona_heads.get(
            getattr(instance, "persona", "default")
        )
        line = self._current_reasoning_line(instance)
        if line == self._reasoning_default_line:
            return persona
        head = self.head_of_line(instance, line)
        return head if head is not None else persona

    def session_base_len(self, instance: Any) -> int:
        """KV length of the head the seat's session runs on (_session_head;
        its persona head unless a reasoning head was swapped in), 0 if none is
        pinned."""
        head = self._session_head(instance)
        return int(head.n_tokens) if head is not None else 0

    def session_kv_prefix(self, instance: Any, target: List[int]) -> Optional[int]:
        """How much of ``target`` the seat already holds past its head: the k
        for which the seat holds exactly [its head] + target[:k], so a turn
        appends target[k:] (a seat put back to its turn boundary by
        SeqSlot.rollback_to holds a prefix of the next turn's history + turn).
        Its head is the one its session runs on (_session_head: a level's head
        after a swap, 2026-12-15), and the seat's first tokens must be that
        head's. None when it holds anything else (shorter than its head,
        another head, ids that do not cover its positions, or tokens that are
        not a prefix of ``target``): the session restores the head
        (restore_session_static) and prefills from 0. Reads the seat's
        bookkeeping only."""
        ids = getattr(instance, "input_ids", None)
        if ids is None:
            return None
        head = self._session_head(instance)
        base = int(head.n_tokens) if head is not None else 0
        n = int(getattr(instance, "n_tokens", 0) or 0)
        k = n - base
        if k < 0 or k > len(target):
            return None
        if head is not None and list(ids[:base]) != list(head.tokens):
            return None
        if list(ids[base:n]) != list(target[:k]):
            return None
        return k

    def restore_session_static(self, instance: Any) -> None:
        """Put the seat back on the head its session runs on (_session_head):
        its OWN persona head (a user_sim seat restored to the default
        persona's static would get the wrong SOUL on turn 0 and on every
        replay after a dirty turn), or the reasoning level's head a head swap
        put under it (2026-12-15). The replay that follows rebuilds the
        session's body under that head: the EXACT route, more exact than the
        stale-body splice it may follow (inference/batched_engine.py, HEAD
        SWAP ON THE RESTRICTED PROFILE).

        FULL REPLAY ON A SEAT (hybrid batched; a resident batched session
        never restores): clear the seq and re-fork the head -- whole-seq ops,
        on the decode thread. Rewinding only the cursor started the replay at
        0 over the last turn's cells (seq 0 ended at 1,926: the engine's
        agreement check failed it)."""
        persona = getattr(instance, "persona", "default") or "default"
        head = self._session_head(instance)
        if head is not None and getattr(head, "line", None) is not None:
            from inference.batched_engine import head_op_timeout

            self._engine.control(
                lambda: self._engine.prepare_seat(instance, persona, head=head)
            ).result(timeout=head_op_timeout(head))
            return
        line = self._current_reasoning_line(instance)
        if line != self._reasoning_default_line:
            log.warning(
                "🧠 seat seq %s: no head is pinned for its level's line %r any "
                "more — restored on its persona head",
                getattr(instance, "seq", "?"),
                line,
            )
        self._engine.control(
            lambda: self._engine.prepare_seat(instance, persona)
        ).result(timeout=30)

    def _moe_tiers(self) -> Any:
        """Where the config's streamed experts live (inference/moe_tiers.TierPlan); None when it states no tier. Raises
        TiersRefused, by name, for tiers this model cannot have."""
        from inference.moe_tiers import plan

        return plan(self.config.model)

    def _refuse_a_shape_that_cannot_load(self) -> None:
        """A streamed shape the loader refuses, said before the load (inference/moe_tiers.py has the conditions)."""
        if not self.config.model.moe_stream:
            return
        from core.resident_models import gpu_devices
        from inference.moe_tiers import refuse_a_shape_that_cannot_load

        refuse_a_shape_that_cannot_load(
            self.config.model, [str(d["name"]) for d in gpu_devices()]
        )

    def _refuse_tiers_this_bundle_cannot_make(self) -> None:
        """A config with expert tiers, on a bundle whose loader does not read their switches: refused before the load. It
        would load another shape without a word."""
        env = tier_environment(self._moe_tiers())
        if not env:
            return
        from inference.llama_compat import ouro_module, switch_known
        from inference.moe_tiers import refuse_a_bundle_that_cannot

        lib = bundle_lib_dir()
        refuse_a_bundle_that_cannot(
            self.config.model.name,
            env,
            lambda switch: switch_known(lib, switch),
            ouro_module().loaded(),
        )

    def _refuse_other_tiers(self, primary: Any) -> None:
        """What the loader made is what the config states (its counters); else the model is closed and the boot refused."""
        tiers = self._moe_tiers()
        if tiers is None:
            return
        from inference.moe_tiers import TiersRefused, refuse_other_tiers

        try:
            refuse_other_tiers(
                self.config.model.name, tiers, primary._model.moe_stream_counters()
            )
        except TiersRefused:
            primary.close()
            raise

    def _apply_bundle_env(self) -> None:
        """The bundle loader's environment (model.ouro_env, model.moe_stream_lean, the expert tiers, and on a split what the lean favours),
        which must be in place before the model loads."""
        env = bundle_environment(self.config.model, self._moe_tiers())
        if env:
            os.environ.update(env)
            log.info(
                "🌊 bundle environment: %s",
                " ".join(f"{k}={v}" for k, v in env.items()),
            )

    def _load_options(self) -> Tuple[dict, dict]:
        """(model options, context options) the primary loads with: the
        config's model section through inference/load_options.py, with the
        batched layout's n_seq_max (W working seats + persona heads +
        reasoning heads, inference/batched_engine.plan_seq_map), the decode
        threads and the recurrent rollback ring (_rs_ring)."""
        m = self.config.model
        self._log_rope_settings()
        return model_options(m), context_options(
            m,
            n_seq_max=self._batched_seq_map().n_seq_max,
            n_threads=self.config.resources.cpu_threads,
            n_rs_seq=self._rs_ring(),
            n_outputs=self._outputs_a_decode(),
        )

    def _outputs_a_decode(self) -> int:
        """The most rows one decode of this backend asks logits of (llama.cpp
        n_outputs_max; more aborts the process). Every working seat is one
        stream, which either writes (its last token, and with a drafter up to
        speculative_n_max drafts to verify, a row each) or reads its prompt (the
        last token's row); heads, images and spliced bodies ask for at most one.
        Not under n_seq_max, for which llama.cpp keeps room at every decode. Left
        at 0, the card with the output layer reserves logits for a whole
        micro-batch: 2.5 GB on MiMo at 4,096 tokens (2026-12-26).

        ONLY A STREAMED MODEL STATES IT: its expert slots are what the memory is
        won for. Every other model keeps llama.cpp's 0, because its config's
        memory was measured as it loads, and less of it can be worse: Inkling 2
        Mini boots on the rig because its parallel compute buffers do NOT fit
        (llama.cpp then drops pipeline parallelism); with the logits stated they
        fit, the cards filled, and the server aborted (2026-12-26, the parity
        gate). A streamed model never has pipeline parallelism."""
        m = self.config.model
        if not m.moe_stream:
            return 0
        drafts = int(m.speculative_n_max) if m.speculative_type is not None else 0
        return max(self._pool_size * (1 + drafts), self._batched_seq_map().n_seq_max)

    def _split_preflight(self) -> None:
        """A split config (model.moe_stream_split) loads only on a bundle that
        has the split and with every member present and matching
        (inference/split_link.py), checked here before the model loads. Any
        failure refuses the boot, by name: a split config never runs unsplit."""
        if self.config.model.split is None:
            return
        from inference.split_link import bundle_with_the_split, preflight

        answer = preflight(self.config, bundle_with_the_split(self.config.model))
        log.info("🔗 %s", answer.line())

    def _refuse_a_lean_this_bundle_cannot_serve(self) -> None:
        """A config that lets a request state its lean, or is served resident
        only, on a bundle that cannot: refused here, by name."""
        m = self.config.model
        if m.moe_stream_lean_max is None and m.moe_stream_lean is None:
            return
        from core.routing_lean import refuse_a_bundle_that_cannot
        from inference.llama_compat import ouro_module

        refuse_a_bundle_that_cannot(
            m.name, m.moe_stream_lean, m.moe_stream_lean_max, ouro_module().loaded()
        )

    def _make_routing_lean(self, primary: Any) -> Any:
        """The lean of the streamed model just loaded, following its context;
        None for a model that is not streamed."""
        m = self.config.model
        if not m.moe_stream:
            return None
        from core.routing_lean import CAPABILITY, RoutingLean, lean_word
        from inference.llama_compat import ouro_module

        lean = RoutingLean(
            m.name,
            primary._model,
            m.moe_stream_lean,
            m.moe_stream_lean_max,
            ouro_module().loaded().has(CAPABILITY),
        )
        lean.cells.attach(primary._ctx)
        log.info(
            "🎚️ routing lean: %s (0 is exact); a request may state %s",
            lean_word(lean.config),
            (
                f"its own, up to {lean_word(lean.maximum)}"
                if lean.maximum is not None
                else "no other (model.moe_stream_lean_max)"
            ),
        )
        return lean

    def _refuse_a_trunk_without_its_pack(self) -> None:
        """A trunk (llmvp.py --single-copy) holds no expert: they are in its
        pack only. A config that does not stream them from a pack is refused
        here, naming the field; the loader refuses a pack that is not this
        trunk's."""
        m = self.config.model
        lacks = [
            what
            for what, stated in (
                ("model.moe_stream: true", m.moe_stream),
                (
                    "model.ouro_env.LLAMA_MOE_STREAM_PACKED",
                    m.ouro_env.get("LLAMA_MOE_STREAM_PACKED"),
                ),
            )
            if not stated
        ]
        if lacks and (part := gguf_sizes.trunk_part(str(m.path))):
            raise ValueError(
                f"{m.name}: {part} is a trunk, its experts are in their pack "
                f"only, and the config lacks {' and '.join(lacks)}"
            )

    def _hold_attention_to_record(self) -> None:
        """A model whose attention nobody has shown to be right on this card
        over this window does not load (inference/attention_record.py; the
        operator, 2026-12-25): the record `llmvp.py --attention-gate` leaves
        in the bundle's directory must hold a pass for it. A gate loads it and
        is told."""
        from inference.llama_compat import ouro_module

        name = self._resident_name or self.config.file_stem
        hold_to_record(
            self.config.model,
            name or f"<the config of {self.config.model.name}>",
            ouro_module().loaded(),
            self.asker,
        )

    def _create_primary_instance(self) -> Any:
        """Create the primary Llama instance that owns the model weights."""
        from inference.llama_compat import llama_class

        self._refuse_a_trunk_without_its_pack()
        self._hold_attention_to_record()
        self._split_preflight()
        self._refuse_a_lean_this_bundle_cannot_serve()
        self._refuse_a_shape_that_cannot_load()
        self._refuse_tiers_this_bundle_cannot_make()
        Llama = llama_class()
        self._apply_bundle_env()

        # model.kv_rows: llama.cpp reads the switch from the environment when
        # it makes a context, so it is set here, before the first one.
        asked = self.config.model.kv_rows
        if not apply_kv_rows(asked):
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
        overrides = self.config.model.kv_overrides
        if overrides:
            log.info("🔧 GGUF metadata overridden: %s", dict(overrides))

        model_opts, context_opts = self._load_options()
        primary = Llama(
            str(self.config.model.path),
            model_opts,
            context_opts,
            seed=self.config.model.seed,
            verbose=self.config.model.verbose,
            kv_overrides=dict(overrides) if overrides else None,
        )
        self._refuse_other_tiers(primary)
        return primary

    def _rs_ring(self) -> int:
        """Recurrent-state snapshots a sequence the context is asked to keep
        (llama.cpp ``n_rs_seq``), or 0. Only the restricted profile with a DFlash
        drafter asks (before the model is loaded: on a windowed model without
        recurrent state llama.cpp grants none and none is needed, see where the
        engine is set up). A verify step writes a stream's last token and up to
        ``speculative_n_max`` drafts in one batch, and the rows past the last
        accepted one are cut again; recurrent state accepts that cut only
        inside its ring, and only for rows of the last decode
        (dev/rs_rollback_probe.py [removed 2026-12-13, last in 758bf24f]). One more than n_max, so that the whole
        block can go back when the step's decode has to be undone."""
        m = self.config.model
        if not self.config.restricted_profile:
            return 0
        if m.speculative_type != "dflash":
            return 0
        return int(m.speculative_n_max) + 1

    def _log_rope_settings(self) -> None:
        """Say which RoPE/YaRN settings the config overrides.

        WHY THIS EXISTS. Laguna's GGUF declares
        ``rope.scaling.yarn_attn_factor = 1.4852`` while poolside's own guidance
        is 1.0 -- which value the model actually ran under was UNOBSERVABLE: the
        parameter was never set and nothing logged the resolved value. The same
        GGUF asks for a 128x YaRN stretch (8192 -> 1M) that we never use at our
        working contexts. The settings are config fields
        (inference/load_options.ROPE_FIELDS; unset, each loads with the
        binding's fixed default), and every load says which ones are set.
        """
        out = {
            field: getattr(self.config.model, field)
            for field in ROPE_FIELDS
            if getattr(self.config.model, field) is not None
        }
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

    # ------------------------------------------------------------------
    # Vision (mtmd): the projector copies; images install on a seat
    # ------------------------------------------------------------------

    def _check_projector_device(self) -> None:
        """Refuse, at load and not at the first vision request, a
        vision_projector_device this bundle would not honour: a shim that
        predates mtmd's device option, or a name that is not a GPU here. The
        governor charges the projector to that device
        (resident_models.projector_device)."""
        m = self.config.model
        if not (m.mmproj_path and m.vision_projector_gpu and m.vision_projector_device):
            return
        from inference.llama_compat import mtmd_class, ouro_module
        from inference.vision_batched import VisionInstallError, projector_device_option

        try:
            opt = projector_device_option(m.vision_projector_device, True)
        except VisionInstallError as exc:
            raise RuntimeError(f"{m.name}: {exc}") from exc
        try:
            mtmd_class().check_options(opt)
        except ValueError as exc:
            gpus = ouro_module().loaded().gpu_devices()
            have = ", ".join(d["name"] for d in gpus) or "none seen"
            raise RuntimeError(
                f"{m.name}: vision_projector_device {m.vision_projector_device!r} "
                f"is not a GPU on this host ({have}): {exc}"
            ) from exc
        log.info(
            "👁  projector device: %s%s",
            m.vision_projector_device,
            "" if opt else " (mtmd's default; this bundle cannot place it elsewhere)",
        )

    async def vision_encoders(self) -> Any:
        """The model's ONE pool of projector copies (MtmdEncoderPool,
        model.vision_encoders), made and loaded at its first use and kept
        until shutdown: a batched vision request leases a copy from it for
        its tokenize + encode + install. A copy binds the model
        (mtmd_init_from_file), not a llama context."""
        from inference.vision_batched import MtmdEncoderPool

        mcfg = self.config.model
        if not mcfg.mmproj_path:
            raise RuntimeError(
                "vision is not configured: set model.mmproj_path for " f"{mcfg.name!r}"
            )
        if self._shut_down.is_set():
            # A request that reached the backend as it went: never a fresh pool
            # on a model being freed.
            raise self.no_engine_error("vision encoders")
        if self._vision_encoder_pool is None:
            self._vision_encoder_pool = MtmdEncoderPool(
                mmproj_path=str(mcfg.mmproj_path),
                size=mcfg.vision_encoders,
                refuse=lambda: self.no_engine_error("vision encoders"),
                projector_device=mcfg.vision_projector_device,
                use_gpu=bool(mcfg.vision_projector_gpu),
                image_max_tokens=mcfg.vision_image_max_tokens,
            )
        pool = self._vision_encoder_pool
        await pool.ensure(self._primary_instance._model)
        return pool

    # ------------------------------------------------------------------
    # The batched engine: its seq map, heads and seats
    # ------------------------------------------------------------------

    def _batched_seq_map(self) -> Any:
        """The single batched context's seq layout (memoized — n_seq_max is
        baked into the context at creation)."""
        if self._batched_map is None:
            from inference.batched_engine import plan_seq_map

            persona_names = sorted(self.config.personas)
            # The restricted profile: no snapshot or flow band. Their features
            # are resident-only (forced off for this profile) and every
            # reserved seq costs a whole recurrent state (50-80 MB on the GDN
            # qwens) in the context. The reasoning band only with the head
            # swap, which the config refuses where the level does not live in
            # the head, and with it the stale-body splice's scratch (2026-12-15;
            # their cost is logged at warmup, _log_reasoning_band). No scratch
            # where the cache takes no splice (_copies_whole_sequences_only).
            restricted = self.config.restricted_profile
            reserve = self._swa_reserve_ids(persona_names) if restricted else 0
            levels = self._reasoning_band_levels()
            self._batched_map = plan_seq_map(
                self._pool_size,
                persona_names,
                levels,
                snapshots=0 if restricted else self._snapshot_max,
                # The stateless flow cache (2026-07-30): band sized by
                # flow_kv_cache_max iff the flag is on. The context is unified,
                # so the band divides nothing.
                flow_slots=(
                    self._flow_hot_set
                    if self.config.model.flow_kv_cache and not restricted
                    else 0
                ),
                swa_reserve=reserve,
                spares=self._turn_spares(),
                splice_scratch=restricted
                and bool(levels)
                and not self._copies_whole_sequences_only(),
            )
        return self._batched_map

    def _reasoning_band_levels(self) -> list:
        """The lines whose heads are PINNED on the reasoning band: the effort
        points' (other than the default's) where the head swap is on. None on
        a cache that keeps a stream per sequence (_PER_SEQ_WINDOW_STREAM_ARCHS):
        a pinned head there is one more set of that architecture's caches
        (380 MiB of them a stream on DeepSeek-V4.1-Flash at 114,688, more with
        the compute it adds), and its family's levels are a native range that
        no band could hold. With no band there is no splice scratch either.
        Such a model's level heads are read when a request asks for one
        (_batched_stream)."""
        if not self._reasoning_head_swap or self._per_seq_window_streams():
            return []
        return self._reasoning_pin_levels

    def _level_head_tokens(self, at: int, persona: str) -> List[int]:
        """The static head as ``persona`` renders it at effort ``at``: what a
        seat reads when no head is pinned for that level."""
        from preprocessing.builder import build_static_tokens

        return list(build_static_tokens(self.config, effort=at, persona=persona))

    def _restricted_reasoning_clause(self) -> str:
        """How a reasoning level reaches a request on the restricted profile,
        for its boot line."""
        if not self._reasoning_head_swap:
            return "no reasoning band"
        if self._copies_whole_sequences_only():
            return (
                "reasoning band: a level's head installed whole for a stateless "
                "request and at a session's first turn; a session keeps the head "
                "it started on (this cache copies whole sequences only)"
            )
        if not self._reads_level_heads():
            return (
                "reasoning band: a level's head installed whole, swapped under "
                "a session's body by the stale-body splice"
            )
        return (
            "no reasoning band: a level's head is read, with a stateless "
            "request's prompt or by a session at its first turn, and "
            + (
                "goes under a session's body by the tail copy"
                if self._seq_cp_tail()
                else "a session keeps the head it started on (this bundle has "
                "no tail copy)"
            )
        )

    def _reads_level_heads(self) -> bool:
        """Whether this model's level heads are READ where another's are
        pinned: the head swap on a cache that keeps a stream per sequence,
        which has no reasoning band (_reasoning_band_levels;
        inference/batched_engine.py, HEAD READ AND THE TAIL COPY)."""
        return bool(self._reasoning_head_swap and self._per_seq_window_streams())

    def _level_head(self, persona: str, point: Any) -> Any:
        """The head ``persona`` renders at ``point``, NOT pinned: its tokens,
        which a sequence reads (PersonaHead.pinned False). Built once a
        (persona, line) and kept: a session's seat is compared against it
        (session_kv_prefix) and restored on it (restore_session_static)."""
        from inference.batched_engine import PersonaHead

        key = (persona, point.line)
        head = self._read_heads.get(key)
        if head is None:
            head = PersonaHead(
                name=f"{persona}@effort{point.at}",
                seq=-1,
                tokens=self._level_head_tokens(point.at, persona),
                line=point.line,
            )
            self._read_heads[key] = head
            self._read_points[point.line] = int(point.at)
        return head

    def _seq_cp_tail(self) -> bool:
        """True when this process's bundle can copy a sequence's TAIL between
        two streams of a cache (the shim's OURO_CAP_SEQ_CP_TAIL: the tree
        implements llama_memory_seq_cp_tail_ok). It is what puts another head
        under a session's body on a cache that keeps a stream per sequence;
        without it such a session keeps the head it started on
        (HeadKept.NO_BAND)."""
        from inference.llama_compat import ouro_module

        return bool(ouro_module().loaded().has("seq_cp_tail"))

    def _turn_spares(self) -> bool:
        """Whether the context gets a spare sequence per seat for turn
        checkpoints (inference/batched_engine.py, TURN CHECKPOINTS): on the
        restricted profile, where no tail cut can take a seat back into a
        recurrent state or past a window, when the model drops an earlier
        turn's reasoning (core.config.drops_prior_reasoning: the session puts
        its seat back after every turn), and on the primary (the one backend
        that hosts sessions). The full profile cuts the tail instead and gets
        none. A cache that keeps a window stream per sequence
        (_PER_SEQ_WINDOW_STREAM_ARCHS) gets them too, since 2026-12-18: its
        spare takes the whole seat (CacheProfile.seq_streams), where the window
        copy of other windowed caches is an assertion in llama.cpp; measured
        on DeepSeek-V4.1-Flash-1214 by the session-history gate's state arm.
        Each spare there costs one more set of that architecture's caches, and
        the bundle must complete a sequence copy before the call returns
        (_seq_cp_applied): refused here otherwise, before the model loads. A
        recurrent model whose attention cache is windowed is refused once
        loaded (_refuse_spares_on_a_windowed_hybrid).

        A DFlash drafter serves beside the spares of a model with recurrent
        state (2026-12-15, lane d-draft, Inkling 2 Mini on the rig:
        inference/batched_engine.py, TURN CHECKPOINTS, "With a drafter"); on a
        windowed cache it is refused once loaded, unmeasured there. The
        session-history gate's state arm drafts on such a config and fails one
        whose drafted steps never cut rejected rows right after a copy
        (onboarding/session_history_gate.py, DRAFTED), so a config that sets a
        drafter on this profile is measured at onboarding."""
        wanted = bool(
            self.config.restricted_profile
            and self._is_primary
            and drops_prior_reasoning(self.config.model)
        )
        if wanted and self._per_seq_window_streams() and not self._seq_cp_applied():
            raise RuntimeError(
                f"{self.config.model.name}: turn checkpoints on a cache that keeps "
                f"a stream per sequence ({self._header_arch()}) need a bundle that "
                "completes a sequence copy before the call returns (capability "
                "seq_cp_applied), and this process's bundle does not. llama.cpp "
                "queues a copy between two streams for its next decode, the "
                "engine clears a checkpoint's source as soon as the copy returns, "
                "and this cache zeroes what is cleared at once, so a seat would "
                "be restored from zeros. Rebuild the bundle from a tree that has "
                "llama_memory_update (llmvp.py --build-bundle)"
            )
        return wanted

    def _seq_cp_applied(self) -> bool:
        """True when this process's bundle completes a sequence copy before
        ouro_memory_seq_cp returns (the shim's OURO_CAP_SEQ_CP_APPLIED: the
        tree has llama_memory_update). It matters on a cache that keeps a
        stream per sequence, the one place llama.cpp queues the buffers of a
        copy for its next decode (2026-12-18, DeepSeek-V4.1-Flash-1214: the
        session-history gate's state arm read a restored seat 35 logits off
        on a bundle without it)."""
        from inference.llama_compat import ouro_module

        return bool(ouro_module().loaded().has("seq_cp_applied"))

    def _refuse_a_head_swap_this_cache_cannot_take(self) -> None:
        """The head swap on the restricted profile (model.reasoning_head_swap)
        swaps a session's head by the stale-body splice, whose ranged copy is
        sound only where it was measured: recurrent state over a full-size
        attention cache (Qwen3.5-0.8B, Inkling 2 Mini with swa_full;
        dev/effort_line/HYBRID_CHECK.md §3). A restricted cache without
        recurrent state (a sliding-window model on windowed caches), or a
        windowed attention cache under recurrent state (a partial copy of a
        window has not been run), is refused once the model is loaded, when
        both are known. (2026-12-15)

        A cache that keeps a stream per sequence (_PER_SEQ_WINDOW_STREAM_ARCHS,
        DeepSeek-V4) is not refused: it has no reasoning band and no scratch
        (_reasoning_band_levels). A level's head is READ there
        (_reads_level_heads): by a stateless request with its prompt
        (_batched_stream), by a session at its first turn, and under a
        session's body by the cache's tail copy, the seat's spare as the
        scratch (BatchedEngine._splice_stale_body, which asks the tree whether
        the copy can run and replays otherwise). On a bundle without the tail
        copy a session keeps the head it started on (HeadKept.NO_BAND).
        2026-12-18, 2026-12-19.

        Nor is a cache that copies whole sequences only
        (_copies_whole_sequences_only, Kimi K3.1): it has the band, whose heads
        go on whole, and nothing is ever spliced on it (2026-12-29)."""
        if (
            not self._reasoning_head_swap
            or self._per_seq_window_streams()
            or self._copies_whole_sequences_only()
        ):
            return
        if not self._is_hybrid:
            why = (
                "this model has no recurrent state (a sliding-window model on "
                "windowed caches)"
            )
        elif self._swa_window > 0:
            why = (
                f"its attention cache is windowed (window {self._swa_window}, "
                "swa_full false), where the splice's ranged copy has not been run"
            )
        else:
            return
        raise RuntimeError(
            f"{self.config.model.name}: model.reasoning_head_swap on the restricted "
            f"profile ({self.config.cache_strategy}) swaps a session's head by the "
            "stale-body splice, measured only on recurrent state over a full-size "
            f"attention cache, and {why}. Remove the key, or set swa_full: true on "
            "a hybrid"
        )

    def _refuse_spares_on_a_windowed_hybrid(self) -> None:
        """A model with recurrent state whose attention cache is windowed
        (swa_full false) cannot take a turn checkpoint: its spare must copy the
        whole sequence (a partial copy leaves recurrent state wrong), and a
        whole copy holds every window cell the seat has, which then cannot be
        given away while the turn runs (the window cache runs out: see
        BatchedEngine._spare_from). Refused once the model is loaded, when
        both are known. So is a DFlash drafter beside the spares of a model
        WITHOUT recurrent state (a windowed cache): the pairing was measured on
        recurrent state only (_turn_spares)."""
        if not self._batched_seq_map().spare_seqs:
            return
        if self._is_hybrid and self._swa_window > 0:
            raise RuntimeError(
                f"{self.config.model.name}: turn checkpoints cannot serve a model "
                f"with recurrent state on a windowed attention cache (window "
                f"{self._swa_window}, swa_full false): the spare would hold every "
                "window cell of its seat for the whole turn. Set swa_full: true"
            )
        if not self._is_hybrid and self.config.model.speculative_type == "dflash":
            # Validated on recurrent state only (_turn_spares). Here the spare
            # holds a partial copy, the window the boundary attends to, and a
            # rejected draft row is cut against the window, not a ring.
            raise RuntimeError(
                f"{self.config.model.name}: turn checkpoints and a DFlash drafter "
                "(speculative_type: dflash) are validated only on a model with "
                "recurrent state (Inkling 2 Mini, 2026-12-15). On this windowed "
                f"cache (window {self._swa_window}) a seat's spare holds a partial "
                "copy of the window and each rejected draft row is cut against "
                "the window, which has not been run beside a drafter. Remove "
                "speculative_type from this config; serving the pair on a "
                "windowed cache takes this refusal lifted and the "
                "session-history gate's state arm (its drafted part) run there"
            )

    def _header_n_swa(self) -> int:
        """The sliding window from the GGUF header (0 = none), readable before any
        context exists -- the seq map is planned before the model loads."""
        try:
            return int(
                gguf_sizes.header(str(self.config.model.path))["sliding_window"] or 0
            )
        except Exception:  # noqa: BLE001 — no header, no window
            return 0

    # Architectures whose cache keeps a window STREAM PER SEQUENCE even under
    # kv_unified: llama.cpp's llama-kv-cache-dsv4.cpp ("Keep DSV4 KV/state streams
    # per sequence even when public KV mode is unified", unified_raw = false). No
    # cell is shared between seqs, so the window-reserve ids below hold nothing --
    # and each one costs a full set of that architecture's caches. Measured
    # 2026-12-04 on DeepSeek-V4.1 (window 128, a ~4,900-token persona -> ~38
    # reserve ids): ~5.5 GB a card more than llama.cpp's own tool at 64k.
    # These are GGUF general.architecture names, the two llama.cpp builds the
    # dsv4 cache for (llama-model.cpp's is_dsv4), not format families: the
    # deepseek4 FORMAT was retired on 2026-12-14, and a deepseek4 GGUF still
    # gets this cache from llama.cpp.
    _PER_SEQ_WINDOW_STREAM_ARCHS = frozenset({"deepseek4", "deepseek41"})

    def _header_arch(self) -> str:
        """general.architecture from the GGUF header ('' when unreadable)."""
        try:
            arch = gguf_sizes.header(str(self.config.model.path))["architecture"]
            return str(arch) if arch is not None else ""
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

    # Architectures whose memory copies WHOLE sequences only: llama.cpp's
    # llama_memory_hybrid_idx, the plain hybrid plus an indexer cache of pooled
    # keys, asserts on any ranged seq_cp ("a shared cell holds a single pool
    # grouping"). llama.cpp reports it as the plain hybrid (recurrent state, no
    # window), so nothing but the architecture tells them apart: on 2026-12-29
    # Kimi K3.1 Pro's first boot with the head swap passed every check and the
    # first session to change level aborted the server
    # (llama-memory-hybrid-idx.cpp, "partial seq_cp is not supported"). The set
    # is every architecture the tree builds that memory for (src/llama-model.cpp,
    # create_memory: glm5-next by its own case, qwen4exp and kimi-k31 where an
    # indexer cache is needed), not the one that was caught.
    _WHOLE_SEQ_COPY_ARCHS = frozenset({"kimi-k31", "glm5-next", "qwen4exp"})

    def _copies_whole_sequences_only(self) -> bool:
        """THE decision that this cache cannot splice (_WHOLE_SEQ_COPY_ARCHS):
        no head goes under a session's body, so no splice scratch is planned
        and a session keeps the head its first turn installed
        (HeadKept.NO_SPLICE). The pinned band stays: its heads go on whole.
        A tail copy for this memory class in the tree would lift it, as
        DeepSeek-V4's did for its cache (llama_memory_seq_cp_tail_ok, which
        answers false here today)."""
        cached = getattr(self, "_copies_whole_sequences_only_cached", None)
        if cached is None:
            cached = self._header_arch() in self._WHOLE_SEQ_COPY_ARCHS
            self._copies_whole_sequences_only_cached = cached
        return cached

    def _swa_reserve_ids(self, persona_names: list) -> int:
        """Window-reserve ids (SeqMap.swa_reserve) for a windowed sliding-window
        model on the restricted profile; 0 otherwise. Sized from the pinned
        heads' lengths, checked again when they are pinned."""
        if self.config.model.swa_full:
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
        if self.config.model.mmproj_path:
            # BATCHED VISION (every model with a projector, since 2026-12-21;
            # model.vision_batched until then): a synthetic persona with an
            # EMPTY head.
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
                _pin_on_band(ctx, SEQ_WORKING, head_seq)
            if tokens is not raw:
                from preprocessing.static_tokens import manager as static_manager

                # Requests are built on the head as pinned.
                static_manager.set_expanded(persona, self.config, tokens)
            heads[persona] = PersonaHead(
                name=persona, seq=head_seq, tokens=tokens, cell_debt=debt
            )
            if tokens:
                # Seed the cold-prefill rate (health's expectedEvalSeconds) from
                # this genuine cache-free eval. Without it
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
            window = self._swa_window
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
                # The default head's length (session_manager reads it).
                self._resident_static_len = len(tokens)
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
            refusal = self._reasoning_graft_refusal()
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
                        _pin_on_band(ctx, SEQ_WORKING, seq)
                    reasoning_heads[line] = PersonaHead(
                        name=f"effort@{at}",
                        seq=seq,
                        tokens=toks,
                        cell_debt=debt,
                        line=line,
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
        if self._head_encoder is None:
            from inference.vision_batched import MtmdEncoder

            mcfg = self.config.model
            self._head_encoder = MtmdEncoder(
                str(mcfg.mmproj_path),
                projector_device=mcfg.vision_projector_device,
                use_gpu=bool(mcfg.vision_projector_gpu),
                image_max_tokens=self.config.knowledge.image_max_tokens,
            )
        return self._head_encoder

    def _make_token_records(self, primary: Any) -> Any:
        """The store of this model's token records (inference/token_record.py),
        or None when the config keeps none (generation.token_record). Which
        tokens are recorded at every position is the format's
        (FormatRenderer.always_recorded), their ids this vocabulary's."""
        if not self.config.generation.token_record:
            return None
        from formats.registry import get_renderer
        from inference.token_record import (
            DIRECTORY,
            TOP_K,
            TokenRecordStore,
            resolve_always,
        )

        m = self.config.model
        vocab = primary._model
        always = resolve_always(
            get_renderer(m.family).always_recorded(),
            lambda text: vocab.tokenize(
                text.encode(), add_special=False, parse_special=True
            ),
        )
        store = TokenRecordStore(
            Path(self.config.logging.directory) / DIRECTORY,
            always=always,
            piece_of=lambda token: vocab.detokenize([token], special=True),
            model={
                "name": m.name,
                "family": m.family,
                "path": str(m.path),
                "bundle": m.ouro_bundle,
                "moe_stream_lean": m.moe_stream_lean,
                "moe_stream_split": m.moe_stream_split,
            },
        )
        got = store.stats()
        log.info(
            "📼 token records ON: the top %d of every token written, %d bytes a "
            "token, to %s (%d files, %.1f MB there; nothing deletes them); "
            "always recorded: %s",
            TOP_K,
            store.dtype.itemsize,
            store.directory,
            got["files"],
            got["bytes"] / 1e6,
            ", ".join(
                f"{a.name} {a.text!r} = "
                + "+".join(map(str, a.ids))
                + (f" ({a.why})" if a.why else "")
                for a in always
            ),
        )
        return store

    def _make_drafter(self, primary: Any) -> Any:
        """The DFlash drafter, or None (plain decoding). A drafter that fails
        to load never takes the server down with it: the engine serves plain."""
        mcfg = self.config.model
        if mcfg.speculative_type != "dflash":
            return None
        try:
            from inference.speculative_dflash import DFlashDrafter

            return DFlashDrafter(
                primary,
                str(mcfg.speculative_draft_model),
                n_max=mcfg.speculative_n_max,
                cache_type=mcfg.speculative_draft_cache_type,
                kv_overrides=mcfg.speculative_draft_kv_overrides,
            )
        except Exception:  # noqa: BLE001
            log.exception(
                "🚫 DFlash drafter failed to load — serving WITHOUT speculation"
            )
            return None

    def drafter_rows(self) -> Optional[int]:
        """The most rows one draft batch has held since the drafter's context
        was made (DFlashDrafter.rows_drafted), or None when no drafter will
        draft again: none was made, or it was switched off. Under tensor split
        a selector drafter's gather scratch has grown to that many rows; the
        memory governor holds free what it has still to grow
        (core/resident_models.py _owed_gather)."""
        spec = self._spec
        if spec is None or not spec.enabled:
            return None
        return int(spec.rows_drafted)

    def _rebuild_batched_context(self) -> None:
        """Drop + rebuild the shared llama_context (a refresh, or a latch heal:
        a fresh Metal backend clears the sticky error latch), then re-pin
        every head; the engine's repin marks every session's seat, whose next
        turn replays (BatchedEngine.lose_cells). Runs ON the decode thread
        (via the engine's rebuild hook) or with the engine paused (refresh) —
        never while a step is in flight."""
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
        # the compat Llama drops and rebuilds its context + batch from the same options
        primary.rebuild_context()
        if self._routing_lean is not None:
            # a new context holds nothing, and its heads are the config's lean's
            self._routing_lean.cells.attach(primary._ctx)
            self._routing_lean.use(self._routing_lean.config)
        if _memwatch is not None:
            _memwatch.mark("allocated")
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
            # Every seat's cells and every flow pin die with the context: the
            # engine marks the sessions' seats to replay and drops the flows
            # (the next use BUILDs fresh instead of forking dead cells).
            cleared = self._engine.repin(heads, reasoning_heads)
            if cleared:
                log.info("🔁 batched rebuild cleared %d flow pin(s)", cleared)
        self._demote_batched_snapshots()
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
                model.n_vocab,
                lambda t: model.token_to_piece(t).decode("utf-8", "replace"),
            )
        except Exception:  # noqa: BLE001 — the strict guard is the safe default
            log.exception("markup token scan failed — strict repetition guard")
            ids = (frozenset(), frozenset())
        self._table_ids = (model, ids)
        return ids

    def _repetition_guard(self) -> Optional[RepetitionGuard]:
        """A fresh degenerate-repetition guard for one generation, from
        config.generation; None when the config turns it off. The engine's
        streams and the private generation loop both build theirs here."""
        gen_cfg = self.config.generation
        if not gen_cfg.repetition_guard_enabled:
            return None
        markup, space = self._table_token_ids()
        return RepetitionGuard.from_generation(
            gen_cfg, markup_tokens=markup, space_tokens=space
        )

    def _cache_profile(self, primary: Any) -> CacheProfile:
        """What the engine may do to the cache (CacheProfile), from the config's
        strategy (cache_strategy: the full or the restricted profile) and what the
        loaded model said (_is_hybrid, _swa_window), with the rollback ring the
        context granted."""
        ring = 0
        asked = self._rs_ring()
        if asked and not self._is_hybrid:
            # The restricted profile without recurrent state (a sliding-window
            # model on windowed caches): rejected draft rows are plain
            # attention cells, cut inside the window and checked there
            # (BatchedEngine._rewind_seq).
            log.info(
                "🪟 drafter on windowed caches: no recurrent state, so no rollback "
                "ring -- each cut of rejected rows is checked against the window "
                "(%d) the sequence still holds",
                self._swa_window,
            )
        elif asked:
            # The ring the context actually has: llama.cpp clamps it to 0 on an
            # architecture whose recurrent state cannot be rolled back (and an
            # unaskable ring reads as none).
            ring = primary._ctx.int("n_rs_seq")
            if ring >= asked:
                log.info(
                    "🪢 recurrent rollback ring: %d snapshots a sequence "
                    "(n_rs_seq), for the drafter's rejected rows",
                    ring,
                )
            else:
                log.warning(
                    "🪢 recurrent rollback ring: asked for %d, the context has %d "
                    "-- this architecture's recurrent state cannot be rolled "
                    "back, so the drafter will not draft",
                    asked,
                    ring,
                )
        return CacheProfile(
            restricted=self.config.restricted_profile,
            recurrent=bool(self._is_hybrid),
            swa_window=self._swa_window,
            full_window=self._full_window,
            rs_ring=ring,
            seq_streams=self._per_seq_window_streams(),
        )

    def served_name(self) -> str:
        """The name this backend's engine serves under
        (EngineOptions.model_name): inference.capacity.PRIMARY for the
        primary, the registry name for a hot secondary. A backend that is
        neither has no name to publish its capacity under, and publishing it
        as the primary's is the bug this ended (2026-12-21): refused."""
        from inference.capacity import PRIMARY

        if self._is_primary:
            return PRIMARY
        if not self._resident_name:
            raise RuntimeError(
                f"{self.config.model.name}: this backend is neither the primary "
                "nor a named secondary (resident_name): its engine has no name "
                "to serve under"
            )
        return self._resident_name

    def has_shut_down(self) -> bool:
        """Whether shutdown() has begun (it is never undone)."""
        return self._shut_down.is_set()

    def no_engine_error(self, not_up: str) -> BaseException:
        """What a request that reaches this backend with no engine to run on
        is refused with. After shutdown(), what the engine answered its own
        work with (batched_engine.shutdown_error): a hot secondary unloaded,
        MODEL_UNLOADED, or stopped with the server, MODEL_NOT_LOADED; the
        primary being swapped or stopped, RETRIABLE. Before initialize() has finished, ``not_up``, RETRIABLE: a
        retry may be served."""
        if self._shut_down.is_set():
            return shutdown_error(self.served_name())
        return RetryShortly(not_up)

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
        elif self.config.model.flow_kv_cache:
            log.warning(
                "⚠️ flow_kv_cache is ON but the batched seq map allocated NO "
                "flow slots — the stateless flow cache is inert this boot"
            )

        # Seats carry the per-STREAM ceiling (min of pool allocation and
        # trained range) — the pool may be far larger than any one stream
        # is allowed to grow (the swarm/model context split).
        _seat_ctx = self._stream_ctx_limit() or primary._n_ctx
        # Seat i is paired with spare i of the spare band (turn checkpoints).
        spares = list(seq_map.spare_seqs)
        self._engine_seats = [
            SeqSlot(
                seq=i,
                _n_ctx=min(int(primary._n_ctx), int(_seat_ctx)),
                spare_seq=spares[i] if spares else None,
            )
            for i in range(self._pool_size)
        ]
        if spares:
            self._log_turn_spares(primary, heads, seq_map.spare_seqs)
        if self.config.restricted_profile and seq_map.reasoning_seqs:
            self._log_reasoning_band(primary, heads, reasoning_heads, seq_map)

        gen_cfg = self.config.generation
        resources = self.config.resources
        scheme = self.config.model.speculative_scheme
        if scheme is not None and self._spec is not None:
            # Clamped to the drafter's own n_max (a DFlash block holds at most
            # block_size - 1 drafts), which may be below the config's.
            scheme = [min(int(k), int(self._spec.n_max)) for k in scheme]
        else:
            scheme = None
        self._token_records = self._make_token_records(primary)
        engine = BatchedEngine(
            primary,
            seq_map,
            n_batch=self.config.model.n_batch,
            prefill_chunk=resources.batched_prefill_chunk,
            persona_heads=heads,
            reasoning_heads=reasoning_heads,
            capture_dir=str(self.config.logging.directory),
            seats=self._engine_seats,
            rebuild_fn=self._rebuild_batched_context,
            profile=self._cache_profile(primary),
            drafter=self._spec,
            options=EngineOptions(
                family=self.config.model.family,
                count_shared_head_once=resources.count_shared_head_once,
                long_cycle_guard=gen_cfg.long_cycle_guard_enabled,
                model_name=self.served_name(),
                repetition_guard=self._repetition_guard,
                spec_max_streams=self.config.model.speculative_max_streams,
                draft_scheme=scheme,
                on_unservable=self._declare_unservable,
                split=self._split_watch,
                # Cells the engine cannot see: the snapshot band lives in the
                # backend's registry, and under kv_unified those pins are free
                # until their source seat is cleared -- then they are not.
                # Admission over-reported free cells by exactly this amount
                # before 2026-08-25. Per pin, so cells a seat shares with a pin
                # count once (2026-12-01).
                extra_occupancy=self._batched_band_occupancy,
                extra_occupancy_by_key=self._batched_band_by_key,
                token_records=self._token_records,
                lean=self._routing_lean,
            ),
        )
        if engine.options.count_shared_head_once:
            log.info(
                "🧮 pool accounting: a seat's fork of a pinned head is counted "
                "ONCE, with the head (resources.count_shared_head_once)"
            )
        if scheme is not None:
            log.info(
                "🚀 drafting by load: %s drafts a stream for 1 .. %d streams "
                "writing, plainly from %d",
                list(engine._spec_scheme),
                len(scheme),
                len(scheme) + 1,
            )
        engine.start()
        self._engine = engine

    def _log_turn_spares(
        self, primary: Any, heads: Dict[str, Any], band: range
    ) -> None:
        """The boot line of the spare band (_turn_spares): which ids, and what
        each costs. On a recurrent model that is one recurrent state a spare,
        MEASURED here on the default persona head's sequence (the recurrent
        part of a sequence's state is the same size at any length); on a
        windowed cache, one window of cells. Neither is in the memory
        governor's priced check or the KV preflight, which price no recurrent
        state at all; they are allocated with the context, so the governor's
        measured check of a later model sees them. Runs on the thread that
        owns the context (the warmup's)."""
        n = len(band)
        ids = f"seqs {band.start}-{band.stop - 1}"
        if self._per_seq_window_streams():
            log.info(
                "🧷 turn checkpoints: %d spare sequence(s) (%s), each a whole copy "
                "of its seat in a stream of its own (%s: one more set of this "
                "architecture's caches a spare, allocated with the context)",
                n,
                ids,
                self._header_arch(),
            )
            return
        if not self._is_hybrid:
            log.info(
                "🧷 turn checkpoints: %d spare sequence(s) (%s), one window of "
                "%d cells each in the windowed cache",
                n,
                ids,
                self._swa_window,
            )
            return
        try:
            size = LlamaCppBackend._recurrent_state_size(primary, heads)
        except Exception as exc:  # noqa: BLE001 — a log line, never a failed load
            log.warning(
                "🧷 turn checkpoints: %d spare sequence(s) (%s), one recurrent "
                "state each, size not measured (%s)",
                n,
                ids,
                exc,
            )
            return
        log.info(
            "🧷 turn checkpoints: %d spare sequence(s) (%s), one recurrent state "
            "each: %.1f MiB measured on the default head's sequence, %.1f MiB "
            "for the band",
            n,
            ids,
            size / 2**20,
            n * size / 2**20,
        )

    @staticmethod
    def _recurrent_state_size(primary: Any, heads: Dict[str, Any]) -> int:
        """One sequence's recurrent state in bytes, MEASURED on the default
        persona head's sequence (the recurrent part of a sequence's state is
        the same size at any length). Raises when it cannot be read. Runs on
        the thread that owns the context."""
        from ouro_llama import STATE_SEQ_PARTIAL

        head = heads.get("default")
        if head is None or not head.n_tokens or head.seq < 0:
            raise ValueError("no pinned default head to measure on")
        return int(primary._ctx.state_seq_size(head.seq, STATE_SEQ_PARTIAL))

    def _log_reasoning_band(
        self,
        primary: Any,
        heads: Dict[str, Any],
        reasoning_heads: Dict[str, Any],
        seq_map: Any,
    ) -> None:
        """The boot line of the restricted profile's reasoning band (2026-12-15,
        model.reasoning_head_swap): which ids, the heads pinned on them, and
        what the band costs. Every id of the band, and the splice scratch
        where the cache takes a splice (_copies_whole_sequences_only), is
        a sequence the context holds a recurrent state for (llama.cpp sizes
        the recurrent memory by n_seq_max), measured as the spare band's is
        (_recurrent_state_size); their attention cells are the heads' tokens
        (the scratch holds none between control ops). Neither the memory
        governor's priced check nor the KV preflight prices recurrent state;
        the context allocates it, so the governor's measured check of a later
        model sees it. A band whose heads did not pin (the pin failed:
        no swap this boot) is said so."""
        band = list(seq_map.reasoning_seqs.values())
        n_states, ids = len(band), f"seqs {min(band)}-{max(band)}"
        if seq_map.splice_scratch is not None:
            n_states += 1
            ids += f" and scratch {seq_map.splice_scratch}"
        pinned = (
            ", ".join(f"{h.name} {h.n_tokens} tok" for h in reasoning_heads.values())
            or "NONE pinned: no head swap this boot"
        )
        try:
            size = LlamaCppBackend._recurrent_state_size(primary, heads)
        except Exception as exc:  # noqa: BLE001 — a log line, never a failed load
            log.warning(
                "🧠 reasoning band (restricted profile): %d sequence(s) (%s), "
                "one recurrent state each, size not measured (%s); heads: %s",
                n_states,
                ids,
                exc,
                pinned,
            )
            return
        log.info(
            "🧠 reasoning band (restricted profile): %d sequence(s) (%s), one "
            "recurrent state each: %.1f MiB measured on the default head's "
            "sequence, %.1f MiB for the band; heads: %s",
            n_states,
            ids,
            size / 2**20,
            n_states * size / 2**20,
            pinned,
        )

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

    async def _drain_for_refresh(self, reason: str, *, polite: bool = False) -> bool:
        """Close admissions and drain the batched pool for a refresh.

        Phase 1 (finish period): new acquires queue on the admission gate;
        in-flight work gets ``_refresh_drain_s`` to finish naturally.
        Phase 2 (force-clear) — RECOVERY REASONS ONLY: remaining sessions
        are expired through the SessionManager's normal expiry path, then
        any still-live streams are retired with a retriable error.

        PROACTIVE refreshes are POLITE (operator, 2026-08-03; ``polite``,
        which only the proactive loop sets): a rot-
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
        new GPU work can start. The rebuild drops their cells: a session's
        seat is marked (SeqSlot.cells_lost, BatchedEngine.lose_cells) and the
        session's next turn re-forks its head and replays what the seat held
        (core/session_manager.py), as after a latch heal. Recovery drains keep
        the full both-zero predicate — force-clear genuinely empties the pool.

        Returns True when the pool is clear (caller refreshes); the gate is
        REOPENED BY THE CALLER's finally, not here.
        """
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
                        "🧼 polite drain clear with %d idle seat(s) held — the "
                        "rebuild drops their cells; a session replays its "
                        "context at its next turn",
                        self._checked_out,
                    )
                return True
            await asyncio.sleep(self._refresh_poll_s)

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
            await asyncio.sleep(self._refresh_poll_s)
        log.error(
            "⚠️ refresh drain failed to clear the pool (%d out, %d live)",
            self._checked_out,
            self._active_generations,
        )
        return False

    async def refresh_context(
        self, reason: str = "manual", *, polite: bool = False
    ) -> dict:
        """Drop + rebuild the shared ``llama_context`` in-process to clear the
        LLMVP-process-level output rot WITHOUT a process restart or reboot
        (_refresh_batched: the decode thread parked, heads re-pinned). Resets
        the refresh counter. ``polite`` (the proactive loop's refreshes)
        defers rather than force-clears live work (_drain_for_refresh).
        """
        if self._primary_instance is None:
            return {"refreshed": 0, "reason": reason, "status": "not_initialized"}
        if self._split_member_lost():
            # Parked for a restart: the context is sound and a new one could
            # not decode its heads without the member.
            return {"refreshed": 0, "reason": reason, "status": "split_member_lost"}
        started = time.perf_counter()
        # One rebuild at a time (_rebuild_lock): a recovery refresh and the
        # proactive loop must not rebuild the shared context under each other.
        async with self._rebuild_lock:
            return await self._refresh_batched(reason, started, polite=polite)

    async def _refresh_batched(
        self, reason: str, started: float, *, polite: bool = False
    ) -> dict:
        """refresh_context's batched branch; the caller holds _rebuild_lock."""
        # Batched refresh: park the decode thread at a step boundary,
        # rebuild the shared context + re-pin heads, resume. Only sound
        # with no live streams; idle checked-out seats are fine (gate
        # closed + generation_guard means they cannot start work, and a
        # session's seat is marked to replay at its next turn). When busy:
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
            drained = await self._drain_for_refresh(reason, polite=polite)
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

        refresh_context closes the admission gate + drains, so nothing sneaks in
        mid-rebuild either way.
        """
        self._last_refresh_monotonic = time.monotonic()
        while True:
            try:
                await asyncio.sleep(self._refresh_tick_s)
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
                    await self.refresh_context(reason=reason, polite=True)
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
                await asyncio.sleep(self._refresh_backoff_s)

    def _split_member_lost(self) -> bool:
        return self._split_watch is not None and self._split_watch.lost()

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
        if self._rebuild_lock.locked():
            # A refresh is rebuilding the context right now; its re-warm
            # is not counted below, so "idle" would be a lie. Re-check next
            # tick rather than queue a second rebuild behind it.
            return None
        if self._split_member_lost():
            return None  # parked until a restart (refresh_context)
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
        exactly that counter when the leak inflated it. Counter drift (more
        stream guards than live engine streams) is reported log-only: a
        GC-finalized guard still decrements later, so auto-correcting the
        counters here would double-count.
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

    async def _seat_reaper_sweep(self, strikes: Dict[int, int]) -> int:
        """One reaper pass (see _seat_reaper_loop). ``strikes`` carries the
        per-seat consecutive-miss count across sweeps. Returns the counter
        drift it found and logged (stream guards past the engine's live
        streams; 0 when they agree or the pass could not look)."""
        engine = self._engine
        if engine is None:
            return 0
        # FOURTH LIVE STATE (2026-10-10, the seq-6 incident): callers lease
        # a seat and THEN wait the admission gates in generation_guard, so
        # while a refresh drain holds the admission gate closed, a lease
        # can sit blocked for minutes with no StreamState, no _waiting
        # entry and no install -- the reaper read it as leaked, reclaimed
        # it 107 s into a refresh, and the blocked holder then decoded on a
        # seat already handed to someone else. No sweep runs while the gate
        # is closed, and strikes restart afterwards: a genuinely leaked
        # seat is only reclaimed once the gate is open again.
        if not self._refresh_admission_gate.is_set():
            strikes.clear()
            return 0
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
            # And the stream guards, read in the SAME control op: the counter
            # drift check holds them against these streams, and two readings
            # taken apart are not a comparison. Read after the control op
            # returned, the guard count already held a vision request that
            # had gone from its install to its generation in between, and the
            # sweep's timing locked onto the vision cycle (38 false warnings
            # in the first hour of a soak, 2026-12-14).
            seats = list(self._engine_seats)
            live, seen, guards = await asyncio.wrap_future(
                engine.control(
                    lambda: (
                        {
                            id(s.slot)
                            for s in engine._streams.values()
                            if s.phase is not StreamPhase.DONE
                        }
                        | {id(r.slot) for r in engine._waiting if r.slot is not None}
                        | {
                            id(r.slot) for r in engine._join_inbox if r.slot is not None
                        },
                        {id(seat): getattr(seat, "streams_seen", 0) for seat in seats},
                        self._stream_guards,
                    )
                )
            )
        except Exception:  # noqa: BLE001 — engine busy/parked, try next sweep
            return 0
        # The engine's own streams (admitted and queued), before the vision
        # installs join them: the counter-drift check below holds the stream
        # guards against these.
        streams = len(live)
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
        # COUNTER DRIFT, like with like: a guard held around a stream against
        # the streams the engine holds. Until 2026-12-14 this held every guard
        # against the streams and fired every minute while sessions ran (a
        # session turn holds two guards for its one stream). More stream
        # guards than streams is a consumer that abandoned its stream with
        # the guard left to garbage collection (the phantom in_flight wedge).
        #
        # Both counts are of one instant (the control op above). Two sweeps
        # running, like the reaper's own strikes: a guard is entered a moment
        # before its stream is submitted, so one sweep can still catch a
        # guard with no stream. An abandoned guard is there a sweep later.
        drift = max(0, guards - streams)
        self._drift_sweeps = self._drift_sweeps + 1 if drift else 0
        if self._drift_sweeps >= 2:
            log.warning(
                "⚠️ counter drift: %d stream guard(s) held, %d engine "
                "stream(s) live, for %d sweeps running — a consumer abandoned "
                "its stream and the guard awaits GC finalization (log-only, "
                "self-corrects when the guard finalizes)",
                guards,
                streams,
                self._drift_sweeps,
            )
        return drift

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

        The code is the ``rc`` of ouro_llama's DecodeError (Llama.eval's wrapper
        carries the one it caught).
        """
        return getattr(exc, "rc", 0) in (-3, -2, -1)

    def _mark_decode_failure(self, inst: Any, exc: Exception) -> None:
        """Record a fatal decode failure in the private generation loop
        (generate_stream_sync) and flag the context it drove. The Metal
        backend's sticky error latch means THAT context will fail every
        subsequent decode. The failing request still errors (the caller sees
        it). (Until 2026-12-21 the private vision pool read the flag and
        replaced the context before handing it out again.)"""
        self._h_decode_failures += 1
        inst._needs_context_refresh = True
        log.error(
            "💥 fatal decode failure #%d on instance [%s]: %s — context "
            "flagged for refresh (Metal error latch: this context cannot "
            "decode again until rebuilt; check preceding ggml lines for the "
            "root command-buffer failure, e.g. Insufficient Memory)",
            self._h_decode_failures,
            getattr(inst, "persona", "vision"),
            exc,
        )

    def _declare_unservable(self, unhealed: int) -> None:
        """Stop serving when rebuilding the context stops helping: the engine's
        hook (EngineOptions.on_unservable), called once its heal-then-fail-again
        count reaches inference.batched_engine.UNHEALED_LIMIT. The engine has
        parked itself; this stops the process.

        THE PROCESS EXITS rather than merely refusing work, and that is the
        point: a server stuck in a heal/fail loop is holding its weights
        resident — 108 GB in the case that motivated this — while the decode
        that cannot fit keeps asking the allocator for more. On 2026-07-28 that
        state preceded a hard reboot by two rungs of a context ladder. Releasing
        the memory is the only action that protects the machine; refusing
        requests while still holding it does not.

        Exit is via SIGTERM to self so the normal shutdown path runs (the
        engine and every context are freed rather than leaked, which a hard
        kill does not do — see the leak of 2026-07-19).
        """
        if self._unservable:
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
            unhealed,
            self.config.model.name,
        )
        try:
            import signal as _signal

            os.kill(os.getpid(), _signal.SIGTERM)
        except Exception:  # noqa: BLE001 — never mask the original decode error
            log.exception("could not signal self; the flag stays set")

    def _reasoning_graft_refusal(self) -> Optional[str]:
        """Why this boot cannot build reasoning heads as SHORT-WINDOW GRAFTS
        (inference/head_graft.py), or None when it can. Equal head lengths are
        checked per head (plan_graft); this covers what holds for every head:

        * model.reasoning_head_graft (default true: "supported where
          available", the operator 2026-12-04);
        * an attention-only model: a recurrent state cannot be assembled from
          pieces (dev/effort_line/HYBRID_CHECK.md);
        * full-size SWA caches: no windowed cache, no per-sequence window
          streams (the dsv4 caches keep no shared cells).
        A partial cross-seq copy needs the context's one unified cell pool
        (across split streams llama.cpp's seq_cp ABORTS the process on a
        partial range: GGML_ASSERT "seq_cp() is only supported for full KV
        buffers"); every context is unified (inference/load_options.py).
        The effort spec's two or more lines are _reasoning_head_swap's own
        condition (no pins otherwise)."""
        mcfg = self.config.model
        if not mcfg.reasoning_head_graft:
            return "model.reasoning_head_graft is false"
        if self._is_hybrid:
            return "hybrid/recurrent model: a recurrent state cannot be grafted"
        if self._swa_window > 0:
            return "windowed sliding-window cache (swa_full: false)"
        if self._per_seq_window_streams():
            return f"per-sequence window streams ({self._header_arch()})"
        return None

    def _reasoning_graft_window(self) -> int:
        """model.reasoning_head_graft_window: tokens recomputed after the last
        changed one (>= 1; the one-token graft fails, see head_graft)."""
        return self.config.model.reasoning_head_graft_window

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

        return resolve_effort(self._effort_schema, effort, model_cfg=self.config.model)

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
        off heads included (head and gate agree, as in the template).
        Counted (HeadKept.NOT_THINKING)."""
        if not (self._reasoning_gated and not point.think):
            return False
        self._keep_head(
            inst,
            point,
            HeadKept.NOT_THINKING,
            "the gate closes this turn (a gated family never installs a "
            "non-thinking head)",
        )
        return True

    def _keep_unpinned(self, inst: Any, point: Any) -> None:
        """A session turn whose point's head cannot go under it keeps the
        head it has. Two different things: a line the band should hold and
        does not (HeadKept.NO_PIN, a re-pin that failed), and a head no band
        holds (HeadKept.NO_BAND): on a cache that reads its level heads, a
        later turn on a bundle without the tail copy (_seq_cp_tail); on any
        other, a value inside a native range, which is never pinned."""
        if point.line in self._reasoning_band_levels():
            self._keep_head(inst, point, HeadKept.NO_PIN, "no pinned head")
            return
        self._keep_head(
            inst,
            point,
            HeadKept.NO_BAND,
            (
                "this cache pins no level head and its bundle cannot put "
                "another head under a session's body (no tail copy between two "
                "streams): the session keeps the head it has"
                if self._reads_level_heads()
                else "no head is pinned for a value inside the family's native "
                "range: the session keeps the head it has"
            ),
        )

    def _keep_head(self, inst: Any, point: Any, why: HeadKept, detail: str) -> None:
        """A session turn keeps the head its seat holds instead of ``point``'s
        (HeadKept ``why``): counted (health's reasoning_head_kept_<why>),
        logged with the reason (INFO for option (b), for a model that pins no
        level heads and for a cache that takes no splice, which are the design;
        WARNING otherwise), and the one
        edge (b) leaves warned (_warn_thinking_lost)."""
        self._h_reasoning_kept[why] += 1
        by_design = why in (
            HeadKept.NOT_THINKING,
            HeadKept.NO_BAND,
            HeadKept.NO_SPLICE,
        )
        log.log(
            logging.INFO if by_design else logging.WARNING,
            "🧠 reasoning head kept for %s: %s; head %r stays (%s #%d)",
            point.describe(),
            detail,
            self._current_reasoning_line(inst),
            why.value,
            self._h_reasoning_kept[why],
        )
        if why is not HeadKept.NOT_THINKING:
            self._warn_thinking_lost(inst, point, detail)

    def _warn_thinking_lost(self, inst: Any, point: Any, why: str) -> None:
        """The one edge (b) leaves (HEAD_SWAP.md §6): the turn's point thinks,
        but the head stays on a NON-thinking point's head because the swap
        to a thinking head could not happen (a refused splice, unequal head
        lengths; a missing pin; a copy that did not verify). Only a config
        whose default_effort rests on a non-thinking point can get here --
        (b) never installs one. The turn is not failed; the warning names
        what it loses."""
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

    def _stamp_line(self, inst: Any, line: str) -> None:
        """Record on the seat the line of the head now under it, as the
        engine records it (SeqSlot._reasoning_current: None for the default
        point's line, whose head is the persona's)."""
        inst._reasoning_current = None if line == self._reasoning_default_line else line

    def _head_for_line(self, seat: Any, line: str) -> Any:
        """The pinned head for a point's line: the seat's persona head for the
        default line, else the reasoning head pinned for it (None if none)."""
        if line == self._reasoning_default_line:
            return self._engine._persona_heads.get(getattr(seat, "persona", "default"))
        return self._engine._reasoning_heads.get(line)

    def head_of_line(self, seat: Any, line: str) -> Any:
        """The head that renders ``line`` for the seat's persona: the pinned
        one (_head_for_line), else the one this model read for it and kept
        (_level_head; a seat stamped with a line has had it read). None if
        there is neither. What a seat takes to stand where a session's seat
        stands: its restore, and the session-history gate's cold seat."""
        head = self._head_for_line(seat, line)
        if head is None:
            head = self._read_heads.get((getattr(seat, "persona", "default"), line))
        return head

    def _head_for_point(self, seat: Any, point: Any) -> Any:
        """The head that renders ``point``'s line for the seat's persona: the
        pinned one (_head_for_line), else, on a model that reads its level
        heads and for a point that thinks, the level's head unpinned
        (_level_head). None if there is none."""
        head = self._head_for_line(seat, point.line)
        if head is None and point.think and self._reads_level_heads():
            head = self._level_head(getattr(seat, "persona", "default"), point)
        return head

    def reasoning_head_point(self, inst: Any) -> Optional[int]:
        """The effort point whose head the seat holds (telemetry: a session
        turn's headEffortPoint): the default point for the default line, else
        the first point in point order that renders the seat's line (the
        point its head was pinned at). None for a family with no effort
        spec."""
        line = self._current_reasoning_line(inst)
        if line != self._reasoning_default_line:
            at = self._reasoning_pins.get(line)
            return self._read_points.get(line) if at is None else at
        point = self._resolve_head(None)
        return None if point is None else point.at

    def _install_reasoning_head(
        self, inst: Any, effort: Any, *, session: bool = True
    ) -> bool:
        """Fork the pinned head for ``effort``'s resolved point onto the live
        seq — the reasoning HEAD-SWAP. Whole-seq replace, so it is sound only
        at request/turn START (nothing above the head yet); the session
        manager calls it at turn 0 (``session`` False is the stateless form:
        option (b) is a session rule, see _session_keeps_head). A whole-seq
        fork is exact on both profiles (dev/effort_line/HYBRID_CHECK.md §1:
        a hybrid's turn-0 install, 0.97-1.02 logits against a monolithic
        prefill, inside its chunking noise). Returns True if a head was
        installed.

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
        # Per-seq head install via the decode thread (control op).
        head = self._head_for_point(inst, point)
        if head is None:
            if session:
                self._keep_unpinned(inst, point)
            return False
        self._engine.install_head_sync(inst, head)
        self._stamp_line(inst, line)
        self._h_reasoning_installs += 1
        log.info(
            "🧠 reasoning head-swap → %s (seat seq %d, %d tok %s, batched)",
            point.describe(),
            inst.seq,
            head.n_tokens,
            "forked" if head.pinned else "read: no head is pinned for it",
        )
        return True

    def _splice_reasoning_head(self, inst: Any, effort: Any) -> bool:
        """Mid-session reasoning HEAD-SWAP: put the head ``effort``'s resolved
        point renders under the session's body. The per-turn counterpart of
        _install_reasoning_head (whole-seq replace, turn-0-only). Returns True
        if the seat now holds that head.

        Sound iff the current and target heads have the SAME token length (the
        line tokenizes identically), so the body positions stay aligned —
        verified per call; a mismatch keeps the current head
        (HeadKept.UNEQUAL_LENGTH) and the turn runs on it.

        ``effort`` None is a turn without an effort: it resolves to the
        default point, so the head follows the turn back to the default
        (option (e), 2026-12-04 — the gate of such a turn already renders at
        default_effort; a no-op when the default head is installed). A
        gated family's non-thinking point keeps the current head (option
        (b), _session_keeps_head).

        THE MECHANISM, BY PROFILE (one decision above, one handler each):
          * full profile: the attention splice, front seq_rm of the head span
            + whole seq_cp of the pinned head (BatchedEngine.splice_head_sync;
            validated 2026-06: alternating spike + 54-min corewars full-agent
            run, 237 swaps, 0 corruption, 0.62 ms/swap). The body is the old
            head's: stale. A seat that holds its head alone takes the new one
            whole, and is counted so.
          * restricted profile (a hybrid, 2026-12-15): the STALE-BODY splice
            (BatchedEngine.splice_stale_body_sync; inference/batched_engine.py
            HEAD SWAP ON THE RESTRICTED PROFILE): [new head][body], the body's
            attention cells and recurrent state the old head's. An
            approximation, measured in dev/effort_line/HYBRID_CHECK.md §3 (on
            Inkling 2 Mini the new level took in 12 of 12 cases). llama.cpp's
            own splice stays refused there: it LOSES the body's recurrent
            state (§25(d): 4.8-8.3 logits off). A seat that holds no body
            takes the head whole (exact); a copy that does not verify leaves
            the seat on the head it held (HeadKept.COPY_FAILED), scrubbed if
            the move failed, and its session replays on that head.
          * a cache that copies whole sequences only (Kimi K3.1, 2026-12-29):
            none. The session keeps the head it has (HeadKept.NO_SPLICE), a
            seat that lost its cells included."""
        point = self._resolve_head(effort)
        if point is None:
            return False
        if self._session_keeps_head(inst, point):
            return False
        line = point.line
        cur = self._current_reasoning_line(inst)
        if line == cur:
            return False
        if self._copies_whole_sequences_only():
            self._keep_head(
                inst,
                point,
                HeadKept.NO_SPLICE,
                "this cache copies whole sequences only, so no other head can go "
                "under a session's body: the session keeps the head it has",
            )
            return False
        head = self._head_for_point(inst, point)
        if head is None or (self._reads_level_heads() and not self._seq_cp_tail()):
            self._keep_unpinned(inst, point)
            return False
        unequal = (
            f"the seat refused the splice ({head.n_tokens}-token head vs its "
            f"{getattr(inst, 'static_len', '?')}-token static)"
        )
        if self._engine.profile.restricted:
            done = self._engine.splice_stale_body_sync(inst, head)
        else:
            # A seat that holds its head alone has no body to keep: its session
            # replays its context with this turn (its cells were lost), or was
            # rewound to nothing.
            bare = int(inst.n_tokens) <= int(inst.static_len)
            if not self._engine.splice_head_sync(inst, head):
                done = HeadSplice.UNEQUAL
            else:
                done = HeadSplice.INSTALLED if bare else HeadSplice.SPLICED
        if done is HeadSplice.UNEQUAL:
            self._keep_head(inst, point, HeadKept.UNEQUAL_LENGTH, unequal)
            return False
        if done in (HeadSplice.UNVERIFIED, HeadSplice.SCRUBBED):
            self._keep_head(
                inst,
                point,
                HeadKept.COPY_FAILED,
                (
                    "the splice's copy did not verify, the seat is as it was"
                    if done is HeadSplice.UNVERIFIED
                    else "the splice's move did not verify, the seat was "
                    "scrubbed and its session replays on the head it held"
                ),
            )
            return False
        self._stamp_line(inst, line)
        how = "forked" if head.pinned else "read"
        if done is HeadSplice.REPLAYED:
            self._h_reasoning_replays += 1
            log.info(
                "🧠 reasoning head-swap → %s (seat seq %d cleared: %s; the head "
                "%s whole, the session replays its history under it)",
                point.describe(),
                inst.seq,
                (
                    "its cache could not copy the body's tail now (a body "
                    "shorter than the raw window, or a rollback pending)"
                    if self._engine.profile.seq_streams
                    else "a draft's rejected rows waited in its rollback ring"
                ),
                how,
            )
            return True
        if done is HeadSplice.INSTALLED:
            self._h_reasoning_installs += 1
            log.info(
                "🧠 reasoning head-swap → %s (seat seq %d held no body: the head "
                "%s whole)",
                point.describe(),
                inst.seq,
                how,
            )
            return True
        self._h_reasoning_splices += 1
        log.info(
            "🧠 reasoning head-splice → %s (seat seq %d, batched, head %s, body %s)",
            point.describe(),
            inst.seq,
            how,
            (
                "kept stale: its rows are the old head's"
                if self._engine.profile.seq_streams
                else (
                    "kept stale: its cells and recurrent state are the old head's"
                    if self._engine.profile.restricted
                    else "intact"
                )
            ),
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

        Derived, never declared: `cache_strategy: batched` in a config is a
        REQUEST for the resident cache that the can_shift gate may deny. Naming the effective strategy is the difference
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
            seq_win = int(self._primary_instance._ctx.int("n_ctx_seq"))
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
        inst_persona = inst.persona
        if snap_persona != inst_persona:
            raise RuntimeError(
                f"snapshot {key!r} belongs to persona '{snap_persona}' but this "
                f"instance carries '{inst_persona}' — cross-persona restore refused"
            )

    def _demote_batched_snapshots(self) -> int:
        """The rebuilt context holds NO snapshot cells: demote every hot pin
        to cold (registry survives; resident flag cleared). A fork from a cold
        entry replays its tokens with the session's first turn (session_manager,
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

    def snapshot_working_seq(self, seat: Any, key: str) -> dict:
        """Pin a session seat's live KV under ``key`` on a snapshot-band seq
        (hot) and record the dynamic token stream (cold). The seq_cp shares
        cells (no copy); the snapshot owns them alone once the seat moves on.
        The registry entry survives session end; only purge_snapshot frees it.

        The band exists in the seq map when ``session_snapshot_max > 0``.
        All KV surgery routes through the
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
            _pin_on_band(self._primary_instance._ctx, seat.seq, snap_seq)
            # The source seat holds the very cells the pin does (seq_cp tags
            # cells): counted once while the session lives (SeqSlot.shared_pins).
            seat.shared_pins[key] = n_tokens

        engine.control(_pin).result(timeout=30)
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

    def fork_snapshot_seq(self, seat: Any, key: str) -> Optional[int]:
        """Fork snapshot ``key`` onto the seat. HOT (pinned on the band): pure
        seq_cp, ~zero cost; returns the forked position. Unknown key: KeyError.

        Returns None on a cold entry: evaluating a
        30k-token history inside a control op would stall every live stream
        at that step boundary. The session layer replays it instead, as the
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
        head = self._engine._persona_heads[entry["persona"]]
        tokens = list(head.tokens[:static_len]) + [int(t) for t in entry["dyn_tokens"]]
        n_total = len(tokens)
        # The forked seat holds the pin's cells (seq_cp tags, never copies):
        # admission counts them once (SeqSlot.shared_pins).
        engine.install_snapshot_sync(seat, snap_seq, key, tokens)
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
        snap_seq = self._batched_snap_seqs.pop(key, None)
        if snap_seq is not None and self._engine is not None:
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
    # Generation gates
    # ------------------------------------------------------------------

    async def _gate_generation(self) -> None:
        """Wait for the readiness + refresh-admission gates before starting
        GPU work."""
        timeout = self._ready_timeout_s
        if not self._ready_event.is_set():
            try:
                await asyncio.wait_for(self._ready_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                raise RuntimeError(
                    f"Backend did not become ready within {timeout:g} s of startup "
                    "— initialize() may have failed"
                )
        if not self._refresh_admission_gate.is_set():
            # A drain-refresh is in progress: queue here (a slow request, not
            # a failed step). Budget = the drain window + rebuild + margin.
            try:
                await asyncio.wait_for(
                    self._refresh_admission_gate.wait(),
                    timeout=self._refresh_drain_s + self._refresh_rebuild_margin_s,
                )
            except asyncio.TimeoutError:
                raise RuntimeError(
                    "Context refresh did not complete within its drain window"
                )

    @contextlib.asynccontextmanager
    async def generation_guard(self, *, nested: bool = False, stream: bool = False):
        """Mark a span of GPU work (a generation, a seat's control op).

        Outer entry (``nested=False``) waits the gates (readiness, a
        drain-refresh's admission gate), then increments
        ``_active_generations``, the count a refresh drain waits on.

        Nested entry (``nested=True`` — the generate wrappers when called
        from inside ``session_turn``'s own guard, signalled via the
        ``_nested_guard`` kwarg) increments WITHOUT waiting on the gates:
        the enclosing guard already waited. Nested entries only balance the
        counter.

        Nesting is an explicit flag rather than contextvar depth-tracking
        because async-generator steps execute in the CALLER's context — a
        stream iterated from more than one task (slow clients, handler
        handoffs) would corrupt contextvar tokens.

        ``stream=True``: the span is one engine stream's (generate_async,
        generate_stream_async), counted in ``_stream_guards`` as well, the
        count the seat reaper holds against the engine's live streams.
        """
        if not nested:
            await self._gate_generation()
        self._active_generations += 1
        if stream:
            self._stream_guards += 1
        self._drain_event.clear()
        try:
            yield
        finally:
            if stream:
                self._stream_guards -= 1
            self._active_generations = max(0, self._active_generations - 1)
            if self._active_generations == 0:
                self._drain_event.set()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _settle_session_strategy(self) -> None:
        """What the loaded model allows, decided once after the load: whether it
        is hybrid / recurrent, its sliding window, whether the resident-seq cache
        is active (the arch's can_shift answer, the M-RoPE exception for
        attention caches only), the primary's per-stream ceiling clamped by the
        true per-seq window, the restricted profile's overrides, and the
        refusals of a profile the model cannot serve. Reads the primary's model
        and context only (unit-tested in test_session_strategy_report.py)."""
        # Hybrid / recurrent memory (unknowable reads as not): gates the
        # restricted profile, the M-RoPE exception and the reasoning graft.
        try:
            _m = self._primary_instance._model
            self._is_hybrid = bool(_m.flag("hybrid") or _m.flag("recurrent"))
        except Exception:  # noqa: BLE001
            self._is_hybrid = False

        if self._is_hybrid:
            log.info("🧬 Hybrid/recurrent model detected")

        # Batched mode preconditions that need the loaded model: the whole
        # engine is built on resident seq forking + per-seq positions, which
        # recurrent/hybrid state does not support (per-turn state surgery
        # corrupts it — see dev/archive/docs/CACHE_STATE.md architecture matrix).
        restricted = self.config.restricted_profile
        # The restricted profile (dev/caching/HYBRID.md §4): a hybrid hosts N
        # working sequences in it only (see core/config.py cache_strategy) --
        # and only when the config names it.
        if self._is_hybrid and not restricted:
            raise RuntimeError(
                "a hybrid/recurrent model needs cache_strategy: hybrid_batched "
                "(the restricted stateless-subset profile)"
            )
        # The restricted profile also serves a sliding-window model run with
        # WINDOWED caches (swa_full: false, operator 2026-12-01): its whole-seq
        # fork / append / clear ops are exact on a window, and the one tail cut
        # it keeps (the pressure rewind) is checked against the window first.
        n_swa = max(0, int(self._primary_instance._model.int("n_swa")))
        self._swa_window = (
            n_swa if n_swa > 0 and not bool(self.config.model.swa_full) else 0
        )
        # The full profile runs such a model with a FULL-SIZE cache for its
        # window layers. llama.cpp gives their cells away all the same, so the
        # engine checks the window under every cut of a seat (CacheProfile.
        # full_window; 2027-01-01). A hybrid is put back from a whole copy.
        self._full_window = 0 if restricted else n_swa
        if restricted and not (self._is_hybrid or self._swa_window > 0):
            raise RuntimeError(
                f"cache_strategy {self.config.cache_strategy} names the "
                "restricted profile, but this model is neither hybrid/recurrent "
                "nor a sliding-window model on windowed caches (swa_full: false) "
                "— name cache_strategy: batched (the full profile serves it)"
            )

        # Resident-seq gate: the seq ops (memory_seq_cp/rm) require memory_can_shift()
        # — true on SWA models with swa_full and on can-shift
        # hybrids (Qwen3-Next); FALSE on interleaved-SWA models WITHOUT
        # swa_full (gpt-oss/OLMo 3/Gemma class) and on pure-recurrent state.
        # When false the full profile cannot serve the model: the load is
        # refused below, with the strategies that can.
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
                    rope = self._primary_instance._model.int("rope_type")
                    mrope = rope in _MROPE_ROPE_TYPES
                except Exception:  # noqa: BLE001 — unknowable => keep old gate
                    mrope = False
            # The exception is for M-RoPE ATTENTION caches only. The GDN qwens
            # and qwen4exp are IMROPE too, but their can_shift=False sits on a
            # hybrid memory whose recurrent half refuses the tail seq_rm the
            # resident purge/strip/window rely on: a hybrid never reaches this
            # branch (refused on the full profile above; the restricted
            # profile requests no resident cache).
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

        # Clamp the PRIMARY's per-stream ceiling by the true per-seq window:
        # its _n_ctx came from upstream Llama as the TOTAL allocation.
        try:
            _p = self._primary_instance
            # the cells llama.cpp gave each sequence (n_ctx / n_seq_max on a
            # split cache, n_ctx on a unified one)
            _seq_lim = int(_p._ctx.int("n_ctx_seq"))
            _lim = self._stream_ctx_limit()
            _p._n_ctx_seq = _seq_lim  # health register reads this, not the live ctx
            _p._n_ctx_pool = _pool_cells(int(_p._n_ctx), _seq_lim)
            _p._n_ctx = min(c for c in (int(_p._n_ctx), _lim, _seq_lim) if c)
        except Exception:  # noqa: BLE001 — test doubles without a real ctx
            log.debug("primary per-seq clamp skipped", exc_info=True)

        if restricted:
            # Sessions FULL-REPLAY on this profile: the resident cache's purge,
            # strip and window are tail / middle surgery on recurrent state
            # (the profile never requests it, so _resident_active stays False).
            self._session_can_shift = False
            self._refuse_a_head_swap_this_cache_cannot_take()
            log.info(
                "🧬 hybrid batched: restricted memory profile (fork / append / "
                "clear seats; sessions full-replay; no window, flow pin or "
                "snapshot band; %s)",
                self._restricted_reasoning_clause(),
            )

        self._refuse_spares_on_a_windowed_hybrid()
        self._log_session_strategy()

        # ONE context, N working seqs, a decode thread; the idle-seat queue
        # holds the SeqSlot seats acquire_instance hands out.
        if not self._resident_active and not restricted:
            raise RuntimeError(
                "the full batched profile needs the resident-seq cache, and "
                "this model cannot host it (memory_can_shift=False): use "
                "cache_strategy: hybrid_batched for a recurrent or hybrid "
                "model, cache_strategy: windowed_batched for a sliding-window "
                "model on windowed caches, or set swa_full: true on an "
                "interleaved-SWA model"
            )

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
        split = self.config.model.split
        if split is not None:
            from inference.split_link import SplitWatch

            self._split_watch = SplitWatch(self._primary_instance._model, split)
        # before a head is pinned: its cells have a lean too
        self._routing_lean = self._make_routing_lean(self._primary_instance)
        self._check_projector_device()
        self._settle_session_strategy()
        await run_in_threadpool(self._warm_batched)
        self._serving_since = time.monotonic()
        self._pool_queue = asyncio.Queue(maxsize=self._pool_size)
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
        # pause -> rebuild + re-pin -> resume, idle-gated by _refresh_decision.
        self._refresh_loop_task = asyncio.create_task(self._refresh_loop())
        # Seat reaper: reclaims seats leaked by cancelled consumers.
        self._seat_reaper_task = asyncio.create_task(self._seat_reaper_loop())
        return

    async def shutdown(self) -> None:
        """Clean up the engine, the projectors and the primary.

        The projectors are freed first, then the primary instance (which
        owns the model weights) is closed last to avoid use-after-free. The
        engine answers the work it still holds with shutdown_error (a
        secondary's: MODEL_UNLOADED or MODEL_NOT_LOADED), and from here on so
        does a request that reaches this backend (no_engine_error).
        """
        # First: a request waiting for a seat is answered now, with what the
        # engine answers its own work (no_engine_error), not left to wait out
        # backend_timeout and fail BUSY.
        self._shut_down.set()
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

        # Free the projectors FIRST — each binds the shared model. EVERY one,
        # not just the first: a copy left behind is wired GPU memory with no
        # handle left, which is the leak class the factory's teardown latch
        # exists for. The pool's copies are freed only when no request holds
        # one (MtmdEncoderPool.aclose: an encode running on a copy finishes, or
        # fails on the engine shut down above; 2026-12-22): one still held after
        # its wait raises here, and the teardown fails rather than free memory
        # an encode is using.
        if self._vision_encoder_pool is not None:
            await self._vision_encoder_pool.aclose()
        if self._head_encoder is not None:
            self._head_encoder.close()
        self._vision_encoder_pool = None
        self._head_encoder = None

        # Free the primary instance (model + context). Health may be reading the
        # split's report from another thread: from here it no longer can.
        if self._split_watch is not None:
            self._split_watch.detach()
            self._split_watch = None
        if self._routing_lean is not None:
            self._routing_lean.detach()
            self._routing_lean = None
        if self._primary_instance is not None:
            try:
                self._primary_instance.close()
            except Exception as exc:
                log.warning(f"⚠️ Error closing primary instance: {exc}")

        self._primary_instance = None
        self._pool_queue = None
        self._serving_since = None

        log.info("✅ Llama backend shutdown complete")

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

        if self._shut_down.is_set() or self._pool_queue is None:
            # A request that waited at a gate (a secondary's vision stream
            # gate, say) while the model was unloaded: until 2026-12-21
            # RETRIABLE "Backend not initialized", which a retry could not cure.
            raise self.no_engine_error("Backend not initialized")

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
            inst = await self._wait_for_seat(queue, timeout, persona_key)

        # From here the instance is off its queue: any exception — including
        # a consumer CancelledError landing in the heal/restore awaits below
        # — must put it back, or the slot is lost with no release ever
        # scheduled (every entry point acquires OUTSIDE its try).
        counted = False
        try:
            # Checkout accounting only. GPU-busy tracking lives in
            # generation_guard — a checkout (e.g. a session pinned between
            # turns) is not GPU work and must not block a refresh drain.
            self._checked_out += 1
            counted = True

            # Fork the persona head onto the seat's seq via a control op (the
            # decode thread owns all KV surgery, applied between steps). Guard
            # it like any other GPU work.
            seat, engine = inst, self._engine
            async with self.generation_guard():
                await asyncio.wrap_future(
                    engine.control(lambda: engine.issue_seat(seat, persona_key))
                )
            self._reaper_reclaimed.discard(id(seat))
            seat._leased_at = time.monotonic()
            log.debug(
                "🧩 Forked persona head [%s] → seat seq %d (batched)",
                persona_key,
                seat.seq,
            )

            log.debug(
                "🔧 Acquired seat [%s] (idle=%d, checked_out=%d)",
                persona_key,
                queue.qsize(),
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

    async def _wait_for_seat(
        self, queue: asyncio.Queue, timeout: float, persona_key: str
    ) -> Any:
        """A seat released into ``queue``, or the end of the wait: SeatBusy
        once ``timeout`` (backend_timeout) has passed, and AT ONCE when this
        backend shuts down, with no_engine_error (an unloaded secondary's
        MODEL_UNLOADED, a stopping one's MODEL_NOT_LOADED, the primary's
        RETRIABLE). Until 2026-12-21 a request waiting here when its model was
        unloaded waited the whole backend_timeout and failed BUSY, which its
        client retried against a model that was gone.

        A seat released as the shutdown begins is taken, never dropped: the
        caller's own path then meets the engine's refusal and puts it back."""
        get = asyncio.ensure_future(queue.get())
        gone = asyncio.ensure_future(self._shut_down.wait())
        try:
            await asyncio.wait(
                {get, gone}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            # Cancelling the get leaves an unclaimed seat in the queue
            # (asyncio.Queue hands it to the next waiter), as wait_for did.
            for waiter in (get, gone):
                if not waiter.done():
                    waiter.cancel()
        if get.done() and not get.cancelled():
            return get.result()
        if gone.done():
            raise self.no_engine_error("Backend not initialized")
        raise SeatBusy(
            f"All inference instances are busy [{persona_key}] — try "
            f"again later (seats={self._pool_size})"
        )

    def _stream_host_bytes(
        self,
        m: Any,
        path: str,
        split_count: Any,
        kv_bytes: int,
        file_bytes: int,
        on_host: bool,
    ) -> tuple:
        """(kv, weights) host bytes for an EXPERT-STREAMED model (M5, 2026-12-01).

        The routed experts never sit in host memory: they stream from disk into
        the cards' slot cache. The host holds the loader's RAM cache of expert
        slabs (LLAMA_MOE_STREAM_RAM_CACHE_GB in model.ouro_env) and the store of
        experts its CPU evaluates (model.moe_stream_host_gib). The always-
        resident weights and the KV join it when ``on_host``: the whole load is
        held to host memory (_preflight_placement: unified memory, layers left
        on the CPU, or cards that cannot be read). Counting the file refused
        MiMo-V2.6-Pro (554 GB) at 557 GB, where it runs at ~100 GB of host
        memory on the box."""
        env = dict(m.ouro_env)
        ram_cache = int(
            float(env.get("LLAMA_MOE_STREAM_RAM_CACHE_GB", 0) or 0) * 1024**3
        )
        tiers = self._moe_tiers()
        store = tiers.host_bytes if tiers is not None else 0
        resident = 0
        if on_host:
            resident = file_bytes - gguf_sizes.streamed_expert_bytes(path, split_count)
            # one memory for all: the prompts' pool is in it too
            resident += tiers.prompt_bytes if tiers is not None else 0
        log.info(
            "🧮 KV preflight (expert streaming): host = loader RAM cache %.1f GB%s%s",
            ram_cache / 1e9,
            (
                f" + {tiers.host} expert slots a layer {store / 1e9:.1f} GB"
                if store
                else ""
            ),
            (
                f" + resident weights {resident / 1e9:.1f} GB + KV {kv_bytes / 1e9:.1f} GB"
                if on_host
                else " (weights and KV on the cards)"
            ),
        )
        return (kv_bytes if on_host else 0), ram_cache + store + resident

    def _preflight_placement(self, facts: dict) -> _Placement:
        """Where this load's bytes live, from typed facts (2026-12-15; the
        owner: "we are not running off of gpu for these models, so host ram
        probably should not factor in"):

        - UNIFIED MEMORY (resident_models.is_unified_memory: Apple's Metal):
          the GPU allocates from host RAM, so every byte is held to it, the
          rule the Mac's reboots set. The cards are not read.
        - LAYERS ON THE CPU (n_gpu_layers below the header's block_count + 1,
          the output layer counted; negative means every layer): how llama.cpp
          splits such a load between host and card is not priced anywhere, so
          every byte is held to host RAM.
        - DISCRETE CARDS HOLDING EVERY LAYER: the cards (gpu_devices, the
          governor's reading of the bundle), each checked against its own
          memory by the governor's check (resident_models.cards_check). Host
          RAM keeps the host-side bytes: a projector on the CPU, an expert
          loader's RAM cache. (llama.cpp keeps the token embedding on the CPU
          too, read from the mapped file; the governor prices it on the cards,
          an over-count there.)
        - NO CARD CAN BE READ (the bundle enumerates no GPU, or a card reports
          no memory: CUDA's memory query failed): every byte is held to host
          RAM, with a warning, and a refusal says so. The load may be on cards
          the preflight cannot see, and where it is unknown whether a byte
          lands on a card it is counted in host memory: this guard exists
          because machines rebooted.

        ``note`` is what a host-RAM refusal adds to say why the whole load was
        held there (empty on unified memory, where that is the machine)."""
        from core.resident_models import gpu_devices, is_unified_memory

        if is_unified_memory():
            return _Placement(cards=(), note="")
        m = self.config.model
        ngl = int(m.n_gpu_layers)
        n_layer = facts.get("block_count")
        if ngl >= 0 and (n_layer is None or ngl <= int(n_layer)):
            note = (
                f" n_gpu_layers {ngl} leaves layers of this "
                f"{n_layer if n_layer is not None else 'unknown'}-layer model on "
                f"the CPU, so the whole load is held to host RAM."
            )
            log.info("🧮 KV preflight:%s", note)
            return _Placement(cards=(), note=note)
        cards = gpu_devices()
        blind = [d["name"] for d in cards if int(d["total_bytes"]) <= 0]
        if not cards or blind:
            what = (
                f"{', '.join(blind)} reported no memory"
                if blind
                else "the bundle enumerated no GPU"
            )
            note = (
                f" The cards could not be read ({what}), so the whole load is "
                f"held to host RAM; on a machine with cards, make them readable "
                f"(resident_models.gpu_devices) before shrinking n_ctx."
            )
            log.warning("⚠️ KV preflight:%s", note)
            return _Placement(cards=(), note=note)
        return _Placement(cards=tuple(cards), note="")

    def _preflight_on_cards(
        self,
        cards: tuple,
        stream_host_bytes: int,
        budget_gb: float,
        physical_gb: float,
        clamped: bool,
        basis: str,
        hint: str,
    ) -> None:
        """The KV preflight's checks for a load whose layers live on the discrete
        ``cards`` (_preflight_placement). Each card by the memory governor's own
        check (resident_models.cards_check): the priced footprint against the
        card's capacity less DISCRETE_HEADROOM_BYTES, and what the load needs
        plus that headroom against the card's free memory now. The load's
        host-side bytes by the host rule (``budget_gb``, as on unified memory):
        a projector on the CPU (resident_models.host_side_bytes), or for an
        expert-streamed model ``stream_host_bytes`` (_stream_host_bytes: the
        loader's RAM cache, and its vision path, if any, counted there too).

        A CUDA allocation that does not fit fails with an error from
        llama.cpp; it does not reboot the machine. So the card check is a
        clear refusal before a long load, not the last line of defence the
        host rule is on the Mac.

        An expert-streamed model's cards are not checked: what it holds there
        (its resident weights, KV and the loader's slot cache) is priced by
        nothing, and the governor's price counts its whole file on the cards."""
        from core import resident_models

        m = self.config.model
        if m.moe_stream:
            host_bytes = stream_host_bytes
            host_what = "the expert loader's RAM cache, LLAMA_MOE_STREAM_RAM_CACHE_GB"
            if m.moe_stream_host_gib is not None:
                host_what += ", and the experts' store, model.moe_stream_host_gib"
            card_line = (
                "cards NOT checked (expert streaming: no price covers its slot "
                "cache, and the governor's counts the whole file)"
            )
            tiers = self._moe_tiers()
            if tiers is not None and tiers.prompt_bytes:
                card_line += (
                    f", {tiers.prompt} prompt slots of them "
                    f"{tiers.prompt_bytes / 1e9:.1f} GB a card"
                )
        else:
            ok, why, facts = resident_models.cards_check(self.config)
            if not ok:
                stated = m.vision_first_request_bytes or {}
                priced = [p for p in m.vision_paths if p not in stated]
                unmeasured = (
                    f" The first vision request on the {' and '.join(priced)} "
                    f"path is PRICED, not measured (vision_first_request_bytes "
                    f"unset: its projector copies plus "
                    f"{resident_models.UNMEASURED_ENCODER_BYTES / 1024**3:.1f} "
                    f"GiB of encoder allowance each, a guess from muse's "
                    f"encoder); measuring it on this machine (reference.yaml) "
                    f"replaces the price."
                    if priced
                    else ""
                )
                raise RuntimeError(
                    f"KV preflight REFUSED on the cards: {why} KV computed from "
                    f"{basis}.{hint}{unmeasured}"
                )
            host_bytes = resident_models.host_side_bytes(self.config)
            host_what = (
                "the projector on the CPU, vision_projector_gpu false"
                if host_bytes
                else "nothing priced there"
            )
            gib = 1024**3
            names = {int(d["index"]): d["name"] for d in cards}
            card_line = "; ".join(
                f"{names.get(int(k), f'device {k}')} "
                f"{v['requestedBytes'] / gib:.1f} of {v['budgetBytes'] / gib:.1f} "
                f"GiB priced, {v['needBytes'] / gib:.1f} + "
                f"{v['headroomBytes'] / gib:.1f} GiB headroom of "
                + (
                    "unread free memory"
                    if v["freeBytes"] is None
                    else f"{v['freeBytes'] / gib:.1f} GiB free"
                )
                for k, v in sorted(facts["perDevice"].items())
                if k != "cpu"
            )
        host_gb = host_bytes / 1e9
        if host_gb > budget_gb:
            raise RuntimeError(
                f"KV preflight REFUSED: n_ctx={m.n_ctx} keeps {host_gb:.1f}GB in "
                f"host RAM ({host_what}) > {budget_gb:.1f}GB "
                f"(physical {physical_gb:.1f}GB"
                f"{', budget CLAMPED to the physical ceiling' if clamped else ''})"
                f". Its layers are on the cards; this is what it holds in host "
                f"RAM, so shrink that."
            )
        log.info(
            "🧮 KV preflight: n_ctx=%d → %s; host RAM %.1fGB (%s; budget %.1fGB, "
            "physical %.1fGB) — OK",
            m.n_ctx,
            card_line,
            host_gb,
            host_what,
            budget_gb,
            physical_gb,
        )

    def _row_gather_bytes(self, facts: dict) -> _RowGather:
        """What llama.cpp's row gather reserves for this load (2026-12-31).

        A unified cache attends one slice a sequence by default (kv_rows), and
        on Metal the kernel gathers each slice's K and V rows into a buffer of
        its own: one layer's K and V x the pool's cells x n_seq_max, every seat,
        head, snapshot and flow sequence counted
        (ggml_metal_op_flash_attn_ext_extra_rows; the Mac's fork-b12625 reserves
        it whatever the kernel). gpt-oss-120b-a5-swarm-524k asked for 160 GiB
        so, after a preflight that passed it. Nothing is reserved on cards
        (CUDA reads the rows in place), without flash attention, with
        model.kv_rows off or its switch set, or by a bundle older than it."""
        from core.resident_models import is_unified_memory

        m = self.config.model
        # as apply_kv_rows will leave the switch before the context is made
        off = m.kv_rows is False or (m.kv_rows is None and KV_ROWS_DISABLE in os.environ)  # fmt: skip
        if (
            off
            or m.flash_attn_type == "off"
            or not is_unified_memory()
            or kv_rows_known(bundle_lib_dir()) is False
        ):
            return _RowGather(0, 0, 0)
        layer = gguf_sizes.largest_layer_bytes(facts)
        sequences = int(self._batched_seq_map().n_seq_max)
        return _RowGather(layer * int(m.n_ctx) * sequences, layer, sequences)

    def _kv_preflight(self) -> None:
        """Refuse an arithmetically-impossible swa_full KV allocation BEFORE
        touching Metal. Three hard reboots (2026-07-24) were precomputable
        from the GGUF header; the memguard tripwire cannot outrace a
        hundreds-of-GB wiring burst, so the guard must run pre-allocation.
        Best-effort on header reads (never blocks a load on a read failure —
        only refuses on a CONFIRMED oversize).

        A load is checked against the memory its bytes live in
        (_preflight_placement, 2026-12-15): on unified memory, and wherever
        any layer stays on the CPU or no card can be read, the whole load
        against host RAM (the rule below, unchanged); on discrete cards that
        hold every layer, each card against its own memory and the host-side
        bytes against host RAM (_preflight_on_cards)."""
        import os

        m = self.config.model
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
        swa_full = m.swa_full
        # Expert tiers that cannot be sized are refused, not let through.
        self._moe_tiers()
        try:
            path = str(m.path)
            facts = gguf_sizes.header(path)
            per_tok = gguf_sizes.kv_bytes_per_token(facts)
            if not per_tok:
                return
            kv_bytes = per_tok * int(m.n_ctx)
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
            measured = m.kv_bytes_per_token_measured
            if measured:
                kv_bytes = int(measured) * int(m.n_ctx)
                log.info(
                    "🧮 KV preflight: using MEASURED %.2f MB/token (config) "
                    "instead of the %.2f MB/token header formula",
                    int(measured) / 1e6,
                    per_tok / 1e6,
                )
            split_count = facts["split_count"]
            weights_bytes = gguf_sizes.weights_bytes_total(path, split_count)
        except Exception:  # noqa: BLE001 — preflight must never block a load
            return
        placement = self._preflight_placement(facts)
        if m.moe_stream:
            try:
                kv_bytes, weights_bytes = self._stream_host_bytes(
                    m,
                    path,
                    split_count,
                    kv_bytes,
                    weights_bytes,
                    on_host=not placement.cards,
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
        cfg_budget = m.kv_preflight_gb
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
        # gguf_sizes.weights_bytes_total deliberately EXCLUDES a sibling mmproj
        # (see its docstring — a directory glob there would silently add ~8GB
        # to a budget measured in single-digit GB of headroom). That exclusion
        # is correct for a text-only load and must stay, so the projector is
        # added HERE instead, where we know we are actually going to load it.
        # Step-3.7's projector is 7.92GB, so under-counting is not academic.
        # EVERY COPY: one projector upload per encoder (the head-image
        # encoder, and the batched encoder pool one a member). An image's cells
        # are the text KV above. Priced by the one function the memory governor
        # prices with (core/resident_models.vision_cost): a preflight that
        # priced one copy approved paddle's pool of 4 at "1.49GB OK" and then
        # OOMed the process while building it. (Until 2026-12-21 each private
        # vision context's KV was priced here too.)
        vision_bytes = 0
        if self.config.model.mmproj_path:
            from core.resident_models import vision_copies, vision_cost

            vision_bytes = vision_cost(self.config).total
            copies = vision_copies(self.config)

        total_gb = (kv_bytes + weights_bytes + vision_bytes) / 1e9
        if vision_bytes:
            log.info(
                "👁  Vision adds %.2fGB to the preflight (%d projector copies)",
                vision_bytes / 1e9,
                copies.at_load + copies.lazy,
            )

        # THE ROW GATHER (2026-12-31, _row_gather_bytes): held to the same
        # budget, and on a probe-verified context too, whose measurement says
        # nothing of it: the probe ran before llama.cpp had the gather, or at
        # another seat count.
        gather = self._row_gather_bytes(facts)

        def refuse_the_gather() -> None:
            needs = total_gb + gather.bytes / 1e9
            if not gather.bytes or needs <= budget_gb:
                return
            others = f"{kv_bytes / 1e9:.1f}GB KV + {weights_bytes / 1e9:.1f}GB weights"
            if vision_bytes:
                others += f" + {vision_bytes / 1e9:.1f}GB vision"
            raise RuntimeError(
                f"KV preflight REFUSED: llama.cpp's row gather (kv_rows) reserves "
                f"{gather.bytes / 1e9:.1f}GB here, {gather.layer_bytes:,} bytes (one "
                f"layer's K and V) for each of {int(m.n_ctx):,} cells for each of "
                f"{gather.sequences} sequences; with {others} that is {needs:.1f}GB > "
                f"{budget_gb:.1f}GB (physical {physical_gb:.1f}GB). An allocation past "
                f"physical memory hard-reboots this machine. Set model.kv_rows: false "
                f"in {m.name}'s config, which reserves none of it, or serve fewer "
                f"sequences: resources.max_concurrent_requests ({self._pool_size} now)."
            )

        # ── A PROBE-VERIFIED CEILING OUTRANKS THE ARITHMETIC ─────────
        # This n_ctx has been observed to load AND decode on this machine, so a
        # formula that says otherwise is wrong about the formula, not about the
        # machine. Bound to the weights it was measured against: a requant
        # invalidates the measurement and drops us back to the estimate, and
        # so does a ceiling that records no weights at all (bound to nothing,
        # it describes no file; until 2026-12-20 it skipped the preflight
        # outright, qwen3.8-27b's Q6_K figure under its Q8_0 and IQ4_XS).
        verified = m.probe_verified_n_ctx
        verified_w = m.probe_verified_weights_bytes
        if verified and m.n_ctx <= int(verified):
            if verified_w is None:
                log.warning(
                    "⚠️ probe_verified_n_ctx %d records no weights "
                    "(probe_verified_weights_bytes null), so it verifies no "
                    "file: the formula decides. Re-run `--probe-context %s` "
                    "to verify these weights.",
                    int(verified),
                    m.name,
                )
            elif abs(int(verified_w) - weights_bytes) > 1_000_000:
                log.warning(
                    "⚠️ probe verification for n_ctx<=%d is STALE — weights are "
                    "%.1fGB now, %.1fGB when measured. Falling back to the "
                    "formula; re-run `--probe-context %s` to re-verify.",
                    int(verified),
                    weights_bytes / 1e9,
                    int(verified_w) / 1e9,
                    m.name,
                )
            else:
                refuse_the_gather()
                log.info(
                    "🧮 KV preflight: n_ctx=%d is within the PROBE-VERIFIED "
                    "ceiling %d (measured to load and decode on this machine) "
                    "— arithmetic estimate %.1fGB not enforced",
                    m.n_ctx,
                    int(verified),
                    total_gb,
                )
                return

        measured = m.kv_bytes_per_token_measured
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
        if placement.cards:
            self._preflight_on_cards(
                placement.cards,
                kv_bytes + weights_bytes + vision_bytes,
                budget_gb,
                physical_gb,
                clamped,
                basis,
                hint,
            )
            return
        if total_gb > budget_gb:
            raise RuntimeError(
                f"KV preflight REFUSED: n_ctx={m.n_ctx} needs "
                f"{kv_bytes / 1e9:.1f}GB KV + {weights_bytes / 1e9:.1f}GB "
                f"weights = {total_gb:.1f}GB > {budget_gb:.1f}GB "
                f"(physical {physical_gb:.1f}GB"
                f"{', budget CLAMPED to the physical ceiling' if clamped else ''})"
                f", computed from {basis}. An allocation past physical memory "
                f"hard-reboots this machine before any error code is returned "
                f"(measured 2026-07-29 at 4.6% over). Shrink n_ctx.{hint}"
                f"{placement.note}"
            )
        refuse_the_gather()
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
        min(pool allocation n_ctx, trained range model_max_context)."""
        return self.config.model.stream_context_limit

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
        if self._shut_down.is_set():
            # The seat went with the engine (an unload, a swap, a stop): there
            # is no sequence to clear and no queue to put it on. Until
            # 2026-12-21 each request the shutdown cut short logged a WARNING
            # here ("seat clear failed on release").
            seat._leased_at = None
            self._checked_out = max(0, self._checked_out - 1)
            return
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
    # Generation
    # ------------------------------------------------------------------

    def _build_generate_kwargs(self, temperature: float) -> dict:
        """The sampler settings of one generation, keyed by ouro's
        SamplingParams field names, which are the config's own: the request's
        ``temp`` and the config's generation settings.
        ``inference.batched_engine.build_sampling_params`` builds the
        SamplingParams from it, for the engine's streams and the private
        generation loop alike; ``max_tokens`` and stops are the callers' own
        loops."""
        gen = self.config.generation
        kwargs: dict[str, Any] = {
            "temp": float(temperature),
            "top_p": gen.top_p,
            "top_k": gen.top_k,
            "min_p": gen.min_p,
            "presence_penalty": gen.presence_penalty,
            "repeat_penalty": gen.repeat_penalty,
            "penalty_freq": gen.penalty_freq,
        }
        # The penalties' lookback window; unset (or 0) keeps the sampler's own.
        if gen.penalty_last_n:
            kwargs["penalty_last_n"] = gen.penalty_last_n
        # DRY's settings reach the sampler only while DRY is on.
        if gen.dry_multiplier > 0:
            kwargs.update(
                dry_multiplier=gen.dry_multiplier,
                dry_base=gen.dry_base,
                dry_allowed_length=gen.dry_allowed_length,
                dry_penalty_last_n=gen.dry_penalty_last_n,
            )
        if gen.logit_bias:
            kwargs["logit_bias"] = dict(gen.logit_bias)
        return kwargs

    def generate_sync(
        self,
        instance: Any,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        options: GenerateOptions = GenerateOptions(),
    ) -> str:
        """Synchronous text generation (delegates to streaming impl)."""
        parts: List[str] = []
        for chunk in self.generate_stream_sync(
            instance, prompt_tokens, max_tokens, temperature, options
        ):
            parts.append(chunk)
        return "".join(parts)

    def _peek_open(self, options: GenerateOptions) -> Any:
        """Register a generation's live text with the peek registry
        (core/peek.py). Never raises: peek is telemetry.

        The split hint is the one the completion path hands the FSM at the end
        (``prefills_think_opener`` at the request's effort, the one its prompt
        was rendered at). Session turns get None (the FSM infers): their flag
        lives in the session layer."""
        try:
            from core.peek import get_registry

            family = self.config.model.family
            prefilled = None
            if not options.session:
                try:
                    from formats.registry import get_renderer

                    # bound to THIS backend's config (D14, 2026-12-04): the hint
                    # must agree with the gate the request was rendered under
                    prefilled = bool(
                        get_renderer(family)
                        .for_config(self.config.model)
                        .prefills_think_opener(options.effort)
                    )
                except Exception:  # noqa: BLE001 — no hint: the FSM infers
                    prefilled = None
            return get_registry().open(
                options.request_id, family=family, prefilled_think=prefilled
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
        options: GenerateOptions = GenerateOptions(),
    ) -> Iterator[str]:
        """Synchronous streaming text generation on a context of its own,
        outside the engine, registered with the peek registry as it streams.
        The generation itself is ``_generate_stream_sync_body`` (see its
        docstring). It was the private vision path's; since that path went
        (2026-12-21) nothing in production drives it, and the session-layer
        tests drive it as the engine stream's stand-in
        (tests/test_session_replay_invariant.py).

        This loop serves the options in ``PRIVATE_LOOP_FIELDS``; a request
        that sets any other (a head swap, a grammar, a ban sampler, sampler
        overrides, a flow key) is refused with ValueError before anything
        runs, rather than served without it."""
        from core.peek import CANCELLED, COMPLETED, FAILED, get_registry

        if self.config.generation.token_record:
            raise ValueError(
                "the private generation loop keeps no token record "
                "(generation.token_record): only the batched engine does"
            )
        unserved = [n for n in options.set_fields() if n not in PRIVATE_LOOP_FIELDS]
        if unserved:
            raise ValueError(
                f"the private generation loop does not serve {', '.join(unserved)}"
            )
        peek = get_registry()
        live = self._peek_open(options)
        end = CANCELLED
        inner = self._generate_stream_sync_body(
            instance, prompt_tokens, max_tokens, temperature, options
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
        options: GenerateOptions,
    ) -> Iterator[str]:
        """Synchronous streaming text generation.

        Args:
            instance: Pre-acquired backend instance.
            prompt_tokens: Tokenized prompt (static + dynamic).
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            options: The request's options (``generate_stream_sync`` has
                refused any this loop does not serve). ``stop_texts`` None
                uses ``renderer.stop_tokens()`` in completion mode; a session
                turn passes ``renderer.stop_tokens(mode="session")``.

        Generates with ``OuroLlama.generate()``, which appends after the
        context's ledger, so nothing already in the KV is evaluated again.
        Only the *dynamic*
        portion of the prompt (user message, chat template) is
        evaluated — the static knowledge tokens are already in the
        KV cache when ``static_in_prompt`` says the prompt carries them.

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

        # The whole prompt is evaluated: nothing of it sits in the KV ahead of
        # it. ``static_in_prompt`` False (the session tests that drive this
        # loop; the private vision path's until 2026-12-21) means the prompt is
        # appended after what the context already holds, so the KV base is its
        # current occupancy; True counts from an empty context.
        static_in_prompt = options.static_in_prompt
        dynamic_tokens = list(prompt_tokens)

        # Context-window guard.
        kv_base = 0 if static_in_prompt else int(getattr(instance, "n_tokens", 0) or 0)
        total_ctx_used = kv_base + len(dynamic_tokens)
        if total_ctx_used >= instance._n_ctx:
            tracker.finish()
            raise PromptTooLarge(
                f"Prompt ({total_ctx_used} tokens) exceeds context "
                f"window ({instance._n_ctx})",
                scope="window",
                prompt_tokens=total_ctx_used,
                limit=instance._n_ctx,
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
            request_id=options.request_id,
            prompt_tokens=len(prompt_tokens),
        )
        log.info(
            "🔧 generate_stream_sync: dynamic=%d tok, total_ctx=%d/%d, max_gen=%d%s",
            len(dynamic_tokens),
            total_ctx_used,
            instance._n_ctx,
            effective_max,
            " (buffered)" if buffer_mode else "",
        )

        gen_kwargs = self._build_generate_kwargs(temperature)
        # The temperature this generation ACTUALLY samples at — after the
        # caller's floors and any override. LLMVP owns the model's parameters;
        # clients only request, so this is what the response reports back.
        instance._last_temperature = gen_kwargs["temp"]
        from formats.registry import get_renderer
        from inference.batched_engine import build_sampling_params

        # The caller's stops when it gives them, else the renderer's
        # completion-mode stops.
        if options.stop_texts is not None:
            stop_texts = list(options.stop_texts)
        else:
            stop_texts = get_renderer(self.config.model.family).stop_tokens()

        # Final-channel completion detector (session turns, for a format whose
        # traits set session_final_channel_stop: Harmony). Harmony converts the
        # <|return|> terminator to the history-form <|end|> once a turn ages
        # into the KV, so a deep session never sees <|return|> and the model
        # closes its answer with <|end|> and keeps generating (the astropy-2
        # runaway). A stateless stop can't distinguish that close from the
        # legal analysis→final reopen; this stateful detector terminates the
        # turn when a NON-EMPTY final message closes. Off for completions (a
        # single final is the whole answer, and <|return|> fires normally) and
        # for the other families (their gen_stop has no history-form collision).
        from inference.final_channel_stop import session_stop

        final_stop = session_stop(self.config.model.family) if options.session else None
        completion_tokens: List[int] = []
        is_first_token = True

        gen_cfg = self.config.generation
        guard = self._repetition_guard()

        # Long-cycle guard + abnormal-exit capture (runaway_capture.py).
        # The RepetitionGuard sees 8-token cycles; paragraph-scale loops
        # sail under it (live: 130k-token menu runaways, text discarded).
        from inference import runaway_capture

        long_cycle_on = gen_cfg.long_cycle_guard_enabled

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
            capture_dir=self.config.logging.directory,
            capture_meta=lambda: build_capture_meta(
                instance, options.request_id, temperature, prompt_tokens
            ),
        )

        # Set when this generation ends for a known reason (normal stop,
        # degeneracy, long-cycle). Left None across an abnormal exit —
        # GeneratorExit from an abandoned consumer, i.e. the agent-side
        # watchdog cancelling a runaway — where the finally captures the
        # partial text instead of discarding the evidence.
        gen_end_reason: Optional[str] = None
        hit_cap = False  # stopped by effective_max (not EOG / stop-text)

        # KV position where generation begins: generate() evals dynamic_tokens
        # at [n_tokens, n_tokens+len), then samples from there.
        gen_start_pos = instance.n_tokens + len(dynamic_tokens)

        try:
            params = build_sampling_params(
                gen_kwargs,
                seed=None,
                fallback_seed=instance._seed,
            )
            for token in instance.generate(dynamic_tokens, params):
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
            # computed): kv_base = KV the model did not prefill (the context's
            # occupancy before this request); dynamic_tokens = tokens prefilled.
            # cache_hit: more than the default head was skipped.
            instance._last_kv_base = int(kv_base)
            instance._last_dynamic_len = int(len(dynamic_tokens))
            instance._last_cache_hit = int(kv_base) > self._resident_static_len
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
        options: GenerateOptions = GenerateOptions(),
    ) -> str:
        """Asynchronous text generation on the batched engine (_batched_stream).

        The async wrappers are the only sanctioned serving entry points:
        they hold generation_guard, whose count a refresh drain waits on.
        (generate_sync / generate_stream_sync drive a context directly,
        outside the engine: no production caller since the private vision
        path went, 2026-12-21.)

        ``options.nested_guard`` marks a call made from inside an enclosing
        generation_guard (session_turn) — the guard then only balances the
        counter instead of re-waiting the gates.
        """
        async with self.generation_guard(nested=options.nested_guard, stream=True):
            self._h_requests_since_refresh += 1  # drives the periodic context refresh
            self._last_request_monotonic = (
                time.monotonic()
            )  # the refresh's quiet period
            parts: List[str] = []
            agen = self._batched_stream(
                instance, prompt_tokens, max_tokens, temperature, options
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
                # skip it (close before release).
                with anyio.CancelScope(shield=True):
                    await agen.aclose()
            return "".join(parts)

    async def generate_stream_async(
        self,
        instance: Any,
        prompt_tokens: List[int],
        max_tokens: int,
        temperature: float,
        options: GenerateOptions = GenerateOptions(),
    ) -> AsyncGenerator[str, None]:
        """Asynchronous streaming text generation on the batched engine.

        Holds generation_guard for the stream's lifetime. If a consumer
        abandons the stream (agent-side watchdog cancel, disconnect), the
        finally runs _batched_stream's own finally at once (shielded), so
        the engine retires the stream instead of decoding into a dead
        bridge.

        ``options.nested_guard``: see generate_async.
        """
        async with self.generation_guard(nested=options.nested_guard, stream=True):
            self._h_requests_since_refresh += 1  # drives the periodic context refresh
            self._last_request_monotonic = (
                time.monotonic()
            )  # the refresh's quiet period
            agen = self._batched_stream(
                instance, prompt_tokens, max_tokens, temperature, options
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
        options: GenerateOptions,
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

        # Refused before anything is done for the request. A model that is not
        # streamed routes exactly whatever is asked: nothing to refuse, and the
        # reply's lean is null.
        lean = (
            self._routing_lean.resolve(options.lean)
            if self._routing_lean is not None
            else None
        )
        static_in_prompt = options.static_in_prompt
        # Stateless flow cache under batched (2026-07-30; was a documented
        # pool-only deferral). HIT = install the pinned [static + flow head]
        # onto this fresh seat and prefill only the tail; MISS = request a
        # BUILD — this stream prefills [head + tail] normally and, on a NORMAL
        # completion, the decode thread range-copies [0, prefix_len) onto the
        # flow band. Measured payout on glm (pool, same mechanism):
        # 3.51s/call = 49% of prefill at realistic head sizes.
        flow_key = options.flow_key
        flow_prefix_len = options.flow_prefix_len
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
        # penalty + a widened window), in SamplingParams' field names, merged
        # over the config's settings below. Only session turns send them.
        _sampling_overrides = options.sampling_overrides

        # Per-request reasoning effort for STATELESS completions. Session
        # turns never carry one. Precondition: a fresh seat (only its head in
        # KV — the same contract the static split below already assumes).
        # Install head + swap prompt head tokens together so the split stays
        # exact; restore the persona head afterward so the next request on
        # this seat sees its contract intact. Both are whole-seq forks, exact
        # on the restricted profile too (since 2026-12-15 its configs may set
        # the swap), and a fork takes a head of ANY length: the level's head
        # stands in the persona head's place, the request's tail is what the
        # prompt carries past the persona head, and the split moves to the
        # level head's end (the install sets the seat's static_len). Until
        # 2026-12-29 the pinned head was taken at the seat's own length only
        # and any other left the request on the default head in silence
        # (Kimi K3.1: 1,842 tokens with thinking off, 1,910 at low).
        _effort = options.effort
        _restore_head = None
        if flow_hit and _effort is not None:
            # The reasoning head-swap is refused under a pinned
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
                and int(seat.n_tokens or 0) == int(seat.static_len)
                and len(prompt_tokens) >= seat.static_len
            ):
                _tail = list(prompt_tokens[int(seat.static_len) :])
                self._engine.install_head_sync(seat, _level_head)
                prompt_tokens = list(_level_head.tokens) + _tail
                _restore_head = _persona_head
                self._h_reasoning_installs += 1
                log.info(
                    "🧠 completion head-swap → %s (seat seq %d, batched)",
                    _level,
                    seat.seq,
                )
            elif (
                self._reasoning_head_swap
                and static_in_prompt
                and _level_head is None
                and _point.think
                and _persona_head is not None
                and int(seat.n_tokens or 0) == int(seat.static_len)
                and len(prompt_tokens) >= seat.static_len
            ):
                # No head is pinned for this line (a value inside a native
                # range; a cache with no reasoning band): the seat, which holds
                # no body, READS the head at that level. It is emptied, the
                # stream prefills [the level's head][the request's own tokens]
                # from position 0, and the persona head is forked back
                # afterwards. Exact, at the price of reading the head (on
                # DeepSeek-V4.1-Flash-1214, 1,900 tokens: about 20 s).
                # A point that does not think keeps the head it has, with its
                # gate closed, as it does without the swap.
                from inference.batched_engine import PersonaHead

                _persona = getattr(seat, "persona", "default")
                _read = list(self._level_head(_persona, _point).tokens)
                _tail = list(prompt_tokens[int(seat.static_len) :])
                self._engine.install_head_sync(
                    seat,
                    PersonaHead(
                        name=f"effort@{_point.at} (read)",
                        seq=-1,
                        tokens=[],
                        line=_point.line,
                    ),
                )
                prompt_tokens = _read + _tail
                _restore_head = _persona_head
                self._h_reasoning_head_reads += 1
                log.info(
                    "🧠 completion head read → %s (seat seq %d: no head is "
                    "pinned for it, %d tokens read with the request)",
                    _level,
                    seat.seq,
                    len(_read),
                )
            elif self._reasoning_head_swap and (
                _level_head is not None or _point.think
            ):
                # The model serves this level under a head of its own and the
                # request does not get it: said, never passed over.
                if not static_in_prompt:
                    _why = "the prompt does not carry the seat's head"
                elif _persona_head is None:
                    _why = "the seat's persona has no head to put back afterwards"
                elif int(seat.n_tokens or 0) != int(seat.static_len):
                    _why = (
                        f"the seat holds {int(seat.n_tokens or 0)} tokens, its "
                        f"head is {int(seat.static_len)}: a head goes on whole, "
                        "onto a seat that holds nothing above it"
                    )
                else:
                    _why = (
                        f"the prompt ({len(prompt_tokens)} tokens) is shorter "
                        f"than the seat's head ({int(seat.static_len)})"
                    )
                log.warning(
                    "🧠 completion %s NOT served under its level's head: %s. It "
                    "runs on the head the seat holds (seat seq %d)",
                    _level,
                    _why,
                    seat.seq,
                )
            else:
                log.debug("completion %s: no head of its own to take", _level)

        if flow_hit:
            n_static = flow_prefix_len
        else:
            n_static = seat.static_len if static_in_prompt else 0
        if n_static > len(prompt_tokens):
            n_static = 0  # a prompt shorter than the head carries none of it
        dynamic_tokens = list(prompt_tokens[n_static:])
        kv_base = n_static if static_in_prompt else int(seat.n_tokens or 0)
        # The turn boundary counts in the prompt passed; the engine's, in the
        # dynamic tokens it prefills (it refuses an offset outside them).
        checkpoint_at = options.checkpoint_at
        if checkpoint_at is not None:
            checkpoint_at = int(checkpoint_at) - n_static

        if options.stop_texts is not None:
            stop_texts = list(options.stop_texts)
        else:
            stop_texts = get_renderer(self.config.model.family).stop_tokens()

        sampling_kwargs = self._build_generate_kwargs(temperature)
        if _sampling_overrides:
            sampling_kwargs.update(_sampling_overrides)
        # Think-hold: request-level close-tag ban for the first N tokens
        # (inference/think_hold.py). Consumed by _build_sampling_params as a
        # per-stream CustomSampler.
        if options.think_hold:
            sampling_kwargs["think_hold"] = dict(options.think_hold)
        # Think-shut, likewise (inference/think_shut.py).
        if options.think_shut:
            sampling_kwargs["think_shut"] = dict(options.think_shut)
        request_id = options.request_id

        tracker.start(request_id=request_id, prompt_tokens=len(prompt_tokens))
        bridge = OutputBridge(asyncio.get_running_loop())
        req = StreamRequest(
            prompt_tokens=dynamic_tokens,
            max_tokens=max_tokens,
            sampling_kwargs=sampling_kwargs,
            out=bridge,
            persona=getattr(seat, "persona", "default"),
            slot=seat,
            stop_texts=stop_texts,
            session_mode=options.session,
            grammar=options.grammar,
            request_id=request_id,
            temperature=temperature,
            kv_base=kv_base,
            flow_build=flow_build,
            flow_hit=flow_hit,
            flow_key=str(flow_key or "") if (flow_build or flow_hit) else "",
            checkpoint_at=checkpoint_at,
            asked_by=options.asked_by,
            lean=lean,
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
        # Peek's split hint reads the request's effort, the one its prompt was
        # RENDERED at (the head swap above may have refused it, but the
        # generation prompt already carries it).
        live = self._peek_open(options)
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

    def seat_counts(self) -> dict:
        """The seat queue's own numbers: ``pool_size`` (the seats),
        ``available_instances`` (idle ones) and ``checked_out``. Plain
        attribute reads, safe on the event loop; health reports them, and the
        Capacity type takes its seats from them (api/graphql_api.py
        _seated), for a hot secondary without the rest of
        get_health_status."""
        queue = self._pool_queue
        return {
            "pool_size": self._pool_size,
            "available_instances": queue.qsize() if queue is not None else 0,
            # A session pinned between turns holds its seat: checked out.
            "checked_out": self._checked_out,
        }

    def get_health_status(self) -> dict:
        """Get backend health status.

        Reports ``"initializing"`` before startup completes and ``"ok"``
        when fully operational. The pool-era fields keep their names and
        mean, under batched: ``pool_size`` the seats, ``available_instances``
        the idle seats, ``personas`` the idle seats under "default" (any seat
        serves any persona), ``instances`` the primary context's age.
        """
        ready = self._ready_event.is_set()
        queue = self._pool_queue
        seats = self.seat_counts()
        serving_since = self._serving_since

        if not ready:
            status = "initializing"
        else:
            status = "ok"

        now = time.monotonic()
        info = {
            "status": status,
            **seats,
            "personas": (
                {"default": seats["available_instances"]} if queue is not None else {}
            ),
            # Active GENERATIONS (GPU-busy), not checkouts — a session
            # pinned between turns shows in_flight 0 / checked_out 1.
            "in_flight": self._active_generations,
            "hybrid_model": self._is_hybrid,
            "instances": (
                [
                    {
                        "age_seconds": round(now - serving_since, 1),
                        "idle_seconds": round(now - serving_since, 1),
                        "warmup_seconds": 0.0,
                        "is_primary": True,
                    }
                ]
                if serving_since is not None
                else []
            ),
        }
        # The OTHER context limit (the swarm/model split): the per-stream
        # trained ceiling every single stream is bounded by.
        stream_lim = self._stream_ctx_limit()
        if stream_lim:
            info["model_max_context"] = stream_lim
        try:
            tiers = self._moe_tiers()  # the boot refused any other than these
            info["moe_tiers"] = tiers.health() if tiers is not None else None
        except Exception:  # noqa: BLE001 — health must never fail on telemetry
            log.warning("health: the expert tiers are unreadable", exc_info=True)
        if self._engine is not None:
            # Batched engine internals; a fatal latch flips overall status
            # so dashboards/soaks see the outage without new fields.
            engine_health = self._engine.health()
            info["batched_engine"] = engine_health
            # The KV token budget client-side admission gates size against
            # (the swarm pool-fit gate): the SHARED pool the engine admits
            # streams against, as the engine reports it. pool_size is the SEAT
            # count. Absent until the engine exists.
            info["kv_pool_tokens"] = engine_health.get("kv_pool_tokens")
            if engine_health.get("engine_fatal"):
                info["status"] = "error"
            if self._split_watch is not None:
                try:
                    info["split"] = self._split_watch.health()
                except Exception:  # noqa: BLE001 — health must never fail on telemetry
                    log.warning("health: the split is unreadable", exc_info=True)
            try:
                info["routing_lean"] = self._engine.lean_health()
            except Exception:  # noqa: BLE001 — as above
                log.warning("health: the lean is unreadable", exc_info=True)
            # SEAT INTEGRITY (2026-10-10): a doubly-issued seat ran 5.5 h
            # with health "ok". Refused clears and dropped stale releases
            # are its fingerprints -- both stay near zero on a sound pool.
            info["seat_clear_refusals"] = int(
                (engine_health or {}).get("clear_refusals") or 0
            )
            info["stale_seat_releases"] = self._h_stale_seat_releases
            info["duplicate_seat_requeues"] = self._h_duplicate_requeues
            # Turn checkpoints (inference/batched_engine.py): the spare band
            # and what became of each capture, for the session-history gate's
            # cost arm and the soak.
            for key in CHECKPOINT_HEALTH:
                info[key] = int((engine_health or {}).get(key) or 0)
        if self._token_records is not None:
            # what has accumulated: nothing deletes a sidecar (2026-12-25)
            info["token_records"] = self._token_records.stats()
        # The reasoning head swap (REASONING_HEAD_HEALTH), beside the turn
        # checkpoints: what a session's swaps did, and why a turn kept its head.
        info["reasoning_head_installs"] = self._h_reasoning_installs
        info["reasoning_head_splices"] = self._h_reasoning_splices
        info["reasoning_head_replays"] = self._h_reasoning_replays
        # read with a stateless request's own prompt, and read onto a sequence
        # by the engine (a session's first turn, a splice, a restore)
        info["reasoning_head_reads"] = self._h_reasoning_head_reads + (
            0 if self._engine is None else int(self._engine.h_head_reads)
        )
        for why, n in self._h_reasoning_kept.items():
            info[f"reasoning_head_kept_{why.value}"] = n
        counters = self._session_counters
        if counters is not None:
            # The session layer's: turns whose seat could not be put back to
            # the template's form, turns committed as decoded.
            try:
                info.update(counters())
            except Exception:  # noqa: BLE001 — health must never fail on telemetry
                pass
        stats = self._vision_batched_stats
        if stats:
            # health() is the free dict — NEVER capacity_fields() (a frozen
            # snapshot; an unknown key silently kills every publish).
            info["vision_batched"] = dict(stats)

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
        # flow_cache_entries = live flow pins on the batched band. The engine's
        # counters read 0 before the engine is built.
        eng = self._engine

        def _engine_count(name: str) -> int:
            return getattr(eng, name) if eng is not None else 0

        info["flow_cache_entries"] = len(eng._flow_pins) if eng is not None else 0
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
        info["flow_builds"] = _engine_count("h_flow_builds")
        info["flow_hits"] = _engine_count("h_flow_hits")
        info["flow_evicts"] = _engine_count("h_flow_evicts")
        info["runaway_captures"] = self._h_runaway_captures
        # Fatal decodes on the shared context and in the private generation
        # loop, the shared context's heals (the engine's rebuilds) and the
        # engine's heal-then-fail-again count. (Until 2026-12-21 the private
        # vision contexts' failures and replacements were counted here too.)
        info["decode_failures"] = self._h_decode_failures + _engine_count(
            "h_decode_failures"
        )
        info["unhealed_decode_failures"] = _engine_count("h_unhealed_decode_failures")
        info["unservable"] = self._unservable
        info["latch_heals"] = _engine_count("h_latch_heals")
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
            return self._primary_instance._model.tokenize(
                text.encode("utf-8"), add_special=False, parse_special=special
            )

        # Fallback: create temporary instance just for tokenization
        temp_inst = self._create_primary_instance()
        result = temp_inst._model.tokenize(
            text.encode("utf-8"), add_special=False, parse_special=special
        )
        del temp_inst
        return result

    def detokenize(self, tokens: List[int]) -> str:
        """Convert tokens back to text."""
        if self._primary_instance is not None:
            return self._primary_instance._model.detokenize(tokens)

        # Fallback: create temporary instance just for detokenization
        temp_inst = self._create_primary_instance()
        result = temp_inst._model.detokenize(tokens)
        del temp_inst
        return result
