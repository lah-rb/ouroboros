#!/usr/bin/env python3
"""
GraphQL API Module

Strawberry GraphQL application for the LLMvp server.
Provides queries, mutations, and subscriptions for LLM inference.
Uses shared inference logic from core.inference.
"""

import asyncio
import contextlib
import json
import logging
import os
import time
from typing import Any, AsyncGenerator, List, NewType, Optional

import strawberry
from strawberry.fastapi import GraphQLRouter
from strawberry.schema.config import StrawberryConfig
from strawberry.extensions import (
    DisableIntrospection,
    MaxAliasesLimiter,
    QueryDepthLimiter,
)
from strawberry.subscriptions import GRAPHQL_TRANSPORT_WS_PROTOCOL
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Local imports
from core.config import ActiveConfigView, get_config
from core.errors import CodedError, RetryShortly
from core.inference import (
    is_truncated,
    requested_temperature,
    resolve_max_tokens,
    run_completion,
    run_raw_completion,
    stream_completion,
    run_tool_completion,
    stream_tool_completion,
    get_health_status,
)
from core.routing_lean import lean_word, parse_lean
from inference.token_record import AskedBy, NoRecord
from core.lifecycle import initialize_server_async, shutdown_server_async
from core.session_manager import (
    SessionManager,
)

# The served config, read live: a snapshot here would outlive a model swap
# (the schema and app built below read it once, at import, as they should).
config = ActiveConfigView()
log = logging.getLogger("llm-mvp")

# --------------------------------------------------------------------
# 1️⃣ GraphQL Schema Types
# --------------------------------------------------------------------


@strawberry.type
class MachineGpu:
    """One GPU the server serves on, as ggml enumerates it."""

    name: str  # ggml's device name (CUDA0, MTL0): what main_gpu indexes
    description: str  # the product: "NVIDIA GeForce RTX 3090", "Apple M1 Ultra"
    total_mib: int  # its memory as ggml reports it (MiB: GraphQL's Int is 32-bit)


@strawberry.type
class Machine:
    """The machine this server serves on (resident_models.machine_report).
    A tier arm's record names it (2026-12-15, TIER_RUBRIC v2 §2). An empty
    ``gpus`` means the bundle could not enumerate, never that there is no GPU.
    """

    host: str
    unified_memory: bool
    host_memory_mib: int
    gpus: List[MachineGpu]


#: A streamed model's routing lean (core/routing_lean.py): logits, or "resident" (an expert that is not at hand is
#: never loaded). A string of digits is no lean: the number is.
RoutingLean = NewType("RoutingLean", object)
SCALARS = StrawberryConfig(
    scalar_map={
        RoutingLean: strawberry.scalar(
            name="RoutingLean",
            description='Logits (0: the model\'s own routing) or "resident".',
            parse_value=parse_lean,
            serialize=lean_word,
        )
    }
)


@strawberry.type
class LeanRun:
    """So many cells in a row, written at one lean; null: not known."""

    tokens: int
    lean: Optional[RoutingLean] = None


@strawberry.type
class LeanSeat:
    """One seat: the lean it generates at now (null: it does not), and the
    leans its cells were written at, from its head on."""

    seat: int
    cells: List[LeanRun]
    generating_at: Optional[RoutingLean] = None


@strawberry.type
class LeanHead:
    """A pinned head, and the leans its cells were written at."""

    name: str
    cells: List[LeanRun]


@strawberry.type
class RoutingLeanHealth:
    """A streamed model's routing lean (core/routing_lean.py)."""

    # in force: what the next decode runs at
    now: RoutingLean
    # what a request takes that states none (model.moe_stream_lean)
    config: RoutingLean
    changes: int
    # requests that wait for the streams of the lean in force to end
    waiting: int
    seats: List[LeanSeat]
    heads: List[LeanHead]
    # the most a request may state (model.moe_stream_lean_max); null: none may
    maximum: Optional[RoutingLean] = None
    # experts loaded since the model was; null on a bundle that cannot say
    loads: Optional[float] = None
    # whether a lean favours the member's experts; null without a split
    favours_member: Optional[bool] = None


def _lean_health(status: dict) -> Optional[RoutingLeanHealth]:
    """The health dict's lean block (BatchedEngine.lean_health)."""
    block = status.get("routing_lean")
    if block is None:
        return None

    def cells(of: dict) -> dict:
        return {**of, "cells": [LeanRun(**r._asdict()) for r in of["cells"]]}

    return RoutingLeanHealth(
        **{
            **block,
            "seats": [LeanSeat(**cells(s)) for s in block["seats"]],
            "heads": [LeanHead(**cells(h)) for h in block["heads"]],
        }
    )


@strawberry.type
class MoeTiersHealth:
    """Where a streamed model's routed experts live on this machine, slots a
    layer (inference/moe_tiers.py). A split's member holds others beside them
    (split.members.experts, in all layers together)."""

    # on the cards (model.moe_stream_slots)
    card_slots: int
    # in this machine's memory, evaluated by its CPU, and what they take of it
    # (model.moe_stream_host_gib, whole slots of it)
    host_slots: int
    host_gib: float
    # A CARD, not a layer: the pool a prompt's micro-batch is swept through
    # (model.moe_stream_prompt_slots); 0: it is read in waves over card_slots
    prompt_slots: int
    # the cards a layer's prompt sweep loads over, and how it adds the experts:
    # arriving or ordered (model.moe_stream_prompt_cards, _sum); 0 and null
    # without prompt slots
    prompt_cards: int
    # a layer's experts, and those a token uses
    experts: int
    experts_used: int
    prompt_sum: Optional[str] = None


def _tiers_health(status: dict) -> Optional[MoeTiersHealth]:
    """The health dict's tiers block; None for a model that states no tier."""
    block = status.get("moe_tiers")
    return MoeTiersHealth(**block) if block is not None else None


@strawberry.type
class SplitMemberHealth:
    """One member machine of a split model, as the loader's client sees it."""

    # the address it connects from (model.moe_stream_split_members)
    address: str
    # ready; lost or violation (terminal until a restart: the engine is parked)
    state: str
    # the loss in words: the kind, during what, after how long
    failure: Optional[str] = None
    # one layer's exchange, from its first byte sent to the reply's last
    round_trip_p50_ms: Optional[float] = None
    round_trip_p99_ms: Optional[float] = None
    requests: int = 0
    timeouts: int = 0
    # replies that took more than half the deadline
    near_deadline: int = 0
    # experts resident there
    experts: int = 0
    build: str = ""
    device: str = ""


@strawberry.type
class SplitFollowHealth:
    """The member's set following the session (model.moe_stream_split_follow;
    dev/moe_stream/split/FOLLOW.md, Health)."""

    # one-token passes between two rounds of swaps
    every: int
    # the placement's follow table as the loader read it (it is outside
    # placementHash)
    prior_sha256: str
    # the sequence that ran last and its one-token passes
    sequence: int
    tokens: int
    # experts the member holds for it that the placement does not give
    moved_now: int
    # experts exchanged, and the rounds that named any
    swaps: int
    commits: int
    # sequences begun from the placement; turns that moved the member to
    # another sequence's set; KV rewinds seen (the set is not rewound)
    starts: int
    switches: int
    rewinds: int
    # the decode waiting for the member's reads, and the member's time on them
    wait_ms_total: float
    wait_ms_max: float
    member_read_ms: float


@strawberry.type
class SplitHealth:
    """A model split across machines (model.moe_stream_split)."""

    mode: str
    # where this machine listens for its members
    listen: str
    deadline_ms: int
    placement_hash: str
    members: List[SplitMemberHealth]
    # null while the member's set is fixed
    follow: Optional[SplitFollowHealth] = None


def _split_health(status: dict) -> Optional[SplitHealth]:
    """The health dict's split block (inference/split_link.SplitWatch.health);
    None for a model that runs on this machine alone."""
    block = status.get("split")
    if block is None:
        return None
    members = [SplitMemberHealth(**m) for m in block["members"]]
    follow = block["follow"] and SplitFollowHealth(**block["follow"])
    return SplitHealth(**{**block, "members": members, "follow": follow})


@strawberry.type
class HealthStatus:
    """Health check response type."""

    status: str
    pool_size: int
    available_instances: int
    in_flight: int
    # Generation progress (for health polling by clients)
    generation_active: bool = False
    tokens_generated: int = 0
    elapsed_seconds: Optional[float] = None
    seconds_since_last_token: Optional[float] = None
    # Diagnostic phase tracking
    generation_phase: str = "idle"  # idle, eval, generating, complete
    prompt_tokens: int = 0
    eval_duration: Optional[float] = None
    # Advisory worst-case eval estimate for the in-flight prompt, from
    # server-side measured cold-prefill rate (boot static eval seed + observed
    # minimums). Lets clients size stuck-eval timeouts without hardcoding
    # per-model speed knowledge; honoring it is the client's choice.
    expected_eval_seconds: Optional[float] = None
    # Deep-health: long-run degradation signals (pass 1). Memory residency
    # catches the Apple-Silicon unified-memory KV/weight eviction mode; the
    # flow-cache churn/fallback counters catch KV-cache instability under
    # pressure. All default-safe so a backend that omits them stays valid.
    mem_process_rss_mb: Optional[float] = None
    mem_system_used_percent: Optional[float] = None
    mem_system_available_mb: Optional[float] = None
    mem_system_wired_mb: Optional[float] = None
    # Rebuild memory black box (2026-08-03 swarm kill). The scalars above are
    # a spot reading; a context rebuild frees multi-GB of KV and immediately
    # allocates more, and the fatal transient lives inside that window. These
    # are sampled every 250ms FOR THE LIFE OF the rebuild, so a spike between
    # the free and the allocation cannot hide between two readings.
    # TOTAL is the measure, not wired (operator, 2026-08-03): on unified
    # memory the wired figure is bimodal and cache-inflated — four healthy
    # rebuilds read 112.5/117.0/112.6/114.2 GB with nothing wrong, so a
    # "limit breach" read into it is noise. Alarm on `rebuild_used_peak_max_mb`
    # (peak committed, total - available) climbing, and on
    # `rebuild_headroom_low_mb` (smallest floor seen) falling.
    rebuilds_recorded: int = 0
    rebuild_headroom_low_mb: Optional[float] = None
    rebuild_headroom_last_mb: Optional[float] = None
    rebuild_used_peak_mb: Optional[float] = None
    rebuild_used_peak_max_mb: Optional[float] = None
    rebuild_total_mb: Optional[float] = None
    flow_cache_entries: int = 0
    resident_active: bool = False
    # Which per-turn KV mechanism is ACTUALLY in use, and whether the arch could
    # host the flat one. `resident_active` alone cannot tell "never requested"
    # from "requested and denied", and only the second is a misconfiguration.
    # `session_can_shift` is None when the question could not be put — never
    # collapse that to False, which would read as a measured "this arch cannot".
    session_strategy: str = ""
    session_can_shift: Optional[bool] = None
    resident_requested: bool = False
    # TRUE per-seq window (0 = undetermined). Equals n_ctx under kv_unified;
    # n_ctx/n_seq_max on a fragmented context — the number a client must size
    # per-stream work against, NOT n_ctx.
    n_ctx_seq: int = 0
    flow_builds: int = 0
    flow_hits: int = 0
    flow_evicts: int = 0
    runaway_captures: int = 0
    # In-process context-refresh telemetry: cumulative rebuilds + requests since the
    # last one. Drives/observes the periodic rot-clearing context rebuild.
    context_refreshes: int = 0
    requests_since_refresh: int = 0
    # Deferred proactive refreshes (busy at decision time) — a large value
    # with zero refreshes is the starvation signature (a refresh that never
    # finds the server idle; context_refresh_drain_s is the cure).
    refresh_deferred: int = 0
    # Rolling latency/throughput trend (pass 2). throughput_drift = recent
    # decode tps / warm baseline; well under 1.0 flags generation slowdown.
    trend_samples: int = 0
    decode_tps_recent: Optional[float] = None
    prefill_tps_recent: Optional[float] = None
    ttft_recent_s: Optional[float] = None
    decode_tps_baseline: Optional[float] = None
    throughput_drift: Optional[float] = None
    # KV-budget + seat accounting. kv_pool_tokens is the real token budget
    # (the batched engine's shared pool: the cells the seats share; None
    # until the engine exists)
    # — the field the swarm pool-fit gate sizes admission against; pool_size
    # above is only the SEAT count. checked_out vs in_flight separates
    # "seats held" from "GPU busy" (a leaked seat shows here); default-safe
    # for backends that omit them.
    kv_pool_tokens: Optional[int] = None
    # The OTHER context limit (the swarm/model split, 2026-07-24):
    # kv_pool_tokens is the SHARED cell allocation; model_max_context is the
    # trained per-stream ceiling no single prompt/session may exceed.
    model_max_context: Optional[int] = None
    checked_out: int = 0
    engine_active_streams: Optional[int] = None
    # WHOSE generation these numbers describe. The tracker is a singleton with
    # ONE status slot, so a client polling health has always been reading
    # "the current generation" with no way to tell whether that is its own.
    # A client whose request is queued behind someone else's would read the
    # OTHER request's token count and act on it — six requests were cancelled
    # that way in one run (2026-07-28), each reading an orphan's 52,120.
    # ``get_status()`` has always returned this; it was simply never exposed.
    # Empty string = no generation, or a path that does not use the tracker
    # (remote-provider passthrough) — clients must treat empty as "unknown",
    # never as "mine".
    request_id: str = ""
    # Whether the in-flight generation has closed its thinking block. Lets a
    # client tell 46k tokens of chain-of-thought from 46k tokens of answer
    # without parsing anything. Also already computed by ``get_status()``.
    thinking_complete: Optional[bool] = None
    # Decode health. unhealed_decode_failures counts fatal decodes that a
    # CONTEXT REBUILD DID NOT FIX — the signal separating a healable Metal
    # latch from a configuration that cannot decode at all, and a leading
    # indicator of machine-level memory failure: it appeared two context rungs
    # before a hard reboot on 2026-07-28, while the box was still healthy.
    # unservable means the backend has given up and is shutting down to release
    # its weights, which is the only action that protects the machine.
    decode_failures: int = 0
    unhealed_decode_failures: int = 0
    unservable: bool = False
    # A model split across machines: its members and their link. Null without a
    # split. A lost member parks the engine: status "error", capacity.serving
    # false, capacity.engineFatal naming the member and the reason.
    split: Optional[SplitHealth] = None
    # A streamed model's routing lean, and which cells were written at which.
    # Null for a model that is not streamed.
    routing_lean: Optional[RoutingLeanHealth] = None
    # null for a model whose config states neither a store nor prompt slots
    moe_tiers: Optional[MoeTiersHealth] = None
    # Seat integrity (2026-10-10): clears the engine refused because a live
    # stream held the seat, and releases dropped for that reason. A
    # doubly-issued seat shows as both climbing while status stays "ok".
    seat_clear_refusals: int = 0
    stale_seat_releases: int = 0
    # Requeues refused because the seat was in the pool already (2026-12-04).
    duplicate_seat_requeues: int = 0
    # Turn checkpoints (2026-12-14, inference/batched_engine.py TURN
    # CHECKPOINTS): the seats with a spare sequence, and what became of each
    # capture (captures = restores + restore failures + drops + armed); and
    # the session layer's turns whose seat could not be put back to the
    # template's form, and turns committed as decoded.
    checkpoint_spares: int = 0
    checkpoint_captures: int = 0
    checkpoint_restores: int = 0
    checkpoint_restore_failures: int = 0
    checkpoint_drops: int = 0
    # With a DFlash drafter (inference/batched_engine.py, TURN CHECKPOINTS,
    # "With a drafter"): rejected draft rows cut from a seat whose checkpoint
    # was armed, and of them in the seat's first decode after the copy.
    checkpoint_draft_cuts: int = 0
    checkpoint_copy_cuts: int = 0
    # A sliding-window model on full-size caches (inference/batched_engine.py,
    # A WINDOW LOST UNDER A CUT): cuts that found the seat's window given away,
    # each followed by a replay of its session, and flow prefixes not pinned
    # for it. 0 on a bundle whose llama.cpp keeps the cells under swa_full.
    window_losses: int = 0
    history_rollback_failures: int = 0
    history_raw_commits: int = 0
    # The reasoning head swap (2026-12-15, the backend's
    # REASONING_HEAD_HEALTH): a level's head installed whole (a session's turn
    # 0, a stateless completion, a restricted seat that held no body), spliced
    # under a session's body, and the turns that kept their head, by reason:
    # a point that does not think on a gated family (option (b), the design),
    # a head of another token length, no pinned head, a cache that copies whole
    # sequences only (no splice: Kimi K3.1's, 2026-12-29), a copy that did not
    # verify (the restricted profile's splice).
    reasoning_head_installs: int = 0
    reasoning_head_splices: int = 0
    reasoning_head_replays: int = 0
    # a level's head read by a seat that held no body (no head pinned for it)
    reasoning_head_reads: int = 0
    reasoning_head_kept_not_thinking: int = 0
    reasoning_head_kept_unequal_length: int = 0
    reasoning_head_kept_no_pin: int = 0
    reasoning_head_kept_no_band: int = 0
    reasoning_head_kept_no_splice: int = 0
    reasoning_head_kept_copy_failed: int = 0
    # Serving capacity — what a scheduler needs to decide whether work
    # FITS right now: the PRIMARY's (2026-12-21: it was whichever loaded
    # model's engine had published last). Optional so a client written
    # against a newer schema degrades to the flat fields above rather than
    # erroring.
    capacity: Optional["Capacity"] = None
    # The token records kept (generation.token_record); null where none are.
    token_records: Optional["TokenRecords"] = None

    @strawberry.field
    def unloaded_models(self) -> List[str]:
        """The models a deliberate unloadModel took down in this process and no
        loadModel has named since, sorted: the models query's "unloaded"
        entries, without its catalog scan, for the lane gate's poll
        (agent/effects/capacity.py, 2026-12-22)."""
        from core import resident_models

        return resident_models.unloaded_names()

    @strawberry.field
    def resident_capacity(self) -> List["Capacity"]:
        """Each hot secondary's capacity (loadModel), named by the name it was
        loaded under, in load order; ``capacity`` is the primary's alone. A
        resolver, so the health polls that do not name it do not read it."""
        return _resident_capacity()

    @strawberry.field
    def machine(self) -> Machine:
        """The machine this server serves on (2026-12-15: a tier arm's record
        names it). A resolver, so it runs only when a query names the field:
        it reads the GPU table, and the health polls never ask for it. A
        failure is the query's error, never a made-up machine."""
        from core import resident_models

        report = resident_models.machine_report()
        return Machine(
            host=report["host"],
            unified_memory=report["unified_memory"],
            host_memory_mib=report["host_memory_bytes"] // 2**20,
            gpus=[
                MachineGpu(
                    name=g["name"],
                    description=g["description"],
                    total_mib=g["total_bytes"] // 2**20,
                )
                for g in report["gpus"]
            ],
        )


@strawberry.type
class Capacity:
    """What the server can accept, at one instant.

    ONE TYPE, TWO DELIVERIES: this is what `Subscription.capacity` pushes
    and what `health { capacity }` returns, so the push and poll paths
    cannot drift into disagreeing about the same server.

    Every field is defaulted: a partially-initialized backend, or one
    whose engine is not batched, must still validate rather than fail the
    whole health query.

    SEATS AND CELLS ARE DIFFERENT LIMITS and a scheduler needs both.
    `seats_free` is concurrency (how many streams may run); `free_cells`
    is context (how much KV a new stream can claim). Work that fits one
    and not the other cannot be admitted. Note `free_cells` reflects
    ENTITLEMENT — the engine charges each live stream its full granted
    budget, not its current position — which is why an idle-looking
    server can still refuse a large request.
    """

    seq: int = 0
    # The model whose engine this describes, by the name requests reach it
    # by: health's capacity and the subscription's frames are the PRIMARY's,
    # named as the models query flags it active ("" when no pointer names
    # one); each residentCapacity entry is a hot secondary, named as loaded.
    model: str = ""
    # False while a context rebuild has the decode thread parked. A parked
    # engine still reports free cells; dispatching into it is the bug this
    # flag exists to prevent.
    serving: bool = True

    seats_total: int = 0
    seats_free: int = 0
    seats_checked_out: int = 0

    kv_pool_tokens: int = 0
    free_cells: int = 0
    live_occupancy: int = 0
    pinned_occupancy: int = 0
    pool_slack: int = 0
    min_admit_budget: int = 0
    n_ctx_seq: int = 0
    # The resident static prefix. Measured ~94% free (a static token costs
    # ~6% of a private one), so a client sizing a request should discount
    # it rather than counting it against free_cells.
    static_prefix_tokens: int = 0

    active_streams: int = 0
    waiting: int = 0
    prefill_budget: int = 0
    engine_steps: int = 0
    kv_pressure_events: int = 0
    kv_forced_windows: int = 0
    kv_evictions: int = 0
    decode_failures: int = 0
    engine_fatal: Optional[str] = None

    # -- batched vision phases (inference/vision_phases.py, 2026-10-06) --
    # Live requests in each phase now, and the phase counts integrated over
    # time (request-seconds): d(vision_*_s) / d(wall seconds) between two
    # reads is the AVERAGE number of requests in that phase over the window.
    vision_streams_cap: int = 0
    vision_requests: int = 0
    vision_sem_waiting: int = 0
    vision_seat_waiting: int = 0
    vision_encoder_waiting: int = 0
    vision_installing: int = 0
    vision_decoding: int = 0
    vision_sem_wait_s: float = 0.0
    vision_seat_wait_s: float = 0.0
    vision_encoder_wait_s: float = 0.0
    vision_install_s: float = 0.0
    vision_decode_s: float = 0.0


def _vision_phase_fields(backend) -> dict:
    """The Capacity type's vision fields for the model whose capacity it is,
    from that backend's own record (``vision_phases``): the primary's for
    health's capacity, each secondary's for its residentCapacity entry. Empty
    while no backend is up, for a model without a projector, or when the
    record is unreadable (health must never fail on telemetry)."""
    try:
        if backend is None:
            return {}
        mcfg = backend.config.model
        if not mcfg.mmproj_path:  # no projector: no vision
            return {}
        snap = backend.vision_phases.snapshot()
        live, secs = snap["live"], snap["seconds"]
        return {
            "vision_streams_cap": mcfg.vision_batched_max_streams,
            "vision_requests": int(snap["requests"]),
            "vision_sem_waiting": live["sem_wait"],
            "vision_seat_waiting": live["seat_wait"],
            "vision_encoder_waiting": live["encoder_wait"],
            "vision_installing": live["install"],
            "vision_decoding": live["decode"],
            "vision_sem_wait_s": round(secs["sem_wait"], 3),
            "vision_seat_wait_s": round(secs["seat_wait"], 3),
            "vision_encoder_wait_s": round(secs["encoder_wait"], 3),
            "vision_install_s": round(secs["install"], 3),
            "vision_decode_s": round(secs["decode"], 3),
        }
    except Exception:  # noqa: BLE001
        return {}


@strawberry.type
class TokenCount:
    """Exact token counts for texts, from the model's OWN tokenizer.

    WHY THIS IS A SERVER FIELD. Only the server knows how a model
    tokenizes: muse carries a 202,048-token vocabulary, paddle 103,424,
    and a client counting characters cannot bridge that (the standing
    estimate, chars x 13/40, is a fitted constant with no model in it).
    Sizing work against a guess means either over-reserving context — the
    pool is charged by ENTITLEMENT, so an over-estimate is capacity nobody
    can use — or under-reserving and being queued.

    Cheap by construction: tokenizing is a CPU string-to-ids pass with no
    prefill, no decode, and no GPU work, so a caller may ask before every
    dispatch. `model` selects a resident secondary; empty means the active
    model. `n_vocab` is returned so a caller can tell WHICH tokenizer
    answered — a count from the wrong model is worse than no count, and
    that exact confusion (muse's BOS fed through paddle's vocab) is on
    record.
    """

    counts: List[int] = strawberry.field(default_factory=list)
    total: int = 0
    model: str = ""
    n_vocab: int = 0
    error: str = ""
    # Which tokenizer answered: "active" (the primary), "resident" (a hot
    # secondary) or "vocab_only" (a catalog model that is NOT loaded, counted
    # with its own vocabulary and none of its weights).
    source: str = ""


#: Catalog configs counted without loading the model: name -> Config.
_VOCAB_ONLY_CFGS: dict = {}


def _vocab_only_config(name: str):
    """(Config, "") for a catalog model that is NOT loaded, so its tokens can be
    counted from its own GGUF vocabulary -- no weights, no GPU; else (None, why).

    Sizing work for a model before it is up (operator, 2026-10-14): the curator
    must know whether a doc fits the 262k qwen3-next seat while the Mac serves
    muse, and a char estimate passes table-heavy text at half its real cost.
    Measured: the vocab-only load takes ~0.7 s once (cached by model path in
    inference.tokenizer), adds 0 MiB of GPU once CUDA is up, and tokenizes
    1M chars in ~0.14 s. A model whose file is not on THIS host (a Mac-only
    GGUF) is counted by the host that has it."""
    if name in _VOCAB_ONLY_CFGS:
        return _VOCAB_ONLY_CFGS[name], ""
    try:
        from core.config import load_named_config

        cfg = load_named_config(name)
    except Exception:  # noqa: BLE001 -- unknown name or a broken config: no count
        return None, f"unknown model {name!r}"
    path = str(cfg.model.path)
    if not path or not os.path.exists(path):
        return None, f"model {name!r}: its file is not on this host ({path})"
    _VOCAB_ONLY_CFGS[name] = cfg
    return cfg, ""


# A text far larger than any real prompt is a mistake or an attack, not a
# sizing question. Tokenizing is cheap per byte but not free, and this
# runs on the serving loop.
_MAX_TOKENIZE_CHARS = 4_000_000


def _token_count(texts: List[str], model: str = "") -> TokenCount:
    """Count tokens for each text. Never raises — a sizing hint that can
    fail a caller is worse than one that degrades to an estimate."""
    try:
        total_chars = sum(len(t or "") for t in texts)
        if total_chars > _MAX_TOKENIZE_CHARS:
            return TokenCount(
                error=f"payload too large ({total_chars} chars)", model=model
            )
        cfg = get_config()
        source = "active"
        # The PRIMARY's own name counts with the primary (2026-10-05): only
        # residents were looked up, so a client naming the model a server is
        # serving -- the remote translate lane's route names it -- got
        # "unknown model" and sized its output from an estimate.
        if model and model != cfg.model.name:
            from core import resident_models

            entry = resident_models.get_resident(model)
            if entry is not None:
                cfg, source = getattr(entry, "config", cfg), "resident"
            else:
                cfg, why = _vocab_only_config(model)
                if cfg is None:
                    return TokenCount(error=why, model=model)
                source = "vocab_only"

        from inference.tokenizer import get_cached_tokenizer, tokenize_text

        tok = get_cached_tokenizer(cfg)
        counts = [len(tokenize_text(tok, t or "", add_bos=False)) for t in texts]
        n_vocab = 0
        try:
            n_vocab = int(tok.n_vocab)
        except Exception:  # noqa: BLE001 — provenance is a nicety, not the answer
            n_vocab = 0
        return TokenCount(
            counts=counts,
            total=sum(counts),
            model=model or cfg.model.name,
            n_vocab=n_vocab,
            source=source,
        )
    except Exception as e:  # noqa: BLE001
        log.warning("token_count failed: %s", e)
        return TokenCount(error=f"{type(e).__name__}: {e}"[:200], model=model)


def _primary_name() -> str:
    """The primary's name as the API gives it: the registry name the models
    query flags active (model_registry.active_name); "" when no pointer names
    one, where the models query flags none either."""
    from core import model_registry

    return model_registry.active_name() or ""


def _primary_capacity(snap) -> "Capacity":
    """The primary's snapshot as the Capacity type, named, with the primary's
    vision fields: what the subscription pushes and health's capacity reads."""
    from inference.backends.factory import get_backend

    return _capacity_from_snapshot(snap, get_backend(), _primary_name())


def _health_capacity(status: dict) -> Optional["Capacity"]:
    """The poll half of the capacity contract: the PRIMARY's, and only its.

    Reads the primary engine's last published snapshot (the same object the
    subscription pushes, so the two paths cannot disagree), then overlays the
    primary backend's AUTHORITATIVE seats (``status``, its health dict:
    _seated). Until 2026-12-21 every loaded model's engine published
    as the primary, and this read whichever had published last, unnamed. A
    hot secondary's capacity is health's residentCapacity. Returns None while
    the primary's engine has published nothing (none up yet, or mid-swap),
    which leaves the flat health fields as the client's fallback rather than
    inventing zeros that read as "server full".
    """
    try:
        from inference.capacity import BUS, PRIMARY

        snap = BUS.latest(PRIMARY)
        if snap is None:
            return None
        return _seated(_primary_capacity(snap), status)
    except Exception:  # noqa: BLE001 — health must never fail on telemetry
        log.warning("health: the primary's capacity is unreadable", exc_info=True)
        return None


def _seated(cap: "Capacity", seats: dict) -> "Capacity":
    """Overlay a backend's AUTHORITATIVE seat numbers (its seat_counts():
    ``available_instances`` is the queue a request must actually win to run,
    while the engine's view is derived from stream occupancy)."""
    avail = seats.get("available_instances")
    if isinstance(avail, int):
        cap.seats_free = avail
    pool = seats.get("pool_size")
    if isinstance(pool, int) and pool:
        cap.seats_total = pool
    checked = seats.get("checked_out")
    if isinstance(checked, int):
        cap.seats_checked_out = checked
    return cap


def _resident_capacity() -> List["Capacity"]:
    """Every hot secondary's capacity, named by the registry name it was
    loaded under, in load order, each from its own engine's snapshot with its
    own backend's seats and vision fields. A secondary whose engine has
    published nothing is left out; one whose read fails is left out and
    logged (health must never fail on telemetry)."""
    from core import resident_models
    from inference.capacity import BUS

    out = []
    for name, backend in resident_models.resident_backends():
        try:
            snap = BUS.latest(name)
            if snap is None:
                continue
            out.append(
                _seated(
                    _capacity_from_snapshot(snap, backend, name),
                    backend.seat_counts(),
                )
            )
        except Exception:  # noqa: BLE001 — see docstring
            log.warning("health: %s's capacity is unreadable", name, exc_info=True)
    return out


def _capacity_from_snapshot(snap, backend, model: str) -> "Capacity":
    """Map a CapacitySnapshot onto the GraphQL type, named ``model``, with
    ``backend``'s vision fields (the backend whose engine published it).

    Field-by-field rather than **asdict: the dataclass carries
    seats_by_persona (a dict, which has no scalar GraphQL mapping) and
    adding a field there must not silently change the wire schema.
    """
    return Capacity(
        seq=snap.seq,
        model=model,
        serving=snap.serving,
        seats_total=snap.seats_total,
        seats_free=snap.seats_free,
        seats_checked_out=snap.seats_checked_out,
        kv_pool_tokens=snap.kv_pool_tokens,
        free_cells=snap.free_cells,
        live_occupancy=snap.live_occupancy,
        pinned_occupancy=snap.pinned_occupancy,
        pool_slack=snap.pool_slack,
        min_admit_budget=snap.min_admit_budget,
        n_ctx_seq=snap.n_ctx_seq,
        static_prefix_tokens=snap.static_prefix_tokens,
        active_streams=snap.active_streams,
        waiting=snap.waiting,
        prefill_budget=snap.prefill_budget,
        engine_steps=snap.engine_steps,
        kv_pressure_events=snap.kv_pressure_events,
        kv_forced_windows=snap.kv_forced_windows,
        kv_evictions=snap.kv_evictions,
        decode_failures=snap.decode_failures,
        engine_fatal=snap.engine_fatal,
        **_vision_phase_fields(backend),
    )


@strawberry.type
class ThinkingResponse:
    """Chain-of-thought content from a thinking model.

    Available when the model family supports thinking (channel or inline-tag style).
    The thinking content is captured separately from the response
    and accessible through this dedicated endpoint.
    """

    request_id: str
    content: str
    complete: bool
    active: bool


@strawberry.type
class GenerationPeek:
    """What a generation has produced so far, split into thinking and answer.

    One row per generation in flight (and, on request, the last few that
    finished), from the peek registry (core/peek.py). The split is the
    completion path's own FSM, so a finished turn splits exactly as its
    response did. ``now`` is the phase of the latest text: thinking, answer,
    none (only delimiters so far), or unsplit (the labeller failed; the raw
    text is in ``answer``). ``state``: generating, completed, cancelled or
    failed. With ``tail`` the texts are cut to their last characters; the
    ``*Chars`` fields keep the full lengths.
    """

    request_id: str
    key: str
    state: str
    elapsed_seconds: float
    now: str
    thinking: str
    answer: str
    thinking_chars: int
    answer_chars: int
    raw_chars: int


@strawberry.type
class RunawayCaptureResponse:
    """Partial text of an aborted generation, looked up by request id.

    When a generation dies degenerate (long-cycle orbit, repetition
    guard) the server discards the stream but dumps the partial text to
    ``logs/runaway_captures/``. Only the error MESSAGE crosses the
    GraphQL boundary on the abort itself, so a client that wants the
    partial work back — e.g. the batch slicer salvaging marked FILE
    blocks from an orbit that completed its files before looping
    (bartowski laguna, 2026-08-02: all 8 files marked and complete in
    the first 42% of a 45k-token turn, discarded whole) — asks here
    with the correlation id it minted for the request.

    ``found=False`` means no capture matched: not every abort dumps
    (the dump is best-effort), and captures rotate.

    ``text`` is the whole raw stream, reasoning included: forensics.
    ``response_text`` is the part OUTSIDE the model's reasoning, and the only
    part a client may salvage work from (a code block in reasoning is a
    draft). Empty when the generation never left its reasoning; null when the
    server could not tell the two apart
    (``inference.runaway_capture.response_text``).
    """

    found: bool
    request_id: str
    reason: str
    text: str
    tokens_generated: int
    elided_bytes: int
    response_text: Optional[str] = None


#: Why a reply has no token record (inference/token_record.py NoRecord).
NoTokenRecord = strawberry.enum(NoRecord, name="NoTokenRecord")


@strawberry.type
class TokenRecord:
    """Where a generation's token record is: the exact token ids of the turn
    and, for each token written, the 20 most likely tokens the model gave there
    (llmvp/inference/token_record.py documents the layout and reads it).

    A FILE ON THE SERVING HOST: ``path`` means nothing elsewhere, and this API
    does not serve its bytes. ``tokens`` is the reply's generated count."""

    path: str
    sha256: str
    tokens: int


def _token_record(ref) -> Optional[TokenRecord]:
    return TokenRecord(**ref.as_dict()) if ref is not None else None


def _record_or_why(kept) -> dict:
    """A raw completion's third answer as its two fields: the reference, or
    why there is none."""
    if isinstance(kept, NoRecord):
        return {"no_token_record": kept}
    return {"token_record": _token_record(kept)}


@strawberry.type
class NotRecorded:
    """Requests with no token record, for one reason."""

    reason: NoTokenRecord
    requests: int


@strawberry.type
class TokenRecords:
    """The token records under this server's logging.directory: the files and
    bytes there and the day of the oldest (YYYYMMDD, null with no file), as
    found at boot plus those written since; the server deletes none
    (`ouroboros.py mission clean --delete` does, a mission at a time). And
    the requests this server kept no record of since boot, by reason. ``bytes``
    is a float: a GraphQL Int ends at 2 GB."""

    files: int
    bytes: float
    oldest: Optional[str] = None
    not_recorded: List[NotRecorded] = strawberry.field(default_factory=list)


def _token_records(stats: dict) -> TokenRecords:
    none = [
        NotRecorded(reason=NoRecord[name], requests=n)
        for name, n in sorted(stats["not_recorded"].items())
    ]
    return TokenRecords(**{**stats, "not_recorded": none})


@strawberry.type
class CompletionResponse:
    """Non-streaming completion response.

    ``truncated`` is a derived flag (core/inference.py is_truncated) — set
    when ``tokens_generated`` meets or exceeds the effective ``max_tokens``
    for the request (the caller's override if supplied, else the config
    default), or when the engine cut the generation below it. It signals that
    the model's output was cut off rather than ending on an EOS or stop
    sequence. A truncated response may contain a
    partially-completed reasoning chain, an unclosed channel/delimiter
    sequence, or silently empty content after FSM stripping.

    Callers log this for observability; they do not have to handle it
    specially. See the asymmetry fix in session_completion /
    session_turn (Apr 2026) — before that fix, session turns silently
    capped at 256 tokens regardless of the configured default, which
    produced silent empty responses on reasoning-heavy turns.
    """

    text: str
    tokens_generated: int
    finished: bool = True
    truncated: bool = False
    # Cache-aware token telemetry (read-only; 0 when not applicable). The
    # client requests these via the Completion / SessionCompletion queries and
    # folds them into the trace's finite token breakdown. generated_tokens is
    # the REAL completion count; cached_prefix = KV reused (skipped prefill);
    # fresh_prefill = tokens actually prefilled; cache_hit = flow-cache HIT.
    prompt_tokens: int = 0
    cached_prefix_tokens: int = 0
    fresh_prefill_tokens: int = 0
    generated_tokens: int = 0
    # Of generated_tokens, how many were chain-of-thought. Lets the trace split
    # decode cost into thinking vs the answer the flow actually consumes — the
    # distinction that matters on a heavy-thinking fleet, where one model can
    # spend 82% of its output on thought. 0 = UNKNOWN, not "no reasoning".
    reasoning_tokens: int = 0
    cache_hit: bool = False
    flow_key: str = ""
    # Precise phase timing (server-measured): prefill = prompt eval, decode =
    # generation. Lets the client trace split inference time per call.
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    # Session turns only (None / defaults on stateless completions). The id to
    # pass to rewindSessionTurn, and why generation stopped ("length" = budget
    # or context ceiling).
    session_turn_id: Optional[int] = None
    end_reason: str = ""
    # The sampling temperature the backend ACTUALLY used, after the global
    # floor, the session-depth floor and any degenerate-retry recipe. LLMVP
    # owns the model's parameters; a client only requests one, so this is the
    # number a client should record. None when the backend did not report it.
    temperature: Optional[float] = None
    # THE EFFORT LINE: the request's effort (None = it sent none) and the
    # point it was SERVED at — the resolved point's `at`, or the native value
    # inside a range. LLMVP owns the mapping, so this is the number to record.
    requested_effort: Optional[int] = None
    effort_point: Optional[int] = None
    # The routing lean it was SERVED at (core/routing_lean.py), the number to
    # record; null on a model that is not streamed.
    lean: Optional[RoutingLean] = None
    # Session turns only: the effort point whose system head the seat held
    # while the turn ran (the reasoning head swap, model.reasoning_head_swap;
    # 2026-12-15). With the swap it is the turn's own point unless the turn
    # kept its head (a point that does not think on a gated family, a head of
    # another length, a cache that takes no splice; health's
    # reasoningHeadKept* say why); without it, the
    # default_effort's point. None on stateless completions and where the
    # backend cannot say.
    head_effort_point: Optional[int] = None
    # Session turns of a model whose chat template drops an earlier turn's
    # reasoning (core/session_manager.py, THE TEMPLATE'S HISTORY): tokens of
    # this turn that left the session's history (its reasoning, and the
    # framing the template does not keep), and tokens of the turn's template
    # form that the next turn prefills. 0 for a turn kept whole, and for
    # stateless completions.
    history_tokens_dropped: int = 0
    history_replay_tokens: int = 0
    # The generation's token record (generation.token_record), a file on the
    # serving host, or why there is none (a tool reply's rounds have one each:
    # the tokenRecords query finds them by the request's id). An aborted
    # generation's comes in the error's extensions (``token_record``).
    token_record: Optional[TokenRecord] = None
    no_token_record: Optional[NoTokenRecord] = None


@strawberry.type
class RewindResult:
    """Outcome of rewindSessionTurn. ``reason``: rolled_back | history_truncated
    (replay without a checkpoint — the next turn replays) | already_absent
    (the turn was dropped at commit, or already rewound) | not_last_turn |
    in_flight | refused (a resident memory refused the tail removal)."""

    ok: bool
    reason: str
    turn_count: int
    tokens: int


@strawberry.type
class RawCompletionResponse:
    """Raw completion response — no delimiter stripping applied.

    Returns the full model output including channel markers, thinking
    text, and delimiter tokens. Used for training data collection
    and debugging delimiter parsing.
    """

    raw_text: str
    tokens_generated: int
    finished: bool = True
    # See CompletionResponse.
    requested_effort: Optional[int] = None
    effort_point: Optional[int] = None
    # The routing lean it was SERVED at (core/routing_lean.py), the number to
    # record; null on a model that is not streamed.
    lean: Optional[RoutingLean] = None
    token_record: Optional[TokenRecord] = None
    no_token_record: Optional[NoTokenRecord] = None


@strawberry.type
class CompletionChunk:
    """Streaming completion chunk."""

    text: str
    is_complete: bool
    # The closing chunk's alone: the reply's token record (see
    # CompletionResponse). Null on a tool stream: ask tokenRecords.
    token_record: Optional[TokenRecord] = None
    # A session turn's closing chunk: the routing lean it was served at. Any
    # other stream's is in its token record.
    lean: Optional[RoutingLean] = None


@strawberry.type
class VisionCompletionResponse:
    """Result of a vision completion.

    DELIBERATELY NARROWER than CompletionResponse. The vision path has no
    static prefix, no resident-seq cache and no flow cache, so cacheHit /
    cachedPrefixTokens / flowKey are omitted rather than reported as zeros —
    a zero there would read as a cache MISS, which is a different and false
    claim from "this path has no cache".
    """

    text: str
    generated_tokens: int = 0
    prompt_tokens: int = 0
    image_count: int = 0
    vision_model: str = ""
    handler: str = ""
    decode_ms: float = 0.0
    # See CompletionResponse. requested_effort is None when the request asked
    # for none; effort_point is then the default_effort's point (since
    # 2026-12-04), and 0 when the content channel was forced.
    requested_effort: Optional[int] = None
    effort_point: Optional[int] = None
    # The routing lean it was SERVED at (core/routing_lean.py), the number to
    # record; null on a model that is not streamed.
    lean: Optional[RoutingLean] = None
    # See CompletionResponse. An image's rows have no token id, so an image
    # request has the reason, never the reference.
    token_record: Optional[TokenRecord] = None
    no_token_record: Optional[NoTokenRecord] = None


@strawberry.input
class VisionImage:
    """One image: EITHER a base64 data URI or a local path.

    A path is only read when it resolves under model.vision_image_roots;
    remote URLs are refused rather than fetched (fetching caller-supplied URLs
    would be an SSRF primitive).
    """

    url: Optional[str] = strawberry.field(default=None)
    path: Optional[str] = strawberry.field(default=None)


@strawberry.input
class VisionCompletionRequest:
    """Input for a vision completion — images plus the text that asks about them."""

    prompt: str
    images: List[VisionImage]
    max_tokens: Optional[int] = strawberry.field(default=None)
    temperature: Optional[float] = strawberry.field(default=None)
    # Route to a HOT SECONDARY (loadModel) instead of the primary. None =
    # the primary, which is every pre-existing caller.
    model: Optional[str] = strawberry.field(default=None)
    # THE EFFORT LINE (2026-12-04, dev/effort_line/DESIGN.md): reasoning as
    # one integer, 0-100 (0 = no thinking wherever the model can switch it
    # off, 100 = its most). LLMVP maps it onto the family's own settings
    # (nearest point, ties to the higher; a native range such as
    # DeepSeek-V4.1's 1-100 serves the value itself). Validated 0-100.
    # Delivered as a system block rendered by the family's spec. Since
    # 2026-12-04 (dev/effort_line/QUESTIONS.md D1) the CALLER states the
    # effort it expects: None means the config's default_effort, as on the
    # text path; 0 means no thinking wherever the path can switch it off, so
    # a channel-thinking family (muse) gets its content channel forced -- what
    # the figure/OCR callers now send explicitly. A thinking point opens the
    # family's channel and `text` is the final channel only.
    # (inference/vision_batched.py resolve_vision_effort.)
    effort: Optional[int] = strawberry.field(default=None)
    # DEPRECATED alias (low/medium/high/xhigh/max, or a digit string): mapped
    # through formats.effort.LEGACY_NAMES; `effort` wins when both are set.
    reasoning: Optional[str] = strawberry.field(default=None)
    # THE ROUTING LEAN of a streamed model (core/routing_lean.py; 2026-12-25):
    # logits by which the router favours the experts already loaded, 0 (exact)
    # to the config's model.moe_stream_lean_max, or "resident". None = the
    # config's lean. Refused (LEAN_REFUSED) where the config does not allow it;
    # on a model that is not streamed routing is exact whatever is asked.
    lean: Optional[RoutingLean] = strawberry.field(default=None)


@strawberry.input(name="AskedBy")
class AskedByInput:
    """Whose generation a request is (inference/token_record.py AskedBy): the
    agent's mission, turn and step. It goes into the token record's header and
    its day's index, and nothing else reads it."""

    mission_id: str
    turn_id: str
    cycle: int = 0
    flow: str = ""
    step: str = ""


def _asked_by(request) -> Optional[AskedBy]:
    who = request.asked_by
    return AskedBy(**vars(who)) if who is not None else None


@strawberry.input
class CompletionRequest:
    """Input type for completion requests."""

    prompt: str
    max_tokens: Optional[int] = strawberry.field(default=None)
    temperature: Optional[float] = strawberry.field(default=None)
    grammar: Optional[str] = strawberry.field(default=None)
    # Per-flow KV cache (opt-in: config.model.flow_kv_cache). static_prefix is
    # the invariant head that leads `prompt`; flow_cache_key keys its pinned KV.
    static_prefix: Optional[str] = strawberry.field(default=None)
    flow_cache_key: Optional[str] = strawberry.field(default=None)
    # THE EFFORT LINE (2026-12-04, dev/effort_line/DESIGN.md): reasoning as
    # one integer, 0-100 (0 = no thinking wherever the model can switch it
    # off, 100 = its most). LLMVP maps it onto the family's own settings
    # (nearest point, ties to the higher; a native range such as
    # DeepSeek-V4.1's 1-100 serves the value itself). Validated 0-100.
    # Reaches the think gate in the prompt build and, for STATELESS
    # completions, the reasoning HEAD-SWAP — the pinned head of the resolved
    # point replaces the static head for this request only
    # (config.model.reasoning_head_swap; resident path). None -> the config's
    # default_effort. Ignored by the tool path (useTools), as reasoning was.
    effort: Optional[int] = strawberry.field(default=None)
    # DEPRECATED alias (low/medium/high/xhigh/max, or a digit string): mapped
    # through formats.effort.LEGACY_NAMES; `effort` wins when both are set.
    reasoning: Optional[str] = strawberry.field(default=None)
    # Registry model name to serve this request. None/active-local -> the
    # resident model as always. A REMOTE entry (provider yaml) -> its
    # adapter. An inactive local config -> error (swapModel first).
    model: Optional[str] = strawberry.field(default=None)
    # Caller-supplied correlation id, echoed back on the health endpoint as
    # ``request_id`` while this generation is in flight. Lets a polling client
    # tell ITS generation's numbers from whatever else the (single-slot)
    # tracker happens to be holding. None -> the tracker records "" and health
    # reports "unknown", exactly as before.
    request_id: Optional[str] = strawberry.field(default=None)
    # Whose generation it is, for its token record.
    asked_by: Optional[AskedByInput] = strawberry.field(default=None)
    # THE ROUTING LEAN of a streamed model (core/routing_lean.py; 2026-12-25):
    # logits by which the router favours the experts already loaded, 0 (exact)
    # to the config's model.moe_stream_lean_max, or "resident". None = the
    # config's lean. Refused (LEAN_REFUSED) where the config does not allow it;
    # on a model that is not streamed routing is exact whatever is asked.
    lean: Optional[RoutingLean] = strawberry.field(default=None)


@strawberry.type
class ToolInfo:
    """Metadata about a registered tool."""

    name: str
    description: str
    parameters_schema: str  # JSON string of the parameter schema


@strawberry.type
class ToolResult:
    """Result from executing a tool."""

    tool_name: str
    result: str  # JSON string of the tool output


# ── Session types ─────────────────────────────────────────────────


@strawberry.type
class SessionInfoGQL:
    """Returned when a memoryful session is created."""

    session_id: str
    ttl_seconds: int


@strawberry.input
class SessionConfig:
    """Configuration for a new memoryful session."""

    # Seconds a session may sit idle before it is ended. At least 1: a 0 read
    # as "the default" until 2026-12-14 and is refused now, like every 0 that
    # once meant the default.
    ttl_seconds: int = strawberry.field(default=300)
    # Accepted and not used: every session prefills its own preamble (the
    # session flow-fork that read them went with pool mode on 2026-12-11).
    flow_cache_key: Optional[str] = strawberry.field(default=None)
    static_prefix: Optional[str] = strawberry.field(default=None)
    # Fork this session from a pinned semi-permanent snapshot (sessionSnapshot
    # mutation): hot = ~zero prefill; cold/replay = re-prefill from the stored
    # token stream. Unknown key errors before any state is touched.
    from_snapshot: Optional[str] = strawberry.field(default=None)
    # The persona whose pinned head the session's seat forks (e.g. "user_sim"
    # for the simulated-user participant). Session-scoped — set at start,
    # never per-turn. None → the default persona.
    persona: Optional[str] = strawberry.field(default=None)


@strawberry.type
class SnapshotInfoGQL:
    """A pinned semi-permanent session snapshot."""

    key: str
    tokens: int
    resident: bool
    turn_count: int
    created_at: float


@strawberry.input
class SessionTurnRequest:
    """Input for a turn within a memoryful session."""

    session_id: str
    prompt: str
    max_tokens: Optional[int] = strawberry.field(default=None)
    temperature: Optional[float] = strawberry.field(default=None)
    grammar: Optional[str] = strawberry.field(default=None)
    # THE EFFORT LINE (2026-12-04, dev/effort_line/DESIGN.md): reasoning as
    # one integer, 0-100 (0 = no thinking wherever the model can switch it
    # off, 100 = its most). LLMVP maps it onto the family's own settings
    # (nearest point, ties to the higher; a native range such as
    # DeepSeek-V4.1's 1-100 serves the value itself). Validated 0-100.
    # THIS turn's think gate; and the reasoning HEAD-SWAP: at turn 0 of a
    # non-flow session it forks the resolved point's pinned system head onto
    # the live seq, later turns splice it (config.model.reasoning_head_swap).
    # None -> the config's default_effort, no swap. Streaming (sessionTurn)
    # and non-streaming (sessionCompletion) alike.
    effort: Optional[int] = strawberry.field(default=None)
    # DEPRECATED alias (low/medium/high/xhigh/max, or a digit string): mapped
    # through formats.effort.LEGACY_NAMES; `effort` wins when both are set.
    reasoning: Optional[str] = strawberry.field(default=None)
    # Whose turn it is, for its token record.
    asked_by: Optional[AskedByInput] = strawberry.field(default=None)
    # THE ROUTING LEAN of a streamed model (core/routing_lean.py; 2026-12-25):
    # logits by which the router favours the experts already loaded, 0 (exact)
    # to the config's model.moe_stream_lean_max, or "resident". None = the
    # config's lean. Refused (LEAN_REFUSED) where the config does not allow it;
    # on a model that is not streamed routing is exact whatever is asked.
    lean: Optional[RoutingLean] = strawberry.field(default=None)


@strawberry.type
class SessionEventGQL:
    """Push notification for session lifecycle events."""

    session_id: str
    event_type: str  # "expired" | "closed" | "error"
    message: str


# Global session manager — initialized at startup
_session_manager: Optional[SessionManager] = None


@strawberry.type
class ModelInfoGQL:
    """One registry entry: local (swappable) or remote (always available)."""

    name: str
    family: str
    model_path: str
    gguf_size_gb: float
    weights_present: bool
    active: bool
    provider: str = "local_llama"
    error: Optional[str] = None
    # Phase 2b residency (resident_models.residency, STATES). "active" is the
    # primary (swapModel's target); "hot" is a loaded SECONDARY servable by
    # name; "unloaded" is a secondary a deliberate unloadModel took down in this
    # process and no loadModel has named since (2026-12-22): a client that loads
    # models on its own initiative must refuse it, not load it back; "cold" is
    # catalog only (after a restart an unloaded model is cold again). Kept
    # distinct from `active` rather than folded into it, because the primary
    # and a secondary are reached through different machinery and a single
    # boolean would hide that.
    state: str = "cold"
    footprint_gb: float = 0.0


@strawberry.type
class ResidencyResult:
    """Outcome of loadModel / unloadModel."""

    ok: bool
    name: str
    state: str
    footprint_gb: float = 0.0
    resident_count: int = 0
    detail: str = ""


@strawberry.type
class SwapModelResult:
    """Outcome of a swapModel mutation (see core/model_swap.py)."""

    ok: bool
    name: str
    previous: str
    noop: bool = False
    rolled_back: bool = False
    drain_forced: bool = False
    expired_sessions: int = 0
    evicted_streams: int = 0
    teardown_ms: float = 0.0
    load_ms: float = 0.0
    total_ms: float = 0.0
    error: Optional[str] = None


def _get_session_manager() -> SessionManager:
    if _session_manager is None:
        raise RetryShortly("Session manager not initialized")
    return _session_manager


async def _run_retiring_on_disconnect(info, coro_factory, *, poll_s: float = 2.0):
    """Run a non-streaming completion; retire it server-side if the HTTP
    client disconnects mid-generation.

    THE GAP THIS CLOSES (Block E1, 2026-07-30): a POST client that abandons a
    non-streaming `completion` — agent watchdog cancel, client timeout, crash —
    was invisible to the server, which decoded to completion for nobody. E1
    demonstrated it at scale: a client timed out at 10 minutes and all 64
    abandoned generations ran to the end. The STREAMING path never had this
    gap (the consumer's cancellation reaches its shielded close-before-release
    finally); non-streaming just never LEARNED of the disconnect, because
    nothing polled for it.

    Mechanism: run the completion as a task, poll ``request.is_disconnected()``
    every ``poll_s`` seconds (2; tests shrink it), cancel on disconnect. The cancellation lands in machinery that
    is already built and battle-tested: generate_async's shielded
    ``agen.aclose()`` → the bridge's ``closed`` flag → the engine's
    ``_retire_abandoned`` at the next decode step.

    Without an HTTP request to poll (a direct call) the work runs unwatched.
    Session turns are excluded on purpose: cancelling mid-turn mutates live
    session KV, and an abandoned session is already reaped by TTL.
    """
    try:
        http_request = info.context.get("request")
    except Exception:  # noqa: BLE001 — context shape varies under test
        http_request = None
    if http_request is None:
        return await coro_factory()

    task = asyncio.create_task(coro_factory())
    try:
        while True:
            done, _ = await asyncio.wait({task}, timeout=poll_s)
            if done:
                return task.result()
            try:
                gone = await http_request.is_disconnected()
            except Exception:  # noqa: BLE001 — never let the poll kill the work
                gone = False
            if gone:
                log.warning(
                    "🔌 client disconnected mid-generation — retiring the "
                    "stream server-side (was: decode to completion for nobody)"
                )
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
                raise RuntimeError(
                    "client disconnected — generation retired server-side"
                )
    except asyncio.CancelledError:
        # OUR task was cancelled (server shutdown): take the work down with us.
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        raise


def _request_effort(request: Any) -> Optional[int]:
    """The request's effort: ``effort`` (validated 0-100), else the
    DEPRECATED ``reasoning`` alias through formats.effort.LEGACY_NAMES (a digit
    string parses as an effort); ``effort`` wins when both are set. Raises
    ValueError on an invalid value — the request's GraphQL error."""
    from formats.effort import request_effort

    return request_effort(
        getattr(request, "effort", None), getattr(request, "reasoning", None)
    )


async def _serve_remote_if_routed(
    request: CompletionRequest,
) -> Optional[CompletionResponse]:
    """Serve via a remote provider when request.model names a remote
    registry entry; None means "serve locally as always". Raises on an
    inactive local config or an unknown name (see core/remote_router).

    The request's effort (``_request_effort``, the same validation the
    resolvers run first) goes to the provider, which maps it to its native
    setting for this call (configs/boss/boss_reference.yaml); the response
    reports it and the point served, as a local one does."""
    from core.remote_router import remote_completion, resolve_route

    if resolve_route(request.model) is None:
        return None
    effort = _request_effort(request)
    # THE WHOLE PROMPT. `prompt` is the dynamic tail and `static_prefix` the
    # invariant head the local path prepends (core/inference.py's contract);
    # a remote model got the tail alone, so the escalate flow's boss consult
    # (boss_consult.yaml: its system_role is a cache: true section) reached
    # Sonnet without its role. A caller that already sent the head in
    # `prompt` is not doubled.
    prompt = request.prompt
    head = request.static_prefix or ""
    if head and not prompt.startswith(head):
        prompt = head + prompt
    r = await remote_completion(
        request.model,
        prompt,
        max_tokens=request.max_tokens,
        temperature=request.temperature,
        effort=effort,
    )
    return CompletionResponse(
        text=r.text,
        tokens_generated=r.output_tokens,
        finished=True,
        prompt_tokens=r.input_tokens,
        fresh_prefill_tokens=r.input_tokens,
        generated_tokens=r.output_tokens,
        requested_effort=effort,
        effort_point=getattr(r, "effort_point", None),
        no_token_record=NoRecord.REMOTE,
    )


# --------------------------------------------------------------------
# 2️⃣ GraphQL Resolvers
# --------------------------------------------------------------------


def _completion_response(outcome, max_tokens: Optional[int]) -> CompletionResponse:
    """A completion's GraphQL response from its CompletionOutcome. ``max_tokens``:
    the request's own (None = the config default), resolved here to derive
    ``truncated``."""
    return CompletionResponse(
        text=outcome.text,
        tokens_generated=outcome.tokens_generated,
        finished=True,
        truncated=is_truncated(
            outcome.tokens_generated,
            resolve_max_tokens(max_tokens),
            outcome.end_reason,
        ),
        prompt_tokens=outcome.prompt_tokens,
        cached_prefix_tokens=outcome.cached_prefix_tokens,
        fresh_prefill_tokens=outcome.fresh_prefill_tokens,
        generated_tokens=outcome.generated_tokens,
        reasoning_tokens=outcome.reasoning_tokens,
        cache_hit=outcome.cache_hit,
        flow_key=outcome.flow_key,
        prefill_ms=outcome.prefill_ms,
        decode_ms=outcome.decode_ms,
        temperature=outcome.temperature,
        requested_effort=getattr(outcome, "requested_effort", None),
        effort_point=getattr(outcome, "effort_point", None),
        lean=getattr(outcome, "lean", None),
        token_record=_token_record(outcome.token_record),
        no_token_record=outcome.no_token_record,
    )


@strawberry.type
class Query:
    """GraphQL Query resolvers."""

    @strawberry.field
    def token_count(self, texts: List[str], model: str = "") -> TokenCount:
        """Exact token counts, so callers can size work instead of guessing.

        The intended use is admission sizing: tokenize, add a margin for
        the chat template the renderer will wrap around the text, and
        reserve THAT rather than a character-derived estimate. Costs a
        CPU pass and no GPU time, so it is affordable before every
        dispatch — and it is the same question a swarm asks N times when
        it sizes a fan-out, which is why it takes a list.
        """
        return _token_count(list(texts or []), model)

    @strawberry.field
    def health(self) -> HealthStatus:
        """Health check endpoint.

        Includes generation progress information for health polling.
        Clients can monitor `tokens_generated` and `seconds_since_last_token`
        to distinguish active generation from stuck instances.
        """
        from core.generation_tracker import get_tracker

        status = get_health_status()
        tracker = get_tracker()
        tracker_status = tracker.get_status()
        trend_status = tracker.get_trend()
        # Flattened for GraphQL: the backend carries the full nested record
        # (marks, extremes, per-rebuild trend) — surface the scalars a poller
        # can alarm on. The full block stays in the backend dict for anything
        # reading it directly.
        _rebuild_mem = status.get("rebuild_memory") or {}

        return HealthStatus(
            status=status["status"],
            pool_size=status["pool_size"],
            available_instances=status["available_instances"],
            in_flight=status.get("in_flight", 0),
            generation_active=tracker_status.get("generation_active", False),
            tokens_generated=tracker_status.get("tokens_generated", 0),
            elapsed_seconds=tracker_status.get("elapsed_seconds"),
            seconds_since_last_token=tracker_status.get("seconds_since_last_token"),
            generation_phase=tracker_status.get("phase", "idle"),
            prompt_tokens=tracker_status.get("prompt_tokens", 0),
            eval_duration=tracker_status.get("eval_duration"),
            expected_eval_seconds=tracker_status.get("expected_eval_seconds"),
            decode_failures=status.get("decode_failures", 0),
            unhealed_decode_failures=status.get("unhealed_decode_failures", 0),
            unservable=bool(status.get("unservable", False)),
            split=_split_health(status),
            routing_lean=_lean_health(status),
            moe_tiers=_tiers_health(status),
            request_id=tracker_status.get("request_id", "") or "",
            thinking_complete=tracker_status.get("thinking_complete"),
            mem_process_rss_mb=status.get("mem_process_rss_mb"),
            mem_system_used_percent=status.get("mem_system_used_percent"),
            mem_system_available_mb=status.get("mem_system_available_mb"),
            mem_system_wired_mb=status.get("mem_system_wired_mb"),
            rebuilds_recorded=_rebuild_mem.get("rebuilds_recorded", 0),
            rebuild_headroom_low_mb=_rebuild_mem.get("headroom_low_mb_min"),
            rebuild_headroom_last_mb=(_rebuild_mem.get("last_rebuild") or {}).get(
                "headroom_low_mb"
            ),
            rebuild_used_peak_mb=(_rebuild_mem.get("last_rebuild") or {}).get(
                "used_peak_mb"
            ),
            rebuild_used_peak_max_mb=_rebuild_mem.get("used_peak_mb_max"),
            rebuild_total_mb=(_rebuild_mem.get("last_rebuild") or {}).get("total_mb"),
            flow_cache_entries=status.get("flow_cache_entries", 0),
            resident_active=status.get("resident_active", False),
            session_strategy=status.get("session_strategy", ""),
            session_can_shift=status.get("session_can_shift"),
            resident_requested=status.get("resident_requested", False),
            n_ctx_seq=status.get("n_ctx_seq", 0),
            flow_builds=status.get("flow_builds", 0),
            flow_hits=status.get("flow_hits", 0),
            flow_evicts=status.get("flow_evicts", 0),
            runaway_captures=status.get("runaway_captures", 0),
            context_refreshes=status.get("context_refreshes", 0),
            requests_since_refresh=status.get("requests_since_refresh", 0),
            refresh_deferred=status.get("refresh_deferred", 0),
            kv_pool_tokens=status.get("kv_pool_tokens"),
            model_max_context=status.get("model_max_context"),
            checked_out=status.get("checked_out", 0),
            engine_active_streams=(status.get("batched_engine") or {}).get(
                "active_streams"
            ),
            seat_clear_refusals=status.get("seat_clear_refusals", 0),
            stale_seat_releases=status.get("stale_seat_releases", 0),
            duplicate_seat_requeues=status.get("duplicate_seat_requeues", 0),
            **{
                k: int(status.get(k) or 0)
                for k in (
                    "checkpoint_spares",
                    "checkpoint_captures",
                    "checkpoint_restores",
                    "checkpoint_restore_failures",
                    "checkpoint_drops",
                    "checkpoint_draft_cuts",
                    "checkpoint_copy_cuts",
                    "window_losses",
                    "history_rollback_failures",
                    "history_raw_commits",
                    "reasoning_head_installs",
                    "reasoning_head_splices",
                    "reasoning_head_replays",
                    "reasoning_head_reads",
                    "reasoning_head_kept_not_thinking",
                    "reasoning_head_kept_unequal_length",
                    "reasoning_head_kept_no_pin",
                    "reasoning_head_kept_no_band",
                    "reasoning_head_kept_no_splice",
                    "reasoning_head_kept_copy_failed",
                )
            },
            capacity=_health_capacity(status),
            token_records=(
                _token_records(status["token_records"])
                if status.get("token_records")
                else None
            ),
            **{
                k: trend_status.get(k)
                for k in (
                    "trend_samples",
                    "decode_tps_recent",
                    "prefill_tps_recent",
                    "ttft_recent_s",
                    "decode_tps_baseline",
                    "throughput_drift",
                )
            },
        )

    @strawberry.field
    def thinking(self, request_id: Optional[str] = None) -> ThinkingResponse:
        """Access chain-of-thought content from a thinking model.

        Available when the model family uses thinking (channel or inline-tag).
        Returns the thinking content captured during generation, separate
        from the response body.

        Args:
            request_id: Optional correlation ID. If omitted, returns
                        thinking from the current or most recent generation.

        Returns:
            ThinkingResponse with the captured thinking content.
        """
        # Per-request and LIVE from the peek registry (the tracker's slot is
        # filled only at completion and blends concurrent streams); the
        # tracker answers only when the registry has nothing for the request.
        from core.peek import GENERATING, view

        rows = view(request_id or None, include_recent=True)
        if rows:
            live = [r for r in rows if r["state"] == GENERATING]
            # the newest in flight; else the newest finished (rows list the
            # finished ones newest first, after those in flight)
            row = live[-1] if live else rows[0]
            return ThinkingResponse(
                request_id=row["request_id"],
                content=row["thinking"],
                complete=row["state"] != GENERATING or row["now"] == "answer",
                active=row["state"] == GENERATING,
            )

        from core.generation_tracker import get_tracker

        data = get_tracker().get_thinking(request_id or "")
        return ThinkingResponse(
            request_id=data["request_id"],
            content=data["content"],
            complete=data["complete"],
            active=data["active"],
        )

    @strawberry.field
    def peek(
        self,
        request_id: Optional[str] = None,
        tail: Optional[int] = None,
        recent: bool = False,
    ) -> List[GenerationPeek]:
        """The text of generations in flight, split into thinking and answer.

        Args:
            request_id: the caller's correlation id (or a row's ``key``). If
                omitted, every generation in flight.
            tail: keep only the last ``tail`` characters of each text.
            recent: also the last few finished generations (newest first).
        """
        from core.peek import view

        rows = view(request_id, tail=tail, include_recent=recent)
        return [GenerationPeek(**row) for row in rows]

    @strawberry.field
    def token_records(self, request_id: str) -> List[TokenRecord]:
        """The token records written for a request since this server began, one
        a generation and in order: a tool reply's rounds, a cancelled
        request's, a session's turns (by the session's id). For the most recent
        few thousand requests (token_record.INDEXED_REQUESTS); empty for one it
        does not know."""
        from inference.token_record import records_of

        return [_token_record(ref) for ref in records_of(request_id)]

    @strawberry.field
    def runaway_capture(self, request_id: str) -> RunawayCaptureResponse:
        """Partial text of an aborted generation (see RunawayCaptureResponse)."""
        from inference.runaway_capture import find_capture, response_text

        record = find_capture(config.logging.directory, request_id)
        if record is None:
            return RunawayCaptureResponse(
                found=False,
                request_id=request_id,
                reason="",
                text="",
                tokens_generated=0,
                elided_bytes=0,
            )
        return RunawayCaptureResponse(
            found=True,
            request_id=request_id,
            reason=str(record.get("reason") or ""),
            text=str(record.get("text") or ""),
            tokens_generated=int(record.get("tokens_generated") or 0),
            elided_bytes=int(record.get("elided_bytes") or 0),
            response_text=response_text(record, config.model.family),
        )

    @strawberry.field
    async def session_completion(
        self, request: SessionTurnRequest
    ) -> CompletionResponse:
        """Non-streaming session turn — returns full response.

        The pinned instance retains KV cache state between turns.
        Each turn's prompt contains only NEW content — the model
        remembers prior turns via the preserved KV cache.

        ``max_tokens`` resolution mirrors the completion path (see
        core/inference.py):
          1. caller's explicit override, else
          2. ``config.generation.max_tokens_default``: the config's stated
             value, else the window (core/config.py trained_window).
        Previously this was hardcoded ``request.max_tokens or 256``,
        which silently capped session turns at 256 regardless of the
        configured default — causing reasoning-heavy turns to be cut
        off mid-analysis on Harmony-channel families (the model never
        transitioned to the final channel, so the FSM stripped the
        whole response and returned empty). Keep this in sync with
        session_turn below and with core/inference.py's fallback chain.
        """
        effort = _request_effort(request)
        mgr = _get_session_manager()
        max_tokens = resolve_max_tokens(request.max_tokens)
        temperature = requested_temperature(request.temperature)
        text, tokens, cache = await mgr.session_turn_complete(
            session_id=request.session_id,
            prompt=request.prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            grammar=request.grammar,
            effort=effort,
            asked_by=_asked_by(request),
            lean=request.lean,
        )
        return CompletionResponse(
            text=text,
            tokens_generated=tokens,
            finished=True,
            # Budget-derived OR engine-cut (session_turn_complete).
            truncated=cache.get("truncated", False),
            prompt_tokens=cache.get("prompt_tokens", 0),
            cached_prefix_tokens=cache.get("cached_prefix_tokens", 0),
            fresh_prefill_tokens=cache.get("fresh_prefill_tokens", 0),
            generated_tokens=cache.get("generated_tokens", 0),
            cache_hit=cache.get("cache_hit", False),
            flow_key=cache.get("flow_key", ""),
            prefill_ms=cache.get("prefill_ms", 0.0),
            decode_ms=cache.get("decode_ms", 0.0),
            session_turn_id=cache.get("turn_id"),
            end_reason=cache.get("end_reason", ""),
            temperature=cache.get("temperature"),
            requested_effort=cache.get("requested_effort"),
            effort_point=cache.get("effort_point"),
            lean=cache.get("lean"),
            head_effort_point=cache.get("head_effort_point"),
            reasoning_tokens=cache.get("reasoning_tokens", 0),
            history_tokens_dropped=cache.get("history_tokens_dropped", 0),
            history_replay_tokens=cache.get("history_replay_tokens", 0),
            token_record=_token_record(cache.get("token_record")),
            no_token_record=cache.get("no_token_record"),
        )

    @strawberry.field
    async def completion(
        self,
        request: CompletionRequest,
        use_tools: bool = False,
        # Injected by strawberry at field execution (detected by the BARE
        # annotation — Optional[Info] breaks the detection); None under
        # direct-call tests, where the disconnect watcher stands down.
        info: strawberry.Info = None,
    ) -> CompletionResponse:
        """
        Non-streaming completion query.

        Args:
            request: Completion request parameters
            use_tools: Enable tool-augmented inference (model can call tools)

        Returns:
            CompletionResponse with generated text; ``truncated`` as
            _completion_response derives it.
        """
        effort = _request_effort(request)  # validated before any routing
        remote = await _serve_remote_if_routed(request)
        if remote is not None:
            return remote
        run_fn = run_tool_completion if use_tools else run_completion
        # Flow-cache fields (and the effort) only apply to the plain
        # completion path.
        extra = (
            {}
            if use_tools
            else {
                "static_prefix": request.static_prefix,
                "flow_key": request.flow_cache_key,
                "effort": effort,
            }
        )
        outcome = await _run_retiring_on_disconnect(
            info,
            lambda: run_fn(
                prompt=request.prompt,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                grammar=request.grammar,
                request_id=request.request_id,
                asked_by=_asked_by(request),
                lean=request.lean,
                **extra,
            ),
        )
        return _completion_response(outcome, request.max_tokens)

    @strawberry.field
    async def raw_completion(
        self,
        request: CompletionRequest,
    ) -> RawCompletionResponse:
        """
        Raw completion query — returns unprocessed model output.

        Skips delimiter stripping entirely. The returned raw_text
        includes channel markers, thinking content, delimiter tokens,
        and any other structural tokens the model emitted.

        Used for:
          - Training data collection (--collect-training)
          - Debugging delimiter parsing issues
          - Inspecting actual model output structure

        Args:
            request: Completion request parameters

        Returns:
            RawCompletionResponse with unprocessed model output
        """
        effort = _request_effort(request)
        raw_text, tokens_generated, record, lean = await run_raw_completion(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            grammar=request.grammar,
            # Was silently DROPPED until 2026-07-26. The request type
            # advertised `reasoning`, so callers reasonably believed a level
            # was being applied; the raw path ignored it and returned
            # default-head output. Level A/Bs driven through rawCompletion
            # were comparing identical generations.
            effort=effort,
            asked_by=_asked_by(request),
            lean=request.lean,
        )
        from core.inference import _effort_report, _serving_model_cfg

        # Against the serving (primary) backend's config, as the raw path's
        # gate resolved it (D14); the active config's when it carries none.
        _req, _point = _effort_report(effort, _serving_model_cfg())
        return RawCompletionResponse(
            raw_text=raw_text,
            tokens_generated=tokens_generated,
            # `finished` was hardcoded True, which made it worse than useless:
            # consumers used it as a truncation flag (a generation that hit the
            # token budget must read False), and a constant True reports "never
            # truncated" for every request ever made. Derive it.
            finished=tokens_generated < resolve_max_tokens(request.max_tokens),
            requested_effort=_req,
            effort_point=_point,
            lean=lean,
            **_record_or_why(record),
        )

    @strawberry.field
    def tools(self) -> List[ToolInfo]:
        """List all registered tools with their metadata."""
        from tools.registry import get_registry

        registry = get_registry()
        return [
            ToolInfo(
                name=t.name,
                description=t.description,
                parameters_schema=json.dumps(t.parameters),
            )
            for t in registry.list_tools()
        ]

    @strawberry.field
    def snapshots(self) -> List[SnapshotInfoGQL]:
        """Pinned semi-permanent session snapshots (telemetry/harness view)."""
        mgr = _get_session_manager()
        return [
            SnapshotInfoGQL(
                key=s["key"],
                tokens=s["tokens"],
                resident=s["resident"],
                turn_count=s["turn_count"],
                created_at=s["created_at"],
            )
            for s in mgr.list_snapshots()
        ]

    @strawberry.field
    def tool_result(self, name: str, params: str) -> ToolResult:
        """
        Execute a registered tool by name.

        Args:
            name: Tool name (e.g. "keal_damage_bonus")
            params: JSON string of tool parameters

        Returns:
            ToolResult with the tool output
        """
        from tools.registry import get_registry

        registry = get_registry()
        try:
            parsed_params = json.loads(params)
        except json.JSONDecodeError as exc:
            return ToolResult(
                tool_name=name,
                result=json.dumps({"error": f"Invalid JSON params: {exc}"}),
            )
        try:
            result = registry.execute(name, parsed_params)
        except KeyError:
            result = json.dumps(
                {"error": f"Unknown tool: {name!r}", "available": registry.tool_names()}
            )
        return ToolResult(tool_name=name, result=result)

    @strawberry.field
    def models(self) -> List[ModelInfoGQL]:
        """The registry catalog, with the active primary flagged and any HOT
        secondaries marked. Targets for swapModel (primary) and
        loadModel/unloadModel (secondaries)."""
        from core import model_registry, resident_models

        hot = {r["name"]: r for r in resident_models.list_resident()}

        # The ACTIVE model is not in the resident registry (it lives in the
        # factory), so without this it would report footprintGb 0.00 — which
        # reads as "free" for the single largest allocation on the machine.
        # Priced the same way the governor prices it, or omitted if it cannot
        # be sized; never defaulted to zero.
        active_gb = 0.0
        try:
            from inference.backends import factory

            primary = factory.get_backend()
            if primary is not None:
                active_gb = round(
                    resident_models.estimate_footprint_bytes(primary.config) / 1024**3,
                    2,
                )
        except Exception:  # noqa: BLE001 — a display field never fails the query
            active_gb = 0.0

        return [
            ModelInfoGQL(
                name=e.name,
                family=e.family,
                model_path=e.model_path,
                gguf_size_gb=e.gguf_size_gb,
                weights_present=e.weights_present,
                active=e.active,
                provider=e.provider,
                error=e.error,
                state=resident_models.residency(e.name, active=e.active),
                footprint_gb=(
                    active_gb
                    if e.active
                    else round(
                        hot.get(e.name, {}).get("footprintBytes", 0) / 1024**3, 2
                    )
                ),
            )
            for e in model_registry.list_models()
        ]


@strawberry.type
class RefreshContextResult:
    """Result of an in-process llama.cpp context refresh."""

    status: str
    refreshed: int
    reason: str
    elapsed_s: Optional[float] = None
    total_refreshes: int = 0


@strawberry.type
class Mutation:
    """GraphQL Mutation resolvers."""

    @strawberry.mutation
    async def create_completion(self, request: CompletionRequest) -> CompletionResponse:
        """
        Non-streaming completion mutation.

        Args:
            request: Completion request parameters

        Returns:
            CompletionResponse with generated text
        """
        effort = _request_effort(request)  # validated before any routing
        remote = await _serve_remote_if_routed(request)
        if remote is not None:
            return remote
        outcome = await run_completion(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            grammar=request.grammar,
            # Was silently DROPPED here while its two siblings forwarded it —
            # the raw path got this exact fix 2026-07-26 with the same
            # comment shape, and the `completion` QUERY always forwarded. The
            # mutation was the odd one out; both 2026-08-16 head-swap probes
            # ran through it and measured the default head at every "level".
            effort=effort,
            request_id=request.request_id,
            asked_by=_asked_by(request),
            lean=request.lean,
        )
        return _completion_response(outcome, request.max_tokens)

    @strawberry.mutation
    async def vision_completion(
        self, request: VisionCompletionRequest
    ) -> VisionCompletionResponse:
        """Image(s) + text in, completion out.

        A SEPARATE endpoint on purpose: this path does not share prompt
        assembly with text completions (the vision prompt is rendered from the
        messages with their image parts, and the media go in through an mtmd
        context), so overloading `createCompletion` would hide a genuinely
        different pipeline behind one name.
        """
        from core.inference import run_vision_completion
        from inference.vision_images import ImageIntakeError

        parts: list = [{"type": "text", "text": request.prompt}]
        for img in request.images:
            if img.path:
                parts.append({"type": "image_path", "path": img.path})
            elif img.url:
                parts.append({"type": "image_url", "image_url": {"url": img.url}})
        effort = _request_effort(request)
        try:
            outcome = await run_vision_completion(
                messages=[{"role": "user", "content": parts}],
                effort=effort,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                model=request.model,
                lean=request.lean,
            )
        except ImageIntakeError as exc:
            # Caller error (bad path, outside the allowlist, oversize) — the
            # message is written to be safe to return; the code stays
            # IMAGE_REFUSED.
            raise ImageIntakeError(f"image rejected: {exc}") from exc
        return VisionCompletionResponse(
            text=outcome.text,
            generated_tokens=outcome.generated_tokens,
            prompt_tokens=outcome.prompt_tokens,
            image_count=outcome.image_count,
            vision_model=outcome.vision_model,
            handler=outcome.handler,
            decode_ms=outcome.decode_ms,
            token_record=_token_record(outcome.token_record),
            no_token_record=outcome.no_token_record,
            requested_effort=getattr(outcome, "requested_effort", None),
            effort_point=getattr(outcome, "effort_point", None),
            lean=getattr(outcome, "lean", None),
        )

    @strawberry.mutation
    async def start_session(
        self, config: Optional[SessionConfig] = None
    ) -> SessionInfoGQL:
        """Acquire a seat and pin it for memoryful inference."""
        from core.model_swap import ModelSwapInProgress, swap_in_progress

        state = swap_in_progress()
        if state is not None:
            # New sessions mid-swap would prolong the drain window forever;
            # reject retriably (existing sessions get the finish window).
            raise ModelSwapInProgress(
                f"model swap in progress ({state}) — retry shortly"
            )
        config = config if config is not None else SessionConfig()
        if config.ttl_seconds < 1:
            raise ValueError(
                f"ttlSeconds must be at least 1, got {config.ttl_seconds}; leave "
                "it out for the default"
            )
        mgr = _get_session_manager()
        info = await mgr.start_session(
            ttl_seconds=config.ttl_seconds,
            flow_key=config.flow_cache_key,
            static_prefix=config.static_prefix,
            from_snapshot=config.from_snapshot,
            persona=config.persona,
        )
        return SessionInfoGQL(
            session_id=info.session_id,
            ttl_seconds=info.ttl_seconds,
        )

    @strawberry.mutation
    async def end_session(self, session_id: str) -> bool:
        """Release the pinned instance and clear session state."""
        mgr = _get_session_manager()
        return await mgr.end_session(session_id)

    @strawberry.mutation
    async def session_snapshot(self, session_id: str, key: str) -> SnapshotInfoGQL:
        """Pin the session's current context as a semi-permanent snapshot.

        Survives session end/TTL; freed only by purgeSnapshot. Later sessions
        fork from it via SessionConfig.fromSnapshot — pay the long-context
        prefill once, branch many passes."""
        mgr = _get_session_manager()
        info = await mgr.session_snapshot(session_id, key)
        return SnapshotInfoGQL(
            key=info["key"],
            tokens=info["tokens"],
            resident=info["resident"],
            turn_count=info["turn_count"],
            created_at=time.time(),
        )

    @strawberry.mutation
    async def rewind_session_turn(self, session_id: str, turn_id: int) -> RewindResult:
        """Take back the session's LAST turn (by the id sessionCompletion
        returned) so a retry or the next step starts from the context before
        it. One level of undo; see RewindResult for the outcomes."""
        mgr = _get_session_manager()
        r = await mgr.rewind_turn(session_id, turn_id)
        return RewindResult(
            ok=r["ok"],
            reason=r["reason"],
            turn_count=r["turn_count"],
            tokens=r["tokens"],
        )

    @strawberry.mutation
    async def purge_snapshot(self, key: str) -> bool:
        """Free a pinned semi-permanent snapshot (the explicit release)."""
        mgr = _get_session_manager()
        return await mgr.purge_snapshot(key)

    @strawberry.mutation
    async def refresh_context(self, reason: str = "manual") -> RefreshContextResult:
        """Drop + rebuild the inference context in-process (weights kept) to clear the
        LLMVP-process-level output rot ("souring") without a process restart/reboot."""
        from core.inference import refresh_context as _refresh

        r = await _refresh(reason)
        return RefreshContextResult(
            status=r.get("status", "unknown"),
            refreshed=r.get("refreshed", 0),
            reason=r.get("reason", reason),
            elapsed_s=r.get("elapsed_s"),
            total_refreshes=r.get("total_refreshes", 0),
        )

    @strawberry.mutation
    async def load_model(self, name: str) -> ResidencyResult:
        """Make a second local model HOT alongside the primary (Phase 2b).

        Distinct from swapModel, which REPLACES the served model and drains
        everything to do it. This adds a model; nothing is drained, no
        session is expired, and the primary keeps serving throughout.

        Admission is governed on wired memory (see core/resident_models):
        a hot model is counted at FULL weights + FULL KV until explicitly
        unloaded, because P0.a measured that models do not idle-unwire.
        Over budget returns ok=false with the arithmetic, rather than
        letting Metal discover it.
        """
        from core import resident_models

        try:
            await resident_models.load(name)
        except MemoryError as exc:  # governor refusal — expected, not a crash
            return ResidencyResult(
                ok=False,
                name=name,
                state="cold",
                resident_count=len(resident_models.list_resident()),
                detail=str(exc),
            )
        except (KeyError, ValueError, RuntimeError) as exc:
            return ResidencyResult(
                ok=False,
                name=name,
                state="cold",
                resident_count=len(resident_models.list_resident()),
                detail=f"{type(exc).__name__}: {exc}",
            )
        entries = resident_models.list_resident()
        mine = next((e for e in entries if e["name"] == name), {})
        return ResidencyResult(
            ok=True,
            name=name,
            state="hot",
            footprint_gb=round(mine.get("footprintBytes", 0) / 1024**3, 2),
            resident_count=len(entries),
        )

    @strawberry.mutation
    async def unload_model(self, name: str) -> ResidencyResult:
        """Free a hot secondary and its wired memory.

        A teardown that RAISES burns the name for this process: the C
        contexts may still hold GPU memory and the entry was the only handle
        that could reach them, so re-loading would stack a second copy on
        top of orphans — the reboot class this codebase has already paid for.
        """
        from core import resident_models

        try:
            await resident_models.unload(name)
        except KeyError as exc:
            return ResidencyResult(ok=False, name=name, state="cold", detail=str(exc))
        except Exception as exc:  # noqa: BLE001 — report the burn, don't crash
            return ResidencyResult(
                ok=False,
                name=name,
                state="burned",
                resident_count=len(resident_models.list_resident()),
                detail=(
                    f"shutdown FAILED ({exc}) — wired memory may be orphaned; "
                    f"{name!r} cannot be re-loaded in this process. Restart it."
                ),
            )
        return ResidencyResult(
            ok=True,
            name=name,
            state="cold",
            resident_count=len(resident_models.list_resident()),
        )

    @strawberry.mutation
    async def swap_model(self, name: str, drain_s: float = 60.0) -> SwapModelResult:
        """Hotswap the served model to the named registry config, in-process.

        Drains in-flight work, tears down the backend + session manager,
        and re-runs the canonical startup path against the new config.
        Requests arriving mid-swap get a retriable error. See
        core/model_swap.py for the full lifecycle contract.
        """
        global _session_manager
        from core import model_swap as _swap
        from inference.backends.factory import get_backend

        mgr = _session_manager
        _session_manager = None  # detached; swap_model drains + shuts it down
        try:
            r = await _swap.swap_model(name, drain_s=drain_s, session_manager=mgr)
        except Exception:
            # Raised = nothing was torn down (bad name/config, concurrent
            # swap, a target hot as a secondary or burned) — the detached
            # manager is still fully valid.
            _session_manager = mgr
            raise

        if r.get("noop"):
            _session_manager = mgr
        else:
            backend = get_backend()
            if backend is not None:
                _session_manager = SessionManager(backend)
                log.info("📌 Session manager rebuilt after model swap")

        return SwapModelResult(
            ok=r.get("ok", False),
            name=r.get("name", name),
            previous=r.get("previous", ""),
            noop=r.get("noop", False),
            rolled_back=r.get("rolled_back", False),
            drain_forced=r.get("forced", False),
            expired_sessions=r.get("expired_sessions", 0),
            evicted_streams=r.get("evicted_streams", 0),
            teardown_ms=r.get("teardown_ms", 0.0),
            load_ms=r.get("load_ms", 0.0),
            total_ms=r.get("total_ms", 0.0),
            error=r.get("error"),
        )


@strawberry.type
class Subscription:
    """GraphQL Subscription resolvers for streaming."""

    @strawberry.subscription
    async def capacity(self) -> AsyncGenerator["Capacity", None]:
        """Push serving capacity whenever it changes.

        WHY A SUBSCRIPTION AND NOT A POLL. Capacity changes on stream
        admit and retire — events the server knows exactly and a client
        can only guess at. A poller either runs hot (wasting a request per
        interval to learn nothing) or runs cold (dispatching against a
        stale picture). Neither error is necessary when the server can
        simply say.

        The first yield is the CURRENT snapshot, not the next change: a
        scheduler connecting to an idle server must learn its capacity
        immediately rather than blocking until something happens.

        Unregisters in `finally`. session_events does not, and a client
        that reconnects in a loop would otherwise accumulate mailboxes
        until the bus refuses new ones.

        The PRIMARY's frames only (inference/capacity.py, rule 5): its
        subscribers admit work against the primary's pool, and until
        2026-12-21 they were sent every loaded model's frames as the
        server's. A hot secondary's capacity is polled: health's
        residentCapacity.
        """
        import asyncio as _asyncio

        from inference.capacity import BUS, PRIMARY

        loop = _asyncio.get_running_loop()
        BUS.bind_loop(loop)
        mb = BUS.subscribe(loop)
        if mb is None:
            # At the subscriber cap — say so by closing rather than
            # hanging a client that would wait forever for a first frame.
            return
        try:
            snap = BUS.latest(PRIMARY)
            if snap is not None:
                yield _primary_capacity(snap)
            while True:
                yield _primary_capacity(await mb.get())
        finally:
            BUS.unsubscribe(mb)

    @strawberry.subscription
    async def stream_completion(
        self,
        request: CompletionRequest,
        use_tools: bool = False,
    ) -> AsyncGenerator[CompletionChunk, None]:
        """
        Streaming completion subscription.

        Yields tokens as they are generated by the model.

        Args:
            request: Completion request parameters
            use_tools: Enable tool-augmented inference

        Yields:
            CompletionChunk with text and completion status
        """
        effort = _request_effort(request)
        stream_fn = stream_tool_completion if use_tools else stream_completion
        # The effort reaches the plain path only (the tool path takes none,
        # as on the non-streaming query). The streaming path took no
        # reasoning level at all until 2026-12-04.
        extra = {} if use_tools else {"effort": effort}
        kept: list = []  # the reply's token record, given before the last piece
        async for text, is_complete in stream_fn(
            prompt=request.prompt,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            grammar=request.grammar,
            request_id=request.request_id,
            asked_by=_asked_by(request),
            lean=request.lean,
            on_record=kept.append,
            **extra,
        ):
            yield CompletionChunk(
                text=text,
                is_complete=is_complete,
                token_record=_token_record(kept[-1]) if is_complete and kept else None,
            )

    @strawberry.subscription
    async def session_turn(
        self, request: SessionTurnRequest
    ) -> AsyncGenerator[CompletionChunk, None]:
        """Streaming completion within a memoryful session.

        The pinned instance retains KV cache state between turns.
        Each turn's prompt contains only NEW content — the model
        remembers prior turns via the preserved KV cache.

        See session_completion above for ``max_tokens`` resolution
        rationale — the same chain applies here (explicit override →
        config default, the window unless stated). The streaming path does
        not return a truncation flag (the response is chunked; clients
        can measure their own received token count against max_tokens
        if they care).
        """
        effort = _request_effort(request)
        mgr = _get_session_manager()
        max_tokens = resolve_max_tokens(request.max_tokens)
        temperature = requested_temperature(request.temperature)
        async for chunk in mgr.session_turn(
            session_id=request.session_id,
            prompt=request.prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            grammar=request.grammar,
            # Parity with the non-streaming session_completion query — the
            # streaming path previously dropped the reasoning HEAD-SWAP level.
            effort=effort,
            asked_by=_asked_by(request),
            lean=request.lean,
        ):
            yield CompletionChunk(text=chunk, is_complete=False)
        yield CompletionChunk(
            text="",
            is_complete=True,
            token_record=_token_record(mgr.last_token_record(request.session_id)),
            lean=mgr.last_lean(request.session_id),
        )

    @strawberry.subscription
    async def session_events(
        self, session_id: str
    ) -> AsyncGenerator[SessionEventGQL, None]:
        """Push notifications for session lifecycle events.

        Fires when a session expires due to TTL timeout.
        """
        mgr = _get_session_manager()
        queue = await mgr.register_listener(session_id)
        if queue is None:
            yield SessionEventGQL(
                session_id=session_id,
                event_type="error",
                message="Session not found",
            )
            return

        while True:
            event = await queue.get()
            yield SessionEventGQL(
                session_id=event.session_id,
                event_type=event.event_type,
                message=event.message,
            )
            if event.event_type in ("expired", "closed", "error"):
                # Terminal events end the subscription — without this the
                # task parks on queue.get() for the websocket's lifetime
                # after a normal endSession (memory audit).
                return


# --------------------------------------------------------------------
# 3️⃣ Create Schema and FastAPI App
# --------------------------------------------------------------------

# Streams one socket may hold at once on the public face. The site runs one
# at a time; the second leaves room for one that is being wound up.
PUBLIC_STREAMS_PER_SOCKET = 2

graphql_security = config.graphql
extensions = [
    QueryDepthLimiter(max_depth=graphql_security.max_query_depth),
    MaxAliasesLimiter(max_alias_count=graphql_security.max_aliases),
]

if not graphql_security.introspection_enabled:
    extensions.append(DisableIntrospection())


class Schema(strawberry.Schema):
    """The full schema, logging a coded refusal as the outcome it is.

    strawberry logs every error of a request at ERROR with a traceback
    (strawberry.execution). A coded error (core/errors.py: BUSY,
    MODEL_UNLOADED, OVERSIZE, ...) is an expected answer: the client branches
    on its code, and where LLMVP itself failed the request it has logged its
    own line already. So a coded error is one INFO line naming the code, no
    traceback (2026-12-22: a page cut short by an unload left two ERRORs, one
    of them strawberry's traceback). Anything else (an exception nobody coded,
    a document GraphQL refused) keeps strawberry's own record, traceback and
    all. (The public face has its own: api/public_face.py PublicSchema.)"""

    def process_errors(self, errors, execution_context=None) -> None:
        for error in errors:
            if isinstance(error.original_error, CodedError):
                log.info(
                    "refused %s: %s",
                    error.original_error.code,
                    str(error.message)[:300],
                )
            else:
                super().process_errors([error], execution_context)


# The full schema. It is what this module is, whatever is served.
schema = Schema(
    query=Query,
    mutation=Mutation,
    subscription=Subscription,
    extensions=extensions,
    config=SCALARS,
)

# What is SERVED at /graphql. On the public face (app.public) that is not the
# full schema: a server anyone can reach offers health, completion and
# streamCompletion and nothing else. See api/public_face.py.
if config.app.public:
    from .public_face import build_schema as _build_public_schema

    served_schema = _build_public_schema(graphql_security)
    log.info(
        "🌐 Public face: health, completion and streamCompletion are offered, "
        "nothing else (app.public)"
    )
else:
    served_schema = schema

# Create FastAPI app with GraphQL router. FastAPI's own pages (/docs, /redoc,
# /openapi.json) are not served from the public face.
app = FastAPI(
    title="LLMvp GraphQL API - Concurrent local LLM server with static knowledge base",
    **(
        {"docs_url": None, "redoc_url": None, "openapi_url": None}
        if config.app.public
        else {}
    ),
)

# Configure CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.app.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

graphql_router = GraphQLRouter(
    served_schema,
    path="/graphql",
    # No IDE on the public face, and no query by a GET: a link must not be
    # able to start a generation.
    graphql_ide=None if config.app.public else "apollo-sandbox",
    allow_queries_via_get=not config.app.public,
    subscription_protocols=[GRAPHQL_TRANSPORT_WS_PROTOCOL],
    # One socket of a public caller holds a few streams at most; the full
    # schema keeps strawberry's default (no limit).
    **(
        {"max_subscriptions_per_connection": PUBLIC_STREAMS_PER_SOCKET}
        if config.app.public
        else {}
    ),
)

app.include_router(graphql_router)

# Conditionally include OpenAI compatibility shim
if config.app.openai_shim:
    from .rest_api import router as openai_router

    app.include_router(openai_router, prefix="/v1")
    log.info("🔌 OpenAI compatibility shim enabled at /v1")


# --------------------------------------------------------------------
# 4️⃣ Application Startup/Shutdown
# --------------------------------------------------------------------


@app.on_event("startup")
async def startup_event() -> None:
    """Initialize resources on application startup.

    This is ``async def`` so that Starlette **awaits** it — the server
    will not start accepting HTTP connections until the backend is
    fully warmed up and the readiness gate is open.
    """
    await initialize_server_async()

    # Initialize session manager for memoryful inference
    global _session_manager
    from inference.backends.factory import get_backend

    backend = get_backend()
    if backend is not None:
        _session_manager = SessionManager(backend)
        log.info("📌 Session manager initialized")

    # Load tool modules — each auto-registers with the global ToolRegistry
    from tools import load_tools

    load_tools()

    from tools.registry import get_registry

    names = get_registry().tool_names()
    if names:
        log.info("🔧 Tools loaded: %s", ", ".join(names))

    log.info("🚀 GraphQL API started successfully")
    log.info(f"📊 GraphQL endpoint: http://{config.app.host}:{config.app.port}/graphql")
    if config.app.openai_shim:
        log.info(
            f"🔌 OpenAI shim endpoint: http://{config.app.host}:{config.app.port}/v1/completions"
        )


@app.on_event("shutdown")
async def shutdown_event() -> None:
    """Clean up resources on application shutdown.

    ``async def`` so that Starlette **awaits** the full cleanup —
    all C-level resources (contexts, model weights) are freed before
    the process exits.
    """
    global _session_manager
    if _session_manager is not None:
        await _session_manager.shutdown()
        _session_manager = None
        log.info("📌 Session manager shutdown complete")

    await shutdown_server_async()
    log.info("🗑️ GraphQL API shutdown complete")
