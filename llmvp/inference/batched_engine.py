"""Batched single-context decode engine: how LLMVP serves every text stream.

ONE llama_context, N working sequences, one llama_decode per step carrying
one token per active generation stream plus chunked prefill for joining
streams — the llama-server ``update_slots`` pattern in Python. This is the
only shape that raises aggregate decode throughput on Metal: all contexts
on a device share a single MTLCommandQueue, so N contexts decoding
"simultaneously" serialize on the GPU anyway (and concurrent submission
trips the driver's command-buffer accounting — see
dev/archive/docs/CACHE_STATE.md). Batching reads the weights once per step for every
stream instead of once per stream.

Threading contract: the dedicated decode thread owns ALL context
operations — decode, sampling, and every memory_seq_* call. Everything
else talks to it through three inboxes drained between steps:

- ``submit()``   — join queue for new generation streams
- ``control()``  — KV surgery on idle seqs (purge / window / head-swap /
                   seat acquire+release), returns a concurrent Future
- ``pause()``    — step-boundary drain for context refresh/rebuild

Output flows through per-stream ``OutputBridge``s
(loop.call_soon_threadsafe -> asyncio.Queue), so GraphQL consumers stay
pure-async and never touch the context.

Seq map: ``[0..W)`` working seats, ``[W..W+P)`` persona static heads,
``[W+P..W+P+R)`` reasoning heads, then the snapshot, flow and spare bands
and the splice scratch (plan_seq_map). Any seat serves any persona — a seat
is prepared by forking the persona head (memory_seq_cp), so there is no
per-persona slot starvation.

HEAD SWAP ON THE RESTRICTED PROFILE (2026-12-15, the stale-body splice;
dev/effort_line/HYBRID_CHECK.md §3). With model.reasoning_head_swap a
restricted context pins a reasoning band too (one recurrent state per
pinned level) and ONE splice scratch sequence (``SeqMap.splice_scratch``).
A seat that holds its head alone, or nothing, takes a level's head by a
whole-sequence fork, which is exact. A seat that holds a body takes it by
two copies llama.cpp accepts, assembled on the scratch and then moved onto
the seat (_splice_stale_body): ``seq_cp(head -> scratch, whole)``, then
``seq_cp(seat -> scratch, head_len, end)``, which on a hybrid memory gives
the scratch the body's attention cells in that range and the SEAT's
recurrent tail (llama.cpp's recurrent seq_cp ignores the range). The seat
then holds [new head][body]: the body's attention cells and its recurrent
state were computed under the old head, so they are STALE, the hybrid
counterpart of the full profile's splice. It is an approximation:
measured on Qwen3.5-0.8B (GDN, CPU) at the backend's noise floor from a
~1,200-token body (1.4 logits at 74), and on Inkling 2 Mini (Mac, Metal)
the new level took in 12 of 12 cases, the logits at about the two-copy
assembly's own floor. A replay of the body under the new head (the
session's restore after a context refresh or a failed KV check) is the
exact route and is allowed to be more exact than the splice. llama.cpp's
own splice (front seq_rm + whole seq_cp) stays refused here: on a hybrid
it LOSES the body's recurrent state (pos_max after it is the head's end;
§25(d): 4.8-8.3 logits off), and fork-b12625 refuses its next decode.
The scratch is empty between control ops, which the decode thread runs one
at a time, so one serves every seat and never meets a seat's spare (a turn
checkpoint armed or taken later in the turn is untouched by it). A memory
that copies whole sequences only (Kimi K3.1's, 2026-12-29: llama.cpp aborts
on the second copy) has the band and no scratch, and is never spliced: a
session keeps the head its first turn installed (the backend's
_copies_whole_sequences_only).

HEAD READ AND THE TAIL COPY (2026-12-19; a cache that keeps a stream per
sequence, ``CacheProfile.seq_streams``: DeepSeek-V4's). Such a cache has no
reasoning band: a pinned level would be one more set of its caches, and its
levels are a native range (1-100). A level's head is therefore NOT pinned
(``PersonaHead.pinned`` False) and a sequence takes it by reading its tokens
(_head_onto: a decode on the decode thread, inside the control op; exact, at
the price of the read). A seat with no body reads it whole (a session's
first turn; a restore). A seat with a body takes [new head][body] by the
same two steps as the hybrid splice, with the seat's SPARE as the scratch
(its turn checkpoint goes first; the spare is empty between turns): the head
lands on the spare (read, or copied whole when it is the pinned persona
head), then ``seq_cp(seat -> spare, head_len, end)``, the TAIL copy, which
that cache implements only where its bundle says so and only when it can be
done soundly (``memory_seq_cp_tail_ok``: the body is at least one raw window
long, so the raw rows come whole from the seat and none below the head's end
is read again; the compressed rows of the head's blocks are the new head's,
every later row and the unfinished block's state the seat's). The body's
rows are the old head's: STALE, as in the hybrid splice. Where the tail copy
cannot run (a body shorter than the window, a pending rollback, a bundle
without it) the head just read moves onto the cleared seat whole and the
session replays its history under it (HeadSplice.REPLAYED): exact.

TURN CHECKPOINTS (2026-12-14, ~/tmp/test_audit/apply/s-rollback_design.md
§4.2-4.3). A session whose format family drops an earlier turn's reasoning
(core.config.drops_prior_reasoning) puts its seat back, after the turn, to a
boundary inside the turn's generation prompt, so that only the answer is
decoded again with the next turn. A stream asks for that boundary with
``StreamRequest.checkpoint_at``. On the restricted profile, where no tail cut
can go back into a recurrent state or past a window, the seat is copied onto
the seat's SPARE sequence once the decode holding the boundary's last row has
landed (``SeqMap.spare_seqs``, ``SeqSlot.spare_seq``, one spare per seat):
its whole sequence where the model has recurrent state or the cache keeps a
window stream per sequence, the window the boundary attends to on any other
windowed cache (BatchedEngine._spare_from); and ``SeqSlot.rollback_to`` copies
it back. On the full profile the checkpoint is a record only, and the rollback
is the exact tail cut, checked on a model with window layers (A WINDOW LOST
UNDER A CUT, below). A spare holds only cells its seat holds too, but for
the window cells of a windowed cache the seat gives away during the turn (at
most one window, which the spare's sequence id buys): every operation that
takes the seat's cells drops the checkpoint, so the pool's accounting counts
the seat alone.

A cache that keeps a window stream per sequence (``CacheProfile.seq_streams``:
llama.cpp's dsv4 cache, the DeepSeek-V4 architectures; 2026-12-18,
DeepSeek-V4.1-Flash-1214 on the rig). No two sequences share a cell there: a
copy between two sequences copies the source's buffers into the
destination's own, llama.cpp takes it for the whole sequence only (a ranged
copy is an assertion), and the cache's compressed layers cannot be cut back
inside the window, which it says by reporting no position below its last.
So the spare takes the whole seat, the restore clears the seat and takes the
whole spare back, and the restore is verified by where the seat ends. A
whole copy holds none of the seat's cells here, so the window cache cannot
run out as it does on a cache that shares them (_spare_from); the spare
costs one more set of that architecture's caches, allocated with the
context. llama.cpp queues the buffers of such a copy for its next decode,
and that cache zeroes a cleared sequence at once, so every copy here must be
complete when the call returns: the shim applies it (capability
seq_cp_applied) and the backend refuses spares on a bundle without it
(LlamaCppBackend._turn_spares). Measured by the session-history gate's state
arm on that model: exact with the capability, 35 logits off without.

With a drafter (2026-12-15, lane d-draft; Inkling 2 Mini, hybrid, on the
rig). On a recurrent cache the copy makes the seat and its spare share one
state cell; llama.cpp gives the seat a cell of its own (copy on write) at the
seat's next decode, before writing it, so a drafted step right after the
copy writes and cuts its rejected rows inside the ring of a cell only the
seat holds, and the spare keeps the boundary's state. The restore clears the
seat (which resets any ring cut pending on it) before the spare is copied
back. The drafter mirrors every copy, cut and clear into its own cache
(speculative_dflash, _MIRRORED), so after a restore its copy of the seat is
the spare's. Counted: checkpoint_draft_cuts / checkpoint_copy_cuts (health);
measured by the session-history gate's state arm, which drafts the session's
turns on such a config. One order is refused: llama.cpp applies a ring cut
only at the sequence's next decode, so a copy taken before it (a checkpoint
at admission, checkpoint_at 0, right after a drafted step) would give the
spare the state from before the cut (_checkpoint_refusal).

A WINDOW LOST UNDER A CUT (2027-01-01; gpt-oss on the Mac: 5 of 23 head splices
refused, and some 30 of 356 later turns served without the window before them).
swa_full makes the window layers' cache as large as the full layers'. It does
not make llama.cpp keep a cell there that its sequence has moved a window past:
llama_kv_cache::find_slot reuses it, and apply_ubatch then takes every position
of the sequence up to it. A seat loses nothing by that while it only grows. Cut
back by n tokens, its window may be short by n positions at the far edge, and cut
back by more than a window it may hold nothing below the cut in those layers.
Nothing said so: an empty sequence passes llama.cpp's check of positions and
ours. So the full profile asks the cache after every tail cut of a seat
(_cut_held): the positions it reports for a sequence are the window layers'
(llama_kv_cache_iswa::seq_pos_min / seq_pos_max). Where the window is short the
seat is emptied and marked as a context rebuild marks it (LostCells), and its
session replays its context with its next turn. A flow prefix is pinned only
with its window (_capture_flow). A tree patched to keep the cells under swa_full
answers every check with yes, at two reads a cut. Not asked: a step undone under
pressure, of which nothing was written, and a draft's rejected rows
(_rewind_seq). Those go back within the decode that wrote them, which gave away
only cells behind the window of the row before it, but for a step of more than
one micro-batch: there the window's far edge may be short by less than a block.

MEMORY PROFILES (dev/caching/HYBRID.md §3-4, 2026-10-11), described by the
backend in one CacheProfile handed to the constructor. The full profile
(cache_strategy batched) is the attention-KV engine every op below was written
for. The restricted profile (``CacheProfile.restricted``: cache_strategy
hybrid_batched, or windowed_batched for a sliding-window model on windowed
caches; health's memory_profile "hybrid")
serves recurrent/hybrid models with the STATELESS SUBSET the op probe proved
on CPU, CUDA and Metal (dev/hybrid_seq_ops_probe.py [removed 2026-12-13, last in 758bf24f]): whole-seq fork, clear
and append, N streams per step, per-seat state moves. A tail seq_rm is
refused by the recurrent half (it returns False) and a partial seq_cp / a
front seq_rm are ACCEPTED and corrupt the state silently, so in this profile
every tail cut is verified against the cache and replaced by a refork or a
scrub, and windowing, llama.cpp's head splice and partial flow pins are
refused before they reach llama.cpp (the one ranged copy this profile makes
is the stale-body splice's, onto a scratch that already holds the head
below the range: HEAD SWAP ON THE RESTRICTED PROFILE). Speculative drafts
are made only where the context
keeps a ring of recurrent-state snapshots (llama.cpp n_rs_seq, the qwen35
architectures; 2026-11-29): inside it a cut of the last decode's rows is
accepted and exact (dev/rs_rollback_probe.py [removed 2026-12-13, last in 758bf24f]), and the engine still checks
each one. "The last decode" holds only for a decode that llama.cpp runs as ONE
pass, every sequence bringing the same number of rows: beside reads or
shorter blocks a cut was refused or, worse, taken from another cell's
snapshot (dev/rs_mixed_step_probe.py [removed 2026-12-13, last in 758bf24f], 2026-12-03), so rows that may be cut
decode on their own, ahead of the rest of the step (_cut_alone).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import dataclasses
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from core import resident_models
from core.errors import DEGENERATE, CodedError, PromptTooLarge, RetryShortly
from core.routing_lean import lean_word
from inference import chaos
from inference.capacity import PRIMARY
from inference.decode_constants import BUFFER_MODE_MAX_TOKENS, END_LENGTH
from inference.token_record import NoRecord
from ouro_llama.core import DECODE_MEMBER_LOST
from inference.token_pipeline import (  # noqa: F401 — Verdict re-exported
    TokenPipeline,
    Verdict,
    build_capture_meta,
)

logger = logging.getLogger(__name__)

#: How many heal-then-fail-again cycles (a fatal decode after a context rebuild,
#: with no decode landing between) before the configuration is called
#: unservable. 2: rebuild once, fail again, rebuild once more, fail again -- no
#: reasonable transient survives that. $OURO_UNHEALED_DECODE_LIMIT overrides it.
UNHEALED_LIMIT = int(os.environ.get("OURO_UNHEALED_DECODE_LIMIT", "2"))

#: LLMVP_DFLASH_TRACE=1 logs drafted vs sampled tokens for the first verify
#: steps (diagnosing acceptance; off in production).
_DFLASH_TRACE = __import__("os").environ.get("LLMVP_DFLASH_TRACE") == "1"

#: The most sequence ids a llama.cpp context takes (LLAMA_MAX_SEQ,
#: src/llama-cparams.h): a larger n_seq_max is refused when the context is made
#: ("n_seq_max must be <= 256", src/llama-context.cpp). 256 in every tree a
#: bundle on the box was built from (read 2026-12-14: fork-b11372, the default
#: bundle's; moe_stream_ds41 at b12916-7; moe_stream at b9878-3;
#: upstream-b12902).
LLAMA_MAX_SEQ = 256


# ----------------------------------------------------------------------
# Seq map
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class SeqMap:
    """Sequence-id layout for the single batched context."""

    n_working: int
    persona_seqs: Dict[str, int]  # persona name -> pinned static-head seq
    reasoning_seqs: Dict[str, int]  # effort-point line -> pinned head seq
    n_seq_max: int
    # Snapshot band: seqs above the reasoning heads that hold pinned session
    # KV (capture = seq_cp from a seat; fork = seq_cp back onto a seat). Empty
    # range when session_snapshot_max is 0 — the pre-2026-07-30 layout, under
    # which sessionSnapshot raised "pool-only in batched mode v1".
    snap_seqs: range = range(0)
    # Flow band: seqs above the snapshots holding pinned [static + flow head]
    # KV for the stateless flow cache (M9 under batched). BUILD = range-copy
    # [0, prefix_len) off a completed stream's seat, ON the decode thread;
    # HIT = whole-seq install onto a fresh seat (control op). Empty when
    # flow_kv_cache is off — the pre-2026-07-30 "flow is pool-only" layout.
    flow_seqs: range = range(0)
    # Window reserve: ids above every band, never used. On WINDOWED sliding-window
    # caches llama.cpp sizes the window cache as n_swa x n_seq_max + n_ubatch, one
    # window per seq id -- but a pinned head holds its whole length there, and its
    # cells left of the window stay shared with every seat forked from it, so
    # llama.cpp never reclaims them (it reuses an out-of-window cell only when one
    # seq owns it). These ids buy the room (2026-12-01, dev/llama_bindings M3d).
    swa_reserve: int = 0
    # Spare band: one sequence per working seat, seat i paired with
    # spare_seqs[i] (SeqSlot.spare_seq), holding the seat's turn checkpoint
    # (module doc, TURN CHECKPOINTS). Empty unless the backend plans it (the
    # restricted profile, a family that drops earlier reasoning, the primary).
    # Each id is one more recurrent state, or one more window, in the context.
    spare_seqs: range = range(0)
    # The restricted profile's head-swap scratch (module doc, HEAD SWAP ON THE
    # RESTRICTED PROFILE): one sequence, empty between control ops, on which
    # the stale-body splice assembles [new head][body] before it moves onto
    # the seat. None unless the backend plans a reasoning band there, on a
    # cache that takes the splice. One more recurrent state in the context.
    splice_scratch: Optional[int] = None


def plan_seq_map(
    n_working: int,
    personas: List[str],
    reasoning_levels: List[str],
    snapshots: int = 0,
    flow_slots: int = 0,
    swa_reserve: int = 0,
    spares: bool = False,
    splice_scratch: bool = False,
) -> SeqMap:
    """Lay out the seq bands: working seats, persona heads, reasoning heads,
    session snapshots, the flow band, the spare band (one spare per seat when
    ``spares``), the splice scratch (one sequence when ``splice_scratch``) and
    the window-reserve ids, in that order.

    Pure function so the arithmetic is unit-testable without a model.
    "default" is always a persona (the legacy prompt/knowledge head).
    Under kv_unified (a batched requirement) extra seqs divide NOTHING —
    the snapshot band costs only ids, its cells accrue per pinned token.
    A layout past llama.cpp's LLAMA_MAX_SEQ is refused here, before a model
    is loaded for a context llama.cpp would refuse.
    """
    if n_working < 1:
        raise ValueError(f"n_working must be >= 1, got {n_working}")
    if snapshots < 0:
        raise ValueError(f"snapshots must be >= 0, got {snapshots}")
    if flow_slots < 0:
        raise ValueError(f"flow_slots must be >= 0, got {flow_slots}")
    if swa_reserve < 0:
        raise ValueError(f"swa_reserve must be >= 0, got {swa_reserve}")
    names = list(dict.fromkeys(["default", *personas]))  # ordered, deduped
    persona_seqs = {name: n_working + i for i, name in enumerate(names)}
    base = n_working + len(names)
    reasoning_seqs = {lvl: base + i for i, lvl in enumerate(reasoning_levels)}
    snap_base = base + len(reasoning_levels)
    flow_base = snap_base + snapshots
    spare_base = flow_base + flow_slots
    n_spares = n_working if spares else 0
    scratch = spare_base + n_spares if splice_scratch else None
    n_seq_max = spare_base + n_spares + int(splice_scratch) + swa_reserve
    if n_seq_max > LLAMA_MAX_SEQ:
        raise ValueError(
            f"the batched context would need {n_seq_max} sequence ids "
            f"({n_working} seats, {len(names)} persona heads, "
            f"{len(reasoning_levels)} reasoning heads, {snapshots} snapshots, "
            f"{flow_slots} flow slots, {n_spares} turn-checkpoint spares, "
            f"{int(splice_scratch)} splice scratch, "
            f"{swa_reserve} window-reserve ids); llama.cpp takes at most "
            f"{LLAMA_MAX_SEQ} (LLAMA_MAX_SEQ). Lower "
            "resources.max_concurrent_requests, session_snapshot_max or "
            "flow_kv_cache_max"
        )
    return SeqMap(
        n_working=n_working,
        persona_seqs=persona_seqs,
        reasoning_seqs=reasoning_seqs,
        n_seq_max=n_seq_max,
        snap_seqs=range(snap_base, snap_base + snapshots),
        flow_seqs=range(flow_base, flow_base + flow_slots),
        swa_reserve=swa_reserve,
        spare_seqs=range(spare_base, spare_base + n_spares),
        splice_scratch=scratch,
    )


def swa_reserve_for(head_lengths: List[int], n_swa: int) -> int:
    """Window-reserve ids for pinned heads of these lengths on a windowed cache:
    each head is budgeted one window by llama.cpp and holds its whole length."""
    if n_swa <= 0:
        return 0
    dead = sum(max(0, int(n) - int(n_swa)) for n in head_lengths)
    return -(-dead // int(n_swa))


@dataclass
class FlowPin:
    """A pinned [global static + flow head]: its band seq and full token list.
    tokens[:n_tokens] is what a HIT installs onto a fresh seat."""

    key: str
    seq: int
    n_tokens: int
    tokens: List[int]


@dataclass
class PersonaHead:
    """A persona static head: its seq id and the tokens it holds. Pinned on a
    sequence of its own (``seq`` >= 0: a seat takes it by a whole-sequence
    copy), or NOT pinned (``seq`` < 0, ``pinned`` False): a reasoning level's
    head on a cache that has no band for it, which a sequence takes by READING
    its tokens (BatchedEngine._head_onto; HEAD READ in the module doc).

    A head pinned with images (knowledge.images) holds MEDIA_SENTINEL for
    each POSITION an image takes; under M-RoPE an image takes more cells than
    positions, and ``cell_debt`` is the difference (the per-seat cell_debt
    convention, for the head)."""

    name: str
    seq: int
    tokens: List[int]
    cell_debt: int = 0
    # The effort line a REASONING head renders (the backend's pin key), which
    # a seat forked from it is stamped with (SeqSlot._reasoning_current);
    # None for a persona head, which renders the default point's line.
    line: Optional[str] = None

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    @property
    def pinned(self) -> bool:
        return int(self.seq) >= 0


#: Seconds a control op that READS a head may take (install_head_sync,
#: splice_stale_body_sync, a restore onto an unpinned head). A pinned head is a
#: copy, inside CONTROL_TIMEOUT_S. DeepSeek-V4.1-Flash-1214's 1,897-token head
#: read in 20 s on lean 1 and 23.5 s exact (2026-12-18); the bound is for a
#: head ten times that on a model reading ten times slower.
HEAD_READ_TIMEOUT_S = 1800
#: Seconds any other head op may take (copies).
CONTROL_TIMEOUT_S = 30


def draft_block(
    writing: int,
    n_max: int,
    scheme: Optional[Sequence[int]],
    max_streams: Optional[int],
) -> int:
    """Drafts a stream takes in a step with ``writing`` streams writing: the
    scheme's entry for that load (model.speculative_scheme; 0, or a load past
    its end, decodes plainly), else ``n_max`` while at most ``max_streams``
    write (model.speculative_max_streams; None: at any load); never past the
    drafter's ``n_max``. The engine decides each step by it
    (BatchedEngine._block_for); the memory governor sizes a drafter's largest
    draft batch by it (core/resident_models.meta_gather)."""
    if scheme is not None:
        if not 0 < writing <= len(scheme):
            return 0
        return min(int(n_max), int(scheme[writing - 1]))
    if max_streams is not None and writing > int(max_streams):
        return 0
    return int(n_max)


def head_op_timeout(head: "PersonaHead") -> int:
    """How long a control op that puts ``head`` on a sequence may take."""
    return CONTROL_TIMEOUT_S if head.pinned else HEAD_READ_TIMEOUT_S


# ----------------------------------------------------------------------
# Stream plumbing
# ----------------------------------------------------------------------


class StreamPhase(Enum):
    PREFILL = "prefill"
    DECODING = "decoding"
    DONE = "done"


class RetriableEngineError(RetryShortly):
    """A shared-context failure killed this stream through no fault of its
    own (latch rebuild, KV-pressure eviction). Safe to retry once the
    engine reports healthy (code RETRIABLE, core/errors.py)."""


class SplitMemberLost(RuntimeError):
    """Why a split model's engine is parked (BatchedEngine._park_member_lost)."""


def shutdown_error(model_name: str) -> BaseException:
    """What work an engine still holds when it shuts down is answered with,
    and what it refuses afterwards: by whose engine it is
    (EngineOptions.model_name). The primary's shuts down for a swap or a
    stop, and the same request may be served after either: RETRIABLE. A hot
    secondary's shuts down because it was unloaded (unloadModel: ModelUnloaded,
    MODEL_UNLOADED) or the server is stopping (ModelStopped, MODEL_NOT_LOADED);
    the registry knows which (resident_models.gone_error). Until 2026-12-21 a
    secondary's was RETRIABLE, and a retry could only fail."""
    if model_name == PRIMARY:
        return RetriableEngineError("engine shut down")
    return resident_models.gone_error(model_name)


class OutputBridge:
    """Decode-thread -> asyncio consumer channel for one stream.

    The decode thread only ever calls the producers (which hop through
    ``loop.call_soon_threadsafe``); the consumer side is a plain async
    iterator. ``_END`` is the stream-end sentinel; an exception instance
    is a terminal error."""

    _END = object()

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        self._queue: asyncio.Queue = asyncio.Queue()
        self.closed = False  # set by the consumer side on abandonment

    # -- producer side (decode thread) ---------------------------------
    def emit(self, text: str) -> None:
        self._loop.call_soon_threadsafe(self._queue.put_nowait, text)

    def finish(self, error: Optional[BaseException] = None) -> None:
        item = error if error is not None else self._END
        self._loop.call_soon_threadsafe(self._queue.put_nowait, item)

    # -- consumer side (event loop) -------------------------------------
    async def __aiter__(self):
        while True:
            item = await self._queue.get()
            if item is self._END:
                return
            if isinstance(item, BaseException):
                raise item
            yield item


@dataclass(frozen=True)
class LostCells:
    """The cells of a seat a session holds are gone, all of them: a context
    rebuild dropped them (BatchedEngine.lose_cells), or the seat was emptied
    because a cut left it without its window (_cut_held). What the seat held
    then, for the session to replay at its next turn (core/session_manager.py).
    ``tokens``: the id at each position the seat had decoded, its head's
    ``static_len`` first; a media row is MEDIA_SENTINEL, which no replay can
    rebuild. ``complete`` False: the seat's ids did not cover its positions.
    ``why``: how they were lost, as the session's log line ends."""

    tokens: Tuple[int, ...]
    static_len: int
    complete: bool = True
    why: str = "in a context rebuild"

    @property
    def history(self) -> List[int]:
        """What the seat held above its head: what a replay prefills."""
        return list(self.tokens[self.static_len :])

    @property
    def replayable(self) -> bool:
        return (
            self.complete
            and self.static_len <= len(self.tokens)
            and all(t >= 0 for t in self.tokens)
        )

    def cut(self, pos: int) -> "LostCells":
        """The record with every position from ``pos`` on taken back (a purge
        of a seat whose cells are gone)."""
        pos = max(0, int(pos))
        return dataclasses.replace(
            self, tokens=self.tokens[:pos], static_len=min(self.static_len, pos)
        )


@dataclass(frozen=True)
class MediaGap:
    """An image above a seat's head whose POSITIONS outrun its cells (M-RoPE:
    PaddleOCR-VL, the Qwen 3.x VL family; 2026-12-21). mtmd writes every cell
    of such an image at ONE position, the image's start on the temporal axis
    (its rows and columns ride the other axes: mtmd_image_tokens_get_decoder_pos),
    and moves the seat's position past max(rows, columns) of them
    (mtmd_image_tokens_get_n_pos). The positions after ``last`` up to ``end``
    therefore hold no cell: the seat's KV ends at ``last`` until a row lands
    at ``end``, and llama.cpp takes that row (it asks an M-RoPE sequence's
    next position only to lie above its last). ``last``: the position the
    image's cells sit at, its first (the install refuses any other layout,
    and cut_gaps counts on it); ``end``: the position after the image (mtmd's
    new n_past);
    ``debt``: its cells beyond its positions, booked in SeqSlot.cell_debt.
    A head's images are not recorded here: a head never ends on an image
    (vision_head refuses it), so its gaps lie below every position a seat is
    cut to or compared at."""

    last: int
    end: int
    debt: int = 0


def kv_end(gaps: Sequence[MediaGap], pos: int) -> int:
    """The last position a seat's KV holds when the seat holds positions
    [0, ``pos``) with ``gaps``: ``pos - 1``, or, where that position lies in
    an image's gap, the position the image's cells end at."""
    for gap in gaps:
        if gap.last < int(pos) <= gap.end:
            return int(gap.last)
    return int(pos) - 1


def cut_gaps(gaps: Sequence[MediaGap], pos: int) -> Tuple[Tuple[MediaGap, ...], int]:
    """``gaps`` after the seat's cells from ``pos`` on are removed, and the
    change in the seat's cell debt. An image whose cells go goes with its
    debt. A cut inside an image's gap keeps its cells and drops positions
    that held none, so the cells those positions counted become debt."""
    kept: List[MediaGap] = []
    change = 0
    for gap in gaps:
        if int(pos) <= gap.last:
            change -= gap.debt
        elif int(pos) < gap.end:
            change += gap.end - int(pos)
            kept.append(MediaGap(gap.last, int(pos), gap.debt + gap.end - int(pos)))
        else:
            kept.append(gap)
    return tuple(kept), change


@dataclass(frozen=True)
class TurnCheckpoint:
    """A seat's turn boundary (module doc, TURN CHECKPOINTS): the seat as it
    was when it held exactly positions [0, ``pos``). ``tokens``: its
    ``input_ids`` then; ``static_len``, ``cell_debt``, ``has_media``,
    ``media_gaps``: its bookkeeping then, which a restore puts back with the
    cells. On the restricted profile the seat's whole sequence sits on its
    spare beside this record; on the full profile the record is all there
    is."""

    pos: int
    tokens: Tuple[int, ...]
    static_len: int
    cell_debt: int
    has_media: bool
    # The seat's reasoning-head line then (SeqSlot._reasoning_current). On the
    # restricted profile the restore copies the whole sequence back, its head
    # included, so the line comes back with it (2026-12-15).
    reasoning_line: Optional[str] = None
    media_gaps: Tuple[MediaGap, ...] = ()


@dataclass
class SeqSlot:
    """One working seat: a seq id plus its per-seq state.

    Carries the surface the session layer reads off the handle it holds
    (n_tokens, _n_ctx, input_ids, _last_* telemetry,
    _needs_context_refresh); its KV surgery routes through the engine.
    """

    seq: int
    persona: str = "default"
    n_tokens: int = 0  # decoded position (== static head len when fresh)
    static_len: int = 0
    input_ids: List[int] = field(default_factory=list)
    # True once a multimodal install has decoded image EMBEDDING rows into
    # this seq. input_ids then holds negative sentinels for those rows —
    # length-correct for every rollback/purge path, but NOT replayable:
    # session snapshot capture must refuse such a seat (the sentinels
    # would restore as real token ids and decode as garbage).
    has_media: bool = False
    # KV cells this seat's media rows occupy BEYOND its position count.
    # M-RoPE (paddle): an image chunk consumes chunk-n_tokens CELLS but
    # advances n_past by only max(t,h,w) POSITIONS — e.g. a full page is
    # 1,240 cells that move n_past by 40. n_tokens/input_ids stay the
    # POSITION authority (every rollback/shift path removes by position);
    # this debt is what occupancy must add so admission stops undercounting
    # the physical cache. Muse-family installs advance positions 1:1, so
    # for them this is always 0 and nothing changes.
    cell_debt: int = 0
    # The images above the head whose positions outrun their cells (MediaGap),
    # in position order: where the seat's KV ends below its position (kv_end).
    # Every op that compares the cache's end with a position asks kv_end; every
    # tail cut of the seat's cells cuts these with it (BatchedEngine._seat_rm).
    media_gaps: Tuple[MediaGap, ...] = ()
    pinned: bool = False  # held by a session between turns
    # Set when a context rebuild dropped the cells of this seat while a
    # session held it (lose_cells), or a cut left it without its window
    # (_cut_held): what it held, for the session's next turn to replay.
    # Cleared when the seat gets a head again (prepare_seat) or is released
    # (clear_seat).
    cells_lost: Optional[LostCells] = None
    # This seat's spare sequence (SeqMap.spare_seqs), set where the seats are
    # made; None when the context has no spare band.
    spare_seq: Optional[int] = None
    # The turn checkpoint armed on this seat (StreamRequest.checkpoint_at), or
    # None. Taken on the decode thread; consumed by rollback_to and
    # BatchedEngine.drop_checkpoint_sync, and dropped by every operation that
    # takes the seat's cells (BatchedEngine._drop_checkpoint).
    checkpoint: Optional[TurnCheckpoint] = None
    # Snapshot pins whose cells this seat SHARES: pin key -> leading positions
    # shared. Under kv_unified a seq copy tags cells instead of duplicating
    # them, so a seat forked from a snapshot -- and the seat a snapshot was
    # captured from -- holds the very cells the snapshot band does. Admission
    # counts them once (BatchedEngine._snapshot_band_net); every cut of this
    # seat's cells below a shared length ends the sharing there (_seat_rm).
    # 2026-12-01: counted twice, a 4,096-cell pool read 4,950 occupied where
    # ~2,200 were, and a session turn queued forever.
    shared_pins: Dict[str, int] = field(default_factory=dict)
    # Lease stamp (monotonic) set at acquire, cleared at release — read by
    # the backend's seat reaper to reclaim seats leaked by cancelled
    # consumers whose release never ran.
    _leased_at: Optional[float] = None
    # Streams admitted onto this seat plus streams retired from it, counted
    # on the decode thread. The reaper reclaims a lease only when this has
    # not moved between its two strikes (2026-12-04): a seat that served a
    # stream in between was in use, whatever it looked like at each sweep.
    streams_seen: int = 0
    # True while the backend releases the seat (its clear in flight): the
    # reaper leaves such a seat alone (2026-12-04).
    _releasing: bool = False
    # The line of the reasoning head the seat's session runs on (PersonaHead.
    # line; None = the default point's, the persona head). Stamped by every op
    # that forks or splices a head onto the seat (_install_head, the splices,
    # a checkpoint restore on the restricted profile) and by the backend after
    # a swap; read by the backend's swap decisions and by everything that
    # rebuilds or verifies the seat (restore_session_static, session_kv_prefix,
    # _purge_seat). Kept when a rebuild drops the cells of a session's seat
    # (lose_cells): the session's replay is rebuilt on it.
    _reasoning_current: Optional[str] = None
    _n_ctx: int = 0
    _needs_context_refresh: bool = False
    # Per-request telemetry contract (read by core/inference.py and
    # session_manager after each generate call).
    _last_completion_tokens: Optional[List[int]] = None
    _last_gen_start_pos: int = 0
    _last_kv_base: int = 0
    _last_dynamic_len: int = 0
    _last_flow_hit: bool = False
    _last_flow_key: str = ""
    _last_cache_hit: bool = False
    # Why the last stream ended. "" for an ordinary stop; the KV-pressure
    # force-window sets it so the caller can mark the response truncated —
    # that cut lands BELOW max_tokens, so the derived truncation test misses it.
    _last_end_reason: str = ""
    # Per-stream wall spans (seconds) — concurrency-accurate replacements
    # for the global tracker's eval/generation durations.
    # The prefill span ends as the last prompt row is put into a batch, before
    # that batch is decoded; _last_first_token_s (submit -> first token, 0.0
    # when none came) holds all of the prompt.
    _last_prefill_s: float = 0.0
    _last_decode_s: float = 0.0
    _last_first_token_s: float = 0.0
    # The temperature the last stream actually sampled at (None until one ran).
    _last_temperature: Optional[float] = None
    # The routing lean it ran at (core/routing_lean.py); None: not streamed.
    _last_lean: Optional[float] = None
    # The last stream's token record as it is kept (token_record.TokenRecorder),
    # or why there is none (token_record.NoRecord). The recorder, not its reference: the
    # writer's thread sets that one, and an abandoned stream's may come after
    # the seat went to another request (2026-12-25).
    _last_record: Any = NoRecord.OFF
    # Engine backref (set at seat creation) — lets session-layer KV surgery
    # route through the decode thread without knowing about the engine.
    _engine_ref: Any = field(default=None, repr=False)

    @property
    def _last_token_record(self) -> Any:
        """The last stream's token_record.TokenRecordRef, there once the stream
        has ended; None when there is none (_last_no_record says why)."""
        return getattr(self._last_record, "ref", None)

    @property
    def _last_no_record(self) -> Optional[NoRecord]:
        """Why the last stream has no token record (None: it has one)."""
        kept = self._last_record
        if isinstance(kept, NoRecord):
            return kept
        return kept.none if kept.ref is None else None

    def kv_end(self, pos: Optional[int] = None) -> int:
        """The last position this seat's KV holds when the seat holds
        positions [0, ``pos``) (None: n_tokens, the seat as it stands):
        ``pos - 1``, or the position an M-RoPE image's cells end at when that
        position lies in the image's gap (MediaGap)."""
        return kv_end(self.media_gaps, self.n_tokens if pos is None else pos)

    def hold(self, tokens: Sequence[int], cell_debt: int = 0) -> None:
        """This seat now holds exactly ``tokens``, at positions [0, len), and
        no media above its head: its position, its ids, its media mark, its
        cell debt (``cell_debt``: its head's, as the seat books it) and its
        media gaps. Every op that replaces a seat's whole sequence, or empties
        it, writes them here (a head, a snapshot or a flow prefix forked onto
        it; a cut or a full-profile restore to position 0; a scrub), except a
        restricted restore, which puts the checkpoint's record back;
        ``static_len`` is the caller's."""
        self.n_tokens = len(tokens)
        self.input_ids = list(tokens)
        self.has_media = False
        self.cell_debt = int(cell_debt)
        self.media_gaps = ()

    def cut_media(self, pos: int) -> None:
        """This seat's cells from ``pos`` on are gone: the media gaps and the
        cell debt they booked are cut with them (cut_gaps)."""
        if self.media_gaps:
            self.media_gaps, change = cut_gaps(self.media_gaps, pos)
            self.cell_debt = int(self.cell_debt) + change

    def purge_to(self, pos: int) -> None:
        """Drop this seat's KV from ``pos`` to the end and rewind the
        position — the per-seq degenerate-turn purge the session layer
        calls. Blocking; callers run it in a threadpool."""
        slot = self
        slot._engine_ref.control(
            lambda: slot._engine_ref._purge_seat(slot, pos)
        ).result(timeout=30)

    def rollback_to(self, pos: int) -> bool:
        """Put this seat back to its turn checkpoint at ``pos`` (module doc,
        TURN CHECKPOINTS). Returns True when the seat now holds exactly
        positions [0, ``pos``) with the bookkeeping it had there, and the
        checkpoint is consumed.

        - Restricted profile: needs a checkpoint at exactly ``pos``. The seat
          is cleared (recurrent state) or cut back to ``pos`` (a windowed
          cache), its spare's cells copied back onto it and the spare
          cleared; the seat must then end at ``pos - 1`` (and, on windowed
          caches, still hold the window that position ``pos`` attends to).
          A restore that does not verify scrubs the seat (it re-prepares
          before it serves again, ``_needs_context_refresh``) and returns
          False.
        - Full profile: needs a checkpoint at or below ``pos``, and ``pos``
          no further than the seat's position. The seat is cut back to
          ``pos`` with the exact tail cut purge_to uses. Where the window
          layers no longer hold what the next row attends to, the seat is
          emptied and marked (``cells_lost``), and it returns False.

        With no such checkpoint, or with a stream still live or queued on
        the seat, it returns False and the seat is untouched.

        A control op: blocking, run on the decode thread between steps;
        callers run it in a threadpool. It is GPU work on a held seat that is
        not a generation, so THE CALLER MUST HOLD the backend's
        ``generation_guard`` around it (a session turn calls it inside the
        turn's outer guard): a polite context refresh waits for that guard,
        and one landing between the capture and this restore would rebuild
        the context under it. It takes no guard of its own."""
        slot = self
        return slot._engine_ref.control(
            lambda: slot._engine_ref._rollback_seat(slot, pos)
        ).result(timeout=30)

    def cut_shared(self, pos: int) -> None:
        """This seat's cells from ``pos`` on are gone: sharing ends there."""
        for key in list(self.shared_pins):
            n = min(int(self.shared_pins[key]), max(0, int(pos)))
            if n > 0:
                self.shared_pins[key] = n
            else:
                del self.shared_pins[key]


@dataclass
class StreamRequest:
    """A generation request as submitted to the engine (event-loop side).

    ``prompt_tokens`` are the DYNAMIC tokens only — the persona static
    head (stateless) or the live session KV (seat-attached) is already
    resident on the seq the stream will decode into.
    """

    prompt_tokens: List[int]
    max_tokens: int
    sampling_kwargs: Dict[str, Any]  # SamplingParams field names: build_sampling_params
    out: OutputBridge
    persona: str = "default"
    slot: Optional[SeqSlot] = None  # pre-acquired seat (None never valid in v1)
    stop_texts: List[str] = field(default_factory=list)
    session_mode: bool = False
    grammar: Any = None
    seed: Optional[int] = None
    request_id: str = ""
    # Stateless flow cache: (key, prefix_len, head_tokens) requests a BUILD —
    # on successful completion the decode thread range-copies [0, prefix_len)
    # off this stream's seat onto a flow-band seq. flow_hit marks a request
    # whose seat was pre-installed from a pin (telemetry only); flow_key
    # carries the key on BOTH paths so retire telemetry stays truthful.
    flow_build: Optional[tuple] = None
    flow_hit: bool = False
    flow_key: str = ""
    temperature: float = 0.0
    kv_base: int = 0  # KV skipped (static head / restored session occupancy)
    fit_logged_at: float = 0.0  # last "does not fit" log (throttled per request)
    # When this request, at the head of the queue, first failed to fit with
    # nothing running (see _drain_waiting's backstop); None while it can wait.
    stalled_since: Optional[float] = None
    # The turn boundary as an offset into prompt_tokens (0 to its length), or
    # None: once the seat holds the first checkpoint_at prompt tokens, the
    # seat's checkpoint is taken there (SeqSlot.checkpoint; module doc, TURN
    # CHECKPOINTS). 0 takes it at admission. On the restricted profile the
    # prefill stops a chunk at the boundary so the copy lands between the
    # decode holding its last row and the one holding the next; the seat must
    # have a spare there.
    checkpoint_at: Optional[int] = None
    # Whose generation this is (token_record.AskedBy), for its token record.
    asked_by: Any = None
    # The routing lean it is served at (core/routing_lean.py), resolved by the
    # backend; None on a model that is not streamed (EngineOptions.lean None).
    lean: Optional[float] = None


#: Whether the think-shut line has been logged in this process.
_think_shut_said = False


def _add_custom(params: Any, sampler: Any, _s: Any) -> None:
    """Put a ban sampler (think-hold / think-shut) into ``params``' chain at the
    CUSTOM slot: after penalties / DRY / top-n-sigma, before the distribution
    truncators (index 3 of the default chain)."""
    params.custom_samplers.append(sampler.as_custom_sampler())
    if _s.CommonSamplerType.CUSTOM not in params.samplers:
        params.samplers.insert(3, _s.CommonSamplerType.CUSTOM)


def build_sampling_params(
    sampling_kwargs: Dict[str, Any],
    *,
    seed: Optional[int],
    fallback_seed: int,
    grammar: Optional[str] = None,
) -> Any:
    """ouro's ``SamplingParams`` for one generation: the sampler settings (the
    backend's _build_generate_kwargs dict, keyed by SamplingParams' field
    names; a setting given as None is left at SamplingParams' own), the seed,
    the grammar, and the custom samplers the dict asks for. The batched
    engine's streams and the private generation loop both sample with what this
    builds.
    """
    from inference.llama_compat import sampling

    _s = sampling()
    # The grammar is the GBNF text itself (StreamRequest.grammar) or None.
    grammar_text = grammar or ""
    settings = {k: v for k, v in sampling_kwargs.items() if v is not None}
    bias = settings.pop("logit_bias", None)
    th = settings.pop("think_hold", None)
    ts = settings.pop("think_shut", None)
    params = _s.SamplingParams(
        **settings,
        grammar=grammar_text,
        seed=seed if seed is not None else fallback_seed,
    )

    # Logit bias — {token_id: bias}; -inf effectively bans a token. Used to
    # suppress native tool-call tokens on models that emit them unprompted.
    if bias:
        params.logit_bias = [
            _s.logit_bias(int(tok), float(val)) for tok, val in dict(bias).items()
        ]

    # Think-hold — request-level close-tag ban for the first N generated
    # tokens (inference/think_hold.py; the laguna advisory-opener finding).
    # A fresh sampler instance per stream: the token counter is stream state.
    if th:
        from inference.think_hold import ThinkHoldSampler

        _add_custom(params, ThinkHoldSampler(int(th["token_id"]), int(th["n"])), _s)
        logger.info(
            "🤔 think-hold armed (batched): ban token %d for first %d tokens",
            int(th["token_id"]),
            int(th["n"]),
        )

    # Think-shut — request-level close-tag ban while no thought is open
    # (inference/think_shut.py; Qwen 3.8 closing a thought it never opened).
    # A fresh sampler instance per stream: whether a thought is open is
    # stream state. Never together with think-hold: that one engages when
    # the prompt prefills the opener, this one when it does not.
    if ts:
        from inference.think_shut import ThinkShutSampler

        _add_custom(
            params, ThinkShutSampler(int(ts["close_id"]), int(ts["open_id"])), _s
        )
        # Said once: it is armed on every stream of a thinking-off config.
        global _think_shut_said
        if not _think_shut_said:
            _think_shut_said = True
            logger.info(
                "🤔 think-shut armed (batched; said once): token %d cannot be "
                "sampled until token %d has opened a thought",
                int(ts["close_id"]),
                int(ts["open_id"]),
            )

    return params


def sampling_settings(params: Any, sampling_kwargs: Dict[str, Any]) -> dict:
    """What a token record says of its request's sampler chain, JSON-safe:
    every field of the resolved SamplingParams (the chain's order in
    ``samplers``, each logit bias as [id, bias]), and the ban samplers'
    payloads in place of the objects built from them. The penalties and DRY
    start each generation empty, so the record's own tokens are all they saw."""
    out = {
        f.name: getattr(params, f.name)
        for f in dataclasses.fields(params)
        if f.name != "custom_samplers"
    }
    out["samplers"] = [s.name for s in params.samplers]
    for name in ("logit_bias", "logit_bias_eog"):
        out[name] = [[int(b.token), float(b.bias)] for b in getattr(params, name)]
    out["preserved_tokens"] = sorted(params.preserved_tokens)
    out["grammar_triggers"] = [str(t) for t in params.grammar_triggers]
    for name in ("think_hold", "think_shut"):
        out[name] = sampling_kwargs.get(name)
    return out


@dataclass
class StreamState:
    """Live engine-side state of one stream (decode thread only)."""

    stream_id: str
    req: StreamRequest
    slot: SeqSlot
    pipeline: TokenPipeline
    sampling: Any  # LlamaSamplingContext
    has_grammar: bool
    effective_max: int
    phase: StreamPhase = StreamPhase.PREFILL
    n_past: int = 0
    prompt_pos: int = 0
    last_token: Optional[int] = None
    i_batch: int = -1
    completion_tokens: List[int] = field(default_factory=list)
    gen_start_pos: int = 0
    mark: tuple = (0, 0)  # (n_past, prompt_pos) rewind point per step
    t_submit: float = 0.0
    t_first_token: Optional[float] = None
    t_prefill_done: Optional[float] = None
    end_reason: Optional[str] = None
    # Tokens drafted for this step (speculative decoding); their rows follow
    # the stream's last token in the batch. Cleared after the step.
    draft: List[int] = field(default_factory=list)
    # The stream's turn checkpoint has been taken (StreamRequest.checkpoint_at).
    checkpointed: bool = False
    # The token record as it grows (EngineOptions.token_records); None once
    # closed, and on an engine that keeps none.
    record: Any = None
    # The generation ended on an end-of-generation token (sampled, recorded,
    # and not in completion_tokens).
    ended_by_token: bool = False


# ----------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------

_MIN_PREFILL_BUDGET = 16

# Smallest generation worth admitting. Below this the turn burns a seat, a
# prefill and a round-trip to produce nothing usable, so the request waits for
# capacity instead.
_MIN_ADMIT_BUDGET = 512
#: Seconds between "does not fit" logs for one queued request.
_FIT_LOG_EVERY_S = 60.0
# The queue's liveness backstop. A queued request that does not fit while NO
# stream is running cannot be helped by waiting: only a session ending or a
# snapshot purge frees cells then. It is failed (retriable) after this grace
# instead of waiting forever, and the stalled queue is re-checked at this
# poll instead of spinning the decode thread (2026-12-01: a session turn on a
# 4,096-cell pool queued 1.5 h with a core busy and the GPU idle).
_STALL_GRACE_S = 30.0
_STALL_POLL_S = 0.5
#: How often an idle engine of a split model asks whether its member is lost (an
#: atomic read; the loader itself pings an idle member every second).
_SPLIT_POLL_S = 1.0
# End reason for a stream ended early by KV pressure. Callers MUST be able to
# tell this from a natural stop: the response carries real content and stops
# BELOW max_tokens, so the derived "tokens_generated >= max_tokens" truncation
# test does not fire for it.
_END_KV_PRESSURE = "kv_pressure_truncated"
# End reason for a generation stopped by its own token budget. Distinct from
# "completed" because the ENGINE's budget can be lower than the caller's
# max_tokens (admission sizes against free cells), so the caller's
# `tokens_generated >= max_tokens` test cannot detect this cut either.
_END_LENGTH = END_LENGTH  # shared with the vision loop (decode_constants)
# Held back from the pool when sizing admissions: the batch being decoded, the
# transient cells of a stream mid-join, and ordinary accounting drift. The
# reactive ladder (_relieve_pressure) remains the backstop — this is a margin,
# not a guarantee.
_POOL_SLACK = 256

# ── PRESSURE LADDER PACING ──────────────────────────────────────────
#
# THE LIVELOCK THIS EXISTS TO PREVENT (2026-08-24/25, 3h38m outage).
# _ensure_batch used to double _live_prefill_budget at the top of EVERY
# _step, "one doubling per step, upstream-style". _relieve_pressure
# halves it on a pressure event. The two cancelled: 1024 -> doubled to
# 2048 -> build a 2048-row batch -> decode returns 1 -> halve to 1024 ->
# next step doubles straight back. The ladder could therefore never
# descend to _MIN_PREFILL_BUDGET, which made rung 2 (evict/force-window)
# UNREACHABLE while any stream sat in PREFILL. 2,288,327 no-progress
# decodes, GPU idle, a 396 MB log of one repeated line.
#
# The fix is a rule, not a number: THE BUDGET GROWS ON EVIDENCE OF
# SUCCESS, NEVER ON THE PASSAGE OF A STEP. Any value >= 2 breaks the
# livelock; 4 keeps time-to-first-token recovery brisk after a transient.
_PREFILL_RECOVERY_STEPS = 4
# Consecutive pressure steps before the decode thread yields. The ladder
# terminates on its own (rung 2 retires exactly one stream per event), so
# reaching this means something OUTSIDE the step loop holds the pool.
_PRESSURE_BACKOFF_AFTER = 8
_PRESSURE_BACKOFF_STEP_S = 0.02
_PRESSURE_BACKOFF_MAX_S = 0.25
# Absolute backstop. Pressure this many steps running, with the ladder at
# its floor, means no admission on this pool is survivable. Clearing the
# engine is recoverable — every caller retries — and spinning is not.
_PRESSURE_GIVE_UP = 64


@dataclass(frozen=True)
class CacheProfile:
    """What the engine may do to the shared cache: one description, built by
    the backend from the config's cache strategy and the loaded model.

    ``restricted``: the restricted memory profile (cache_strategy
    hybrid_batched / windowed_batched): whole-seq fork, append and clear
    only -- no window slide, llama.cpp's head splice or flow pin (a head
    swap is the stale-body splice, on recurrent state only), and every tail
    cut verified. ``recurrent``: the model carries recurrent state (a draft's
    rejected rows can be cut only inside its rollback ring). ``swa_window``:
    the sliding window of windowed caches (swa_full off), else 0 (the rewind
    checks a cut against it). ``full_window``: the full profile's, the window
    of a model whose window layers have a full-size cache (swa_full), else 0
    (module doc, A WINDOW LOST UNDER A CUT). ``rs_ring``: the recurrent-state
    snapshots a sequence the context granted (n_rs_seq), 0 = none. ``seq_streams``: the
    cache keeps a window stream per sequence (llama.cpp's dsv4 cache): a copy
    between two sequences is of the whole sequence, into cells of the
    destination's own, and nothing below a sequence's last position can be
    read as held (module doc, TURN CHECKPOINTS)."""

    restricted: bool = False
    recurrent: bool = False
    swa_window: int = 0
    full_window: int = 0
    rs_ring: int = 0
    seq_streams: bool = False

    @property
    def strategy(self) -> str:
        """The cache strategy this profile serves (core/config.CacheStrategy),
        named from what the loaded model is: a restricted profile on a model
        with recurrent state is hybrid_batched, else windowed_batched."""
        if not self.restricted:
            return "batched"
        return "hybrid_batched" if self.recurrent else "windowed_batched"

    def draft_refusal(self, block: int) -> Optional[str]:
        """Why a draft of *block* tokens cannot run on this cache, or None if
        it can. Rejected draft rows are cut with a tail seq_rm, which recurrent
        state takes only inside its rollback ring (n_rs_seq), and a step undone
        under KV pressure cuts the last token with them: the ring must be
        longer than the block. A cache without recurrent state needs no ring
        (the restricted profile on windowed caches has its cuts checked against
        the window, see BatchedEngine._rewind_seq)."""
        if self.recurrent and int(self.rs_ring) <= int(block):
            return f"rollback ring {int(self.rs_ring)} cannot hold a block of {block}"
        return None


@dataclass
class EngineOptions:
    """The rest of how the backend configures the engine (beyond its cache
    profile and its drafter). The first three are config settings and have no
    default here (the config's schema states it), nor has the fourth, the
    engine's name; the rest default to off.

    ``family``: the format family (its traits decide the session final-channel
    stop).
    ``count_shared_head_once``: resources.count_shared_head_once (_shared_len).
    ``long_cycle_guard``: generation.long_cycle_guard_enabled.
    ``model_name``: the name requests reach this engine's model by:
    inference.capacity.PRIMARY for the primary, else the registry name a
    secondary was loaded under (LlamaCppBackend.served_name). Its capacity
    snapshot is published under it and dropped at shutdown
    (inference/capacity.py, rule 5). No default: a default would be the
    primary's, and every engine publishing as the primary is the bug this
    field ended (2026-12-21).
    ``repetition_guard``: a fresh degenerate-repetition guard a generation, or
    None for the default RepetitionGuard (the factory may itself return None:
    no guard). ``spec_max_streams``: draft only while at most this many
    streams write (model.speculative_max_streams; None = at any load).
    ``draft_scheme``: the initial block by load (set_draft_scheme).
    ``on_unservable``: called with the unhealed count when it reaches
    UNHEALED_LIMIT. ``split``: the live split of a model split across
    machines (inference/split_link.SplitWatch: ``lost()``, ``why()``,
    ``follow_start()``), None
    for a model that runs here alone. ``extra_occupancy`` / ``extra_occupancy_by_key``: cells
    held on the backend's snapshot band, in all and per pin key (cached ints
    only: they run on the decode thread). ``token_records``: where each
    generation's token record goes (inference/token_record.TokenRecordStore;
    generation.token_record), None to keep none. ``lean``: a streamed model's
    routing lean (core/routing_lean.RoutingLean), None for any other model."""

    family: str
    count_shared_head_once: bool
    long_cycle_guard: bool
    model_name: str
    repetition_guard: Optional[Callable[[], Any]] = None
    spec_max_streams: Optional[int] = None
    draft_scheme: Optional[Sequence[int]] = None
    on_unservable: Optional[Callable[[int], None]] = None
    split: Any = None
    extra_occupancy: Optional[Callable[[], int]] = None
    extra_occupancy_by_key: Optional[Callable[[], Dict[str, dict]]] = None
    token_records: Any = None
    lean: Any = None


class _AdmitVerdict(Enum):
    ADMIT = "admit"
    QUEUE = "queue"  # no room now; retry when a stream retires
    IMPOSSIBLE = "impossible"  # cannot fit even against pinned-only occupancy


class HeadSplice(Enum):
    """What BatchedEngine.splice_stale_body_sync did to a seat (module doc,
    HEAD SWAP ON THE RESTRICTED PROFILE)."""

    #: [new head][body]: the body's cells and its recurrent state are the old
    #: head's (stale). The seat's other bookkeeping is unchanged.
    SPLICED = "spliced"
    #: The seat held its head alone, or nothing (scrubbed, its cells lost): the
    #: head was forked whole onto it, exactly as a new session's seat is.
    INSTALLED = "installed"
    #: Refused: the head's token count differs from the seat's head, so the
    #: body's positions would not follow. The seat is untouched.
    UNEQUAL = "unequal"
    #: The assembly on the scratch did not end where the seat does: the copy
    #: was refused or wrong. The scratch is cleared; the seat is untouched.
    UNVERIFIED = "unverified"
    #: The assembly verified but the seat did not after the move: the seat is
    #: scrubbed (_scrub_seat), and its session replays its history.
    SCRUBBED = "scrubbed"
    #: No splice was possible: a draft's rejected rows were cut from the seat
    #: inside the rollback ring and llama.cpp applies that cut only at the
    #: seat's next decode (TURN CHECKPOINTS, "With a drafter"), so a copy of
    #: the body would take its recurrent state from before the cut. The seat
    #: was cleared (which drops the pending cut with its cells) and the head
    #: forked whole onto it; its session replays its history under the new
    #: head. Exact, at the price of one re-read of that history. The same on
    #: a cache that keeps a stream per sequence when its tail copy cannot run
    #: (memory_seq_cp_tail_ok: a body shorter than the raw window, a bundle
    #: without the copy): the head moved onto the cleared seat whole.
    REPLAYED = "replayed"


#: How a token record says its stream ended, where the engine's own end reasons
#: (completed, length, abandoned, ...) do not: a failure, and a guard's abort.
_RECORD_FAILED = "failed"
_RECORD_DEGENERATE = "degenerate"


def _record_reason(reason: Optional[str], error: Optional[BaseException]) -> str:
    if error is None:
        return reason or "completed"
    degenerate = isinstance(error, CodedError) and error.code == DEGENERATE
    return _RECORD_DEGENERATE if degenerate else _RECORD_FAILED


class BatchedEngine:
    """Owns the single context's decode thread and all seq lifecycle."""

    def __init__(
        self,
        llama: Any,
        seq_map: SeqMap,
        *,
        n_batch: int,
        capture_dir: str,
        options: EngineOptions,
        prefill_chunk: Optional[int] = None,
        persona_heads: Optional[Dict[str, PersonaHead]] = None,
        sampler_factory: Optional[Callable[[StreamRequest], Any]] = None,
        is_eog: Optional[Callable[[int], bool]] = None,
        seats: Optional[List[SeqSlot]] = None,
        rebuild_fn: Optional[Callable[[], None]] = None,
        profile: Optional[CacheProfile] = None,
        drafter: Any = None,
        reasoning_heads: Optional[Dict[str, PersonaHead]] = None,
    ):
        self._llama = llama  # the primary Llama instance (owns ctx/model)
        # What the engine may do to the cache (CacheProfile); the restricted
        # profile runs the stateless subset only (module doc).
        self.profile = profile or CacheProfile()
        self.options = options
        self.h_hybrid_refusals = 0  # unsafe ops refused before reaching llama.cpp
        self.h_hybrid_scrubs = (
            0  # seats emptied because their state could not be cut back
        )
        self._seq_map = seq_map
        self._n_batch = n_batch
        self._prefill_chunk = min(prefill_chunk or n_batch, n_batch)
        self._live_prefill_budget = self._prefill_chunk
        # Pressure-ladder pacing; see the constants above for the incident.
        self._clean_steps_since_pressure = 0
        self._consecutive_pressure = 0
        # Seams: tests record instead of sleeping the decode thread, and set
        # the clock admission's queue reads (the fit log, the stall grace).
        self._sleep = time.sleep
        self._now = time.monotonic
        # The queue head failed to fit with nothing running (the backstop).
        self._queue_stalled = False
        self.h_queue_stall_failures = 0
        self._persona_heads: Dict[str, PersonaHead] = dict(persona_heads or {})
        # point line -> head
        self._reasoning_heads: Dict[str, PersonaHead] = dict(reasoning_heads or {})
        # Stateless flow cache (batched): key -> FlowPin on the seq map's flow
        # band. LRU to the band size; cleared on context rebuild (cells die).
        self._flow_pins: "OrderedDict[str, FlowPin]" = OrderedDict()
        self.h_flow_builds = 0
        self.h_flow_hits = 0
        self.h_flow_evicts = 0
        self._capture_dir = capture_dir
        # Injectable binding touchpoints (unit tests run without the
        # native lib; production uses the defaults below).
        self._sampler_factory = sampler_factory or self._default_sampler_factory
        self._is_eog = is_eog or self._default_is_eog
        # All working seats (for fatal-latch flagging) + the backend's
        # context-rebuild hook (runs ON the decode thread after a latch).
        self._seats: List[SeqSlot] = list(seats or [])
        for seat in self._seats:
            seat._engine_ref = self  # purge_to routes through this engine
        self._rebuild_fn = rebuild_fn

        self._streams: Dict[str, StreamState] = {}
        self._waiting: List[StreamRequest] = []  # admitted when a seat frees
        self._batch: Any = None  # own LlamaBatch, lazily allocated
        self._embd_batch: Any = None  # lazy; batched-vision installs only
        self._embd_batch_width = 0

        self._join_inbox: List[StreamRequest] = []
        self._control_inbox: List[tuple] = []  # (fn, Future)
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)

        self._paused = False
        self._drained = threading.Event()
        self._shutdown = False
        self._fatal: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None

        # Health counters (read by the backend's get_health_status)
        self._h_steps = 0
        self._h_kv_pressure_events = 0
        self._h_forced_windows = 0
        self._h_evictions = 0
        self.h_runaway_captures = 0
        self.h_final_channel_stops = 0
        self.h_decode_failures = 0
        self.h_latch_heals = 0
        # CONSECUTIVE fatal decodes that a context rebuild did NOT fix: the
        # number that tells a healable fault from an unservable configuration.
        # -3 has several causes and most of them heal (SWA-boundary corruption
        # on a pinned prefix, a one-off command-buffer failure): the rebuild
        # clears the latch and work resumes, so the first -3 must not stop the
        # server. What does not heal is a configuration whose decode cannot
        # fit: on 2026-07-28 the Hy3 ladder loaded at n_ctx 49152 and 65536,
        # reported healthy, failed EVERY decode with -3, and the next rung
        # rebooted the machine while holding 108 GB of weights. A
        # heal-then-fail-again loop is that state, two rungs before the crash.
        # Reset by any decode that lands (_decode_landed).
        self.h_unhealed_decode_failures = 0
        self._healed_since_failure = False
        # Streams failed ALONE by the seq/KV agreement check in _step instead
        # of taking the whole shared batch down with them.
        self.h_seq_conflicts = 0
        # Occupied-seat clears refused — each one is a PREVENTED seq-wedge;
        # a nonzero count means some caller's seat bookkeeping went stale.
        self.h_clear_refusals = 0
        # Turn checkpoints (module doc): taken, restored, restores that did
        # not verify (the seat was scrubbed), and dropped (consumed without a
        # restore, replaced, or gone with the seat's cells). Every capture
        # ends in exactly one of the other three, or is still armed.
        self.h_checkpoint_captures = 0
        self.h_checkpoint_restores = 0
        self.h_checkpoint_restore_failures = 0
        self.h_checkpoint_drops = 0
        # cuts on the full profile that found the seat's window gone, and flow
        # prefixes not pinned for the same reason (_cut_held, _capture_flow)
        self.h_window_losses = 0
        # heads READ onto a sequence (_head_onto, an unpinned head): each is
        # a decode of the head's tokens inside a control op
        self.h_head_reads = 0
        # With a drafter (module doc, TURN CHECKPOINTS, "With a drafter"): the
        # cuts of a draft's rejected rows from a seat whose checkpoint is
        # armed, and of them the cuts in the seat's first decode after the
        # copy onto its spare (the state still shared with the spare when
        # the decode began). The onboarding gate reads the second: a gate run
        # in which it stayed 0 measured nothing of the pairing.
        self.h_checkpoint_draft_cuts = 0
        self.h_checkpoint_copy_cuts = 0
        # Seats copied onto their spare and not decoded since (the copy's
        # state still shared), and seats whose last decode's rejected rows
        # were cut inside the rollback ring and not decoded since (llama.cpp
        # applies such a cut at the sequence's next decode). Seq ids; decode
        # thread only.
        self._copied_seqs: set = set()
        self._ring_cut_seqs: set = set()
        # Speculative drafter (inference/speculative_dflash.DFlashDrafter)
        # when the config asks for it; None = plain (and after it is disabled).
        self._spec: Any = drafter
        if drafter is not None:
            # the drafter's mirror reads where a seat's next row lands
            drafter.next_row = self.next_row
        self.h_draft_cut_refusals = 0
        # The block by load (config model.speculative_scheme): entry i is
        # the drafts a stream when i + 1 streams are writing; 0 or past the
        # end = plain. Set with set_draft_scheme; None = n_max at any load
        # (options.spec_max_streams applies).
        self._spec_scheme: Optional[Tuple[int, ...]] = None
        if self.options.draft_scheme is not None:
            self.set_draft_scheme(self.options.draft_scheme)
        self.h_draft_stand_downs = 0  # steps decoded plainly by the load rule
        # Steps whose drafting streams decoded ahead of the rest (_cut_alone).
        self.h_split_steps = 0
        self._step_decodes = 0  # decodes in the step under way
        # The block the last _draft_for chose (0 = the step decodes plainly).
        self._step_block = 0
        # STEP PROFILE: what a step of pure decoding costs and yields, by
        # (streams writing, block). Steps that also prefill, or that KV
        # pressure undid, are left out: their rows are another cost. This is
        # what onboarding/draft_scheme.py reads to choose a scheme -- tokens a second
        # with exactly that many streams writing, with no tail of a stretch in
        # it. A dict update a step; read with step_profile().
        self._profile: Dict[Tuple[int, int], List[float]] = {}
        self._profile_lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------

    def start(self) -> None:
        # Publish the empty, fully-available pool BEFORE the decode thread
        # exists. Engine state is quiescent here, which is the precondition
        # capacity_fields() documents (it walks _streams/_seats that the
        # decode thread mutates), so this is the one moment a publish from
        # the caller's thread is race-free.
        #
        # WHY. Every other publish is an occupancy change (admit, retire,
        # pause, resume), so a freshly booted engine that receives no request
        # has published NOTHING: Subscription.capacity has no first frame to
        # yield and health.capacity (the poll rung) reads the same empty
        # BUS.latest(). Measured 2026-09-06 05:03: a mission started against
        # such an engine settled its feed on `legacy` (cells unknown), its
        # local lanes were admitted with free_cells=0, sized a budget nothing
        # fit, and idled -- so no request was ever sent to seed the bus. One
        # 4-token completion flipped it to ws with 125,104 free cells in 2 s.
        # A scheduler must never depend on traffic to learn that the pool is
        # empty; the engine says so the moment it can.
        self._publish_capacity()
        self._thread = threading.Thread(
            target=self._run, name="llmvp-decode", daemon=True
        )
        self._thread.start()

    def shutdown(self, timeout: float = 10.0) -> None:
        with self._wake:
            self._shutdown = True
            self._wake.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        if self.options.token_records is not None:
            # The replies waiting on their record, and the vocabulary its
            # writer reads: both before the caller frees the model.
            self.options.token_records.stop()
        # The model's capacity goes with its engine (inference/capacity.py,
        # rule 5): until 2026-12-21 an unloaded secondary's last snapshot,
        # one stream live, stood as the server's. _publish_capacity is a
        # no-op from here, so a decode thread that outlived the join cannot
        # put it back.
        from inference.capacity import BUS

        BUS.drop(self.options.model_name)

    # -- inboxes (any thread) ---------------------------------------------

    def submit(self, req: StreamRequest) -> str:
        stream_id = uuid.uuid4().hex[:12]
        req.request_id = req.request_id or stream_id
        req._stream_id = stream_id  # type: ignore[attr-defined]
        with self._wake:
            if self._shutdown:
                raise shutdown_error(self.options.model_name)
            if self._fatal is not None:
                raise RetriableEngineError(f"engine unavailable ({self._fatal})")
            self._join_inbox.append(req)
            self._wake.notify_all()
        return stream_id

    def cancel(self, stream_id: str) -> None:
        """Consumer-side abandonment: retire the stream at the next step
        boundary (never blocks the caller)."""

        def _do_cancel() -> None:
            s = self._streams.get(stream_id)
            if s is not None and s.phase is not StreamPhase.DONE:
                self._retire_abandoned(s)

        try:
            self.control(_do_cancel)
        except RuntimeError:
            pass  # engine already down — stream is dead anyway

    def control(self, fn: Callable[[], Any]) -> "concurrent.futures.Future":
        fut: concurrent.futures.Future = concurrent.futures.Future()
        with self._wake:
            if self._shutdown:
                raise shutdown_error(self.options.model_name)
            self._control_inbox.append((fn, fut))
            self._wake.notify_all()
        return fut

    def evict_all_streams(self, reason: str) -> int:
        """Retire EVERY live stream with a retriable error (context-refresh
        drain deadline). Runs on the decode thread via the control inbox —
        the same retire path as KV-pressure eviction, so clients recover
        through their existing retry logic. Returns the victim count."""

        def _do() -> int:
            from inference import runaway_capture

            victims = [
                s
                for s in list(self._streams.values())
                if s.phase is not StreamPhase.DONE
            ]
            for s in victims:
                # CAPTURE BEFORE RETIRING. A stream evicted here has produced
                # real text that no one will ever see: the client gets a
                # retriable error and the tokens are dropped on the floor.
                # Only the consumer-abandoned path captured, so the single
                # most interesting generation of the 2026-07-30 sweep — 60,659
                # tokens over 33 minutes, guillotined by the 1800s timed
                # refresh — left NO record anywhere: not in the trace, not in
                # runaway_captures, not in interactions.jsonl. It could not be
                # told apart from rambling without its text, which is the
                # whole question a long generation raises.
                if len(s.completion_tokens) >= runaway_capture.CHECK_INTERVAL:
                    self.h_runaway_captures += 1
                    s.pipeline.dump_capture(f"evicted mid-generation: {reason}")
                self._retire(s, error=RetriableEngineError(reason))
            return len(victims)

        return self.control(_do).result(timeout=30.0)

    def pause(self, timeout: float = 60.0) -> None:
        """Park the decode thread at the next step boundary."""
        self._drained.clear()
        with self._wake:
            self._paused = True
            self._wake.notify_all()
        if not self._drained.wait(timeout=timeout):
            raise TimeoutError("decode thread did not reach a step boundary")
        # THE REBUILD WINDOW. A paused engine still shows free cells, and a
        # scheduler reading only those would dispatch into a context that is
        # being rebuilt. The decode thread is parked at a step boundary here,
        # so reading engine state from this caller is race-free.
        self._publish_capacity()

    def resume(self) -> None:
        with self._wake:
            self._paused = False
            self._wake.notify_all()
        self._publish_capacity()

    # -- decode thread ----------------------------------------------------

    def _run(self) -> None:
        while True:
            with self._wake:
                while not (
                    self._shutdown
                    or self._paused
                    or self._join_inbox
                    or self._control_inbox
                    or self._has_active_streams()
                    # A queued admission must not sleep here: with no active
                    # streams the pool is usually at its emptiest, so
                    # _drain_waiting succeeds on the next pass. Without this
                    # the engine can idle forever holding work it can run.
                    # Usually -- pinned sessions and snapshots hold cells no
                    # stream will free, so a STALLED queue is polled instead
                    # of spun (the backstop in _drain_waiting ends it).
                    or (self._waiting and not self._queue_stalled)
                ):
                    if self._waiting:
                        self._wake.wait(timeout=_STALL_POLL_S)
                        break
                    split = self.options.split is not None
                    self._wake.wait(timeout=_SPLIT_POLL_S if split else None)
                    if self._member_lost():
                        break  # lost while idle: parked below
                # A pool with nothing live is the one moment the ladder is
                # certainly stale: whatever caused the pressure is gone.
                # Reset here so a transient does not tax the next request's
                # time-to-first-token for the life of the process.
                if not self._streams and (
                    self._live_prefill_budget != self._prefill_chunk
                ):
                    self._live_prefill_budget = self._prefill_chunk
                    self._clean_steps_since_pressure = 0
                    self._consecutive_pressure = 0
                if self._shutdown:
                    # A secondary's work fails MODEL_UNLOADED or
                    # MODEL_NOT_LOADED: its model is gone (shutdown_error).
                    self._answer_everyone_at_shutdown(
                        shutdown_error(self.options.model_name)
                    )
                    return
                if self._paused:
                    self._drained.set()
                    while self._paused and not self._shutdown:
                        self._wake.wait()
                    continue
                controls = self._control_inbox
                self._control_inbox = []
                joiners = self._join_inbox
                self._join_inbox = []

            for fn, fut in controls:
                if fut.set_running_or_notify_cancel():
                    try:
                        fut.set_result(fn())
                    except BaseException as exc:  # surfaced via the Future
                        if getattr(exc, "rc", None) == DECODE_MEMBER_LOST:
                            # a head read, an image: the same answer a stream gets
                            exc = RetriableEngineError(str(exc))
                        fut.set_exception(exc)
            if self._member_lost():
                self._park_member_lost(joiners)
                continue
            for req in joiners:
                self._join(req)
            self._sweep_closed_bridges()
            # Capacity may have freed since the last pass (a stream retired, a
            # session released its seat) — retry anything parked for room.
            self._drain_waiting()
            if self._has_active_streams():
                try:
                    self._step()
                except RuntimeError as exc:
                    self._on_fatal(exc)
                else:
                    # ret == 1 raises nothing, so a step that made no
                    # progress is invisible above this loop. This is what
                    # makes sustained pressure finite and observable.
                    self._pressure_backoff()

    def _has_active_streams(self) -> bool:
        return any(s.phase is not StreamPhase.DONE for s in self._streams.values())

    def _sweep_closed_bridges(self) -> None:
        for s in list(self._streams.values()):
            if s.req.out.closed and s.phase is not StreamPhase.DONE:
                self._retire_abandoned(s)

    # -- admission ----------------------------------------------------------

    # -- a forked head is the head's cells, not a copy of them ---------------
    #
    # A seat is prepared by forking a pinned head (memory_seq_cp), and under
    # kv_unified — which this engine requires — a fork adds the seat's id to
    # the head's cells: N seats behind one head hold the head ONCE. The
    # counting below has always been by POSITION, every seat at its full
    # length with its head in it. That is exact where it was written (a 2k
    # head under 40k generations) and N times too much where the head is the
    # bulk of every seat: Kippa's 21,621-token head under 1k answers needed a
    # 53,248-cell pool to admit TWO streams, while 24 forks of that head
    # decoded side by side in 32,768 cells (2026-11-22, gemma-4-31b driven
    # directly). `count_shared_head_once` (resources.count_shared_head_once,
    # default False; EngineOptions) counts each pinned head once and each seat
    # by what lies beyond its fork. Off, every number below is what it always
    # was.

    def _shared_len(self, seat: Any) -> int:
        """Leading cells of `seat` that belong to a pinned head. `static_len`
        is only ever set by a fork of one (prepare_seat, the refork paths, the
        reasoning head swap) and zeroed by a bare clear."""
        if not self.options.count_shared_head_once or seat is None:
            return 0
        return int(getattr(seat, "static_len", 0) or 0)

    def _head_cells(self) -> int:
        """The pinned heads themselves, once each — held on their own seqs,
        which the per-seat sums never visit."""
        if not self.options.count_shared_head_once:
            return 0
        heads = list(self._persona_heads.values()) + list(
            self._reasoning_heads.values()
        )
        return sum(int(h.n_tokens) + int(getattr(h, "cell_debt", 0)) for h in heads)

    def _persona_debt(self, slot: SeqSlot) -> int:
        """The media cell debt a seat books for its persona's head
        (_fork_debt), for a whole-sequence install of something pinned above
        that head (a session snapshot, a flow prefix); 0 without the head."""
        head = self._persona_heads.get(slot.persona)
        return self._fork_debt(head) if head is not None else 0

    def _fork_debt(self, head: "PersonaHead") -> int:
        """The head's media cell debt as a seat forking it books it: none when
        the head is counted once (_head_cells holds it), all of it otherwise."""
        return 0 if self.options.count_shared_head_once else int(head.cell_debt)

    def _pinned_occupancy(self) -> int:
        """Cells that will still be held after every evictable stream is gone.

        Pinned session seats keep their KV between turns by design, and each
        persona's static head is resident. This is the irreducible floor — a
        request that cannot fit above it can never be admitted, however long it
        waits, so it is failed rather than queued forever.

        The reasoning band's heads on the restricted profile are in it too
        (_reasoning_band_cells): unlike the snapshot band, nothing ever purges
        them. Left out until 2026-12-16, a turn that could not fit above a
        long session and the band was queued behind nothing and failed as
        retriable after the stall grace.
        """
        held = self._head_cells() + self._reasoning_band_cells()
        for seat in self._seats:
            if seat.pinned:
                held += max(int(seat.n_tokens), int(seat.static_len))
            else:
                held += int(seat.static_len)
            held -= self._shared_len(seat)
        return held

    def _live_occupancy(self, exclude: Optional[StreamRequest] = None) -> int:
        """Cells currently spoken for by live streams, counting what each is
        ENTITLED to rather than what it has decoded so far.

        Counting `n_past` would under-count: a stream 500 tokens into a 40k
        budget will take those 40k, and admitting against its current position
        is exactly how the pool oversubscribes.
        """
        held = 0
        for s in self._streams.values():
            if s.phase is StreamPhase.DONE or (
                exclude is not None and s.req is exclude
            ):
                continue
            held += int(s.gen_start_pos) + int(s.effective_max)
            held -= self._shared_len(s.slot)
        return held

    def _band_occupancy(self) -> int:
        """Cells pinned OUTSIDE the seats: the flow band, plus whatever the
        backend holds on the snapshot band.

        Under kv_unified a `seq_cp` SHARES cells, so a band pin costs nothing
        while its source seat is alive — and then costs everything the moment
        that seat is cleared, invisibly. Counted nowhere before 2026-08-25,
        which is how admission came to believe 33,904 cells were free while
        the cache could not seat 2,048 rows.
        """
        held = 0
        for pin in self._flow_pins.values():
            held += int(getattr(pin, "n_tokens", 0) or 0)
        return held + self._snapshot_band_net() + self._reasoning_band_cells()

    def _reasoning_band_cells(self) -> int:
        """The reasoning band's heads on the restricted profile. There each
        level's head is a WHOLE copy (a recurrent state cannot be grafted, so
        it shares no cell with the persona head), held on its own sequence,
        which no per-seat sum visits. Counted here unless
        count_shared_head_once already counts every head once (_head_cells).
        A seat that sits on a level's head books its fork too (static_len),
        so this over-counts by one head for each such seat: on the safe side.

        Uncounted until 2026-12-16: on Inkling 2 Mini admission promised a
        session at 104,805 cells the 8,216 cells four pinned heads were
        holding, and the turn was cut by KV pressure at 512 tokens."""
        if not self.profile.restricted or self.options.count_shared_head_once:
            return 0
        return sum(
            int(h.n_tokens) + int(getattr(h, "cell_debt", 0))
            for h in self._reasoning_heads.values()
        )

    def _snapshot_band_net(self) -> int:
        """Snapshot-band cells counted nowhere else. A pin shares cells two ways,
        and each is counted once:
          - with a live seat forked from it or captured into it: the longest
            prefix a seat shares (SeqSlot.shared_pins, capped at what the seat
            still holds);
          - with its persona head: its first static_len cells ARE the head's
            (the seat it was captured from was forked from the head). A seat
            holding that head already counts them (its static_len); with no
            such seat, the first pin of the persona carries them.
        """
        by_key = self.options.extra_occupancy_by_key
        if by_key is not None:
            try:
                pins = dict(by_key() or {})
            except Exception:  # noqa: BLE001 — never break the decode thread
                pins = None
            if pins is not None:
                net = 0
                heads_counted = {
                    seat.persona for seat in self._seats if int(seat.static_len) > 0
                }
                for key, pin in pins.items():
                    if not isinstance(pin, dict):  # a bare cell count
                        pin = {"cells": int(pin), "static_len": 0, "persona": None}
                    cells, persona = int(pin["cells"]), pin.get("persona")
                    shared = 0
                    if persona in heads_counted:
                        shared = int(pin.get("static_len") or 0)
                    elif persona is not None:
                        heads_counted.add(persona)  # this pin carries the head
                    for seat in self._seats:
                        n = seat.shared_pins.get(key)
                        if n:
                            shared = max(shared, min(int(n), int(seat.n_tokens)))
                    net += max(0, cells - shared)
                return net
        fn = self.options.extra_occupancy
        if fn is not None:
            try:
                return int(fn() or 0)
            except Exception:  # noqa: BLE001 — never break the decode thread
                return 0
        return 0

    def _occupancy(self, exclude: Optional[StreamRequest] = None) -> int:
        """Per-seat max(pinned, live), SUMMED.

        The previous `max(live_total, pinned_total)` avoided double-counting a
        pinned seat mid-turn by under-counting everything else: four idle
        pinned seats at 8k plus two live streams at 20k read as 40k rather
        than 72k. Taking the max PER SEAT keeps the anti-double-count property
        without discarding the other seats.
        """
        live_by_seq: Dict[int, int] = {}
        for st in self._streams.values():
            if st.phase is StreamPhase.DONE or (
                exclude is not None and st.req is exclude
            ):
                continue
            if st.slot is None:
                continue
            seq = int(st.slot.seq)
            live_by_seq[seq] = (
                live_by_seq.get(seq, 0) + int(st.gen_start_pos) + int(st.effective_max)
            )
        held, seen = self._head_cells(), set()
        for seat in self._seats:
            seq = int(seat.seq)
            seen.add(seq)
            pinned = (
                max(int(seat.n_tokens), int(seat.static_len))
                if seat.pinned
                else int(seat.static_len)
            )
            # Media cell debt is PHYSICAL cache the position count cannot
            # see; it exists regardless of the pinned-vs-live view.
            held += max(pinned, live_by_seq.get(seq, 0)) + int(seat.cell_debt)
            # The seat's fork of its head is the head's cells (counted once,
            # above), whichever view — pinned or live — set the length.
            held -= self._shared_len(seat)
        # A live stream on a seq with no seat still holds real cells.
        held += sum(v for seq, v in live_by_seq.items() if seq not in seen)
        return held

    def _free_cells(self, n_ctx: int, exclude: Optional[StreamRequest] = None) -> int:
        """Cells available to a new stream right now."""
        if not n_ctx:
            return 0
        occupied = self._occupancy(exclude) + self._band_occupancy()
        return max(0, n_ctx - occupied - self._pool_slack)

    def _size_against_pool(
        self, req: StreamRequest, n_ctx: int, total: int
    ) -> "tuple[int, _AdmitVerdict]":
        """(effective_max, verdict) under the shrink-to-fit / queue-below-floor
        policy. `n_ctx` is the stream's own ceiling (its seat's window); the
        cells it competes for are the SHARED pool's (_pool_n_ctx). Falls back to
        today's per-stream bound when the pool size is unknown."""
        per_stream = min(req.max_tokens, (n_ctx - total) if n_ctx else req.max_tokens)
        pool_n = self._pool_for(n_ctx)
        if not pool_n:
            return per_stream, _AdmitVerdict.ADMIT

        prompt = len(req.prompt_tokens)
        pool = self._free_cells(pool_n, exclude=req)  # slack already removed
        usable = pool - prompt  # may be negative

        # THE PROMPT MUST FIT FIRST, AND WITH A GENERATION ABOVE IT.
        # Sizing on `usable` alone reads as "how much may this stream
        # generate" and hides the question that actually mattered on
        # 2026-08-24/25: could a 31,244-token prompt be PREFILLED at all?
        # It could not, and the engine spent 3h38m rediscovering that one
        # 2,048-row batch at a time.
        if usable < _MIN_ADMIT_BUDGET:
            # Once per request per minute: admission re-sizes a queued request
            # every pass (~65 ms), and on 2026-10-02 one waiting 17,844-token
            # prompt wrote 16,399 of the log's 27,310 lines.
            now = self._now()
            if now - req.fit_logged_at >= _FIT_LOG_EVERY_S:
                req.fit_logged_at = now
                logger.info(
                    "⏳ prompt %d tok does not fit: %d free cells (pool %d, "
                    "occupied %d, slack %d) leave %d for generation, floor %d",
                    prompt,
                    pool,
                    pool_n,
                    pool_n - pool - self._pool_slack,
                    self._pool_slack,
                    usable,
                    _MIN_ADMIT_BUDGET,
                )
            # Can it EVER fit? Compare against the irreducible floor. The
            # snapshot band stays OUT of it: pins are purgeable (their owners
            # purge them explicitly), so band pressure means wait, never
            # impossible. A wait that nothing running can end is the queue's
            # backstop's to fail, retriably (_drain_waiting, 2026-12-01).
            headroom = pool_n - self._pinned_occupancy() - self._pool_slack
            if headroom - prompt < _MIN_ADMIT_BUDGET:
                return 0, _AdmitVerdict.IMPOSSIBLE
            return 0, _AdmitVerdict.QUEUE

        if usable >= per_stream:
            return per_stream, _AdmitVerdict.ADMIT
        # Shrink: a smaller generation that COMPLETES beats a larger one that
        # gets evicted, because eviction discards everything.
        #
        # PROMPT, POOL AND RESIDUAL ARE THREE DIFFERENT NUMBERS. The previous
        # format string printed `free` for both placeholders, so the log read
        # "admitted at 2660 tokens ... 2660 free cells" — self-consistent,
        # and it never showed the 31,244-token prompt that was the whole story.
        logger.info(
            "✂️ stream admitted at %d tokens (asked %d): prompt %d tok, "
            "%d free cells, %d residual",
            usable,
            per_stream,
            prompt,
            pool,
            usable,
        )
        return usable, _AdmitVerdict.ADMIT

    # -- one routing lean a pass (core/routing_lean.py, 2026-12-25) ----------
    #
    # Streams that generate together share the lean, so a request with another
    # one is admitted when they have ended. In the order they arrived: from the
    # moment one waits for that, every newcomer goes behind it, those of the
    # lean in force too, or a steady flow of them would keep it waiting for
    # ever. The cost, on a config of many streams: at every change of lean
    # along the queue the pool runs empty down to its longest stream, so
    # requests that alternate leans are served one lean's group at a time. With
    # one stream (every split, and the streamed configs served so far) nothing
    # waits that would not have.

    def _waits_for_the_lean(self, req: StreamRequest) -> bool:
        lean = self.options.lean
        return lean is not None and req.lean != lean.now and self._has_active_streams()

    def _join(self, req: StreamRequest) -> None:
        """A request that has just arrived: admitted, or queued behind a
        change of lean (_drain_waiting takes it from there)."""
        lean = self.options.lean
        if lean is not None and (
            self._waits_for_the_lean(req)
            or any(r.lean != lean.now for r in self._waiting)
        ):
            self._waiting.append(req)
            logger.info(
                "⏳ stream queued: it runs at a routing lean of %s, the streams "
                "writing at %s (%d ahead of it)",
                lean_word(req.lean),
                lean_word(lean.now),
                len(self._waiting) - 1,
            )
            return
        self._admit(req)

    def _idle_lean(self) -> None:
        """Before a decode that no request asked for (a head read, an image
        installed): at the config's lean while nothing generates, else at the
        one in force, which the streams need."""
        lean = self.options.lean
        if lean is not None and not self._has_active_streams():
            lean.use(lean.config)

    def _drain_waiting(self) -> None:
        """Retry queued admissions once capacity may have freed. FIFO, and it
        stops at the first request that still does not fit so a large job is
        not starved by a queue of small ones behind it, and at the first that
        waits for the lean in force to be free."""
        while self._waiting:
            req = self._waiting[0]
            if req.out.closed:
                self._waiting.pop(0)
                continue
            if self._waits_for_the_lean(req):
                req.stalled_since = None
                self._queue_stalled = False
                return
            slot = req.slot
            n_ctx = (slot._n_ctx if slot else 0) or getattr(self._llama, "_n_ctx", 0)
            total = (int(slot.n_tokens) if slot else 0) + len(req.prompt_tokens)
            _, verdict = self._size_against_pool(req, n_ctx, total)
            if verdict is _AdmitVerdict.QUEUE:
                if self._has_active_streams():
                    # a running stream will retire and free cells: wait
                    req.stalled_since = None
                    self._queue_stalled = False
                    return  # still no room — leave it (and the rest) queued
                # Nothing is running, so waiting frees nothing; only a session
                # ending or a snapshot purge can. Give those a grace, then fail.
                now = self._now()
                if req.stalled_since is None:
                    req.stalled_since = now
                if now - req.stalled_since < _STALL_GRACE_S:
                    self._queue_stalled = True
                    return
                self._waiting.pop(0)
                self.h_queue_stall_failures += 1
                req.out.finish(RetriableEngineError(self._stall_message(req, n_ctx)))
                continue
            self._queue_stalled = False
            self._waiting.pop(0)
            self._admit(req)
        self._queue_stalled = False

    def _stall_message(self, req: StreamRequest, n_ctx: int) -> str:
        pool = self._pool_for(n_ctx)
        flow = sum(
            int(getattr(p, "n_tokens", 0) or 0) for p in self._flow_pins.values()
        )
        msg = (
            f"KV pool cannot seat this request and nothing is running to free "
            f"cells (waited {_STALL_GRACE_S:.0f} s): it needs {len(req.prompt_tokens)} "
            f"+ {_MIN_ADMIT_BUDGET} cells; the {pool}-cell pool holds seats "
            f"{self._occupancy(exclude=req)}, snapshots {self._snapshot_band_net()}, "
            f"reasoning band {self._reasoning_band_cells()}, "
            f"flow pins {flow}, slack {self._pool_slack}. End a session or purge "
            f"a snapshot, then retry."
        )
        logger.warning("⛔ %s", msg)
        return msg

    def _admit(self, req: StreamRequest) -> None:
        """Register a stream on its (pre-acquired) seat and build its
        per-stream sampler + pipeline. The seat's KV — persona head or live
        session — is already resident; only the dynamic prompt prefills."""
        slot = req.slot
        if slot is None:
            # v1 contract: callers acquire a seat first (acquire_instance),
            # exactly like the pool. Reaching here is a wiring bug.
            req.out.finish(RuntimeError("StreamRequest without a seat"))
            return
        slot._last_record = NoRecord.OFF  # never the seat's last request's
        refusal = self._checkpoint_refusal(req)
        if refusal is not None:
            req.out.finish(ValueError(refusal))
            return

        n_ctx = slot._n_ctx or getattr(self._llama, "_n_ctx", 0)
        total = slot.n_tokens + len(req.prompt_tokens)
        if n_ctx and total >= n_ctx:
            req.out.finish(
                PromptTooLarge(
                    f"Prompt ({total} tokens) exceeds context window ({n_ctx})",
                    scope="window",
                    prompt_tokens=total,
                    limit=n_ctx,
                )
            )
            return
        # Size against FREE cells, not the whole window. The line below used to
        # be `min(req.max_tokens, n_ctx - total)`, which is a per-STREAM bound —
        # but under batched decode n_ctx budgets the SUM of live streams, so
        # every stream can pass its own check while their total does not. That
        # is how a 48,318-token generation carrying 15 complete files reached
        # `KV cell pool exhausted` and was thrown away (2026-07-27 APEX arm).
        effective_max, verdict = self._size_against_pool(req, n_ctx, total)
        if verdict is _AdmitVerdict.QUEUE:
            # Not enough free cells for a useful generation. Park it; the decode
            # loop retries whenever capacity frees (a stream retires).
            self._waiting.append(req)
            logger.info(
                "⏳ stream queued: %d free cells < floor %d (pool %d, prompt %d)",
                self._free_cells(self._pool_for(n_ctx), exclude=req),
                _MIN_ADMIT_BUDGET,
                self._pool_for(n_ctx),
                total,
            )
            return
        if verdict is _AdmitVerdict.IMPOSSIBLE:
            pool, pinned = self._pool_for(n_ctx), self._pinned_occupancy()
            req.out.finish(
                PromptTooLarge(
                    f"Request cannot fit the KV pool: prompt {total} tokens + "
                    f"a minimum {_MIN_ADMIT_BUDGET}-token generation exceeds "
                    f"the {pool}-cell pool even with every evictable stream "
                    f"gone (resident/pinned occupancy {pinned} cells).",
                    scope="pool",
                    prompt_tokens=total,
                    limit=pool,
                    min_generation=_MIN_ADMIT_BUDGET,
                    pinned=pinned,
                )
            )
            return
        buffer_mode = effective_max <= BUFFER_MODE_MAX_TOKENS

        try:
            sampling = self._sampler_factory(req)
        except Exception as exc:  # noqa: BLE001 — bad grammar etc.
            req.out.finish(exc)
            return

        guard = self._make_repetition_guard()
        from inference.final_channel_stop import session_stop

        final_stop = session_stop(self.options.family) if req.session_mode else None

        # Lazy capture meta: the 768-token prompt-tail detok is paid at DUMP
        # time (rare), not per admission.
        def _meta(r=req):
            return build_capture_meta(
                self._llama, r.request_id, r.temperature, r.prompt_tokens
            )

        pipeline = TokenPipeline(
            self._llama,
            req.stop_texts,
            guard=guard,
            final_stop=final_stop,
            long_cycle_on=self._long_cycle_on(),
            buffer_mode=buffer_mode,
            capture_dir=self._capture_dir,
            capture_meta=_meta,
        )

        stream_id = getattr(req, "_stream_id", None) or uuid.uuid4().hex[:12]
        s = StreamState(
            stream_id=stream_id,
            req=req,
            slot=slot,
            pipeline=pipeline,
            sampling=sampling,
            has_grammar=req.grammar is not None,
            effective_max=effective_max,
            n_past=slot.n_tokens,
            gen_start_pos=slot.n_tokens + len(req.prompt_tokens),
            t_submit=time.monotonic(),
        )
        if not req.prompt_tokens:
            req.out.finish(ValueError("empty dynamic prompt"))
            return
        lean = self.options.lean
        if lean is not None:
            # nothing else generates, or it is theirs already (_join)
            lean.use(req.lean)
            slot._last_lean = req.lean
        if self.options.token_records is not None:
            kept = slot._last_record = self._open_record(s)
            s.record = None if isinstance(kept, NoRecord) else kept
        self._streams[stream_id] = s
        slot.streams_seen += 1
        logger.info(
            "🧵 stream %s admitted [seq %d, %s]: dynamic=%d tok, kv_base=%d, "
            "max_gen=%d%s",
            stream_id,
            slot.seq,
            slot.persona,
            len(req.prompt_tokens),
            slot.n_tokens,
            effective_max,
            " (buffered)" if buffer_mode else "",
        )
        if self._checkpoint_due(s):
            self._capture(s)  # checkpoint_at 0: the boundary is the seat as it is
        self._publish_capacity()  # occupancy grew

    # -- the step loop -------------------------------------------------------

    def _step(self) -> None:
        t_step = time.perf_counter()
        self._step_decodes = 0

        active = [s for s in self._streams.values() if s.phase is not StreamPhase.DONE]
        active = self._drop_inconsistent_seqs(active)
        for s in active:
            s.mark = (s.n_past, s.prompt_pos)
            s.i_batch = -1
            s.draft = []
        writing = [
            s
            for s in active
            if s.phase is StreamPhase.DECODING and s.last_token is not None
        ]
        written_before = sum(len(s.completion_tokens) for s in writing)

        # 0. Speculative drafts (DFlash): k tokens per DECODING stream whose
        # seq the drafter covers, never past the stream's own budget.
        self._step_block = 0
        drafts = self._draft_for(active)

        # 1-4. Rows, decode, sample: one pass, unless rows that may be cut
        # share the step with rows of another shape (_cut_alone). Those
        # streams decode first, a group at a time, and are sampled and cut
        # before anything else is decoded.
        rows = decode_rows = 0
        rest = active
        groups = self._cut_alone(active, drafts)
        if groups:
            self.h_split_steps += 1
            first: set = set()
            for group in groups:
                got = self._decode_pass(group, drafts, active, last=False)
                if got is None:
                    return  # KV pressure, relieved: the rest waits a step
                rows += got[0]
                decode_rows += got[1]
                first.update(s.stream_id for s in group)
            rest = [s for s in active if s.stream_id not in first]
        got = self._decode_pass(rest, drafts, active, last=True)
        if got is None:
            return
        if groups and got[0] == 0:
            # every row went in the passes above: the step landed with them
            self._consecutive_pressure = 0
            self._grow_prefill_budget()
        rows += got[0]
        decode_rows += got[1]

        if rows and writing and rows == decode_rows:
            self._profile_step(
                len(writing),
                self._step_block,
                sum(len(s.completion_tokens) for s in writing) - written_before,
                rows,
                time.perf_counter() - t_step,
            )

    def _cut_alone(
        self, active: List["StreamState"], drafts: Dict[str, List[int]]
    ) -> List[List["StreamState"]]:
        """The streams whose rows this step may have to cut, in groups that
        each go through the context as ONE pass of equal rows ahead of the
        rest of the step; [] when the step needs no such split. Drops from
        ``drafts`` what cannot go that way. DECODE THREAD.

        The hybrid profile's ring (llama.cpp n_rs_seq) holds the snapshots of
        the LAST PASS that wrote a sequence, at the cell the sequence had
        then. llama.cpp splits a decode whose sequences bring different
        numbers of rows into several passes (ubatches), and a later pass can
        move the cell of a sequence an earlier pass wrote and leave its
        snapshots behind. The cut that follows is then refused -- or taken,
        from a snapshot that is not the sequence's own, and the stream writes
        on from the wrong state with nothing to show for it. Measured
        2026-12-03 on bare Qwen3.8-27B, 16 seats drafting 3 beside reads: of
        2,070 cuts 5 were refused and 31 times a seat was left wrong (its
        next logits 2 to 10 off a clean recomputation; noise is 0.01). A
        rollback that is PENDING when a later decode moves the cell is
        carried along, so the cut only has to come before the next decode.

        So rows that may be cut never share a decode with rows of another
        shape: every stream with a whole block decodes first, is sampled and
        cut, and only then the plain rows and the reads follow. A shorter
        draft (a stream at the end of its budget) is dropped for the step,
        and a group holds no more rows than one pass takes (n_ubatch)."""
        if not drafts or not self.profile.restricted:
            return []
        block = max(len(d) for d in drafts.values())
        whole: List[StreamState] = []
        others = False
        for s in active:
            draft = drafts.get(s.stream_id)
            if draft is not None and len(draft) == block:
                whole.append(s)
                continue
            if draft is not None:
                del drafts[s.stream_id]
            if s.phase is StreamPhase.PREFILL or (
                s.phase is StreamPhase.DECODING and s.last_token is not None
            ):
                others = True
        per_pass = max(1, self._pass_rows() // (block + 1))
        if not others and len(whole) <= per_pass:
            return []  # the whole step is one pass of equal rows already
        return [whole[i : i + per_pass] for i in range(0, len(whole), per_pass)]

    def _pass_rows(self) -> int:
        """Rows the context takes in one pass (llama.cpp n_ubatch)."""
        return int(self._llama._ctx.int("n_ubatch"))

    def _decode_pass(
        self,
        streams: List["StreamState"],
        drafts: Dict[str, List[int]],
        active: List["StreamState"],
        last: bool,
    ) -> Optional[Tuple[int, int]]:
        """One decode of ``streams``' rows and the sampling that follows it
        (DECODE THREAD). ``last`` is the step's final pass: it alone carries
        the reads. Returns (rows, generation rows), (0, 0) with nothing to
        decode, or None when the decode met KV pressure -- handled here, and
        the step ends with it."""
        batch = self._ensure_batch()
        batch.reset()
        rows = 0
        touched: List[int] = []  # the seats this decode writes rows to

        # 1. Generation rows — one token per DECODING stream, then its drafted
        # tokens (logits on every row: each is a verification position).
        for s in streams:
            if s.phase is StreamPhase.DECODING and s.last_token is not None:
                batch.add_token(s.last_token, s.n_past, [s.slot.seq], True)
                touched.append(int(s.slot.seq))
                s.i_batch = rows
                rows += 1
                s.slot.input_ids.append(s.last_token)
                s.n_past += 1
                for tok in drafts.get(s.stream_id, ()):
                    batch.add_token(tok, s.n_past, [s.slot.seq], True)
                    rows += 1
                    s.slot.input_ids.append(tok)
                    s.n_past += 1
                    s.draft.append(tok)

        # 2. Chunked prefill interleave (join order).
        decode_rows = rows
        budget = min(self._live_prefill_budget, self._n_batch - rows) if last else 0
        for s in streams:
            if s.phase is not StreamPhase.PREFILL or budget <= 0:
                continue
            take = min(budget, len(s.req.prompt_tokens) - s.prompt_pos)
            if self.profile.restricted and not s.checkpointed:
                # The copy onto the spare must land between the decode that
                # holds the boundary's last row and the one that holds the
                # next: the chunk stops at the boundary.
                ck_at = s.req.checkpoint_at
                if ck_at is not None and s.prompt_pos < ck_at:
                    take = min(take, ck_at - s.prompt_pos)
            if take > 0:
                touched.append(int(s.slot.seq))
            for _ in range(take):
                tok = s.req.prompt_tokens[s.prompt_pos]
                is_last = s.prompt_pos == len(s.req.prompt_tokens) - 1
                batch.add_token(tok, s.n_past, [s.slot.seq], is_last)
                if is_last:
                    s.i_batch = rows
                    s.phase = StreamPhase.DECODING
                    s.t_prefill_done = time.monotonic()
                rows += 1
                s.slot.input_ids.append(tok)
                s.n_past += 1
                s.prompt_pos += 1
            budget -= take

        if rows == 0:
            return 0, 0

        # 3. Decode — fatal errors propagate to _run's handler; ret==1 is
        # KV pressure (recoverable): physically truncate every touched seq
        # back to its mark, rewind bookkeeping, and relieve pressure. Streams
        # an earlier pass of this step decoded keep what they wrote. On this
        # tree ret==1 means the memory's placement check failed before any
        # compute, so nothing of the batch was applied and the truncation
        # cuts past each seq's end. A decode that fails PART-WAY returns 2 or
        # a negative code, which raises (ouro_llama core) into the in-place
        # rebuild. Do not rely on this truncation for a partly applied batch
        # on a hybrid: a ring cut that takes back every row of the last
        # decode is accepted but inexact there (fork-b11372, 2026-12-21:
        # 0.37-1.47 logits; dev/batched_vision_mrope/).
        ret = self._llama._ctx.decode(batch)
        self._step_decodes += 1
        if self._step_decodes == 1:
            self._h_steps += 1
        if ret == 1:
            self._h_kv_pressure_events += 1
            self._consecutive_pressure += 1
            for s in streams:
                mark_past, mark_pos = s.mark
                if s.n_past != mark_past:
                    if not self._rewind_seq(s.slot, mark_past):
                        # HYBRID: the cells moved past the mark and cannot be cut
                        # back -- this stream fails ALONE and its seat is emptied.
                        self._scrub_stream(
                            s, f"KV pressure rollback refused at {mark_past}"
                        )
                        continue
                    del s.slot.input_ids[
                        len(s.slot.input_ids) - (s.n_past - mark_past) :
                    ]
                    s.n_past, s.prompt_pos = mark_past, mark_pos
                    if s.prompt_pos < len(s.req.prompt_tokens):
                        s.phase = StreamPhase.PREFILL  # roll back mid-step join
                s.i_batch = -1
                s.draft = []
            self._relieve_pressure(
                [s for s in active if s.phase is not StreamPhase.DONE]
            )
            return None
        self._decode_landed()
        # The seats this decode wrote: a copy onto a spare no longer shares
        # their state (llama.cpp gave each its own cell before writing it),
        # and a ring cut pending on one has been applied.
        copied = self._copied_seqs.intersection(touched)
        self._copied_seqs.difference_update(touched)
        self._ring_cut_seqs.difference_update(touched)
        for s in streams:
            # Before anything else touches the context: on the restricted
            # profile the seat holds exactly its boundary now (its chunk
            # stopped there), and the next decode writes past it.
            if self._checkpoint_due(s):
                self._capture(s)
        if last:
            # The step landed. This is the only evidence that justifies giving
            # the prefill budget a rung back — see _grow_prefill_budget.
            self._consecutive_pressure = 0
            self._grow_prefill_budget()

        # 4. Sample + per-stream hooks. A stream with drafts samples at each of
        # its rows in turn and keeps going while the sampled token IS the next
        # drafted one (llama-server's sample-and-accept: every emitted token is
        # drawn from the target's distribution given the accepted prefix, so
        # the output distribution is unchanged). Its position is set BEFORE
        # each token is consumed so a retire mid-acceptance books the right
        # n_past; rows past the last consumed token are rolled back after.
        for s in sorted(
            (x for x in streams if x.i_batch >= 0), key=lambda x: x.i_batch
        ):
            if s.phase is StreamPhase.DONE:
                continue
            draft = s.draft
            base_past = s.mark[0]
            accepted = 0
            sampled_trace: List[int] = []
            for j in range(len(draft) + 1):
                tok = s.sampling.sample(self._llama._ctx, idx=s.i_batch + j)
                if s.record is not None:
                    self._record_token(s, s.i_batch + j, tok)
                s.sampling.accept(tok, s.has_grammar)
                sampled_trace.append(tok)
                if draft:
                    # Rows 0..j are history; tok itself is not fed yet.
                    s.n_past = base_past + 1 + j
                alive = self._consume_token(s, tok)
                if j < len(draft) and tok == draft[j]:
                    accepted += 1  # the drafted row j+1 already holds tok
                    if alive:
                        continue
                break
            if draft:
                self._spec.record(len(draft), accepted, s.req.persona or "default")
                if _DFLASH_TRACE and self._spec.h_steps <= 40:
                    logger.info(
                        "DFlash trace seq %d pos %d: last %s draft %s sampled %s",
                        s.slot.seq,
                        base_past,
                        (
                            s.slot.input_ids[base_past]
                            if base_past < len(s.slot.input_ids)
                            else "?"
                        ),
                        draft,
                        sampled_trace,
                    )
                written = base_past + 1 + len(draft)
                if s.n_past < written:
                    # Mirrored onto the drafter's KV by the attachment. The
                    # hybrid profile checks the cut (_rewind_seq): recurrent
                    # state takes it only inside its ring.
                    cut = self._rewind_seq(s.slot, s.n_past)
                    del s.slot.input_ids[len(s.slot.input_ids) - (written - s.n_past) :]
                    if not cut:
                        self._draft_cut_refused(s, written - s.n_past)
                    elif s.slot.checkpoint is not None:
                        self.h_checkpoint_draft_cuts += 1
                        if int(s.slot.seq) in copied:
                            self.h_checkpoint_copy_cuts += 1
            s.i_batch = -1
            s.draft = []
        return rows, decode_rows

    # -- the step profile (onboarding/draft_scheme.py) -----------------------

    def _profile_step(
        self, writing: int, block: int, tokens: int, rows: int, seconds: float
    ) -> None:
        """Book one step of pure decoding: ``writing`` streams, drafting
        ``block`` a stream (0 = plainly), ``tokens`` written in ``rows``
        batch rows over ``seconds``. DECODE THREAD."""
        with self._profile_lock:
            got = self._profile.get((writing, block))
            if got is None:
                got = self._profile[(writing, block)] = [0, 0, 0, 0.0]
            got[0] += 1
            got[1] += int(tokens)
            got[2] += int(rows)
            got[3] += float(seconds)

    def step_profile(self, reset: bool = False) -> Dict[str, dict]:
        """{"<streams writing>,<block>": {steps, tokens, rows, seconds,
        tokens_per_second}} over the steps of pure decoding so far; with
        ``reset`` the counts start again from nothing. Any thread."""
        with self._profile_lock:
            items = sorted(self._profile.items())
            if reset:
                self._profile = {}
        return {
            f"{w},{k}": {
                "steps": int(n),
                "tokens": int(t),
                "rows": int(r),
                "seconds": round(sec, 4),
                "tokens_per_second": round(t / sec, 3) if sec else None,
            }
            for (w, k), (n, t, r, sec) in items
        }

    def set_draft_scheme(self, scheme: Optional[Sequence[int]]) -> None:
        """The block by load from now on (see _spec_scheme); None = n_max at
        any load. Each entry 0 to the drafter's n_max: a longer block than
        the rollback ring holds would draft rows it cannot cut. Any thread:
        the decode thread reads the tuple once a step."""
        if scheme is None:
            self._spec_scheme = None
            return
        blocks = tuple(int(k) for k in scheme)
        n_max = int(getattr(self._spec, "n_max", 0) or 0)
        if not blocks or any(k < 0 or k > n_max for k in blocks):
            raise ValueError(
                f"draft scheme {list(blocks)}: every block 0 to n_max ({n_max})"
            )
        self._spec_scheme = blocks

    def _block_for(self, writing: int, n_max: int) -> int:
        """Drafts a stream this step, with ``writing`` streams writing
        (draft_block)."""
        return draft_block(
            writing, n_max, self._spec_scheme, self.options.spec_max_streams
        )

    def _draft_cut_refused(self, s: "StreamState", rows: int) -> None:
        """The target would not cut a draft's rejected rows (restricted profile,
        DECODE THREAD): the seat now holds rows its stream never accepted.
        The seat is emptied -- a stream still writing fails alone with a
        retriable error -- and drafting stops for the process: a ring (or a
        window) that refuses once would refuse again."""
        self.h_draft_cut_refusals += 1
        why = f"the cut of {rows} rejected draft row(s) was refused"
        logger.error(
            "🧬 seq %d: %s (ring %d, window %d) -- refusal #%d",
            s.slot.seq,
            why,
            int(self.profile.rs_ring),
            int(self.profile.swa_window),
            self.h_draft_cut_refusals,
        )
        if s.phase is StreamPhase.DONE:
            self._scrub_seat(s.slot, why)
        else:
            self._scrub_stream(s, why)
        self._spec.disable(why)

    def _draft_for(self, active: List["StreamState"]) -> Dict[str, List[int]]:
        """{stream_id: drafted tokens} for this step (empty without a drafter)."""
        spec = self._spec
        if spec is None or not spec.enabled:
            return {}
        if self.profile.draft_refusal(int(spec.n_max)):
            return {}  # no ring, or one too short for a whole block: plain decoding
        # Decided each step, on the streams writing in it: a verify step costs
        # block + 1 rows a stream, and what a row costs depends on how many
        # the batch already has (speculative_scheme, speculative_max_streams).
        # The drafter keeps reading the rows this step decodes, so the next
        # step may draft again.
        writing = sum(
            1
            for s in active
            if s.phase is StreamPhase.DECODING and s.last_token is not None
        )
        block = self._block_for(writing, int(spec.n_max))
        if block <= 0:
            if writing:
                self.h_draft_stand_downs += 1
            return {}
        items, owners = [], []
        for s in active:
            if s.phase is not StreamPhase.DECODING or s.last_token is None:
                continue
            k = min(block, s.effective_max - len(s.completion_tokens) - 1)
            if k <= 0 or not spec.covered(s.slot.seq, s.n_past):
                continue
            items.append((s.slot.seq, s.n_past, s.last_token, k))
            owners.append(s)
        if not items:
            return {}
        try:
            by_seq = spec.draft(items)
        except Exception:  # noqa: BLE001 — a drafter fault never fails a stream
            logger.exception("DFlash draft failed — this step decodes plainly")
            return {}
        drafts = {
            s.stream_id: list(by_seq[s.slot.seq])
            for s in owners
            if by_seq.get(s.slot.seq)
        }
        if drafts:
            self._step_block = block  # the step profile books it under this block
        return drafts

    # -- the token record (inference/token_record.py) -------------------------
    #
    # Every token this engine writes is sampled at one place (_decode_pass,
    # step 4), so the record is taken there: a plain stream's one row a step,
    # a drafted step's rows in turn, a grammar's and the ban samplers' (they
    # act on the sampler's copy; the context's logits stay the model's). Every
    # way a stream ends goes through _finish, which has the record written BEFORE
    # the bridge finishes: the consumer reads the seat's _last_* as soon as it
    # does.

    def _open_record(self, s: "StreamState") -> Any:
        slot, req, store = s.slot, s.req, self.options.token_records
        lean = self.options.lean
        try:
            params = getattr(s.sampling, "params", None)
            return store.open(
                request_id=str(req.request_id or ""),
                stream_id=s.stream_id,
                cached_ids=slot.input_ids,
                cached=slot.n_tokens,
                head=slot.static_len,
                prompt_ids=req.prompt_tokens,
                max_tokens=s.effective_max,
                sampler=(
                    sampling_settings(params, req.sampling_kwargs)
                    if params is not None
                    else dict(req.sampling_kwargs)
                ),
                asked_by=req.asked_by,
                lean=lean_word(req.lean),
                cached_leans=(
                    [r.as_dict() for r in lean.cells.runs(slot.seq, slot.n_tokens)]
                    if lean is not None
                    else None
                ),
            )
        except Exception as exc:  # noqa: BLE001 — never the decode thread's end
            return store.failed(str(req.request_id or ""), exc)

    def _record_token(self, s: "StreamState", row: int, tok: int) -> None:
        """``tok``, just sampled at batch row ``row``, into the record. The
        row's logits are the context's until its next decode; they are read in
        place. A read that fails breaks the record, never the decode."""
        try:
            logits = self._llama._ctx.logits_ith(row)
        except Exception as exc:  # noqa: BLE001 — see the docstring
            s.record.fail(f"the logits of row {row}: {exc}")
            return
        s.record.add(logits, tok)

    def _finish(
        self,
        s: "StreamState",
        error: Optional[BaseException] = None,
        reason: str = _RECORD_FAILED,
        own_error: bool = False,
    ) -> None:
        """End the stream's bridge: a reply, or ``error``. Its record, if it
        keeps one, is written first; the writer's thread does both, so this
        returns at once. ``own_error``: the error object is this stream's
        alone, and carries the reference to the client in its extensions: an
        aborted call returns no text, and it is the one whose odds are most
        wanted."""
        record, s.record = s.record, None
        if record is None:
            s.req.out.finish(error)
            return

        def then(refused: Optional[BaseException]) -> None:
            if own_error and isinstance(error, CodedError) and record.ref is not None:
                error.data["token_record"] = record.ref.as_dict()
            s.req.out.finish(error if error is not None else refused)

        self.options.token_records.close(
            record,
            generated=len(s.completion_tokens),
            reason=reason,
            error=str(error) if error is not None else None,
            by_end_token=s.ended_by_token,
            then=then,
        )

    def _consume_token(self, s: "StreamState", tok: int) -> bool:
        """One sampled token through the stream's hooks: EOG, pipeline, emit,
        stop and cap. Returns False once the stream has retired."""
        if self._is_eog(tok):
            s.ended_by_token = True
            self._retire(s, reason="completed")
            return False

        if s.t_first_token is None:
            s.t_first_token = time.monotonic()
            self._tracker_call("mark_first_token")
        s.completion_tokens.append(tok)
        s.last_token = tok
        self._tracker_call("record_token")

        verdict = s.pipeline.feed(tok)
        if verdict.degenerate:
            self.h_runaway_captures += 1
            s.pipeline.dump_capture(verdict.degenerate)
            self._retire(
                s,
                error=_degenerate_error(verdict.degenerate, len(s.completion_tokens)),
            )
            return False
        if verdict.end_reason == "final_channel_close":
            self.h_final_channel_stops += 1

        text = s.pipeline.pop_text()
        if text:
            s.req.out.emit(text)

        hit_cap = len(s.completion_tokens) >= s.effective_max
        if verdict.stop or hit_cap:
            # "completed" for both was a real hole. `effective_max` is the
            # ENGINE's budget, which admission may have sized BELOW the
            # caller's max_tokens — so a generation cut at the cap looked
            # identical to one that stopped on EOS, and the API's derived
            # `tokens_generated >= max_tokens` test could not see it. The
            # 2026-07-27 replay generated 60,138 of an admitted 60,138 and
            # reported truncated=False.
            reason = verdict.end_reason or (
                _END_LENGTH if hit_cap and not verdict.stop else "completed"
            )
            self._retire(s, reason=reason)
            return False
        return True

    def _grow_prefill_budget(self) -> None:
        """Climb back toward the configured chunk — on EVIDENCE, not on time.

        A rung costs _PREFILL_RECOVERY_STEPS successful decodes. That is the
        whole fix for the 2026-08-24/25 wedge: growth that ran once per step
        cancelled the pressure ladder's halving exactly, so the budget
        oscillated between two values forever and the ladder's lower rungs
        were unreachable. Requiring evidence of success means a pressure
        event that recurs inside the recovery window can never be undone.
        """
        if self._live_prefill_budget >= self._prefill_chunk:
            self._clean_steps_since_pressure = 0
            return
        self._clean_steps_since_pressure += 1
        if self._clean_steps_since_pressure < _PREFILL_RECOVERY_STEPS:
            return
        self._clean_steps_since_pressure = 0
        self._live_prefill_budget = min(
            self._prefill_chunk, self._live_prefill_budget * 2
        )

    def _pressure_backoff(self) -> None:
        """Yield the decode thread when pressure repeats, and give up if it
        never clears.

        A decode that returns 1 is not an exception, so nothing above the
        step loop can see a step that made no progress — the only outward
        signs are a hot thread and a log the size of a small database. This
        is the layer that makes sustained pressure observable and finite.
        """
        n = self._consecutive_pressure
        if n < _PRESSURE_BACKOFF_AFTER:
            return
        if n >= _PRESSURE_GIVE_UP:
            logger.error(
                "🧱 KV pressure %d steps running with the ladder at %d — "
                "clearing the engine (live=%d pinned=%d)",
                n,
                self._live_prefill_budget,
                self._live_occupancy(),
                self._pinned_occupancy(),
            )
            self._fail_all(RuntimeError("KV pressure could not be relieved"))
            self._consecutive_pressure = 0
            return
        # NEVER sleep on pending work: a control op is a seat release, which
        # is exactly the thing that could relieve the pressure.
        if self._control_inbox or self._join_inbox or self._paused:
            return
        self._sleep(
            min(
                _PRESSURE_BACKOFF_STEP_S * (n - _PRESSURE_BACKOFF_AFTER + 1),
                _PRESSURE_BACKOFF_MAX_S,
            )
        )

    def _relieve_pressure(self, active: List[StreamState]) -> None:
        """KV-pressure ladder: shrink prefill first; if there is nothing
        left to shrink, evict the largest stateless stream."""
        if self._live_prefill_budget > _MIN_PREFILL_BUDGET and any(
            s.phase is StreamPhase.PREFILL for s in active
        ):
            self._live_prefill_budget = max(
                _MIN_PREFILL_BUDGET, self._live_prefill_budget // 2
            )
            # A halving in progress cancels any accumulated recovery credit;
            # otherwise a pressure event inside the recovery window could be
            # undone by growth on the very next clean step.
            self._clean_steps_since_pressure = 0
            # Full volume for the first rung of an EPISODE only. Seven
            # warnings while a ladder descends is diagnosis; 2,288,327 of
            # them is a 396 MB log that hides the diagnosis.
            if self._consecutive_pressure <= 1:
                logger.warning(
                    "⚠️ KV pressure: prefill budget halved to %d",
                    self._live_prefill_budget,
                )
            else:
                logger.debug(
                    "⚠️ KV pressure: prefill budget halved to %d (event %d)",
                    self._live_prefill_budget,
                    self._consecutive_pressure,
                )
            return
        # FORCE-WINDOW, don't discard. This used to retire the victim with a
        # RetriableEngineError, which routes through `out.finish(error)` and
        # drops every token it had produced. On 2026-07-27 that threw away a
        # 48,318-token generation carrying 15 COMPLETE files, and the agent got
        # an exception instead of the work. Ending the stream early delivers
        # what exists; `truncated` on the response is what tells the caller it
        # was cut (see _retire → slot._last_end_reason).
        #
        # Pinned sessions are windowed too, and last. A pinned seat holds its KV
        # between turns by design, so leaving it untouched is what produced the
        # old dead end below — "decode cannot proceed" with no action taken.
        candidates = [s for s in active if s.phase is not StreamPhase.DONE]
        victims = [s for s in candidates if not s.slot.pinned] or candidates
        if victims:
            victim = max(victims, key=lambda s: s.n_past)
            self._h_evictions += 1
            logger.warning(
                "⚠️ KV pressure: force-windowing stream %s at %d tokens "
                "(%d resident)%s",
                victim.stream_id,
                len(victim.completion_tokens),
                victim.n_past,
                " [pinned session]" if victim.slot.pinned else "",
            )
            # Same partial-capture courtesy the abandonment path already pays,
            # so the text is inspectable afterwards rather than only inferable.
            from inference import runaway_capture

            if len(victim.completion_tokens) >= runaway_capture.CHECK_INTERVAL:
                self.h_runaway_captures += 1
                victim.pipeline.dump_capture("force-windowed under KV pressure")
            self._retire(victim, reason=_END_KV_PRESSURE)
        else:
            # Nothing decoding at all — pressure with an empty active set means
            # the pool is held entirely by resident KV outside this step.
            logger.error(
                "⚠️ KV pressure with no active stream to window — the pool is "
                "held by resident KV; a session must end or release its seat"
            )

    # -- retirement -----------------------------------------------------------

    def _retire(
        self,
        s: StreamState,
        reason: Optional[str] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        s.phase = StreamPhase.DONE
        s.end_reason = reason or (str(error) if error else "completed")
        self._streams.pop(s.stream_id, None)
        s.slot.streams_seen += 1
        self._publish_capacity()  # occupancy shrank — the seat is claimable

        # Telemetry contract (read by core/inference + session_manager).
        slot = s.slot
        slot._last_completion_tokens = list(s.completion_tokens)
        slot._last_gen_start_pos = s.gen_start_pos
        slot._last_kv_base = int(s.req.kv_base)
        slot._last_dynamic_len = len(s.req.prompt_tokens)
        slot._last_flow_hit = bool(s.req.flow_hit)
        slot._last_flow_key = s.req.flow_key or (
            (s.req.flow_build or ("",))[0] if s.req.flow_build else ""
        )
        slot._last_end_reason = s.end_reason or ""
        slot._last_temperature = float(s.req.temperature)
        # Flow BUILD capture: on a NORMAL completion only (an errored,
        # abandoned, or pressure-truncated stream may hold a partial/poisoned
        # prefix), range-copy [0, prefix_len) — the tail and the generation
        # sit above it and are excluded. Runs on the decode thread; no
        # control op needed. NOTE: every successful retirement carries a
        # reason ("completed" on EOS, "length" on cap, stop reasons) — the
        # original `reason is None` guard was unreachable on ALL paths and
        # the live acceptance caught it (0 builds ever). Discriminate on
        # error + the known-bad reasons instead; _capture_flow's own
        # n_tokens >= prefix_len check covers partial prefill.
        if (
            s.req.flow_build is not None
            and error is None
            and reason not in (_END_KV_PRESSURE, "abandoned")
        ):
            try:
                self._capture_flow(s)
            except Exception:  # noqa: BLE001 — a cache miss, never a failure
                logger.exception("flow BUILD capture failed for %s", s.stream_id)
        static_head = self._persona_heads.get(slot.persona)
        slot._last_cache_hit = bool(
            static_head and s.req.kv_base > static_head.n_tokens
        )
        # Per-stream wall spans (concurrency-accurate, unlike the global
        # tracker): prefill = submit -> last prompt token decoded; decode =
        # prefill end -> retire. core/inference prefers these when present.
        now = time.monotonic()
        prefill_end = s.t_prefill_done or now
        slot._last_prefill_s = max(0.0, prefill_end - s.t_submit)
        slot._last_decode_s = max(0.0, now - prefill_end)
        slot._last_first_token_s = (s.t_first_token or s.t_submit) - s.t_submit

        # Truthful per-stream completion record: the wrapper's tracker
        # finish() is quiet in batched mode (its shared status blends
        # concurrent streams), so the engine — which has the exact spans
        # and counts — owns the "Generation complete" log line, the
        # post-mortem snapshot, and the health throughput-trend fold.
        try:
            from core.generation_tracker import get_tracker

            get_tracker().report_completion(
                request_id=str(getattr(s.req, "request_id", "") or ""),
                prompt_tokens=int(s.req.kv_base) + len(s.req.prompt_tokens),
                generated_tokens=len(s.completion_tokens),
                eval_s=slot._last_prefill_s,
                gen_s=slot._last_decode_s,
                total_s=max(0.0, now - s.t_submit),
            )
        except Exception:  # noqa: BLE001 — telemetry must never break decode
            pass

        if error is None:
            tail = s.pipeline.flush()
            if tail:
                s.req.out.emit(tail)
        self._finish(s, error, _record_reason(reason, error), own_error=True)

        if slot.pinned:
            # Session seat: KV stays live; position advances to what was
            # actually decoded (the last sampled token was never fed, as
            # OuroLlama.generate leaves it when its consumer stops).
            slot.n_tokens = s.n_past
        else:
            # Stateless borrow: seat clears at release (release_instance
            # → clear_seat control op); nothing to do here — the KV is
            # dropped when the seat is re-prepared or released.
            slot.n_tokens = s.n_past
        logger.info(
            "🧵 stream %s retired (%s): %d tokens",
            s.stream_id,
            s.end_reason,
            len(s.completion_tokens),
        )

    def _retire_abandoned(self, s: StreamState) -> None:
        """Consumer abandoned the stream (watchdog cancel / disconnect):
        capture the partial text the cancellation would otherwise discard
        (pool parity: the finally-block capture)."""
        from inference import runaway_capture

        if len(s.completion_tokens) >= runaway_capture.CHECK_INTERVAL:
            self.h_runaway_captures += 1
            s.pipeline.dump_capture(
                "abandoned by consumer (watchdog cancel or disconnect)"
            )
        self._retire(s, reason="abandoned")

    def _drop_inconsistent_seqs(self, active: List[StreamState]) -> List[StreamState]:
        """SEQ/KV AGREEMENT, per stream, before the batch is built.

        llama.cpp rejects the WHOLE batch when any seq's first position is
        not that seq's KV end + 1 ("inconsistent sequence positions"), and
        a rejected batch is a fatal decode: every stream on the context
        dies. 2026-10-06 08:12 local: 19 s after a proactive refresh rebuilt
        the context with three session seats held, seq 7 carried 22,334
        positions while a new stream on it started at 1,855; the failure
        recurred on seq 7 alone 148 times over four hours, ~50-110 batch
        failures an hour, each retiring every vision and text stream. The
        vision install has guarded its own seat since 2026-08-26 (the
        install preflight); this is the same check for every stream, with
        the rule ggml applies (only a non-empty seq is checked). A stream
        that would break the batch fails ALONE with a retriable error; its
        seq is scrubbed unless another live stream on it agrees with the KV
        (two owners of one seq: the consistent one keeps its cells).

        Under M-RoPE llama.cpp asks only that the next position lie above the
        KV's end, because an image's positions outrun its cells; the check
        stays exact by asking the seat where its KV ends (SeqSlot.kv_end)."""
        pos_max = self._llama._ctx.memory_seq_pos_max
        if chaos.armed("seat_conflict"):
            for s in active:
                if (
                    s.phase is StreamPhase.DECODING
                    and s.last_token is not None
                    and s.n_past > s.slot.static_len + 8
                ):
                    if chaos.take(
                        "seat_conflict",
                        f"stream {s.stream_id} put 3 ahead of seq {s.slot.seq}'s KV",
                    ):
                        s.n_past += 3
                    break
        keep: List[StreamState] = []
        bad: List[tuple] = []
        for s in active:
            if s.phase is StreamPhase.DECODING and s.last_token is None:
                keep.append(s)  # adds no row this step
                continue
            # Where the KV must end for the stream's next row: the row before
            # it, or, right after an M-RoPE image, the position the image's
            # cells sit at (SeqSlot.kv_end; 2026-12-21: paddle-ocr-batched
            # failed every batched request here, "seq KV ends at 5, stream
            # starts at 40", from 2026-10-06 on).
            p0 = int(pos_max(s.slot.seq))
            if p0 >= 0 and p0 != s.slot.kv_end(s.n_past):
                bad.append((s, p0))
            else:
                keep.append(s)
        for s, p0 in bad:
            seq = s.slot.seq
            owner = next((o for o in keep if o.slot.seq == seq), None)
            self.h_seq_conflicts += 1
            logger.error(
                "🧯 seq %d KV ends at %d but stream %s (%s, phase %s) starts at %d "
                "-- failing that stream ALONE (conflict #%d); %s",
                seq,
                p0,
                s.stream_id,
                getattr(s.slot, "persona", "?"),
                s.phase.name,
                s.n_past,
                self.h_seq_conflicts,
                (
                    f"stream {owner.stream_id} owns the seq's KV, kept"
                    if owner
                    else "seq scrubbed"
                ),
            )
            s.phase = StreamPhase.DONE
            self._streams.pop(s.stream_id, None)
            s.slot.streams_seen += 1
            # The seat is put right BEFORE the stream is failed: failing it
            # wakes its consumer, whose release hands the seat on, and the
            # next holder must find it scrubbed already (2026-12-04).
            if owner is None:
                self.empty_seat(s.slot)
                # re-prepared (head re-forked) before the seat serves again
                s.slot._needs_context_refresh = True
            elif owner.slot is not s.slot:
                # Two seats on one seq: the intruder's seat is the stale one.
                s.slot._needs_context_refresh = True
            error = RetriableEngineError(
                f"seq {seq} KV ends at {p0}, stream starts at {s.n_past}: "
                "the seat disagreed with the cache; retry lands on a clean seat"
            )
            self._finish(s, error)
        return keep

    def _member_lost(self) -> bool:
        """Whether a split model's member is lost and the engine has not parked
        on it yet."""
        split = self.options.split
        return split is not None and self._fatal is None and split.lost()

    def _park_member_lost(
        self, joiners: Sequence[StreamRequest] = (), exc: Any = None
    ) -> None:
        """A split model's member is lost: PARK until an operator restart (the
        operator, 2026-12-22: "Start simple with the park"). Found by a decode
        (``exc``, rc DECODE_MEMBER_LOST) or by the idle poll. The context is
        sound and every later decode would fail the same way, so nothing is
        rebuilt, and the loss is no unhealed failure: that count stops the
        process, and a configuration that cannot decode is not what this is.
        Everything waiting on the engine, ``joiners`` (taken from the inbox,
        not admitted) included, fails RETRIABLE; boot is where membership is
        established again."""
        split = self.options.split
        why = split.why() if split is not None and split.lost() else str(exc)
        fatal = SplitMemberLost(
            f"{why}; engine parked: restart LLMVP once the member is back"
        )
        for seat in self._seats:
            # As on any park: a session is torn down at its next turn.
            seat._needs_context_refresh = True
            seat.cells_lost = None
        with self._wake:
            # submit() reads _fatal under this lock: nothing joins after it
            self._fatal = fatal
            waiting = [*joiners, *self._join_inbox, *self._waiting]
            self._join_inbox = []
            self._waiting = []
        logger.error(
            "🔗 %s (%d stream(s) and %d waiting request(s) failed RETRIABLE)",
            fatal,
            len(self._streams),
            len(waiting),
        )
        error = RetriableEngineError(str(fatal))
        self._fail_all(error)
        for req in waiting:
            req.out.finish(error)
        self._publish_capacity()

    def _on_fatal(self, exc: BaseException) -> None:
        """A fatal decode on the shared context (Metal error latch): every
        stream dies by design (single-context blast radius, accepted), then
        the context is rebuilt IN PLACE on this thread (fresh Metal backend,
        heads re-pinned) and the engine resumes accepting work. The seats
        lose their cells as on any rebuild (lose_cells), marked BEFORE their
        streams fail, so a session whose turn dies here finds its mark and
        lives on: its next turn replays (core/session_manager.py). Parked
        instead (unservable, no rebuild hook, or a rebuild that failed), the
        seats stay flagged (_needs_context_refresh), unmarked, and a session
        is torn down. A lost split member is none of this
        (_park_member_lost)."""
        self.h_decode_failures += 1
        if getattr(exc, "rc", None) == DECODE_MEMBER_LOST or self._member_lost():
            self._park_member_lost(exc=exc)
            return
        # Already rebuilt since the last failure, nothing decoded since, and
        # failing again? Then the rebuild is not the cure.
        if self._healed_since_failure:
            self.h_unhealed_decode_failures += 1
        self._healed_since_failure = False
        logger.error(
            "💥 fatal decode failure on the batched context: %s — all %d "
            "stream(s) failed (Metal error latch; rebuilding the shared "
            "context; check preceding ggml lines for the root cause)",
            exc,
            len(self._streams),
        )
        for seat in self._seats:
            seat._needs_context_refresh = True
        parks = (
            self.h_unhealed_decode_failures >= UNHEALED_LIMIT
            or self._rebuild_fn is None
        )
        if not parks:
            self.lose_cells()
        self._fail_all(RetriableEngineError(f"shared context failed: {exc}"))
        if self.h_unhealed_decode_failures >= UNHEALED_LIMIT:
            # UNSERVABLE: park rather than rebuild -- a rebuild would allocate
            # the context that cannot decode once more -- and hand the count to
            # the backend, which stops the process (releasing the weights is
            # the only action that protects the machine).
            self._fatal = exc
            if self.options.on_unservable is not None:
                try:
                    self.options.on_unservable(self.h_unhealed_decode_failures)
                except Exception:  # noqa: BLE001 — the engine stays parked
                    logger.exception("unservable hook failed")
            return
        if self._rebuild_fn is None:
            self._fatal = exc
            return
        try:
            self._rebuild_fn()  # the backend's rebuild, which runs repin
            for seat in self._seats:
                # Every seat is clean now: an idle or stateless one is re-forked
                # by its next prepare_seat, a session's carries its mark.
                seat._needs_context_refresh = False
            self.h_latch_heals += 1
            self._healed_since_failure = True
            self._fatal = None
            logger.info(
                "🩹 batched latch heal #%d complete — context rebuilt, heads "
                "re-pinned, engine accepting work",
                self.h_latch_heals,
            )
        except Exception as rexc:  # noqa: BLE001 — park unavailable
            self._fatal = rexc
            for seat in self._seats:
                # Nothing to replay onto: a session is torn down at its next
                # turn (the seat stays flagged), as on any park.
                seat.cells_lost = None
            logger.exception(
                "💥 batched context rebuild FAILED — engine parked "
                "(restart required)"
            )

    def _decode_landed(self) -> None:
        """A decode on the shared context landed: whatever was wrong is no
        longer wrong. Resetting here keeps the unservable escalation aimed at a
        CONSECUTIVE heal/fail loop rather than at a slow drip of unrelated
        transients over a long run."""
        if self.h_unhealed_decode_failures:
            logger.info(
                "✅ decode recovered after %d unhealed failure(s) — counter reset",
                self.h_unhealed_decode_failures,
            )
            self.h_unhealed_decode_failures = 0
        self._healed_since_failure = False

    def _fail_all(self, error: BaseException) -> None:
        for s in list(self._streams.values()):
            if s.phase is not StreamPhase.DONE:
                s.phase = StreamPhase.DONE
                self._finish(s, error)
        self._streams.clear()

    def _answer_everyone_at_shutdown(self, error: BaseException) -> None:
        """The decode thread is about to exit: every caller still waiting on
        this engine gets its answer now, because nothing will run after this.

        Beside the live streams that is a request submitted and not yet taken
        from the inbox, a request parked for pool room, and a control
        operation not yet run. None of them has a stream, so _fail_all alone
        left their callers waiting across a model swap or a server stop for as
        long as their own timeout allowed. The caller holds ``self._wake``,
        which is what guards the two inboxes."""
        self._fail_all(error)
        for req in self._join_inbox + self._waiting:
            req.out.finish(error)
        self._join_inbox = []
        self._waiting = []
        for _fn, fut in self._control_inbox:
            if fut.set_running_or_notify_cancel():
                fut.set_exception(error)
        self._control_inbox = []

    # -- seat operations (call via control()) ----------------------------------

    def _head_onto(self, seq: int, head: PersonaHead) -> None:
        """Put ``head`` on the EMPTY sequence ``seq`` (DECODE THREAD): a
        whole-sequence copy of a pinned head, a read of the tokens of one
        that is not pinned (module doc, HEAD READ). A head with no tokens
        leaves the sequence empty. A read that fails leaves the sequence
        cleared and raises."""
        ctx = self._llama._ctx
        if head.n_tokens <= 0:
            return
        if head.pinned:
            ctx.memory_seq_cp(head.seq, seq, -1, -1)
            return
        if any(int(t) < 0 for t in head.tokens):
            raise RuntimeError(
                f"head {head.name!r} is not pinned and holds image rows "
                "(MEDIA_SENTINEL): only a head of text can be read onto a sequence"
            )
        try:
            self._eval_tokens(seq, 0, head.tokens, "head read")
        except RuntimeError:
            ctx.memory_seq_rm(seq, 0, -1)
            raise
        self.h_head_reads += 1

    def _eval_tokens(self, seq: int, pos: int, tokens: List[int], what: str) -> int:
        """Decode plain text tokens onto ``seq`` from position ``pos``, in
        passes of n_batch at most, outside every stream (DECODE THREAD).
        Returns the position after the last one."""
        self._idle_lean()
        batch = self._ensure_batch()
        i = 0
        while i < len(tokens):
            take = tokens[i : i + self._n_batch]
            batch.reset()
            for tok in take:
                batch.add_token(int(tok), pos, [seq], False)
                pos += 1
            ret = self._llama._ctx.decode(batch)
            if ret != 0:
                raise RuntimeError(
                    f"{what}: text decode ret={ret} at pos {pos} on seq {seq}"
                )
            i += len(take)
        return pos

    def _install_head(self, slot: SeqSlot, head: PersonaHead) -> None:
        """Whole-seq replace of a seat's KV with a head (DECODE THREAD): the
        seq cleared, the head put on it (_head_onto: a pinned head's cells
        shared onto it, an unpinned head's tokens read), and the state of a
        seat that holds only that head. The one way a seat is put back to a
        head: a new session (prepare_seat), a head swap (install_head_sync)
        and a purge to the head (_purge_seat)."""
        self._drop_checkpoint(slot)
        self._seat_rm(slot.seq, 0, -1)
        try:
            self._head_onto(slot.seq, head)
        except RuntimeError:
            # the seat holds nothing now: its owner replays (as after a scrub)
            slot.hold([])
            slot.static_len = 0
            slot._reasoning_current = None
            slot._needs_context_refresh = True
            raise
        # has_media is about rows ABOVE the head (they cannot be replayed); a
        # head's own images stay below every rollback, window and snapshot.
        slot.hold(head.tokens, self._fork_debt(head))
        slot.static_len = head.n_tokens
        # The reasoning-head tracker: the line the forked head renders (None =
        # the default point's, a persona head). Left stale, a seat's next
        # session compared its splices against the LAST session's head: a
        # splice to that line was skipped as "installed", and the turn ran on
        # the default head (2026-12-04, with the head following the turn: the
        # splice decision needs the true head).
        slot._reasoning_current = head.line

    def prepare_seat(
        self, slot: SeqSlot, persona: str, head: Optional[PersonaHead] = None
    ) -> None:
        """Clear a seat's seq and fork the persona head onto it, or ``head``
        (a reasoning level's, for a session restored onto the head it runs
        on: the backend's restore_session_static)."""
        if head is None:
            head = self._persona_heads.get(persona)
        if head is None:
            raise KeyError(
                f"unknown persona '{persona}' "
                f"(warmed: {sorted(self._persona_heads)})"
            )
        self._install_head(slot, head)
        slot.persona = persona
        slot._needs_context_refresh = False
        slot.cells_lost = None
        slot._last_completion_tokens = None

    def issue_seat(self, slot: SeqSlot, persona: str) -> None:
        """Give an idle seat to a NEW owner, a session or a request without
        one (DECODE THREAD; the backend's acquire_instance, the one way a seat
        is handed out): prepared on ``persona``'s head, and, on a split model
        whose member's set follows the session, that set started again from the
        placement (SplitWatch.follow_start). The tree starts it by itself only
        for a sequence decoded from position 0, and this one begins behind a
        forked head, on the sequence id of the seat's last owner.

        ONLY HERE (dev/moe_stream/split/FOLLOW.md): the set is the session's
        state. Its next turn, a restored turn checkpoint, a head swap and a
        replay after a rebuild (restore_session_static, which prepares the seat
        too) all keep it."""
        self.prepare_seat(slot, persona)
        if self.options.split is not None:
            self.options.split.follow_start(int(slot.seq))

    def clear_seat(self, slot: SeqSlot) -> bool:
        """Strip a seat's KV for reuse — REFUSED while the seat is occupied.
        Returns True when cleared, False when refused: the caller must not
        hand a refused seat out again (the live occupant still holds it —
        requeueing it is how one seat came to be issued twice, 2026-10-10).

        A clear that lands on a seat with a live stream removes KV cells
        out from under an in-flight prefill/decode: the stream's next
        chunk claims position N while the cache ends at the static
        boundary, ggml asserts Y = X + 1, and the shared context wedges
        (the 2026-08-19 capture: a reaper false-positive cleared a seat
        1.4s after _drain_waiting re-admitted onto it). The caller's
        bookkeeping said the seat was free; the engine's says otherwise —
        and on the decode thread the engine's view is the truth. Refusing
        costs nothing: every legitimate clear happens after retire has
        popped the stream and before the next admit.
        """
        occupant = self._occupant(slot)
        if occupant is not None:
            self.h_clear_refusals += 1
            logger.warning(
                "🛑 clear_seat REFUSED: seq %d has a live occupant "
                "(%s) — a stale release or reaper false-positive tried to "
                "strip an occupied seat (refusal #%d)",
                slot.seq,
                getattr(occupant, "stream_id", None)
                or getattr(occupant, "request_id", "queued request"),
                self.h_clear_refusals,
            )
            return False
        self.empty_seat(slot)
        slot.static_len = 0
        slot.pinned = False
        slot.cells_lost = None
        return True

    def _occupant(self, slot: SeqSlot) -> Any:
        """The stream live on ``slot``, else the request queued for it (waiting
        for room, or submitted and not yet admitted), else None. DECODE
        THREAD: the engine's view of a seat is the truth there."""
        occupant = next(
            (
                s
                for s in self._streams.values()
                if s.slot is slot and s.phase is not StreamPhase.DONE
            ),
            None,
        )
        if occupant is None:
            occupant = next((r for r in self._waiting if r.slot is slot), None)
        if occupant is None:
            # Submitted, not yet admitted (2026-12-04): the request waits in
            # the join inbox on a seat already prepared for it, and a clear
            # now would take the head from under its first chunk.
            occupant = next(
                (r for r in list(getattr(self, "_join_inbox", ())) if r.slot is slot),
                None,
            )
        return occupant

    def window_seat_sync(self, slot: SeqSlot, n_keep: int) -> int:
        """Slide a pinned session seat's window: drop the oldest ~half of
        the conversation beyond the static head and shift the tail down.
        Blocking (control op);
        callers run it in a threadpool. Returns the new n_tokens."""

        def _do() -> int:
            ctx = self._llama._ctx
            n_tokens = int(slot.n_tokens)
            if self.profile.restricted:
                # A recurrent state cannot forget its middle; seq_add aborts the
                # process on the GDN qwens. Same answer as a media seat.
                self._refuse("window", slot)
                return n_tokens
            if slot.has_media:
                # A media seat cannot slide: M-RoPE forbids KV shift
                # outright (llama_kv_cache::get_can_shift is false when
                # n_pos_per_embd > 1), and even for 1-pos media the
                # sentinel region is not position-dense (cell_debt), so
                # the seq_add arithmetic below would corrupt it. Refuse;
                # the caller's pressure ladder falls through to refresh.
                logger.warning(
                    "🪟 window refused for media seat seq %d — media KV "
                    "cannot shift; seat needs a refresh instead",
                    slot.seq,
                )
                return n_tokens
            n_discard = (n_tokens - n_keep) // 2
            if n_discard <= 0:
                return n_tokens
            # The positions above n_keep move: no boundary survives the slide.
            self._drop_checkpoint(slot)
            self._seat_rm(slot.seq, n_keep, n_keep + n_discard)
            ctx.memory_seq_add(slot.seq, n_keep + n_discard, n_tokens, -n_discard)
            slot.input_ids[n_keep : n_tokens - n_discard] = slot.input_ids[
                n_keep + n_discard : n_tokens
            ]
            del slot.input_ids[n_tokens - n_discard :]
            slot.n_tokens = n_tokens - n_discard
            self._h_forced_windows += 1
            logger.warning(
                "🪟 windowed seat seq %d: dropped %d oldest tokens "
                "(kept %d static head + %d recent)",
                slot.seq,
                n_discard,
                n_keep,
                slot.n_tokens - n_keep,
            )
            return slot.n_tokens

        return self.control(_do).result(timeout=60)

    def _capture_flow(self, s: "StreamState") -> None:
        """Pin a completed BUILD stream's [static + flow head] on the band.

        DECODE THREAD ONLY (called from _retire). The range copy [0, prefix_len)
        excludes the dynamic tail and the generation, which sit above it — the
        pinned prefix is exactly what a later HIT installs. LRU to the band
        size; eviction frees the old seq for reuse."""
        key, plen, head_tokens = s.req.flow_build
        band = self._seq_map.flow_seqs
        if not len(band) or key in self._flow_pins:
            return
        if self.profile.restricted:
            # The pin is a PARTIAL copy [0, plen) -- accepted by llama.cpp on a
            # recurrent seq and silently wrong (the state holds the tail too).
            self._refuse("flow pin", s.slot)
            return
        # The seat's KV position at retire time is s.n_past (slot.n_tokens is
        # not advanced until AFTER capture in _retire — reading it here made
        # this guard reject every real stream: the seat still reported the
        # persona-head length while the full prompt sat decoded above it).
        if int(s.n_past or 0) < plen:
            return  # stream never reached the head boundary — nothing sound to pin
        if not self._window_held(s.slot.seq, plen):
            # What the stream wrote past the prefix let the window layers give
            # the prefix's last cells away: every hit would start on the short
            # copy.
            self.h_window_losses += 1
            logger.warning(
                "🪟 window lost under flow %r: seq %d wrote %d tokens past the "
                "prefix's end at %d and its window layers no longer hold the "
                "window before it (swa_full does not keep it: llama.cpp gives "
                "the cells away) -- not pinned, the flow's next use builds it "
                "again (window loss #%d)",
                key,
                s.slot.seq,
                int(s.n_past) - plen,
                plen,
                self.h_window_losses,
            )
            return
        used = {p.seq for p in self._flow_pins.values()}
        free = [q for q in band if q not in used]
        if not free:
            old_key, old_pin = self._flow_pins.popitem(last=False)
            self._llama._ctx.memory_seq_rm(old_pin.seq, 0, -1)
            free = [old_pin.seq]
            self.h_flow_evicts += 1
            logger.info("flow LRU evict %r → reuse seq %d", old_key, old_pin.seq)
        seq = free[0]
        ctx = self._llama._ctx
        ctx.memory_seq_rm(seq, 0, -1)
        ctx.memory_seq_cp(s.slot.seq, seq, 0, plen)
        self._flow_pins[key] = FlowPin(key, seq, plen, list(head_tokens))
        self.h_flow_builds += 1
        logger.info("🆕 batched flow BUILD %r (seq %d, %d tok)", key, seq, plen)

    def install_snapshot_sync(
        self, slot: SeqSlot, seq: int, key: str, tokens: List[int]
    ) -> None:
        """Whole-seq install of a pinned session snapshot (band ``seq``, its
        ``tokens``) onto a seat: the seat's cells cleared, the pin's shared
        onto it, and the sharing counted once from then on
        (SeqSlot.shared_pins). Blocking (control op)."""

        def _do() -> None:
            self._drop_checkpoint(slot)
            self._seat_rm(slot.seq, 0, -1)
            self._llama._ctx.memory_seq_cp(seq, slot.seq, -1, -1)
            # a snapshot is text above its persona's head (one with media
            # above its head is refused at capture)
            slot.hold(tokens, self._persona_debt(slot))
            slot.shared_pins[key] = len(tokens)

        self.control(_do).result(timeout=30)

    def install_flow_sync(self, slot: SeqSlot, pin: FlowPin) -> None:
        """Whole-seq install of a pinned flow prefix onto a FRESH seat —
        the batched flow HIT. Same soundness contract as install_head_sync
        (nothing above the head yet). Blocking (control op)."""

        def _do() -> None:
            ctx = self._llama._ctx
            self._drop_checkpoint(slot)
            self._seat_rm(slot.seq, 0, -1)
            ctx.memory_seq_cp(pin.seq, slot.seq, -1, -1)
            # a flow prefix is text above its persona's head
            slot.hold(pin.tokens, self._persona_debt(slot))
            # static_len stays the PERSONA head length: the flow prefix sits
            # above it and the split arithmetic passes flow_prefix_len
            # explicitly as kv_base.

        self.control(_do).result(timeout=30)
        self._flow_pins.move_to_end(pin.key)
        self.h_flow_hits += 1
        logger.info(
            "🔁 batched flow HIT %r (seat seq %d, %d tok)",
            pin.key,
            slot.seq,
            pin.n_tokens,
        )

    # -- multimodal install (batched vision) -----------------------------
    #
    # DECODE-THREAD ONLY: the three helpers are control-op BODIES — callers wrap
    # them in self.control(...) and never touch the context themselves.
    # They install a multimodal prefix onto a seat BEFORE admission, so
    # every row they add sits below any stream's rollback mark by
    # construction (pressure rollback can never cross an image row).

    #: input_ids placeholder for image-embedding rows. Negative on purpose:
    #: it can never collide with a real vocab id, and anything that tries
    #: to detokenize or replay it fails loudly instead of silently.
    MEDIA_SENTINEL = -101

    def eval_tokens_on_slot(self, slot: SeqSlot, tokens: List[int]) -> None:
        """Decode plain text tokens onto a seat's seq (≤ n_batch per call).

        Unlike the prefill interleave this bypasses stream machinery
        entirely — it exists for the batched-vision install, where the
        text segments AROUND an image must land on the seq before the
        generation stream is admitted."""
        i = 0
        while i < len(tokens):
            take = tokens[i : i + self._n_batch]
            slot.n_tokens = self._eval_tokens(
                slot.seq, slot.n_tokens, take, "vision install"
            )
            slot.input_ids.extend(int(t) for t in take)
            i += len(take)

    def eval_embd_on_slot(
        self, slot: SeqSlot, embd: Any, n_rows: int, n_embd: int
    ) -> None:
        """Decode pre-encoded image embeddings onto a seat's seq.

        `embd` is a C-contiguous float32 numpy buffer of n_rows x n_embd
        (copied OUT of mtmd scratch by the caller). Rows land in
        ≤ n_batch sub-batches, sequential positions, logits=False. Legal
        only for models needing neither non-causal attention nor M-RoPE
        for image decode (the caller checks; others take the atomic mtmd
        helper). The payload lands as one C copy per sub-batch
        (llama_compat.fill_embd_batch); a per-element Python loop costs
        seconds at this size (2.6M floats per 512-row sub-batch)."""
        from inference.llama_compat import fill_embd_batch, make_batch

        self._idle_lean()
        if self._embd_batch is None or self._embd_batch_width != int(n_embd):
            if self._embd_batch is not None:
                self._embd_batch.close()
            self._embd_batch = make_batch(
                self._n_batch, int(n_embd), self._seq_map.n_seq_max
            )
            self._embd_batch_width = int(n_embd)
        batch = self._embd_batch
        pos = slot.n_tokens
        row = 0
        while row < n_rows:
            take = min(self._n_batch, n_rows - row)
            fill_embd_batch(batch, embd, row, take, int(n_embd), pos, slot.seq)
            ret = self._llama._ctx.decode(batch)
            if ret != 0:
                raise RuntimeError(
                    f"vision install: embd decode ret={ret} at pos {pos} "
                    f"on seq {slot.seq}"
                )
            pos += take
            row += take
        slot.input_ids.extend([self.MEDIA_SENTINEL] * n_rows)
        slot.n_tokens = pos
        slot.has_media = True

    def eval_image_on_slot(
        self, slot: SeqSlot, n_cells: int, decode: Callable[[int], int]
    ) -> None:
        """Decode an image onto a seat's seq in one atomic call, the path for
        images that need non-causal attention or M-RoPE: ``decode(pos)``
        writes the image's ``n_cells`` cells from the seat's position ``pos``
        (mtmd_helper_decode_image_chunk) and returns the position after it.

        POSITION AUTHORITY IS THAT RETURN (mtmd's new n_past). Under M-RoPE
        the image's cells advance the position by only max(rows, columns) --
        paddle: a full page is 1,240 cells moving it by 40 -- and every cell
        sits at the image's first position, so the KV ends THERE until the
        next row lands (MediaGap; 2026-12-21). input_ids stays position-dense
        (every rollback and purge removes by position): it gains one
        MEDIA_SENTINEL per position the image took; the cells beyond them are
        booked as cell_debt, which occupancy adds; and the image is recorded
        as a gap (SeqSlot.kv_end, cut_gaps). Two layouts are taken, read from
        where the cache ends: a cell a position (the KV ends right before the
        next row and the image took as many positions as cells: muse, gemma),
        which books neither debt nor gap; and every cell at the image's first
        position (the KV ends there: M-RoPE), the layout cut_gaps assumes.
        Anything else -- a position moved backwards or past the cells, or the
        cells spread some other way (a video or multi-frame layout) -- is
        refused before anything is booked (VisionInstallError: the request
        falls back), not left for a later cut to miscount."""
        from inference.vision_batched import VisionInstallError

        self._idle_lean()
        ctx = self._llama._ctx
        before = int(slot.n_tokens)
        new_past = int(decode(before))
        delta = new_past - before
        if delta <= 0 or delta > int(n_cells):
            raise VisionInstallError(
                f"M-RoPE position law violated: +{n_cells} cells moved n_past by "
                f"{delta} (expected 1..n_tokens) -- refusing the install"
            )
        last = int(ctx.memory_seq_pos_max(slot.seq))
        sequential = last == new_past - 1 and delta == int(n_cells)
        if not sequential and last != before:
            raise VisionInstallError(
                f"image install on seq {slot.seq}: the KV ends at {last} after "
                f"{n_cells} cells over positions {before}..{new_past - 1}: neither "
                "a cell a position nor every cell at the image's first position "
                "(M-RoPE), the two layouts a seat's record and its cuts know -- "
                "refusing the install"
            )
        # Past the drafter's decode hook too: keep the seat covered
        # (speculative_dflash.DFlashDrafter.bridge).
        drafter = getattr(ctx, "_dflash", None)
        if drafter is not None:
            drafter.bridge(slot.seq, before, new_past)
        debt = int(n_cells) - delta
        slot.input_ids.extend([self.MEDIA_SENTINEL] * delta)
        slot.cell_debt += debt
        if not sequential:
            slot.media_gaps += (MediaGap(last=before, end=new_past, debt=debt),)
        slot.n_tokens = new_past
        slot.has_media = True

    def repin(
        self,
        persona_heads: Dict[str, PersonaHead],
        reasoning_heads: Dict[str, PersonaHead],
    ) -> int:
        """The heads pinned again on a rebuilt context; every rebuild (a
        proactive refresh, a latch heal) ends here. The old context's cells
        are gone: the seats say so (lose_cells), the flow pins are dropped
        (the next use of a flow builds it again) and the batch is made again
        against the new context. Returns how many flow pins were dropped."""
        self._persona_heads = dict(persona_heads)
        self._reasoning_heads = dict(reasoning_heads)
        self.lose_cells()
        self._batch = None
        dropped = len(self._flow_pins)
        self._flow_pins.clear()
        return dropped

    def lose_cells(self) -> int:
        """Every cell of the context is gone (DECODE THREAD, or the engine
        paused). Each seat's bookkeeping says so: nothing above nothing (no
        position, no head, no media, no cell debt, no shared pins). A seat a
        session holds (``pinned``) keeps what it held as its ``cells_lost``
        mark, which the session's next turn replays; a seat already marked
        keeps its mark (its record is still the session's). An idle seat is
        re-forked by its next prepare_seat; a seat held by a request without
        a session prefills its whole prompt from position 0. Returns how many
        seats were marked now."""
        marked = 0
        for seat in self._seats:
            if seat.pinned and seat.cells_lost is None:
                n = int(seat.n_tokens)
                seat.cells_lost = LostCells(
                    tokens=tuple(int(t) for t in seat.input_ids[:n]),
                    static_len=int(seat.static_len),
                    complete=len(seat.input_ids) >= n,
                )
                marked += 1
            # The spare's cells went with the context: only the record goes.
            self._drop_checkpoint(seat, cells_gone=True)
            seat.hold([])
            seat.static_len = 0
            seat.shared_pins.clear()
            if not seat.pinned:
                # A session's seat keeps the line of the head it runs on: its
                # replay is rebuilt on that head (the backend's
                # restore_session_static), as it held it (2026-12-15). Any
                # other seat gets a head again at its next prepare_seat.
                seat._reasoning_current = None
        self._copied_seqs.clear()
        self._ring_cut_seqs.clear()
        if marked:
            logger.warning(
                "🧼 context cells gone: %d session seat(s) marked; each session "
                "re-forks its head and replays its context at its next turn",
                marked,
            )
        return marked

    def install_head_sync(self, slot: SeqSlot, head: PersonaHead) -> None:
        """Whole-seq replace of a seat's content with a head (persona or
        reasoning level; copied if pinned, read if not) — sound only at turn
        0, before anything sits above the head. Blocking (control op)."""

        self.control(lambda: self._install_head(slot, head)).result(
            timeout=head_op_timeout(head)
        )

    def splice_head_sync(self, slot: SeqSlot, head: PersonaHead) -> bool:
        """Mid-session head SPLICE: replace ONLY the head span [0, head_len)
        of a seat's seq with a pinned head, leaving the conversation above it
        intact (2026-06-validated mechanism: 237 swaps, 0 corruption). Sound iff the
        target head's length equals the seat's current static head length, so
        body positions stay aligned. Blocking (control op)."""

        def _do() -> bool:
            ctx = self._llama._ctx
            hlen = head.n_tokens
            if self.profile.restricted:
                # A front seq_rm is accepted on recurrent state and leaves it wrong.
                self._refuse("head splice", slot)
                return False
            if hlen <= 0 or hlen != int(slot.static_len) or hlen > int(slot.n_tokens):
                logger.warning(
                    "🧠 seat head-splice refused: head %d vs static %d (n=%d, seq %d)",
                    hlen,
                    slot.static_len,
                    slot.n_tokens,
                    slot.seq,
                )
                return False
            self._seat_rm(slot.seq, 0, hlen)
            ctx.memory_seq_cp(head.seq, slot.seq, -1, -1)
            slot.input_ids[:hlen] = list(head.tokens)
            slot._reasoning_current = head.line
            return True

        return self.control(_do).result(timeout=30)

    def splice_stale_body_sync(self, slot: SeqSlot, head: PersonaHead) -> HeadSplice:
        """Put ``head`` (a reasoning level's, or the persona's) under a seat
        on the RESTRICTED profile, keeping what the seat holds above its head
        (module doc, HEAD SWAP ON THE RESTRICTED PROFILE). Blocking (control
        op), between a session's turns: the caller holds the backend's
        generation_guard (the turn's outer guard). Returns what it did."""
        return self.control(lambda: self._splice_stale_body(slot, head)).result(
            timeout=head_op_timeout(head)
        )

    def _splice_stale_body(self, slot: SeqSlot, head: PersonaHead) -> HeadSplice:
        """splice_stale_body_sync's body (DECODE THREAD).

        A seat with no body (its head alone, scrubbed, or its cells lost) is
        prepared on ``head`` whole: exact, and what its session's replay
        builds on. A seat with a body takes the two copies on the scratch
        sequence, verified (the scratch must end where the seat does: the
        hybrid's seq_pos_max is the smaller of its attention and recurrent
        ends, so a body or a recurrent tail the copy did not bring shows
        there), and only then moves onto the seat: cleared, the scratch
        forked onto it whole (the "full seq state moved" op of
        dev/caching/HYBRID.md §3, at the noise floor), the scratch cleared.
        A seat's armed turn checkpoint goes first, as with every op that
        replaces its cells (its spare holds the seat under the old head). The
        drafter's copy of the seat restarts (its rows were encoded under the
        old head; as after a cut, only acceptance can suffer). A seat whose
        last decode's rejected draft rows wait in the rollback ring cannot be
        copied (the copy would carry the state from before that cut, as a
        checkpoint at admission would: _checkpoint_refusal); it is cleared
        and takes the head whole instead (HeadSplice.REPLAYED), and its
        session replays its history under it."""
        if not (self.profile.restricted and self.profile.recurrent):
            raise RuntimeError(
                "the stale-body splice runs only on the restricted profile of a "
                "model with recurrent state (the backend refuses the head swap "
                "on any other restricted cache at load)"
            )
        streams = self.profile.seq_streams
        if streams:
            # No band and no scratch on this cache (module doc, HEAD READ):
            # the seat's spare is the scratch, and the body comes by the
            # cache's tail copy, asked for below (memory_seq_cp_tail_ok).
            scratch = slot.spare_seq
            if scratch is None:
                raise RuntimeError(
                    f"a head splice on seq {slot.seq} needs the seat's spare "
                    "sequence as its scratch on a cache that keeps a stream per "
                    "sequence, and this context has no spare band (the backend "
                    "plans one for a family that drops earlier reasoning)"
                )
        else:
            scratch = self._seq_map.splice_scratch
            if scratch is None:
                raise RuntimeError(
                    "the stale-body splice needs the seq map's splice scratch, "
                    "which the backend plans with the reasoning band "
                    "(reasoning_head_swap on the restricted profile) unless the "
                    "cache copies whole sequences only"
                )
            if not head.pinned:
                raise RuntimeError(
                    f"head {head.name!r} is not pinned: a head is read only on "
                    "a cache that keeps a stream per sequence (this one pins "
                    "its levels on the reasoning band)"
                )
        occupant = self._occupant(slot)
        if occupant is not None:
            raise RuntimeError(
                f"head splice on seq {slot.seq} while a stream holds the seat "
                f"({getattr(occupant, 'stream_id', None) or 'queued'}): a swap "
                "runs between a session's turns"
            )
        n, hlen = int(slot.n_tokens), head.n_tokens
        static = int(slot.static_len)
        if slot.cells_lost is not None or static <= 0 or n <= static:
            self.prepare_seat(slot, slot.persona, head=head)
            return HeadSplice.INSTALLED
        if hlen != static:
            return HeadSplice.UNEQUAL
        if int(slot.seq) in self._ring_cut_seqs:
            # Refresh, then the level: the whole-sequence clear in
            # _install_head drops the pending cut with the cells.
            self._install_head(slot, head)
            return HeadSplice.REPLAYED
        ctx = self._llama._ctx
        if streams:
            # the scratch is the seat's spare: its checkpoint (the seat under
            # the old head) goes before anything lands there
            self._drop_checkpoint(slot)
        ctx.memory_seq_rm(scratch, 0, -1)
        self._head_onto(scratch, head)
        if streams and not ctx.memory_seq_cp_tail_ok(slot.seq, scratch, hlen):
            # The exact route: the head on the scratch moves onto the cleared
            # seat whole, and the session replays its history under it.
            self._seat_rm(slot.seq, 0, -1)
            ctx.memory_seq_cp(scratch, slot.seq, -1, -1)
            ctx.memory_seq_rm(scratch, 0, -1)
            if int(ctx.memory_seq_pos_max(slot.seq)) != hlen - 1:
                self._scrub_seat(slot, f"the head's move did not end at {hlen - 1}")
                return HeadSplice.SCRUBBED
            slot.hold(head.tokens, self._fork_debt(head))
            slot.static_len = hlen
            slot._reasoning_current = head.line
            return HeadSplice.REPLAYED
        end = slot.kv_end(n)  # where the seat's KV ends (an M-RoPE image's gap)
        ctx.memory_seq_cp(slot.seq, scratch, hlen, -1)
        if int(ctx.memory_seq_pos_max(scratch)) != end:
            ctx.memory_seq_rm(scratch, 0, -1)
            return HeadSplice.UNVERIFIED
        self._drop_checkpoint(slot)
        self._seat_rm(slot.seq, 0, -1)
        ctx.memory_seq_cp(scratch, slot.seq, -1, -1)
        ctx.memory_seq_rm(scratch, 0, -1)
        if int(ctx.memory_seq_pos_max(slot.seq)) != end:
            self._scrub_seat(slot, f"the head splice's move did not end at {end}")
            return HeadSplice.SCRUBBED
        # Same token count, same persona's images (a level changes one line):
        # the head's cell debt and the seat's other bookkeeping stand.
        slot.input_ids[:hlen] = list(head.tokens)
        slot._reasoning_current = head.line
        if self._spec is not None:
            self._spec.restart(slot.seq)
        return HeadSplice.SPLICED

    def _installed_head(self, slot: SeqSlot) -> Optional[PersonaHead]:
        """The pinned head the seat's session runs on: its reasoning line's
        head, else (the default point's line, which is never pinned) its
        persona's head. None when neither is pinned."""
        head = self._reasoning_heads.get(slot._reasoning_current)
        return head if head is not None else self._persona_heads.get(slot.persona)

    # -- memory profile ----------------------------------------------------------

    def _refuse(self, op: str, slot: SeqSlot) -> None:
        self.h_hybrid_refusals += 1
        logger.warning(
            "🧬 %s refused on seq %d: restricted memory profile (recurrent state "
            "or a windowed cache cannot be cut, shifted or partially copied) "
            "-- refusal #%d",
            op,
            slot.seq,
            self.h_hybrid_refusals,
        )

    def _seat_rm(self, seq: int, p0: int, p1: int = -1):
        """memory_seq_rm on a SEAT's cells (decode thread). Ends any snapshot
        sharing the seat recorded from p0 on (SeqSlot.shared_pins). A tail cut
        cuts the seat's media gaps and their debt with its cells
        (SeqSlot.cut_media); a caller that removes the whole sequence writes
        the seat's record itself (SeqSlot.hold, or a restore)."""
        seats = [seat for seat in self._seats if int(seat.seq) == int(seq)]
        tail = int(p0) > 0 and int(p1) < 0
        # The record is cut BEFORE the op, so a drafter mirroring it reads where
        # the seat's next row lands after it (next_row); put back if the cache
        # refuses the cut.
        held = [(seat, seat.media_gaps, seat.cell_debt) for seat in seats]
        if tail:
            for seat in seats:
                seat.cut_media(p0)
        ok = self._llama._ctx.memory_seq_rm(seq, p0, p1)
        if tail and ok is False:
            for seat, gaps, debt in held:
                seat.media_gaps, seat.cell_debt = gaps, debt
        for seat in seats:
            if seat.shared_pins:
                seat.cut_shared(p0)
        if int(p0) <= 0 and int(p1) < 0:
            # the whole sequence: no copy shares it, no ring cut waits on it
            self._copied_seqs.discard(int(seq))
            self._ring_cut_seqs.discard(int(seq))
        return ok

    def next_row(self, seq: int, end: int) -> int:
        """Where the next row of ``seq`` lands while its KV ends at ``end``
        (DECODE THREAD: the drafter's mirror of an op, DFlashDrafter.next_row):
        the row after ``end``, or, when ``end`` is the position a recorded
        M-RoPE image's cells sit at (MediaGap.last) on the seat that holds
        ``seq`` or whose spare it is, the image's end. A seat's KV ends there
        only while nothing past the image is held, so the match is the seat's
        position."""
        for seat in self._seats:
            if int(seq) in (int(seat.seq), seat.spare_seq):
                for gap in seat.media_gaps:
                    if gap.last == int(end):
                        return int(gap.end)
                break
        return int(end) + 1

    def empty_seat(self, slot: SeqSlot) -> None:
        """Empty a seat (DECODE THREAD: a control op's body, or the decode
        loop): its turn checkpoint dropped, its whole sequence removed, and its
        record says it holds nothing (SeqSlot.hold). Its ``static_len``, its
        session mark and its refresh flag are the caller's."""
        self._drop_checkpoint(slot)
        self._seat_rm(slot.seq, 0, -1)
        slot.hold([])

    def _rewind_seq(self, slot: SeqSlot, pos: int) -> bool:
        """Cut the seat's seq back to [0, pos). DECODE THREAD. The full profile
        trusts the tail rm (attention KV cuts exactly). The restricted profile
        VERIFIES it: a windowed cache must still hold the window the next
        position attends to, the recurrent half refuses a cut through cells it
        already absorbed (False), and only a cache that now ends where the seat
        says it must (SeqSlot.kv_end: pos - 1, or an M-RoPE image's cells)
        counts as rewound."""
        seq = int(slot.seq)
        ctx = self._llama._ctx
        window = self.profile.swa_window
        if self.profile.restricted and window > 0:
            # A windowed cache gives a cell away as soon as it leaves its seq's
            # window (llama_kv_cache::find_slot: masked against seq_pos_max + 1),
            # to any seq, and accepts a cut below what it still holds silently
            # (the next decode attends to a short window). It keeps one invariant:
            # apply_ubatch purges every position of a seq below a cell it gives
            # away, so every position in [seq_pos_min, seq_pos_max] is present.
            # The position written next attends to [pos - window + 1, pos), so a
            # cut is exact when it is empty (pos past the seq's end -- the
            # pressure rollback, since llama.cpp undoes a failed placement) or
            # seq_pos_min <= pos - window + 1. A draft's rejected rows are always
            # such a cut: the decode that wrote them gave away only cells out of
            # the window of the position BEFORE it. Standard and chunked windows
            # (a chunk starts no earlier). dev/llama_bindings/window_draft_cut_probe.py
            last = int(ctx.memory_seq_pos_max(seq))
            if int(pos) <= last:
                start = int(ctx.memory_seq_pos_min(seq))
                if start > max(0, int(pos) - int(window) + 1):
                    return False
        through = self.profile.recurrent and int(pos) <= int(
            ctx.memory_seq_pos_max(seq)
        )
        ok = self._seat_rm(seq, pos, -1)
        if not self.profile.restricted:
            return True
        if ok is False:
            return False
        if through and int(pos) > 0:
            # Taken inside the rollback ring: llama.cpp applies it when the
            # sequence next decodes (_checkpoint_refusal).
            self._ring_cut_seqs.add(int(seq))
        return int(ctx.memory_seq_pos_max(seq)) == slot.kv_end(pos)

    def _scrub_stream(self, s: StreamState, why: str) -> None:
        """Fail one stream with a retriable error and empty its seat (DECODE
        THREAD): the seat's state no longer matches any position its owner
        could resume from. The seat re-prepares (head re-forked) before reuse."""
        s.phase = StreamPhase.DONE
        self._streams.pop(s.stream_id, None)
        error = RetriableEngineError(
            f"seq {s.slot.seq}: {why}; retry lands on a clean seat"
        )
        self._finish(s, error)
        self._scrub_seat(s.slot, why)

    def _scrub_seat(self, slot: SeqSlot, why: str) -> None:
        self.empty_seat(slot)
        slot._needs_context_refresh = True
        self.h_hybrid_scrubs += 1
        logger.warning(
            "🧬 seq %d scrubbed (%s) -- scrub #%d", slot.seq, why, self.h_hybrid_scrubs
        )

    def _purge_seat(self, slot: SeqSlot, pos: int) -> None:
        """SeqSlot.purge_to's body (DECODE THREAD). A seat whose cells a
        rebuild dropped (cells_lost): its record is cut at pos instead, so the
        replay leaves the purged span out. Full profile: tail rm (a turn
        checkpoint above pos goes with the cells), and the seat is marked as
        after a rebuild where its window is gone (_cut_held). Hybrid: nothing
        above pos -> nothing to do; back to the persona head -> clear + re-fork it
        (whole-seq ops); to the seat's turn checkpoint -> restore it
        (_rollback_seat, which scrubs if the restore does not verify);
        anywhere else -> scrub, and the owner's refresh flag sends it to
        replay."""
        if slot.cells_lost is not None:
            slot.cells_lost = slot.cells_lost.cut(pos)
            return
        if not self.profile.restricted:
            if slot.checkpoint is not None and slot.checkpoint.pos > pos:
                self._drop_checkpoint(slot)
            self._seat_rm(slot.seq, pos, -1)
            if int(pos) <= 0:
                # the whole sequence went, and _seat_rm cuts the record only
                # for a tail cut (the splice copies a whole sequence back)
                slot.hold([])
                return
            del slot.input_ids[pos:]
            slot.n_tokens = pos
            self._cut_held(slot)
            return
        if pos >= int(slot.n_tokens):
            return
        # the head the seat runs on, a reasoning level's included (2026-12-15)
        head = self._installed_head(slot)
        if head is not None and pos == head.n_tokens == int(slot.static_len):
            self._install_head(slot, head)
            return
        if slot.checkpoint is not None and slot.checkpoint.pos == pos:
            self._rollback_seat(slot, pos)
            return
        self._scrub_seat(slot, f"purge to {pos} has no recurrent state to return to")

    # -- a window lost under a cut (module doc) ----------------------------------

    def _window_held(self, seq: int, pos: int, end: Optional[int] = None) -> bool:
        """Whether the window layers still hold every position of ``seq`` that
        a row at ``pos`` attends to: [pos - window + 1, pos). FULL PROFILE,
        DECODE THREAD. True without a look where the model has no window layers
        (CacheProfile.full_window 0). ``end``: where the sequence ends with
        positions [0, pos) held (SeqSlot.kv_end; pos - 1 unless given).

        What is read is the window layers' own answer: with two caches,
        llama.cpp reports a sequence's first and last position from the window
        layers' (llama_kv_cache_iswa::seq_pos_min / seq_pos_max), and
        apply_ubatch leaves no hole between them (_rewind_seq's note). Two
        reads of a sorted set's ends."""
        window = int(self.profile.full_window)
        if window <= 0 or int(pos) <= 0:
            return True
        ctx = self._llama._ctx
        end = int(pos) - 1 if end is None else int(end)
        if int(ctx.memory_seq_pos_max(int(seq))) < end:
            return False
        return int(ctx.memory_seq_pos_min(int(seq))) <= max(0, end + 2 - window)

    def _cut_held(self, slot: SeqSlot) -> bool:
        """After a tail cut of a seat on the full profile, its record cut with
        it: whether the seat still holds the window its next row attends to
        (_window_held). DECODE THREAD.

        Where it does not, the seat is never served on. One cut back to its
        head gets the head again (nothing above it is left to replay): True.
        Any other is emptied in every layer and marked ``cells_lost`` with what
        it held, as a context rebuild marks it (lose_cells), its reasoning line
        kept: the session forks its head again and replays its context with its
        next turn (core/session_manager.py _take_back_lost_cells). False."""
        pos = int(slot.n_tokens)
        if self._window_held(slot.seq, pos, slot.kv_end(pos)):
            return True
        self.h_window_losses += 1
        head = self._installed_head(slot)
        bare = head is not None and pos == head.n_tokens == int(slot.static_len)
        logger.warning(
            "🪟 window lost on seq %d: cut back to %d, its window layers no "
            "longer hold the window of %d before it (swa_full does not keep "
            "it: llama.cpp gives the cells away) -- %s (window loss #%d)",
            slot.seq,
            pos,
            int(self.profile.full_window),
            (
                "its head is forked again"
                if bare
                else "seat emptied, its session replays "
                f"{pos - int(slot.static_len)} tokens with its next turn"
            ),
            self.h_window_losses,
        )
        if bare:
            self._install_head(slot, head)
            return True
        lost = LostCells(
            tokens=tuple(int(t) for t in slot.input_ids[:pos]),
            static_len=int(slot.static_len),
            complete=len(slot.input_ids) >= pos,
            why="under a cut (its window layers had given the window away)",
        )
        self.empty_seat(slot)
        slot.static_len = 0
        slot.cells_lost = lost
        return False

    # -- turn checkpoints (module doc, TURN CHECKPOINTS) -------------------------

    def _checkpoint_refusal(self, req: StreamRequest) -> Optional[str]:
        """Why ``req``'s checkpoint_at cannot be served, or None (it asks for
        none, or it can be). A wiring fault of the caller's, refused before
        the stream is admitted."""
        at = req.checkpoint_at
        if at is None:
            return None
        if not 0 <= int(at) <= len(req.prompt_tokens):
            return (
                f"checkpoint_at {at} lies outside the {len(req.prompt_tokens)}-token "
                "prompt"
            )
        if self.profile.restricted and req.slot.spare_seq is None:
            return (
                f"checkpoint_at asked on seq {req.slot.seq}, which has no spare "
                "sequence: the context has no spare band (the restricted profile "
                "plans one only for a family that drops earlier reasoning, on the "
                "primary model)"
            )
        if (
            int(at) == 0
            and self.profile.restricted
            and int(req.slot.seq) in self._ring_cut_seqs
        ):
            # Taken at admission, the copy would come before the seat's next
            # decode, and llama.cpp applies a ring cut only then: the spare
            # would share the cell with the state from before the cut, rows
            # the stream rejected absorbed in it (module doc, "With a
            # drafter").
            return (
                f"checkpoint_at 0 asked on seq {req.slot.seq}, whose last decode's "
                "rejected draft rows were cut inside the rollback ring and are "
                "applied only at its next decode: a copy onto the spare now "
                "would take the state from before that cut"
            )
        return None

    @staticmethod
    def _checkpoint_due(s: StreamState) -> bool:
        """The stream asked for a checkpoint, has not taken it, and its seat
        now holds the boundary's rows."""
        at = s.req.checkpoint_at
        return at is not None and not s.checkpointed and s.prompt_pos >= at

    def _capture(self, s: StreamState) -> None:
        """Take the stream's turn checkpoint (DECODE THREAD, between decodes):
        the record of its seat at the boundary and, on the restricted profile,
        the seat copied onto its spare (the spare cleared, then the seat
        forked onto it, as a head is forked onto a seat): the whole sequence
        where the model has recurrent state or the cache keeps a stream per
        sequence, the window the boundary attends to on any other windowed
        cache (_spare_from). A checkpoint still armed from an
        earlier turn is replaced (and counted dropped)."""
        slot = s.slot
        pos = int(s.gen_start_pos) - len(s.req.prompt_tokens) + int(s.req.checkpoint_at)
        if slot.checkpoint is not None:
            self.h_checkpoint_drops += 1
        if self.profile.restricted:
            ctx = self._llama._ctx
            ctx.memory_seq_rm(slot.spare_seq, 0, -1)
            ctx.memory_seq_cp(slot.seq, slot.spare_seq, self._spare_from(pos), -1)
            self._copied_seqs.add(int(slot.seq))
        # the seat's media as it stood at the boundary (an image lies below
        # every stream's first row: installed before it was admitted)
        gaps, debt_change = cut_gaps(slot.media_gaps, pos)
        slot.checkpoint = TurnCheckpoint(
            pos=pos,
            tokens=tuple(slot.input_ids[:pos]),
            static_len=int(slot.static_len),
            cell_debt=int(slot.cell_debt) + debt_change,
            has_media=bool(slot.has_media),
            reasoning_line=slot._reasoning_current,
            media_gaps=gaps,
        )
        s.checkpointed = True
        self.h_checkpoint_captures += 1

    def _rollback_seat(self, slot: SeqSlot, pos: int) -> bool:
        """SeqSlot.rollback_to's body (DECODE THREAD); its docstring is the
        contract."""
        ck = slot.checkpoint
        if ck is None:
            return False
        if self._occupant(slot) is not None:
            logger.error(
                "🧷 rollback of seq %d to %d refused: a stream still holds the "
                "seat (the turn's stream must have ended first)",
                slot.seq,
                pos,
            )
            return False
        if not self.profile.restricted:
            if not int(ck.pos) <= int(pos) <= int(slot.n_tokens):
                return False
            slot.checkpoint = None
            self._seat_rm(slot.seq, pos, -1)
            if int(pos) <= 0:
                slot.hold([])  # the whole sequence went (as in _purge_seat)
            else:
                del slot.input_ids[pos:]
                slot.n_tokens = int(pos)
                if not self._cut_held(slot):
                    self.h_checkpoint_restore_failures += 1
                    return False
            self.h_checkpoint_restores += 1
            return True
        if int(ck.pos) != int(pos):
            return False
        ctx = self._llama._ctx
        slot.checkpoint = None
        # Recurrent state, or a stream per sequence: the seat is replaced by
        # its spare whole (neither can be cut back to the boundary). Any other
        # windowed cache: the seat keeps every position below the boundary in
        # its full-attention layers (they are never given away), so it is cut
        # back to the boundary and the spare gives back the window, which the
        # window layers may have given away while the turn ran.
        whole = self.profile.recurrent or self.profile.seq_streams
        self._seat_rm(slot.seq, 0 if whole else int(pos), -1)
        # the checkpoint's media before the copy: a drafter mirroring it reads
        # where the seat's next row lands (next_row)
        slot.media_gaps = ck.media_gaps
        ctx.memory_seq_cp(slot.spare_seq, slot.seq, -1, -1)
        ctx.memory_seq_rm(slot.spare_seq, 0, -1)
        self._copied_seqs.discard(int(slot.seq))
        if not self._holds_up_to(slot.seq, int(pos), kv_end(ck.media_gaps, pos)):
            self.h_checkpoint_restore_failures += 1
            self._scrub_seat(slot, f"its checkpoint at {pos} did not restore")
            return False
        slot.n_tokens = int(pos)
        slot.input_ids = list(ck.tokens)
        slot.static_len = ck.static_len
        slot.cell_debt = ck.cell_debt
        slot.has_media = ck.has_media
        # The whole sequence came back, its head included (a tail cut, on the
        # full profile, leaves the head the seat holds now).
        slot._reasoning_current = ck.reasoning_line
        self.h_checkpoint_restores += 1
        return True

    def _spare_from(self, pos: int) -> int:
        """The first position a capture at ``pos`` copies onto the spare: -1 (the
        whole sequence) where the model has recurrent state, which a partial
        copy leaves wrong, and where the cache keeps a stream per sequence,
        which takes no ranged copy and shares no cell (so the reason below
        does not hold there); on any other windowed cache, the window the
        position ``pos`` attends to, and nothing below it.

        Why not the whole sequence on a windowed cache (2026-12-14, gemma-4-12b
        on the 3090): llama.cpp gives a sequence's cell away once it has left
        that sequence's window, but only a cell ONE sequence holds
        (llama_kv_cache::find_slot), and only when its scan reaches it, so a
        seat holds every window cell it has written since the scan last passed
        (after a long prefill, 3,585 of the cache's 4,608 cells; the head held
        the rest). A whole copy made all of them cells two sequences hold, none
        could be given away while the turn ran, and its first generated token
        found no cell: every later turn was cut after one token. The window
        copy pins only cells the seat could not give away at that moment
        anyway, one window, which the spare's sequence id buys in the cache's
        size (n_swa x n_seq_max + n_ubatch)."""
        if (
            self.profile.recurrent
            or self.profile.seq_streams
            or self.profile.swa_window <= 0
        ):
            return -1
        return max(0, int(pos) - int(self.profile.swa_window))

    def _holds_up_to(self, seq: int, pos: int, end: int) -> bool:
        """``seq`` ends at ``end`` (``pos - 1``, or the cells of an M-RoPE
        image whose gap ``pos - 1`` lies in: kv_end) and, on a windowed
        cache, still holds every position the next one attends to
        (_rewind_seq's rule). A cache that keeps a stream per sequence is read
        by its end alone: it reports its last position as its first as well
        (so that nothing is cut back inside its window), which says nothing
        about what a whole copy brought back."""
        ctx = self._llama._ctx
        if int(ctx.memory_seq_pos_max(seq)) != int(end):
            return False
        window = self.profile.swa_window
        if window > 0 and pos > 0 and not self.profile.seq_streams:
            if int(ctx.memory_seq_pos_min(seq)) > max(0, pos - int(window) + 1):
                return False
        return True

    def _drop_checkpoint(self, slot: SeqSlot, cells_gone: bool = False) -> None:
        """The seat's turn checkpoint goes, and with it the spare's cells
        (DECODE THREAD, or the engine paused). ``cells_gone``: the context
        that held them is gone already (lose_cells), so only the record
        goes."""
        if slot.checkpoint is None:
            return
        slot.checkpoint = None
        self.h_checkpoint_drops += 1
        self._copied_seqs.discard(int(slot.seq))
        if slot.spare_seq is not None and not cells_gone:
            self._llama._ctx.memory_seq_rm(slot.spare_seq, 0, -1)

    def drop_checkpoint_sync(self, slot: SeqSlot) -> bool:
        """Drop ``slot``'s turn checkpoint without restoring it: the turn's
        boundary is no longer wanted (the session keeps what the seat holds).
        Returns whether one was armed. A control op: blocking, callers run it
        in a threadpool; the session layer reaches it through the seat's
        engine (``instance._engine_ref.drop_checkpoint_sync(instance)``).
        Like rollback_to it touches the context on a held seat, so the caller
        holds the backend's generation_guard (the turn's outer guard)."""

        def _do() -> bool:
            armed = slot.checkpoint is not None
            self._drop_checkpoint(slot)
            return armed

        return self.control(_do).result(timeout=30)

    # -- helpers ---------------------------------------------------------------

    def _tracker_call(self, method: str) -> None:
        """Feed the process-global GenerationTracker's progress meter
        (health's tokens_generated / seconds_since_last_token). With N
        concurrent streams the meter aggregates across streams — the right
        semantics for 'are tokens flowing'; per-request timing comes from
        the per-stream _last_* stash instead."""
        try:
            from core.generation_tracker import get_tracker

            getattr(get_tracker(), method)()
        except Exception:  # noqa: BLE001 — telemetry must never break decode
            pass

    def _default_sampler_factory(self, req: StreamRequest) -> Any:
        from inference.llama_compat import sampling

        params = build_sampling_params(
            req.sampling_kwargs,
            seed=req.seed,
            fallback_seed=self._llama._seed,
            grammar=req.grammar,
        )
        return sampling().SamplingContext(params, self._llama._model)

    def _default_is_eog(self, token: int) -> bool:
        from inference.llama_compat import is_eog

        return is_eog(self._llama._model, token)

    def _ensure_batch(self) -> Any:
        if self._batch is None:
            from inference.llama_compat import make_batch

            self._batch = make_batch(self._n_batch, 0, self._seq_map.n_seq_max)
        # NO BUDGET GROWTH HERE. This is where the 2026-08-24/25 livelock
        # lived: growing once per step cancelled _relieve_pressure's halving
        # exactly, so the ladder never descended and rung 2 was unreachable.
        # Growth now happens in _grow_prefill_budget, after a decode that
        # actually SUCCEEDED.
        return self._batch

    def _make_repetition_guard(self) -> Any:
        if self.options.repetition_guard is not None:
            return self.options.repetition_guard()
        try:
            from core.config import GenerationConfig
            from inference.repetition import RepetitionGuard

            # No guard factory (an engine built without a backend): the
            # schema's thresholds.
            return RepetitionGuard.from_generation(GenerationConfig())
        except Exception:  # noqa: BLE001 — engine must work in bare tests
            return None

    def _long_cycle_on(self) -> bool:
        return self.options.long_cycle_guard

    # -- health -----------------------------------------------------------

    def _pool_n_ctx(self) -> int:
        """The shared cell size, from a CACHED int — never a live context
        dereference (see inference/capacity.py rule 2).

        THE POOL IS NOT THE STREAM CEILING. `_n_ctx` is clamped to the
        per-STREAM ceiling (min(allocation, model_max_context, per-seq window))
        for every prompt-length guard, and this used to read it as the pool:
        muse on the 2x3090 allocated 327,680 cells (17.4 GB of KV) at every
        boot from 2026-09-29, while admission counted 131,072 -- ~196k cells
        idle while curator sessions holding ~100k refused a 16k prompt
        (2026-10-12). The backend records the allocation as `_n_ctx_pool`."""
        return self._pool_for(int(getattr(self._llama, "_n_ctx", 0) or 0))

    def _pool_for(self, n_ctx: int) -> int:
        """The SHARED pool a stream whose own ceiling is `n_ctx` competes in:
        the allocation the backend recorded (`_n_ctx_pool`), else `n_ctx` --
        the reading from before the split, when the two were one number."""
        alloc = getattr(self._llama, "_n_ctx_pool", 0)
        return int(alloc) if isinstance(alloc, int) and alloc > 0 else int(n_ctx or 0)

    @property
    def _pool_slack(self) -> int:
        """Cells held back when sizing admissions: ONE batch for the decode in
        flight, ONE for the marginal admission's first prefill chunk.

        _POOL_SLACK = 256 was a guess that predated n_batch = 2048. It let a
        stream be admitted with less than an EIGHTH of a prefill batch of
        headroom above its prompt, which is how a 31,244-token prompt entered
        a pool that could not seat 2,048 rows (2026-08-24/25). The slack is by
        definition a function of the batch size, so it is derived from it.

        Capped at n_ctx // 8 so a small deployment or test context is not
        consumed by its own safety margin — n_ctx 4096 with n_batch 2048 would
        otherwise report zero free cells forever, an outage dressed as caution.
        """
        n_ctx = self._pool_n_ctx()
        want = max(_POOL_SLACK, 2 * self._n_batch)
        if not n_ctx:
            return want
        return min(want, max(_POOL_SLACK, n_ctx // 8))

    def _shared_fields(self) -> dict:
        """The numbers capacity_fields() and health() both report, computed
        once here (the same thread rule as capacity_fields)."""
        n_ctx = self._pool_n_ctx()
        return {
            "active_streams": sum(
                1 for s in self._streams.values() if s.phase is not StreamPhase.DONE
            ),
            "waiting": len(self._waiting),
            "free_cells": self._free_cells(n_ctx),
            "live_occupancy": self._live_occupancy(),
            "pinned_occupancy": self._pinned_occupancy(),
            "kv_pool_tokens": n_ctx,
            "engine_steps": self._h_steps,
            "prefill_budget": self._live_prefill_budget,
            "kv_pressure_events": self._h_kv_pressure_events,
            "kv_forced_windows": self._h_forced_windows,
            "kv_evictions": self._h_evictions,
            "decode_failures": self.h_decode_failures,
            "engine_fatal": str(self._fatal) if self._fatal else None,
        }

    def capacity_fields(self) -> dict:
        """Every number a scheduler needs, as plain ints. Its key set is
        frozen (inference/capacity.py's snapshot type).

        MUST be called on the decode thread (or with it parked): it walks
        `self._streams` and `self._seats`, which the decode thread mutates.
        """
        # SEATS FROM STREAM OCCUPANCY, not the backend's checkout queue.
        # Those two answer different questions: the queue says "may I hold
        # an instance", occupancy says "is a sequence actually decoding".
        # A scheduler asking whether work can START now wants the latter,
        # and it is the one this thread can read without a lock.
        busy_seqs = {
            s.slot.seq
            for s in self._streams.values()
            if s.phase is not StreamPhase.DONE and s.slot is not None
        }
        seats_total = len(self._seats)
        return {
            **self._shared_fields(),
            "serving": not self._paused and self._fatal is None,
            "seats_total": seats_total,
            "seats_checked_out": len(busy_seqs),
            "seats_free": max(0, seats_total - len(busy_seqs)),
            "n_ctx_seq": max((int(seat._n_ctx) for seat in self._seats), default=0),
            "pool_slack": self._pool_slack,
            "min_admit_budget": _MIN_ADMIT_BUDGET,
            "static_prefix_tokens": max(
                (int(seat.static_len) for seat in self._seats), default=0
            ),
        }

    def _publish_capacity(self) -> None:
        """Occupancy changed — tell anyone watching.

        Telemetry must never break decode: this is the same bare-except
        contract as the report_completion call in _retire. A publish that
        raises costs a snapshot, never a generation.

        Published under this engine's model name (options.model_name), and
        never once shutdown() has begun: shutdown drops the snapshot.
        """
        if self._shutdown:
            return
        try:
            from inference.capacity import BUS

            BUS.publish(self.capacity_fields(), model=self.options.model_name)
        except Exception:  # noqa: BLE001 — see docstring
            pass

    def lean_health(self) -> Optional[dict]:
        """A streamed model's routing lean (core/routing_lean.py), with the
        leans each seat's cells and each pinned head were written at, and the
        one each seat generates at; None for any other model."""
        lean = self.options.lean
        if lean is None:
            return None
        writing = {
            int(s.slot.seq): s.req.lean
            for s in list(self._streams.values())
            if s.phase is not StreamPhase.DONE
        }
        heads = [*self._persona_heads.values(), *self._reasoning_heads.values()]
        return {
            **lean.health(),
            "waiting": sum(1 for r in list(self._waiting) if r.lean != lean.now),
            "seats": [
                {
                    "seat": int(seat.seq),
                    "generating_at": writing.get(int(seat.seq)),
                    "cells": lean.cells.runs(seat.seq, seat.n_tokens),
                }
                for seat in self._seats
            ],
            "heads": [
                {"name": h.name, "cells": lean.cells.runs(h.seq, h.n_tokens)}
                for h in heads
                if h.pinned
            ],
        }

    def health(self) -> dict:
        return {
            **self._shared_fields(),
            "queue_stall_failures": self.h_queue_stall_failures,
            # health() is a FREE dict. Never add this to capacity_fields():
            # an unknown key there raises TypeError inside the bare except
            # at _publish_capacity, silently no-oping every publish.
            "consecutive_pressure": self._consecutive_pressure,
            "prefill_recovery_credit": self._clean_steps_since_pressure,
            "seq_conflicts": self.h_seq_conflicts,
            "latch_heals": self.h_latch_heals,
            "unhealed_decode_failures": self.h_unhealed_decode_failures,
            "clear_refusals": self.h_clear_refusals,
            "memory_profile": "hybrid" if self.profile.restricted else "full",
            "cache_strategy": self.profile.strategy,
            "hybrid_refusals": self.h_hybrid_refusals,
            "hybrid_scrubs": self.h_hybrid_scrubs,
            "head_reads": self.h_head_reads,
            # Turn checkpoints (module doc): the seats with a spare, and the
            # counts (captures = restores + restore failures + drops + armed).
            "checkpoint_spares": sum(
                1 for seat in self._seats if seat.spare_seq is not None
            ),
            "checkpoint_captures": self.h_checkpoint_captures,
            "checkpoint_restores": self.h_checkpoint_restores,
            "checkpoint_restore_failures": self.h_checkpoint_restore_failures,
            "checkpoint_drops": self.h_checkpoint_drops,
            "checkpoint_draft_cuts": self.h_checkpoint_draft_cuts,
            "checkpoint_copy_cuts": self.h_checkpoint_copy_cuts,
            "window_losses": self.h_window_losses,
            "recurrent_state": self.profile.recurrent,
            "swa_window": int(self.profile.swa_window),
            "rollback_ring": int(self.profile.rs_ring),
            "draft_cut_refusals": self.h_draft_cut_refusals,
            "draft_max_streams": self.options.spec_max_streams,
            "draft_scheme": (
                list(self._spec_scheme) if self._spec_scheme is not None else None
            ),
            "draft_stand_downs": self.h_draft_stand_downs,
            "draft_split_steps": self.h_split_steps,
            "speculative": self._spec.stats() if self._spec is not None else None,
        }


def _degenerate_error(reason: str, tokens_generated: int) -> BaseException:
    from inference.repetition import DegenerateGenerationError

    return DegenerateGenerationError(reason, tokens_generated=tokens_generated)
