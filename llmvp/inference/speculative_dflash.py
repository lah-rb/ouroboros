"""DFlash speculative decoding for the batched engine (2026-10-02).

WHY. Muse ships a DFlash drafter (a 2.6B block-diffusion head that reads the
target's hidden states at a few layers and proposes a block of tokens in ONE
non-causal pass). Benched on the two-3090 rig: tensor split decodes 59 tok/s
per stream plain and 92-111 with the drafter (1.56-1.80x), pack quality
unchanged (dev/bench_spec_decode.py, dev/spec_dflash_smoke.py [removed 2026-12-13, last in 758bf24f]). llama.cpp's
own loop lives in common/speculative.cpp, which no binding reaches; everything
it CALLS is bound by ouro_llama's shim (set/get_embeddings_layer_inp,
get_embeddings_nextn, target_layer_ids, the context's other ...), so the loop
is reimplemented here, on the engine's own context.

HOW IT STAYS IN STEP WITH THE TARGET. The drafter keeps a KV cache that must
mirror the target's, row for row: every target position needs the drafter's
encoding of that position's features. Rather than hook every call site, the
drafter ATTACHES to the target LlamaContext instance:

  * decode  -- after every successful target decode (generation steps, prefill
    chunks, head pinning through Llama.eval, vision embedding installs), the
    batch's layer-input features are encoded by the drafter and INJECTED into
    its KV at the same positions and seqs (llama-server's process()).
  * memory_seq_rm / cp / add / div / keep, memory_clear -- mirrored verbatim on
    the drafter's cache, so forks, head splices, purges, window shifts and
    snapshot pins can never drift, including ones added later.

A write the hook cannot see (the mtmd helper decodes straight into the raw
context for non-causal / M-RoPE models) leaves that seq UNCOVERED: draft()
is only offered for a seq whose drafter KV ends exactly where the target's
does (covered()), so such a stream simply decodes plainly.

A mirrored op that leaves the drafter's copy of a seq ending BEFORE the
target's (a tail cut past the positions the drafter still keeps behind its
window (_trim), a forgotten shift, a head re-forked beneath such a cut) is a
seq the drafter LOST: it drops what it still has of it and takes it up again
at the target's next position (_follow, _resume), so the rows the target
decodes from there are injected and the seq is covered again once they are.
Until 2026-12-14 nothing did: the drafter's copy stayed empty, every later
row of the seq was refused (covered_rows asked for position 0), and a seat
that had been cut back past the drafter's window -- since that day the end of
every turn of a session whose family drops earlier reasoning, on the full
profile -- decoded plainly for the rest of its life (muse-glimmer-30b-cuda:
103 tok/s, then 56-58 after the first long thought). Correctness never
depends on the drafter -- the target verifies every drafted token; a bad
draft only costs speed. Any drafter failure disables speculation for the
process (the target engine is never touched by it).

DFLASH2 (2026-11-29, the Qwen3.8-27B drafter of z-lab). A second kind of
drafter carries a SELECTOR: its decode leaves, for each block position, the
top-k candidate tokens and a k x k table of scores for each candidate given
the one chosen before it, and the draft is a WALK of that lattice, not the
argmax of each row's logits (llama.cpp common/speculative.cpp,
common_speculative_impl_draft_dflash2). Its graph also needs every sequence's
block in a draft batch to be the SAME length: it reshapes the batch into
[block, sequences] and aborts the process otherwise (models/dflash2.cpp,
GGML_ASSERT(n_tokens % n_blocks == 0)), which two streams near their budgets
would trip. So for such a drafter every block of a draft batch is as long as
the longest one asked for, and each stream takes the tokens it asked for. It
reads no logits: its draft rows are not outputs, and the lattice is read for
every row all the same (draft(), since 2026-12-21).

PLACEMENT TRAP. The drafter borrows the target's output.weight through
ctx_other; under tensor split that tensor lives in the meta backend's buffer,
so the drafter MUST be loaded with the target's placement (split mode, tensor
split, main gpu) -- a drafter on one plain GPU aborts in graph_reserve.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: Drafter failures tolerated before speculation is switched off for the process.
MAX_FAILURES = 8

#: The drafter context's n_batch / n_ubatch (see create_ctx).
DRAFT_BATCH = 256
#: Full-size SWA cache for the drafter (see create_ctx); False = windowed.
DRAFT_SWA_FULL = False

#: TRIMMING (see _trim). A drafter seq keeps its window and this many
#: positions more before what lies behind them is dropped, so that a trim runs
#: once in so many rows and not after every step; and a margin past the window
#: is kept besides, against an off-by-one in what a window holds.
TRIM_EVERY = 256
TRIM_MARGIN = 32

_MIRRORED = (
    "memory_seq_rm",
    "memory_seq_cp",
    "memory_seq_add",
    "memory_seq_div",
    "memory_seq_keep",
    "memory_clear",
)

#: Position SHIFTS the drafter must not replay. Its K-shift graph aborts the
#: whole process -- GGML_ASSERT(buffer) at ggml-backend.cpp:345, under tensor
#: AND layer split (reproduced outside LLMVP by a probe on 2026-10-14; the
#: LLMVP abort at 07:44 that day came 0.4 s after a windowed seat's
#: memory_seq_add). The
#: target's own shift is fine. The drafter FORGETS the seq instead: dropping
#: only the shifted span leaves a gap llama.cpp refuses ("Y = X + 1"), while an
#: empty seq takes any next position. Nothing is lost that a drafter reads --
#: every drafter layer is sliding-window (2,048) -- and the stream decodes
#: plainly (covered() is False) until fresh rows land at its new position.
_FORGET_ON = ("memory_seq_add", "memory_seq_div")


def covered_rows(rows: Sequence[Tuple[int, List[int]]], pos_max: Any) -> List[int]:
    """Indices of the batch rows the drafter can inject: each row must extend
    its seq(s) by exactly one position -- the first row of a seq right after
    where the drafter's copy of it ends (``pos_max(seq) + 1``: its KV's end,
    or for a seq it lost the position before the target's next,
    DFlashDrafter._end), each later row right after the previous one. A row of an UNCOVERED seq (a write the hook never saw) is
    skipped, and so is every later row of that seq in the batch."""
    keep: List[int] = []
    expect: Dict[int, int] = {}
    broken: set = set()
    for i, (pos, seqs) in enumerate(rows):
        ok = True
        for sq in seqs:
            if sq in broken:
                ok = False
                continue
            want = expect.get(sq)
            if want is None:
                want = int(pos_max(sq)) + 1
            if pos != want:
                ok = False
        if ok:
            keep.append(i)
            for sq in seqs:
                expect[sq] = pos + 1
        else:
            broken.update(seqs)
    return keep


def drafter_attends_causally(meta_value: Optional[str]) -> bool:
    """A drafter's block attention, from its ``dflash.attention.causal``
    metadata: causal only when the file says "true". DFlash proper attends
    across its block (non-causal), and files from before the key say nothing;
    some conversions are trained causal and say so (Qwen 4's, 2026-12-06).
    llama.cpp's own loop reads the key the same way (common/speculative.cpp)."""
    return str(meta_value or "").strip().lower() == "true"


def selector_in_metadata(meta: Any) -> int:
    """The selector size a drafter's FILE states, 0 when it states none.
    llama.cpp writes the key under the file's architecture
    (``<arch>.selector_top_k``, llama-arch.cpp), so it is found by its ending.
    For a bundle that cannot be asked (see DFlashDrafter.__init__), and for
    the memory governor, which charges a selector drafter's gather under
    tensor split (core/resident_models.meta_gather)."""
    best = 0
    for key, value in dict(meta or {}).items():
        if str(key).endswith(".selector_top_k"):
            try:
                best = max(best, int(value))
            except (TypeError, ValueError):
                continue
    return best


def drafter_n_max(n_max: int, meta: Any) -> Tuple[int, int]:
    """(the drafts a stream may take in one block, the block) for a drafter
    whose file's metadata is ``meta``, asked for ``n_max``
    (model.speculative_n_max). The block is the file's ``dflash.block_size``,
    16 when it states none (the first DFlash files). DFlash denoises
    [id_last, mask * (block-1)] in place: at most block-1. The drafter
    (DFlashDrafter) and the memory governor's draft sizes
    (core/resident_models.meta_gather) both read it here."""
    block = 16
    value = dict(meta or {}).get("dflash.block_size")
    if value is not None:
        try:
            block = int(value)
        except ValueError:
            pass
    return max(1, min(int(n_max), block - 1)), block


def walk_lattice(rows: Any, first: int, k: int, top_k: int) -> List[int]:
    """The draft a DFlash2 selector wrote for one block: ``k`` tokens.

    ``rows`` is the drafter's nextn output, one row a batch row; the block's
    mask rows are ``first .. first + k - 1`` (its anchor is the row before).
    A row holds the position's ``top_k`` candidate tokens, then ``top_k`` rows
    of ``top_k`` scores: the score of each candidate, given which candidate
    was taken at the position before. The first position follows the anchor,
    a token and no candidate set, so its table is the same for every
    predecessor and the walk starts at 0. Greedy: the best score each step
    (llama.cpp's common_speculative_impl_draft_dflash2 with nothing sampled).
    """
    toks: List[int] = []
    pred = 0
    for j in range(int(k)):
        row = rows[int(first) + j]
        scores = row[top_k + pred * top_k : top_k + (pred + 1) * top_k]
        pred = int(scores.argmax())
        toks.append(int(row[pred]))
    return toks


class DFlashDrafter:
    """The drafter model + its context, attached to one target context."""

    #: Where the target's next row on a seq lands when that seq's KV ends at a
    #: position: ``next_row(seq, end)``. The batched engine sets it
    #: (BatchedEngine.next_row): the row after ``end``, or, where ``end`` is
    #: the position an M-RoPE image's cells sit at, the image's end
    #: (MediaGap, 2026-12-21). None (no engine yet: the heads' evals): the row
    #: after ``end``.
    next_row: Optional[Callable[[int, int], int]] = None

    def __init__(
        self,
        primary: Any,
        draft_path: str,
        *,
        n_max: int,
        cache_type: str,
        kv_overrides: Optional[Dict[str, Any]] = None,
    ):
        self.primary = primary
        self.draft_path = str(draft_path)
        self.enabled = True
        self.disabled_reason = ""
        # model.speculative_draft_cache_type, one of the schema's types
        self.cache_type = cache_type

        # SAME placement as the target (see the module docstring's trap).
        t0 = time.perf_counter()
        from inference.llama_compat import ouro_module

        placement = {
            k: v
            for k, v in primary.model_options.items()
            if k in ("n_gpu_layers", "split_mode", "main_gpu", "tensor_split")
        }
        # model.speculative_draft_kv_overrides (core/config.py)
        self.model = ouro_module().Model(
            self.draft_path,
            placement,
            kv_overrides=dict(kv_overrides) if kv_overrides else None,
        )
        if kv_overrides:
            logger.info("🔧 DFlash drafter metadata overrides: %s", dict(kv_overrides))
        ids = self.model.target_layer_ids()
        if not ids:
            raise RuntimeError(f"{draft_path}: not a DFlash drafter (no target layers)")
        self.layers: List[int] = [int(i) for i in ids]
        self.n_embd_tgt = int(primary._model.int("n_embd"))
        self.n_embd_dec = int(self.model.int("n_embd"))
        self.n_embd_enc = len(self.layers) * self.n_embd_tgt
        self.mask = int(self.model.special("mask"))
        self.n_vocab = int(self.model.n_vocab)
        meta_all = self.model.metadata()
        # Block attention as the file says (drafter_attends_causally).
        causal_meta = meta_all.get("dflash.attention.causal")
        # DFlash2: the selector's candidates a position (0 = the first kind).
        # Asked of the tree. A bundle that
        # cannot answer (its tree or its shim predates DFlash2) must not
        # run a selector drafter as the first kind: it would draft each
        # row's argmax of the WRONG head and only lower acceptance
        # silently. The file says which kind it is (<arch>.selector_top_k).
        try:
            self.selector_top_k = max(0, int(self.model.int("dflash_selector_top_k")))
        except Exception:  # noqa: BLE001 -- UnsupportedOption: read the file
            self.selector_top_k = 0
            if selector_in_metadata(meta_all) > 0:
                raise RuntimeError(
                    f"{draft_path}: a DFlash2 (selector) drafter, and this "
                    "ouro_llama bundle cannot read its selector (the tree or "
                    "the shim predates DFlash2); rebuild the bundle "
                    "(llmvp.py --build-bundle) or name a newer one"
                )
        # the sliding window (0 = no sliding-window layers: nothing trimmed)
        self.n_swa = max(0, int(self.model.int("n_swa")))
        self.n_max, block = drafter_n_max(n_max, meta_all)
        self.causal = drafter_attends_causally(causal_meta)

        self.ctx: Any = None
        self.target: Any = None
        self._originals: Dict[str, Any] = {}
        self._feat: Optional[np.ndarray] = None
        # stats (health)
        self.h_drafted = 0
        self.h_accepted = 0
        self.h_steps = 0
        self.h_uncovered = 0
        self.h_injected_rows = 0
        self.h_bridged_rows = 0
        self.h_skipped_rows = 0
        self.h_failures = 0
        self.h_forgotten = 0  # seqs the drafter dropped instead of shifting
        self.h_trimmed = 0  # positions dropped from behind a seq's window
        # seq -> the target's next position, for a seq the drafter lost
        # (_follow): its first injected row starts the drafter's copy there.
        self._resume: Dict[int, int] = {}
        self.h_lost = 0  # seqs lost: a mirrored op left the copy behind
        self.h_resumed = 0  # of them, taken up again by an injected row
        # seqs restarted on the engine's word: a head swapped under a body
        # (restart; 2026-12-15)
        self.h_restarted = 0
        # Per stream KIND (the request's persona: "default", "vision", ...):
        # [drafted, accepted, verify steps, accepted-length histogram 0..n_max].
        # The pooled rate cannot say whether a vision answer drafts as well
        # as prose (2026-10-03, vision work entering the pipeline).
        self.h_by_kind: Dict[str, list] = {}
        # Per BLOCK drafted (a scheme drafts different lengths at different
        # loads): {drafted: [verify steps, accepted, accepted-length
        # histogram 0..drafted]}. onboarding/draft_scheme.py reads it.
        self.h_by_block: Dict[int, list] = {}
        self.create_ctx(primary._ctx)
        logger.info(
            "🚀 DFlash drafter loaded in %.1fs: %s (target layers %s, n_max %d, "
            "block %d, %s block attention, KV %s, %s)",
            time.perf_counter() - t0,
            self.draft_path,
            self.layers,
            self.n_max,
            block,
            "causal" if self.causal else "non-causal",
            self.cache_type,
            (
                f"selector top-{self.selector_top_k}: drafts walk its lattice"
                if self.selector_top_k
                else "no selector: drafts are each row's argmax"
            ),
        )

    @property
    def walks_lattice(self) -> bool:
        """A selector drafter (DFlash2) drafts by walking the lattice its
        selector leaves in the nextn slot and reads no logits; the first kind
        takes each row's argmax. create_ctx (the slot's mode) and draft()
        (each row's output flag) both decide from this: rows that are not
        outputs with the slot masked would bring none of the lattice over."""
        return self.selector_top_k > 0

    # ── context lifecycle ─────────────────────────────────────────

    def create_ctx(self, target_ctx: Any) -> None:
        """Build the drafter context linked to ``target_ctx`` (from the target's
        options) and attach."""
        from inference.llama_compat import ouro_module

        ol = ouro_module()
        co = dict(self.primary.context_options)
        co["n_rs_seq"] = 0
        co["type_k"] = co["type_v"] = self.cache_type
        co["embeddings"] = False
        co["n_batch"] = min(int(co["n_batch"]), DRAFT_BATCH)
        co["n_ubatch"] = min(int(co["n_ubatch"]), DRAFT_BATCH)
        # the target's number is of the target's batches: here every row may be one
        co["n_outputs_max"] = 0
        co["swa_full"] = DRAFT_SWA_FULL
        self.ctx = ol.Context(self.model, co, other=target_ctx)
        # The nextn slot is UNMASKED for a drafter that walks a lattice, whose
        # draft rows are not outputs (draft()), and masked, as it always was,
        # for the first kind.
        self.ctx.set_embeddings_nextn(True, not self.walks_lattice)
        self.ctx.set_causal_attn(self.causal)
        for lid in self.layers:
            target_ctx.set_embeddings_layer_inp(lid, True)
        self.n_batch = int(co["n_batch"])
        self.n_ubatch = int(co["n_ubatch"])
        self.n_seq_max = int(co["n_seq_max"])
        # The most rows one draft batch has held on this context. Under tensor
        # split a selector drafter's scratch grows with them and lives as long
        # as the context (the meta backend's gather, a CUDA pool): the memory
        # governor holds the rest free until they reach its largest batch
        # (core/resident_models.meta_gather, LlamaCppBackend.drafter_rows).
        self.rows_drafted = 0
        self._b_inject = ol.Batch(self.n_batch, self.n_embd_enc, self.n_seq_max)
        self._b_draft = ol.Batch(self.n_batch, 0, self.n_seq_max)
        self._attach(target_ctx)

    def release_ctx(self) -> None:
        """Detach from the target and free the drafter context. MUST run before
        the target context is closed: the drafter holds a pointer to it."""
        self._detach()
        for obj in (getattr(self, "_b_inject", None), getattr(self, "_b_draft", None)):
            try:
                if obj is not None:
                    obj.close()
            except Exception:  # noqa: BLE001
                pass
        self._b_inject = self._b_draft = None
        if self.ctx is not None:
            try:
                self.ctx.close()
            except Exception:  # noqa: BLE001
                logger.exception("DFlash drafter context close failed")
        self.ctx = None

    def close(self) -> None:
        self.release_ctx()
        try:
            self.model.close()
        except Exception:  # noqa: BLE001
            pass

    def disable(self, why: str) -> None:
        if self.enabled:
            self.enabled = False
            self.disabled_reason = why
            logger.error("🚫 DFlash speculation DISABLED for this process: %s", why)

    def _fail(self, what: str) -> None:
        self.h_failures += 1
        logger.warning("DFlash drafter failure #%d: %s", self.h_failures, what)
        if self.h_failures >= MAX_FAILURES:
            self.disable(f"{self.h_failures} drafter failures (last: {what})")

    # ── the attachment (decode hook + KV mirror) ──────────────────

    def _attach(self, tctx: Any) -> None:
        self._detach()
        self.target = tctx
        drafter = self
        orig_decode = tctx.decode

        def decode(batch: Any, _orig=orig_decode) -> int:
            ret = _orig(batch)
            if ret == 0 and drafter.enabled:
                try:
                    drafter.process(batch)
                except Exception as exc:  # noqa: BLE001 -- never the target's problem
                    drafter._fail(f"process: {exc}")
            return ret

        self._originals["decode"] = orig_decode
        tctx.decode = decode
        for name in _MIRRORED:
            orig = getattr(tctx, name)

            def mirrored(*args: Any, _orig=orig, _name=name) -> Any:
                result = _orig(*args)
                drafter._mirror(_name, args)
                return result

            self._originals[name] = orig
            setattr(tctx, name, mirrored)
        tctx._dflash = self

    def _detach(self) -> None:
        t = self.target
        if t is not None:
            for name in ("decode", *_MIRRORED):
                if name in self._originals:
                    try:
                        delattr(t, name)  # drop the instance shadow
                    except AttributeError:
                        pass
            try:
                del t._dflash
            except AttributeError:
                pass
        self._originals = {}
        self.target = None

    def _mirror(self, name: str, args: Sequence[Any]) -> None:
        if self.ctx is None:
            return
        try:
            if name in _FORGET_ON:
                seq = int(args[0])
                self.ctx.memory_seq_rm(seq, 0, -1)
                self.h_forgotten += 1
                logger.info(
                    "DFlash: seq %d shifted on the target (%s) -- the drafter "
                    "forgets it rather than shift [%d such]",
                    seq,
                    name,
                    self.h_forgotten,
                )
            else:
                getattr(self.ctx, name)(*args)
            self._follow(name, args)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"mirror {name}{tuple(args)}: {exc}")

    def _follow(self, name: str, args: Sequence[Any]) -> None:
        """After a mirrored op: compare where the drafter's copy of the seq it
        touched ends with the position before the target's next row
        (_next_row: the target's KV end, or the end of an M-RoPE image the
        engine recorded there). Equal (or both empty): the seq is the drafter's
        as before. Anything else -- short, or past it with no recorded image
        to explain the rows -- the drafter LOST the seq (module doc), so it
        drops what it still has of it (a later row could not extend it:
        llama.cpp takes a row of a seq it holds only at the position right
        after its end) and takes it up again at the target's next row
        (_resume). It drafts there once the target's rows from that position
        on are injected (covered()), from a window that fills as they are:
        only acceptance can suffer, since the target verifies every draft."""
        if name == "memory_clear":
            self._resume.clear()
            return
        seq = int(args[1] if name == "memory_seq_cp" else args[0])
        if name == "memory_seq_keep" or seq < 0:
            self._resume.clear()  # every other seq's copy went with the target's
            if seq < 0:
                return
        have = self._pos_max(seq)
        target = int(self.target.memory_seq_pos_max(seq))
        # The target's next row: the one after its KV's end, or, where the KV
        # ends at the cells of an M-RoPE image the engine recorded (MediaGap),
        # the image's end, which bridge() gave the drafter a row a position up
        # to. The drafter's copy is the seq's when it ends right before it.
        after = self._next_row(seq, target)
        if have == after - 1:
            self._resume.pop(seq, None)
            return
        if have >= 0:
            self.ctx.memory_seq_rm(seq, 0, -1)
        if target < 0:  # the target holds nothing of it either
            self._resume.pop(seq, None)
            return
        if self._resume.get(seq) == after:
            return  # lost already, at the same place (a purge to where it was cut)
        self._resume[seq] = after
        self.h_lost += 1
        if self.h_lost <= 5 or self.h_lost % 1000 == 0:
            logger.info(
                "DFlash: seq %d lost (the drafter's copy ended at %d, the "
                "target's at %d, after %s) -- covered again from position %d "
                "as the target decodes it [%d such]",
                seq,
                have,
                target,
                name,
                after,
                self.h_lost,
            )

    def _next_row(self, seq: int, end: int) -> int:
        """Where the target's next row on ``seq`` lands, its KV ending at
        ``end`` (next_row; the row after ``end`` without an engine)."""
        if self.next_row is None or end < 0:
            return int(end) + 1
        return int(self.next_row(int(seq), int(end)))

    def restart(self, seq: int) -> None:
        """Drop the drafter's copy of ``seq`` and take the seq up again at the
        target's next position, as after a cut the drafter cannot follow
        (_follow). The engine asks for it when it has put another head under
        a seat's body (BatchedEngine._splice_stale_body, 2026-12-15): the
        mirror followed the copies, but the rows it holds were encoded from
        the target's features under the old head. The seq is covered again
        once the target's rows from its next position on are injected; until
        then the stream decodes plainly (only acceptance can suffer, since
        the target verifies every draft)."""
        if not self.enabled or self.ctx is None:
            return
        seq = int(seq)
        if self._pos_max(seq) >= 0:
            self.ctx.memory_seq_rm(seq, 0, -1)
        target = int(self.target.memory_seq_pos_max(seq))
        if target < 0:
            self._resume.pop(seq, None)
            return
        after = self._next_row(seq, target)
        self._resume[seq] = after
        self.h_restarted += 1
        logger.info(
            "DFlash: seq %d restarted (its head was swapped under its body) -- "
            "covered again from position %d as the target decodes it [%d such]",
            seq,
            after,
            self.h_restarted,
        )

    def _end(self, seq: int) -> int:
        """Where the drafter's copy of ``seq`` ends, for the next row it takes:
        its KV's last position, or for a seq it lost the position before the
        target's next (_follow)."""
        have = self._pos_max(seq)
        if have < 0 and seq in self._resume:
            return int(self._resume[seq]) - 1
        return have

    # ── process(): features -> encode -> inject ───────────────────

    def _pos_max(self, seq: int) -> int:
        return int(self.ctx.memory_seq_pos_max(int(seq)))

    def _pos_min(self, seq: int) -> int:
        return int(self.ctx.memory_seq_pos_min(int(seq)))

    def _trim(self, seqs: Sequence[int]) -> None:
        """Drop what each of ``seqs`` holds behind its window.

        The windowed cache (create_ctx) has a window's cells for each seq and
        one batch more: 35,072 for 17 seqs of 2,048 (Kippa, 2026-12-02). That
        sizing counts on llama.cpp reusing a cell once it falls behind its
        seq's window, and it reuses only a cell that ONE seq holds. The
        static head is written in full (29,094 positions, nothing pressed for
        room while it was) and every seat forks it, so all of it stayed, held
        by the head and a seat at once, for as long as any seat was in use:
        6,000 cells were left for every stream's own rows. Three streams with
        a window of their own filled them, and the drafter's decodes failed
        (rc=1) -- each failure leaves the streams in that batch to decode
        plainly, and MAX_FAILURES of them switch speculation off.

        No drafter layer attends behind its window, so nothing it reads is
        lost; a drafter with a layer that did would only draft worse (the
        target verifies every draft)."""
        keep = int(self.n_swa)
        if keep <= 0 or self.ctx is None:
            return
        keep += TRIM_MARGIN
        for seq in dict.fromkeys(int(s) for s in seqs):
            end = self._pos_max(seq)
            start = self._pos_min(seq)
            if start < 0 or end - start + 1 <= keep + TRIM_EVERY:
                continue
            cut = end + 1 - keep
            self.ctx.memory_seq_rm(seq, 0, cut)
            first = not self.h_trimmed
            self.h_trimmed += cut - start
            if first:
                logger.info(
                    "DFlash: the drafter keeps %d positions of a seq, its window "
                    "and %d more; seq %d had %d",
                    keep,
                    TRIM_MARGIN,
                    seq,
                    end - start + 1,
                )

    def covered(self, seq: int, n_past: int) -> bool:
        """Does the drafter's KV for ``seq`` end exactly where the target's does
        (position n_past - 1)? Only then is a draft at n_past sound."""
        if not self.enabled or self.ctx is None:
            return False
        have = self._pos_max(seq)
        ok = have == int(n_past) - 1
        if not ok:
            self.h_uncovered += 1
            if self.h_uncovered <= 5 or self.h_uncovered % 1000 == 0:
                logger.warning(
                    "DFlash: seq %d not covered (drafter KV ends at %d, target at "
                    "%d) — this stream decodes plainly [%d such]",
                    seq,
                    have,
                    int(n_past) - 1,
                    self.h_uncovered,
                )
        return ok

    def process(self, batch: Any) -> None:
        """Inject the features of the target batch just decoded (the rows the
        drafter covers; the rest are counted and skipped)."""
        pos_arr, nseq_arr, seq_arr = batch.rows()
        n = len(pos_arr)
        if n <= 0:
            return
        row_seqs = [
            [int(seq_arr[i][k]) for k in range(int(nseq_arr[i]))] for i in range(n)
        ]
        keep = covered_rows(
            [(int(pos_arr[i]), row_seqs[i]) for i in range(n)], self._end
        )
        if len(keep) != n:
            self.h_skipped_rows += n - len(keep)
            if self.h_skipped_rows == n - len(keep) or self.h_skipped_rows % 10000 < n:
                logger.warning(
                    "DFlash: %d of %d target rows not injected (seq not covered) "
                    "[%d total]",
                    n - len(keep),
                    n,
                    self.h_skipped_rows,
                )
        if not keep:
            return
        if self._feat is None or self._feat.shape[0] < n:
            self._feat = np.empty(
                (max(n, self.n_batch), self.n_embd_enc), dtype=np.float32
            )
        feat = self._feat
        for k, lid in enumerate(self.layers):
            ptr = self.target.get_embeddings_layer_inp(lid)
            if not ptr:
                raise RuntimeError(f"target layer {lid} input was not extracted")
            src = np.ctypeslib.as_array(ptr, shape=(n, self.n_embd_tgt))
            feat[:n, k * self.n_embd_tgt : (k + 1) * self.n_embd_tgt] = src
        rows = feat[keep] if len(keep) != n else feat[:n]
        rows = np.ascontiguousarray(rows)
        self._inject(rows, [int(pos_arr[i]) for i in keep], [row_seqs[i] for i in keep])

    def bridge(self, seq: int, start: int, end: int) -> None:
        """Keep ``seq`` covered across positions [start, end) that the target
        wrote where the decode hook cannot see: mtmd's atomic image decode
        (mtmd_helper_decode_image_chunk, the path for M-RoPE and non-causal
        models, Qwen 3.8 among them). Without this the drafter's KV stopped at
        the image and every later row of the seq was refused, so a stream with
        an image anywhere before it (a head image, an image in the question)
        decoded plainly. The drafter gets one row per position the image took,
        with no features (zeros in their place): it drafts the text that
        follows from the text around the image. The target verifies every
        draft, so this can only cost acceptance, never correctness. Only a seq
        covered up to ``start`` is bridged."""
        if not self.enabled or self.ctx is None or end <= start:
            return
        if self._end(seq) != int(start) - 1:
            return
        rows = np.zeros((int(end) - int(start), self.n_embd_enc), dtype=np.float32)
        try:
            self._inject(
                rows, list(range(int(start), int(end))), [[int(seq)]] * len(rows)
            )
            self.h_bridged_rows += len(rows)
        except Exception as exc:  # noqa: BLE001 -- never the target's problem
            self._fail(f"bridge: {exc}")

    def _inject(
        self, rows: Any, positions: Sequence[int], seqs: Sequence[Sequence[int]]
    ) -> None:
        """Write target-feature ``rows`` (n_embd_enc wide) into the drafter's KV
        at ``positions`` / ``seqs``, n_ubatch at a time, as they are (the fused
        injection: the drafter's own graph encodes them). For process() and
        bridge() alike."""
        inj = self._b_inject
        for off in range(0, len(rows), self.n_ubatch):
            chunk = rows[off : off + self.n_ubatch]
            m = chunk.shape[0]
            inj.reset()
            j = 0
            while j < m:  # runs of rows sharing one sequence set
                row_seqs = seqs[off + j]
                e = j + 1
                while e < m and seqs[off + e] == row_seqs:
                    e += 1
                inj.add_embeddings(
                    chunk[j:e],
                    [int(positions[off + q]) for q in range(j, e)],
                    row_seqs,
                    [False] * (e - j),
                )
                j = e
            rc = self.ctx.decode(inj)
            if rc != 0:
                raise RuntimeError(f"inject decode rc={rc} ({m} rows)")
            self.h_injected_rows += m
            for seq in {s for ss in seqs[off : off + m] for s in ss}:
                if self._resume.pop(seq, None) is not None:
                    self.h_resumed += 1
            # After every chunk (as the fork's loop did): without it a pinned
            # head fills the drafter's windowed cache (_trim), its decodes
            # fail, and speculation switches itself off. Missing on this
            # binding from 2026-12-09 (ouro_llama became the default) to
            # 2026-12-11.
            self._trim([s for ss in seqs[off : off + m] for s in ss])

    # ── draft() ───────────────────────────────────────────────────

    def draft(self, items: Sequence[Tuple[int, int, int, int]]) -> Dict[int, List[int]]:
        """Draft for every (seq, n_past, last_token, k): one pass over
        [last_token, mask * k] per seq (non-causal unless the drafter's file
        says it attends causally). Returns {seq: [k tokens]}; the drafter's
        mask block is removed again (the verify batch injects the real rows)."""
        if not items or not self.enabled or self.ctx is None:
            return {}
        b = self._b_draft
        b.reset()
        spans: List[Tuple[int, int, int]] = []  # (seq, first mask row, k)
        # A selector drafter needs equal blocks (module docstring): every
        # block is the longest asked for, and a stream takes its first k.
        top_k = self.selector_top_k
        lattice = self.walks_lattice
        block = max((int(k) for _, _, _, k in items), default=0) if lattice else 0
        # The first kind reads each mask row's logits, and EVERY row is an
        # output, the anchor included: llama.cpp drops non-output rows before
        # the last layer, which a CAUSAL model never notices -- but this
        # drafter attends across its block non-causally, so dropping the
        # anchor shifted every mask's prediction one position behind (drafts
        # read [t1, t1, t2] instead of [t1, t2, t3]: 20% acceptance instead of
        # 54%, live 2026-10-02). llama.cpp's own loop adds them all with
        # logits on. (On the trees served since, the DFlash graph drops no
        # row, but llama_context::decode copies the logits of the graph's
        # FIRST n_outputs rows: the anchor left out puts each mask one row
        # behind all the same.)
        #
        # A drafter that walks a lattice reads no logits, so its rows are NOT
        # outputs and llama.cpp copies none of them to the host: rows x
        # n_vocab floats a draft that the walk never read, until 2026-12-21
        # (4.97 MB for Qwen3.8-27B's 248,320 at one stream, block 4). The
        # lattice still arrives whole: the graph computes it for every row,
        # output or not (build_dflash2_selector asserts the logits are
        # n_tokens wide), and the slot, unmasked (create_ctx), is copied for
        # every row and put back in batch order (llama_context::decode,
        # output_reorder). Read in the three trees that serve one:
        # fork-b11372, the Mac's b12625 and upstream-b13358. llama.cpp's own
        # loop does the same (common/speculative.cpp: nextn_masked false, the
        # block's rows added with output false).
        row_logits = not lattice
        asked: Dict[int, int] = {}
        for seq, n_past, last, k in items:
            asked[int(seq)] = int(k)
            if lattice:
                k = block
            if b.n_tokens() + 1 + k > self.n_batch:
                break
            b.add_token(int(last), int(n_past), [int(seq)], row_logits)
            first = int(b.n_tokens())
            for j in range(k):
                b.add_token(self.mask, int(n_past) + 1 + j, [int(seq)], row_logits)
            spans.append((int(seq), first, int(k)))
        try:
            rc = self.ctx.decode(b)
        except Exception:  # noqa: BLE001 -- a failed draft is a plain step
            rc = -1
        out: Dict[int, List[int]] = {}
        try:
            if rc != 0:
                self._fail(f"draft decode rc={rc}")
                return {}
            self.rows_drafted = max(self.rows_drafted, int(b.n_tokens()))
            if lattice:
                ptr = self.ctx.get_embeddings_nextn()
                if not ptr:
                    self._fail("the selector left no lattice")
                    return {}
                n_rows = int(b.n_tokens())
                rows = np.ctypeslib.as_array(ptr, shape=(n_rows, self.n_embd_dec))
                for seq, first, k in spans:
                    out[seq] = walk_lattice(rows, first, k, top_k)[: asked[seq]]
                return out
            for seq, first, k in spans:
                toks = []
                for j in range(k):
                    ptr = self.ctx.get_logits_ith(first + j)
                    row = np.ctypeslib.as_array(ptr, shape=(self.n_vocab,))
                    toks.append(int(row.argmax()))
                out[seq] = toks
            return out
        finally:
            for seq, first, k in spans:
                n_past = int(b.pos(first)) - 1
                self.ctx.memory_seq_rm(seq, n_past, -1)

    def record(self, drafted: int, accepted: int, kind: str = "default") -> None:
        self.h_drafted += int(drafted)
        self.h_accepted += int(accepted)
        self.h_steps += 1
        by = self.h_by_kind.get(kind)
        if by is None:
            by = self.h_by_kind[kind] = [0, 0, 0, [0] * (int(self.n_max) + 1)]
        by[0] += int(drafted)
        by[1] += int(accepted)
        by[2] += 1
        if 0 <= int(accepted) < len(by[3]):
            by[3][int(accepted)] += 1
        blocks = getattr(self, "h_by_block", None)
        if blocks is not None:
            got = blocks.get(int(drafted))
            if got is None:
                got = blocks[int(drafted)] = [0, 0, [0] * (int(drafted) + 1)]
            got[0] += 1
            got[1] += int(accepted)
            if 0 <= int(accepted) <= int(drafted):
                got[2][int(accepted)] += 1
        if self.h_steps % 100 == 0:
            logger.info("🚀 DFlash: %s", self.stats())

    def stats(self) -> dict:
        return {
            "enabled": self.enabled,
            "disabled_reason": self.disabled_reason or None,
            "n_max": self.n_max,
            "selector_top_k": int(getattr(self, "selector_top_k", 0)),
            "drafted": self.h_drafted,
            "accepted": self.h_accepted,
            "accept_rate": (
                round(self.h_accepted / self.h_drafted, 4) if self.h_drafted else None
            ),
            "verify_steps": self.h_steps,
            "uncovered_skips": self.h_uncovered,
            "injected_rows": self.h_injected_rows,
            "bridged_rows": getattr(self, "h_bridged_rows", 0),
            "skipped_rows": self.h_skipped_rows,
            "failures": self.h_failures,
            "forgotten_seqs": self.h_forgotten,
            "trimmed_positions": getattr(self, "h_trimmed", 0),
            "lost_seqs": getattr(self, "h_lost", 0),
            "resumed_seqs": getattr(self, "h_resumed", 0),
            "restarted_seqs": getattr(self, "h_restarted", 0),
            "by_kind": {
                kind: {
                    "drafted": d,
                    "accepted": a,
                    "accept_rate": round(a / d, 4) if d else None,
                    "verify_steps": n,
                    # tokens a verify step yields: the accepted drafts plus
                    # the bonus token -- the speed-up before batching costs
                    "tokens_per_step": round((a + n) / n, 3) if n else None,
                    # verify steps that accepted 0, 1, ..., n_max drafts
                    "accepted_hist": list(hist),
                }
                for kind, (d, a, n, hist) in sorted(self.h_by_kind.items())
            },
            "by_block": {
                str(k): {
                    "verify_steps": n,
                    "accepted": a,
                    "accept_rate": round(a / (n * k), 4) if n and k else None,
                    "tokens_per_step": round((a + n) / n, 3) if n else None,
                    # verify steps that accepted 0, 1, ..., k of the k drafts
                    "accepted_hist": list(hist),
                }
                for k, (n, a, hist) in sorted(getattr(self, "h_by_block", {}).items())
            },
        }
