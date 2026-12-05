"""Short-window GRAFT PINS for reasoning heads (2026-12-04).

The operator (2026-12-04): "this is an economy play that should be supported
where available".

A reasoning head for a non-default effort point differs from the default head
only around its level line. Pinning it needs no full prefill. Instead:
  1. copy the default head's KV for the prefix [0, p0), where p0 is the first
     token at which the heads differ;
  2. compute the changed tokens plus a short WINDOW after them,
     [p0, min(L, p1 + W)), p1 being one past the last changed token;
  3. copy the default head's KV for every later position [p1 + W, L).

Measured (dev/effort_line/graft_probe/RESULTS.md; window_probe.py's
Engine.build_window is the same op sequence on the binding):
  * near-exact: trajectory KL against the full head 0.0075 on gpt-oss-20b (the
    level token plus 1 more) and 0.0015 on gemma-4-12b (4 tokens); quality
    judged level with the full head (+0.11 +- 0.26, n = 20; +0.07 +- 0.11,
    n = 10);
  * the ONE-TOKEN graft (no window) FAILS: KL 0.15-0.28, and it reasons like
    its source head. The level acts through the tokens just after it, so the
    window is at least 1; the default 16 is margin over the measured 2-4;
  * a few ms instead of a head prefill, and under kv_unified the copied cells
    stay SHARED with the default head, so each pinned level costs only its
    recomputed span.

Where the level sits at the END of the head (muse-glimmer, tekken, hunyuan3)
the window reaches the end, so the "graft" is an exact recompute of the tail
that shares the prefix: still correct, still a memory saving.

Conditions (the backend checks them at boot and falls back to the full build
otherwise, see LlamaCppBackend._reasoning_graft_refusal):
  * an attention-only model: a recurrent state cannot be assembled from pieces
    (dev/effort_line/HYBRID_CHECK.md);
  * one unified KV cell pool: across split streams llama.cpp's seq_cp ABORTS
    the process on a partial range (GGML_ASSERT "seq_cp() is only supported
    for full KV buffers", llama-kv-cache.cpp), and no exception reaches us;
  * full-size SWA caches (no windowed cache, no per-sequence window streams);
  * equal head lengths, so the positions after the window align (checked per
    head, by plan_graft).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence, Union

import numpy as np

from inference.llama_compat import soft_reset

#: Tokens recomputed after the last changed one (the measured need is 2-4).
DEFAULT_WINDOW = 16


@dataclass(frozen=True)
class GraftPlan:
    """Where a target head differs from its source head, and what a graft
    recomputes.

    p0: the first position at which the heads differ (L when identical);
    p1: one past the last differing position;
    q:  the end of the recomputed span, min(L, p1 + window);
    length: both heads' token count, L.
    """

    p0: int
    p1: int
    q: int
    length: int

    @property
    def recomputed(self) -> int:
        """Tokens evaluated: [p0, q)."""
        return self.q - self.p0

    @property
    def shared(self) -> int:
        """Cells the grafted head shares with its source under kv_unified:
        [0, p0) and [q, L)."""
        return self.length - self.recomputed


def plan_graft(
    source_tokens: Sequence[int], target_tokens: Sequence[int], window: int
) -> Union[GraftPlan, str]:
    """The plan for building ``target_tokens`` from a pinned ``source_tokens``
    head, or the reason (a string) the target needs a full build instead."""
    if window < 1:
        # the one-token graft failed on both families measured: never plan one
        raise ValueError(f"graft window must be >= 1, got {window}")
    n = len(source_tokens)
    if len(target_tokens) != n:
        return f"head length {len(target_tokens)} != default {n}"
    if n == 0:
        return "empty default head"
    diff = [i for i in range(n) if int(target_tokens[i]) != int(source_tokens[i])]
    if not diff:
        return GraftPlan(p0=n, p1=n, q=n, length=n)
    p0, p1 = diff[0], diff[-1] + 1
    return GraftPlan(p0=p0, p1=p1, q=min(n, p1 + window), length=n)


def build_grafted_head(
    llama: Any,
    ctx: Any,
    src_seq: int,
    tokens: Sequence[int],
    plan: GraftPlan,
    work_seq: int = 0,
) -> None:
    """Assemble ``tokens`` on ``work_seq`` as a graft from the head pinned on
    ``src_seq``.

    ``llama.eval`` decodes into seq 0 after the ledger's ``n_tokens`` and
    trims nothing (both bindings), so ``work_seq`` must be 0. The ledger ends
    exactly as a full ``eval(tokens)`` from an empty seq leaves it:
    ``n_tokens == L`` and ``input_ids[:L] == tokens``. The caller copies
    ``work_seq`` onto the head's band seq."""
    if work_seq != 0:
        raise ValueError("Llama.eval decodes into seq 0: build the graft there")
    toks = [int(t) for t in tokens]
    p0, q, n = plan.p0, plan.q, plan.length
    if len(toks) != n:
        raise ValueError(f"plan is for {n} tokens, got {len(toks)}")
    ctx.memory_seq_rm(work_seq, 0, -1)
    soft_reset(llama)
    if p0 > 0:
        ctx.memory_seq_cp(src_seq, work_seq, 0, p0)
        llama.input_ids[:p0] = np.array(toks[:p0], dtype=np.intc)
        llama.n_tokens = p0
    if q > p0:
        llama.eval(toks[p0:q])
    if q < n:
        ctx.memory_seq_cp(src_seq, work_seq, q, n)
    llama.input_ids[:n] = np.array(toks, dtype=np.intc)
    llama.n_tokens = n
