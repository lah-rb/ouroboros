"""The near-tie rule: two runs of one model on one state may part where its top two tokens are a near tie, never where
one of them wins clearly.

A computation that changes only its shape does not give the same logits bit for bit: a verify step decodes a
draft block's rows in one batch (the stream gate's --drafted arm), another seat's rows are co-batched beside a
stream (the batched-vision gate's arms, dev/batched_vision_mrope/probe.py), and CUDA's kernels are not
batch-size invariant. On the 3060, 2026-12-21, a request beside a decoding image request parted from the same
request at the same layout alone at a near tie on paddle-ocr-vl and gemma-4-12b-vl, and a text stream beside an
image-free text control parted from its solo run at the same characters. What must hold is the token. The rule,
written for the drafted arm on 2026-12-15 (session_history_gate.judge_drafted) and moved here on 2026-12-21 so the
batched-vision gate judges by the same rule and the same threshold (one source for both):

  FORCED  a run forced to the reference's tokens, its logits read at every position: wherever the reference's
          top-two margin is at least ``eps`` (a CLEAR MARGIN) its top token must be the reference's; where the
          margin is under ``eps`` (a NEAR TIE) a different top token is listed with the margin there, not counted;
  FREE    a run left to choose: where its tokens first part from the reference's, the reference's top-two margin
          there must be under ``eps``;
  and at least MIN_POSITIONS positions are judged, so a rule over nothing does not pass.

A run's turns are {"tokens": the tokens taken, "rows": one compact row per position} (session_history_gate
.compact_row: "top_ids" and "top_vals" most likely first, "argmax", "margin", and "at_ref", the logits at the
reference row's top ids, on a forced run).
"""

from __future__ import annotations

from typing import Optional, Sequence

#: In logits: two tokens whose logits differ by less than this are a NEAR TIE, which another batching of the same
#: state can break the other way (the stream gate's --eps default).
NEAR_TIE_EPS = 0.5
#: The fewest positions the rule may rest on.
MIN_POSITIONS = 16

#: breach()'s answers, in the order it checks them.
NOT_FORCED, SHORT, CLEAR_FLIP, FREE_NOT_NEAR = (
    "not forced",
    "short",
    "clear flip",
    "free not near",
)


def forced_agreement(
    reference: Sequence[dict], forced: Sequence[dict], *, eps: float
) -> dict:
    """FORCED, position by position: ``forced``'s turns were forced to ``reference``'s tokens, their rows read at
    the reference's top ids. Returns "positions", "compared" (clear-margin positions) and "agree" among them,
    "flips" (clear-margin positions whose top token is not the reference's) and "near_tie_flips" (near-tie ones),
    each {"turn", "position", "margin"}; "identical_rows", the top-k |dlogit| figures ("topk_max_abs",
    "topk_abs_quantiles", "worst"), information; and "not_forced", the first turn (from 1) that did not take the
    tokens it was forced to, or None (the rest is then counted to there only)."""
    import numpy as np

    got = {"positions": 0, "compared": 0, "agree": 0, "identical_rows": 0, "topk_max_abs": 0.0,
           "flips": [], "near_tie_flips": [], "not_forced": None}  # fmt: skip
    worst: list = (
        []
    )  # per position: (top-K max |dlogit|, turn, position, its rank, the two rows)
    for t, (x, d) in enumerate(zip(reference, forced)):
        if d["tokens"] != x["tokens"]:
            got["not_forced"] = t + 1
            return got
        for k, (rx, rd) in enumerate(zip(x["rows"], d["rows"])):
            got["positions"] += 1
            got["identical_rows"] += int(np.array_equal(rd["at_ref"], rx["top_vals"]))
            diff = np.abs(rd["at_ref"] - rx["top_vals"])
            worst.append((float(diff.max()), t + 1, k, int(diff.argmax()), rx, rd))
            same = rd["argmax"] == rx["argmax"]
            where = {"turn": t + 1, "position": k, "margin": round(rx["margin"], 4)}
            if rx["margin"] >= eps:
                got["compared"] += 1
                got["agree"] += int(same)
                if not same:
                    got["flips"].append(where)
            elif not same:
                got["near_tie_flips"].append(where)
    if worst:
        per = np.array([w[0] for w in worst])
        got["topk_max_abs"] = float(per.max())
        got["topk_abs_quantiles"] = {
            q: round(float(np.quantile(per, v)), 4)
            for q, v in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99))
        }
        _d, t, k, rank, rx, rd = max(worst, key=lambda w: w[0])
        got["worst"] = {
            "turn": t,
            "position": k,
            "rank": rank,
            "reference_top1": round(float(rx["top_vals"][0]), 3),
            "reference_there": round(float(rx["top_vals"][rank]), 3),
            "forced_there": round(float(rd["at_ref"][rank]), 3),
            "margin": round(rx["margin"], 4),
        }
    return got


def free_parting(reference: Sequence[dict], free: Sequence[dict]) -> Optional[dict]:
    """FREE: where ``free``'s tokens first part from ``reference``'s, {"turn" (from 1), "position", "margin": the
    reference's top-two margin there, None past its rows (one run stopped where the other went on)}; None when
    every turn took the same tokens."""
    for t, (x, f) in enumerate(zip(reference, free)):
        if f["tokens"] != x["tokens"]:
            k = next((i for i, (p, q) in enumerate(zip(x["tokens"], f["tokens"])) if p != q),
                     min(len(x["tokens"]), len(f["tokens"])))  # fmt: skip
            margin = x["rows"][k]["margin"] if k < len(x["rows"]) else None
            return {"turn": t + 1, "position": k, "margin": margin}
    return None


def breach(forced: dict, part: Optional[dict], *, eps: float) -> Optional[str]:
    """The first part of the rule ``forced`` (forced_agreement) and ``part`` (free_parting) break, or None:
    NOT_FORCED, SHORT (fewer than MIN_POSITIONS judged), CLEAR_FLIP (a clear-margin position's top token is not
    the reference's) or FREE_NOT_NEAR (the free run parted where the reference's margin is at least ``eps``, or
    past the reference's rows)."""
    if forced["not_forced"] is not None:
        return NOT_FORCED
    if forced["positions"] < MIN_POSITIONS:
        return SHORT
    if forced["flips"]:
        return CLEAR_FLIP
    if part is not None and (part["margin"] is None or part["margin"] >= eps):
        return FREE_NOT_NEAR
    return None
