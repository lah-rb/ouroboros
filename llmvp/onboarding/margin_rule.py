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


# ── against an image-free control (2026-12-21) ───────────────────────
#
# A fixed eps assumes co-batching moves a logit by less than NEAR_TIE_EPS. On the 3060 that evening gemma-4-12b's
# forced logits beside a decoding neighbour moved by p50 0.78, p90 1.43, p99 3.80 logits, and a token whose
# reference won by 0.76 flipped, with a text-only neighbour as with an image one. So where a matched control can be
# run, the subject is held to it instead (the operator: "Have it built and checked against the 3060"): the same
# subject, layout and forcing, beside a neighbour of the same shape with no image. What image work beside it may
# not do is move the subject further than text work of the same shape does.

#: The tolerance: at each of QUANTILES the subject's forced |dlogit| (forced_agreement's top-k figures) may
#: exceed its control's by CONTROL_REL_TOL of the control's, plus CONTROL_ABS_TOL logits; at the maximum, one
#: position's, by CONTROL_MAX_REL_TOL. Measured on the 3060, 2026-12-21: unfaulted, the image arm against its
#: control at most 1.16x at a quantile and 1.35x at the maximum (the install arm, paddle-ocr-vl-3060); with a
#: fault injected at least 1.62x at p50 (gemma-4-12b-3060-vl's leak, the mildest), most 4-24x.
CONTROL_REL_TOL = 0.25
CONTROL_MAX_REL_TOL = 0.5
CONTROL_ABS_TOL = 0.05
QUANTILES = ("p50", "p90", "p99")
#: Every statistic against_control reports, and by default judges. A caller whose control's subject is not its own
#: (the batched-vision gate's V3 arms: the request with text for its image) judges the QUANTILES only and reports
#: the maximum, one position's: on the 3060, 2026-12-21, gemma-4-12b's unfaulted image arm reached 6.37 at the
#: maximum against 6.06 allowed by its text control, its quantiles within theirs, while every fault injected there
#: was caught at p50 by 2-8x.
SPREAD = (*QUANTILES, "max")
#: against_control()'s answers beyond breach()'s.
WIDER, FLIP_BEYOND = "wider than its control", "flip beyond its control"


def _spread(forced: dict) -> dict:
    q = forced.get("topk_abs_quantiles") or {}
    return {
        **{k: float(q.get(k, 0.0)) for k in QUANTILES},
        "max": float(forced["topk_max_abs"]),
    }


def against_control(
    subject: dict,
    control: dict,
    *,
    eps: float,
    rel_tol: float = CONTROL_REL_TOL,
    max_rel_tol: float = CONTROL_MAX_REL_TOL,
    abs_tol: float = CONTROL_ABS_TOL,
    judged: Sequence[str] = SPREAD,
) -> dict:
    """``subject`` and ``control`` (forced_agreement records, each forced to the same reference and read at its top
    ids): the subject passes when, at each of QUANTILES, its forced |dlogit| is at most the control's times
    (1 + ``rel_tol``) plus ``abs_tol``, at the maximum times (1 + ``max_rel_tol``) plus ``abs_tol`` -- each of these
    that ``judged`` names (SPREAD: all; the rest are reported) --, and every
    position where its top token left the reference's is a near tie (margin under ``eps``) or no clearer than
    (1 + ``max_rel_tol``) times the clearest at which the control's did: one position's, like the maximum (on the
    3060 gemma's install arm flipped a 0.82 token where its control, landing at the same token of A's answer,
    flipped a 0.67 one, and in a run whose control landed earlier, that same 0.82 one).
    Returns {"breach": None, NOT_FORCED, SHORT (either run), WIDER or FLIP_BEYOND; "spread": per statistic the
    subject's, the control's and the bound; "judged"; "flip_bound"; "flips_beyond"; the tolerances}.
    """
    unknown = [k for k in judged if k not in SPREAD]
    if unknown:
        raise ValueError(f"no statistic {unknown}: the statistics are {SPREAD}")
    s, c = _spread(subject), _spread(control)
    spread = {
        k: {
            "subject": round(s[k], 4),
            "control": round(c[k], 4),
            "bound": round(
                c[k] * (1 + (max_rel_tol if k == "max" else rel_tol)) + abs_tol, 4
            ),
        }
        for k in SPREAD
    }
    clearest = max(
        (f["margin"] for f in control["flips"] + control["near_tie_flips"]),
        default=None,
    )
    allowed = None if clearest is None else clearest * (1 + max_rel_tol)
    flip_bound = eps if allowed is None else max(eps, allowed)
    beyond = [
        f
        for f in subject["flips"] + subject["near_tie_flips"]
        if f["margin"] >= eps and (allowed is None or f["margin"] > allowed)
    ]
    out = {"spread": spread, "judged": list(judged), "flip_bound": round(flip_bound, 4), "flips_beyond": beyond,
           "eps": eps, "rel_tol": rel_tol, "max_rel_tol": max_rel_tol, "abs_tol": abs_tol}  # fmt: skip
    for run in (subject, control):
        if run["not_forced"] is not None:
            return {**out, "breach": NOT_FORCED}
        if run["positions"] < MIN_POSITIONS:
            return {**out, "breach": SHORT}
    if any(spread[k]["subject"] > spread[k]["bound"] for k in judged):
        return {**out, "breach": WIDER}
    if beyond:
        return {**out, "breach": FLIP_BEYOND}
    return {**out, "breach": None}
