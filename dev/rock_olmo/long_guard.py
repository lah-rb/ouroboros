#!/usr/bin/env python3
"""r61's quarter guard, amended (PROCEDURE §31e "The long run"; the operator, 2026-11-14, before any quarter was read:
"if the guard trips to go ahead and resume the run if the tread has been a predictable long slow loss. I only want
the run stopped if something drastic needs correction since this is somewhat tight for a demo later Tuesday morning").

When the chain holds at a quarter's end (GENERAL under 51.0 or wikitext word perplexity over 34), this reads the
quarter and says RESUME or HOLD. RESUME when all three hold:

  sound     the quarter trained cleanly: no nan / inf loss or gradient norm; no gradient norm over GRAD_MAX (the
            held stages on file peak at 7.1); no eval round where the replay validation loss rose more than
            JUMP_MAX nats over the round before (on file: 0.023 at the most)
  on trend  the quarter's GENERAL drop no more than max(DROP_MIN, TREND x the mean drop a quarter so far) and its
            wikitext rise no more than max(RISE_MIN, TREND x the mean rise a quarter so far) -- the start is p27b's
            stage-1 end, so at quarter 1 the bounds are DROP_MIN and RISE_MIN themselves
  no collapse  GENERAL at least FLOOR_GENERAL and wikitext at most CEIL_WIKITEXT (well past r58's lost run, 50.2 / 39.3)

A quarter whose bench is missing (after one re-run) is decided on `sound` alone: a tooling fault is not drastic.

  ./.venv/bin/python long_guard.py --quarter 2 --log ~/tmp/train_p31g_q2_<stamp>.log
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import os
import statistics as st
import sys

START = "p27b-c7-xml4-r44-s1"
QUARTERS = ("p31g-c7-xml10-r61-s2-e025", "p31g-c7-xml10-r61-s2-e050", "p31g-c7-xml10-r61-s2-e075", "p31g-c7-xml10-r61-s2")
GRAD_MAX, JUMP_MAX = 20.0, 0.10
TREND, DROP_MIN, RISE_MIN = 1.5, 3.0, 6.0
FLOOR_GENERAL, CEIL_WIKITEXT = 47.0, 45.0
BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench", "gpu")


def train_stats(lines) -> dict:
    """{bad: nan / inf loss or gradient-norm lines, grad_max, jump: the largest replay-eval rise between rounds, evals}."""
    bad, grads, ev = 0, [], []
    for line in lines:
        if line.startswith("{'loss'"):
            d = ast.literal_eval(line.strip())
            vals = [str(d.get("loss")), str(d.get("grad_norm"))]
            if any(v.lower() in ("nan", "inf", "-inf") for v in vals):
                bad += 1
            elif d.get("grad_norm") is not None:
                grads.append(float(d["grad_norm"]))
        elif line.startswith("{'eval_replay_loss'"):
            d = ast.literal_eval(line.strip())
            v = str(d["eval_replay_loss"])
            if v.lower() in ("nan", "inf"):
                bad += 1
            else:
                ev.append(float(v))
    jumps = [b - a for a, b in zip(ev, ev[1:])]
    return {"bad": bad, "grad_max": max(grads) if grads else None, "jump": max(jumps) if jumps else 0.0, "evals": len(ev)}


def per_quarter(reads: list[tuple[int, float]]) -> list[float]:
    """The change a quarter between consecutive available reads [(quarter index, value)], spread over the quarters between."""
    return [(b - a) / (j - i) for (i, a), (j, b) in zip(reads, reads[1:])]


def verdict(general: list[tuple[int, float]], wikitext: list[tuple[int, float]], k: int, stats: dict) -> dict:
    """RESUME or HOLD for the quarter `k` that tripped the guard. `general` / `wikitext`: [(quarter index, value)] for
    the available reads, index 0 the start; `stats`: train_stats of quarter k's log."""
    why = []
    sound = stats["bad"] == 0 and (stats["grad_max"] is None or stats["grad_max"] <= GRAD_MAX) and stats["jump"] <= JUMP_MAX + 1e-12
    if stats["bad"]:
        why.append(f"{stats['bad']} nan / inf lines")
    if stats["grad_max"] is not None and stats["grad_max"] > GRAD_MAX:
        why.append(f"a gradient norm of {stats['grad_max']:.1f} (bound {GRAD_MAX})")
    if stats["jump"] > JUMP_MAX + 1e-12:
        why.append(f"the replay eval jumped {stats['jump']:.3f} nats in one round (bound {JUMP_MAX})")
    have = [i for i, _ in general] and general[-1][0] == k and wikitext and wikitext[-1][0] == k
    out = {"quarter": k, "sound": sound, "bench": bool(have), "train": stats}
    if not have:
        out.update(on_trend=None, collapse=None)
        out["verdict"] = "RESUME" if sound else "HOLD"
        out["why"] = why or ["no bench for the quarter: decided on the training alone, which was sound"]
        return out
    drops = [-x for x in per_quarter(general)]
    rises = per_quarter(wikitext)
    gap = k - general[-2][0]
    d_k, r_k = drops[-1] * gap, rises[-1] * gap  # the step since the last read (one quarter unless a read is missing)
    d_bound = max(DROP_MIN, TREND * st.fmean(drops[:-1])) * gap if drops[:-1] else DROP_MIN * gap
    r_bound = max(RISE_MIN, TREND * st.fmean(rises[:-1])) * gap if rises[:-1] else RISE_MIN * gap
    on_trend = d_k <= d_bound + 1e-9 and r_k <= r_bound + 1e-9
    if d_k > d_bound + 1e-9:
        why.append(f"GENERAL fell {d_k:.2f} in the quarter, past the trend's bound {d_bound:.2f}")
    if r_k > r_bound + 1e-9:
        why.append(f"wikitext rose {r_k:.2f} in the quarter, past the trend's bound {r_bound:.2f}")
    g, w = general[-1][1], wikitext[-1][1]
    collapse = g < FLOOR_GENERAL or w > CEIL_WIKITEXT
    if collapse:
        why.append(f"GENERAL {g:.2f} / wikitext {w:.2f} past the collapse bounds ({FLOOR_GENERAL} / {CEIL_WIKITEXT})")
    out.update(on_trend=on_trend, collapse=collapse, drop=d_k, drop_bound=d_bound, rise=r_k, rise_bound=r_bound)
    out["verdict"] = "RESUME" if sound and on_trend and not collapse else "HOLD"
    out["why"] = why or [f"a slow loss on trend: GENERAL −{d_k:.2f} (bound {d_bound:.2f}), wikitext +{r_k:.2f} (bound {r_bound:.2f}), training sound"]
    return out


def bench(name: str, root: str = BENCH) -> tuple[float | None, float | None]:
    """(GENERAL, wikitext word perplexity) of a GPU bench: the equal-weight mean of lambada / hellaswag / piqa / winogrande."""
    agg: dict = {}
    for f in glob.glob(os.path.join(root, name, "*", "*", "results_*.json")):
        agg.update(json.load(open(f)).get("results") or {})
    try:
        g = [100 * agg[t]["acc_norm,none" if t in ("hellaswag", "piqa") else "acc,none"] for t in ("lambada_openai", "hellaswag", "piqa", "winogrande")]
        return sum(g) / 4, agg["wikitext"]["word_perplexity,none"]
    except KeyError:
        return None, None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quarter", type=int, required=True)
    ap.add_argument("--log", required=True, help="the quarter's training log")
    args = ap.parse_args()
    general, wikitext = [], []
    for i, name in enumerate((START,) + QUARTERS[: args.quarter]):
        g, w = bench(name)
        if g is not None:
            general.append((i, g))
            wikitext.append((i, w))
    out = verdict(general, wikitext, args.quarter, train_stats(open(os.path.expanduser(args.log), errors="replace")))
    out["reads"] = {"general": general, "wikitext": wikitext}
    print(json.dumps(out))
    print(f"quarter {args.quarter} trend verdict: {out['verdict']} -- " + "; ".join(out["why"]), file=sys.stderr)
    return 0 if out["verdict"] == "RESUME" else 3


if __name__ == "__main__":
    raise SystemExit(main())
