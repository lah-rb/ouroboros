#!/usr/bin/env python3
"""§24's owed item 2, the stage-0 trigger as code (PROCEDURE §24 conclusion "When stage 0 ends"; §27 runs it).

Reads the check-ins a stage-0 run writes (stage0_checkin.py: one JSON row a step with the PSM copy_suffix rate and
its item count, the val losses the trainer logged at that step, and the GPU bench when one ran) and says whether
stage 0 goes on. The rule, over the last `--window` steps from `--steady-from` on (at least three check-ins):

  PSM plateau      the weighted least-squares slope of copy_suffix per 500 steps is at or under --psm-plateau (0.005,
                   about a quarter of the steady +0.0225) AND its upper 1-s.e. bound is under half the steady rise
                   (--psm-steady / 2): small, and distinguishable from the steady climb. (§24 wrote "slope + 1 s.e.
                   <= 0.005"; at 976 items and five check-ins a window the slope s.e. is 0.009, so a flat line could
                   never pass that: the bound here is the decidable form of the same intent.)
  loss sharpens    the val-replay slope per 500 steps is at or over --replay-sharpen (0.017 = 2 x the steady +0.0085),
                   or val-plain's is at or over --plain-sharpen (0.009 = 2 x +0.0045)
  two windows      either condition must hold at this check-in AND the previous one (the verdicts file remembers)
  bench fall       GENERAL or MMLU more than --bench-fall (1.0) under the first bench on record: a trigger on its own
  cap              the step cap stops the stage whatever the slopes say

Prints one JSON line (appended to --verdicts) and a last line CONTINUE or STOP <reason>; exit 0 either way.

  ./.venv/bin/python stage0_trigger.py --checkins bench/p27_checkins/checkins.jsonl --verdicts bench/p27_checkins/verdicts.jsonl --cap 4000
"""

from __future__ import annotations

import argparse
import json
import math
import os


def wls_slope(xs: list[float], ys: list[float], ses: list[float] | None = None) -> tuple[float, float]:
    """(slope, its standard error) of y on x. With `ses` (one per reading) a weighted fit whose slope s.e. comes
    from the weights; without, an ordinary fit whose s.e. comes from the residuals (needs >= 3 points)."""
    n = len(xs)
    if n < 2:
        return float("nan"), float("nan")
    w = [1.0 / (s * s) if s and s > 0 else 1.0 for s in (ses or [0.0] * n)]
    sw = sum(w)
    xb = sum(wi * x for wi, x in zip(w, xs)) / sw
    yb = sum(wi * y for wi, y in zip(w, ys)) / sw
    sxx = sum(wi * (x - xb) ** 2 for wi, x in zip(w, xs))
    if sxx == 0:
        return float("nan"), float("nan")
    slope = sum(wi * (x - xb) * (y - yb) for wi, x, y in zip(w, xs, ys)) / sxx
    if ses:
        se = math.sqrt(1.0 / sxx)
    else:
        if n < 3:
            return slope, float("nan")
        resid = sum((y - (yb + slope * (x - xb))) ** 2 for x, y in zip(xs, ys))
        se = math.sqrt(resid / (n - 2) / sxx)
    return slope, se


def read_rows(path: str) -> list[dict]:
    rows = [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []
    by = {}
    for r in rows:  # the last row for a step wins
        by[int(r["step"])] = r
    return [by[s] for s in sorted(by)]


def verdict(rows: list[dict], prev: dict | None, *, window: int, steady_from: int, cap: int, psm_plateau: float,
            replay_sharpen: float, plain_sharpen: float, bench_fall: float, min_points: int = 3, psm_steady: float = 0.0225) -> dict:
    cur = rows[-1]
    step = int(cur["step"])
    out = {"step": step, "n_checkins": len(rows), "plateau": False, "sharpen": False, "bench_fall": False, "cap": step >= cap}
    win = [r for r in rows if r["step"] >= max(steady_from, step - window)]
    xs = [r["step"] / 500.0 for r in win]
    if len(win) >= min_points:
        p = [r["psm_copy_suffix"] for r in win]
        ses = [math.sqrt(max(x * (1 - x), 1e-6) / r["n_copy_suffix"]) for x, r in zip(p, win)]
        s, se = wls_slope(xs, p, ses)
        out["psm_slope_per_500"], out["psm_slope_se"] = round(s, 4), round(se, 4)
        out["plateau"] = s <= psm_plateau and (s + se) < psm_steady / 2
        for key, thr in (("replay", replay_sharpen), ("plain", plain_sharpen)):
            ys = [r["val"].get(key) for r in win]
            if all(y is not None for y in ys):
                s2, se2 = wls_slope(xs, ys)
                out[f"{key}_slope_per_500"] = round(s2, 4)
                out["sharpen"] = out["sharpen"] or s2 >= thr
    out["window_points"] = len(win)
    benches = [(r["step"], r["bench"]) for r in rows if r.get("bench")]
    if benches:
        (s0, b0), (s1, b1) = benches[0], benches[-1]
        out["bench"] = {"ref_step": s0, "step": s1, "general": b1.get("general"), "mmlu": b1.get("mmlu"),
                        "d_general": round(b1["general"] - b0["general"], 2) if b1.get("general") is not None and b0.get("general") is not None else None,
                        "d_mmlu": round(b1["mmlu"] - b0["mmlu"], 2) if b1.get("mmlu") is not None and b0.get("mmlu") is not None else None}  # fmt: skip
        out["bench_fall"] = any(d is not None and d < -bench_fall for d in (out["bench"]["d_general"], out["bench"]["d_mmlu"]))
    twice = lambda k: bool(out[k] and prev and prev.get(k) and prev.get("step", 0) < step)  # noqa: E731
    reasons = [r for r, ok in (("psm plateau in two windows", twice("plateau")), ("loss sharpens in two windows", twice("sharpen")),
                               ("bench fall", out["bench_fall"]), ("step cap", out["cap"])) if ok]  # fmt: skip
    out["stop"] = bool(reasons)
    out["reasons"] = reasons
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkins", required=True)
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--window", type=int, default=1000)
    ap.add_argument("--steady-from", type=int, default=500)
    ap.add_argument("--cap", type=int, default=4000)
    ap.add_argument("--psm-plateau", type=float, default=0.005)
    ap.add_argument("--psm-steady", type=float, default=0.0225, help="p24c's steady rise per 500 steps; a plateau's upper bound stays under half of it")
    ap.add_argument("--replay-sharpen", type=float, default=0.017)
    ap.add_argument("--plain-sharpen", type=float, default=0.009)
    ap.add_argument("--bench-fall", type=float, default=1.0)
    a = ap.parse_args()
    rows = read_rows(a.checkins)
    if not rows:
        print("CONTINUE (no check-ins yet)")
        return 0
    prev_rows = read_rows(a.verdicts)
    prev = prev_rows[-1] if prev_rows else None
    v = verdict(rows, prev, window=a.window, steady_from=a.steady_from, cap=a.cap, psm_plateau=a.psm_plateau,
                replay_sharpen=a.replay_sharpen, plain_sharpen=a.plain_sharpen, bench_fall=a.bench_fall, psm_steady=a.psm_steady)
    os.makedirs(os.path.dirname(os.path.abspath(a.verdicts)), exist_ok=True)
    with open(a.verdicts, "a") as fh:
        fh.write(json.dumps(v) + "\n")
    print(json.dumps(v))
    print("STOP " + "; ".join(v["reasons"]) if v["stop"] else "CONTINUE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
