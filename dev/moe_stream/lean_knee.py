#!/usr/bin/env python3
"""Where does the routing lean stop being free? Pools every lean_quality.py run on the three unseen texts. (step 33)

Reads results/lean_quality_{code,prose,reasoning}_*/summary.json (steps 27, 30, 33), keeps the runs of this build's
routing lean without a lookahead lean (step 30 found the lookahead lean adds no cost), and for each lean: the
perplexity change against exact on every run, the mean of the runs per text, and the inverse-variance mean over the
three texts with its error. A lean "costs" when that pooled change sits clearly above zero. NCCL's reordered
arithmetic (step 27) is printed as the reference for a harmless change.

    python dev/moe_stream/lean_knee.py [--speed results/stripe_window_20261130_045724.json]
    python dev/moe_stream/lean_knee.py --prefix flash_    # v2.6-Flash's runs (results/lean_quality_flash_*), 2026-12-03
"""

from __future__ import annotations

import glob
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def num(x: str | None) -> tuple[float, float] | None:
    m = re.match(r"\s*(-?[\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", x or "")
    return (float(m.group(1)), float(m.group(2))) if m else None


def speeds(window: Path) -> dict:
    """ms a token, tok/s and the slot hit rate of each routing lean in a stripe_window.py window (lean 0 = exact)."""
    out: dict = {}
    for r in json.loads(window.read_text())["runs"]:
        s = r["summary"]
        m = re.search(r"\(\s*([\d.]+) ms per token", s.get("eval") or "")
        h = re.search(r"hit rate = ([\d.]+)%", s.get("stream_hits") or "")
        if s.get("exit") != 0 or not m:
            continue
        out.setdefault(s.get("route_lean") or 0.0, []).append((float(m.group(1)), float(h.group(1)) if h else None))
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=Path, help="a stripe_window.py window JSON with one arm a lean (step 33's speed sweep)")
    ap.add_argument("--prefix", default="", help="another model's runs: lean_quality.py --label <prefix><text> (e.g. flash_)")
    args = ap.parse_args()
    runs: dict = {}
    nccl: dict = {}
    # the mean KL divergence and the share of positions with exact's top token, per lean and text (the NCCL build's too)
    kld: dict = {}
    for label in ("code", "prose", "reasoning"):
        for f in sorted(glob.glob(str(HERE / "results" / f"lean_quality_{args.prefix}{label}_*" / "summary.json"))):
            for r in json.loads(Path(f).read_text())["rows"]:
                v = num(r.get("ppl_ratio"))
                if v is None or r.get("exit") != 0:
                    continue
                k, t = num(r.get("mean_kld")), num(r.get("same_top"))
                if r.get("build") == "build-nccl":
                    nccl.setdefault(label, []).append(v)
                    if k and t:
                        kld.setdefault("nccl", {}).setdefault(label, []).append((k[0], t[0]))
                    continue
                if r.get("lookahead", 0.0) or not r["lean"]:
                    continue
                runs.setdefault(r["lean"], {}).setdefault(label, []).append((100 * (v[0] - 1), 100 * v[1]))
                if k and t:
                    kld.setdefault(r["lean"], {}).setdefault(label, []).append((k[0], t[0]))
    print("| routing lean | code (runs) | prose (runs) | reasoning (runs) | pooled over the texts | pooled / its error |")
    print("|---|---|---|---|---|---|")
    out = []
    for lean in sorted(runs):
        cells, w_sum, wx_sum = [], 0.0, 0.0
        for label in ("code", "prose", "reasoning"):
            rs = runs[lean].get(label, [])
            if not rs:
                cells.append("–")
                continue
            m = sum(x for x, _ in rs) / len(rs)
            # the error of the mean of the runs: the runs' own errors, and their scatter when there are several
            e_stat = math.sqrt(sum(e * e for _, e in rs)) / len(rs)
            e_scat = (math.sqrt(sum((x - m) ** 2 for x, _ in rs) / (len(rs) - 1)) / math.sqrt(len(rs))) if len(rs) > 1 else 0.0
            e = max(e_stat, e_scat)
            cells.append(f"{m:+.2f} ± {e:.2f} ({' / '.join(f'{x:+.1f}' for x, _ in rs)})")
            w_sum += 1 / e**2
            wx_sum += m / e**2
        pooled, perr = wx_sum / w_sum, 1 / math.sqrt(w_sum)
        out.append({"lean": lean, "pooled": pooled, "err": perr})
        print(f"| {lean} | " + " | ".join(cells) + f" | **{pooled:+.2f} ± {perr:.2f} %** | {pooled / perr:+.1f} |")
    nm = None
    if nccl:  # only Pro has an NCCL build run (step 27)
        print("\nNCCL (reordered arithmetic, harmless): " + "; ".join(f"{k} {100 * (v[0][0] - 1):+.1f} ± {100 * v[0][1]:.1f} %" for k, v in nccl.items()))
        w = [1 / (100 * v[0][1]) ** 2 for v in nccl.values()]
        nm = sum(wi * 100 * (v[0][0] - 1) for wi, v in zip(w, nccl.values())) / sum(w)
        print(f"NCCL pooled over the texts: {nm:+.2f} ± {1 / math.sqrt(sum(w)):.2f} %")
    # a smooth curve through every lean: cost = a * lean^p (no cost at no lean), weighted least squares on a grid
    import numpy as np
    x = np.array([o["lean"] for o in out]); y = np.array([o["pooled"] for o in out]); e = np.array([o["err"] for o in out])
    best = None
    for pw in np.arange(1.0, 4.01, 0.01):
        f = x ** pw
        a = float((f * y / e**2).sum() / (f * f / e**2).sum())
        chi2 = float((((y - a * f) / e) ** 2).sum())
        if best is None or chi2 < best[2]:
            best = (a, pw, chi2)
    a, pw, chi2 = best
    print(f"fit: cost = {a:.3f} % x lean^{pw:.2f} (chi2 {chi2:.1f} on {len(x) - 2} degrees of freedom)")
    for c in (0.25, 0.5, 1.0, 2.0, 5.0):
        print(f"   the fitted cost reaches {c:.2f} % at a lean of {(c / a) ** (1 / pw):.2f}")

    # the divergence itself: mean over a text's runs, then over the three texts (every text weighs the same)
    def div(key) -> tuple[float, float] | None:
        per = [(sum(x for x, _ in rs) / len(rs), sum(y for _, y in rs) / len(rs)) for rs in kld.get(key, {}).values()]
        return (sum(x for x, _ in per) / len(per), sum(y for _, y in per) / len(per)) if len(per) == 3 else None

    nd = div("nccl")
    sp = speeds(args.speed) if args.speed else {}
    exact = [ms for ms, _ in sp.get(0.0, [])]
    ex = sum(exact) / len(exact) if exact else None
    print("\n| routing lean | perplexity change (pooled) | fitted | mean KL divergence | same top token | a token | tok/s | x exact | slot hits |")
    print("|---|---|---|---|---|---|---|---|---|")
    if nd:
        print(f"| NCCL (harmless) | {nm:+.2f} % | | {nd[0]:.4f} | {nd[1]:.1f} % | | | | |")
    if ex:
        hits = [h for _, h in sp[0.0] if h is not None]
        print(f"| 0 (exact) | | | | | {ex:.1f} ms | {1000 / ex:.2f} | 1.00 | {sum(hits) / len(hits):.1f} % |")
    for o in out:
        d = div(o["lean"])
        s = sp.get(o["lean"])
        o["fitted"] = a * o["lean"] ** pw
        if d:
            o["mean_kld"], o["same_top"] = d
        if s:
            o["ms_per_token"] = s[0][0]
            o["slot_hits"] = s[0][1]
        print(f"| {o['lean']} | {o['pooled']:+.2f} ± {o['err']:.2f} % | {o['fitted']:+.2f} % | "
              + (f"{d[0]:.4f} | {d[1]:.1f} % | " if d else "– | – | ")
              + (f"{s[0][0]:.1f} ms | {1000 / s[0][0]:.2f} | {ex / s[0][0]:.2f} | {s[0][1]:.1f} % |" if s and ex else "| | | |"))
    (HERE / "results" / f"lean_knee_{args.prefix}latest.json").write_text(json.dumps({"leans": out, "fit": {"a_percent": a, "power": pw, "chi2": chi2},
                                                                         "nccl_pooled_percent": nm, "nccl_divergence": nd,
                                                                         "speed_window": str(args.speed) if args.speed else None,
                                                                         "exact_ms_per_token": ex}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
