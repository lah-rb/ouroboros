#!/usr/bin/env python3
"""Is there a dip at one routing lean? (step 35) Compares a lean with the mean of its two neighbours, text by text.

For every text label given, reads results/lean_quality_<label>_*/summary.json, keeps the routing-lean runs without a
lookahead lean, and for each lean the mean of its runs (the error of that mean: the runs' own errors, or their
scatter when there are several, whichever is larger, as lean_knee.py does). The dip at lean d is the contrast
c = x(d) - (x(d - step) + x(d + step)) / 2, with error sqrt(e(d)^2 + (e(d - step)^2 + e(d + step)^2) / 4); a real dip
is a contrast clearly below zero. The contrasts of the texts are pooled inverse-variance. The same for the mean KL
divergence, which moves far less from run to run.

    python dev/moe_stream/dip_check.py --labels code2,prose2,reasoning2 [--dip 1.7] [--step 0.1]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def num(x: str | None) -> tuple[float, float] | None:
    m = re.match(r"\s*(-?[\d.]+)\s*(?:±|\+/-)\s*([\d.]+)", x or "")
    return (float(m.group(1)), float(m.group(2))) if m else None


def mean_err(rs: list[tuple[float, float]]) -> tuple[float, float]:
    m = sum(x for x, _ in rs) / len(rs)
    e_stat = math.sqrt(sum(e * e for _, e in rs)) / len(rs)
    e_scat = math.sqrt(sum((x - m) ** 2 for x, _ in rs) / (len(rs) - 1)) / math.sqrt(len(rs)) if len(rs) > 1 else 0.0
    return m, max(e_stat, e_scat)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, help="text labels, e.g. code2,prose2,reasoning2")
    ap.add_argument("--dip", type=float, default=1.7)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--out", type=Path, help="write the table as JSON here")
    a = ap.parse_args()
    lo, hi = round(a.dip - a.step, 3), round(a.dip + a.step, 3)
    out: dict = {"dip": a.dip, "step": a.step, "texts": {}}
    pooled: dict = {"ppl": [0.0, 0.0], "kld": [0.0, 0.0]}
    for label in a.labels.split(","):
        ppl: dict = {}
        kld: dict = {}
        for f in sorted(glob.glob(str(HERE / "results" / f"lean_quality_{label}_*" / "summary.json"))):
            for r in json.loads(Path(f).read_text())["rows"]:
                v, k = num(r.get("ppl_ratio")), num(r.get("mean_kld"))
                if v is None or r.get("exit") != 0 or r.get("build") != "build" or r.get("lookahead", 0.0) or not r["lean"]:
                    continue
                lean = round(r["lean"], 3)
                ppl.setdefault(lean, []).append((100 * (v[0] - 1), 100 * v[1]))
                if k:
                    kld.setdefault(lean, []).append(k)
        row = {"ppl": {}, "kld": {}}
        print(f"\n{label}:")
        for lean in sorted(ppl):
            m, e = mean_err(ppl[lean])
            km, ke = mean_err(kld[lean]) if lean in kld else (float("nan"), float("nan"))
            row["ppl"][lean], row["kld"][lean] = (m, e, len(ppl[lean])), (km, ke)
            print(f"  lean {lean}: perplexity {m:+.2f} ± {e:.2f} % ({' / '.join(f'{x:+.2f}' for x, _ in ppl[lean])}), mean KLD {km:.4f} ± {ke:.4f}")
        for key in ("ppl", "kld"):
            t = row[key]
            if not all(x in t for x in (lo, a.dip, hi)):
                continue
            c = t[a.dip][0] - (t[lo][0] + t[hi][0]) / 2
            ce = math.sqrt(t[a.dip][1] ** 2 + (t[lo][1] ** 2 + t[hi][1] ** 2) / 4)
            row[f"contrast_{key}"] = (c, ce)
            pooled[key][0] += c / ce**2
            pooled[key][1] += 1 / ce**2
            unit = "points" if key == "ppl" else ""
            print(f"  {key} at {a.dip} against the mean of {lo} and {hi}: {c:+.3f} ± {ce:.3f} {unit} ({c / ce:+.1f} errors)")
        out["texts"][label] = {k: ({str(l): v for l, v in val.items()} if isinstance(val, dict) else val) for k, val in row.items()}
    for key in ("ppl", "kld"):
        if pooled[key][1]:
            c, ce = pooled[key][0] / pooled[key][1], 1 / math.sqrt(pooled[key][1])
            out[f"pooled_contrast_{key}"] = (c, ce)
            print(f"\npooled {key} contrast at {a.dip}: {c:+.3f} ± {ce:.3f} ({c / ce:+.1f} errors)")
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
