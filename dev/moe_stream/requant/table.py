#!/usr/bin/env python3
"""The scored arms side by side (reference.yaml S12). No card.

    table.py DIR [--control control] [--size ARM=PATH ...] [--pair ARM:OTHER ...]

DIR holds score.py's ARM.npz, the control among them: the original read once more with a harmless change (another micro-batch and slot count, so that its experts are added in
another order). What an arm costs is what it reads ABOVE THE CONTROL, paired chunk by chunk; the ± is one standard error over the chunks. --pair prints one arm against
another, and how much of the other's excess KLD it saves, with the 95 % interval of a bootstrap over the chunks. --size: the directory whose *.gguf an arm's size is.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def mean(v: np.ndarray) -> tuple:
    return float(v.mean()), float(v.std(ddof=1) / len(v) ** 0.5)


class Arm:
    """One score.py file; ``by`` gives a value's mean over each chunk. The answers count for the end tokens only."""

    def __init__(self, path: Path) -> None:
        self.z = np.load(path)
        self.answers = self.z["group"] == "answers"
        self.chunks = np.unique(self.z["seq"][~self.answers])

    def by(self, values) -> np.ndarray:
        v = self.z[values] if isinstance(values, str) else values
        return np.array([v[self.z["seq"] == s].mean() for s in self.chunks])

    def ends(self) -> str:
        """For each end token: at how many of the places where the original wrote it the arm's first choice is still it, and its probability there."""
        out = []
        for i, token in enumerate(self.z["ends"]):
            on = self.answers & (self.z["next"] == token)
            if not on.any():
                continue
            kept = int((self.z["top"][on] == token).sum())
            out.append(f"{kept} of {int(on.sum())} at {self.z['p_end'][on, i].mean():.3f}")  # fmt: skip
        return ", ".join(out)


def saved(x: Arm, y: Arm, control: Arm) -> tuple:
    """How x's excess KLD differs from y's, %: the change and its 95 % interval."""
    c = control.by("kld")
    ex, ey = x.by("kld") - c, y.by("kld") - c
    pick = np.random.default_rng(1).integers(0, len(c), (4000, len(c)))
    low, high = np.quantile(ex[pick].mean(1) / ey[pick].mean(1) - 1, (0.025, 0.975))
    return 100 * (ex.mean() / ey.mean() - 1), 100 * float(low), 100 * float(high)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--control", default="control")
    ap.add_argument("--size", nargs="*", default=[], metavar="ARM=PATH")
    ap.add_argument("--pair", nargs="*", default=[], metavar="ARM:OTHER")
    a = ap.parse_args()
    arms = {p.stem: Arm(p) for p in sorted(a.dir.glob("*.npz")) if p.stem != "ref"}
    if a.control not in arms:
        sys.exit(f"{a.dir}: no {a.control}.npz: nothing to read an arm against")
    control = arms[a.control]
    size = {k: sum(p.stat().st_size for p in Path(v).glob("*.gguf")) / 1e9 for k, v in (s.split("=", 1) for s in a.size)}  # fmt: skip
    out = {}
    print("| arm | GB | perplexity, % | above the control, % | KLD | above the control | same first choice, % | end tokens kept |\n" + "|---" * 8 + "|")  # fmt: skip
    for k in sorted(arms, key=lambda k: (size.get(k, 0), k)):
        x = arms[k]
        same = 100 * float(x.by((x.z["top"] == x.z["top_ref"]).astype(float)).mean())
        r = out[k] = {
            "GB": size.get(k), "perplexity %": mean(100 * (x.by("nll") - x.by("nll_ref"))), "KLD": mean(x.by("kld")),
            "perplexity above the control %": mean(100 * (x.by("nll") - control.by("nll"))),
            "KLD above the control": mean(x.by("kld") - control.by("kld")), "same first choice %": same, "end tokens": x.ends(),
        }  # fmt: skip
        p, d = r["perplexity %"], r["KLD"]
        u, e = r["perplexity above the control %"], r["KLD above the control"]
        above = ("", "") if x is control else (f"{u[0]:+.2f} ± {u[1]:.2f}", f"{e[0]:+.4f} ± {e[1]:.4f}")  # fmt: skip
        gb = f"{size[k]:.1f}" if k in size else ""
        print(f"| {k} | {gb} | {p[0]:+.2f} ± {p[1]:.2f} | {above[0]} | {d[0]:.4f} | {above[1]} | {same:.1f} | {r['end tokens']} |")  # fmt: skip
    for pair in a.pair:
        x, y = (arms[k] for k in pair.split(":"))
        p = mean(100 * (x.by("nll") - y.by("nll")))
        d = mean(x.by("kld") - y.by("kld"))
        s = saved(x, y, control)
        out[pair] = {"perplexity %": p, "KLD": d, "excess, change %": s}
        print(f"\n{pair}: perplexity {p[0]:+.2f} ± {p[1]:.2f} %, KLD {d[0]:+.4f} ± {d[1]:.4f}, excess over the control {s[0]:+.0f} % ({s[1]:+.0f} to {s[2]:+.0f})")  # fmt: skip
    (a.dir / "table.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
