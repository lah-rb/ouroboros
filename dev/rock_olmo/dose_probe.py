#!/usr/bin/env python3
"""The dose probe's pairs (PROCEDURE §31d): each staged mineral with PARTNERS unstaged partners it was never trained
with, and CONTROL pairs of two unstaged minerals -- the designed pair list `probe_xml7.py --pairs-file` runs the
mixture set over (every share: the staged mineral is the slot-1 phase at 0.9 / 0.75 and at half the ties, the
partner at 0.25 / 0.10).

The partners and the controls are drawn from minerals in the staged minerals' own eligibility band of the base corpus
(the flat part of §31c's curve) that the staged corpus leaves alone, and no pair appears in the base's or the staged
corpus's trained pairs: a record's phase-1 exposure is the only thing the design moves.

  ./.venv/bin/python dose_probe.py --plan ~/corpora/rock-olmo-training/v7/stage2a10d_plan.json \\
      --trained bench/xml9/train_pairs_a9.json --out bench/xml10/dose_probe_pairs.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PARTNERS = 6
CONTROL = 200
SEED = 20261111


def design(staged: dict[str, int], unstaged: list[str], trained: set, partners: int, control: int, seed: int) -> list[list]:
    """[[a, b, group]]: group "dose" = (a staged mineral, an unstaged partner), "control" = two unstaged minerals; no
    pair twice, none in `trained`."""
    rng = random.Random(f"dose-probe|{seed}")
    out, seen = [], set()
    for m in sorted(staged):
        cands = [u for u in unstaged if frozenset((m, u)) not in trained]
        for u in rng.sample(cands, min(partners, len(cands))):
            seen.add(frozenset((m, u)))
            out.append([m, u, "dose"])
    n = 0
    for _ in range(200 * control):
        if n >= control:
            break
        a, b = rng.sample(unstaged, 2)
        p = frozenset((a, b))
        if p in trained or p in seen:
            continue
        seen.add(p)
        out.append([a, b, "control"])
        n += 1
    return out


def main(argv=None) -> int:
    import corpus_staged as S
    import probe_libs as pl
    import probe_mixtures as pm
    import train_pairs as tp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--trained", required=True, help="the base corpora's trained pairs (train_pairs.py)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    plan = json.load(open(os.path.expanduser(args.plan)))
    staged = {m: v["level"] for m, v in plan["minerals"].items()}
    counts, _, _ = S.base_index(plan["base"])
    mpool, _, _ = pm.load_pool(pl.RECORDS)
    lo, hi = plan["eligible"]
    unstaged = sorted(m for m in mpool if m not in staged and lo <= counts.get(m, 0) <= hi)
    trained = set(tp.load(args.trained))
    pairs = design(staged, unstaged, trained, PARTNERS, CONTROL, SEED)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    json.dump({"plan": args.plan, "partners_a_staged_mineral": PARTNERS, "seed": SEED, "unstaged_pool": len(unstaged),
               "levels": {m: staged[m] for m in sorted(staged)}, "pairs": pairs}, open(tmp, "w"), indent=0)  # fmt: skip
    os.replace(tmp, args.out)
    print(f"{sum(g == 'dose' for *_, g in pairs)} dose pairs over {len(staged)} staged minerals, {sum(g == 'control' for *_, g in pairs)} control pairs; unstaged pool {len(unstaged)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
