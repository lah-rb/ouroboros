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
import collections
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


def trained_staged_pairs(plan: dict, root: str) -> collections.Counter:
    """{frozenset(a, b): samples} the staged corpus trained: the two-phase samples of two staged minerals in the
    quarters' rows (`root`_q1 ...), a sample once."""
    import train_pairs as tp

    staged, pairs = plan["minerals"], collections.Counter()
    for q in range(1, plan["quarters"] + 1):
        seen = set()
        with open(os.path.join(f"{root}_q{q}", "docs", "xml_fim.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                sk = None if r.get("val") else tp.stem_kind(r["ex_id"])
                if not sk or sk[0] in seen:
                    continue
                seen.add(sk[0])
                ph = r["phases"]
                if len(ph) == 2 and ph[0] in staged and ph[1] in staged:
                    pairs[frozenset(ph)] += 1
    return pairs


def both_staged(staged: dict[str, int], trained, n_trained: int, seed: int) -> list[list]:
    """[[a, b, group]] over pairs of two staged minerals, the lower level first (the name breaking ties): every pair
    the staged corpus never trained ("untrained"), and `n_trained` it did, drawn at random ("trained") -- §31e's
    probe of today's weights: what the assignment and the chain do when both phases are staged."""
    order = sorted(staged, key=lambda m: (staged[m], m))
    un, tr = [], []
    for i, a in enumerate(order):
        for b in order[i + 1 :]:
            (tr if frozenset((a, b)) in trained else un).append([a, b])
    rng = random.Random(f"both-staged|{seed}")
    return [[a, b, "untrained"] for a, b in un] + [[a, b, "trained"] for a, b in sorted(rng.sample(tr, min(n_trained, len(tr))))]


def main(argv=None) -> int:
    import corpus_staged as S
    import probe_libs as pl
    import probe_mixtures as pm
    import train_pairs as tp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--trained", default="", help="the base corpora's trained pairs (train_pairs.py); the dose pairs need it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--both-staged", action="store_true", help="§31e: the pairs of two staged minerals instead -- every untrained one and --n-trained trained ones")
    ap.add_argument("--n-trained", type=int, default=200)
    args = ap.parse_args(argv)
    plan = json.load(open(os.path.expanduser(args.plan)))
    staged = {m: v["level"] for m, v in plan["minerals"].items()}
    if args.both_staged:
        root = os.path.expanduser(args.plan)[: -len("_plan.json")]
        pairs = both_staged(staged, trained_staged_pairs(plan, root), args.n_trained, SEED)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump({"plan": args.plan, "seed": SEED, "levels": {m: staged[m] for m in sorted(staged)}, "pairs": pairs}, open(args.out + ".tmp", "w"), indent=0)
        os.replace(args.out + ".tmp", args.out)
        print(f"{sum(g == 'untrained' for *_, g in pairs)} untrained pairs of two staged minerals, {sum(g == 'trained' for *_, g in pairs)} trained ones")
        return 0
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
