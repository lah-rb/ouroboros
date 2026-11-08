#!/usr/bin/env python3
"""An RL endpoint against its base, item by item (§30f; operator, 2026-11-07: "the RL stage interacted with recall.
Sometimes with positive results correcting the p30 lineage missed, other times creating a miss where it was
previously correct"): which prompts flipped, whether the new answer was already among the base's own samples
(sharpening) or not, and whether the prompt's species pair was one the RL run sampled, never sampled, held out,
or absent from the corpus.

    ./.venv/bin/python rl_flips.py --run ~/models/rock-olmo/p30e-c7-xml8-r52-s3/run.json --base p30b-s2a --new p30e-s3 [--base p30-s2a --new p30f-s3]

`train_grpo.Stream` is deterministic (the seed, the weights, the batch), so a run's prompt stream replays from its
run.json without the model: `replay` returns how often each species pair and each single species was drawn. The
pass@8 files (`bench/xml8/passk_<label>_s1.jsonl`) and the lineage matrix (`bench/lineage/matrix_<label>_s1.jsonl`)
score the same prompts for every model, so a base and its endpoint pair up item by item.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STOP = "<|extra_id_0|>"
CLASSES = ("sampled", "trained, never sampled", "held-out", "absent")


def pairs_of(phases) -> set[frozenset]:
    return {frozenset((a, b)) for i, a in enumerate(phases) for b in phases[i + 1 :]}


def row_pairs(r: dict) -> set[frozenset]:
    """The pairs a row is about: its `pair` when it carries one (a corpus twin names one phase but belongs to a pair)."""
    return pairs_of(r.get("pair") or r["phases"])


def pair_sets(train: dict, held: dict) -> tuple[set, set, set]:
    """(trained pairs, held-out pairs, trained singles) from train_grpo's row dicts; a pair seen in any trained row
    counts as trained."""
    trained, heldp, singles = set(), set(), set()
    for rows in train.values():
        for r in rows:
            trained |= row_pairs(r)
            if len(r["phases"]) == 1 and not r.get("pair"):
                singles.add(r["phases"][0])
    for rows in held.values():
        for r in rows:
            heldp |= row_pairs(r)
    return trained, heldp - trained, singles


def step_counts(run: dict) -> list[int] | None:
    """The prompts each step drew, from the run's train.jsonl (`n_prompts`; the batch where a row lacks it) -- a §30i
    run with --drop-unanimous tops the batch up, so its draws a step vary; None without a train.jsonl."""
    p = os.path.join(os.path.expanduser(run.get("out") or ""), "train.jsonl")
    if not run.get("out") or not os.path.isfile(p):
        return None
    out = [int(d.get("n_prompts") or run["batch"]) for d in (json.loads(l) for l in open(p)) if d.get("step", 0) >= 1 and "reward" in d]
    return out or None


def sampled_from(stream, steps: int, batch: int, counts: list[int] | None = None):
    """Replay a stream: (Counter of pairs drawn, Counter of singles drawn, Counter of categories drawn); `counts` = the
    prompts drawn each step when they varied, else `batch` for `steps` steps."""
    pairs: collections.Counter = collections.Counter()
    singles: collections.Counter = collections.Counter()
    cats: collections.Counter = collections.Counter()
    for n in counts if counts is not None else [batch] * steps:
        for r in stream.draw(n):
            cats[r["category"]] += 1
            if len(r["phases"]) == 1 and not r.get("pair"):
                singles[r["phases"][0]] += 1
            for p in row_pairs(r):
                pairs[p] += 1
    return pairs, singles, cats


def replay(run: dict) -> dict:
    """A run.json -> the pair classes and the replayed draws: {trained, held, singles, sampled, sampled_singles, cats}.
    The population and the stream come from train_grpo's own builders, so a run replays whatever its design was."""
    import train_grpo as T

    train, held, _ = T.population(run)
    trained, heldp, singles = pair_sets(train, held)
    stream = T.make_stream(run, train, run["weights"])
    pairs, ssingles, cats = sampled_from(stream, run["steps"], run["batch"], step_counts(run))
    return {"trained": trained, "held": heldp, "singles": singles, "sampled": pairs, "sampled_singles": ssingles, "cats": cats}


def pair_class(a: str, b: str, trained: set, held: set, sampled: collections.Counter) -> str:
    p = frozenset((a, b))
    if p in trained:
        return "sampled" if sampled.get(p, 0) else "trained, never sampled"
    return "held-out" if p in held else "absent"


def flips(base: dict, new: dict, keys, right=lambda r: bool(r["ok"])) -> dict:
    """Items by what happened between the base and the endpoint: fixed (base wrong -> right), broken (right -> wrong),
    both, neither -- as lists of keys."""
    out = {"fixed": [], "broken": [], "both": [], "neither": []}
    for k in keys:
        b, n = right(base[k]), right(new[k])
        out["fixed" if (not b and n) else "broken" if (b and not n) else "both" if b else "neither"].append(k)
    return out


def sharpening(base: dict, new: dict, f: dict) -> dict:
    """On pass@8 rows: of the fixed items, how many the base's own samples already answered right (and the base's
    mean sample-right on them); of the broken items, how many the endpoint's samples still answer right."""
    fx, br = f["fixed"], f["broken"]
    return {
        "fixed_in_base_samples": sum(base[k]["pass_k"] > 0 for k in fx),
        "fixed_base_mean_right": sum(base[k]["mean_right"] for k in fx) / len(fx) if fx else None,
        "broken_in_new_samples": sum(new[k]["pass_k"] > 0 for k in br),
        "broken_new_mean_right": sum(new[k]["mean_right"] for k in br) / len(br) if br else None,
    }


def passk_rows(path: str) -> dict:
    R = [json.loads(x) for x in open(path)]
    return {(r["pop"], r["cond"], r["sub"], str(r.get("share")), r["a"], r["b"], bool(r["libs"]), r["first"]): r for r in R}


def matrix_rows(path: str) -> dict:
    R = [json.loads(x) for x in open(path)]
    return {(r["key"], r["ask"]): r for r in R}


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:5.1f}" if d else "    -"


def report(run: dict, base_label: str, new_label: str, bench: Path) -> str:
    rp = replay(run)
    trained, held, sampled = rp["trained"], rp["held"], rp["sampled"]
    cov = sum(1 for p in trained if sampled[p])
    lines = [f"## {base_label} -> {new_label}",
             f"the stream replayed: {dict(rp['cats'])} prompts; {cov} of {len(trained)} trained pairs sampled ({100 * cov / max(len(trained), 1):.1f} %), "
             f"{sum(sampled[p] for p in trained) / max(cov, 1):.2f} visits each; {sum(1 for s in rp['singles'] if rp['sampled_singles'][s])} of {len(rp['singles'])} trained singles", ""]
    gr = lambda r: bool(r["greedy_right"])  # noqa: E731
    B, N = passk_rows(str(bench / "xml8" / f"passk_{base_label}_s1.jsonl")), passk_rows(str(bench / "xml8" / f"passk_{new_label}_s1.jsonl"))
    keys = sorted(set(B) & set(N))
    pools = {"+ row LIBS pairs": [k for k in keys if k[0] == "plus" and k[6]], "+ row Raman pairs": [k for k in keys if k[0] == "plus" and not k[6]],
             "twins (gold = stop)": [k for k in keys if k[0] == "twins" and k[1] == "twin"], "twin pairs (gold = the second name)": [k for k in keys if k[0] == "twins" and k[1] == "pair"]}
    lines.append("| pass@8 pool | class | n | base | new | fixed | broken | fixed already in the base's samples | base pass@8 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, ks in pools.items():
        byc: dict = collections.defaultdict(list)
        for k in ks:
            byc[pair_class(k[4], k[5], trained, held, sampled)].append(k)
        for c in ("all",) + CLASSES:
            kk = ks if c == "all" else byc.get(c, [])
            if not kk:
                continue
            f = flips(B, N, kk, gr)
            s = sharpening(B, N, f)
            lines.append(f"| {name} | {c} | {len(kk)} | {pct(sum(gr(B[k]) for k in kk), len(kk))} | {pct(sum(gr(N[k]) for k in kk), len(kk))} | {len(f['fixed'])} | {len(f['broken'])} | "
                         f"{s['fixed_in_base_samples']} / {len(f['fixed'])} | {pct(sum(B[k]['pass_k'] > 0 for k in kk), len(kk))} |")
    mb, mn = bench / "lineage" / f"matrix_{base_label}_s1.jsonl", bench / "lineage" / f"matrix_{new_label}_s1.jsonl"
    if mb.exists() and mn.exists():
        MB, MN = matrix_rows(str(mb)), matrix_rows(str(mn))
        mk = sorted(set(MB) & set(MN))
        lines += ["", "| matrix ask | n | base | new | fixed | broken |", "|---|---|---|---|---|---|"]
        for ask in ("read", "first", "second", "remainder", "stop", "species_formula", "species_elements"):
            kk = [k for k in mk if k[1] == ask]
            if not kk:
                continue
            f = flips(MB, MN, kk)
            lines.append(f"| {ask} | {len(kk)} | {pct(sum(MB[k]['ok'] for k in kk), len(kk))} | {pct(sum(MN[k]['ok'] for k in kk), len(kk))} | {len(f['fixed'])} | {len(f['broken'])} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the RL run's run.json (its corpus, weights, seed, steps, batch)")
    ap.add_argument("--base", action="append", required=True, help="a base label (its passk / matrix rows); repeat with --new in order")
    ap.add_argument("--new", action="append", required=True, help="the endpoint label read against the base in the same position")
    ap.add_argument("--bench", default=str(HERE / "bench"))
    args = ap.parse_args(argv)
    if len(args.base) != len(args.new):
        raise SystemExit("--base and --new come in pairs")
    run = json.load(open(os.path.expanduser(args.run)))
    for b, n in zip(args.base, args.new):
        print(report(run, b, n, Path(args.bench)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
