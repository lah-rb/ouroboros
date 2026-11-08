"""The pass@8 readout by pair class x elements coverage (§30g's mechanism read, §30i's S2 bar): for the + row LIBS pairs,
the + row Raman pairs, the twins (gold stop) and the twin pairs, each item classed by whether the run sampled its pair
(rl_flips.pair_class) and by whether the minor phase's elements hide inside the first's -- "covered": the twin's
major-only elements line and the pair's union line are the same line, so only the bands can decide; "extra": the pair's
line shows an element the twin's does not. r53 learned "no unexplained element -> stop" from the extra-element twins
(PROCEDURE §30g Result); r54 trains twins on covered pairs only.

    ./.venv/bin/python rl_coverage.py --run ~/models/rock-olmo/<run>/run.json --base p30b-s2a --new p30i-s3 [--out bench/xml8/report_coverage_p30i.md]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus_xml as cx  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_passk as PK  # noqa: E402
import rl_flips as F  # noqa: E402

POOLS = (("+ row LIBS", lambda k: k[0] == "plus" and k[6]), ("+ row Raman", lambda k: k[0] == "plus" and not k[6]),
         ("twins (gold stop)", lambda k: k[0] == "twins" and k[1] == "twin"), ("twin pairs (gold 2nd)", lambda k: k[0] == "twins" and k[1] == "pair"))


def elements(records: str = pl.RECORDS) -> dict[str, set]:
    trained, untouched, _ = pl.load(records)
    return {r.species: set(cx.record_elements(r).split()) for r in list(trained) + list(untouched)}


def coverage(key: tuple, EL: dict) -> str:
    """'covered' when the pair member that is not `first` has its elements within first's; 'extra' otherwise; '?' off the pool."""
    a, b, first = key[4], key[5], key[7]
    minor = b if first == a else a
    if first not in EL or minor not in EL:
        return "?"
    return "covered" if EL[minor] <= EL[first] else "extra"


def table(B: dict, N: dict, keys: list, classes: dict, EL: dict, min_n: int = 3) -> list[dict]:
    """Rows of {pool, class, coverage, n, base_right, base_stop, new_right, new_stop, fixed, broken} (percentages)."""
    gc = lambda r: PK.classify(r["greedy"], r["gold_second"], r["first"])  # noqa: E731
    out = []
    for name, sel in POOLS:
        g = collections.defaultdict(list)
        for k in keys:
            if sel(k):
                g[(classes[k], coverage(k, EL))].append(k)
        for (c, cov), kk in sorted(g.items()):
            if len(kk) < min_n:
                continue
            n = len(kk)
            out.append({"pool": name, "class": c, "coverage": cov, "n": n,
                        "base_right": 100 * sum(B[k]["greedy_right"] for k in kk) / n, "base_stop": 100 * sum(gc(B[k]) == "stop" for k in kk) / n,
                        "new_right": 100 * sum(N[k]["greedy_right"] for k in kk) / n, "new_stop": 100 * sum(gc(N[k]) == "stop" for k in kk) / n,
                        "fixed": sum((not B[k]["greedy_right"]) and N[k]["greedy_right"] for k in kk),
                        "broken": sum(B[k]["greedy_right"] and not N[k]["greedy_right"] for k in kk)})  # fmt: skip
    return out


def render(rows: list[dict], base: str, new: str) -> str:
    L = [f"| pool | pair class | elements | n | {base} right / stop | {new} right / stop | fixed / broken |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['pool']} | {r['class']} | {r['coverage']} | {r['n']} | {r['base_right']:.1f} / {r['base_stop']:.1f} | "
                 f"{r['new_right']:.1f} / {r['new_stop']:.1f} | {r['fixed']} / {r['broken']} |")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the run.json whose stream classes the pairs (sampled / trained, never sampled / held-out / absent)")
    ap.add_argument("--base", required=True, help="the base's passk label, e.g. p30b-s2a")
    ap.add_argument("--new", required=True, help="the endpoint's passk label")
    ap.add_argument("--bench", default=os.path.join(HERE, "bench", "xml8"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run = json.load(open(os.path.expanduser(args.run)))
    rp = F.replay(run)
    B = F.passk_rows(os.path.join(args.bench, f"passk_{args.base}_s1.jsonl"))
    N = F.passk_rows(os.path.join(args.bench, f"passk_{args.new}_s1.jsonl"))
    keys = sorted(set(B) & set(N))
    classes = {k: F.pair_class(k[4], k[5], rp["trained"], rp["held"], rp["sampled"]) for k in keys}
    rows = table(B, N, keys, classes, elements())
    text = (f"# {args.new} against {args.base} by pair class x elements coverage (rl_coverage.py; the stream of {os.path.basename(os.path.dirname(args.run))} replayed)\n\n"
            "covered = the minor's elements within the first's (the twin's and the pair's elements lines are identical; the bands must decide); "
            "extra = the pair's line shows an element the twin's does not. Percentages are of the greedy answer; stop = the greedy answer was the stop.\n\n" + render(rows, args.base, args.new) + "\n")
    if args.out:
        open(args.out, "w").write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
