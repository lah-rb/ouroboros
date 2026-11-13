#!/usr/bin/env python3
"""Where a two-phase fresh assign chain falls short after its first name (PROCEDURE §31e; the operator, 2026-11-13:
"Is the chain mostly lagging from few bands being left over?"), from chain files on record -- no model run.

A chain names the first phase on the whole block, writes its bands, and code removes them; the second name is asked
fresh on what is left. For every two-phase chain this reads, against the gold owners (the probe's samples rebuilt
from the pair list -- the rows carry no positions -- and matched to the rows in file order):

  the tree      the first name right; its assignment whole (exactly its own bands); what is left -- under the floor
                (the chain ends there, no second name asked), exactly the other phase's own bands, short of them (the
                first phase took some), or with first-phase bands still in it; the second name right, wrong, a stop, a
                name its own assignment did not bear out (gated), or none
  the size      the second name right by how many bands were left, where what is left is exactly the other phase's
  alone         the same minerals named alone (the pair's end points: one mineral, all of its bands), by band count

by who leads and who follows: a staged mineral or an unstaged one (the plan's levels).

  ./.venv/bin/python chain_lag.py --plan ~/corpora/rock-olmo-training/v7/stage2a10d_plan.json --pairs-file bench/xml10/dose_probe_pairs.json \\
      --chains bench/xml10/dose_chain_p31d-s2a.jsonl bench/xml10/dose_chain_p31b-s2a.jsonl --out bench/xml10/report_chain_lag_p31d.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics as st

FLOOR = 2  # the sets' minor floor: a later phase is asked only on this many bands or more
SIZES = ((2, 2), (3, 3), (4, 4), (5, 6), (7, 99))


def norm(s) -> str:
    return str(s or "").strip().lower()


def classify(r: dict, positions: list[int], owners: list[frozenset], lead: int, floor: int = FLOOR) -> dict:
    """One two-phase chain against the gold owners: `lead` the index of the gold first phase (the row's first gold name)."""
    gold = r["gold"]
    other = 1 - lead
    names, groups = r.get("model_names") or [], r.get("groups") or []
    own = {b for b, o in zip(positions, owners) if lead in o}
    theirs = {b for b, o in zip(positions, owners) if o == frozenset({other})}
    out = {"first": bool(names) and norm(names[0]) == norm(gold[0]), "n_theirs": len(theirs), "every": bool(r.get("model_every"))}
    if not out["first"]:
        return out | {"end": "the first name wrong"}
    g0 = set(groups[0]) if groups else set()
    left = [b for b in positions if b not in g0]
    out |= {"whole": g0 == own, "n_left": len(left),
            "left": "under the floor" if len(left) < floor else "exactly the other phase's" if set(left) == theirs
            else "short of the other phase's" if set(left) < theirs else "first-phase bands still in it"}  # fmt: skip
    if not g0:
        return out | {"end": "the first assignment empty or unparsed"}
    if len(left) < floor:
        return out | {"end": "too few bands left: no second name asked"}
    if len(names) >= 2:
        return out | {"end": "the second name right" if norm(names[1]) == norm(gold[1]) else "the second name wrong"}
    if r.get("assign_failed") == "gated":
        return out | {"end": "the second name not borne out by its own assignment (gated)"}
    return out | {"end": "the stop after the first phase" if r.get("model_stop") else "no second name (none, or the first repeated)"}


def rows_with_blocks(pairs_file: str, chain_path: str) -> list[tuple[dict, list[int], list[frozenset], object]]:
    """[(row, positions, owners, sample)] for a chain file run over `pairs_file` with the readout's flags (seed 1)."""
    import probe_steps as ps

    realmix = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json")
    items = [it for it in ps.build({"mixture"}, ps.pl.RECORDS, realmix, seed=1, scale=1.0, floor=True, libs_all=True, minor_floor=2, pairs_file=pairs_file)
             if it["cond"] != "lookup" and it["sample"].bands]  # fmt: skip
    rows = [json.loads(line) for line in open(chain_path)]
    assert len(rows) == len(items) and all(it["gold"] == r["gold"] and it["sub"] == r["sub"] for it, r in zip(items, rows)), chain_path
    out = []
    for it, r in zip(items, rows):
        bands = sorted(it["sample"].bands, key=lambda x: x[0])
        out.append((r, [b for b, _, _ in bands], [frozenset(o) for _, _, o in bands], it["sample"]))
    return out


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def share(rs: list[dict], f) -> float | None:
    return st.fmean(float(bool(f(c))) for c in rs) if rs else None


def tables(cls: list[dict]) -> dict:
    """The tree and the size table over classified chains."""
    n = len(cls)
    first = [c for c in cls if c["first"]]
    asked = [c for c in first if c["end"].startswith("the second name") or c["end"].startswith("the stop") or c["end"].startswith("no second")]
    clean = [c for c in first if c.get("left") == "exactly the other phase's"]
    return {"n": n, "first": share(cls, lambda c: c["first"]), "whole": share(first, lambda c: c.get("whole")),
            "left": {k: v / len(first) for k, v in collections.Counter(c.get("left") for c in first).items()} if first else {},
            "ends": {k: v / n for k, v in collections.Counter(c["end"] for c in cls).items()} if n else {},
            "asked": len(asked) / n if n else None, "second_given_asked": share(asked, lambda c: c["end"] == "the second name right"),
            "every": share(cls, lambda c: c["every"]),
            "by_size": [{"lo": lo, "hi": hi, "n": len(v), "right": share(v, lambda c: c["end"] == "the second name right")}
                        for lo, hi in SIZES for v in [[c for c in clean if lo <= c["n_left"] <= hi]]],
            "clean": {"n": len(clean), "right": share(clean, lambda c: c["end"] == "the second name right")}}  # fmt: skip


def report(plan: dict, pairs_file: str, chains: list[str]) -> str:
    staged = plan["minerals"]
    kind = lambda m: "staged" if m in staged else "unstaged"  # noqa: E731
    L = ["# Where the two-phase chain falls short after its first name (§31e)", "",
         f"The fresh assign chain over `{pairs_file}`; a class is who leads → who follows (staged: one of the plan's {len(staged)} minerals). Rates in %.", ""]
    for path in chains:
        data = rows_with_blocks(pairs_file, path)
        model = data[0][0].get("model") or os.path.basename(path)
        by: dict = collections.defaultdict(list)
        alone: dict = collections.defaultdict(list)
        for r, positions, owners, s in data:
            names = [n for n, _ in s.phases]
            if r["gold_n"] == 2:
                lead = names.index(r["gold"][0])
                by[f"{kind(r['gold'][0])} → {kind(r['gold'][1])}"].append(classify(r, positions, owners, lead) | {"sub": r["sub"], "share": r.get("share")})
            elif r["gold_n"] == 1:
                alone[kind(r["gold"][0])].append((len(positions), bool(r.get("model_first_ok"))))
        L += [f"## {model}", ""]
        order = sorted(by, key=lambda k: -len(by[k]))
        T = {k: tables(by[k]) for k in order}
        L += ["| who leads → who follows | chains | first name right | its assignment whole | every phase named |", "|---|---|---|---|---|"]
        L += [f"| {k} | {T[k]['n']} | {pct(T[k]['first'])} | {pct(T[k]['whole'])} | {pct(T[k]['every'])} |" for k in order]
        ends = sorted({e for k in order for e in T[k]["ends"]}, key=lambda e: -sum(T[k]["ends"].get(e, 0) for k in order))
        L += ["", "Where the chain ended, share of all chains of the class:", "", "| outcome | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
        L += [f"| {e} | " + " | ".join(pct(T[k]["ends"].get(e, 0.0)) for k in order) + " |" for e in ends]
        lefts = ["exactly the other phase's", "short of the other phase's", "first-phase bands still in it", "under the floor"]
        L += ["", "What the first assignment left, share of the chains whose first name was right:", "", "| what was left | " + " | ".join(order) + " |", "|---|" + "---|" * len(order)]
        L += [f"| {x} | " + " | ".join(pct(T[k]["left"].get(x, 0.0)) for k in order) + " |" for x in lefts]
        L += ["", "The second name right where what was left is exactly the other phase's own bands, by how many:", "",
              "| bands left | " + " | ".join(f"{k}: chains | right" for k in order) + " |", "|---|" + "---|---|" * len(order)]
        for i, (lo, hi) in enumerate(SIZES):
            L.append(f"| {lo if lo == hi else f'{lo} – {hi}' if hi < 99 else f'{lo} or more'} | " + " | ".join(f"{T[k]['by_size'][i]['n']} | {pct(T[k]['by_size'][i]['right'])}" for k in order) + " |")
        L.append("| all | " + " | ".join(f"{T[k]['clean']['n']} | {pct(T[k]['clean']['right'])}" for k in order) + " |")
        size_name = lambda lo, hi: str(lo) if lo == hi else f"{lo} – {hi}" if hi < 99 else f"{lo} +"  # noqa: E731
        L += ["", "The same by the sample's form and by the leader's share (what was left exactly the other phase's): chains, the second name right:", "",
              "| class | split | all | " + " | ".join(size_name(lo, hi) + " bands" for lo, hi in SIZES) + " |", "|---|---|---|" + "---|" * len(SIZES)]
        for k in order:
            clean = [c for c in by[k] if c["first"] and c.get("left") == "exactly the other phase's"]
            splits = [(f"form: {sub}", [c for c in clean if c["sub"] == sub]) for sub in sorted({c["sub"] for c in clean})]
            splits += [(f"leader's share {sh:g}", [c for c in clean if c["share"] is not None and abs(max(c["share"], 1 - c["share"]) - sh) < 1e-6]) for sh in (0.9, 0.75, 0.5)]
            for name, v in splits:
                ok = lambda w: f"{pct(share(w, lambda c: c['end'] == 'the second name right'))} ({len(w)})"  # noqa: E731
                L.append(f"| {k} | {name} | {ok(v)} | " + " | ".join(ok([c for c in v if lo <= c["n_left"] <= hi]) for lo, hi in SIZES) + " |")
        L += ["", "The first name right and every phase named by the leader's share:", "", "| class | " + " | ".join(f"{sh:g}: first · every" for sh in (0.9, 0.75, 0.5)) + " |", "|---|---|---|---|"]
        for k in order:
            cells = []
            for sh in (0.9, 0.75, 0.5):
                v = [c for c in by[k] if c["share"] is not None and abs(max(c["share"], 1 - c["share"]) - sh) < 1e-6]
                cells.append(f"{pct(share(v, lambda c: c['first']))} · {pct(share(v, lambda c: c['every']))} ({len(v)})")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        if alone:
            L += ["", "The same minerals alone (a pair's end point: one mineral, all of its bands), the name right:", "", "| | chains | right | by bands: " + " | ".join(
                f"{lo if lo == hi else f'{lo} – {hi}' if hi < 99 else f'{lo} +'}" for lo, hi in SIZES) + " |", "|---|---|---|" + "---|" * len(SIZES)]
            for k in sorted(alone):
                v = alone[k]
                cells = []
                for lo, hi in SIZES:
                    w = [ok for nb, ok in v if lo <= nb <= hi]
                    cells.append(f"{pct(st.fmean(w)) if w else '–'} ({len(w)})")
                L.append(f"| {k} | {len(v)} | {pct(st.fmean(ok for _, ok in v))} | " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--pairs-file", required=True)
    ap.add_argument("--chains", nargs="+", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    text = report(json.load(open(os.path.expanduser(a.plan))), a.pairs_file, a.chains)
    if a.out:
        with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(a.out + ".tmp", a.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
