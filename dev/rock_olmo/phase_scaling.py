#!/usr/bin/env python3
"""Does the first name hold as more minerals are mixed in (PROCEDURE §31e; the operator, 2026-11-14: "Can you run a
quick check on scaling against the number of pairs? Does the first name hold with a mix of 3,4 or 5 bands/elements
sets mixed?").

A quick check, inference only. Tuples of five distinct minerals are drawn from the probe pool (half the leaders staged
minerals of the flat build, half not); a tuple's n-phase sample is its first n minerals mixed, so the leader and every
earlier phase are the same as n grows. Each sample is built as the standard sets build a mixture (every spectrum
scaled to its strongest band, weighted by its share, bands within the merge tolerance merged, the strongest kept,
bands under 3 % of the strongest dropped), under

  shares   twice  the leader twice each other mineral (2 : 1 : 1 ...), so every added mineral is as strong against
                  the leader as the last -- the registered scheme
           0.6    the leader 0.6 of the sample, the others the rest in equal parts (each added mineral weaker)
           equal  1 / n each
  bands    16     the trained block size (the corpus shows a mixture 6 - 18)  8 a phase   8 x n (24 / 32 / 40 past two)
  form     Raman only; with LIBS (the lines of every mineral, the model's own read as the elements line)

and only the chain's first step is asked: the name, slot 1 on the whole block. The corpus trains the first name on
one, two and three phases (208,532 / 76,167 / 7,988 rows in the base corpus) and never on four or five.

  S1  THE FIRST NAME HOLDS at n phases if, with the leader twice each other mineral and 16 bands, the leader is named
      first within 5 points of the two-phase rate on the same tuples; else THE FIRST NAME FALLS. Read for n = 3, 4, 5
      in each form.

  ./.venv/bin/python phase_scaling.py --run --model p31f-c7-xml10-r60-s2a --label p31f-s2a --device 0 --port 8171
  ./.venv/bin/python phase_scaling.py --label p31f-s2a --out bench/xml10/report_phase_scaling_p31f.md
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random

import el_drop as ed

HERE = os.path.dirname(os.path.abspath(__file__))
B10 = os.path.join(HERE, "bench", "xml10")
PLAN = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2a10e_plan.json")
N_MAX, TUPLES, SEED = 5, 400, 1
LEAD, REL_FLOOR, HOLD = 0.6, 0.03, 0.05
SCHEMES, CAPS, FORMS = ("twice", "0.6", "equal"), ("16", "8 a phase"), ("raman", "libs")
F = frozenset


def shares(n: int, scheme: str) -> list[float]:
    if n == 1:
        return [1.0]
    if scheme == "twice":
        return [2.0 / (n + 1)] + [1.0 / (n + 1)] * (n - 1)
    if scheme in ("linear", "log"):  # the share against the place: both fall to zero one place past the last
        w = [float(n - i) for i in range(n)] if scheme == "linear" else [math.log((n + 1) / (i + 1)) for i in range(n)]
        return [x / sum(w) for x in w]
    return [LEAD] + [(1.0 - LEAD) / (n - 1)] * (n - 1) if scheme == "0.6" else [1.0 / n] * n


def cap_of(n: int, cap: str) -> int:
    return 16 if cap == "16" else 8 * n


def mix_n(peaks: list, weights: list[float], tol: float) -> list[tuple[float, float, frozenset]]:
    """probe_mixtures.mix_spectrum for any number of components: [(position, intensity, the components' indices)]
    strongest first -- each spectrum scaled to its strongest band = 100 and weighted; a band within `tol` of another
    component's merges into the stronger (intensities summed); bands of one component never merge."""
    items = []
    for i, (pk, w) in enumerate(zip(peaks, weights)):
        if w <= 0:
            continue
        top = max(r for _, r in pk)
        items += [(float(p), w * 100.0 * r / top, i) for p, r in pk]
    items.sort(key=lambda x: (-x[1], x[0]))
    merged: list[list] = []
    for p, r, i in items:
        for m in merged:
            if i not in m[2] and abs(m[0] - p) <= tol:
                m[1] += r
                m[2] = m[2] | {i}
                break
        else:
            merged.append([p, r, F({i})])
    merged.sort(key=lambda m: (-m[1], m[0]))
    return [(p, r, s) for p, r, s in merged]


def shown(spec: list[tuple[float, float, frozenset]], cap: int, rel_floor: float = REL_FLOOR) -> list[tuple[float, float, frozenset]]:
    """The strongest `cap` bands, those under `rel_floor` of the strongest dropped (a lab unit's read)."""
    kept = spec[:cap]
    top = max(r for _, r, _ in kept)
    return [(p, r, s) for p, r, s in kept if r / top >= rel_floor]


def draw(pool: list[str], staged: set, n: int = TUPLES, seed: int = SEED) -> list[list[str]]:
    """`n` tuples of N_MAX distinct minerals: the leaders distinct, half of them staged; the rest from the whole pool."""
    rng = random.Random(seed)
    st_, un = sorted(m for m in pool if m in staged), sorted(m for m in pool if m not in staged)
    leaders = rng.sample(st_, n // 2) + rng.sample(un, n - n // 2)
    return [[lead] + rng.sample([m for m in sorted(pool) if m != lead], N_MAX - 1) for lead in leaders]


def holds(diff: tuple) -> str:
    """S1's registered rule on the paired difference (n phases less two phases)."""
    return "no read" if diff[0] is None else "THE FIRST NAME HOLDS" if diff[0] >= -HOLD - 1e-9 else "THE FIRST NAME FALLS"


def designs() -> list[tuple[int, str, str]]:
    """(n, scheme, cap) once each: one phase has no scheme, and at two phases the two caps are the same block."""
    out = [(1, SCHEMES[0], c) for c in CAPS] + [(2, s, "16") for s in SCHEMES]
    return out + [(n, s, c) for n in range(3, N_MAX + 1) for s in SCHEMES for c in CAPS]


# ── the samples ──────────────────────────────────────────────────────
def tuples(seed: int = SEED, n_tuples: int = TUPLES):
    """(the tuples, the pool's records, its peaks, the staged minerals)."""
    import probe_mixtures as pm
    import probe_steps as ps

    by, peaks, _ = pm.load_pool(ps.pl.RECORDS)
    staged = set(json.load(open(PLAN))["minerals"])
    return draw(sorted(by), staged, n_tuples, seed), by, peaks, staged


def tuple_pairs(ts: list[list[str]]) -> list[list[str]]:
    """Every pair of minerals that share a tuple (a later build keeps them untrained with --forbid)."""
    return [list(p) for p in sorted({tuple(sorted((a, b))) for t in ts for i, a in enumerate(t) for b in t[i + 1:]})]


def build(seed: int = SEED, n_tuples: int = TUPLES) -> list[dict]:
    import probe_mixtures as pm
    import probe_steps as ps

    ts, by, peaks, staged = tuples(seed, n_tuples)
    items = []
    for t, names in enumerate(ts):
        for n, scheme, cap in designs():
            spec = shown(mix_n([peaks[m] for m in names[:n]], shares(n, scheme), pm.MERGE_TOL), cap_of(n, cap))
            phases = [(m, ps.cx.record_elements(by[m])) for m in names[:n]]
            for form in FORMS:
                s = ps.ordered(ps.px._sample([(p, r) for p, r, _ in spec], [o for _, _, o in spec], phases, rel=True, kind="mix" if n > 1 else "single"))
                if form == "libs":
                    s.libs = (list(ps.cr._peaks_at("".join(by[m].formula for m in names[:n]), ps.cx.LIBS_T)), ps.cx.LIBS_T)
                items.append({"t": t, "n": n, "scheme": scheme, "cap": cap, "form": form, "names": names[:n], "staged": names[0] in staged, "sample": s,
                              "elements": sorted({e for _, els in phases for e in els.split()})})  # every mineral's, whether or not its bands are shown
    return items


# ── the ask (inference) ──────────────────────────────────────────────
def run(args) -> int:
    import probe_steps as ps
    import probe_xml7 as p7
    import quantize_q8 as q8
    import registry

    p7.FORMAT = "xml8"
    items = build()
    backend = p7.Server(str(q8.gguf_path(registry.resolve(registry.load(), args.model))), args.device, args.port, log=args.server_log)
    gen = p7.make_gen(backend)
    try:
        withl = [it for it in items if it["form"] == "libs"]
        for it, g in zip(withl, gen([p7.read_prompt(it["sample"]) for it in withl], "read")):
            it["read"] = ps.parse_elements(p7.clean(g))
        prompts = [p7.slot_prompt8(it["sample"], [], it.get("read") or None) for it in items]
        answers = [p7.parse_slot(g) for g in gen(prompts, "slot")]
    finally:
        failed = backend.failed
        backend.close()
    out = args.rows or os.path.join(B10, f"phase_scaling_{args.label}.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for it, a in zip(items, answers):
            s, names = it["sample"], it["names"]
            named = bool(a) and a != p7.STOP
            where = next((i for i, m in enumerate(names) if named and p7.hit(a, m)), None)
            fh.write(json.dumps({"probe": "t", "i": it["t"], "gold": [None, names[0]], "n": it["n"], "scheme": it["scheme"], "cap": it["cap"], "form": it["form"], "names": names,
                                 "staged": it["staged"], "n_bands": len(s.bands), "visible": len(s.phases), "own": [sum(o == F({i}) for _, _, o in s.bands) for i in range(len(s.phases))],
                                 "answer": a, "leader": where == 0, "any": where is not None, "which": where, "strongest": named and p7.slot_right(s, [], a),
                                 "stop": a == p7.STOP, "read": it.get("read"), "read_exact": (sorted((it.get("read") or "").split()) == it["elements"]) if it["form"] == "libs" else None,
                                 "n_elements": len(it["elements"]), "model": args.label, "backend": "q8"}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(items)} samples ({failed} failed asks) -> {out}", flush=True)
    return 1 if failed else 0


# ── the report ───────────────────────────────────────────────────────
def pct(x, signed: bool = False) -> str:
    return ed.pct(x, signed)


def pick(rows: list[dict], **kw) -> list[dict]:
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def at(rows: list[dict], n: int, scheme: str, cap: str, form: str) -> list[dict]:
    """The rows of a design; one phase stands for both schemes and two phases for both caps."""
    return pick(rows, n=n, scheme=SCHEMES[0] if n == 1 else scheme, cap="16" if n == 2 else cap, form=form)


def mean(v) -> float | None:
    v = list(v)
    return sum(v) / len(v) if v else None


def report(label: str, rows: list[dict]) -> str:
    L = [f"# The first name against the number of minerals mixed: {label} (§31e)", "",
         f"{len({r['i'] for r in rows})} tuples of five minerals, a tuple's n-phase sample its first n; only the first name is asked. Rates in %; the paired difference is against the same tuples at two phases, the interval resampling leaders.", ""]  # fmt: skip
    for scheme, what, key in (("twice", "the leader twice each other mineral", "leader"), ("0.6", "the leader at 0.6 of the sample, the others the rest in equal parts", "leader"),
                              ("equal", "equal shares", "strongest")):
        for cap in CAPS:
            head = "the leader named first" if key == "leader" else "the strongest band's owner named first"
            L += [f"## {what}; bands shown: {cap}", "",
                  f"| phases | form | bands shown | phases with a band of their own | {head} | a mineral of the sample named first | a mineral not in it | the stop | against two phases |" + (" S1 |" if scheme == "twice" and cap == "16" else ""),
                  "|---|---|---|---|---|---|---|---|---|" + ("---|" if scheme == "twice" and cap == "16" else "")]  # fmt: skip
            for form in FORMS:
                two = [dict(r, right=r[key]) for r in at(rows, 2, scheme, cap, form)]
                for n in range(1, N_MAX + 1):
                    v = at(rows, n, scheme, cap, form)
                    d = ed.paired([dict(r, right=r[key]) for r in v], two) if n > 2 else (None, None, None, 0)
                    rule = (f" {holds(d) if n > 2 else '–'} |" if scheme == "twice" and cap == "16" else "")
                    L.append(f"| {n} | {'with LIBS' if form == 'libs' else 'Raman only'} | {mean(r['n_bands'] for r in v):.1f} | {mean(sum(o > 0 for o in r['own']) for r in v):.2f} | "
                             f"**{pct(mean(r[key] for r in v))}** | {pct(mean(r['any'] for r in v))} | {pct(mean(not r['any'] and not r['stop'] and bool(r['answer']) for r in v))} | {pct(mean(r['stop'] for r in v))} | "
                             f"{ed.diff_cell(d) if n > 2 else '–'} |" + rule)  # fmt: skip
            L.append("")
    L += ["## The leader named first by its staging (the leader twice each other mineral, 16 bands)", "", "| phases | form | a staged leader | an unstaged leader |", "|---|---|---|---|"]
    for form in FORMS:
        for n in range(1, N_MAX + 1):
            v = at(rows, n, "twice", "16", form)
            L.append(f"| {n} | {'with LIBS' if form == 'libs' else 'Raman only'} | {pct(mean(r['leader'] for r in v if r['staged']))} | {pct(mean(r['leader'] for r in v if not r['staged']))} |")
    L += ["", "## The read (with LIBS; the leader twice each other mineral, 16 bands)", "", "| phases | elements in the sample | the read exact |", "|---|---|---|"]
    for n in range(1, N_MAX + 1):
        v = at(rows, n, "twice", "16", "libs")
        L.append(f"| {n} | {mean(r['n_elements'] for r in v):.1f} | {pct(mean(r['read_exact'] for r in v))} |")
    which = collections.Counter((r["n"], r["which"]) for r in at(rows, N_MAX, "equal", "16", "libs") if r["which"] is not None)
    if which:
        tot = sum(which.values())
        L += ["", f"At {N_MAX} phases in equal shares (16 bands, with LIBS) the mineral named, by its place in the tuple: " + ", ".join(f"{i + 1}: {pct(which[(N_MAX, i)] / tot)}" for i in range(N_MAX)) + "."]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="ask the first names (inference); without it, the report from the rows")
    ap.add_argument("--model", help="a registry name (--run)")
    ap.add_argument("--label", default="p31f-s2a")
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=8171)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--rows", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--pairs-out", default="", help='write the pairs that share a tuple ({"pairs": [...]}) and stop')
    args = ap.parse_args()
    if args.pairs_out:
        pairs = tuple_pairs(tuples()[0])
        with open(args.pairs_out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"pairs": pairs, "about": "the pairs of minerals that share a tuple of the phase-scaling check (§31e)"}, fh, ensure_ascii=False)
        os.replace(args.pairs_out + ".tmp", args.pairs_out)
        print(f"{len(pairs)} pairs -> {args.pairs_out}")
        return 0
    if args.run:
        return run(args)
    path = args.rows or os.path.join(B10, f"phase_scaling_{args.label}.jsonl")
    text = report(args.label, [json.loads(line) for line in open(path)])
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
