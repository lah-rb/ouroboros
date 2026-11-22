#!/usr/bin/env python3
"""The data behind the p31h chains demo (PROCEDURE §31g; the operator, 2026-11-20: "I am genuinely supprised that there
was any difference in the names supplied past three declared since the picture should look similar to the ones it
named before. Can you mock up a small demo showing several best and worst case chains with pretty printed prompts?").

What it writes (demo.jsonl, one JSON object a line):

  meta     the models, the forms, what the page is
  grid     greedy right / stop / invented by the sample's minerals (n) and the names declared (k), each model and form,
           from the §31g checks' rows on file (bench/xml10/rl_preflight*_<label>.<form>.jsonl): the read the question
           turns on -- at a fixed n the names past three are close to the names at one and two; the pooled figure
           mixed sample sizes. With it the notes: a right answer is any mineral still due, and over a sample's steps
           the right answers are mostly ONE mineral named again (the steps right against the distinct minerals named)
  sample   one probe sample (the §31f tuples, the leader twice each other mineral, 8 bands a mineral): its minerals
           in the declared order with their elements and own bands, its bands with their owners, and for each form
           one step a count of names declared, k = 0 ... n -- the prompt as sent (the gold names declared) and each
           model's greedy answer and 8 samples at temperature 1, every answer classed (a mineral still due / the
           stop / one already declared / a mineral not in the sample / not a pool mineral) and, when it is a pool
           mineral, given its elements and how many of its eight strongest bands sit on a band of the block the
           declared minerals do not own (a look-alike reads high); and the declared chain as each model ran it on
           its own names (chain_scaling --declared's rows), and the fresh assign chain as each ran it on its own
           names and its own assignments (chain_scaling's rows). Each step 1 <= k < n also carries the CLEARED ask:
           the block without the bands the first k minerals own, no name listed, slot 1 blank (multi_rows' remainder
           row -- what the fresh chain asks after a perfect assignment), with the same answers
  grid     also `cleared`: the same grid on the cleared asks, by the minerals removed; and `chain`: the share of a
           sample's minerals the fresh chain names on its own (chain_scaling's rows, 8 bands a mineral)

  grid     also `versus`: each model against the base on the same asks, paired by ask (the first name on the whole
           block at two to seven minerals -- §31m's F3 -- and at four to seven; the cleared asks with two and more
           left, and with the last one left); `bands`: the bands a block of each size shows; `facies`: the first name
           right on §31m's held-out rocks (facies_probe's rows), by the form

r66 = p31l-c7-xml11-r66-s2a (§31m: the diff to 50 visits a mineral and 100,000 facies first-name rows over r64's held
end, annealed; no RL) is asked the same steps (the operator, 2026-11-22: "Can you work the r66 result into the p31h
chains demo?"); the ten samples stay the ones chosen on r62.

The samples: at five and at seven minerals, the tuples r62 names most and fewest of over k = 0 ... n - 1 with LIBS
(greedy, the rows on file), ties broken by the tuple's number; three best and three worst at five, two and two at seven.

  ./.venv/bin/python p31h_demo/precompute.py --sample --device cuda:0     # the 8 samples a step (bf16; minutes);
                                                                          # only the prompts samples.json lacks (--fresh: all)
  ./.venv/bin/python p31h_demo/precompute.py                              # demo.jsonl from the rows + samples.json
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

MODELS = [("r61", "p31g-s2a", "p31g-c7-xml10-r61-s2a", "the base (no RL)"), ("r62", "p31h-s3", "p31h-c7-xml10-r62-s3", "direct GRPO over r61"),
          ("r63", "p31i-s3", "p31i-c7-xml10-r63-s3", "r62 repeated, another seed"),
          ("r66", "p31l-s2a", "p31l-c7-xml11-r66-s2a", "the facies rows + the diff to 50 visits (§31m, no RL)")]  # fmt: skip
BASE = "r61"  # the model the others are read against, paired by ask
PICKED_ON = "r62"  # the ten samples are chosen on this model's rows (the page's question was r62's): a model added later never moves them
FORMS = ("libs", "raman")
PICK = {5: (3, 3), 7: (2, 2)}  # n: (best, worst)
K_SAMPLES, TEMP, TOP, TOL = 8, 1.0, 8, 2.0
B10 = os.path.join(ROOT, "bench", "xml10")


# ── pure helpers (tested) ────────────────────────────────────────────
def classify(answer: str, declared: list[str], due: list[str], stop: str, hit, pool: set) -> str:
    """due / stop / repeat / invented (a pool mineral not in the sample) / unknown (not a pool mineral) / empty."""
    if answer == stop:
        return "stop"
    if not answer:
        return "empty"
    if any(hit(answer, m) for m in due):
        return "due"
    if any(hit(answer, m) for m in declared):
        return "repeat"
    return "invented" if lookup(answer, {m: m for m in pool}) else "unknown"


def lookup(answer: str, lower: dict) -> str | None:
    """The pool mineral an answer names: the whole answer, or what stands before its first comma or bracket (a
    completion that runs on: "Goldschmidtite, a ...")."""
    a = answer.strip().lower()
    return lower.get(a) or lower.get(re.split(r"[,(]", a)[0].strip())


def overlap(ref: list[float], bands: list[int], tol: float = TOL) -> int:
    """How many of the reference positions sit within `tol` of one of `bands`."""
    return sum(any(abs(p - b) <= tol for b in bands) for p in ref)


def strongest(peaks: list, k: int = TOP) -> list[float]:
    return [float(p) for p, _ in sorted(peaks, key=lambda x: (-x[1], x[0]))[:k]]


def pick(scores: dict[int, int], best: int, worst: int) -> tuple[list[int], list[int]]:
    """(the `best` tuples with the highest score, the `worst` with the lowest), ties by the tuple's number."""
    order = sorted(scores, key=lambda t: (-scores[t], t))
    low = sorted(scores, key=lambda t: (scores[t], t))
    return order[:best], [t for t in low if t not in order[:best]][:worst]


def tally(names: list[str]) -> list[tuple[str, int]]:
    """[(answer, times)] most frequent first, then by name."""
    c = collections.Counter(names)
    return sorted(c.items(), key=lambda x: (-x[1], x[0]))


def due_named(answers: list[str], names: list[str], hit) -> list[int | None]:
    """For each step k (names[:k] declared, answers[k] the answer): the place in the declared order of the mineral
    still due that the answer names, or None."""
    return [next((i for i in range(k, len(names)) if hit(a, names[i])), None) for k, a in enumerate(answers[: len(names)])]


def distinct_due(answers: list[str], names: list[str], hit) -> tuple[int, int]:
    """(the steps whose answer names a mineral still due, the DISTINCT minerals those answers name). One mineral named
    at every step it is still due scores a step each time and a mineral once."""
    got = due_named(answers, names, hit)
    return sum(i is not None for i in got), len({i for i in got if i is not None})


def chain_classes(model_names: list[str], names: list[str], pool: set, hit) -> list[dict]:
    """A chain's own names in order, each classed: a mineral of the sample not named before (due), a name given before
    (repeat), a pool mineral not in the sample (invented), or not a pool mineral (unknown)."""
    got, seen = [], []
    for a in model_names:
        if any(hit(a, x) for x in seen):
            cls = "repeat"
        elif any(hit(a, m) for m in names):
            cls = "due"
        else:
            cls = "invented" if lookup(a, {m: m for m in pool}) else "unknown"
        got.append({"name": a, "cls": cls})
        seen.append(a)
    return got


RIGHT = lambda r: r["greedy_class"] == "missing"  # noqa: E731  the greedy answer names a mineral still due / still in the block
READS = {  # a paired read: which rows (the whole block / the cleared asks) and which of them, by the key (form, t, n, k) and the row
    "first": ("whole", lambda k, r: r["cat"] == "first"),  # the first name on the whole block, two to seven minerals (§31m's F3)
    "crowded": ("whole", lambda k, r: r["cat"] == "first" and k[2] >= 4),  # the same at four to seven
    "more_left": ("cleared", lambda k, r: r["cat"] == "remainder" and k[2] >= 4 and k[3] <= k[2] - 2),  # cleared, two and more left
    "last": ("cleared", lambda k, r: r["cat"] == "remainder" and k[2] >= 4 and k[3] == k[2] - 1),  # cleared, the last one left
}


def against(base: dict, other: dict, keep, right=RIGHT) -> list | None:
    """Two models on the same asks ({key: row} each; `keep(key, row)` picks the asks): [the base's rate, the other's,
    the other less the base, low, high (95 %, paired by ask), the asks both hold]; None under two such asks."""
    import element_removal as ER

    a, b = ({k: r for k, r in rows.items() if keep(k, r)} for rows in (base, other))
    v = ER.versus(a, b, lambda r: float(right(r)))
    return [*(round(x, 6) for x in v[:5]), v[5]] if v else None  # six places: the page rounds once, to a tenth of a point


def pairs(whole: dict, cleared: dict, base: str = BASE, reads: dict = READS) -> dict:
    """{model: {form: {read: against(the base, the model)}}} for every model but the base."""
    rows = {"whole": whole, "cleared": cleared}
    return {m: {f: {name: against(rows[w][base], rows[w][m], lambda k, r, f=f, keep=keep: k[0] == f and keep(k, r)) for name, (w, keep) in reads.items()} for f in FORMS}
            for m in whole if m != base}  # fmt: skip


def band_span(rows: dict) -> dict:
    """{form: {n: [the fewest bands a whole block of n minerals shows, the most]}} over the first-name rows."""
    v: dict = collections.defaultdict(list)
    for (form, _, n, _), r in rows.items():
        if r["cat"] == "first":
            v[(form, n)].append(r["n_bands"])
    return {f: {n: [min(x), max(x)] for (ff, n), x in sorted(v.items()) if ff == f} for f in FORMS}


def facies_rates(rows: list[dict]) -> dict:
    """{form: [the first name right, the asks]} of a model's facies-probe rows (§31m: held-out rock compositions)."""
    out = {f: [0, 0] for f in FORMS}
    for r in rows:
        c = out["libs" if r["libs"] else "raman"]
        c[0] += bool(r["right"])
        c[1] += 1
    return out


# ── the rows on file ─────────────────────────────────────────────────
_ROWS: dict = {}


def _rows(label: str) -> list[dict]:
    import multi_rows as MR

    if label not in _ROWS:
        _ROWS[label] = MR.unique_rows([json.loads(x) for f in FORMS for p in sorted(glob.glob(os.path.join(B10, f"rl_preflight*_{label}.{f}.jsonl"))) for x in open(p)])
    return _ROWS[label]


def rows_on_file(label: str) -> dict:
    """{(form, t, n, k): row} for the whole block: nothing declared (k = 0), k names declared, every name declared (the stop row)."""
    return {(r["form"], r["t"], r["n"], r["k"]): r for r in _rows(label) if r["cat"] in ("first", "declared", "stop")}


def cleared_on_file(label: str) -> dict:
    """{(form, t, n, j): row} for the cleared block asked fresh: the first j minerals' bands removed (the remainder
    row); j = 0 is the whole block's first name."""
    return {(r["form"], r["t"], r["n"], r["k"]): r for r in _rows(label) if r["cat"] in ("first", "remainder")}


def grid(by_model: dict) -> dict:
    """{model: {form: {n: {k: [right, stop, invented, rows, a name already declared]}}}} over the name-due rows (greedy)."""
    out: dict = {}
    for m, rows in by_model.items():
        cell: dict = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
        for (form, _, n, k), r in rows.items():
            if r["cat"] == "stop":
                continue
            c = cell[(form, n, k)]
            c[0] += r["greedy_class"] == "missing"
            c[1] += r["greedy_class"] == "stop"
            c[2] += r["greedy_class"] == "outsider"
            c[3] += 1
            c[4] += r["greedy_class"] == "repeat"
        out[m] = {f: {n: {k: cell[(f, n, k)] for k in range(n)} for n in range(2, 8)} for f in FORMS}
    return out


# ── the samples ──────────────────────────────────────────────────────
def build_samples(chosen: dict[int, tuple[list[int], list[int]]]):
    """[(n, t, rank, the tuple, {form: (sample, names, prompts, cleared)})] for the chosen tuples, and the pool (records,
    peaks). cleared = {j: (prompt, the bands kept, the minerals still in them)} as multi_rows builds the remainder row."""
    import chain_scaling as CS
    import multi_rows as MR
    import probe_xml7 as p7

    p7.FORMAT = "xml8"
    ts, by, peaks, levels = CS.pool_and_tuples(CS.SEED, 100)
    out = []
    for n, (best, worst) in chosen.items():
        for rank, tt in (("best", best), ("worst", worst)):
            for t in tt:
                forms = {}
                for form in FORMS:
                    s = CS.mix_sample(ts[t][:n], by, peaks, MR.CAP, form)
                    names = p7.gold_order(s)
                    el = p7.x4.elements_of(s) if form == "libs" else None
                    cleared = {}
                    for j in range(1, n):
                        keep, still = MR.remainder_keep(s, names, j)
                        if len(keep) >= MR.MIN_BANDS and still:
                            cleared[j] = (p7.slot_prompt8(p7.remainder_sample(s, keep), [], MR.elements_left(s, names[:j]) if form == "libs" else None), keep, still)
                    forms[form] = (s, names, [p7.slot_prompt8(s, names[:k], el) for k in range(n + 1)], cleared)
                out.append((n, t, rank, ts[t], forms))
    return out, by, peaks


def choose(r62: dict) -> dict[int, tuple[list[int], list[int]]]:
    chosen = {}
    for n, (b, w) in PICK.items():
        scores = collections.Counter()
        for (form, t, nn, k), r in r62.items():
            if form == "libs" and nn == n and r["cat"] != "stop":
                scores[t] += r["greedy_class"] == "missing"
        chosen[n] = pick({t: scores[t] for t in sorted({t for (f, t, nn, _) in r62 if f == "libs" and nn == n})}, b, w)
    return chosen


def sample_answers(args) -> int:
    """The greedy answer and K_SAMPLES samples of every model on every step's prompt of the chosen samples -> samples.json."""
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    chosen = choose(rows_on_file(next(lab for key, lab, _, _ in MODELS if key == PICKED_ON)))
    samples, _, _ = build_samples(chosen)
    every = [(n, t, form, k, p) for n, t, _, _, forms in samples for form in FORMS for k, p in enumerate(forms[form][2])]
    every += [(n, t, form, f"c{j}", c[0]) for n, t, _, _, forms in samples for form in FORMS for j, c in sorted(forms[form][3].items())]
    path = os.path.join(HERE, "samples.json")
    had = json.load(open(path)) if os.path.exists(path) and not args.fresh else None
    if had and {int(n): (v[0], v[1]) for n, v in had["chosen"].items()} != chosen:
        had = None  # drawn for another choice of samples
    out: dict = {key: dict(had["answers"].get(key, {})) if had else {} for key, _, _, _ in MODELS}
    for key, _, name, _ in MODELS:
        prompts = [x for x in every if f"{x[0]}|{x[1]}|{x[2]}|{x[3]}" not in out[key]]
        if not prompts:
            continue
        sampler = pk.Sampler(registry.resolve(registry.load(), name), args.device)
        P = [p for *_, p in prompts]
        greedy = [p7.parse_slot(g) for g in sampler.greedy(P, p7.MAX_NEW["slot"], 32)]
        drawn = [[p7.parse_slot(x) for x in S] for S in sampler.sample(P, K_SAMPLES, TEMP, p7.MAX_NEW["slot"], 12)]
        out[key].update({f"{n}|{t}|{form}|{k}": {"greedy": g, "samples": d} for (n, t, form, k, _), g, d in zip(prompts, greedy, drawn)})
        print(f"{key}: {len(P)} prompts run, {len(out[key])} on file", flush=True)
        del sampler
        import torch

        torch.cuda.empty_cache()
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        json.dump({"chosen": {str(n): v for n, v in chosen.items()}, "k_samples": K_SAMPLES, "temperature": TEMP, "answers": out}, fh, ensure_ascii=False)
    os.replace(path + ".tmp", path)
    print(f"-> {path}")
    return 0


def notes(by_model: dict, by: dict, peaks: dict, lower: dict, cleared: dict | None = None) -> dict:
    """{model: {form: ...}} over the name-due rows of samples of four to seven minerals (greedy, the rows on file): of
    the right answers, the share naming the strongest mineral still due and the share repeating the answer of the step
    before; of the right and of the invented names, the mean number of their TOP strongest bands on a band the declared
    minerals do not own, and the share whose elements all stand in the sample's set; and by the sample's size
    ("distinct": {n: [mean steps right, mean DISTINCT minerals named over the steps, share of samples with none,
    share with exactly one]}; "ever": {n: [the share of samples in which the mineral at each place of the declared order
    is named at some step]}). With `cleared` ({model: cleared_on_file}): "cleared": {n: [mean steps right, mean
    distinct minerals named]} over the cleared asks j = 0 ... n - 1 (the gold minerals removed, a perfect assignment)."""
    import chain_scaling as CS
    import multi_rows as MR
    import probe_steps as ps
    import probe_xml7 as p7

    ts = CS.pool_and_tuples(CS.SEED, 100)[0]
    cache: dict = {}

    def sample(t, n, form):
        if (t, n, form) not in cache:
            s = CS.mix_sample(ts[t][:n], by, peaks, MR.CAP, form)
            cache[(t, n, form)] = (s, p7.gold_order(s))
        return cache[(t, n, form)]

    out: dict = {}
    for key, rows in by_model.items():
        out[key] = {}
        for form in FORMS:
            a = collections.defaultdict(list)
            prev: dict = {}
            greedy: dict = collections.defaultdict(dict)
            for (f, t, n, k), r in sorted(rows.items()):
                if f != form or n < 4 or r["cat"] == "stop":
                    continue
                s, names = sample(t, n, form)
                idx = {m: i for i, (m, _) in enumerate(s.phases)}
                gone = {idx[m] for m in names[:k]}
                free = [b for b, _, o in s.bands if not (set(o) & gone)]
                line = set(p7.x4.elements_of(s).split())
                ans, m = r["greedy"], lookup(r["greedy"], lower)
                greedy[(t, n)][k] = ans
                kind = {"missing": "right", "outsider": "invented"}.get(r["greedy_class"])
                if kind and m:
                    a[kind + "_bands"].append(overlap(strongest(peaks[m]), free))
                    a[kind + "_elements"].append(set(ps.cx.record_elements(by[m]).split()) <= line)
                if kind == "right":
                    a["next"].append(p7.hit(ans, names[k]))
                    if k > 0 and (t, n) in prev:
                        a["same"].append(prev[(t, n)] == ans.strip().lower())
                prev[(t, n)] = ans.strip().lower()
            mean = lambda v: round(sum(v) / len(v), 3) if v else None  # noqa: E731
            by_n: dict = collections.defaultdict(list)
            for (t, n), g in greedy.items():
                if len(g) == n:  # every step of the sample on file
                    got = due_named([g[k] for k in range(n)], sample(t, n, form)[1], p7.hit)
                    by_n[n].append((sum(i is not None for i in got), {i for i in got if i is not None}))
            dist = {n: [mean([x for x, _ in v]), mean([len(d) for _, d in v]), mean([len(d) == 0 for _, d in v]), mean([len(d) == 1 for _, d in v])] for n, v in sorted(by_n.items())}
            ever = {n: [mean([j in d for _, d in v]) for j in range(n)] for n, v in sorted(by_n.items())}
            chain: dict = collections.defaultdict(list)
            for (f, t, n, j), r in (cleared or {}).get(key, {}).items():
                if f == form and n >= 4:
                    chain[(t, n)].append(next((m for m in r["phases"][j:] if p7.hit(r["greedy"], m)), None) if r["greedy_class"] == "missing" else None)
            clr: dict = collections.defaultdict(list)
            for (t, n), got in chain.items():
                clr[n].append((sum(m is not None for m in got), len({m for m in got if m is not None})))
            clr = {n: [mean([x for x, _ in v]), mean([d for _, d in v])] for n, v in sorted(clr.items())}
            out[key][form] = {"right": len(a["next"]), "next": mean(a["next"]), "same": mean(a["same"]), "invented": len(a["invented_bands"]), "distinct": dist, "ever": ever, "cleared": clr,
                              **{k: mean(a[k]) for k in ("right_bands", "right_elements", "invented_bands", "invented_elements")}}  # fmt: skip
    return out


def as_run(label: str) -> dict:
    """{(form, the tuple's first n names): the declared chain's row} at 8 bands a mineral."""
    out = {}
    for f in FORMS:
        p = os.path.join(B10, f"chain_scaling_declared_{label}.{f}.jsonl")
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                if r["cap"] == "8 a phase" or r["n"] <= 2:
                    out[(f, tuple(r["names"]))] = r
    return out


def fresh_run(label: str) -> dict:
    """{(form, the names): the fresh assign chain's row} at 8 bands a mineral (own names, own assignments)."""
    out = {}
    for f in FORMS:
        p = os.path.join(B10, f"chain_scaling_{label}.{f}.jsonl")
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                if r.get("kind") == "chain" and (r["cap"] == "8 a phase" or r["n"] <= 2):
                    out[(f, tuple(r["names"]))] = r
    return out


def chain_shares(fresh: dict) -> dict:
    """{form: {n: [the mean share of a sample's minerals the fresh chain names, the mean names not in the sample]}}."""
    v: dict = collections.defaultdict(list)
    for (form, names), r in fresh.items():
        v[(form, len(names))].append((r["share"], r["extra"]))
    return {f: {n: [round(sum(a for a, _ in x) / len(x), 4), round(sum(b for _, b in x) / len(x), 3)] for (ff, n), x in sorted(v.items()) if ff == f} for f in FORMS}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true", help="run the models on the chosen samples' prompts (bf16) and write samples.json")
    ap.add_argument("--fresh", action="store_true", help="with --sample: run every prompt again (default: only those samples.json lacks)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=os.path.join(HERE, "demo.jsonl"))
    args = ap.parse_args()
    if args.sample:
        return sample_answers(args)
    import probe_steps as ps
    import probe_xml7 as p7

    by_model = {key: rows_on_file(label) for key, label, _, _ in MODELS}
    S = json.load(open(os.path.join(HERE, "samples.json")))
    chosen = {int(n): (v[0], v[1]) for n, v in S["chosen"].items()}
    assert chosen == choose(by_model[PICKED_ON]), "samples.json was drawn for another choice of samples: rerun --sample"
    samples, by, peaks = build_samples(chosen)
    pool = {m.lower() for m in by}
    lower = {m.lower(): m for m in by}
    runs = {key: as_run(label) for key, label, _, _ in MODELS}
    fresh = {key: fresh_run(label) for key, label, _, _ in MODELS}
    by_cleared = {key: cleared_on_file(label) for key, label, _, _ in MODELS}
    import element_removal as ER
    import facies as F
    import facies_probe as FP

    facies = {key: facies_rates(rows) for key, label, _, _ in MODELS for rows in [ER.read_jsonl(FP.rows_path(label))] if rows}
    lines = [{"type": "meta", "models": [{"key": k, "label": lab, "name": nm, "what": w} for k, lab, nm, w in MODELS], "forms": list(FORMS), "k_samples": S["k_samples"],
              "temperature": S["temperature"], "top": TOP, "tol": TOL, "stop": p7.STOP, "mark": "\u0000", "base": BASE, "picked_on": PICKED_ON, "facies_cap": F.CAP},
             {"type": "grid", "grid": grid(by_model), "cleared": grid(by_cleared), "notes": notes(by_model, by, peaks, lower, by_cleared),
              "chain": {key: chain_shares(fresh[key]) for key, _, _, _ in MODELS}, "versus": pairs(by_model, by_cleared), "bands": band_span(by_model[BASE]), "facies": facies}]  # fmt: skip

    differ = 0

    def answer(a: str, declared, due, free: list[int]) -> dict:
        cls = classify(a, declared, due, p7.STOP, p7.hit, pool)
        d = {"name": a, "cls": cls}
        m = lookup(a, lower)
        if m and cls != "stop":
            d["elements"] = ps.cx.record_elements(by[m])
            d["on_free"] = overlap(strongest(peaks[m]), free)
        return d

    for n, t, rank, tup, forms in samples:
        rec = {"type": "sample", "id": f"n{n}-t{t}", "n": n, "t": t, "rank": rank, "forms": {}}
        for form in FORMS:
            s, names, prompts, cleared = forms[form]
            idx = {m: i for i, (m, _) in enumerate(s.phases)}
            bands = sorted(((b, round(r, 4), sorted(o)) for b, r, o in s.bands), key=lambda x: x[0])
            minerals = [{"name": m, "elements": dict(s.phases)[m], "own": sum(o == [idx[m]] for _, _, o in bands), "any": sum(idx[m] in o for _, _, o in bands),
                         "top_rel": round(max(r for _, r, o in bands if idx[m] in o), 3), "phase": idx[m], "leader": m == tup[0], "ref": strongest(peaks[m])} for m in names]  # fmt: skip
            steps, refs = [], {}
            for k, prompt in enumerate(prompts):
                declared, due = names[:k], names[k:]
                gone = {idx[m] for m in declared}
                free = [b for b, _, o in bands if not (set(o) & gone)]
                step = {"k": k, "declared": declared, "due": due, "free": len(free), "prompt": prompt, "answers": {}}
                for key, _, _, _ in MODELS:
                    a = S["answers"][key][f"{n}|{t}|{form}|{k}"]
                    row = by_model[key][(form, t, n, k)]
                    differ += row["greedy"] != a["greedy"]  # a bf16 near-tie can turn with the batch: the row on file is the page's greedy (the grid's)
                    g = answer(row["greedy"], declared, due, free)
                    drawn = [dict(answer(nm, declared, due, free), times=c) for nm, c in tally(a["samples"])]
                    step["answers"][key] = {"greedy": g, "samples": drawn}
                    for x in [g] + drawn:
                        m = lookup(x["name"], lower)
                        if m and m not in names:
                            refs[m] = strongest(peaks[m])
                if k in cleared and all((form, t, n, k) in by_cleared[key] for key, _, _, _ in MODELS):
                    cprompt, keep, still = cleared[k]
                    assert sorted(keep) == sorted(free), "the cleared block is the bands no declared mineral owns"
                    c = {"prompt": cprompt, "left": still, "bands": len(keep), "answers": {}}
                    for key, _, _, _ in MODELS:
                        a = S["answers"][key][f"{n}|{t}|{form}|c{k}"]
                        row = by_cleared[key][(form, t, n, k)]
                        differ += row["greedy"] != a["greedy"]
                        g = answer(row["greedy"], declared, still, free)
                        drawn = [dict(answer(nm, declared, still, free), times=cn) for nm, cn in tally(a["samples"])]
                        c["answers"][key] = {"greedy": g, "samples": drawn}
                        for x in [g] + drawn:
                            m = lookup(x["name"], lower)
                            if m and m not in names:
                                refs[m] = strongest(peaks[m])
                    step["cleared"] = c
                steps.append(step)
            chain, own = {}, {}
            for key, _, _, _ in MODELS:
                r = runs[key].get((form, tuple(tup[:n])))
                if r is not None:
                    chain[key] = {"names": chain_classes(r["model_names"], names, pool, p7.hit), "ended": r["ended"], "found": r["found"]}
                r = fresh[key].get((form, tuple(tup[:n])))
                if r is not None:
                    own[key] = {"names": chain_classes(r["model_names"], names, pool, p7.hit), "ended": r["ended"], "found": r["found"]}

            def cleared_score(key):  # the cleared asks j = 0 ... n - 1 (j = 0 the whole block's first name): steps right, distinct minerals
                got = [next((m for m in st["due"] if p7.hit(a["name"], m)), None) if a["cls"] == "due" else None
                       for st in steps[:-1] for a in [(st["cleared"] if st["k"] else st)["answers"][key]["greedy"] if (st["k"] == 0 or "cleared" in st) else {"cls": "none", "name": ""}]]  # fmt: skip
                return sum(m is not None for m in got), len({m for m in got if m is not None})

            rec["forms"][form] = {"elements": p7.x4.elements_of(s) if form == "libs" else None, "minerals": minerals, "bands": bands, "steps": steps, "refs": refs, "as_run": chain,
                                  "fresh_run": own, "score_cleared": {key: cleared_score(key)[0] for key, _, _, _ in MODELS}, "distinct_cleared": {key: cleared_score(key)[1] for key, _, _, _ in MODELS},
                                  "score": {key: sum(st["answers"][key]["greedy"]["cls"] == "due" for st in steps[:-1]) for key, _, _, _ in MODELS},
                                  "distinct": {key: distinct_due([st["answers"][key]["greedy"]["name"] for st in steps[:-1]], names, p7.hit)[1] for key, _, _, _ in MODELS}}  # fmt: skip
        lines.append(rec)
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        for x in lines:
            fh.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.replace(args.out + ".tmp", args.out)
    print(f"{len(lines) - 2} samples -> {args.out} ({os.path.getsize(args.out) / 1e3:.0f} kB); the greedy of this run differs from the rows on file on {differ} step answers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
