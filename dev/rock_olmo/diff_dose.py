#!/usr/bin/env python3
"""The diff's dose arm: does more exposure lift the diff row? (PROCEDURE §31l; the operator, 2026-11-21: "There is
enough here to diagnose properly. Lets build out the dose arm.")

r64's diff rows were flat by mineral, so the run could not say whether more of them would help. Here a continuation
from r64's held end lifts a few minerals and leaves the rest where they are:

  L     a twentieth of the pool, lifted as the mineral LEFT in the block (the bands the diff reads): EXTRA more rows
  N     another twentieth, lifted as the mineral NAMED (its elements are the ones asked about): EXTRA more rows
  the partners of a lifted mineral's rows are spread flat over every other mineral (a few rows each)

and five cells are read on pairs no row ever showed, before and after:

  L, N        the lifted minerals, in their lifted place
  farL, farN  as many held minerals drawn with them (the same draw: matched on the common elements and the base's
              level), in the same place -- the controls
  near        for each L mineral the held mineral whose bands are most like its own, as the mineral left: if the
              lift is a prior for the lifted minerals and not a better reading of the bands, these lose

  ./.venv/bin/python diff_dose.py --cells                      the cells and the held-out pairs -> bench/xml10/diff_dose_cells.json
  ./.venv/bin/python corpus_diff.py ... --dose bench/xml10/diff_dose_cells.json --out .../stage2a11k     the corpus, the asks, the validation sets
  ./.venv/bin/python diff_dose.py --run --model p31j-c7-xml11-r64-s2 --label p31j-s2 --device cuda:0    one model on the asks
  ./.venv/bin/python diff_dose.py --out bench/xml10/report_diff_dose.md --pre p31j-s2 --post p31k-s2 --between p31k-s2-e025,p31k-s2-e050,p31k-s2-e075
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re

import element_removal as ER

HERE = os.path.dirname(os.path.abspath(__file__))
B10 = ER.B10
CELLS_FILE = os.path.join(B10, "diff_dose_cells.json")
ASKS = os.path.join(B10, "diff_dose_asks.jsonl")
ARM = 83  # minerals a cell: a twentieth of the pool's 1,666
EXTRA = 72  # the lifted place's added rows a lifted mineral: r64's 24 and three times as many again
SPREAD = 4  # the most rows a mineral partners a lifted one in the other place (the partners spread flat)
TEST_PER = 24  # held-out pairs a cell's mineral
SEED = 20261121
FLOOR = 600  # r61's pairings: under it a mineral sits at the plan's floor
AT_FLOOR = "at the base's floor"
LEFT_CELLS, NAMED_CELLS = ("L", "near", "farL"), ("N", "farN")
CELLS = LEFT_CELLS + NAMED_CELLS
CELL_NAMES = {"L": "L: lifted as the mineral left", "near": "near: held, the bands most like an L mineral's, as the mineral left", "farL": "farL: held, as the mineral left (the control)",
              "N": "N: lifted as the mineral named", "farN": "farN: held, as the mineral named (the control)"}  # fmt: skip
CONTROL = {"L": "farL", "near": "farL", "N": "farN"}
LIFT, PRIOR, FALSE = 0.05, -0.03, -0.02  # the registered bars: the line exact against the control; the near cell against it; the false put-backs against it
CARRY, PART, FALSE_ALL = 0.13, 0.05, -0.05  # §31m, an extension for every mineral: the pooled line's rise that carries (half the arm's at 43 visits), that is a part; the false put-backs' fall


# ── pure (tested) ────────────────────────────────────────────────────
def band_overlap(a: list, b: list, top: int = 8, tol: float = 8.0) -> float:
    """How alike two minerals' band sets are: of each one's `top` strongest bands, the share within `tol` cm-1 of one
    of the other's `top` strongest -- the mean of the two directions. Peaks are (position, strength)."""
    A, B = ([p for p, _ in sorted(x, key=lambda t: -t[1])[:top]] for x in (a, b))
    if not A or not B:
        return 0.0
    hit = lambda X, Y: sum(any(abs(x - y) <= tol for y in Y) for x in X) / len(X)  # noqa: E731
    return (hit(A, B) + hit(B, A)) / 2


def held_shares(minerals: list[str], elements: dict, keys: list[str]) -> dict:
    """{element: the share of the minerals that hold it}."""
    return {e: sum(e in elements[m] for m in minerals) / max(1, len(minerals)) for e in keys}


def mismatch(cell: list[str], elements: dict, levels: dict, target: dict, floor: float) -> float:
    """How far a cell is from the pool: the largest gap between the cell's share of minerals holding a common element
    and the pool's, or between its share of minerals at the base's floor and the pool's."""
    s = held_shares(cell, elements, list(target))
    return max([abs(s[e] - target[e]) for e in target] + [abs(sum(levels.get(m, 0) < FLOOR for m in cell) / len(cell) - floor)])


def pick_cells(names: list[str], elements: dict, levels: dict, seed: int = SEED, arm: int = ARM, tries: int = 5000, common: float = 0.05) -> dict:
    """{"L", "N", "farL", "farN"}: four cells of `arm` minerals in one draw, the draw of `tries` whose worst cell is
    nearest the pool on the elements a twentieth of it and more holds and on the share at the base's floor -- and
    whose lifted cells are as near their own controls on those elements."""
    every = sorted({e for m in names for e in elements[m]})
    target = {e: v for e, v in held_shares(names, elements, every).items() if v >= common}
    floor = sum(levels.get(m, 0) < FLOOR for m in names) / len(names)
    rng, best = random.Random(seed), None
    for _ in range(tries):
        s = rng.sample(sorted(names), 4 * arm)
        cells = {k: sorted(s[i * arm : (i + 1) * arm]) for i, k in enumerate(("L", "N", "farL", "farN"))}
        twin = lambda a, b: max(abs(x - y) for x, y in zip(held_shares(cells[a], elements, list(target)).values(), held_shares(cells[b], elements, list(target)).values()))  # noqa: E731
        score = max(*(mismatch(c, elements, levels, target, floor) for c in cells.values()), twin("L", "farL"), twin("N", "farN"))
        if best is None or score < best[0]:
            best = (score, cells)
    return best[1]


def nearest(of: list[str], candidates: list[str], peaks: dict) -> dict:
    """{mineral: its nearest candidate by band_overlap}, no candidate twice: the closest pairs are matched first."""
    scored = sorted(((band_overlap(peaks[m], peaks[c]), m, c) for m in of for c in candidates), key=lambda x: (-x[0], x[1], x[2]))
    out, used = {}, set()
    for _, m, c in scored:
        if m not in out and c not in used:
            out[m] = c
            used.add(c)
    return out


def quotas(cells: dict, names: list[str], extra: int = EXTRA, spread: int = SPREAD) -> list[dict]:
    """corpus_diff's passes: the L minerals `extra` rows each as the second phase with their firsts drawn from every
    other mineral (at most `spread` each); the N minerals `extra` rows each as the first with their seconds likewise."""
    L, N = set(cells["L"]), set(cells["N"])
    return [{"tag": "L", "by": "second", "lead": {m: spread for m in names if m not in L}, "follow": {m: extra for m in names if m in L}},
            {"tag": "N", "by": "first", "lead": {m: extra for m in names if m in N}, "follow": {m: spread for m in names if m not in N}}]  # fmt: skip


def held_out_pairs(cells: dict, names: list[str], W, taken: set, seed: int = SEED, per: int = TEST_PER) -> list[list[str]]:
    """[[named, left, cell, the cell's mineral]]: `per` held-out pairs for every mineral of every cell, its partner
    drawn by the corpus's steer (W[first, second]) from the minerals of no cell. As in the corpus's plan the partners
    are spread flat -- within a cell no partner a second time until every one has had its first -- so the steer
    reorders who meets whom and does not move how often an element is put back. No pair of `taken` (frozensets), no
    pair twice."""
    import numpy as np

    rng = np.random.default_rng(seed)
    idx = {m: i for i, m in enumerate(names)}
    inside = {m for c in cells.values() for m in c}
    free = np.array([m not in inside for m in names], dtype=float)
    out, used = [], set(taken)
    for cell in (c for c in CELLS if c in cells):
        owe = free.copy()
        order = [m for _ in range(per) for m in cells[cell]]
        rng.shuffle(order)
        for m in order:
            ok = np.array([frozenset((m, x)) not in used for x in names], dtype=float) * free
            w = (W[:, idx[m]] if cell in LEFT_CELLS else W[idx[m]]) * ok
            if (w * owe).sum() <= 0:
                owe = free.copy()  # every partner this mineral may still meet has had its turn: a new round
            w = w * owe
            if w.sum() <= 0:
                continue
            j = int(rng.choice(len(names), p=w / w.sum()))
            owe[j] -= 1
            used.add(frozenset((m, names[j])))
            out.append([names[j], m, cell, m] if cell in LEFT_CELLS else [m, names[j], cell, m])
    return out


def by_mineral(rows: list[dict], num, den) -> dict:
    """{the cell's mineral: num / den summed over its asks} for the minerals whose den is not zero."""
    N, D = collections.Counter(), collections.Counter()
    for r in rows:
        N[r["mineral"]] += num(r)
        D[r["mineral"]] += den(r)
    return {m: N[m] / D[m] for m in D if D[m]}


READS = (("the line exact", lambda r: float(r["exact"]), lambda r: 1.0), ("put back when the block holds it", lambda r: len(r["back"]), lambda r: len(r["held"])),
         ("put back when it does not", lambda r: len(r["false"]), lambda r: len(r["gone"])))  # fmt: skip


def change(pre: list[dict], post: list[dict], num, den) -> tuple | None:
    """A cell before and after, paired by its minerals: (before, after, after - before, low, high, minerals)."""
    a, b = by_mineral(pre, num, den), by_mineral(post, num, den)
    d = ER.paired(a, b)
    keys = [k for k in a if k in b]
    return (sum(a[k] for k in keys) / len(keys), sum(b[k] for k in keys) / len(keys), *d) if d else None


def contrast(x: tuple | None, y: tuple | None) -> tuple | None:
    """Two cells' changes against each other (independent minerals): (x's change - y's, low, high)."""
    if not x or not y:
        return None
    se = lambda v: (v[4] - v[3]) / (2 * 1.96)  # noqa: E731
    d, h = x[2] - y[2], 1.96 * (se(x) ** 2 + se(y) ** 2) ** 0.5
    return d, d - h, d + h


def lifts(c: tuple | None, bar: float = LIFT) -> str:
    """The verdict on a lifted cell's line against its control: LIFTS at the bar or more with the interval clear of
    zero; NO LIFT when the interval lies under the bar; else UNDECIDED."""
    if c is None:
        return "–"
    return "EXPOSURE LIFTS THE ROW" if c[0] >= bar and c[1] > 0 else "NO LIFT" if c[2] < bar else "UNDECIDED"


def carries(c: tuple | None) -> str:
    """The verdict on an extension for every mineral, from the pooled line's change (before, after, change, low,
    high, minerals): CARRIES at CARRY or more with the interval clear of zero; DOES NOT CARRY when the whole interval
    lies under PART; else CARRIES IN PART."""
    if c is None:
        return "–"
    return "THE EXTENSION CARRIES" if c[2] >= CARRY and c[3] > 0 else "THE EXTENSION DOES NOT CARRY" if c[4] < PART else "THE EXTENSION CARRIES IN PART"


def under(c: tuple | None, bar: float, yes: str, no: str) -> str:
    """A fall of `bar` (negative) or more with the interval clear of zero -> yes; else no."""
    return "–" if c is None else yes if c[0] <= bar and c[2] < 0 else no


def twin_trace(rows: list[dict], twin: dict, elements: dict, stop: str) -> dict:
    """What a prior for the lifted minerals would leave on the asks of minerals that each have a lifted `twin`
    ({mineral: twin}): the answer is the line the TWIN would leave, where that is not the truth ("captured" of
    "differ"); a held element the twin lacks is missed ("missed" of "own"); an element the block does not hold is put
    back, apart for the ones the twin holds ("twin_false" of "twin_gone") and the rest ("rest_false" of "rest_gone")."""
    out: collections.Counter = collections.Counter()
    for r in rows:
        t = elements[twin[r["mineral"]]]
        line, taken, truth = ER.els(r["read"]), ER.els(r["taken"]), ER.els(r["truth"])
        wrote = set() if r["answer"] in (None, stop) else ER.els(r["answer"])
        if t & line != truth:
            out["differ"] += 1
            out["captured"] += bool(t & line) and wrote == t & line
        for e in (taken & line) - truth:
            out["twin_gone" if e in t else "rest_gone"] += 1
            out["twin_false" if e in t else "rest_false"] += e in wrote
        for e in (taken & truth) - t:
            out["own"] += 1
            out["missed"] += e not in wrote
    return dict(out)


def by_block(pre: list[dict], post: list[dict], bands: dict) -> dict:
    """{the block's size: [asks, exact before, exact after]} over the asks both reads hold (bands: {ask j: bands shown})."""
    after = {r["j"]: r for r in post}
    out: dict = collections.defaultdict(lambda: [0, 0, 0])
    for r in pre:
        if r["j"] in after and r["j"] in bands:
            c = out["two or three bands" if bands[r["j"]] <= 3 else "four or five" if bands[r["j"]] <= 5 else "six and more"]
            c[0] += 1
            c[1] += bool(r["exact"])
            c[2] += bool(after[r["j"]]["exact"])
    return dict(out)


# ── the cells ────────────────────────────────────────────────────────
def pool():
    """(names, {mineral: its elements}, r61's levels, the reference peaks)."""
    import chain_scaling as CS
    import probe_mixtures as pm
    import probe_steps as ps

    by, peaks, _ = pm.load_pool(ps.pl.RECORDS)
    levels = json.load(open(CS.LEVELS))["levels"]
    return sorted(by), {m: frozenset(ps.cx.record_elements(by[m]).split()) for m in by}, levels, peaks


def write_cells(args) -> int:
    import corpus_diff as D

    names, elements, levels, peaks = pool()
    cells = pick_cells(names, elements, levels, args.seed)
    inside = {m for c in cells.values() for m in c}
    near = nearest(cells["L"], [m for m in names if m not in inside], peaks)
    cells["near"] = sorted(near.values())
    taken = {frozenset(x[:2]) for p in args.forbid for x in json.load(open(os.path.expanduser(p)))["pairs"]}
    for line in open(ER.DIFF_CORPUS, encoding="utf-8"):  # r64's own diff rows: no test pair is one it trained
        if '"x11:diff"' in line:
            r = json.loads(line)
            if len(r["phases"]) == 2:
                taken.add(frozenset(r["phases"]))
    pairs = held_out_pairs(cells, names, D.weights(names, elements, D.LAM, D.GAM), taken, args.seed)
    every = sorted({e for m in names for e in elements[m]})
    target = {e: v for e, v in held_shares(names, elements, every).items() if v >= 0.05}
    floor = sum(levels.get(m, 0) < FLOOR for m in names) / len(names)
    balance = {k: {"worst gap to the pool": round(mismatch(c, elements, levels, target, floor), 4), AT_FLOOR: round(sum(levels.get(m, 0) < FLOOR for m in c) / len(c), 3),
                   **{e: round(v, 3) for e, v in held_shares(c, elements, ["O", "H", "Si", "Ca", "Al", "S", "Fe", "Cu"]).items()}} for k, c in cells.items()}  # fmt: skip
    balance["the pool"] = {AT_FLOOR: round(floor, 3), **{e: round(v, 3) for e, v in held_shares(names, elements, ["O", "H", "Si", "Ca", "Al", "S", "Fe", "Cu"]).items()}}
    out = {"source": "diff_dose.py --cells (PROCEDURE §31l): the dose arm's cells and their held-out pairs [named, left, cell, the cell's mineral]", "seed": args.seed, "arm": ARM,
           "per": TEST_PER, "cells": cells, "near_of": near, "near_overlap": {m: round(band_overlap(peaks[m], peaks[c]), 3) for m, c in near.items()}, "balance": balance, "pairs": pairs}  # fmt: skip
    with open(CELLS_FILE + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    os.replace(CELLS_FILE + ".tmp", CELLS_FILE)
    ov = sorted(out["near_overlap"].values())
    print(f"{ {k: len(v) for k, v in cells.items()} } minerals; {len(pairs)} held-out pairs; the near cell's band overlap min / median / max {ov[0]} / {ov[len(ov) // 2]} / {ov[-1]}; "
          f"worst gap to the pool { {k: v['worst gap to the pool'] for k, v in balance.items() if k != 'the pool'} } -> {CELLS_FILE}")
    return 0


# ── the read ─────────────────────────────────────────────────────────
def rows_path(label: str) -> str:
    return os.path.join(B10, f"diff_dose_{label}.jsonl")


def run(args) -> int:
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    asks = ER.read_jsonl(args.asks)
    path = os.path.expanduser(args.path) if args.path else registry.resolve(registry.load(), args.model)
    greedy = pk.Sampler(path, args.device).greedy([p7.fim(r["doc"]) for r in asks], p7.MAX_NEW["diff"], args.batch)
    out = args.rows or rows_path(args.label)
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for r, g in zip(asks, greedy):
            a = p7.parse_left(g, r["read"])
            fh.write(json.dumps({**{k: v for k, v in r.items() if k != "doc"}, "answer": a, **ER.score_diff(a, r, p7.STOP), "model": args.label, "backend": "bf16"}, ensure_ascii=False) + "\n")
    os.replace(out + ".tmp", out)
    print(f"{len(asks)} dose asks -> {out}", flush=True)
    return 0


# ── the report ───────────────────────────────────────────────────────
def cell_rows(label: str) -> dict:
    out: dict = collections.defaultdict(list)
    for r in ER.read_jsonl(rows_path(label)):
        out[r["cell"]].append(r)
    return out


def pct(v, signed: bool = False) -> str:
    return "–" if v is None else f"{100 * v:+.1f}" if signed else f"{100 * v:.1f}"


def span(v: tuple | None) -> str:
    return "–" if v is None else f"{pct(v[0], True)} ({pct(v[1], True)} … {pct(v[2], True)})"


def val_series(log: str) -> list[dict]:
    """A training log's eval rounds for the diff's validation sets: [{"step", <cell>: loss}]."""
    out: dict = collections.OrderedDict()
    for line in open(log, errors="replace") if os.path.exists(log) else ():
        if line.startswith("{'eval_"):
            step = re.search(r"'num_input_tokens_seen': (\d+)", line)
            for cell, loss in re.findall(r"'eval_diff_(\w+)_loss': '?([\d.]+)", line):
                out.setdefault(int(step.group(1)) // 32768 if step else len(out), {})[cell] = float(loss)
    return [{"step": k, **v} for k, v in out.items()]


def report(pre: str, post: str, between: list[str], log: str = "", flat: bool = False) -> str:
    cells = json.load(open(CELLS_FILE)) if os.path.exists(CELLS_FILE) else {}
    A = cell_rows(pre)
    L = ["# The diff's dose arm: does more exposure lift the diff row? (diff_dose.py, §31l)", "",
         f"Five cells of {ARM} minerals, {TEST_PER} held-out pairs a mineral, the diff asked on gold names after the first name of a two-phase sample (the trained row; the corpus's own mixture call). "
         "A cell is read by its minerals: a rate is a mineral's over its asks, a change is paired by mineral, an interval is 95 % over the minerals. Rates in %.", ""]  # fmt: skip
    if cells:
        L += ["## The cells against the pool", "", "| cell | minerals | at the base's floor | O | H | Si | Ca | Al | S | Fe | Cu |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in (*CELLS, "the pool"):
            b = cells["balance"].get(k)
            if b:
                L.append(f"| {CELL_NAMES.get(k, k)} | {len(cells['cells'].get(k, [])) or '1,666'} | {pct(b[AT_FLOOR])} | " + " | ".join(pct(b[e]) for e in ("O", "H", "Si", "Ca", "Al", "S", "Fe", "Cu")) + " |")
        L.append("")
    if A:
        L += [f"## Before: {pre}", "", "| cell | asks | minerals | the line exact | put back when the block holds it | when it does not | the stop said |", "|---|---|---|---|---|---|---|"]
        for k in CELLS:
            v = A.get(k, [])
            if v:
                m = lambda f, g: (lambda d: sum(d.values()) / len(d) if d else None)(by_mineral(v, f, g))  # noqa: E731
                L.append(f"| {CELL_NAMES[k]} | {len(v)} | {len({r['mineral'] for r in v})} | " + " | ".join(pct(m(f, g)) for _, f, g in READS) + f" | {pct(sum(r['stop'] for r in v) / len(v))} |")
        L.append("")
    for label in (*between, post):
        B = cell_rows(label)
        if not B:
            continue
        C = {(k, name): change(A.get(k, []), B.get(k, []), f, g) for k in CELLS for name, f, g in READS}
        every = lambda X: [r for k in CELLS for r in X.get(k, [])]  # noqa: E731
        C.update({("all", name): change(every(A), every(B), f, g) for name, f, g in READS})
        L += [f"## {label} against {pre}", "", "| cell | " + " | ".join(f"{name}: before | after | the change" for name, _, _ in READS) + " |", "|---|" + "---|---|---|" * len(READS)]
        for k in (*CELLS, "all"):
            L.append(f"| {CELL_NAMES.get(k, 'the five cells together')} | " + " | ".join("– | – | –" if not C[(k, n)] else f"{pct(C[(k, n)][0])} | {pct(C[(k, n)][1])} | {span(C[(k, n)][2:5])}" for n, _, _ in READS) + " |")
        if flat:
            if label == post:
                ex, fp = READS[0][0], READS[2][0]
                L += ["", f"**X1 — the extension for every mineral: {carries(C[('all', ex)])}** (the rule: the five cells' line exact up {pct(CARRY, True)} or more, the interval clear of zero; "
                      f"DOES NOT CARRY when the whole interval lies under {pct(PART, True)}).", "",
                      f"**X2 — the false put-backs: {under(C[('all', fp)] and C[('all', fp)][2:5], FALSE_ALL, 'FALL', 'DO NOT FALL')}** (the rule: {pct(FALSE_ALL, True)} or more, the interval clear of zero).", ""]  # fmt: skip
            L.append("")
            continue
        L += ["", "| the change against the control's | " + " | ".join(n for n, _, _ in READS) + " |", "|---|" + "---|" * len(READS)]
        for k, ctl in CONTROL.items():
            L.append(f"| {k} − {ctl} | " + " | ".join(span(contrast(C[(k, n)], C[(ctl, n)])) for n, _, _ in READS) + " |")
        if label == post:
            ex, fp = READS[0][0], READS[2][0]
            L += ["", f"**D1 — the mineral left lifted: {lifts(contrast(C[('L', ex)], C[('farL', ex)]))}** (the rule: the line exact {pct(LIFT, True)} or more over the control's change, the interval clear of zero; "
                  f"NO LIFT when the interval lies under it).", "",
                  f"**D2 — the mineral named lifted: {lifts(contrast(C[('N', ex)], C[('farN', ex)]))}** (the same rule).", "",
                  f"**D3 — a prior or a reading: {under(contrast(C[('near', ex)], C[('farL', ex)]), PRIOR, 'A PRIOR — the minerals that look like the lifted ones lose', 'NO SIGN OF A PRIOR')}** "
                  f"(the rule: the near cell's line {pct(PRIOR, True)} or worse against the control's change, the interval clear of zero).", "",
                  f"**D4 — the false put-backs: {under(contrast(C[('L', fp)], C[('farL', fp)]), FALSE, 'FALL WITH EXPOSURE', 'DO NOT FALL')}** (the rule: {pct(FALSE, True)} or more against the control's change, the interval clear of zero).",
                  ""]  # fmt: skip
        L.append("")
    if cells and A and cell_rows(post):
        import probe_xml7 as p7

        elements = pool()[1]
        twin = {near: lifted for lifted, near in cells["near_of"].items()}
        Ls = sorted(cells["cells"]["L"])
        stand_in = {m: Ls[i % len(Ls)] for i, m in enumerate(sorted(cells["cells"]["farL"]))}
        share = lambda t, a, b: ER.share_ci(t.get(a, 0), t.get(b, 0))  # noqa: E731
        L += ["## After the results: what a prior would leave on the look-alikes (a reading made after the rows; no rule was set)", "",
              "Each near mineral against the L mineral it looks like; each farL mineral against an L mineral it was not chosen for (a stand-in: the base rate). ± the 95 % half-width over the decisions.", "",
              "| read | cell | the answer is the line the lifted mineral would leave (where that is not the truth) | a held element the lifted mineral lacks is missed | "
              "an element the block does not hold is put back: one the lifted mineral holds | one it does not |", "|---|---|---|---|---|---|"]  # fmt: skip
        for label in (pre, *between, post):
            R = cell_rows(label)
            for cell, tw in (("near", twin), ("farL", stand_in)):
                if R.get(cell):
                    t = twin_trace(R[cell], tw, elements, p7.STOP)
                    L.append(f"| {label} | {cell} | {share(t, 'captured', 'differ')} | {share(t, 'missed', 'own')} | {share(t, 'twin_false', 'twin_gone')} | {share(t, 'rest_false', 'rest_gone')} |")
        bands = {r["j"]: r["doc"].count("<band") for r in ER.read_jsonl(ASKS)}
        B = cell_rows(post)
        L += ["", f"## After the results: the line exact by the block's size, {pre} → {post}", "", "| cell | two or three bands | four or five | six and more |", "|---|---|---|---|"]
        for k in CELLS:
            g = by_block(A.get(k, []), B.get(k, []), bands)
            L.append(f"| {CELL_NAMES[k]} | " + " | ".join(f"{pct(g[x][1] / g[x][0])} → {pct(g[x][2] / g[x][0])} ({g[x][0]})" if x in g else "–" for x in ("two or three bands", "four or five", "six and more")) + " |")
        L.append("")
    S = val_series(log) if log else []
    if S:
        keys = [k for k in CELLS if any(k in r for r in S)]
        L += ["## The validation loss of the held-out diff rows, by cell, over the stage", "", "| step | " + " | ".join(keys) + " | " + " | ".join(f"{k} − {c}" for k, c in CONTROL.items()) + " |",
              "|---|" + "---|" * (len(keys) + len(CONTROL))]  # fmt: skip
        for r in S:
            L.append(f"| {r['step']} | " + " | ".join(f"{r[k]:.3f}" if k in r else "–" for k in keys) + " | " + " | ".join(f"{r[k] - r[c]:+.3f}" if k in r and c in r else "–" for k, c in CONTROL.items()) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", action="store_true", help=f"draw the cells and their held-out pairs -> {os.path.relpath(CELLS_FILE, HERE)}")
    ap.add_argument("--forbid", action="append", default=[], help="--cells: a pair list whose pairs are no test pair (repeatable)")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--run", action="store_true", help="ask one model the dose asks (bf16, greedy)")
    ap.add_argument("--asks", default=ASKS)
    ap.add_argument("--model", default="")
    ap.add_argument("--path", default="", help="--run: a model folder in place of a registry name (a checkpoint with a tokenizer beside it)")
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--rows", default="")
    ap.add_argument("--pre", default="p31j-s2")
    ap.add_argument("--post", default="p31k-s2")
    ap.add_argument("--between", default="", help="the checkpoints between, in order, comma-separated labels")
    ap.add_argument("--log", default="", help="the stage's training log: the validation series by cell")
    ap.add_argument("--flat", action="store_true", help="the report of an extension for every mineral: the five cells together, no cell against another")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.cells:
        return write_cells(args)
    if args.run:
        return run(args)
    text = report(args.pre, args.post, [x for x in args.between.split(",") if x], args.log, args.flat)
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
