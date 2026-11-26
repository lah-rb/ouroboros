#!/usr/bin/env python3
"""The absent row, flat, on two-phase samples: a name checked against the block (PROCEDURE §31n, r67; the operator,
2026-11-26: "This seems worth a try." ... "Build out the 100 visits version and prep for launch.").

§31n read the wrong names on file: they are not look-alikes of the block; they are well-trained minerals with a band
on the block's strongest band that are checked neither against the rest of their own bands nor against the line. No
row has asked that check. The absent row (xml12) is the assign row's twin -- assign writes the block's bands that are
the name's, this the name's bands the block lacks:

    <sample>
    <elements>Fe Mn O P Pb Si U</elements>                the elements line when the sample has LIBS
    <raman resolution_cm1="1">...</raman>                 the WHOLE block
    <phase id="1"><species>Albite</species></phase>       one candidate name, right or wrong
    <absent id="1" content="bands">▢</absent>             <band>2 8 9</band><band>4 7 8</band>, or the stop
    </sample>

THE RULE (one function for the corpus, the probe and the chain: `absent_bands`). Of the TOP strongest bands the
reference (the canonical spectrum) gives the species, those with no band of the block within TOL of them, written in
position order on the block's grid; the stop when none. TOL goes by the block's grid (the instrument's class): it is
measured on the recipe's own samples, the tolerance at which about four in five of a right mineral's strongest bands
are found (the units jitter, some carry an offset, half the components are real spectra). A band the unit may not
reach -- under REACH for its class and under the block's lowest band -- is not judged. With content="elements": the
species' elements the <elements> line does not hold, or the stop.

The row REPORTS; it does not judge. On the recipe's samples a right mineral's three strongest are not all found on
about four blocks in ten (a band lost to the draw, a real spectrum, an offset), so a right name does not always
answer the stop; on a clean reference block it does. What a chain does with the report is its own rule
(probe_xml7.CHECK_GATE).

Built here, PER visits a mineral in each role:

  the wrong name   a mineral NOT in the sample declared on it. Drawn as §31n found the models draw them: the number
                   of its three bands absent follows TARGET (the wrong names on file: none absent on one block in
                   eight, one or two on three in four), a mineral with a band on the block's strongest band counts
                   ANCHOR times, and with LIBS one whose elements the line holds EL times -- every mineral PER times.
  the right name   one of the sample's two minerals declared: every mineral PER times.
  the elements     with LIBS, both names again with content="elements".

A two-phase sample by the recipe's own call (the instrument, the shares, the floor scales, LIBS on half); every
mineral PER times in each place of the pair. Held out as validation sets of their own (absent_wrong, absent_right,
absent_el) and as probe asks: further samples no training row shows. The corpus written: these rows, a REFRESH share
of the base quarters' own samples and the base's validation rows.

  ./.venv/bin/python corpus_absent.py --base ~/corpora/rock-olmo-training/v7/stage2a10g_q{1,2,3,4} --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json --per 100 --refresh 0.10 --out ~/corpora/rock-olmo-training/v7/stage2a12m
"""

from __future__ import annotations

import bisect
import collections
import json
import os
import random
import re
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_diff as CD  # noqa: E402
import corpus_remainder as R  # noqa: E402
import corpus_staged as S  # noqa: E402
import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import corpus_xml6 as x6  # noqa: E402
import corpus_xml7 as x7  # noqa: E402
import corpus_xml8 as x8  # noqa: E402
import corpus_xml9 as x9  # noqa: E402
import corpus_xml_resolution as cr  # noqa: E402

MARK, STOP = x9.MARK, x9.STOP
KIND = "x12:absent"
TOP = 3  # the strongest reference bands a name is checked on
TOL = {1: 3.0, 5: 8.0, 10: 10.0}  # by the block's grid (lab / portable / handheld): measured on the recipe's samples (§31n)
REACH = {1: 100.0, 5: 200.0, 10: 250.0}  # synth_variance.RAMAN_CUTOFF's upper ends: under it a unit of the class may not see
PER = 100  # visits a mineral as the wrong name, and as the right name
TARGET = (0.12, 0.35, 0.39, 0.14)  # the wrong name's bands absent, none / one / two / three: the wrong names on file at ±3 (§31n)
ANCHOR, EL = 8.0, {0: 8.0, 1: 3.0}  # a decoy on the block's strongest band; with LIBS, one whose elements the line holds (all / all but one)
ROUNDS = 12
VAL_ROWS, ASK_SAMPLES = 500, 2000  # a validation set's rows; the held-out samples written as probe asks
SEED = 20261126
CFG: dict = {}
STATS: collections.Counter = collections.Counter()
PLAN: dict = {}


# ── the rule (pure; tested) ───────────────────────────────────────────
def strongest(peaks: list, k: int = TOP) -> list[float]:
    """A species' `k` strongest reference bands (a tie goes to the lower position), in position order."""
    return sorted(float(p) for p, _ in sorted(peaks, key=lambda x: (-x[1], x[0]))[:k])


def _by_grid(table: dict, grid: int) -> float:
    return table[min(table, key=lambda g: (abs(g - grid), g))]


def tolerance(grid: int) -> float:
    """How far a reference band may sit from a band of a block on this grid and still be found."""
    return _by_grid(TOL, grid)


def judged(p: float, lowest: float, grid: int) -> bool:
    """Whether the block can speak for a band at `p`: not when the unit may not reach it -- under REACH for its class
    and under the block's lowest band (less the tolerance)."""
    return p >= min(_by_grid(REACH, grid), lowest - tolerance(grid))


def found(p: float, shown: list[float], tol: float) -> bool:
    """Whether a band of `shown` (sorted) lies within `tol` of `p`."""
    i = bisect.bisect_left(shown, p)
    return (i < len(shown) and shown[i] - p <= tol) or (i > 0 and p - shown[i - 1] <= tol)


def absent_bands(ref: list[float], shown: list, grid: int) -> list[int]:
    """THE RULE: of the reference bands `ref` (a species' strongest), those the block (`shown`: its band positions)
    can speak for and does not show within the grid's tolerance -- each on the block's grid, in position order, once."""
    b = sorted(float(x) for x in shown)
    if not b:
        return []
    tol = tolerance(grid)
    return sorted({cr.quantize(p, grid) for p in ref if judged(p, b[0], grid) and not found(p, b, tol)})


def absent_elements(elements: str, line: str) -> list[str]:
    """The species' elements the line does not hold, alphabetical."""
    return sorted(set(elements.split()) - set(line.split()))


def bands_middle(positions: list[int]) -> str:
    """The bands row's completion: the absent bands as band elements (the position only), or the stop."""
    return "".join(x6.band_el(b, None, None) for b in positions) or STOP


def elements_middle(els: list[str]) -> str:
    return " ".join(els) or STOP


_BAND, _SYM = re.compile(r"<band[^>]*>([\d ]+)</band>"), re.compile(r"[A-Z][a-z]?")
GATES = ("any", "two")


def parse_answer(gen: str, content: str):
    """A row's answer as generated: STOP, the bands (ints) or the elements written before the line closes, or None
    when nothing usable was written."""
    g = gen.replace("<|endoftext|>", "").replace("<|pad|>", "").lstrip()
    if g.startswith(STOP):
        return STOP
    g = g.split("</absent>", 1)[0]
    got = [int(b.replace(" ", "")) for b in _BAND.findall(g)] if content == "bands" else _SYM.findall(g.split("<", 1)[0])
    return got or None


def objects(bands, elements=None, gate: str = "any") -> bool:
    """A chain's reading of the report: the name is objected to when the elements form lists an element, or the bands
    form lists a band (`any`) or two and more (`two`). An unusable answer objects to nothing."""
    listed = lambda a: [] if a in (STOP, None) else list(a)  # noqa: E731
    return bool(listed(elements)) or len(listed(bands)) >= (2 if gate == "two" else 1)


def check_doc(s: x2.Sample, name: str, content: str, elements: str | None = None) -> str:
    """The check document with its blank: the elements line (the sample's own when it has LIBS, or the one given), the
    whole block, the candidate declared, the <absent> line."""
    el = elements if elements is not None else (x4.elements_of(s) if s.libs else "")
    if content == "elements" and not el:
        raise ValueError("the elements form needs an elements line")
    return x8.doc(x4.elements_line(el) if el else "", x6.block(s), x6.phases_text([name]), f'<absent id="1" content="{content}">{MARK}</absent>')


def answer(s: x2.Sample, name: str, content: str, ref: dict, elements: dict) -> str:
    """The row's completion for `name` on the sample: the rule applied."""
    if content == "elements":
        return elements_middle(absent_elements(elements[name], x4.elements_of(s)))
    return bands_middle(absent_bands(ref[name], [b for b, _, _ in s.bands], s.grid))


def row(s: x2.Sample, name: str, content: str, who: str, ex: str, rng: random.Random, ref: dict, elements: dict, **meta) -> dict:
    """One absent row: `who` "wrong" (the name is not the sample's) or "right"."""
    completion = answer(s, name, content, ref, elements)
    order = cx.ORDERS[rng.random() < 0.5]
    variant = ("el_" if content == "elements" else "bands_") + who
    pre, suf = x6.split(check_doc(s, name, content))
    n = 0 if completion == STOP else len(completion.split()) if content == "elements" else completion.count("<band>")
    return {"ex_id": f"{ex}:{KIND}:{variant}", "species": name, "phases": [p for p, _ in s.phases], "kind": KIND, "variant": variant, "order": order, "form": "absent",
            "prompt": x8.fim_wrap(pre, "", suf, order), "completion": completion, "val": False, "grid": s.grid, "rel": s.show_rel, "libs": bool(s.libs),
            "libs_bare": bool(s.libs) and s.libs_bare, "phase_index": 0, "n_phases": len(s.phases), "stop": completion == STOP, "absent_n": n,
            "bands_shown": sorted(b for b, _, _ in s.bands), **meta}  # fmt: skip


def ask(s: x2.Sample, name: str, content: str, who: str, ref: dict, elements: dict, **meta) -> dict:
    """A probe ask: the check document as the probe wraps it, and the rule's answer."""
    return {"doc": check_doc(s, name, content), "gold": answer(s, name, content, ref, elements), "content": content, "who": who, "name": name, "phases": [p for p, _ in s.phases],
            "grid": s.grid, "libs": bool(s.libs), "bands": len(s.bands), **meta}  # fmt: skip


def quota_pick(owe: dict, pair: tuple[str, str], rng: random.Random) -> str:
    """The member of a pair declared as the right name: the one that still owes more right visits (a tie at random)."""
    a, b = pair
    return a if owe[a] > owe[b] else b if owe[b] > owe[a] else rng.choice((a, b))


class Decoys:
    """Every mineral's three strongest bands and its elements as arrays: a block is read against all of them at once,
    and a wrong name drawn by the steer."""

    def __init__(self, names: list[str], ref: dict, elements: dict):
        import numpy as np

        self.np, self.names = np, list(names)
        self.index = {m: i for i, m in enumerate(self.names)}
        self.ref = np.full((len(names), TOP), np.nan)
        for i, m in enumerate(names):
            self.ref[i, : len(ref[m])] = ref[m]
        self.symbols = sorted({e for m in names for e in elements[m].split()})
        col = {e: j for j, e in enumerate(self.symbols)}
        self.el = np.zeros((len(names), len(self.symbols)), dtype=bool)
        for i, m in enumerate(names):
            self.el[i, [col[e] for e in elements[m].split()]] = True

    def absent_counts(self, shown: list, grid: int):
        """For every mineral, how many of its three the block lacks by the rule (before two that share a grid position
        are written once)."""
        np = self.np
        b = np.sort(np.asarray(shown, dtype=float))
        tol = tolerance(grid)
        i = np.searchsorted(b, self.ref)
        with np.errstate(invalid="ignore"):
            d = np.fmin(np.abs(self.ref - b[np.clip(i - 1, 0, len(b) - 1)]), np.abs(b[np.clip(i, 0, len(b) - 1)] - self.ref))
            can = self.ref >= min(_by_grid(REACH, grid), b[0] - tol)
            return (can & ~(d <= tol)).sum(axis=1)

    def on_band(self, p: float, grid: int):
        """Whether one of a mineral's three lies within the tolerance of the band at `p` (the block's strongest)."""
        with self.np.errstate(invalid="ignore"):
            return (self.np.abs(self.ref - float(p)) <= tolerance(grid)).any(axis=1)

    def missing(self, line: str):
        """For every mineral, how many of its elements the line does not hold."""
        on = self.np.array([e in set(line.split()) for e in self.symbols])
        return (self.el & ~on).sum(axis=1)

    def weights(self, shown: list, strongest_band: float, grid: int, line: str | None, owe, members: list[str]):
        """(the absent count of every mineral, its weight before the count is chosen): what it still owes, ANCHOR
        times when it sits on the block's strongest band, EL times by the line; the sample's own minerals nothing."""
        np = self.np
        w = np.asarray(owe, dtype=float).copy()
        w[self.on_band(strongest_band, grid)] *= ANCHOR
        if line:
            miss = self.missing(line)
            for k, f in EL.items():
                w[miss == k] *= f
        for m in members:
            w[self.index[m]] = 0.0
        return self.absent_counts(shown, grid), w

    def draw(self, counts, w, rng, target=TARGET) -> int | None:
        """A wrong name: the number of its bands absent drawn from `target`, then a mineral of that count by weight;
        a count with nobody left to draw falls to its nearest count that has."""
        np = self.np
        want = int(rng.choice(len(target), p=np.asarray(target) / sum(target)))
        for c in sorted(range(len(target)), key=lambda c: (abs(c - want), c)):
            ww = np.where(counts == c, w, 0.0)
            t = ww.sum()
            if t > 0:
                return int(rng.choice(len(w), p=ww / t))
        return None


# ── the build hook ────────────────────────────────────────────────────
def draw(ctx: dict, a: str, b: str, i: int, tries: int = 6):
    """A two-phase sample of `a` and `b` by the recipe's own call (LIBS as the recipe draws it), either mineral
    first; None when no try keeps both over the floor."""
    lv, profile = ctx["lv"], ctx["profile"]
    rng = random.Random(f"absent|{a}|{b}|{i}")
    shares, scales = list(R.SHARES), list(profile["plan_scales"])
    rng.shuffle(shares)
    rng.shuffle(scales)
    recs = [ctx["by_name"][a], ctx["by_name"][b]]
    for t in range(tries):
        share, scale = shares[t % len(shares)], scales[(t // len(shares)) % len(scales)]
        comp = x8._components(recs, ctx["reals"], ctx["canon"], rng, profile.get("real_mix_share", 0.0))
        s = ctx["admit"](x2.mixture_sample(recs, comp, "absent", i, t, *ctx["arm"], impurity_share=lv["mix_impurity_share"], pool=ctx["pool"],
                                           min_later_bands=lv["min_later_bands"], inst_floor=ctx["inst_floor"], major_share=share, floor_scale=scale),
                         "absent mix2")  # fmt: skip
        if s is not None and len(s.phases) == 2:
            return x7.ordered(s, rng), share, scale
    return None


def sample_rows(s: x2.Sample, wrong: str, right: str, ex: str, rng: random.Random, ref: dict, elements: dict, **meta) -> list[dict]:
    """A sample's rows: the wrong name's bands, the right name's; with LIBS both again on the elements."""
    rows = [row(s, wrong, "bands", "wrong", ex, rng, ref, elements, **meta), row(s, right, "bands", "right", ex, rng, ref, elements, **meta)]
    if s.libs:
        rows += [row(s, wrong, "elements", "wrong", ex, rng, ref, elements, **meta), row(s, right, "elements", "right", ex, rng, ref, elements, **meta)]
    return rows


def absent_rows(ctx: dict) -> list[dict]:
    """corpus_xml5.build's plan hook: the rows written to CFG["rows"]; returns none (the build's own output is discarded)."""
    import numpy as np

    cfg = CFG
    names = sorted(n for n in ctx["train_names"] if n in cfg["pool"])
    ref = {m: strongest(ctx["canon"][m]) for m in names}
    elements = {m: x8.SPECIES_ELEMENTS[m] for m in names}
    D = Decoys(names, ref, elements)
    W = np.ones((len(names), len(names)))
    lead, follow = dict.fromkeys(names, cfg["per"]), dict.fromkeys(names, cfg["per"])
    owe_wrong = np.full(len(names), float(cfg["per"]))
    owe_right = dict.fromkeys(names, cfg["per"])
    nrng = np.random.default_rng(cfg["seed"])
    wrong_n, right_n, in_first, in_second = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
    dist: dict = collections.defaultdict(collections.Counter)
    pairs: collections.Counter = collections.Counter()

    def census(rows: list[dict], anchored: bool, miss) -> None:
        for r in rows:
            STATS[f"rows {r['variant']}"] += 1
            dist[f"{r['variant']} grid {r['grid']}"][r["absent_n"]] += 1
            dist[r["variant"]][r["absent_n"]] += 1
        STATS["wrong names on the strongest band"] += anchored
        if miss is not None:
            STATS[f"wrong names, elements the line lacks: {min(int(miss), 3)}{'+' if miss >= 3 else ''}"] += 1

    def one(a: str, b: str, i: int, tag: str):
        """(the sample, its rows, the wrong name, the right name) of a pair, or None."""
        d = draw(ctx, a, b, i)
        if d is None:
            return None
        s, share, scale = d
        shown = [x for x, _, _ in s.bands]
        top = max(s.bands, key=lambda x: (x[1], -x[0]))[0]
        line = x4.elements_of(s) if s.libs else None
        counts, w = D.weights(shown, top, s.grid, line, owe_wrong if tag == "train" else np.ones(len(names)), [a, b])
        j = D.draw(counts, w, nrng)
        if j is None:
            return None
        wrong = names[j]
        right = quota_pick(owe_right, (a, b), random.Random(f"absent-right|{i}")) if tag == "train" else random.Random(f"absent-right|{i}").choice((a, b))
        rows = sample_rows(s, wrong, right, f"x8:{a}:absent:{b}:{i}", random.Random(f"absent-row|{i}"), ref, elements, absent_share=share, absent_scale=scale)
        return s, rows, wrong, right, bool(D.on_band(top, s.grid)[j]), (int(D.missing(line)[j]) if line else None)

    with open(cfg["rows"], "w", encoding="utf-8") as fh:
        i = 0
        for rnd in range(cfg["rounds"]):
            todo = CD.plan(names, W, lead, follow, {}, cfg["seed"] + rnd)
            if not todo:
                break
            for a, b in todo:
                if lead[a] <= 0 or follow[b] <= 0:
                    continue
                i += 1
                got = one(a, b, i, "train")
                if got is None:
                    STATS["draws refused"] += 1
                    continue
                s, rows, wrong, right, anchored, miss = got
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                census(rows, anchored, miss)
                lead[a] -= 1
                follow[b] -= 1
                owe_wrong[D.index[wrong]] -= 1
                owe_right[right] -= 1
                wrong_n[wrong] += 1
                right_n[right] += 1
                in_first[a] += 1
                in_second[b] += 1
                pairs[(a, b)] += 1
                STATS["two-phase samples"] += 1
                STATS["samples with LIBS"] += bool(s.libs)
                STATS[f"samples grid {s.grid}"] += 1
            STATS["rounds"] += 1
        # held out: further samples no training row shows, as validation sets of their own and as probe asks
        vrng, made, val_n = random.Random(f"absent-val|{cfg['seed']}"), 0, collections.Counter()
        trained = {frozenset(k) for k in pairs}
        with open(cfg["asks"], "w", encoding="utf-8") as out:
            j = 0
            while made < cfg["ask_samples"] and j < 20 * cfg["ask_samples"]:
                j += 1
                a, b = vrng.sample(names, 2)
                if frozenset((a, b)) in trained:  # a pair a training row shows: not held out
                    continue
                got = one(a, b, 50_000_000 + j, "held")
                if got is None:
                    continue
                s, rows, wrong, right, anchored, miss = got
                for r in rows:
                    content, who = ("elements" if r["variant"].startswith("el_") else "bands"), r["variant"].split("_")[1]
                    out.write(json.dumps(ask(s, r["species"], content, who, ref, elements, j=made, anchored=anchored if who == "wrong" else None), ensure_ascii=False) + "\n")
                    STATS[f"asks {r['variant']}"] += 1
                    vset = "absent_el" if content == "elements" else f"absent_{who}"
                    if val_n[vset] < cfg["val_rows"]:
                        val_n[vset] += 1
                        r.update(val=True, val_set=vset)
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                        STATS[f"val rows {vset}"] += 1
                made += 1
    q = lambda c: (lambda v: [v[0], v[len(v) // 2], v[-1]])(sorted(c.get(m, 0) for m in names))  # noqa: E731
    share = lambda c: {str(k): round(v / max(1, sum(c.values())), 4) for k, v in sorted(c.items())}  # noqa: E731
    PLAN.update(minerals=len(names), per=cfg["per"], top=TOP, tol=TOL, reach=REACH, target=list(TARGET), anchor=ANCHOR, el=EL, seed=cfg["seed"],
                wrong_min_median_max=q(wrong_n), right_min_median_max=q(right_n), first_place_min_median_max=q(in_first), second_place_min_median_max=q(in_second),
                short_wrong=sum(wrong_n[m] < cfg["per"] for m in names), short_right=sum(right_n[m] < cfg["per"] for m in names), distinct_pairs=len(pairs),
                absent_n={k: share(v) for k, v in sorted(dist.items())})  # fmt: skip
    return []


# ── the corpus ────────────────────────────────────────────────────────
def main(argv=None) -> int:
    import argparse

    import probe_libs as pl
    import probe_mixtures as pm
    import train_pairs as tp

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", nargs="+", required=True, help="the base corpus's quarters (their docs/xml_fim.jsonl): the refresh is drawn from each, the validation rows are the first's")
    ap.add_argument("--src", required=True)
    ap.add_argument("--real-pool", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=PER, help="visits a mineral as the wrong name, and as the right name")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--refresh", type=float, default=0.10, help="the share of each base quarter's units refreshed")
    ap.add_argument("--val-rows", type=int, default=VAL_ROWS)
    ap.add_argument("--ask-samples", type=int, default=ASK_SAMPLES)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--arm-note", default="")
    args = ap.parse_args(argv)
    bases, out = [os.path.expanduser(b) for b in args.base], os.path.expanduser(args.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: stopping")
    mpool, _, _ = pm.load_pool(pl.RECORDS)
    os.makedirs(os.path.join(out, "docs"))
    CFG.update(rows=os.path.join(out, "docs", "absent.jsonl"), asks=os.path.join(out, "docs", "absent_asks.jsonl"), per=args.per, rounds=args.rounds, seed=args.seed, pool=set(mpool),
               val_rows=args.val_rows, ask_samples=args.ask_samples)  # fmt: skip
    x9.ASSIGN["form"] = "bands"
    x9.ASSIGN["clean_share"] = float(S.PROFILE["assign_clean_share"])
    x8.STOPS.update(S.PROFILE["stop_shares"])
    recs = json.load(open(os.path.join(os.path.expanduser(args.src), "docs", "xml_records.json")))
    x8.SPECIES_ELEMENTS.update({r.species: cx.record_elements(r) for r in x8.load_records(recs)})
    scratch = out + "_build"
    argv5 = ["--profile", "staged31", "--src", os.path.expanduser(args.src), "--out", scratch] + (["--real-pool", os.path.expanduser(args.real_pool)] if args.real_pool else [])
    rc = x5.main(argv5, version="xml10", profiles={"staged31": S.PROFILE}, fact_rows_fn=x7.fact_rows, kind_prefix="x10:", rows_fn=x9.rows_for_sample,
                 worked_fn=lambda s, el: None, census_fn=lambda rows: {}, plan_fn=absent_rows, records_fn=x8.load_records)  # fmt: skip
    if rc:
        return rc
    shutil.rmtree(scratch, ignore_errors=True)
    n = collections.Counter()
    with open(os.path.join(out, "docs", "xml_fim.jsonl"), "w", encoding="utf-8") as fh:
        with open(CFG["rows"], encoding="utf-8") as src:
            for line in src:
                fh.write(line)
                n["new val" if '"val": true' in line else "new"] += 1
        val: list[str] = []
        for bi, base in enumerate(bases):
            _, units, val_lines = S.base_index(base)
            keep = CD.refresh_units(units, args.refresh, args.seed, os.path.basename(base))
            if bi == 0:
                val = val_lines
            with open(os.path.join(base, "docs", "xml_fim.jsonl"), encoding="utf-8") as src:
                for line in src:
                    r = json.loads(line)
                    if r.get("val"):
                        continue
                    sk = tp.stem_kind(r["ex_id"])
                    if (sk[0] if sk else r["ex_id"]) not in keep:
                        continue
                    fh.write(line)
                    n["refresh"] += 1
                    n[f"refresh {r['kind']}"] += 1
        for line in val:
            fh.write(line)
    os.remove(CFG["rows"])
    open(os.path.join(out, "docs", "xml_plain.jsonl"), "w").close()
    shutil.copyfile(os.path.join(bases[0], "docs", "xml_records.json"), os.path.join(out, "docs", "xml_records.json"))
    man = {"arm": args.arm_note or "xml12: the absent row -- a name checked against the block -- flat on two-phase samples, the wrong names drawn as the models draw them; a refresh of the base (§31n, r67)",
           "schema": "xml12", "base": bases, "rows": {"train": n["new"] + n["refresh"], "val": len(val) + n["new val"]}, "new_rows": n["new"], "new_val_rows": n["new val"], "refresh_rows": n["refresh"],
           "refresh_share": args.refresh, "refresh_by_kind": {k[8:]: v for k, v in sorted(n.items()) if k.startswith("refresh ")}, "stats": dict(STATS), "plan": PLAN,
           "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
    json.dump(man, open(os.path.join(out, "docs_manifest.json"), "w"), indent=1)
    p = PLAN
    print(f"absent: {p['minerals']} minerals; two-phase samples {STATS['two-phase samples']:,} ({STATS['samples with LIBS']:,} with LIBS); the wrong name {p['wrong_min_median_max']} visits, "
          f"the right name {p['right_min_median_max']} (short {p['short_wrong']} / {p['short_right']}); refused {STATS['draws refused']:,}; "
          f"the wrong name's bands absent {p['absent_n'].get('bands_wrong')}; the right name's {p['absent_n'].get('bands_right')}; new rows {n['new']:,} + {n['new val']:,} val + refresh {n['refresh']:,} + {len(val):,} base val")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
