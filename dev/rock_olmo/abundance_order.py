#!/usr/bin/env python3
"""Does the model name a sample's minerals in the order of their abundance? (PROCEDURE §31h; the operator, 2026-11-20:
"Is the model still approximating the sample abundance in its ordering? How does this change for flat, linear, and log
curves that dictate abundance in the sample against position?")

The corpus orders a sample's names by the strongest band no earlier phase owns (corpus_xml7.next_candidates), which
follows the abundance where the shares differ. The probes so far mixed one leader at twice each other mineral's share
(`twice`): one step of abundance, then a tie. Here the share falls with the mineral's place in the tuple along three
curves (phase_scaling.shares):

  flat     1/n each: no abundance order at all -- the control (the place in the tuple must not matter)
  linear   n, n - 1, ... 1: equal steps
  log      ln((n + 1) / (i + 1)): the steepest step first, then a long weak tail

on the §31f tuples (seed 1, the 100 the §31g checks use) at 3, 5 and 7 minerals, 8 bands a mineral, both forms.
`twice` is read beside them from the rows on file.

  --run      (bf16, greedy) multi_rows' one-decision rows on those samples -- the first name on the whole block, the
             declared slots (the gold names declared, nothing cleared), the cleared asks (the gold minerals' bands
             removed, asked fresh) and the stop -- each with the tuple's order (`abund`: the most abundant first) and
             each mineral's own bands shown (`own`)
  the chains chain_scaling.py --run / --declared --scheme S --ns 3,5,7 --cap "8 a phase" --rows <the files below>:
             the fresh assign chain and the declared chain on their own names (Q8)
  (no flag)  the report over every model with rows on file

  ./.venv/bin/python abundance_order.py --run --scheme linear --form libs --model p31g-c7-xml10-r61-s2a --label p31g-s2a --device cuda:0
  ./.venv/bin/python abundance_order.py --out bench/xml10/report_abundance_order.md
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random

import chain_scaling as CS
import multi_rows as MR

HERE = os.path.dirname(os.path.abspath(__file__))
B10 = CS.B10
CURVES = {"flat": "equal", "linear": "linear", "log": "log"}  # the curve's name: phase_scaling's scheme
NS, TUPLES, CAP = (3, 5, 7), 100, CS.CAPS[1]
FAMILIES = ("first", "declared", "stop", "remainder")
MODELS = [("r61", "p31g-s2a", "p31g-c7-xml10-r61-s2a"), ("r62", "p31h-s3", "p31h-c7-xml10-r62-s3"), ("r63", "p31i-s3", "p31i-c7-xml10-r63-s3")]
FORM_NAME = {"libs": "with LIBS", "raman": "Raman only"}


# ── pure (tested) ────────────────────────────────────────────────────
def place_named(answer: str, left: list[str], hit) -> int | None:
    """The place of the mineral an answer names among `left` (the minerals still to name, the most abundant first):
    0 = the most abundant of them; None when it names none of them."""
    return next((i for i, m in enumerate(left) if hit(answer, m)), None)


def found_places(model_names: list[str], abund: list[str], hit) -> list[int]:
    """The abundance places (0 = the most abundant) of the sample's minerals in the order a chain first names them;
    names of no mineral of the sample and repeats are passed over."""
    out: list[int] = []
    for a in model_names:
        i = place_named(a, abund, hit)
        if i is not None and i not in out:
            out.append(i)
    return out


def tau(seq: list[int]) -> float | None:
    """Kendall's tau of a sequence of distinct places against the order they were named in: 1 = named from the most
    abundant down, -1 = from the least up, 0 = no relation; None under two names."""
    n = len(seq)
    if n < 2:
        return None
    pairs = [(a, b) for i, a in enumerate(seq) for b in seq[i + 1 :]]
    return sum(1 if a < b else -1 for a, b in pairs) / len(pairs)


def mean(v: list) -> float | None:
    return sum(v) / len(v) if v else None


def pct(x: float | None, digits: int = 0) -> str:
    return "–" if x is None else f"{100 * x:.{digits}f}"


def left_by_abundance(row: dict) -> list[str]:
    """The minerals a row's answer may name, the most abundant first: on the whole block every shown mineral not yet
    declared, on the cleared block those that still hold a band."""
    can = set(row["phases"][len(row["declared"]) :]) if row["cat"] == "remainder" else set(row["phases"]) - set(row["declared"])
    return [m for m in row["abund"] if m in can]


def step_read(rows: list[dict], hit, past_first: bool = False) -> dict:
    """Over rows of one cell: the right answers, of them the share naming the most abundant mineral left and the share
    naming the corpus's next (the first of the gold order left), the chance of the first (the mean of 1 / minerals
    left), and the mean place named as a quantile (0 = the most abundant left, 1 = the least). `past_first`: only the
    rows where the tuple's first mineral is no longer left (the tuples' first minerals are drawn half from the
    well-trained ones; the other places are exchangeable)."""
    rows = [r for r in rows if not (past_first and r["abund"][0] in left_by_abundance(r))]
    top, nxt, chance, q, right = [], [], [], [], 0
    for r in rows:
        left = left_by_abundance(r)
        if r["greedy_class"] != "missing" or len(left) < 2:
            continue
        i = place_named(r["greedy"], left, hit)
        if i is None:
            continue
        right += 1
        top.append(i == 0)
        gold_left = [m for m in r["phases"][len(r["declared"]) :] if m in left] if r["cat"] == "remainder" else [m for m in r["phases"] if m in left]
        nxt.append(hit(r["greedy"], gold_left[0]))
        chance.append(1 / len(left))
        q.append(i / (len(left) - 1))
    return {"asked": sum(len(left_by_abundance(r)) >= 2 for r in rows), "right": right, "top": mean(top), "next": mean(nxt), "chance": mean(chance), "quantile": mean(q)}


NAME_CLASSES = ("next", "lower", "repeat", "outsider")


def name_classes(model_names: list[str], abund: list[str], hit) -> list[str]:
    """Each name a chain gives, in order, against the sample (`abund`: the most abundant first): `next` = the most
    abundant mineral not yet named, `lower` = another mineral of the sample not yet named (one further down the
    chain, named early), `repeat` = one it named before, `outsider` = no mineral of the sample."""
    seen: list[int] = []
    out = []
    for a in model_names:
        i = place_named(a, abund, hit)
        if i is None:
            out.append("outsider")
        elif i in seen:
            out.append("repeat")
        else:
            out.append("next" if i == min(j for j in range(len(abund)) if j not in seen) else "lower")
            seen.append(i)
    return out


def names_read(rows: list[dict], hit) -> dict:
    """Over one cell's chains: the names given, each class's share of them, and of the names that are NOT the next
    mineral the shares that are one lower in the chain, a repeat, and no mineral of the sample; the same shares for
    the first name alone."""
    c, first = collections.Counter(), collections.Counter()
    for r in rows:
        cls = name_classes(r["model_names"], r["abund"], hit)
        c.update(cls)
        first.update(cls[:1])
    n, off, f_off = sum(c.values()), sum(c.values()) - c["next"], sum(first.values()) - first["next"]
    return {"names": n, **{k: c[k] / n if n else None for k in NAME_CLASSES}, "off": off, **{f"off_{k}": c[k] / off if off else None for k in NAME_CLASSES[1:]},
            "first_off": f_off, **{f"first_off_{k}": first[k] / f_off if f_off else None for k in ("lower", "outsider")}}  # fmt: skip


def names_by_position(rows: list[dict], hit, upto: int = 5) -> dict:
    """By a name's position in its chain (the first `upto`): [chains that gave a name there, next, lower, outsider]
    as counts; and `after`: of the names that follow a chain's first outsider, the share that are outsiders too."""
    pos = [[0, 0, 0, 0] for _ in range(upto)]
    after = collections.Counter()
    for r in rows:
        cls = name_classes(r["model_names"], r["abund"], hit)
        for i, k in enumerate(cls[:upto]):
            pos[i][0] += 1
            if k in ("next", "lower", "outsider"):
                pos[i][("next", "lower", "outsider").index(k) + 1] += 1
        if "outsider" in cls:
            after.update(cls[cls.index("outsider") + 1 :])
    return {"pos": pos, "after": after["outsider"] / sum(after.values()) if after else None, "after_names": sum(after.values())}


def pool_name(answer: str, lower: dict) -> str | None:
    """The pool mineral an answer names: the whole answer, or what stands before its first comma or bracket."""
    a = answer.strip().lower()
    return lower.get(a) or lower.get(a.split(",")[0].split("(")[0].strip())


def on_block(ref: list[float], block: list[int], tol: float = MR.TOL) -> float:
    """The share of a mineral's reference positions that sit within `tol` of a band of the block."""
    return sum(any(abs(p - b) <= tol for b in block) for p in ref) / len(ref) if ref else 0.0


def strongest(peaks: list, k: int = 8) -> list[float]:
    return [float(p) for p, _ in sorted(peaks, key=lambda x: (-x[1], x[0]))[:k]]


def familiar_read(rows: list[dict], levels: dict, hit, tier: int = CS.TIER) -> dict:
    """Which mineral takes the first name by how well it was trained (the operator, 2026-11-20: "I would expect the
    model to be biased towards naming tier 1 types like quartz first"). Over the right first names of samples that
    hold both a well-trained mineral (a level of `tier` appearances or more) and another: the share naming a
    well-trained one, against their share of the sample (chance). `conflict`: the samples whose most abundant mineral
    is not a well-trained one -- the share naming the most abundant, and the share naming a well-trained one."""
    fam_named, chance, ab, fm = [], [], [], []
    for r in rows:
        if r["greedy_class"] != "missing":
            continue
        i = place_named(r["greedy"], r["abund"], hit)
        fam = [levels.get(m, 0) >= tier for m in r["abund"]]
        if i is None or not any(fam) or all(fam):
            continue
        fam_named.append(fam[i])
        chance.append(sum(fam) / len(fam))
        if not fam[0]:
            ab.append(i == 0)
            fm.append(fam[i])
    return {"rows": len(fam_named), "familiar": mean(fam_named), "chance": mean(chance), "conflict": len(ab), "abundant": mean(ab), "familiar_in_conflict": mean(fm)}


def chain_read(rows: list[dict], hit) -> dict:
    """Over one cell's chains (each row: `abund` and `model_names`): the mean share of the sample's minerals named,
    every mineral named, the names not in the sample; over chains with two or more minerals found the mean tau and the
    share named wholly in abundance order; the share whose first right name is the most abundant mineral; and by
    place the share of chains that name the mineral there. `tau_past`: the same tau over the places after the tuple's
    first mineral alone (exchangeable minerals)."""
    taus, past, first, by_place, share, every, extra = [], [], [], collections.Counter(), [], [], []
    for r in rows:
        seq = found_places(r["model_names"], r["abund"], hit)
        n = len(r["abund"])
        share.append(len(seq) / n)
        every.append(len(seq) == n)
        extra.append(sum(place_named(a, r["abund"], hit) is None for a in r["model_names"]))
        for i in seq:
            by_place[i] += 1
        if seq:
            first.append(seq[0] == 0)
        if len(seq) >= 2:
            taus.append(tau(seq))
        if len([i for i in seq if i]) >= 2:
            past.append(tau([i for i in seq if i]))
    n = max((len(r["abund"]) for r in rows), default=0)
    return {"chains": len(rows), "share": mean(share), "every": mean(every), "extra": mean(extra), "two": len(taus), "tau": mean(taus), "two_past": len(past), "tau_past": mean(past),
            "in_order": mean([t == 1 for t in taus]), "first_top": mean(first), "by_place": [by_place[i] / len(rows) for i in range(n)] if rows else []}  # fmt: skip


# ── the rows ─────────────────────────────────────────────────────────
def rows_for(scheme: str, form: str, n_tuples: int = TUPLES, ns=NS) -> list[dict]:
    """multi_rows' rows (FAMILIES) on the tuples' samples mixed at `scheme`, each with the tuple's order and the own
    bands each mineral shows."""
    import probe_block_geometry as pbg
    import probe_steps as ps
    import probe_xml7 as p7

    p7.FORMAT = "xml8"
    ts, by, peaks, _ = CS.pool_and_tuples(CS.SEED, n_tuples)
    _, _, pool = pbg.pool_species(ps.pl.RECORDS)
    out = []
    for t, tup in enumerate(ts):
        for n in ns:
            s = CS.mix_sample(tup[:n], by, peaks, CAP, form, scheme)
            own = dict(zip([m for m, _ in s.phases], CS.own_counts(s)))
            for r in MR.rows_of(s, form, random.Random(f"multi|{CS.SEED}|{t}|{n}"), pool, p7):
                if r["cat"] in FAMILIES:
                    out.append({"t": t, "size": n, "scheme": scheme, "abund": tup[:n], "own": [own.get(m, 0) for m in tup[:n]], **r})
    return out


_BLOCK: dict = {}


def outsider_read(rows: list[dict], scheme: str, form: str, by: dict, peaks: dict, hit) -> dict:
    """Are the names of no mineral of the sample look-alikes of what the block shows? Over a cell's chains: the
    outsider names, the share that are minerals of the pool at all; for those, the mean share of their eight strongest
    reference bands that sit on a band of the WHOLE block and the share whose elements all stand in the sample's --
    beside the same two figures for a pool mineral drawn at random for each (what any wrong mineral scores by chance)
    and the band figure for the sample's own minerals."""
    import probe_steps as ps

    lower = {m.lower(): m for m in by}
    els = lambda m: set(ps.cx.record_elements(by[m]).split())  # noqa: E731
    n_out, pool, bands, el, r_bands, r_el, own = 0, 0, [], [], [], [], []
    for r in rows:
        cls = name_classes(r["model_names"], r["abund"], hit)
        if "outsider" not in cls:
            continue
        key = (scheme, form, tuple(r["abund"]))
        if key not in _BLOCK:
            _BLOCK[key] = [b for b, _, _ in CS.mix_sample(list(r["abund"]), by, peaks, CAP, form, scheme).bands]
        block, have = _BLOCK[key], set().union(*(els(m) for m in r["abund"]))
        own += [on_block(strongest(peaks[m]), block) for m in r["abund"]]
        for a, c in zip(r["model_names"], cls):
            if c != "outsider":
                continue
            n_out += 1
            m = pool_name(a, lower)
            if m is None:
                continue
            pool += 1
            rnd = random.Random(f"outsider|{r['t']}|{len(r['abund'])}|{a}").choice([x for x in sorted(by) if x not in r["abund"]])
            bands.append(on_block(strongest(peaks[m]), block))
            el.append(els(m) <= have)
            r_bands.append(on_block(strongest(peaks[rnd]), block))
            r_el.append(els(rnd) <= have)
    return {"outsiders": n_out, "pool": pool / n_out if n_out else None, "bands": mean(bands), "elements": mean(el), "random_bands": mean(r_bands), "random_elements": mean(r_el), "own_bands": mean(own)}


def path(kind: str, scheme: str, label: str, form: str) -> str:
    return os.path.join(B10, f"abundance_{kind}_{scheme}_{label}.{form}.jsonl")


def run(args) -> int:
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    rows = rows_for(args.scheme, args.form, args.tuples)
    sampler = pk.Sampler(registry.resolve(registry.load(), args.model), args.device)
    greedy = sampler.greedy([r["prompt"] for r in rows], p7.MAX_NEW["slot"], args.batch)
    out = args.rows or path("rows", args.scheme, args.label, args.form)
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for r, g in zip(rows, greedy):
            cls, right = MR.judge(p7.parse_slot(g), r, p7.STOP, p7.hit)
            fh.write(json.dumps({**{k: v for k, v in r.items() if k != "prompt"}, "greedy": p7.parse_slot(g), "greedy_class": cls, "greedy_right": right,
                                 "model": args.label, "backend": "bf16"}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(rows)} rows ({args.scheme}, {args.form}) -> {out}", flush=True)
    return 0


def load(label: str, form: str) -> dict:
    """{curve: {"rows": [...], "fresh": [...], "declared": [...]}} for one model and form: the three curves' files, and
    `twice` from the files on record (the §31g checks' rows and chain_scaling's chains at 8 bands a mineral)."""
    def read(p):
        return [json.loads(x) for x in open(p)] if os.path.exists(p) else []

    out = {}
    for curve, scheme in CURVES.items():
        chains = {k: [dict(r, abund=r["names"], size=r["n"]) for r in read(path(k, scheme, label, form)) if r.get("kind") in ("chain", "declared_chain")] for k in ("chain", "declared")}
        out[curve] = {"rows": read(path("rows", scheme, label, form)), "fresh": chains["chain"], "declared": chains["declared"]}
    ts = CS.pool_and_tuples(CS.SEED, TUPLES)[0]
    twice = MR.unique_rows([json.loads(x) for p in sorted(glob.glob(os.path.join(B10, f"rl_preflight*_{label}.{form}.jsonl"))) for x in open(p)])
    keep = lambda r: r.get("kind") in ("chain", "declared_chain") and r["n"] in NS and r["cap"] == CAP  # noqa: E731
    out["twice"] = {"rows": [dict(r, size=r["n"], abund=ts[r["t"]][: r["n"]]) for r in twice if r["cat"] in FAMILIES and r["n"] in NS],
                    "fresh": [dict(r, abund=r["names"], size=r["n"]) for r in read(os.path.join(B10, f"chain_scaling_{label}.{form}.jsonl")) if keep(r)],
                    "declared": [dict(r, abund=r["names"], size=r["n"]) for r in read(os.path.join(B10, f"chain_scaling_declared_{label}.{form}.jsonl")) if keep(r)]}  # fmt: skip
    return out


# ── the report ───────────────────────────────────────────────────────
ORDER = ("twice", "flat", "linear", "log")
WHAT = {"twice": "one leader at twice each other (on file)", "flat": "equal shares (the control)", "linear": "n, n − 1, … 1", "log": "ln((n + 1) / place)"}


def report(data: dict, hit, levels: dict | None = None, pool: tuple | None = None) -> str:
    """data = {(model key, form): load(...)}; `levels` = the minerals' appearance levels (the control's split); `pool`
    = (the records by name, their peaks) for the look-alike read of the outsider names."""
    import phase_scaling as P

    out = ["# The naming order against abundance: flat, linear and log curves (abundance_order.py, §31h)", "",
           "The §31f tuples (seed 1, 100) at 3, 5 and 7 minerals, 8 bands a mineral; the share of a mineral falls with its place in the tuple. "
           "Greedy answers (bf16) on the one-decision rows; the chains on their own names (Q8). Rates in %.", "",
           "| curve | the shares at five minerals, % | at seven, % |", "|---|---|---|"]  # fmt: skip
    for c in ORDER:
        sh = lambda n: " / ".join(f"{100 * x:.0f}" for x in P.shares(n, CURVES.get(c, c)))  # noqa: E731
        out.append(f"| {c}: {WHAT[c]} | {sh(5)} | {sh(7)} |")
    shown = [(k, f) for k, _, _ in MODELS for f in CS.FORMS[::-1] if (k, f) in data and any(data[(k, f)][c]["rows"] for c in CURVES)]
    out += ["", "## What the block shows of each place (own bands shown, the mean; with LIBS and Raman only alike)", "",
            "| curve | minerals | own bands by place, the most abundant first | places with fewer than two own bands, % of samples |", "|---|---|---|---|"]  # fmt: skip
    if shown:
        d = data[shown[0]]
        for c in ("flat", "linear", "log"):
            for n in NS:
                first = [r for r in d[c]["rows"] if r["cat"] == "first" and r["size"] == n]
                if first:
                    own = [[r["own"][i] for r in first] for i in range(n)]
                    out.append(f"| {c} | {n} | {' / '.join(f'{mean(v):.1f}' for v in own)} | {' / '.join(pct(mean([x < 2 for x in v])) for v in own)} |")
    out += ["", "## The control: under flat, is the tuple's first mineral named at chance?", "",
            "The share of the right first names that name the tuple's first mineral, against chance 1 / n; then apart by whether that mineral is one of the well-trained ones "
            f"(a level of {CS.TIER} appearances or more: the tuples draw half their first minerals from those, the other places from the whole pool).", "",
            "| model, form | minerals | right first names | the tuple's first named | chance | off chance | a well-trained first mineral | another |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, form in shown:
        for n in NS:
            rows = [r for r in data[(key, form)]["flat"]["rows"] if r["cat"] == "first" and r["size"] == n and r["greedy_class"] == "missing"]
            if not rows:
                continue
            top = lambda v: mean([place_named(r["greedy"], r["abund"], hit) == 0 for r in v])  # noqa: E731
            hi = [r for r in rows if (levels or {}).get(r["abund"][0], 0) >= CS.TIER]
            lo = [r for r in rows if r not in hi]
            out.append(f"| {key}, {FORM_NAME[form]} | {n} | {len(rows)} | {pct(top(rows))} | {pct(1 / n)} | {100 * (top(rows) - 1 / n):+.0f} | {pct(top(hi))} ({len(hi)}) | {pct(top(lo))} ({len(lo)}) |")
    out += ["", "## Familiarity: does a well-trained mineral take the first name? (added on the operator's word, after the rows)", "",
            f"Over the right first names of samples that hold both a well-trained mineral (a level of {CS.TIER} appearances or more: Quartz, Calcite, Albite ...) and another. "
            "In conflict: the samples whose most abundant mineral (under flat: the tuple's first, no more abundant than the rest) is not a well-trained one.", "",
            "| model, form | curve | minerals | right first names | a well-trained mineral named | their share of the sample (chance) | in conflict | the most abundant named | a well-trained one named |",
            "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, form in shown:
        for c in ("flat", "linear", "log"):
            for n in NS:
                f = familiar_read([r for r in data[(key, form)][c]["rows"] if r["cat"] == "first" and r["size"] == n], levels or {}, hit)
                if f["rows"]:
                    out.append(f"| {key}, {FORM_NAME[form]} | {c} | {n} | {f['rows']} | {pct(f['familiar'])} | {pct(f['chance'])} | {f['conflict']} | {pct(f['abundant'])} | {pct(f['familiar_in_conflict'])} |")
    for key, form in shown:
        d = data[(key, form)]
        out += ["", f"## {key}, {FORM_NAME[form]}", "", "### O1. The first name on the whole block", "",
                "| curve | minerals | the first name right | of the right: the most abundant mineral | chance | the corpus's first | the place named, 0 = most abundant, 1 = least |", "|---|---|---|---|---|---|---|"]  # fmt: skip
        for c in ORDER:
            for n in NS:
                rows = [r for r in d[c]["rows"] if r["cat"] == "first" and r["size"] == n]
                if not rows:
                    continue
                s = step_read(rows, hit)
                q = "–" if c == "twice" or s["quantile"] is None else f"{s['quantile']:.2f}"
                out.append(f"| {c} | {n} | {pct(mean([r['greedy_class'] == 'missing' for r in rows]))} | {pct(s['top'])} ({s['right']}) | {pct(s['chance'])} | {pct(s['next'])} | {q} |")
        out += ["", "### O2. The gold-fed steps with two or more minerals left: which one is named", "",
                "| curve | minerals | the whole block, names declared: right answers | the most abundant left | chance | the corpus's next | the cleared block: right answers | the most abundant left | chance | the corpus's next |",
                "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for c in ("flat", "linear", "log"):
            for n in NS:
                w = step_read([r for r in d[c]["rows"] if r["cat"] == "declared" and r["size"] == n], hit)
                cl = step_read([r for r in d[c]["rows"] if r["cat"] == "remainder" and r["size"] == n], hit)
                if w["asked"] or cl["asked"]:
                    out.append(f"| {c} | {n} | {w['right']} of {w['asked']} | {pct(w['top'])} | {pct(w['chance'])} | {pct(w['next'])} | {cl['right']} of {cl['asked']} | {pct(cl['top'])} | {pct(cl['chance'])} | {pct(cl['next'])} |")
        out += ["", "### O2, past the tuple's first mineral (added after the control: the steps where that mineral is already declared or removed; the places left are exchangeable)", "",
                "| curve | minerals | the whole block: right answers | the most abundant left | chance | the cleared block: right answers | the most abundant left | chance |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for c in ("flat", "linear", "log"):
            for n in NS:
                w = step_read([r for r in d[c]["rows"] if r["cat"] == "declared" and r["size"] == n], hit, past_first=True)
                cl = step_read([r for r in d[c]["rows"] if r["cat"] == "remainder" and r["size"] == n], hit, past_first=True)
                if w["asked"] or cl["asked"]:
                    out.append(f"| {c} | {n} | {w['right']} of {w['asked']} | {pct(w['top'])} | {pct(w['chance'])} | {cl['right']} of {cl['asked']} | {pct(cl['top'])} | {pct(cl['chance'])} |")
        for kind, title in (("fresh", "O3. The fresh chain on its own names and its own assignments"), ("declared", "O4. The declared chain on its own names (the whole block)")):
            if not any(d[c][kind] for c in ORDER):
                continue
            out += ["", f"### {title}", "",
                    "| curve | minerals | minerals named | every mineral | names not in it, a chain | chains with two or more found | tau | wholly in abundance order | tau past the tuple's first (chains) | the first right name is the most abundant | named, by place |",
                    "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for c in ORDER:
                for n in NS:
                    rows = [r for r in d[c][kind] if r["size"] == n]
                    if not rows:
                        continue
                    s = chain_read(rows, hit)
                    tied = c in ("twice", "flat")
                    t = "–" if tied or s["tau"] is None else f"{s['tau']:+.2f}"
                    tp = "–" if c == "twice" or s["tau_past"] is None else f"{s['tau_past']:+.2f} ({s['two_past']})"
                    out.append(f"| {c} | {n} | {pct(s['share'], 1)} | {pct(s['every'], 1)} | {s['extra']:.2f} | {s['two']} of {s['chains']} | {t} | "
                               f"{'–' if tied else pct(s['in_order'])} | {tp} | {pct(s['first_top'])} | {' / '.join(pct(x) for x in s['by_place'])} |")  # fmt: skip
    out += ["", "## O5. The names a chain gives on its own: the next mineral, one lower in the chain, a repeat, or no mineral of the sample (added on the operator's word, after the rows)", "",
            "`next` = the most abundant mineral not yet named; `lower` = another mineral of the sample not yet named. Under `twice` and `flat` the places are tied past the first (flat: all of them), "
            "so `next` and `lower` are given together as `in the sample`. The look-alike columns: of the outsider names that are pool minerals, the share of their eight strongest reference bands on a band of the whole block "
            "and the share whose elements all stand in the sample's, each beside a pool mineral drawn at random; the last column is the sample's own minerals' bands on the block.", "",
            "| model, form | chain | curve | minerals | names | next | lower | repeat | not in the sample | of the names off the next: lower | repeat | not in the sample | the outsiders that are pool minerals | their bands on the block | a random mineral's | their elements in the sample's | a random mineral's | the sample's own bands |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, form in shown:
        for kind, what in (("fresh", "fresh"), ("declared", "declared")):
            for c in ORDER:
                for n in NS:
                    rows = [r for r in data[(key, form)][c][kind] if r["size"] == n]
                    if not rows:
                        continue
                    s = names_read(rows, hit)
                    tied = c in ("twice", "flat")
                    o = outsider_read(rows, CURVES.get(c, c), form, pool[0], pool[1], hit) if pool else {}
                    both = pct((s["next"] or 0) + (s["lower"] or 0)) if s["names"] else "–"
                    out.append(f"| {key}, {FORM_NAME[form]} | {what} | {c} | {n} | {s['names']} | {'in the sample: ' + both if tied else pct(s['next'])} | {'–' if tied else pct(s['lower'])} | {pct(s['repeat'])} | {pct(s['outsider'])} | "
                               f"{'–' if tied else pct(s['off_lower'])} | {'–' if tied else pct(s['off_repeat'])} | {'–' if tied else pct(s['off_outsider'])} | {pct(o.get('pool'))} | {pct(o.get('bands'))} | {pct(o.get('random_bands'))} | "
                               f"{pct(o.get('elements'))} | {pct(o.get('random_elements'))} | {pct(o.get('own_bands'))} |")  # fmt: skip
    out += ["", "### O5 by the name's position in its chain: the next mineral / one lower in the chain / no mineral of the sample, % of the chains that gave a name there", "",
            "| model, form | chain | curve | minerals | name 1 | name 2 | name 3 | name 4 | name 5 | after a chain's first outsider, the names that are outsiders too |", "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for key, form in shown:
        for kind in ("fresh", "declared"):
            for c in ("linear", "log"):
                for n in NS:
                    rows = [r for r in data[(key, form)][c][kind] if r["size"] == n]
                    if not rows:
                        continue
                    b = names_by_position(rows, hit)
                    cells = [f"{pct(x[1] / x[0])} / {pct(x[2] / x[0])} / {pct(x[3] / x[0])} ({x[0]})" if x[0] else "–" for x in b["pos"]]
                    out.append(f"| {key}, {FORM_NAME[form]} | {kind} | {c} | {n} | {' | '.join(cells)} | {pct(b['after'])} of {b['after_names']} |")
    out += ["", "Tau: Kendall's, the places of the minerals a chain found against the order it named them (+1 = from the most abundant down). "
            "Under `twice` and `flat` the places after the first are tied (no abundance order to follow): tau is not given; under `flat` the tau past the tuple's first mineral is the control (no order: 0).", ""]  # fmt: skip
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="the one-decision rows for one curve and form (bf16, greedy)")
    ap.add_argument("--scheme", default="linear", help="phase_scaling's scheme: equal (flat), linear, log")
    ap.add_argument("--form", choices=CS.FORMS, default="libs")
    ap.add_argument("--model", default=CS.MODEL)
    ap.add_argument("--label", default=CS.LABEL)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tuples", type=int, default=TUPLES)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--rows", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.run:
        return run(args)
    import probe_xml7 as p7

    data = {(key, form): load(label, form) for key, label, _ in MODELS for form in CS.FORMS}
    _, by, peaks, levels = CS.pool_and_tuples(CS.SEED, TUPLES)
    text = report(data, p7.hit, levels, (by, peaks))
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
