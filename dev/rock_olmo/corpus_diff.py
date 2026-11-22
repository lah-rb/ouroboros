#!/usr/bin/env python3
"""The diff row, flat, on singles and two-phase samples -- and the remainder's name row re-rendered with the line the
diff writes (PROCEDURE §31k, r64; the operator, 2026-11-20: "Flat rows training the diff seems like the best potential
extension for this mission. sticking with singles and doubles like the rest of the corpus ..."; then, on the four open
choices: "Steered or close is a good starting spot", "Train it where it falls", "Train as the diff would write it. We
will pay special attention to the final results.", "let's start at 28d's level and see what the results look like").

The fresh chain asks each later name beside the read's elements the names so far do not explain; that subtraction
takes the elements a named mineral shares with one still in the block (§31i). The diff row (xml11) is asked instead:

    <sample>
    <elements>C Ca Cu H O S</elements>                    the read: the sample's whole element set
    <raman resolution_cm1="1">...</raman>                 the bands no declared phase owns
    <phase id="1"><species>Calcite</species></phase>      the phases named so far
    <left>▢</left>                                        the line's elements the block still holds, or the stop
    </sample>

and its answer is the <elements> line of the next name ask. Built here, every mineral the same number of times:

  diff          a two-phase sample with LIBS, its first phase named and its bands taken: the answer is the second
                phase's element set. PER a mineral as the second phase and PER as the first; the partners STEERED
                (diff_pairing: a partner that shares a rarer element counts more, one that lacks the first mineral's
                common elements more), so the uncommon elements are put back about a third of the time, not never.
  name          the same sample's remainder name row (r60's row, corpus_remainder) with the line as the diff writes
                it: the second phase's whole element set, not only what the first name left.
  nothing left  the stop: once every phase is named, on what an under-claiming assignment leaves (each phase's
                weakest own band; a single's two or three weakest) -- on DONE_SHARE of the two-phase samples and
                PER_SINGLE singles a mineral. Real bands of named minerals only: never a random-position band
                (the operator's ruling: junk is a test, not a row).

No pair of a --forbid list is drawn. The corpus written: these rows, a REFRESH share of the base quarters' own
samples (whole samples, drawn within each kind; the base's remainder name rows with LIBS left out: they carry the
line as the removal left it) and the base's validation rows.

  ./.venv/bin/python corpus_diff.py --base ~/corpora/rock-olmo-training/v7/stage2a10g_q{1,2,3,4} --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json --refresh 0.10 --forbid bench/xml10/dose_probe_pairs.json ... \\
      --out ~/corpora/rock-olmo-training/v7/stage2a11d
"""

from __future__ import annotations

import collections
import json
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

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
import diff_pairing as DP  # noqa: E402

MARK, STOP = x9.MARK, x9.STOP
PER = 24  # two-phase samples a mineral as the second phase, and as the first
PER_SINGLE = 8  # nothing-left rows a mineral on its own leftover bands
DONE_SHARE = 0.25  # of the two-phase samples: the nothing-left row after both names
LAM, GAM = 1.0, 3.0  # the steer (diff_pairing's "steered")
ROUNDS = 8  # re-pairing rounds for the draws the floor or the order refused
SEED = 20261120
CFG: dict = {}
STATS: collections.Counter = collections.Counter()
PLAN: dict = {}


# ── the rows (pure; tested) ───────────────────────────────────────────
def left_bands(s: x2.Sample, k: int) -> list:
    """The bands none of the first k phases of an ORDERED sample owns, in position order: what exact assignments of
    those phases leave."""
    gone = set(range(k))
    return [(b, r, o) for b, r, o in sorted(s.bands, key=lambda x: x[0]) if not (o & gone)]


def held(s: x2.Sample, k: int) -> str | None:
    """The diff's answer after the first k phases: the elements the phases not yet named hold, as an elements line
    writes them; None when every phase is named."""
    els = sorted({e for _, e in s.phases[k:] for e in e.split()})
    return " ".join(els) or None


def stragglers(s: x2.Sample, rng: random.Random) -> list:
    """What an under-claiming assignment leaves once every phase is named: each phase's weakest band of its own; for
    a single its two or three weakest (never all of them). Real bands only -- no band without an owner."""
    own = [sorted(((r, b, o) for b, r, o in s.bands if o == frozenset({i})), key=lambda x: (x[0], x[1])) for i in range(len(s.phases))]
    if len(s.phases) == 1:
        n = min(rng.choice((2, 3)), len(own[0]) - 1)
        pick = own[0][:n] if n >= 2 else []
    else:
        pick = [o[0] for o in own if o]
        if len(pick) < len(s.phases):
            pick = []
    return sorted(((b, r, o) for r, b, o in pick), key=lambda x: x[0])


def diff_doc(s: x2.Sample, k: int, block: list) -> str:
    """The diff document with its blank: the whole element set, the block, the first k phases named, the <left> line."""
    names = [n for n, _ in s.phases]
    return x8.doc(x4.elements_line(x4.elements_of(s)), x6.block(s, bands=block), x6.phases_text(names[:k]), f"<left>{MARK}</left>")


def diff_parts(s: x2.Sample, k: int, block: list) -> tuple[str, str]:
    """((prefix, suffix)) of the diff document: the whole element set, the block, the first k phases named, the blank."""
    return x6.split(diff_doc(s, k, block))


def dose_ask(s: x2.Sample, **meta) -> dict:
    """A probe ask of the dose arm (diff_dose.py) on an ORDERED two-phase sample after its first name: the document
    the probe wraps as the model's own prompt, and what element_removal.score_diff reads -- the line, the elements the
    name took, the elements the block still holds."""
    return {"doc": diff_doc(s, 1, left_bands(s, 1)), "read": x4.elements_of(s), "taken": " ".join(sorted(s.phases[0][1].split())), "truth": held(s, 1), **meta}


def _row(s: x2.Sample, ex: str, kind: str, variant: str, parts: tuple, completion: str, k: int, block: list, rng: random.Random, **meta) -> dict:
    order = cx.ORDERS[rng.random() < 0.5]
    return {"ex_id": f"{ex}:{kind}:{k}", "species": s.phases[min(k, len(s.phases) - 1)][0], "phases": [p for p, _ in s.phases], "kind": kind, "variant": variant, "order": order,
            "form": kind.split(":", 1)[1], "prompt": x8.fim_wrap(parts[0], "", parts[1], order), "completion": completion, "val": False, "grid": s.grid, "rel": s.show_rel,
            "libs": bool(s.libs), "libs_bare": bool(s.libs) and s.libs_bare, "phase_index": k, "n_phases": len(s.phases), "stop": completion == STOP,
            "bands_shown": [b for b, _, _ in block], **meta}  # fmt: skip


def diff_row(s: x2.Sample, ex: str, rng: random.Random, **meta) -> dict | None:
    """The diff row of an ORDERED two-phase sample with LIBS after its first name; None when the second phase keeps
    under MIN_OWN bands of its own (the chain asks no second name there)."""
    block = left_bands(s, 1)
    if len(s.phases) != 2 or not s.libs or sum(1 for _, _, o in block if 1 in o) < R.MIN_OWN:
        return None
    return _row(s, ex, "x11:diff", "diff", diff_parts(s, 1, block), held(s, 1), 1, block, rng, **meta)


def name_row(s: x2.Sample, ex: str, rng: random.Random, **meta) -> dict | None:
    """The same sample's remainder name row with the line as the diff writes it (the second phase's whole set);
    corpus_remainder's row otherwise, byte for byte."""
    block = left_bands(s, 1)
    if len(s.phases) != 2 or not s.libs or sum(1 for _, _, o in block if 1 in o) < R.MIN_OWN:
        return None
    name = s.phases[1][0]
    parts = x6.split(x8.doc(x4.elements_line(held(s, 1)), x6.block(s, bands=block), x6.phases_text([name], 0)))
    row = _row(s, ex, "x10:elslot", "remainder_diff", parts, name, 0, block, rng, rem_leader=s.phases[0][0], **meta)
    row.update(species=name, phases=[name], n_phases=1, ex_id=f"{ex}:x10:elslot:1")
    return row


def done_row(s: x2.Sample, ex: str, rng: random.Random, **meta) -> dict | None:
    """The nothing-left row: every phase named, the block their own leftover bands, the answer the stop."""
    block = stragglers(s, rng)
    if not s.libs or len(block) < 2:
        return None
    k = len(s.phases)
    return _row(s, ex, "x11:diff", "diff_done", diff_parts(s, k, block), STOP, k, block, rng, **meta)


# ── the plan: flat in both places, steered ────────────────────────────
def weights(names: list[str], elements: dict, lam: float, gam: float):
    """The steer as a matrix [first, second]: diff_pairing's weight for every ordered pair."""
    import numpy as np

    els = sorted({e for m in names for e in elements[m]})
    M = np.array([[e in elements[m] for e in els] for m in names], dtype=float)
    f = M.mean(0)
    rare = np.array([e not in DP.COMMON for e in els])
    shared = (M[:, rare] / f[rare]) @ M[:, rare].T
    lacking = M[:, ~rare] @ (1 - M[:, ~rare]).T
    return (1 + lam * shared) * gam**lacking


def plan(names: list[str], W, lead: dict, follow: dict, forbid: set, seed: int, by: str = "first") -> list[tuple[str, str]]:
    """[(first, second)] for what each mineral still owes: every first place drawn a partner by the steer over the
    minerals that still owe a second place (never itself, never a forbidden pair). `by` "second": every second place
    draws its first the same way (the dose arm lifts a few minerals in one place and spreads their partners flat)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    idx = {m: i for i, m in enumerate(names)}
    if by == "second":
        owe = np.array([float(lead[m]) for m in names])
        order = [m for m in names for _ in range(follow[m])]
        rng.shuffle(order)
        out = []
        for b in order:
            w = W[:, idx[b]] * owe
            w[idx[b]] = 0.0
            for a in forbid.get(b, ()) if isinstance(forbid, dict) else ():
                if a in idx:
                    w[idx[a]] = 0.0
            t = w.sum()
            if t <= 0:
                continue
            j = int(rng.choice(len(names), p=w / t))
            owe[j] -= 1
            out.append((names[j], b))
        return out
    owe = np.array([float(follow[m]) for m in names])
    order = [m for m in names for _ in range(lead[m])]
    rng.shuffle(order)
    out = []
    for a in order:
        w = W[idx[a]] * owe
        w[idx[a]] = 0.0
        for b in forbid.get(a, ()) if isinstance(forbid, dict) else ():
            if b in idx:
                w[idx[b]] = 0.0
        t = w.sum()
        if t <= 0:
            continue
        j = int(rng.choice(len(names), p=w / t))
        owe[j] -= 1
        out.append((a, names[j]))
    return out


def group_shares(back: dict, asked: dict) -> dict:
    """Of the times an element the first name holds is asked, how often the second holds it too: oxygen, hydrogen,
    the three other common elements, the rest (the corpus's put-back share by group)."""
    groups = (("O", ("O",)), ("H", ("H",)), ("Si Ca Al", ("Si", "Ca", "Al")), ("the others", tuple(e for e in asked if e not in DP.COMMON)))
    return {k: round(sum(back.get(e, 0) for e in els) / max(1, sum(asked.get(e, 0) for e in els)), 4) for k, els in groups}


# ── the build hook ────────────────────────────────────────────────────
def draw(ctx: dict, leader: str, follower: str, i: int, tries: int = 6):
    """corpus_remainder.draw with LIBS on every sample (the diff reads an elements line)."""
    lv, profile = ctx["lv"], ctx["profile"]
    rng = random.Random(f"diff|{leader}|{follower}|{i}")
    shares, scales = list(R.SHARES), list(profile["plan_scales"])
    rng.shuffle(shares)
    rng.shuffle(scales)
    recs = [ctx["by_name"][leader], ctx["by_name"][follower]]
    for t in range(tries):
        share, scale = shares[t % len(shares)], scales[(t // len(shares)) % len(scales)]
        comp = x8._components(recs, ctx["reals"], ctx["canon"], rng, profile.get("real_mix_share", 0.0))
        s = ctx["admit"](x2.mixture_sample(recs, comp, "diff", i, t, *ctx["arm"], libs=True, impurity_share=lv["mix_impurity_share"], pool=ctx["pool"],
                                           min_later_bands=lv["min_later_bands"], inst_floor=ctx["inst_floor"], major_share=share, floor_scale=scale),
                         "diff mix2")  # fmt: skip
        if s is None or len(s.phases) != 2:
            continue
        s = x7.ordered(s, rng)
        if s.phases[1][0] == follower:
            return s, share, scale
    return None


def single(ctx: dict, m: str, j: int):
    """A single-phase sample with LIBS, the recipe's own call (a varied re-measurement; under the floor the canonical
    spectrum, as the plan's clean draw does)."""
    lv, profile = ctx["lv"], ctx["profile"]
    for exact in (False, True):
        s = ctx["admit"](x2.single_sample(ctx["by_name"][m], ctx["canon"][m], ctx["pool"], "diff-single", m, j, *ctx["arm"], exact=exact, severity=profile["severity"], libs=True,
                                          impurity_exact_share=lv["impurity_exact_share"], inst_floor=ctx["inst_floor"]), "diff single")  # fmt: skip
        if s is not None:
            return s
    return None


def dose_rows(ctx: dict, fh, cfg: dict) -> None:
    """The dose arm's held-out pairs (cfg["dose_pairs"]: [named, left, cell, mineral], none of them drawn for a
    training row): each a two-phase sample by the recipe's own call, written as a probe ask (cfg["asks"]) and, for the
    first cfg["val_per"] asks of a cell's mineral, as a validation row of the set diff_<cell>."""
    seen: collections.Counter = collections.Counter()
    with open(cfg["asks"], "w", encoding="utf-8") as out:
        for j, (a, b, cell, mineral) in enumerate(cfg["dose_pairs"]):
            got = None
            for t in range(4):
                d = draw(ctx, a, b, 10_000_000 + 10 * j + t)
                if d is not None:
                    row = diff_row(d[0], f"x8:{a}:dose:{b}:{j}", random.Random(f"dose-row|{j}"), diff_share=d[1], diff_scale=d[2], dose_cell=cell)
                    if row is not None:
                        got = (d, row)
                        break
            if got is None:
                STATS["dose asks refused"] += 1
                continue
            (s, share, scale), row = got
            out.write(json.dumps(dose_ask(s, cell=cell, mineral=mineral, named=a, left=b, share=share, scale=scale, j=j), ensure_ascii=False) + "\n")
            STATS[f"dose asks {cell}"] += 1
            if seen[(cell, mineral)] < cfg["val_per"]:
                seen[(cell, mineral)] += 1
                row.update(val=True, val_set=f"diff_{cell}")
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                STATS[f"val rows diff_{cell}"] += 1


def diff_rows(ctx: dict) -> list[dict]:
    """corpus_xml5.build's plan hook: the rows written to CFG["rows"]; returns none (the build's own output is discarded)."""
    cfg = CFG
    names = sorted(n for n in ctx["train_names"] if n in cfg["pool"])
    elements = {m: frozenset(x8.SPECIES_ELEMENTS[m].split()) for m in names}
    W = weights(names, elements, cfg["lam"], cfg["gam"])
    forbid: dict = collections.defaultdict(set)
    for pr in cfg["forbid"]:
        a, b = tuple(pr)
        forbid[a].add(b)
        forbid[b].add(a)
    # one flat pass (r64), or the dose arm's passes: each its own quotas, the place its partners are drawn from, and a tag on its rows
    passes = cfg.get("passes") or [{"tag": "", "by": "first", "lead": cfg.get("lead") or dict.fromkeys(names, cfg["per"]), "follow": cfg.get("follow") or dict.fromkeys(names, cfg["per"])}]
    led, followed, pairs = collections.Counter(), collections.Counter(), collections.Counter()
    back, asked = collections.Counter(), collections.Counter()
    by_pass: dict = {}
    with open(cfg["rows"], "w", encoding="utf-8") as fh:
        i = 0
        for pi, ps_ in enumerate(passes):
            lead, follow = {m: int(ps_["lead"].get(m, 0)) for m in names}, {m: int(ps_["follow"].get(m, 0)) for m in names}
            tag = {"dose_arm": ps_["tag"]} if ps_["tag"] else {}
            pb, pa, pn = collections.Counter(), collections.Counter(), 0
            for rnd in range(cfg["rounds"]):
                todo = plan(names, W, lead, follow, forbid, cfg["seed"] + 1000 * pi + rnd, by=ps_["by"])
                if not todo:
                    break
                for a, b in todo:
                    if lead[a] <= 0 or follow[b] <= 0:
                        continue
                    i += 1
                    d = draw(ctx, a, b, i)
                    if d is None:
                        STATS["draws refused"] += 1
                        continue
                    s, share, scale = d
                    ex, rr = f"x8:{a}:diff:{b}:{i}", random.Random(f"diff-row|{i}")
                    rows = [diff_row(s, ex, rr, diff_share=share, diff_scale=scale, **tag), name_row(s, ex, rr, rem_share=share, rem_scale=scale, **tag)]
                    if rows[0] is None:
                        STATS["under the floor"] += 1
                        continue
                    if rr.random() < cfg["done_share"]:
                        done = done_row(s, ex, rr, **tag)
                        rows.append(done)
                        STATS["nothing left, two-phase"] += done is not None
                    for r in rows:
                        if r is not None:
                            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                            STATS[f"rows {r['kind']} {r['variant']}"] += 1
                    lead[a] -= 1
                    follow[b] -= 1
                    led[a] += 1
                    followed[b] += 1
                    pairs[(a, b)] += 1
                    asked.update(elements[a])
                    back.update(elements[a] & elements[b])
                    pa.update(elements[a])
                    pb.update(elements[a] & elements[b])
                    pn += 1
                    STATS["two-phase samples"] += 1
                    STATS[f"bands {min(len(rows[0]['bands_shown']), 8)}"] += 1
                STATS["rounds"] += 1
            if ps_["tag"]:
                by_pass[ps_["tag"]] = {"samples": pn, "put_back_when_asked": group_shares(pb, pa)}
        if cfg.get("dose_pairs"):
            dose_rows(ctx, fh, cfg)
        if cfg.get("facies_rows"):
            import corpus_facies as CF

            PLAN.update(facies=CF.facies_rows(ctx, fh, cfg))
        singles = collections.Counter()
        for m in names:
            for j in range(3 * cfg["per_single"]):
                if singles[m] >= cfg["per_single"]:
                    break
                s = single(ctx, m, j)
                if s is None:
                    STATS["singles refused"] += 1
                    continue
                r = done_row(x7.ordered(s, random.Random(f"diff-single|{m}|{j}")), f"x8:{m}:diffsingle:{j}", random.Random(f"diff-single-row|{m}|{j}"))
                if r is None:
                    STATS["singles with too few bands"] += 1
                    continue
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                singles[m] += 1
                STATS[f"rows {r['kind']} single"] += 1
    if by_pass:
        PLAN.update(dose={"passes": by_pass, "first_place": dict(led), "second_place": dict(followed), "all_rows_put_back_when_asked": group_shares(back, asked)})
    if cfg.get("before"):  # a top-up: what every mineral stands at with the base's rows counted in
        b1, b2 = cfg["before"]
        after = lambda b, c: (lambda v: [v[0], v[len(v) // 2], v[-1]])(sorted(b.get(m, 0) + c.get(m, 0) for m in names))  # noqa: E731
        PLAN.update(top_up={"to": cfg["top_up"], "first_place_after_min_median_max": after(b1, led), "second_place_after_min_median_max": after(b2, followed),
                            "short_first": sum(b1.get(m, 0) + led.get(m, 0) < cfg["top_up"] for m in names), "short_second": sum(b2.get(m, 0) + followed.get(m, 0) < cfg["top_up"] for m in names),
                            "put_back_when_asked": group_shares(back, asked)})  # fmt: skip
    q = lambda c: (lambda v: [v[0], v[len(v) // 2], v[-1]])(sorted(c.get(m, 0) for m in names))  # noqa: E731
    tot = sum(back.values())
    PLAN.update(minerals=len(names), per=cfg["per"], per_single=cfg["per_single"], done_share=cfg["done_share"], steer=[cfg["lam"], cfg["gam"]], seed=cfg["seed"],
                forbidden_pairs=len(cfg["forbid"]), first_place_min_median_max=q(led), second_place_min_median_max=q(followed), singles_min_median_max=q(singles),
                short_first=sum(led[m] < cfg["per"] for m in names), short_second=sum(followed[m] < cfg["per"] for m in names),
                distinct_pairs=len(pairs), pairs=sum(pairs.values()),
                put_back={"a_row": round(tot / max(1, sum(pairs.values())), 3), **{k: round(sum(back[e] for e in els) / max(1, tot), 4) for k, els in
                          (("O", ["O"]), ("H", ["H"]), ("Si Ca Al", ["Si", "Ca", "Al"]), ("the others", [e for e in back if e not in DP.COMMON]))}},
                put_back_when_asked={e: round(back[e] / asked[e], 4) for e in sorted(asked)})  # fmt: skip
    return []


# ── the refresh and the corpus ────────────────────────────────────────
def visits(corpus: str) -> tuple[dict, dict]:
    """({mineral: its diff rows as the first name}, {mineral: as the mineral left}) of a built corpus's train rows."""
    first, second = collections.Counter(), collections.Counter()
    with open(os.path.join(os.path.expanduser(corpus), "docs", "xml_fim.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if '"x11:diff"' in line and '"variant": "diff"' in line:
                r = json.loads(line)
                if not r.get("val") and len(r["phases"]) == 2:
                    first[r["phases"][0]] += 1
                    second[r["phases"][1]] += 1
    return dict(first), dict(second)


def owed(names: list[str], before: tuple[dict, dict], to: int) -> tuple[dict, dict]:
    """What each mineral still owes in each place to stand at `to` visits (never under zero)."""
    return ({m: max(0, to - before[0].get(m, 0)) for m in names}, {m: max(0, to - before[1].get(m, 0)) for m in names})


def refresh_units(units: dict, share: float, seed: int, tag: str) -> set:
    """`share` of a base quarter's units, drawn within each kind."""
    by_kind: dict = collections.defaultdict(list)
    for u, (kind, _) in units.items():
        by_kind[kind].append(u)
    out = set()
    for kind in sorted(by_kind):
        us = sorted(by_kind[kind])
        random.Random(f"diff-refresh|{seed}|{tag}|{kind}").shuffle(us)
        out.update(us[: round(share * len(us))])
    return out


def stale(r: dict) -> bool:
    """A base row this corpus leaves out: the remainder name row with the line as the removal left it."""
    return r.get("variant") == "remainder" and r["kind"] == "x10:elslot"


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
    ap.add_argument("--per", type=int, default=PER)
    ap.add_argument("--per-single", type=int, default=PER_SINGLE)
    ap.add_argument("--done-share", type=float, default=DONE_SHARE)
    ap.add_argument("--lam", type=float, default=LAM)
    ap.add_argument("--gam", type=float, default=GAM)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--refresh", type=float, default=0.10, help="the share of each base quarter's units refreshed")
    ap.add_argument("--forbid", action="append", default=[], help='a probe\'s pair list ({"pairs": [[a, b, ...]]}) whose pairs are not drawn (repeatable)')
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--dose", default="", help="the dose arm's cells and held-out pairs (diff_dose.py --cells): the lifted minerals' rows alone are drawn, their partners spread flat; "
                    "the pairs are written as probe asks and validation sets, never as training rows")
    ap.add_argument("--extra", type=int, default=72, help="--dose: the lifted place's rows a lifted mineral")
    ap.add_argument("--spread", type=int, default=4, help="--dose: the most rows a mineral partners a lifted one in the other place")
    ap.add_argument("--val-per", type=int, default=6, help="--dose: the asks of a cell's mineral that are also validation rows")
    ap.add_argument("--arm-note", default="", help="the manifest's line for the corpus")
    ap.add_argument("--top-up", type=int, default=0, help="with --count-from: every mineral drawn up to this many diff rows in each place, the base's rows counted in (in place of --per)")
    ap.add_argument("--count-from", action="append", default=[], help="--top-up: a built corpus whose diff rows are counted (repeatable)")
    ap.add_argument("--dose-probe", default="", help="the dose arm's cells and held-out pairs as probe asks and validation sets only: the pairs are forbidden, the rows stay flat")
    ap.add_argument("--facies", type=int, default=0, help="this many facies first-name rows (corpus_facies), their held-out compositions as validation sets and probe asks")
    args = ap.parse_args(argv)
    bases, out = [os.path.expanduser(b) for b in args.base], os.path.expanduser(args.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: stopping")
    mpool, _, _ = pm.load_pool(pl.RECORDS)
    forbid = {frozenset(x[:2]) for p in args.forbid for x in json.load(open(os.path.expanduser(p)))["pairs"]}
    os.makedirs(os.path.join(out, "docs"))
    CFG.update(rows=os.path.join(out, "docs", "diff.jsonl"), per=args.per, per_single=args.per_single, done_share=args.done_share, lam=args.lam, gam=args.gam,
               rounds=args.rounds, forbid=forbid, seed=args.seed, pool=set(mpool))  # fmt: skip
    if args.top_up:
        b1, b2 = collections.Counter(), collections.Counter()
        for c in args.count_from:
            f, t = visits(c)
            b1.update(f)
            b2.update(t)
        lead, follow = owed(sorted(mpool), (b1, b2), args.top_up)
        CFG.update(lead=lead, follow=follow, before=(dict(b1), dict(b2)), top_up=args.top_up)
    if args.dose_probe:
        dose = json.load(open(os.path.expanduser(args.dose_probe)))
        forbid |= {frozenset(x[:2]) for x in dose["pairs"]}
        CFG.update(forbid=forbid, dose_pairs=[tuple(x) for x in dose["pairs"]], asks=os.path.join(out, "docs", "dose_asks.jsonl"), val_per=args.val_per)
    if args.facies:
        CFG.update(facies_rows=args.facies, facies_asks=os.path.join(out, "docs", "facies_asks.jsonl"))
    if args.dose:
        import diff_dose as DD

        dose = json.load(open(os.path.expanduser(args.dose)))
        forbid |= {frozenset(x[:2]) for x in dose["pairs"]}
        CFG.update(forbid=forbid, passes=DD.quotas(dose["cells"], sorted(mpool), args.extra, args.spread), dose_pairs=[tuple(x) for x in dose["pairs"]],
                   asks=os.path.join(out, "docs", "dose_asks.jsonl"), val_per=args.val_per)  # fmt: skip
    x9.ASSIGN["form"] = "bands"
    x9.ASSIGN["clean_share"] = float(S.PROFILE["assign_clean_share"])
    x8.STOPS.update(S.PROFILE["stop_shares"])
    recs = json.load(open(os.path.join(os.path.expanduser(args.src), "docs", "xml_records.json")))
    x8.SPECIES_ELEMENTS.update({r.species: cx.record_elements(r) for r in x8.load_records(recs)})
    scratch = out + "_build"
    argv5 = ["--profile", "staged31", "--src", os.path.expanduser(args.src), "--out", scratch] + (["--real-pool", os.path.expanduser(args.real_pool)] if args.real_pool else [])
    rc = x5.main(argv5, version="xml10", profiles={"staged31": S.PROFILE}, fact_rows_fn=x7.fact_rows, kind_prefix="x10:", rows_fn=x9.rows_for_sample,
                 worked_fn=lambda s, el: None, census_fn=lambda rows: {}, plan_fn=diff_rows, records_fn=x8.load_records)  # fmt: skip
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
            keep = refresh_units(units, args.refresh, args.seed, os.path.basename(base))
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
                    if stale(r):
                        n["stale left out"] += 1
                        continue
                    fh.write(line)
                    n["refresh"] += 1
                    n[f"refresh {r['kind']}"] += 1
        for line in val:
            fh.write(line)
    os.remove(CFG["rows"])
    open(os.path.join(out, "docs", "xml_plain.jsonl"), "w").close()
    shutil.copyfile(os.path.join(bases[0], "docs", "xml_records.json"), os.path.join(out, "docs", "xml_records.json"))
    man = {"arm": args.arm_note or "xml11: the diff row, flat and steered, on two-phase samples and singles; the remainder name row with the diff's line; a refresh of the base (§31k, r64)",
           "schema": "xml11", "base": bases, "rows": {"train": n["new"] + n["refresh"], "val": len(val) + n["new val"]}, "new_rows": n["new"], "new_val_rows": n["new val"], "refresh_rows": n["refresh"],
           "refresh_share": args.refresh, "refresh_by_kind": {k[8:]: v for k, v in sorted(n.items()) if k.startswith("refresh ")}, "stale_left_out": n["stale left out"],
           "stats": dict(STATS), "plan": PLAN, "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
    json.dump(man, open(os.path.join(out, "docs_manifest.json"), "w"), indent=1)
    p = PLAN
    print(f"diff: {p['minerals']} minerals; two-phase samples {STATS['two-phase samples']:,} (first place {p['first_place_min_median_max']}, second {p['second_place_min_median_max']}; "
          f"short {p['short_first']} / {p['short_second']}; distinct pairs {p['distinct_pairs']:,}); nothing left: two-phase {STATS['nothing left, two-phase']:,}, singles {p['singles_min_median_max']}; "
          f"refused {STATS['draws refused']:,}, under the floor {STATS['under the floor']:,}; put back a row {p['put_back']['a_row']} (O {p['put_back']['O']:.0%}, H {p['put_back']['H']:.0%}, "
          f"Si Ca Al {p['put_back']['Si Ca Al']:.0%}, the others {p['put_back']['the others']:.0%}); new rows {n['new']:,} + refresh {n['refresh']:,} ({n['stale left out']:,} stale left out) + {len(val):,} val")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
