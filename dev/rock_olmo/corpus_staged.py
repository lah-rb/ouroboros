#!/usr/bin/env python3
"""The staged-exposure corpora (PROCEDURE §31d; the operator, 2026-11-11: "Go ahead with the resume and 25%
rehearsal and saving the the quarter-point checkpoints. Keep replay low for now"). A continuation of p31b's held
stage that raises chosen minerals to set numbers of training appearances, to read how the assignment tracks
exposure with the mineral held fixed (§31c found the whole mask flat under ~500 appearances and steep above, with
five minerals over 2,000).

The design (pairing B of §31d):
  the staged minerals   trained, non-val, in the probe's mixture pool, with ELIGIBLE held-corpus appearances in the
                        base corpus (the flat part of §31c's curve); N_PER_LEVEL drawn to each of LEVELS at random
  an appearance         a held-corpus sample showing the mineral as a phase (any kind), seen once -- the base
                        corpus's own count per mineral is read from its rows, and each mineral gets its level minus that
  the added samples     two-phase mixtures of two STAGED minerals (one sample is an appearance for both), partners by
                        a configuration draw over the quotas, built by the recipe's own sampler, floor and rows
                        (corpus_xml8's planned-mixture call, corpus_xml9's rows in the written-bands form): the
                        primary's share drawn from the plan's walk (so each mineral leads about half its samples), the
                        floor scale from the plan's scales, a draw under the floor retried at another share / scale
                        and, failing all, its two appearances re-paired
  the quarters          every added sample goes to the quarter where its two minerals have the fewest so far, so each
                        mineral's additions arrive in equal quarters and the weights saved after each quarter hold
                        every mineral at existing + q/4 of its additions
  the rehearsal         REHEARSAL of the base corpus's samples that show no staged mineral (drawn within each kind),
                        spread over the quarters with the base's validation rows in each: the other minerals and the
                        other row kinds stay in the stream, and no staged mineral gains an uncounted appearance

  ./.venv/bin/python corpus_staged.py --base ~/corpora/rock-olmo-training/v7/stage2a10b --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json --out ~/corpora/rock-olmo-training/v7/stage2a10d

writes <out>_q1 .. <out>_q4 (docs/xml_fim.jsonl, docs_manifest.json; package_xml.py packs each) and <out>_plan.json
(the minerals, their levels, what the base showed, what each quarter adds).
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

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import corpus_xml7 as x7  # noqa: E402
import corpus_xml8 as x8  # noqa: E402
import corpus_xml9 as x9  # noqa: E402
import train_pairs as tp  # noqa: E402

LEVELS = (500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000)
N_PER_LEVEL = 20
ELIGIBLE = (150, 250)  # the base corpus's held appearances a staged mineral may already have
QUARTERS = 4
REHEARSAL = 0.25
SEED = 20261111
ZERO = ("single_exact", "single_varied", "lookup_exact", "lookup_light", "lookup_varied", "mixtures", "real_variants",
        "libs_only_per_species", "fact_per_blank", "pack_variants", "recall_per_species", "common_mixtures", "off_graph")  # fmt: skip
#: the recipe's profile with every per-species draw off: the build then makes only what `staged_rows` asks for
PROFILE = {**x9.PROFILES["budget31"], **{k: 0 for k in ZERO}, "needs_common": False, "plan": "staged"}
CFG: dict = {}  # set by main(): base, out, levels, n_per_level, seed, quarters, rehearsal, pool (the probe's mixture pool names)
PLAN: dict = {}  # filled by staged_rows(): the design and what was realised


# ── the base corpus ───────────────────────────────────────────────────
def base_index(base: str) -> tuple[collections.Counter, dict, list[str]]:
    """(held appearances a species, {sample stem or fact id: (kind, phases)} of the train rows, the val rows' lines)
    from the base corpus's rows. A sample is its rows' common stem; a fact row is its own unit and no appearance."""
    counts: collections.Counter = collections.Counter()
    units: dict = {}
    val_lines: list[str] = []
    with open(os.path.join(base, "docs", "xml_fim.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("val"):
                val_lines.append(line)
                continue
            sk = tp.stem_kind(r["ex_id"])
            unit, kind = (sk[0], sk[1]) if sk else (r["ex_id"], "fact")
            if unit not in units:
                units[unit] = (kind, tuple(r["phases"]))
                if sk:
                    counts.update(set(r["phases"]))
    return counts, units, val_lines


def choose(counts: collections.Counter, names: list[str], levels, n_per: int, eligible: tuple[int, int], seed: int, include=()) -> dict[str, int]:
    """{mineral: level}: `n_per` minerals to each level, drawn at random from those with `eligible` base appearances;
    `include` (§31e: an earlier plan's minerals, staged again) take the first places, the draw fills the rest."""
    pool = sorted(n for n in names if eligible[0] <= counts.get(n, 0) <= eligible[1])
    need = n_per * len(levels)
    first = sorted(set(include))
    if set(first) - set(pool):
        raise SystemExit(f"{len(set(first) - set(pool))} included minerals are not eligible")
    rest = [n for n in pool if n not in set(first)]
    if len(first) > need or len(rest) < need - len(first):
        raise SystemExit(f"only {len(pool)} eligible minerals for {need} places ({len(first)} included)")
    rng = random.Random(f"staged-choose|{seed}")
    picked = first + rng.sample(rest, need - len(first))
    return {m: levels[i % len(levels)] for i, m in enumerate(picked)}


def pair_stubs(need: dict[str, int], rng: random.Random, force: bool = False) -> list[tuple[str, str]]:
    """Pairs toward every mineral's `need` appearances (a configuration draw): the stubs shuffled and taken two at a
    time, a self-pair's stubs put back for the next pass; stubs stranded with their own mineral are rewired into an
    existing pair of two others (every need stays exact). What still cannot pair -- one mineral needing more than
    all the others together, or an odd last stub -- stays unpaired unless `force`, when each takes any other mineral
    (which then runs over its own need)."""
    stubs = [m for m, n in sorted(need.items()) for _ in range(max(0, n))]
    out: list[tuple[str, str]] = []
    for _ in range(50):
        rng.shuffle(stubs)
        left = []
        for i in range(0, len(stubs) - 1, 2):
            a, b = stubs[i], stubs[i + 1]
            if a == b:
                left += [a, b]
            else:
                out.append((a, b))
        if len(stubs) % 2:
            left.append(stubs[-1])
        stubs = left
        if len(set(stubs)) <= 1:
            break
    # stubs stranded with their own mineral: rewire -- an existing pair (x, y) without it becomes (m, x) and (m, y)
    while len(stubs) >= 2:
        m = stubs[-1]
        free = [i for i, (x, y) in enumerate(out) if m not in (x, y)]
        if not free:
            break
        x, y = out.pop(rng.choice(free))
        out += [(m, x), (m, y)]
        stubs = stubs[:-2]
    if force and stubs:
        names = sorted(need)
        out += [(m, rng.choice([x for x in names if x != m])) for m in stubs if len(names) > 1]
    return out


class Quarters:
    """The quarter each added sample goes to: where its two minerals have the fewest so far (ties to the emptier
    quarter), so every mineral's additions split evenly."""

    def __init__(self, q: int):
        self.q = q
        self.by: dict = collections.defaultdict(lambda: [0] * q)
        self.size = [0] * q

    def place(self, a: str, b: str) -> int:
        k = min(range(self.q), key=lambda i: (self.by[a][i] + self.by[b][i], self.size[i], i))
        self.by[a][k] += 1
        self.by[b][k] += 1
        self.size[k] += 1
        return k


# ── the added samples ─────────────────────────────────────────────────
def draw(ctx: dict, a: str, b: str, i: int, tries: int = 9):
    """One staged two-phase sample of (a, b) by the recipe's planned-mixture call, or None: the primary's share and
    the floor scale drawn, then the other shares / scales in turn while the floor refuses."""
    lv, profile = ctx["lv"], ctx["profile"]
    by_name, canon, pool, reals = ctx["by_name"], ctx["canon"], ctx["pool"], ctx["reals"]
    rng = random.Random(f"staged|{a}|{b}|{i}")
    libs_flag = rng.random() < x2.LIBS_SHARE
    shares = list(profile["plan_shares"])
    scales = list(profile["plan_scales"])
    rng.shuffle(shares)
    rng.shuffle(scales)
    recs = [by_name[a], by_name[b]]
    for t in range(tries):
        share, scale = shares[t % len(shares)], scales[(t // len(shares)) % len(scales)]
        comp = x8._components(recs, reals, canon, rng, profile.get("real_mix_share", 0.0))
        s = ctx["admit"](x2.mixture_sample(recs, comp, "stage", i, t, *ctx["arm"], libs=libs_flag, impurity_share=lv["mix_impurity_share"], pool=pool,
                                           min_later_bands=lv["min_later_bands"], inst_floor=ctx["inst_floor"], major_share=share, floor_scale=scale),
                         "staged mix2")  # fmt: skip
        if s is not None and len(s.phases) == 2:
            s.meta.update(stage=True, stage_pair=[a, b], stage_share=share, stage_scale=scale)
            return s
    return None


def staged_rows(ctx: dict) -> list[dict]:
    """corpus_xml5.build's plan hook: choose the minerals, read what the base showed them, draw and write the added
    samples by quarter (to CFG["out"]_qN/docs/staged.jsonl); returns no rows (the build's own output is discarded)."""
    cfg = CFG
    counts, units, val_lines = base_index(cfg["base"])
    names = [n for n in ctx["train_names"] if n in cfg["pool"]]
    level = choose(counts, names, cfg["levels"], cfg["n_per_level"], cfg["eligible"], cfg["seed"], cfg.get("include", ()))
    forbid = cfg.get("forbid", set())  # pairs kept out of the staged samples: a probe's, so its pairs stay untrained
    forbidden = 0
    need = {m: lvl - counts[m] for m, lvl in level.items()}
    rng = random.Random(f"staged-pairs|{cfg['seed']}")
    quarters = Quarters(cfg["quarters"])
    files = []
    for q in range(cfg["quarters"]):
        d = os.path.join(f"{cfg['out']}_q{q + 1}", "docs")
        os.makedirs(d, exist_ok=True)
        files.append(open(os.path.join(d, "staged.jsonl"), "w", encoding="utf-8"))
    got: collections.Counter = collections.Counter()
    led: collections.Counter = collections.Counter()  # samples a mineral leads (the larger share; a tie counts half)
    partners: dict = collections.defaultdict(set)
    given_up = samples = rows_n = 0
    i = 0
    rounds = cfg.get("rounds") or 8  # re-pairing passes over what is still owed (forbidden pairs and failed draws leave some)
    for rnd in range(rounds):
        todo = {m: need[m] - got[m] for m in need if need[m] - got[m] > 0}
        if not todo:
            break
        for a, b in pair_stubs({**{m: 0 for m in need}, **todo}, rng, force=rnd >= rounds - 3):  # the late rounds place a lone mineral's remainder
            i += 1
            if rng.random() < 0.5:
                a, b = b, a
            if frozenset((a, b)) in forbid:  # the two appearances stay owed: the next round pairs them elsewhere
                forbidden += 1
                continue
            s = draw(ctx, a, b, i)
            if s is None:
                given_up += 1
                continue
            q = quarters.place(a, b)
            rs = x5.rename_kinds(ctx["rf"](s, f"x8:{a}:stage:{b}:{i}", random.Random(f"staged-rows|{i}"), val=False, elements=ctx["lv"]["elements"]), "x10:")
            for r in rs:
                files[q].write(json.dumps(r, ensure_ascii=False) + "\n")
            rows_n += len(rs)
            samples += 1
            got[a] += 1
            got[b] += 1
            sh = s.meta["stage_share"]
            led[a] += 1.0 if sh > 0.5 else 0.5 if sh == 0.5 else 0.0
            led[b] += 1.0 if sh < 0.5 else 0.5 if sh == 0.5 else 0.0
            partners[a].add(b)
            partners[b].add(a)
    for f in files:
        f.close()
    PLAN.update(levels=list(cfg["levels"]), n_per_level=cfg["n_per_level"], eligible=list(cfg["eligible"]), seed=cfg["seed"], quarters=cfg["quarters"],
                base=cfg["base"], samples=samples, rows=rows_n, draws_given_up=given_up, included=len(cfg.get("include", ())),
                forbidden_pairs=len(forbid), draws_forbidden=forbidden,
                minerals={m: {"level": level[m], "base": counts[m], "added": got[m], "total": counts[m] + got[m], "led": led[m],
                              "partners": len(partners[m]), "by_quarter": list(quarters.by[m])} for m in sorted(level)},
                quarter_samples=list(quarters.size))  # fmt: skip
    PLAN["_units"], PLAN["_val_lines"] = units, val_lines
    return []


# ── the rehearsal and the quarter corpora ────────────────────────────
def rehearsal_units(units: dict, staged: set, share: float, q: int, seed: int) -> dict[str, int]:
    """{unit: quarter} for `share` of the base's units that show no staged mineral, drawn within each kind."""
    by_kind: dict = collections.defaultdict(list)
    for u, (kind, phases) in units.items():
        if not staged.intersection(phases):
            by_kind[kind].append(u)
    out: dict[str, int] = {}
    n = 0
    for kind in sorted(by_kind):
        us = sorted(by_kind[kind])
        random.Random(f"staged-rehearsal|{seed}|{kind}").shuffle(us)
        for u in us[: round(share * len(us))]:
            out[u] = n % q
            n += 1
    return out


def write_quarters(cfg: dict, plan: dict) -> dict:
    """Each quarter's docs/xml_fim.jsonl = its staged rows + its rehearsal rows + the base's validation rows; the
    records and an empty bundle file beside it; the manifest. Returns the per-quarter row counts."""
    units, val_lines = plan.pop("_units"), plan.pop("_val_lines")
    staged = set(plan["minerals"])
    reh = rehearsal_units(units, staged, cfg["rehearsal"], cfg["quarters"], cfg["seed"])
    outs, counts = [], []
    for q in range(cfg["quarters"]):
        d = os.path.join(f"{cfg['out']}_q{q + 1}", "docs")
        fh = open(os.path.join(d, "xml_fim.jsonl"), "w", encoding="utf-8")
        n_staged = 0
        with open(os.path.join(d, "staged.jsonl"), encoding="utf-8") as src:
            for line in src:
                fh.write(line)
                n_staged += 1
        os.remove(os.path.join(d, "staged.jsonl"))
        outs.append(fh)
        counts.append({"staged_rows": n_staged, "rehearsal_rows": 0, "val_rows": len(val_lines)})
    with open(os.path.join(cfg["base"], "docs", "xml_fim.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("val"):
                continue
            sk = tp.stem_kind(r["ex_id"])
            q = reh.get(sk[0] if sk else r["ex_id"])
            if q is not None:
                outs[q].write(line)
                counts[q]["rehearsal_rows"] += 1
    for q, fh in enumerate(outs):
        for line in val_lines:
            fh.write(line)
        fh.close()
        root = f"{cfg['out']}_q{q + 1}"
        open(os.path.join(root, "docs", "xml_plain.jsonl"), "w").close()
        shutil.copyfile(os.path.join(cfg["base"], "docs", "xml_records.json"), os.path.join(root, "docs", "xml_records.json"))
        man = {"arm": f"{cfg.get('arm') or 'xml10 staged exposure (§31d)'}, quarter {q + 1} of {cfg['quarters']}", "schema": "xml10", "base": cfg["base"],
               "rows": {"train": counts[q]["staged_rows"] + counts[q]["rehearsal_rows"], "val": counts[q]["val_rows"]}, **counts[q],
               "staged_samples": plan["quarter_samples"][q], "rehearsal_share": cfg["rehearsal"], "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
        json.dump(man, open(os.path.join(root, "docs_manifest.json"), "w"), indent=1)
    plan["rehearsal"] = {"share": cfg["rehearsal"], "units": len(reh), "units_without_a_staged_mineral": sum(1 for _, (_, ph) in units.items() if not staged.intersection(ph)),
                         "base_units": len(units)}  # fmt: skip
    plan["quarters_rows"] = counts
    return plan


def main(argv=None) -> int:
    import argparse

    import probe_libs as pl
    import probe_mixtures as pm

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the packed base corpus the run continues from (its docs/xml_fim.jsonl)")
    ap.add_argument("--src", required=True)
    ap.add_argument("--real-pool", default="")
    ap.add_argument("--out", required=True, help="the quarter corpora are <out>_q1 .. and the plan <out>_plan.json")
    ap.add_argument("--n-per-level", type=int, default=N_PER_LEVEL)
    ap.add_argument("--levels", default=",".join(map(str, LEVELS)))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--quarters", type=int, default=QUARTERS, help="the stage in this many corpora, each its own run (its endpoint kept)")
    ap.add_argument("--rehearsal", type=float, default=REHEARSAL, help="the share of the base's units without a staged mineral that are rehearsed")
    ap.add_argument("--include", action="append", default=[], help="an earlier plan (<out>_plan.json) whose minerals are staged again (repeatable)")
    ap.add_argument("--forbid", action="append", default=[], help='a probe\'s pair list ({"pairs": [[a, b, ...]]}) whose pairs no staged sample may hold (repeatable)')
    ap.add_argument("--arm", default="", help="the manifests' arm line")
    ap.add_argument("--rounds", type=int, default=8, help="re-pairing passes over the appearances still owed (more when --forbid leaves many)")
    args = ap.parse_args(argv)
    out = os.path.expanduser(args.out)
    include = sorted({m for p in args.include for m in json.load(open(os.path.expanduser(p)))["minerals"]})
    forbid = {frozenset(x[:2]) for p in args.forbid for x in json.load(open(os.path.expanduser(p)))["pairs"]}
    for q in range(args.quarters):
        if os.path.exists(f"{out}_q{q + 1}"):
            raise SystemExit(f"{out}_q{q + 1} exists: stopping")
    mpool, _, _ = pm.load_pool(pl.RECORDS)
    CFG.update(base=os.path.expanduser(args.base), out=out, levels=tuple(int(x) for x in args.levels.split(",")), n_per_level=args.n_per_level,
               eligible=ELIGIBLE, seed=args.seed, quarters=args.quarters, rehearsal=args.rehearsal, pool=set(mpool), include=include, forbid=forbid, arm=args.arm, rounds=args.rounds)  # fmt: skip
    # the recipe's globals, as corpus_xml10.main sets them
    x9.ASSIGN["form"] = "bands"
    x9.ASSIGN["clean_share"] = float(PROFILE["assign_clean_share"])
    x8.STOPS.update(PROFILE["stop_shares"])
    recs = json.load(open(os.path.join(os.path.expanduser(args.src), "docs", "xml_records.json")))
    x8.SPECIES_ELEMENTS.update({r.species: cx.record_elements(r) for r in x8.load_records(recs)})
    scratch = out + "_build"
    argv5 = ["--profile", "staged31", "--src", os.path.expanduser(args.src), "--out", scratch] + (["--real-pool", os.path.expanduser(args.real_pool)] if args.real_pool else [])
    rc = x5.main(argv5, version="xml10", profiles={"staged31": PROFILE}, fact_rows_fn=x7.fact_rows, kind_prefix="x10:", rows_fn=x9.rows_for_sample,
                 worked_fn=lambda s, el: None, census_fn=lambda rows: {}, plan_fn=staged_rows, records_fn=x8.load_records)  # fmt: skip
    if rc:
        return rc
    shutil.rmtree(scratch, ignore_errors=True)  # the build's own output: the stray rows of a profile with every draw off
    plan = write_quarters(CFG, PLAN)
    tmp = out + "_plan.json.tmp"
    json.dump(plan, open(tmp, "w"), indent=1)
    os.replace(tmp, out + "_plan.json")
    m = plan["minerals"]
    short = {k: v["level"] - v["total"] for k, v in m.items() if v["total"] != v["level"]}
    print(f"staged: {len(m)} minerals, {plan['samples']:,} samples ({plan['rows']:,} rows), {plan['draws_given_up']:,} draws given up; "
          f"quarters {plan['quarter_samples']}; off their level: {len(short)} (max {max(map(abs, short.values()), default=0)}); rehearsal units {plan['rehearsal']['units']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
