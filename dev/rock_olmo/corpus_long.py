#!/usr/bin/env python3
"""The long run's stage-2 corpus, from scratch in kept quarters (PROCEDURE §31e, r61; the operator, 2026-11-14:
"Build, register, launch" -- the read and stop off, the randomized dose arm, the two riders demoted, more element
fact rows, replay at 30 %).

What a quarter holds:
  the base            a quarter of the base corpus's own units (every kind spread evenly), every row as it is
  the pairings        two-phase mixtures raising every mineral to its level in PAIRINGS (taper_levels' plan: what the
                      base already shows a mineral is counted, the rest is added); partners by a configuration draw
                      over what each mineral is owed, built by the recipe's own sampler (corpus_staged.draw); each
                      mixture goes to the quarter where its two minerals have the fewest so far. An added mixture
                      keeps its two name rows and its two assign rows: the read and the stop rows are left out
                      (both skills sit at 98.6 - 100 % whatever a mineral's exposure, §31e "The dropped rows")
  the dose arm        DOSE_N minerals of the decay's flat tail lifted to DOSE_LEVEL whatever their weight, and as
                      many more of the same tail named as their controls: the levels follow commonness, so this is
                      the run's one clean read of exposure
  the remainder rows  r60's own (64 a mineral: a name asked on what the first assignment leaves), a quarter each
  the fact rows       the base's species -> elements rows once more in every quarter (the chain's own elements line
                      is the model's recall of that row; §31e "The elements line of the second ask")
  the validation      the base corpus's validation rows, the same in every quarter
No mixture is built of a pair on a --forbid list (the probes' pairs stay untrained).

  ./.venv/bin/python corpus_long.py --base ~/corpora/rock-olmo-training/v7/stage2a10b --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json --levels ~/corpora/rock-olmo-training/v7/stage2a10g_levels.json \\
      --remainder ~/corpora/rock-olmo-training/v7/stage2a10f_q1 --forbid bench/xml10/dose_probe_pairs.json ... --out ~/corpora/rock-olmo-training/v7/stage2a10g
"""

from __future__ import annotations

import collections
import json
import multiprocessing
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_staged as S  # noqa: E402

cx, x5, x7, x8, x9, tp = S.cx, S.x5, S.x7, S.x8, S.x9, S.tp

QUARTERS = 4
DOSE_N, DOSE_LEVEL, DOSE_TAIL = 30, 3500, 510  # the arm's size and level; the flat tail = decay minerals at this level or under
ARM_PARTNERS = 8  # the arm's probe: untrained partners a mineral
SEED = 20261114
ROUNDS = 10
CFG: dict = {}
PLAN: dict = {}
_CTX: dict | None = None  # the build's context, inherited by the forked workers


def keep_row(r: dict) -> bool:
    """An added mixture's rows that are kept: the names and the assignments; not the read, not the stop."""
    return not r["kind"].endswith(":read") and not r.get("stop")


def base_pairings(units: dict) -> collections.Counter:
    """The mixtures (two phases or more) each mineral appears in among the base's units."""
    mix: collections.Counter = collections.Counter()
    for kind, phases in units.values():
        if kind != "fact" and len(phases) >= 2:
            mix.update(set(phases))
    return mix


def dose_arm(level: dict[str, int], tiered: set, n: int = DOSE_N, tail: int = DOSE_TAIL, seed: int = SEED) -> tuple[list[str], list[str]]:
    """(the lifted minerals, their controls): 2 x n drawn at random from the decay's flat tail, the first n lifted."""
    pool = sorted(m for m, lv in level.items() if m not in tiered and lv <= tail)
    picked = random.Random(f"long-dose|{seed}").sample(pool, 2 * n)
    return sorted(picked[:n]), sorted(picked[n:])


def arm_pairs(lifted: list[str], held: list[str], partners: list[str], trained: set, k: int = ARM_PARTNERS, seed: int = SEED) -> list[list[str]]:
    """The dose arm's probe pairs, [[a, b, "lifted" | "held"]]: each arm mineral with `k` partners drawn from
    `partners` (the flat tail outside the arm: the partner's exposure is the floor on both sides), no pair in
    `trained`, none twice. The build keeps them untrained (--forbid)."""
    rng = random.Random(f"long-arm-probe|{seed}")
    out, seen = [], set()
    for group, ms in (("lifted", lifted), ("held", held)):
        for m in sorted(ms):
            cands = [u for u in partners if u != m and frozenset((m, u)) not in trained and frozenset((m, u)) not in seen]
            for u in rng.sample(cands, min(k, len(cands))):
                seen.add(frozenset((m, u)))
                out.append([m, u, group])
    return out


def spread(units: dict, q: int, seed: int) -> dict[str, int]:
    """{unit: quarter} for every base unit: each kind shuffled and dealt round, so a quarter holds a quarter of each."""
    by_kind: dict = collections.defaultdict(list)
    for u, (kind, _) in units.items():
        by_kind[kind].append(u)
    out: dict[str, int] = {}
    for kind in sorted(by_kind):
        us = sorted(by_kind[kind])
        random.Random(f"long-spread|{seed}|{kind}").shuffle(us)
        out.update({u: i % q for i, u in enumerate(us)})
    return out


def owed(level: dict[str, int], base: collections.Counter) -> dict[str, int]:
    return {m: max(0, lv - base[m]) for m, lv in level.items()}


def _work(job: tuple[str, str, int]):
    """One added mixture in a worker: (the kept rows as lines, the first mineral's share, the rows the sample had), or None."""
    a, b, i = job
    ctx = _CTX
    s = S.draw(ctx, a, b, i)
    if s is None:
        return None
    rs = x5.rename_kinds(ctx["rf"](s, f"x8:{a}:stage:{b}:{i}", random.Random(f"staged-rows|{i}"), val=False, elements=ctx["lv"]["elements"]), "x10:")
    return [json.dumps(r, ensure_ascii=False) for r in rs if keep_row(r)], s.meta["stage_share"], len(rs)


def long_rows(ctx: dict) -> list[dict]:
    """corpus_xml5.build's plan hook: the added mixtures, drawn in parallel and written by quarter; returns no rows."""
    global _CTX
    cfg = CFG
    counts, units, val_lines = S.base_index(cfg["base"])
    base = base_pairings(units)
    plan_in = cfg["plan"]
    level = {m: int(v) for m, v in plan_in["levels"].items() if m in ctx["train_names"] and m in cfg["pool"]}
    tiered = {m for t in plan_in["tiers"].values() for m in t}
    lifted, held = dose_arm(level, tiered, cfg["dose_n"], seed=cfg["seed"]) if cfg["dose_n"] else ([], [])
    designed = dict(level)
    level.update({m: cfg["dose_level"] for m in lifted})
    need = owed(level, base)
    if cfg["need_scale"] != 1.0:  # a smoke build: a share of every mineral's pairings
        need = {m: round(n * cfg["need_scale"]) for m, n in need.items()}
    forbid = cfg["forbid"]
    rng = random.Random(f"long-pairs|{cfg['seed']}")
    quarters = S.Quarters(cfg["quarters"])
    files = []
    for q in range(cfg["quarters"]):
        d = os.path.join(f"{cfg['out']}_q{q + 1}", "docs")
        os.makedirs(d, exist_ok=True)
        files.append(open(os.path.join(d, "staged.jsonl"), "w", encoding="utf-8"))
    got: collections.Counter = collections.Counter()
    led: collections.Counter = collections.Counter()
    partners: dict = collections.defaultdict(set)
    given_up = samples = rows_kept = rows_all = forbidden = i = 0
    _CTX = ctx
    t0 = time.time()
    with multiprocessing.get_context("fork").Pool(cfg["workers"]) as pool:
        for rnd in range(cfg["rounds"]):
            todo = {m: need[m] - got[m] for m in need if need[m] - got[m] > 0}
            if not todo:
                break
            jobs = []
            for a, b in S.pair_stubs({**{m: 0 for m in need}, **todo}, rng, force=rnd >= cfg["rounds"] - 3):
                i += 1
                if rng.random() < 0.5:
                    a, b = b, a
                if frozenset((a, b)) in forbid:  # the two pairings stay owed: the next round pairs them elsewhere
                    forbidden += 1
                    continue
                jobs.append((a, b, i))
            for (a, b, _), res in zip(jobs, pool.imap(_work, jobs, chunksize=64)):
                if res is None:
                    given_up += 1
                    continue
                lines, share, n_all = res
                q = quarters.place(a, b)
                files[q].write("\n".join(lines) + "\n")
                rows_kept += len(lines)
                rows_all += n_all
                samples += 1
                got[a] += 1
                got[b] += 1
                led[a] += 1.0 if share > 0.5 else 0.5 if share == 0.5 else 0.0
                led[b] += 1.0 if share < 0.5 else 0.5 if share == 0.5 else 0.0
                partners[a].add(b)
                partners[b].add(a)
            print(f"[{time.time() - t0:.0f}s] round {rnd + 1}: {samples:,} mixtures, {sum(max(0, need[m] - got[m]) for m in need):,} pairings still owed", flush=True)
    for f in files:
        f.close()
    PLAN.update(source=cfg["levels_path"], need_scale=cfg["need_scale"], steps=plan_in["steps"], floor=plan_in["floor"], half=plan_in["half"], seed=cfg["seed"], quarters=cfg["quarters"], base=cfg["base"],
                samples=samples, rows=rows_kept, rows_dropped=rows_all - rows_kept, draws_given_up=given_up, forbidden_pairs=len(forbid), draws_forbidden=forbidden,
                dose_arm={"level": cfg["dose_level"], "lifted": lifted, "held": held},
                minerals={m: {"level": level[m], "designed": designed[m], "base": base[m], "added": got[m], "total": base[m] + got[m], "led": led[m], "partners": len(partners[m]),
                              "by_quarter": list(quarters.by[m])} for m in sorted(level)},
                quarter_samples=list(quarters.size))  # fmt: skip
    PLAN["_units"], PLAN["_val_lines"] = units, val_lines
    return []


def remainder_lines(corpus: str, forbid: set, q: int, seed: int) -> list[list[str]]:
    """The remainder name rows of an earlier corpus, by quarter: each follower's rows dealt round; a row whose
    leader and follower are a forbidden pair is left out."""
    by: dict = collections.defaultdict(list)
    with open(os.path.join(os.path.expanduser(corpus), "docs", "xml_fim.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            if '"variant": "remainder"' not in line:
                continue
            r = json.loads(line)
            if r.get("val") or frozenset((r.get("rem_leader"), r["phases"][0])) in forbid:
                continue
            by[r["phases"][0]].append(line)
    out: list[list[str]] = [[] for _ in range(q)]
    for follower in sorted(by):
        ls = by[follower]
        random.Random(f"long-remainder|{seed}|{follower}").shuffle(ls)
        for j, line in enumerate(ls):
            out[j % q].append(line)
    return out


def fact_line(line: str, q: int) -> str | None:
    """A base species -> elements fact row as quarter q's own copy (a new ex_id), else None."""
    if '"x10:fact"' not in line:
        return None
    r = json.loads(line)
    if r.get("val") or (r.get("given"), r.get("blank")) != ("species", "elements"):
        return None
    return json.dumps({**r, "ex_id": f"{r['ex_id']}:q{q + 1}"}, ensure_ascii=False) + "\n"


def write_quarters(cfg: dict, plan: dict) -> dict:
    """Each quarter's docs/xml_fim.jsonl = its added mixtures + its quarter of the base's units + its remainder rows +
    the species -> elements fact rows once more + the base's validation rows; the records, an empty bundle file and
    the manifest beside it."""
    units, val_lines = plan.pop("_units"), plan.pop("_val_lines")
    where = spread(units, cfg["quarters"], cfg["seed"])
    rem = remainder_lines(cfg["remainder"], cfg["forbid"], cfg["quarters"], cfg["seed"]) if cfg.get("remainder") else [[] for _ in range(cfg["quarters"])]
    outs, counts = [], []
    for q in range(cfg["quarters"]):
        d = os.path.join(f"{cfg['out']}_q{q + 1}", "docs")
        fh = open(os.path.join(d, "xml_fim.jsonl"), "w", encoding="utf-8")
        n = 0
        with open(os.path.join(d, "staged.jsonl"), encoding="utf-8") as src:
            for line in src:
                fh.write(line)
                n += 1
        os.remove(os.path.join(d, "staged.jsonl"))
        fh.writelines(rem[q])
        outs.append(fh)
        counts.append({"pairing_rows": n, "remainder_rows": len(rem[q]), "base_rows": 0, "fact_rows_added": 0, "val_rows": len(val_lines)})
    with open(os.path.join(cfg["base"], "docs", "xml_fim.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("val"):
                continue
            sk = tp.stem_kind(r["ex_id"])
            q = where[sk[0] if sk else r["ex_id"]]
            outs[q].write(line)
            counts[q]["base_rows"] += 1
            if cfg["facts"]:
                for k in range(cfg["quarters"]):
                    extra = fact_line(line, k)
                    if extra:
                        outs[k].write(extra)
                        counts[k]["fact_rows_added"] += 1
    for q, fh in enumerate(outs):
        fh.writelines(val_lines)
        fh.close()
        root = f"{cfg['out']}_q{q + 1}"
        open(os.path.join(root, "docs", "xml_plain.jsonl"), "w").close()
        shutil.copyfile(os.path.join(cfg["base"], "docs", "xml_records.json"), os.path.join(root, "docs", "xml_records.json"))
        c = counts[q]
        man = {"arm": f"xml10 the long run (§31e, r61), quarter {q + 1} of {cfg['quarters']}", "schema": "xml10", "base": cfg["base"],
               "rows": {"train": c["pairing_rows"] + c["remainder_rows"] + c["base_rows"] + c["fact_rows_added"], "val": c["val_rows"]}, **c,
               "pairings": plan["quarter_samples"][q], "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
        json.dump(man, open(os.path.join(root, "docs_manifest.json"), "w"), indent=1)
    plan["quarters_rows"] = counts
    plan["base_units"] = len(units)
    return plan


def standard_pairs(seeds=(1, 2, 3), scale: float = 2.0) -> list[list[str]]:
    """The designed pairs of the standard sets (mf2: the mixture and sortmix sets at seeds 1 - 3), for --forbid."""
    import probe_steps as ps

    realmix = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json")
    pairs = set()
    for seed in seeds:
        for it in ps.build({"mixture", "sortmix"}, ps.pl.RECORDS, realmix, seed=seed, scale=scale, floor=True, libs_all=True, minor_floor=2):
            if it.get("a") and it.get("b"):
                pairs.add(tuple(sorted((it["a"], it["b"]))))
    return [list(p) for p in sorted(pairs)]


def main(argv=None) -> int:
    import argparse

    import probe_libs as pl
    import probe_mixtures as pm

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--standard-pairs-out", default="", help="write the standard sets' designed pairs ({\"pairs\": [...]}) and stop")
    ap.add_argument("--arm-pairs-out", default="", help="write the dose arm's probe pairs (needs --levels; --trained a trained-pairs file) and stop")
    ap.add_argument("--trained", default="", help="--arm-pairs-out: {\"pairs\": [[a, b, ...]]} the base corpus trained")
    ap.add_argument("--base", help="the packed base corpus (its docs/xml_fim.jsonl)")
    ap.add_argument("--src")
    ap.add_argument("--real-pool", default="")
    ap.add_argument("--levels", help="taper_levels' plan")
    ap.add_argument("--remainder", default="", help="a corpus whose remainder name rows are carried (r60's)")
    ap.add_argument("--forbid", action="append", default=[], help='a pair list ({"pairs": [[a, b, ...]]}) no added mixture may hold (repeatable)')
    ap.add_argument("--out", help="the quarter corpora are <out>_q1 .. and the plan <out>_plan.json")
    ap.add_argument("--quarters", type=int, default=QUARTERS)
    ap.add_argument("--dose-n", type=int, default=DOSE_N)
    ap.add_argument("--dose-level", type=int, default=DOSE_LEVEL)
    ap.add_argument("--no-facts", action="store_true", help="leave the species -> elements fact rows as the base has them")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--need-scale", type=float, default=1.0, help="a smoke build only: this share of every mineral's owed pairings")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    args = ap.parse_args(argv)
    if args.standard_pairs_out:
        pairs = standard_pairs()
        with open(args.standard_pairs_out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"pairs": pairs, "about": "the standard sets' designed pairs (mf2: mixture and sortmix, seeds 1 - 3, scale 2)"}, fh, ensure_ascii=False)
        os.replace(args.standard_pairs_out + ".tmp", args.standard_pairs_out)
        print(f"{len(pairs)} pairs -> {args.standard_pairs_out}")
        return 0
    if args.arm_pairs_out:
        plan = json.load(open(os.path.expanduser(args.levels)))
        level = {m: int(v) for m, v in plan["levels"].items()}
        tiered = {m for t in plan["tiers"].values() for m in t}
        lifted, held = dose_arm(level, tiered, args.dose_n, seed=args.seed)
        tail = sorted(m for m, lv in level.items() if m not in tiered and lv <= DOSE_TAIL and m not in set(lifted) | set(held))
        trained = {frozenset(x["pair"] if isinstance(x, dict) else x[:2]) for x in json.load(open(os.path.expanduser(args.trained)))["pairs"]} if args.trained else set()
        pairs = arm_pairs(lifted, held, tail, trained, seed=args.seed)
        with open(args.arm_pairs_out + ".tmp", "w", encoding="utf-8") as fh:
            json.dump({"pairs": pairs, "lifted": lifted, "held": held, "about": "the long run's dose arm (§31e, r61): each arm mineral with untrained partners of the flat tail"}, fh, ensure_ascii=False)
        os.replace(args.arm_pairs_out + ".tmp", args.arm_pairs_out)
        print(f"{len(pairs)} pairs ({len(lifted)} lifted, {len(held)} held minerals) -> {args.arm_pairs_out}")
        return 0
    out = os.path.expanduser(args.out)
    for q in range(args.quarters):
        if os.path.exists(f"{out}_q{q + 1}"):
            raise SystemExit(f"{out}_q{q + 1} exists: stopping")
    forbid = {frozenset(x[:2]) for p in args.forbid for x in json.load(open(os.path.expanduser(p)))["pairs"]}
    mpool, _, _ = pm.load_pool(pl.RECORDS)
    CFG.update(base=os.path.expanduser(args.base), out=out, plan=json.load(open(os.path.expanduser(args.levels))), levels_path=os.path.expanduser(args.levels),
               remainder=args.remainder, forbid=forbid, quarters=args.quarters, dose_n=args.dose_n, dose_level=args.dose_level, facts=not args.no_facts,
               seed=args.seed, rounds=args.rounds, workers=args.workers, pool=set(mpool), need_scale=args.need_scale)  # fmt: skip
    # the recipe's globals, as corpus_xml10.main sets them
    x9.ASSIGN["form"] = "bands"
    x9.ASSIGN["clean_share"] = float(S.PROFILE["assign_clean_share"])
    x8.STOPS.update(S.PROFILE["stop_shares"])
    recs = json.load(open(os.path.join(os.path.expanduser(args.src), "docs", "xml_records.json")))
    x8.SPECIES_ELEMENTS.update({r.species: cx.record_elements(r) for r in x8.load_records(recs)})
    scratch = out + "_build"
    argv5 = ["--profile", "staged31", "--src", os.path.expanduser(args.src), "--out", scratch] + (["--real-pool", os.path.expanduser(args.real_pool)] if args.real_pool else [])
    rc = x5.main(argv5, version="xml10", profiles={"staged31": S.PROFILE}, fact_rows_fn=x7.fact_rows, kind_prefix="x10:", rows_fn=x9.rows_for_sample,
                 worked_fn=lambda s, el: None, census_fn=lambda rows: {}, plan_fn=long_rows, records_fn=x8.load_records)  # fmt: skip
    if rc:
        return rc
    shutil.rmtree(scratch, ignore_errors=True)  # the build's own output: the stray rows of a profile with every draw off
    plan = write_quarters(CFG, PLAN)
    with open(out + "_plan.json.tmp", "w", encoding="utf-8") as fh:
        json.dump(plan, fh, indent=1, ensure_ascii=False)
    os.replace(out + "_plan.json.tmp", out + "_plan.json")
    m = plan["minerals"]
    short = {k: v["level"] - v["total"] for k, v in m.items() if v["total"] < v["level"]}
    print(f"long: {len(m)} minerals, {plan['samples']:,} mixtures ({plan['rows']:,} rows kept, {plan['rows_dropped']:,} dropped), {plan['draws_given_up']:,} draws given up, "
          f"{plan['draws_forbidden']:,} forbidden; quarters {plan['quarter_samples']}; under their level: {len(short)} (most {max(short.values(), default=0)}); rows by quarter {plan['quarters_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
