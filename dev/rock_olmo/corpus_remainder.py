#!/usr/bin/env python3
"""The remainder name row for every mineral (PROCEDURE §31e, r60; operator, 2026-11-13: "Go ahead."): the row the fresh
assign chain asks at its second step and no corpus trains -- a NAME asked on what the first assignment leaves.

The chain names the first phase on the whole block, writes its bands, code removes them, and the second name is asked
as slot 1 on the remainder: the second phase's own bands (two to four in most samples), rel as the sample shows it, with
the elements the first name does not explain where the sample has LIBS. Every name row of a10b shows four bands or more
(87 % eight or more); the references determine the name from such a remainder 77 % of the time on Raman alone and 98 %
with the elements (`remainder_ceiling.py`), the model gives it 31 % / 58 %.

For each trained mineral, PER rows with it as the FOLLOWER: a two-phase mixture drawn with a random leader (the
recipe's own mixture call, floor and scales; the leader at 0.90 / 0.75 / 0.50 as the probes show it), ordered by the
slot rule, kept when the mineral is the second phase with two or more bands of its own left; the row is that sample's
remainder block, the left elements, and the name blank -- probe_xml7.slot_prompt8 over remainder_sample, byte for
byte. No pair of a --forbid list is drawn. The rows are added to a base corpus's (r59's flat corpus): the single
variable of r60.

  ./.venv/bin/python corpus_remainder.py --base ~/corpora/rock-olmo-training/v7/stage2a10e_q1 --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json --out ~/corpora/rock-olmo-training/v7/stage2a10f_q1 \\
      --forbid bench/xml10/dose_probe_pairs.json --forbid bench/xml10/staged_probe_pairs.json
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

import corpus_staged as S  # noqa: E402
import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import corpus_xml6 as x6  # noqa: E402
import corpus_xml7 as x7  # noqa: E402
import corpus_xml8 as x8  # noqa: E402
import corpus_xml9 as x9  # noqa: E402

PER = 64  # remainder name rows a mineral
SHARES = (0.90, 0.75, 0.50)  # the leader's share, as the probes' mixtures
MIN_OWN = 2  # the follower's own bands left: the sets' minor floor, under which the chain asks no second name
SEED = 20261113
CFG: dict = {}
STATS: collections.Counter = collections.Counter()


def remainder(s: x2.Sample) -> list:
    """What an exact first assignment leaves of an ORDERED sample: every band the first phase does not own."""
    return [(b, r, o) for b, r, o in sorted(s.bands, key=lambda x: x[0]) if 0 not in o]


def left_elements(s: x2.Sample) -> str | None:
    """The read's elements the first name does not explain (probe_xml7's left_elements); None with no LIBS or none left."""
    if not s.libs:
        return None
    return " ".join(sorted(set(x4.elements_of(s).split()) - set(s.phases[0][1].split()))) or None


def remainder_row(s: x2.Sample, ex: str, rng: random.Random, **meta) -> dict | None:
    """The remainder name row of an ORDERED two-phase sample, or None when the second phase keeps under MIN_OWN bands."""
    rem = remainder(s)
    if len(s.phases) != 2 or sum(1 for _, _, o in rem if 1 in o) < MIN_OWN:
        return None
    name, left = s.phases[1][0], left_elements(s)
    parts = x6.split(x8.doc(x4.elements_line(left) if left else "", x6.block(s, bands=rem), x6.phases_text([name], 0)))
    kind = "x10:elslot" if left else "x10:slot"
    order = cx.ORDERS[rng.random() < 0.5]
    return {"ex_id": f"{ex}:{kind}:1", "species": name, "phases": [name], "kind": kind, "variant": "remainder", "order": order, "form": kind[4:],
            "prompt": x8.fim_wrap(parts[0], "", parts[1], order), "completion": name, "val": False, "grid": s.grid, "rel": s.show_rel,
            "libs": bool(s.libs), "libs_bare": bool(s.libs) and s.libs_bare, "phase_index": 0, "n_phases": 1, "stop": False,
            "bands_shown": [b for b, _, _ in rem], "rem_leader": s.phases[0][0], **meta}  # fmt: skip


def draw(ctx: dict, leader: str, follower: str, i: int, tries: int = 6):
    """An ordered two-phase sample of (leader, follower) with the follower second, the recipe's mixture call; None when
    the floor or the slot order refuses every try."""
    lv, profile = ctx["lv"], ctx["profile"]
    rng = random.Random(f"remainder|{leader}|{follower}|{i}")
    libs_flag = rng.random() < x2.LIBS_SHARE
    shares, scales = list(SHARES), list(profile["plan_scales"])
    rng.shuffle(shares)
    rng.shuffle(scales)
    recs = [ctx["by_name"][leader], ctx["by_name"][follower]]
    for t in range(tries):
        share, scale = shares[t % len(shares)], scales[(t // len(shares)) % len(scales)]
        comp = x8._components(recs, ctx["reals"], ctx["canon"], rng, profile.get("real_mix_share", 0.0))
        s = ctx["admit"](x2.mixture_sample(recs, comp, "rem", i, t, *ctx["arm"], libs=libs_flag, impurity_share=lv["mix_impurity_share"], pool=ctx["pool"],
                                           min_later_bands=lv["min_later_bands"], inst_floor=ctx["inst_floor"], major_share=share, floor_scale=scale),
                         "remainder mix2")  # fmt: skip
        if s is None or len(s.phases) != 2:
            continue
        s = x7.ordered(s, rng)
        if s.phases[1][0] == follower:
            return s, share, scale
    return None


def remainder_rows(ctx: dict) -> list[dict]:
    """corpus_xml5.build's plan hook: PER rows a mineral, written to CFG["rows"]; returns none (the build's own output is discarded)."""
    cfg = CFG
    names = sorted(n for n in ctx["train_names"] if n in cfg["pool"])
    forbid = cfg["forbid"]
    with open(cfg["rows"], "w", encoding="utf-8") as fh:
        i = 0
        for m in names:
            rng = random.Random(f"remainder-partners|{cfg['seed']}|{m}")
            got = 0
            for _ in range(8 * cfg["per"]):
                if got >= cfg["per"]:
                    break
                leader = rng.choice(names)
                if leader == m or frozenset((leader, m)) in forbid:
                    continue
                i += 1
                d = draw(ctx, leader, m, i)
                if d is None:
                    STATS["draws refused"] += 1
                    continue
                s, share, scale = d
                row = remainder_row(s, f"x8:{leader}:rem:{m}:{i}", random.Random(f"remainder-row|{i}"), rem_share=share, rem_scale=scale)
                if row is None:
                    STATS["under the floor"] += 1
                    continue
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                got += 1
                STATS["rows"] += 1
                STATS[f"form {row['form']}"] += 1
                STATS[f"bands {min(len(row['bands_shown']), 8)}"] += 1
            STATS["minerals"] += 1
            STATS["minerals short"] += got < cfg["per"]
    return []


def main(argv=None) -> int:
    import argparse

    import probe_libs as pl
    import probe_mixtures as pm

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="the corpus the rows are added to (its docs/xml_fim.jsonl)")
    ap.add_argument("--src", required=True)
    ap.add_argument("--real-pool", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per", type=int, default=PER)
    ap.add_argument("--forbid", action="append", default=[], help='a probe\'s pair list ({"pairs": [[a, b, ...]]}) whose pairs are not drawn (repeatable)')
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)
    base, out = os.path.expanduser(args.base), os.path.expanduser(args.out)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists: stopping")
    mpool, _, _ = pm.load_pool(pl.RECORDS)
    forbid = {frozenset(x[:2]) for p in args.forbid for x in json.load(open(os.path.expanduser(p)))["pairs"]}
    os.makedirs(os.path.join(out, "docs"))
    CFG.update(rows=os.path.join(out, "docs", "remainder.jsonl"), per=args.per, forbid=forbid, seed=args.seed, pool=set(mpool))
    x9.ASSIGN["form"] = "bands"
    x9.ASSIGN["clean_share"] = float(S.PROFILE["assign_clean_share"])
    x8.STOPS.update(S.PROFILE["stop_shares"])
    recs = json.load(open(os.path.join(os.path.expanduser(args.src), "docs", "xml_records.json")))
    x8.SPECIES_ELEMENTS.update({r.species: cx.record_elements(r) for r in x8.load_records(recs)})
    scratch = out + "_build"
    argv5 = ["--profile", "staged31", "--src", os.path.expanduser(args.src), "--out", scratch] + (["--real-pool", os.path.expanduser(args.real_pool)] if args.real_pool else [])
    rc = x5.main(argv5, version="xml10", profiles={"staged31": S.PROFILE}, fact_rows_fn=x7.fact_rows, kind_prefix="x10:", rows_fn=x9.rows_for_sample,
                 worked_fn=lambda s, el: None, census_fn=lambda rows: {}, plan_fn=remainder_rows, records_fn=x8.load_records)  # fmt: skip
    if rc:
        return rc
    shutil.rmtree(scratch, ignore_errors=True)
    # the corpus: the base's train rows, the remainder rows, the base's validation rows
    n = collections.Counter()
    with open(os.path.join(out, "docs", "xml_fim.jsonl"), "w", encoding="utf-8") as fh:
        val = []
        with open(os.path.join(base, "docs", "xml_fim.jsonl"), encoding="utf-8") as src:
            for line in src:
                if json.loads(line).get("val"):
                    val.append(line)
                else:
                    fh.write(line)
                    n["base"] += 1
        with open(CFG["rows"], encoding="utf-8") as src:
            for line in src:
                fh.write(line)
                n["remainder"] += 1
        for line in val:
            fh.write(line)
    os.remove(CFG["rows"])
    open(os.path.join(out, "docs", "xml_plain.jsonl"), "w").close()
    shutil.copyfile(os.path.join(base, "docs", "xml_records.json"), os.path.join(out, "docs", "xml_records.json"))
    man = {"arm": f"xml10 flat exposure + the remainder name row (§31e, r60): {base} with {args.per} remainder name rows a mineral", "schema": "xml10", "base": base,
           "rows": {"train": n["base"] + n["remainder"], "val": len(val)}, "base_rows": n["base"], "remainder_rows": n["remainder"], "per_mineral": args.per,
           "shares": list(SHARES), "forbidden_pairs": len(forbid), "stats": dict(STATS), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}  # fmt: skip
    json.dump(man, open(os.path.join(out, "docs_manifest.json"), "w"), indent=1)
    print(f"remainder: {STATS['minerals']} minerals, {n['remainder']:,} rows ({STATS['minerals short']} minerals short of {args.per}); "
          f"forms slot {STATS['form slot']:,} / elslot {STATS['form elslot']:,}; refused {STATS['draws refused']:,}, under the floor {STATS['under the floor']:,}; "
          f"bands shown " + " ".join(f"{k}:{STATS[f'bands {k}']:,}" for k in range(2, 9)) + f"; corpus rows {n['base'] + n['remainder']:,} + {len(val):,} val")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
