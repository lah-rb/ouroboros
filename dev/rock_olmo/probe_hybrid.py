#!/usr/bin/env python3
"""§31c option C: the no-training hybrid chain -- one model names each phase, p31b assigns its bands (the operator
2026-11-11: "lets start with C. It will let us focus on figuring out mainly how to improve the assignment results
give a better model at assigning. Run 2 tests, one where p27b sees the correct count in context and one where it
sees nothing. I am curious ho much it uses that info.").

The chain, every arm the same but the namer's prompt:
  read      the assigner's read row (LIBS lines -> the element set), when the sample has LIBS
  name      on the current block (the whole block, then the remainder) --
              namer p27b (xml4): its trained lookup row, the group rendered as the block shows it (rel as in the
                mixture: xml4's lookups were trained on a phase's own bands at their mixed intensities), the read's
                whole element set as the context line (as xml4 trained it); with --count-in-context the sample tag
                carries `num` = the phases still to name in the block shown -- the meaning xml4's fill rows gave
                `num` (the lookup row itself never carried it: the count is new context to p27b's name row);
              namer self: the assigner's own name row (xml8 slot 1 on the remainder, the read's unexplained
                elements: the fresh assign chain's ask) -- the reference arm on the same driver
  assign    the assigner's assign row with the names so far declared (xml10: the bands written out); code removes
            the assigned bands
  stop      the GOLD count: the chain asks exactly as many names as the sample holds (xml4's lookup has no stop, and
            the arms must differ only in the namer), ending early on fewer than the minor floor's bands left, a
            repeated or empty name, a STOP (the self namer only), an assignment that fails, or a later name whose
            assignment marks fewer than the minor floor's bands (the fresh chain's gate)
Every row is scored by probe_xml7.score_chain (first right, every phase named, exact set, bands right, partition
right) beside which step ended the chain.

  ./.venv/bin/python probe_hybrid.py --assigner p31b-c7-xml10-r57-s2a --namer p27b-c7-xml4-r44-s2a [--count-in-context] \\
      --device 0 --port 8141 --seed 1 --floor --minor-floor 2 --scale 2 --libs-all --out bench/xml9/hybrid_p27b_p31b_mf2_s1.nocount.jsonl
  ./.venv/bin/python probe_hybrid.py --report bench/xml9/hybrid_*.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml7 as p7  # noqa: E402


def lookup_prompt(sub: x2.Sample, elements: str | None, num: int | None = None) -> str:
    """p27b's name row (xml4's lookup) on the block `sub`: the bands in position order at the rel the sample shows,
    the element line when there is one; `num` on the sample tag when the count is given."""
    group = x4.group_text([(b, r) for b, r, _ in sorted(sub.bands, key=lambda x: x[0])], sub.show_rel)
    pre, suf = x4.lookup_parts(group, x4.elements_line(elements) if elements else "")
    if num is not None:
        pre = pre.replace("<sample>", f'<sample num="{num}">', 1)
    return x4.prompt((pre, suf))


def drive(gen_a, gen_n, items: list[dict], namer: str, count_in_context: bool, trace: list | None = None, gen_first=None, assign_first: bool = False) -> list[dict]:
    """The hybrid chain over `items` (module docstring). `gen_a` asks the assigner, `gen_n` the namer (the same
    generator for namer "self")."""
    fmt = p7.Fmt8()
    res = [{"read": None, "names": [], "answers": [], "live": True, "end": None, "masks": {}, "assign_failed": None} for _ in items]

    def note(i, **kw):
        if trace is not None:
            trace.append({"i": i, **kw})

    withl = [i for i, it in enumerate(items) if it["sample"].libs]
    for i, g in zip(withl, gen_a([p7.read_prompt(items[i]["sample"]) for i in withl], "read")):
        res[i]["read"] = ps.parse_elements(p7.clean(g)) or None
    taken = [set() for _ in items]
    groups = [dict() for _ in items]
    elements: dict = {}

    def unexplained(i, names):
        r = res[i]
        if not r["read"]:
            return None
        expl = set().union(*(set(elements.get(n, "").split()) for n in names)) if names else set()
        return " ".join(sorted(set(r["read"].split()) - expl)) or None

    for k in range(p7.MAX_PHASES):
        subs = {}
        for i, it in enumerate(items):
            r, s = res[i], it["sample"]
            if not r["live"]:
                continue
            if len(r["names"]) >= len(s.phases):
                r["live"], r["end"] = False, "count reached"
                continue
            left = [b for b, _, _ in s.bands if b not in taken[i]]
            if k and len(left) < p7.ASSIGN_MIN:
                r["live"], r["end"] = False, "floor"
                note(i, step="floor", k=k, left=left)
                continue
            subs[i] = p7.remainder_sample(s, left)
        live = sorted(subs)
        if not live:
            break
        if assign_first:
            _assign_then_name(gen_a, gen_n, namer, items, res, subs, live, k, taken, groups, elements, unexplained, fmt, note)
            continue
        if k == 0 and gen_first is not None:  # the split arm: an xml8 model names the first phase on the whole block
            P = [p7.slot_prompt8(subs[i], [], res[i]["read"]) for i in live]
            G = gen_first(P, "slot")
        elif namer == "self":
            P = [p7.slot_prompt8(subs[i], [], unexplained(i, res[i]["names"])) for i in live]
            G = gen_a(P, "slot")
        else:
            P = [lookup_prompt(subs[i], res[i]["read"], len(items[i]["sample"].phases) - k if count_in_context else None) for i in live]
            G = gen_n(P, "slot")
        named = []
        for i, p, g in zip(live, P, G):
            a = p7.parse_slot(g)
            res[i]["answers"].append(a)
            note(i, step="name", k=k, prompt=p, output=g, parsed=a)
            if a == p7.STOP or not a or any(p7.hit(a, n) for n in res[i]["names"]):
                res[i]["live"] = False
                res[i]["end"] = "stop" if a == p7.STOP else ("repeat" if a else "empty name")
                continue
            res[i]["names"].append(a)
            named.append(i)
        new = sorted({res[i]["names"][-1] for i in named} - set(elements))
        if new:
            E, _ = fmt.elements(gen_a, new)
            elements.update(E)
        if not named:
            continue
        P2 = [p7.assign_prompt9(subs[i], res[i]["names"], len(res[i]["names"]) - 1, subs[i].bands, unexplained(i, res[i]["names"][:-1])) for i in named]
        for i, p, g in zip(named, P2, gen_a(P2, "assign")):
            positions = [b for b, _, _ in sorted(subs[i].bands, key=lambda x: x[0])]
            m, extra = p7.parse_assign(g, positions)
            name = res[i]["names"][-1]
            res[i]["masks"][name] = m
            note(i, step="assign", k=k, name=name, prompt=p, output=g, parsed=m, positions=positions, **extra)
            if k and (m is None or sum(m) < p7.ASSIGN_MIN):
                res[i]["names"].pop()
                res[i]["live"], res[i]["end"], res[i]["assign_failed"] = False, "gated", "gated"
                continue
            if m is None or not any(m):
                res[i]["live"], res[i]["end"] = False, "assignment " + ("unparsed" if m is None else "empty")
                res[i]["assign_failed"] = "unparsed" if m is None else "empty"
                continue
            claimed = [b for b, d in zip(positions, m) if d]
            groups[i][name] = claimed
            taken[i] |= set(claimed)
    for i, it in enumerate(items):
        r, s = res[i], it["sample"]
        if r["live"]:
            r["end"] = "count reached" if len(r["names"]) >= len(s.phases) else "phase cap"
        r["model_names"] = list(r["names"])
        r["checked_names"] = list(r["names"])
        r["groups"] = [groups[i].get(n, []) for n in r["names"]]
        r["leftover"] = sorted(b for b, _, _ in s.bands if b not in taken[i])
        r["model_stop"] = r["end"] == "count reached"
        r.pop("live", None)
    return res


def _assign_then_name(gen_a, gen_n, namer, items, res, subs, live, k, taken, groups, elements, unexplained, fmt, note) -> None:
    """The assign-first step (§31c, the operator 2026-11-11: "asked to assign before the first species is predicted,
    then predicts off of the assignments"): the assign row on the current block with NO phase declared (a prompt
    xml10 never trained: its assign rows always carry the name), then the name asked on the assigned bands alone --
    the assigner's slot 1 (namer self) or p27b's lookup -- and the bands come off when a name is kept."""
    P = [p7.assign_prompt9(subs[i], [], 0, subs[i].bands, unexplained(i, res[i]["names"])) for i in live]
    grp = {}
    for i, p, g in zip(live, P, gen_a(P, "assign")):
        positions = [b for b, _, _ in sorted(subs[i].bands, key=lambda x: x[0])]
        m, extra = p7.parse_assign(g, positions)
        note(i, step="assign", k=k, prompt=p, output=g, parsed=m, positions=positions, **extra)
        if m is None or not any(m) or (k and sum(m) < p7.ASSIGN_MIN):
            res[i]["live"] = False
            res[i]["end"] = "assignment unparsed" if m is None else "assignment empty" if not any(m) else "gated"
            res[i]["assign_failed"] = "unparsed" if m is None else "empty" if not any(m) else "gated"
            continue
        grp[i] = [b for b, d in zip(positions, m) if d]
    ask = sorted(grp)
    blocks = {i: p7.remainder_sample(items[i]["sample"], grp[i]) for i in ask}
    if namer == "self":
        P = [p7.slot_prompt8(blocks[i], [], unexplained(i, res[i]["names"])) for i in ask]
        G = gen_a(P, "slot")
    else:
        P = [lookup_prompt(blocks[i], res[i]["read"]) for i in ask]
        G = gen_n(P, "slot")
    for i, p, g in zip(ask, P, G):
        a = p7.parse_slot(g)
        res[i]["answers"].append(a)
        note(i, step="name", k=k, prompt=p, output=g, parsed=a)
        if a == p7.STOP or not a or any(p7.hit(a, n) for n in res[i]["names"]):
            res[i]["live"] = False
            res[i]["end"] = "stop" if a == p7.STOP else ("repeat" if a else "empty name")
            continue
        res[i]["names"].append(a)
        res[i]["masks"][a] = grp[i]
        groups[i][a] = grp[i]
        taken[i] |= set(grp[i])
    new = sorted({res[i]["names"][-1] for i in ask if res[i]["live"]} - set(elements))
    if new:
        E, _ = fmt.elements(gen_a, new)
        elements.update(E)


def run(args) -> int:
    import quantize_q8 as q8
    import registry

    p7.FORMAT, p7.ASSIGN_FORM, p7.REMAINDER_ELEMENTS = "xml8", args.assign_form, "left"
    p7.MAX_NEW["assign"] = 256 if args.assign_form == "bands" else 64
    p7.ASSIGN_MIN = args.minor_floor or p7.FLOOR
    reg = registry.load()
    sa = p7.Server(str(q8.gguf_path(registry.resolve(reg, args.assigner))), args.device, args.port, log=args.server_log)
    sn = None if args.namer == "self" else p7.Server(str(q8.gguf_path(registry.resolve(reg, args.namer))), args.device, args.port + 1,
                                                     log=(args.server_log + ".namer") if args.server_log else "")  # fmt: skip
    gen_a = p7.make_gen(sa)
    gen_n = gen_a if sn is None else p7.make_gen(sn)
    sf = p7.Server(str(q8.gguf_path(registry.resolve(reg, args.first_namer))), args.device, args.port + 2,
                   log=(args.server_log + ".first") if args.server_log else "") if args.first_namer else None  # fmt: skip
    gen_f = p7.make_gen(sf) if sf is not None else None
    t0 = time.time()
    try:
        items = [it for it in p7.items_for(args) if it["cond"] != "lookup" and it["sample"].bands]
        res = drive(gen_a, gen_n, items, "self" if args.namer == "self" else "lookup", args.count_in_context, gen_first=gen_f, assign_first=args.assign_first)
    finally:
        sa.close()
        if sn is not None:
            sn.close()
        if sf is not None:
            sf.close()
    arm = ("afirst_self" if args.namer == "self" else "afirst_p27b") if args.assign_first else "split" if args.first_namer else "self" if args.namer == "self" else ("count" if args.count_in_context else "nocount")
    rows = []
    for it, r in zip(items, res):
        r["first_group_exact"] = first_group_exact(it["sample"], r)
        r["first_errors"] = first_errors(it["sample"], r)
        rows.append({**p7.meta(it), "step": "hybrid", "arm": arm, "namer": args.namer, "assigner": args.assigner, "gold_n": len(it["sample"].phases),
                     "first_namer": args.first_namer, "seed": args.seed, "minor_floor": args.minor_floor, **r, **p7.score_chain(it, r)})  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=list) + "\n")
    os.replace(tmp, args.out)
    calls = {"assigner": dict(gen_a.calls), **({"namer": dict(gen_n.calls)} if sn is not None else {})}
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}; calls {calls}", flush=True)
    return 0


# ── report ───────────────────────────────────────────────────────────
def two_phase(r: dict) -> bool:
    return r["gold_n"] == 2


def mean(xs) -> str:
    xs = [x for x in xs if x is not None]
    return f"{100 * statistics.fmean(xs):.1f}" if xs else "–"


def pct(xs) -> str:
    xs = [bool(x) for x in xs if x is not None]
    return f"{100 * sum(xs) / len(xs):.1f}" if xs else "–"


def report(rows: list[dict]) -> str:
    arms = [a for a in ("self", "nocount", "count", "split", "afirst_self", "afirst_p27b") if any(r["arm"] == a for r in rows)]
    label = {"afirst_self": "assign first (no name), then p31b names the assigned bands", "afirst_p27b": "assign first (no name), then p27b names the assigned bands", "split": "split: an xml8 model names the first, p27b the rest", "self": "p31b names (reference)", "nocount": "p27b names, no count", "count": "p27b names, the count in context"}
    seeds = sorted({r["seed"] for r in rows})
    L = [f"# The hybrid chain (§31c option C): the namer, p31b assigning (seeds {', '.join(map(str, seeds))}; the gold count stops every arm)", ""]
    L += ["| arm | first right | every phase named: two-phase · LIBS pairs · Raman pairs · singles | exact set two-phase | bands right two / one | partition right two / one | by seed (every, two-phase) |",
          "|---|---|---|---|---|---|---|"]
    for a in arms:
        R = [r for r in rows if r["arm"] == a]
        tw = [r for r in R if two_phase(r)]
        lib = [r for r in tw if "libs" in (r.get("sub") or "")]
        ram = [r for r in tw if r["cond"] == "mixture" and r.get("sub") == "raman"]
        one = [r for r in R if r["gold_n"] == 1]
        by_seed = " / ".join(pct(r["model_every"] for r in tw if r["seed"] == s) for s in seeds)
        L.append(f"| {label[a]} | {pct(r['model_first_ok'] for r in R)} | {pct(r['model_every'] for r in tw)} · {pct(r['model_every'] for r in lib)} · "
                 f"{pct(r['model_every'] for r in ram)} · {pct(r['model_every'] for r in one)} | {pct(r['model_exact_set'] for r in tw)} | "
                 f"{mean(r.get('bands_right') for r in tw)} / {mean(r.get('bands_right') for r in one)} | "
                 f"{pct(r.get('partition_right') for r in tw)} / {pct(r.get('partition_right') for r in one)} | {by_seed} |")
    L += ["", "**Where each two-phase chain ended** (share of two-phase samples; 'count reached' = both names asked).", "",
          "| arm | " + " | ".join(ENDS) + " |", "|---|" + "---|" * len(ENDS)]
    for a in arms:
        tw = [r for r in rows if r["arm"] == a and two_phase(r)]
        c = collections.Counter(r["end"] for r in tw)
        L.append(f"| {label[a]} | " + " | ".join(f"{100 * c[e] / len(tw):.1f}" for e in ENDS) + " |")
    L += ["", "**The names, step by step, on two-phase samples** (step 1 on the whole block; step 2 on the remainder after the first assignment, when the chain got there).", "",
          "| arm | step 1 a gold phase | step 1 the dominant (tie rule) | step 1 the minor | the first assignment exact (step 1 a gold phase) | step 2 asked | step 2 the other gold phase | step 2 the other, given step 1 right and its assignment exact |",
          "|---|---|---|---|---|---|---|---|"]
    for a in arms:
        tw = [r for r in rows if r["arm"] == a and two_phase(r)]
        g1 = [r for r in tw if step_gold(r, 0) is not None]
        asked2 = [r for r in tw if len(r["answers"]) >= 2]
        other = lambda r: step_gold(r, 1) is not None and step_gold(r, 1) != step_gold(r, 0)  # noqa: E731
        clean = [r for r in asked2 if step_gold(r, 0) is not None and r.get("first_group_exact")]
        L.append(f"| {label[a]} | {100 * len(g1) / max(1, len(tw)):.1f} | {pct(r['model_first_ok'] for r in tw)} | {100 * sum(not r['model_first_ok'] for r in g1) / max(1, len(tw)):.1f} | "
                 f"{pct(r.get('first_group_exact') for r in g1)} | {100 * len(asked2) / max(1, len(tw)):.1f} | {pct(other(r) for r in asked2)} | {pct(other(r) for r in clean)} (n={len(clean)}) |")
    if any(r.get("first_errors") for r in rows):
        L += ["", "**The first assignment, when step 1 named a gold phase and step 2 was asked** (two-phase samples): its errors, and the second name after each.", "",
              "| arm | own bands missed (of own) | the other's own bands taken (of them) | exact | missed own only | took the other's only | both | step 2 right: exact / missed only / took only / both |",
              "|---|---|---|---|---|---|---|---|"]
        for a in arms:
            tw = [r for r in rows if r["arm"] == a and two_phase(r) and r.get("first_errors") and len(r["answers"]) >= 2]
            if not tw:
                continue
            fe = [r["first_errors"] for r in tw]
            kind = lambda e: ("both" if e["missed_own"] and e["took_other"] else "missed" if e["missed_own"] else "took" if e["took_other"] else "exact")  # noqa: E731
            ok = lambda r: step_gold(r, 1) not in (None, step_gold(r, 0))  # noqa: E731
            by = {k: [r for r in tw if kind(r["first_errors"]) == k] for k in ("exact", "missed", "took", "both")}
            L.append(f"| {label[a]} | {100 * sum(e['missed_own'] for e in fe) / max(1, sum(e['own'] for e in fe)):.1f} | "
                     f"{100 * sum(e['took_other'] for e in fe) / max(1, sum(e['others'] for e in fe)):.1f} | "
                     + " | ".join(f"{100 * len(by[k]) / len(tw):.1f}" for k in ("exact", "missed", "took", "both")) + " | "
                     + " / ".join(pct(ok(r) for r in by[k]) for k in ("exact", "missed", "took", "both")) + " |")
    if "nocount" in arms and "count" in arms:
        L += ["", "**How much p27b uses the count** (the same sample, the same seed, the two arms; step 2 compared where step 1 kept the same name).", "",
              "| step | samples | answer changed | right → wrong | wrong → right | wrong → another wrong |", "|---|---|---|---|---|---|"]
        idx = {(r["seed"], r["idx"]): r for r in rows if r["arm"] == "count" and r.get("idx") is not None}
        for step, lab in ((0, "step 1, singles (num 1)"), (0, "step 1, two-phase (num 2)"), (1, "step 2, two-phase (num 1)")):
            n = ch = rw = wr = ww = 0
            for a in (r for r in rows if r["arm"] == "nocount"):
                b = idx.get((a["seed"], a.get("idx")))
                if b is None or a["gold_n"] != (1 if "singles" in lab else 2) or len(a["answers"]) <= step or len(b["answers"]) <= step:
                    continue
                if step and a["model_names"][:1] != b["model_names"][:1]:
                    continue
                n += 1
                x, y = a["answers"][step], b["answers"][step]
                if p7.hit(x, y) and p7.hit(y, x):
                    continue
                ch += 1
                gx, gy = step_gold(a, step) is not None, step_gold(b, step) is not None
                rw += gx and not gy
                wr += gy and not gx
                ww += not gx and not gy
            if n:
                L.append(f"| {lab} | {n} | {100 * ch / n:.1f} | {100 * rw / n:.1f} | {100 * wr / n:.1f} | {100 * ww / n:.1f} |")
    return "\n".join(L)


ENDS = ("count reached", "floor", "gated", "repeat", "empty name", "stop", "assignment unparsed", "assignment empty", "phase cap")


def step_gold(r: dict, j: int) -> int | None:
    """The gold phase (its index in r["gold"]) the namer's answer at step j names, or None."""
    if len(r["answers"]) <= j:
        return None
    return next((g for g, n in enumerate(r["gold"]) if p7.hit(r["answers"][j], n)), None)


def first_errors(s: x2.Sample, r: dict) -> dict | None:
    """The first assignment against the first-named gold phase: its own bands missed (left in the remainder), the
    other phases' own bands taken (gone from the remainder; a shared band is the first owner's, as the corpus assigns
    it), impurity bands taken; None when step 1 named no gold phase or nothing was assigned."""
    if not r["model_names"] or not r["groups"] or not r["groups"][0]:
        return None
    j = next((i for i, (n, _) in enumerate(s.phases) if p7.hit(r["model_names"][0], n)), None)
    if j is None:
        return None
    cl = set(r["groups"][0])
    own = {b for b, _, o in s.bands if j in o}
    others = {b for b, _, o in s.bands if o and j not in o}
    imp = {b for b, _, o in s.bands if not o}
    return {"own": len(own), "missed_own": len(own - cl), "others": len(others), "took_other": len(cl & others), "took_impurity": len(cl & imp)}


def first_group_exact(s: x2.Sample, r: dict) -> bool | None:
    """Whether the first assignment claimed exactly the first-named phase's own bands (a band it shares goes to it,
    as the corpus assigns a shared band to its first owner); None when there was no first assignment."""
    if not r["model_names"] or not r["groups"] or not r["groups"][0]:
        return None
    j = next((i for i, (n, _) in enumerate(s.phases) if p7.hit(r["model_names"][0], n)), None)
    if j is None:
        return False
    return set(r["groups"][0]) == {b for b, _, o in s.bands if j in o}


def attach_first_errors(rows: list[dict], args) -> None:
    """For rows written before `first_errors`: rebuild each seed's items (deterministic) and attach it in file order."""
    by_seed = collections.defaultdict(list)
    for r in rows:
        if "first_errors" not in r:
            by_seed[r["seed"]].append(r)
    for seed, rs in by_seed.items():
        a = argparse.Namespace(**{**vars(args), "seed": seed})
        items = [it for it in p7.items_for(a) if it["cond"] != "lookup" and it["sample"].bands]
        for r in rs:
            it = items[r["idx"]]
            assert it["gold"] == r["gold"], (seed, r["idx"])
            r["first_errors"] = first_errors(it["sample"], r)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assigner", default="p31b-c7-xml10-r57-s2a")
    ap.add_argument("--namer", default="p27b-c7-xml4-r44-s2a", help='a registry name (asked in xml4\'s lookup form) or "self" (the assigner names, xml8 slot 1)')
    ap.add_argument("--first-namer", default="", help="the split arm: this xml8 model names the first phase on the whole block (slot 1, the read's elements); --namer names the rest")
    ap.add_argument("--assign-first", action="store_true", help="the assign row before any name (no phase declared), then the name on the assigned bands")
    ap.add_argument("--assign-form", choices=("bands", "mask"), default="bands", help="the assigner's assign row: xml10's written bands (p31b) or xml9's mask (p31)")
    ap.add_argument("--count-in-context", action="store_true", help="the namer's sample tag carries num = the phases still to name")
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=8141)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--sets", default="single,impsingle,mixture,sortmix,real,realmix,modality")
    ap.add_argument("--records", default=ps.pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--minor-floor", type=int, default=None)
    ap.add_argument("--libs-all", action="store_true")
    ap.add_argument("--pairs-file", default=None)
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--rebuild-items", action="store_true", help="with --report: rebuild each seed's probe items (the set flags given) to attach the first assignment's errors to rows made before the field")
    args = ap.parse_args(argv)
    if args.report:
        rows = []
        for p in args.report:
            rows += [{**json.loads(line), "idx": i} for i, line in enumerate(open(p))]
        if args.rebuild_items:
            attach_first_errors(rows, args)
        print(report(rows))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
