#!/usr/bin/env python3
"""§31e's pre-registered reads, scripted before any result (PROCEDURE §31e):

  the probe (P1 - P4)   pairs of two of r58's staged minerals on today's weights (bench/xml10/staged_*_{p31d,p31b}-s2a):
                        the whole mask at slot 1 by the phase-1 mineral's level and its partner's, beside the same
                        minerals with an unstaged partner (the dose probe); the errors of a 500-level mineral against
                        a more exposed partner; the chain with both phases staged; trained pairs against untrained
  r59 (F1 - F5, C1, N1) flat 500 for 400 minerals (p31e): the flat level against r58's 500 level; the familiar
                        partner; the chain by class; the dose within minerals across the two runs; the new minerals;
                        the controls; the name

A mineral's rate is over its records, a table's number the mean over minerals; intervals resample minerals. Sections
whose files are not on record yet are left out.

  ./.venv/bin/python flat_report.py --out bench/xml10/report_flat_p31e.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics as st

import chain_lag as cl
import dose_report as dr

V7 = os.path.expanduser("~/corpora/rock-olmo-training/v7")
B10 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench", "xml10")
CTRL, R58, HELD, END = "p31b-s2a", "p31d-s2a", "p31e-s2", "p31e-s2a"
CLEAN = "exactly the other phase's"  # chain_lag's name for a remainder that is the other phase's own bands
BUCKETS = ((500, 500, "500"), (1000, 1000, "1,000"), (1500, 2500, "1,500 – 2,500"), (3000, 5000, "3,000 – 5,000"))


def bucket(level: int | None) -> str:
    return next((name for lo, hi, name in BUCKETS if level is not None and lo <= level <= hi), "unstaged")


def load(kind: str, label: str, d: str = B10) -> list[dict]:
    p = os.path.join(d, f"{kind}_{label}.jsonl")
    return [json.loads(line) for line in open(p)] if os.path.exists(p) else []


def partner(r: dict) -> str:
    first = dr.first(r)
    return next((g for g in r["gold"] if g != first), first)


def by_mineral(rows: list[dict], sel) -> dict[str, list[dict]]:
    """{the phase-1 mineral: its slot-1 rows of two-phase blocks that `sel(row, mineral, partner)` keeps}."""
    out: dict = collections.defaultdict(list)
    for r in dr.slot1(rows):
        m, p = dr.first(r), partner(r)
        if sel(r, m, p):
            out[m].append(r)
    return out


def over(d: dict, key: str = "exact") -> tuple[float | None, int]:
    v = [dr.rate(rs, key) for rs in d.values() if rs]
    return (st.fmean(v) if v else None, len(v))


def paired(a: dict, b: dict, n: int = 2000, seed: int = 0) -> tuple[float | None, float | None, float | None, int]:
    """(mean over minerals of rate a - rate b, 2.5 %, 97.5 %, minerals) for the minerals in both."""
    d = [dr.rate(a[m]) - dr.rate(b[m]) for m in sorted(a) if a[m] and b.get(m)]
    if len(d) < 2:
        return (st.fmean(d) if d else None, None, None, len(d))
    rng = random.Random(seed)
    bs = sorted(st.fmean(rng.choices(d, k=len(d))) for _ in range(n))
    return st.fmean(d), bs[int(0.025 * n)], bs[int(0.975 * n) - 1], len(d)


def helps(diff: tuple) -> str:
    """F2's registered rule on the paired difference (staged partner - unstaged partner)."""
    est, lo, hi, _ = diff
    return "no read" if lo is None else "HELPS" if lo > 0 else "HURTS" if hi < 0 else "NO EFFECT"


def lifts(both: float | None, one: float | None) -> str:
    """F3's registered rule: both-staged chains name every phase at least 10 points above staged-leads-unstaged."""
    return "no read" if both is None or one is None else "THE FLAT BUILD LIFTS THE CHAIN" if both - one >= 0.10 else "NO LIFT OF TEN POINTS"


def p(x, signed: bool = False) -> str:
    return dr.pct(x, signed)


def cell(d: dict, key: str = "exact") -> str:
    v, n = over(d, key)
    return f"{p(v)} ({n})"


def chain_classes(pairs_file: str, label: str, kind: str, level_of) -> dict[str, list[dict]]:
    path = os.path.join(B10, f"{kind}_chain_{label}.jsonl")
    out: dict = collections.defaultdict(list)
    if not os.path.exists(path):
        return out
    for r, positions, owners, s in cl.rows_with_blocks(pairs_file, path):
        if r["gold_n"] != 2:
            continue
        lead = [n for n, _ in s.phases].index(r["gold"][0])
        out[f"{bucket(level_of(r['gold'][0]))} → {bucket(level_of(r['gold'][1]))}"].append(cl.classify(r, positions, owners, lead) | {"group": r.get("group"), "sub": r["sub"], "share": r.get("share")})
    return out


def chain_table(classes: dict[str, dict[str, list[dict]]], order: list[str]) -> list[str]:
    """classes: {model: {class: chains}} -> rows of first / whole / clean remainder / second on it / every."""
    L = ["| who leads → who follows | model | chains | first name right | its assignment whole | a clean remainder | the second name on it | every phase named |", "|---|---|---|---|---|---|---|---|"]
    for k in order:
        for model, by in classes.items():
            if by.get(k):
                T = cl.tables(by[k])
                L.append(f"| {k} | {model} | {T['n']} | {p(T['first'])} | {p(T['whole'])} | {p(T['left'].get(CLEAN, 0.0))} | {p(T['clean']['right'])} | {p(T['every'])} |")
    return L


def probe_section(plan58: dict) -> list[str]:
    lv = {m: v["level"] for m, v in plan58["minerals"].items()}
    S = {lab: load("staged_assign", lab) for lab in (R58, CTRL)}
    if not S[R58]:
        return []
    D = {lab: load("dose_assign", lab) for lab in (R58, CTRL)}
    names = [b[2] for b in BUCKETS]
    L = ["## The probe: two of r58's staged minerals, on today's weights", "", "### P1. The whole mask at slot 1 by the phase-1 mineral's level and its partner's (pairs the stage never trained)", "",
         "| phase 1 at | " + " | ".join(f"partner at {n}" for n in names) + f" | an unstaged partner (the dose probe) | {CTRL}: the same pairs pooled | an unstaged partner |", "|---|" + "---|" * (len(names) + 3)]
    un = lambda r: r.get("group") == "untrained"  # noqa: E731
    for a in names:
        cells = [cell(by_mineral(S[R58], lambda r, m, q, a=a, b=b: un(r) and bucket(lv.get(m)) == a and bucket(lv.get(q)) == b)) for b in names]
        dose = lambda lab, a=a: by_mineral(D[lab], lambda r, m, q: r.get("group") == "dose" and bucket(lv.get(m)) == a and q not in lv)  # noqa: E731
        L.append(f"| {a} | " + " | ".join(cells) + f" | {cell(dose(R58))} | {cell(by_mineral(S[CTRL], lambda r, m, q, a=a: un(r) and bucket(lv.get(m)) == a))} | {cell(dose(CTRL))} |")
    flat = by_mineral(S[R58], lambda r, m, q: un(r) and lv.get(m) == 500 and lv.get(q) == 500)
    unst = by_mineral(D[R58], lambda r, m, q: r.get("group") == "dose" and lv.get(m) == 500 and q not in lv)
    d = paired(flat, unst)
    L += ["", f"The flat condition inside r58 — both minerals at the 500 level — against the same minerals with an unstaged partner: {p(d[0], True)} ({p(d[1], True)} .. {p(d[2], True)}) over {d[3]} minerals.", "",
          "### P2. The errors by the partner's level (the phase-1 mineral at the 500 level; then at 3,000 – 5,000)", "",
          "| phase 1 at | partner | records | own bands missed | the partner's bands claimed |", "|---|---|---|---|---|"]
    for a in (names[0], names[-1]):
        for b in names:
            rs = [r for v in by_mineral(S[R58], lambda r, m, q, a=a, b=b: un(r) and bucket(lv.get(m)) == a and bucket(lv.get(q)) == b).values() for r in v]
            e = dr.errors(rs)
            L.append(f"| {a} | {b} | {len(rs)} | {p(e[0])} | {p(e[1])} |")
        rs = [r for v in by_mineral(D[R58], lambda r, m, q, a=a: r.get("group") == "dose" and bucket(lv.get(m)) == a and q not in lv).values() for r in v]
        e = dr.errors(rs)
        L.append(f"| {a} | unstaged (the dose probe) | {len(rs)} | {p(e[0])} | {p(e[1])} |")
    pf = os.path.join(B10, "staged_probe_pairs.json")
    C = {lab: chain_classes(pf, lab, "staged", lv.get) for lab in (R58, CTRL)}
    order = sorted({k for by in C.values() for k in by}, key=lambda k: -len(C[R58].get(k, [])))
    L += ["", "### P3. The chain with both phases staged", ""] + chain_table(C, order)
    allc = [c for k in order for c in C[R58].get(k, [])]
    if allc:
        T = cl.tables(allc)
        L += ["", "The second name on a clean remainder by bands left, every class pooled (" + R58 + "): " + "; ".join(
            f"{b['lo'] if b['lo'] == b['hi'] else str(b['lo']) + ' – ' + str(b['hi']) if b['hi'] < 99 else str(b['lo']) + ' or more'}: {p(b['right'])} ({b['n']})" for b in T["by_size"]) + "."]
    L += ["", "### P4. Pairs the stage trained against pairs it never did (" + R58 + ")", "", "| phase 1 at → partner at | untrained: whole mask | trained: whole mask | untrained: every phase | trained: every phase |", "|---|---|---|---|---|"]
    for a in names:
        for b in names:
            t = by_mineral(S[R58], lambda r, m, q, a=a, b=b: r.get("group") == "trained" and bucket(lv.get(m)) == a and bucket(lv.get(q)) == b)
            u = by_mineral(S[R58], lambda r, m, q, a=a, b=b: un(r) and bucket(lv.get(m)) == a and bucket(lv.get(q)) == b)
            if t and u:
                ch = C[R58].get(f"{a} → {b}", [])
                ev = lambda g: p(cl.share([c for c in ch if c["group"] == g], lambda c: c["every"]))  # noqa: E731
                L.append(f"| {a} → {b} | {cell(u)} | {cell(t)} | {ev('untrained')} | {ev('trained')} |")
    return L + [""]


def flat_section(plan58: dict, plan59: dict) -> list[str]:
    lv58 = {m: v["level"] for m, v in plan58["minerals"].items()}
    st59 = set(plan59["minerals"])
    new = st59 - set(lv58)
    D = {lab: load("dose_assign", lab) for lab in (CTRL, R58, HELD, END)}
    if not D[END]:
        return []
    dose = lambda r: r.get("group") == "dose"  # noqa: E731
    one = {lab: by_mineral(D[lab], lambda r, m, q: dose(r) and m in lv58 and q not in st59) for lab in D}  # an r58 mineral leads, its partner unstaged in r59
    L = ["## r59: flat 500 for 400 minerals", "", "### F1. The flat level: an r58 mineral as phase 1, its partner unstaged", "",
         "| model | minerals | whole mask exact | per band |", "|---|---|---|---|"]
    for lab in (CTRL, R58, HELD, END):
        if one[lab]:
            L.append(f"| {lab} | {over(one[lab])[1]} | {p(over(one[lab])[0])} | {p(over(one[lab], 'band_acc')[0])} |")
    g = paired(one[END], one[CTRL])
    v = over(one[END])[0]
    L += ["", f"The paired gain over {CTRL}: {p(g[0], True)} ({p(g[1], True)} .. {p(g[2], True)}) over {g[3]} minerals. "
          f"**The registered rule (inside r58's 500-level interval, 50.9 – 68.5): {'REPRODUCED' if v is not None and 0.509 <= v <= 0.685 else 'NOT REPRODUCED'} ({p(v)}).**"]
    twenty = lambda lab: {m: rs for m, rs in one[lab].items() if lv58[m] == 500}  # noqa: E731
    t = paired(twenty(END), twenty(R58))
    L += ["", f"r58's twenty 500-level minerals, here against there on the same records: {p(over(twenty(END))[0])} against {p(over(twenty(R58))[0])}, {p(t[0], True)} ({p(t[1], True)} .. {p(t[2], True)}).", "",
          "### F2. The familiar partner: the same minerals with a staged partner", ""]
    S = {lab: load("staged_assign", lab) for lab in (CTRL, R58, END)}
    both_d = by_mineral(D[END], lambda r, m, q: dose(r) and m in lv58 and q in st59)
    both_s = by_mineral(S[END], lambda r, m, q: r.get("group") == "untrained" and m in st59 and q in st59)
    for name, both in (("a staged partner among the 200 new (the dose probe)", both_d), ("a staged partner among r58's (the staged probe, untrained pairs)", both_s)):
        d = paired(both, one[END])
        L.append(f"- {name}: {cell(both)} against {p(over({m: one[END][m] for m in both if one[END].get(m)})[0])} with an unstaged partner; paired {p(d[0], True)} ({p(d[1], True)} .. {p(d[2], True)}) over {d[3]} minerals — **{helps(d)}**.")
    L += ["", "### F3. The chain by class", ""]
    level59 = lambda m: 500 if m in st59 else None  # noqa: E731
    C = {lab: chain_classes(os.path.join(B10, "dose_probe_pairs.json"), lab, "dose", level59) for lab in (END, R58, CTRL)}
    order = sorted({k for by in C.values() for k in by}, key=lambda k: -len(C[END].get(k, [])))
    L += chain_table(C, order)
    ev = lambda k: cl.tables(C[END][k])["every"] if C[END].get(k) else None  # noqa: E731
    L += ["", f"**The registered rule: {lifts(ev('500 → 500'), ev('500 → unstaged'))}** (both staged {p(ev('500 → 500'))}, a staged mineral leading an unstaged one {p(ev('500 → unstaged'))}).", ""]
    CS = {lab: chain_classes(os.path.join(B10, "staged_probe_pairs.json"), lab, "staged", level59) for lab in (END, R58, CTRL)}
    if CS[END]:
        L += ["The staged probe's pairs (two of r58's minerals; both at 500 here, at their r58 levels on " + R58 + "):", ""] + chain_table(CS, sorted(CS[END], key=lambda k: -len(CS[END][k]))) + [""]
    L += ["### F4. The dose within minerals, across the two runs (an r58 mineral as phase 1, its partner unstaged)", "", f"| r58 level | minerals | {CTRL} | {R58} (at its level) | {END} (at 500) | {END} − {R58} |", "|---|---|---|---|---|---|"]
    for lvl in sorted(set(lv58.values())):
        sub = lambda lab: {m: rs for m, rs in one[lab].items() if lv58[m] == lvl}  # noqa: E731
        d = paired(sub(END), sub(R58))
        L.append(f"| {lvl} | {d[3]} | {p(over(sub(CTRL))[0])} | {p(over(sub(R58))[0])} | {p(over(sub(END))[0])} | {p(d[0], True)} ({p(d[1], True)} .. {p(d[2], True)}) |")
    L += ["", "### F5. The 200 new minerals as phase 1", "", "| partner | model | minerals | whole mask exact |", "|---|---|---|---|"]
    for name, sel in (("unstaged (the control pairs)", lambda r, m, q: m in new and q not in st59), ("an r58 mineral, staged (the dose pairs)", lambda r, m, q: m in new and q in st59)):
        for lab in (CTRL, R58, END):
            d = by_mineral(D[lab], sel)
            L.append(f"| {name} | {lab} | {over(d)[1]} | {p(over(d)[0])} |")
    L += ["", "### C1. The controls: pairs with no staged mineral", "", "| model | records | whole mask exact | per band |", "|---|---|---|---|"]
    for lab in (CTRL, R58, HELD, END):
        rs = [r for r in dr.slot1(D[lab]) if dr.first(r) not in st59 and partner(r) not in st59]
        if rs:
            L.append(f"| {lab} | {len(rs)} | {p(dr.rate(rs))} | {p(dr.rate(rs, 'band_acc'))} |")
    c = lambda lab: dr.rate([r for r in dr.slot1(D[lab]) if dr.first(r) not in st59 and partner(r) not in st59])  # noqa: E731
    if c(END) is not None and c(CTRL) is not None:
        L += ["", f"**The registered rule (within 3 points of {CTRL}): {'WITHIN' if abs(c(END) - c(CTRL)) <= 0.03 else 'OUTSIDE'} ({p(c(END) - c(CTRL), True)}).**"]
    L += ["", "### N1. The first name where a staged mineral leads (the chains above)", ""]
    for k in ("500 → unstaged", "500 → 500"):
        L.append(f"- {k}: " + ", ".join(f"{lab} {p(cl.tables(C[lab][k])['first'])}" for lab in (END, R58, CTRL) if C[lab].get(k)) + ".")
    return L + [""]


def report() -> str:
    plan58 = json.load(open(os.path.join(V7, "stage2a10d_plan.json")))
    p59 = os.path.join(V7, "stage2a10e_plan.json")
    L = ["# The flat read (§31e)", "", "The assign row on gold names at slot 1 of two-phase blocks (the written form) and the fresh assign chain; rates in %, a number in brackets the minerals behind it.", ""]
    L += probe_section(plan58)
    if os.path.exists(p59):
        L += flat_section(plan58, json.load(open(p59)))
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    text = report()
    if a.out:
        with open(a.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(a.out + ".tmp", a.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
