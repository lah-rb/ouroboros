#!/usr/bin/env python3
"""Is the model's work on a partially correct first assignment what makes the headline's delta (PROCEDURE §31e; the
operator, 2026-11-14: "Can you test the likelyhood of the models ability to work with the partially correct masks as
the likely delta in the headline?").

chain_product.py's accounting: the product of the exact steps is far under the chains that name every phase, and most
of the difference is chains whose first assignment was not whole. That is a count, not a test -- those chains might
have been named whatever the mask. The test intervenes on the mask alone. On every chain of the standard sets that
named the leader first, the chain's second step is asked again (the name fresh on a block, then its own assignment,
a name it does not bear out dropped, as the chain does), everything else as the chain had it (its own elements line),
on three blocks:

  as assigned   what the model's own first assignment left (the chain's own second step; none under the floor)
  whole mask    the follower's own bands exactly -- what a whole first assignment leaves
  no mask       the whole block, nothing removed

A chain's step is right when the second name is the follower and is kept. The reads, by form:

  M1  THE PARTIAL MASK WORKS if, on the chains whose first assignment was partial (not whole, a second name asked),
      `as assigned` keeps at least half of what `whole mask` adds over `no mask`
  M2  THE PARTIAL MASK MAKES MOST OF THE DELTA if the partial masks' own doing -- the partial chains' share of all
      chains times (`as assigned` - `no mask`) -- is at least half of the delta (every phase named less the exact
      path's first three steps)
  M3  THE ESTIMATE HOLDS if the headline's gain with every mask whole -- the leader-first classes' shares times
      (`whole mask` - `as assigned`) -- is within 3 points of the class-rate estimate on record (+10.3 with LIBS,
      +20.8 Raman only)

  ./.venv/bin/python mask_tolerance.py --run --model p31f-c7-xml10-r60-s2a --label p31f-s2a --form libs --device 0 --port 8171
  ./.venv/bin/python mask_tolerance.py --label p31f-s2a --out bench/xml9/report_mask_tolerance_p31f.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os

import chain_lag as cl
import chain_product as cp
import el_drop as ed

ARMS = ("as assigned", "whole mask", "no mask")
PARTIAL = cp.LEFT[1:5]  # clean plus a shared band, short, the leader's own left in, both: not whole, a second name asked
#: PROCEDURE §31e "The steps multiplied": the gain with every remainder clean, by the class rates -- r60's, the one model M3 was registered for
ESTIMATES = {"p31f-s2a": {True: 0.103, False: 0.208}}
HALF, BAND = 0.5, 0.03
ANSWERS = ("the follower, kept", "the follower, dropped by its assignment", "another mineral", "the leader again", "the stop", "none")
F = frozenset


def blocks(bands: list[tuple[int, frozenset]], g0: set, lead: int, floor: int = cl.FLOOR) -> dict:
    """The three arms' blocks as band positions (block order); `as assigned` is None where the chain asked no second
    name (no first assignment, or fewer than `floor` bands left)."""
    every = [b for b, _ in bands]
    left = [b for b in every if b not in g0]
    return {ARMS[0]: left if g0 and len(left) >= floor else None, ARMS[1]: [b for b, o in bands if o == F({1 - lead})], ARMS[2]: every}


def chain_line(r: dict) -> str | None:
    """The elements line the chain showed at its second step: the model's read less its recall of its first name."""
    if not r.get("read"):
        return None
    recall = (r.get("name_elements") or {}).get(r["model_names"][0]) or ""
    return " ".join(sorted(set(r["read"].split()) - set(recall.split()))) or None


def answered(r: dict) -> str:
    """What an arm's second step came to (`ends`: why the chain stopped at the name -- the stop, the first name again, nothing)."""
    return ANSWERS[0] if r["ok"] else ANSWERS[1] if r["right"] else {"the stop": ANSWERS[4], "the leader again": ANSWERS[3], "none": ANSWERS[5]}.get(r.get("ends"), ANSWERS[2])


def works(a: float | None, w: float | None, n: float | None) -> str:
    """M1's registered rule on the partial chains' rates."""
    if None in (a, w, n):
        return "no read"
    return "THE PARTIAL MASK WORKS" if w > n and a - n >= HALF * (w - n) - 1e-9 else "THE PARTIAL MASK KEEPS UNDER HALF"


def makes_delta(own: float | None, delta: float | None) -> str:
    """M2's registered rule: the partial masks' own doing against the delta."""
    if own is None or delta is None:
        return "no read"
    return "THE PARTIAL MASK MAKES MOST OF THE DELTA" if own >= HALF * delta - 1e-9 else "UNDER HALF OF THE DELTA IS THE PARTIAL MASK'S"


def holds(gain: float | None, estimate: float | None) -> str:
    """M3's registered rule on the headline's gain with every mask whole (a model with no estimate on record has no rule)."""
    if gain is None or estimate is None:
        return "no read" if gain is None else "no estimate on record"
    return "THE ESTIMATE HOLDS" if abs(gain - estimate) <= BAND + 1e-9 else "THE ESTIMATE IS OFF BY MORE THAN THREE POINTS"


def summarize(facts: list[dict], rows: list[dict]) -> dict:
    """One form. `facts`: every two-phase chain of the sets (chain_product.facts); `rows`: the arms' rows of the
    leader-first chains ({"cls", "arm", "ok"}). Shares are of all chains; an arm's rate is over the class's chains
    (a chain with no second ask counts as not right)."""
    n = len(facts)
    count = collections.Counter(d["left"] for d in facts if d["first"] == cp.FIRST[0])
    R = lambda sel, arm: ed.rate([r for r in rows if r["arm"] == arm and sel(r["cls"])], "ok")  # noqa: E731
    classes = [{"cls": c, "share": count[c] / n, **{a: R(lambda x, c=c: x == c, a) for a in ARMS}} for c in cp.LEFT if count[c]]
    part = {a: R(lambda x: x in PARTIAL, a) for a in ARMS}
    share = sum(count[c] for c in PARTIAL) / n
    s = cp.steps(facts)
    headline, exact = s["every"], s["names_product"]
    d = lambda x, y: sum(c["share"] * (c[x] - c[y]) for c in classes if c[x] is not None and c[y] is not None)  # noqa: E731
    return {"n": n, "classes": classes, "partial": part, "partial_share": share, "headline": headline, "exact": exact, "delta": headline - exact,
            "own": share * (part[ARMS[0]] - part[ARMS[2]]) if None not in part.values() else None,
            "without": share * part[ARMS[2]] if part[ARMS[2]] is not None else None, "via_partial": share * part[ARMS[0]] if part[ARMS[0]] is not None else None,
            "gain_whole": d(ARMS[1], ARMS[0]) if rows else None, "gain_none": d(ARMS[2], ARMS[0]) if rows else None}  # fmt: skip


# ── the chains ───────────────────────────────────────────────────────
def load(label: str) -> list[dict]:
    """Every two-phase mixture chain of the standard sets (mf2, seeds 1 - 3) with its row, sample and facts."""
    import probe_steps as ps

    realmix = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json")
    out = []
    for seed in (1, 2, 3):
        items = [it for it in ps.build(set(cp.STD_SETS.split(",")), ps.pl.RECORDS, realmix, seed=seed, scale=2.0, floor=True, libs_all=True, minor_floor=2)
                 if it["cond"] != "lookup" and it["sample"].bands]  # fmt: skip
        rows = [json.loads(line) for line in open(f"{cp.B9}/chain_{label}_mf2_s{seed}.assign_fresh.jsonl")]
        assert len(rows) == len(items) and all(it["gold"] == r["gold"] and it["sub"] == r["sub"] for it, r in zip(items, rows)), seed
        for i, (it, r) in enumerate(zip(items, rows)):
            s = it["sample"]
            if r["gold_n"] == 2 and r["cond"] == "mixture":
                lead = [n for n, _ in s.phases].index(r["gold"][0])
                bands = [(b, F(o)) for b, _, o in s.bands]
                out.append({"seed": seed, "i": i, "r": r, "s": s, "lead": lead, "bands": bands, "libs": bool(s.libs), **cp.facts(r, bands, lead)})
    return out


# ── the arms (inference) ─────────────────────────────────────────────
def run(args) -> int:
    import probe_xml7 as p7
    import quantize_q8 as q8
    import registry

    p7.FORMAT, p7.ASSIGN_FORM, p7.ASSIGN_MIN = "xml8", "bands", cl.FLOOR  # the readout's own settings (--assign-form bands, --minor-floor 2)
    p7.MAX_NEW["assign"] = 256
    libs = args.form == "libs"
    chains = [c for c in load(args.label) if c["first"] == cp.FIRST[0] and c["libs"] == libs]
    asks = []  # (chain, arm, the block's sample or None, the elements line, the name prompt)
    for c in chains:
        r, line = c["r"], chain_line(c["r"])
        g0 = set(r["groups"][0]) if r.get("groups") else set()
        for arm, keep in blocks(c["bands"], g0, c["lead"]).items():
            sub = p7.remainder_sample(c["s"], keep) if keep is not None else None
            asks.append((c, arm, sub, line, p7.slot_prompt8(sub, [], line) if sub else None))
    backend = p7.Server(str(q8.gguf_path(registry.resolve(registry.load(), args.model))), args.device, args.port, log=args.server_log)
    gen = p7.make_gen(backend)
    try:
        prompts = sorted({p for *_, p in asks if p})
        named = {p: p7.parse_slot(g) for p, g in zip(prompts, gen(prompts, "slot"))}
        gates = {}  # the second assignment for each name that goes on: (name prompt) -> assign prompt
        for c, arm, sub, line, p in asks:
            a = named.get(p)
            if p and a and a != p7.STOP and not p7.hit(a, c["r"]["model_names"][0]):
                gates[p] = p7.assign_prompt9(sub, [c["r"]["model_names"][0], a], 1, sub.bands, line)
        aprompts = sorted(set(gates.values()))
        written = dict(zip(aprompts, gen(aprompts, "assign")))
    finally:
        failed = backend.failed
        backend.close()
    out = args.rows or os.path.join(cp.B9, f"mask_tolerance_{args.label}_{args.form}.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for c, arm, sub, line, p in asks:
            r, a = c["r"], named.get(p)
            kept = None
            if p in gates:
                m, _ = p7.parse_assign(written[gates[p]], [b for b, _, _ in sorted(sub.bands, key=lambda x: x[0])])
                kept = m is not None and sum(m) >= p7.ASSIGN_MIN
            right = bool(a) and a != p7.STOP and p7.hit(a, r["gold"][1])
            ends = None if p in gates else "the stop" if a == p7.STOP else "the leader again" if a else "none"
            names = r.get("model_names") or []
            fh.write(json.dumps({"probe": f"s{c['seed']}", "i": c["i"], "form": args.form, "gold": r["gold"], "cls": c["left"], "arm": arm, "asked": p is not None,
                                 "n_block": len(sub.bands) if sub else 0, "line": line, "answer": a, "ends": ends, "kept": kept, "right": right, "ok": bool(right and kept),
                                 "file_ok": len(names) >= 2 and p7.hit(names[1], r["gold"][1]), "file_every": c["every"], "model": args.label, "backend": "q8"},
                                ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(chains)} leader-first chains ({args.form}), {len(prompts)} name prompts, {len(aprompts)} assign prompts ({failed} failed) -> {out}", flush=True)
    return 1 if failed else 0


# ── the report ───────────────────────────────────────────────────────
def pct(x, signed: bool = False) -> str:
    return ed.pct(x, signed)


def section(form: str, libs: bool, facts: list[dict], rows: list[dict], estimate: float | None = None) -> list[str]:
    S = summarize(facts, rows)
    arm = lambda a, sel=lambda r: True: [dict(r, right=r["ok"]) for r in rows if r["arm"] == a and sel(r)]  # noqa: E731
    part = lambda r: r["cls"] in PARTIAL  # noqa: E731
    L = [f"## {form} ({S['n']} two-phase chains; every phase named {pct(S['headline'])}, the exact path's first three steps {pct(S['exact'])}, the delta {pct(S['delta'])})", "",
         "The leader named first; the second step right (the follower named and kept), by what the first assignment left:", "",
         "| what the first assignment left | share of chains | " + " | ".join(ARMS) + " |", "|---|---|---|---|---|"]  # fmt: skip
    L += [f"| {c['cls']} | {pct(c['share'])} | " + " | ".join(pct(c[a]) for a in ARMS) + " |" for c in S["classes"]]
    P = S["partial"]
    L += [f"| **partial masks** (not whole, a second name asked) | **{pct(S['partial_share'])}** | " + " | ".join(f"**{pct(P[a])}**" for a in ARMS) + " |", ""]
    w_a, a_n = ed.paired(arm(ARMS[1], part), arm(ARMS[0], part)), ed.paired(arm(ARMS[0], part), arm(ARMS[2], part))
    kept = (P[ARMS[0]] - P[ARMS[2]]) / (P[ARMS[1]] - P[ARMS[2]]) if None not in P.values() and P[ARMS[1]] > P[ARMS[2]] else None
    L += [f"**M1: {works(P[ARMS[0]], P[ARMS[1]], P[ARMS[2]])}** — on the partial chains the model's own mask keeps {pct(kept)} % of what a whole mask adds over no mask "
          f"(as assigned − no mask {ed.diff_cell(a_n)}; whole mask − as assigned {ed.diff_cell(w_a)}; intervals resample followers).", "",
          f"**M2: {makes_delta(S['own'], S['delta'])}** — of the delta's {pct(S['delta'])} points, the partial-mask chains bring {pct(S['via_partial'])}: {pct(S['own'])} are the masks' own doing "
          f"(as assigned less no mask) and {pct(S['without'])} would be named with no mask at all; the rest of the delta is chains off the leader-first path.", "",
          f"**M3: {holds(S['gain_whole'], estimate)}** — with every first assignment whole the headline would be {pct(S['headline'] + S['gain_whole'])} ({pct(S['gain_whole'], True)}; the estimate on record {pct(estimate, True)}); "
          f"with no mask at all {pct(S['headline'] + S['gain_none'])} ({pct(S['gain_none'], True)}).", ""]  # fmt: skip
    asked = [r for r in rows if r["arm"] == ARMS[0] and r["asked"]]
    L += [f"The re-ask against the file: `as assigned` gives the file's own second step (the follower named second and kept, or not) on "
          f"{pct(sum(r['ok'] == r['file_ok'] for r in asked) / len(asked) if asked else None)} % of the {len(asked)} chains asked.", "",
          "What the second step came to, share of the arm's partial chains:", "", "| arm | " + " | ".join(ANSWERS) + " |", "|---|" + "---|" * len(ANSWERS)]  # fmt: skip
    for a in ARMS:
        v = [r for r in rows if r["arm"] == a and part(r)]
        c = collections.Counter(answered(r) for r in v)
        L.append(f"| {a} | " + " | ".join(pct(c[k] / len(v) if v else None) for k in ANSWERS) + " |")
    return L + [""]


def report(label: str) -> str:
    facts = cp.sets_on_file(label).get("the standard sets", [])
    L = [f"# The partial first assignment and the headline's delta: {label}, the standard sets (§31e)", "",
         "Every chain that named the leader first, its second step asked again on three blocks: what the model's own first assignment left, what a whole one leaves, the whole block. Rates in %.", ""]
    for form, libs in cp.FORMS:
        path = os.path.join(cp.B9, f"mask_tolerance_{label}_{'libs' if libs else 'raman'}.jsonl")
        if os.path.exists(path):
            L += section(form, libs, [d for d in facts if d["libs"] == libs], [json.loads(line) for line in open(path)], ESTIMATES.get(label, {}).get(libs))
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="ask the arms (inference); without it, the report from the files")
    ap.add_argument("--model", help="a registry name (--run)")
    ap.add_argument("--label", default="p31f-s2a")
    ap.add_argument("--form", choices=("libs", "raman"), default="libs")
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=8171)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--rows", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.run:
        return run(args)
    text = report(args.label)
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
