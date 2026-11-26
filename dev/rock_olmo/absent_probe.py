#!/usr/bin/env python3
"""The absent row's probe: a name checked against the block, asked of a model (PROCEDURE §31n, r67).

Two sets of asks, each the check document of corpus_absent with the rule's own answer as the gold:

  corpus   the held-out samples of the stage's corpus (docs/absent_asks.jsonl, copied to bench/xml10/absent_asks.jsonl):
           two-phase samples by the recipe's own call that no training row shows, a wrong name drawn by the steer and
           a right one, the bands form and with LIBS the elements form
  tuples   the §31g checks' WHOLE blocks (the 100 tuples at two to seven minerals, 8 bands a mineral, on a 1 cm-1
           grid at reference positions) -- every mineral of each block (a right name) and every wrong name r61 gave
           on that block in the rows on file (its first names and its cleared names), with LIBS and Raman only:
           the read at 14 to 56 bands, where the misses sit. `--build-tuples` writes them

An answer is EXACT when it is the gold; the row OBJECTS when it lists anything (`any`) or two bands and more (`two`):
the two gates a chain may read it by (probe_xml7.CHECK_GATE).

  ./.venv/bin/python absent_probe.py --build-tuples
  ./.venv/bin/python absent_probe.py --run --set corpus --model p31m-c7-xml12-r67-s2a --label p31m-s2a --device cuda:0
  ./.venv/bin/python absent_probe.py --out bench/xml10/report_absent_probe.md --labels p31g-s2a,p31m-s2,p31m-s2a
  ./.venv/bin/python absent_probe.py --chain p31m-s2a --out bench/xml10/report_absent_chain.md   # the chain as run against the chain with the check
"""

from __future__ import annotations

import argparse
import collections
import json
import os

import corpus_absent as A
import element_removal as ER

B10 = ER.B10
STOP = A.STOP
SETS = {"corpus": os.path.join(B10, "absent_asks.jsonl"), "tuples": os.path.join(B10, "absent_asks_tuples.jsonl")}
WRONG_FROM = "p31g-s2a"  # the wrong names of the tuples set: r61's, from the rows on file
NEAR = {1: 2}  # a written band this close to the gold's counts as it (a grid of 1 alone: coarser grids are exact)


# ── pure (tested) ────────────────────────────────────────────────────
parse = A.parse_answer


def items(answer, content: str) -> list:
    """An answer as its list (the stop and nothing usable: none)."""
    if answer in (STOP, None):
        return []
    return list(answer)


def gold_items(gold: str, content: str) -> list:
    return items(parse(gold, content), content)


def judge(answer, a: dict) -> dict:
    """One answer against its ask: exact (the gold, in its order), near (the bands of a 1 cm-1 block within 2), the
    count right, the gold's items it wrote and missed and the items it wrote that the gold has not, and the two gates
    on the answer and on the gold (objects: anything listed / two and more)."""
    content, grid = a["content"], a.get("grid", 1)
    G, W = gold_items(a["gold"], content), items(answer, content)
    tol = NEAR.get(grid, 0) if content == "bands" else 0
    near = len(G) == len(W) and all((abs(w - g) <= tol) if content == "bands" else w == g for w, g in zip(sorted(W), sorted(G)))
    return {"exact": answer is not None and W == G and (answer == STOP) == (not G), "near": answer is not None and near, "count": len(W) == len(G), "unusable": answer is None,
            "hit": len(set(W) & set(G)), "missed": len(set(G) - set(W)), "false": len(set(W) - set(G)), "gold_n": len(G), "n": len(W),
            "any": len(W) >= 1, "two": len(W) >= 2, "gold_any": len(G) >= 1, "gold_two": len(G) >= 2}  # fmt: skip


def tuple_asks(blocks: dict, rows: list[dict], samples: dict, ref: dict, elements: dict, hit, who_fn, lookup, lower: dict) -> list[dict]:
    """The tuples set: for every whole block, each mineral of it (right) and each wrong name on file for it -- the
    greedy answers of `rows` (first names and cleared names) that name a reference mineral outside the sample --
    asked on the bands and, with LIBS, on the elements."""
    wrong: dict = collections.defaultdict(dict)
    for r in rows:
        b = blocks.get((r["form"], r["t"], r["n"], r["k"]))
        if b is None or who_fn(r["greedy"], b["names"], r["k"], b["still"]) != "outside":
            continue
        g = lookup(r["greedy"], lower)
        if g and g in ref and g in elements:
            wrong[(r["form"], r["t"], r["n"])].setdefault(g, r["cat"])
    out = []
    for (form, t, n), s in sorted(samples.items()):
        names = [m for m, _ in s.phases]
        cands = [(m, "right", None) for m in names] + [(m, "wrong", cat) for m, cat in sorted(wrong.get((form, t, n), {}).items())]
        for m, who, cat in cands:
            for content in ("bands", "elements") if s.libs else ("bands",):
                out.append(A.ask(s, m, content, who, ref, elements, t=t, n=n, form=form, leader=(m == names[0]) if who == "right" else None, wrong_at=cat))
    return out


def table(rows: list[dict], key) -> dict:
    """{group: counts} over judged rows: asks, exact, near, the count right, unusable, the gates' objections and how
    often they agree with the gold's."""
    out: dict = collections.defaultdict(collections.Counter)
    for r in rows:
        c = out[key(r)]
        c["n"] += 1
        for k in ("exact", "near", "count", "unusable", "any", "two", "gold_any", "gold_two"):
            c[k] += bool(r[k])
        c["any_agree"] += r["any"] == r["gold_any"]
        c["two_agree"] += r["two"] == r["gold_two"]
        c["missed"] += r["missed"]
        c["false"] += r["false"]
        c["gold_n"] += r["gold_n"]
    return dict(out)


def pct(k: int, n: int) -> str:
    return "–" if not n else f"{100 * k / n:.1f}"


# ── the asks and the read ────────────────────────────────────────────
def rows_path(label: str, which: str) -> str:
    return os.path.join(B10, f"absent_probe_{label}.{which}.jsonl")


def build_tuples(out: str) -> int:
    import chain_scaling as CS
    import miss_bands as MB
    import multi_rows as MR
    import probe_steps as ps
    import probe_xml7 as p7

    p7.FORMAT = "xml8"
    B, by, canon = MB.blocks()
    ts, by2, peaks, _ = CS.pool_and_tuples(CS.SEED, 100)
    samples = {(form, t, n): CS.mix_sample(ts[t][:n], by2, peaks, MR.CAP, form) for form, _ in MB.FORMS for t in range(len(ts)) for n in MR.NS}
    ref = {m: A.strongest(pk) for m, pk in canon.items()}
    elements = {m: ps.cx.record_elements(r) for m, r in by.items()}
    lower = {m.lower(): m for m in canon}
    asks = tuple_asks(B, MB.rows_on_file(WRONG_FROM), samples, ref, elements, p7.hit, lambda a, names, j, still: MB.who(a, names, j, still, p7.hit, p7.STOP), MB.lookup, lower)
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for a in asks:
            fh.write(json.dumps(a, ensure_ascii=False) + "\n")
    os.replace(out + ".tmp", out)
    c = collections.Counter((a["form"], a["content"], a["who"]) for a in asks)
    print(f"{len(asks)} asks -> {out}: {dict(sorted(c.items()))}", flush=True)
    return 0


def run(args) -> int:
    import probe_passk as pk
    import probe_xml7 as p7
    import registry

    asks = ER.read_jsonl(args.asks or SETS[args.set])
    if not asks:
        raise SystemExit(f"no asks at {args.asks or SETS[args.set]}")
    path = os.path.expanduser(args.path) if args.path else registry.resolve(registry.load(), args.model)
    greedy = pk.Sampler(path, args.device).greedy([p7.fim(r["doc"]) for r in asks], p7.MAX_NEW["absent"], args.batch)
    out = args.rows or rows_path(args.label, args.set)
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for r, g in zip(asks, greedy):
            a = parse(g, r["content"])
            fh.write(json.dumps({**{k: v for k, v in r.items() if k != "doc"}, "output": g, "answer": a, **judge(a, r), "model": args.label, "backend": "bf16"}, ensure_ascii=False) + "\n")
    os.replace(out + ".tmp", out)
    print(f"{len(asks)} absent asks ({args.set}) -> {out}", flush=True)
    return 0


# ── the report ───────────────────────────────────────────────────────
VARIANT = lambda r: ("the elements, " if r["content"] == "elements" else "the bands, ") + ("a wrong name" if r["who"] == "wrong" else "a right name")  # noqa: E731
VARIANTS = ["the bands, a wrong name", "the bands, a right name", "the elements, a wrong name", "the elements, a right name"]


def report(labels: list[str]) -> str:
    L = ["# The absent row: a name checked against the block (absent_probe.py, §31n)", "",
         "Greedy, bf16. The gold is the rule's own answer (corpus_absent.absent_bands: of the species' three strongest reference bands, those the block lacks within its grid's tolerance; the elements form, the species' elements the line lacks). EXACT: the answer is the gold. The row OBJECTS when it lists anything (`any`) or two and more (`two`). Rates in %.", ""]  # fmt: skip
    for which, title in (("corpus", "## Held-out samples of the corpus's own kind (two-phase, the recipe's instruments)"), ("tuples", "## The §31g tuples' whole blocks (reference positions, 14 to 56 bands)")):
        R = {lab: v for lab in labels for v in [ER.read_jsonl(rows_path(lab, which))] if v}
        if not R:
            continue
        L += [title, "", "| the ask | asks | " + " | ".join(f"{lab}: exact · near · the count right · unusable" for lab in R) + " |", "|---|---|" + "---|" * len(R)]
        T = {lab: table(v, VARIANT) for lab, v in R.items()}
        first = next(iter(R))
        for g in VARIANTS:
            if any(g in T[lab] for lab in R):
                L.append(f"| {g} | {T[first].get(g, {}).get('n', 0)} | " + " | ".join((lambda c: f"{pct(c['exact'], c['n'])} · {pct(c['near'], c['n'])} · {pct(c['count'], c['n'])} · {pct(c['unusable'], c['n'])}")(T[lab].get(g, collections.Counter())) for lab in R) + " |")
        L += ["", "The gates on the bands form — the row objects · the rule objects · they agree:", "", "| the name | the gate | asks | " + " | ".join(R) + " |", "|---|---|---|" + "---|" * len(R)]
        for who, name in (("wrong", "a wrong name"), ("right", "a right name")):
            for gate in ("any", "two"):
                cells, n = [], 0
                for lab in R:
                    v = [r for r in R[lab] if r["content"] == "bands" and r["who"] == who]
                    n = len(v)
                    cells.append(f"{pct(sum(r[gate] for r in v), n)} · {pct(sum(r['gold_' + gate] for r in v), n)} · {pct(sum(r[gate] == r['gold_' + gate] for r in v), n)}")
                L.append(f"| {name} | {gate} | {n} | " + " | ".join(cells) + " |")
        last = list(R)[-1]
        B = [r for r in R[last] if r["content"] == "bands"]
        if which == "corpus":
            L += ["", f"{last}, the bands form by the block's grid and by the bands the gold lists (exact):", "", "| group | asks | a wrong name | a right name |", "|---|---|---|---|"]
            groups = [(f"grid {g}", lambda r, g=g: r["grid"] == g) for g in (1, 5, 10)] + [(f"the gold lists {k}", lambda r, k=k: r["gold_n"] == k) for k in range(4)]
        else:
            L += ["", f"{last}, the bands form by the minerals in the block — the row objects (`any`), a wrong name · a right name; exact, a wrong name · a right name:", "", "| group | asks | objects | exact |", "|---|---|---|---|"]
            groups = [(f"{n} minerals", lambda r, n=n: r["n_minerals"] == n) for n in range(2, 8)] + [("with LIBS", lambda r: r["libs"]), ("Raman only", lambda r: not r["libs"])]
            for r in B:
                r["n_minerals"] = len(r["phases"])
        for name, keep in groups:
            v = [r for r in B if keep(r)]
            w, rt = [r for r in v if r["who"] == "wrong"], [r for r in v if r["who"] == "right"]
            if which == "corpus":
                L.append(f"| {name} | {len(v)} | {pct(sum(r['exact'] for r in w), len(w))} | {pct(sum(r['exact'] for r in rt), len(rt))} |")
            else:
                L.append(f"| {name} | {len(v)} | {pct(sum(r['any'] for r in w), len(w))} · {pct(sum(r['any'] for r in rt), len(rt))} | {pct(sum(r['exact'] for r in w), len(w))} · {pct(sum(r['exact'] for r in rt), len(rt))} |")
        L.append("")
    return "\n".join(L) + "\n"


# ── the chain with the check beside the slot ─────────────────────────
CHAIN_NS, BASE_LABEL = (2, 3, 5, 7), "p31g-s2a"


def chain_rows(path: str) -> dict:
    """{(form, the sample's names): the chain's row} of a chain_scaling file, 8 bands a mineral past two minerals."""
    return {(r["form"], tuple(r["names"])): r for r in ER.read_jsonl(path) if r.get("kind") == "chain" and (r["cap"] == "8 a phase" or r["n"] <= 2)}


def census(rows: list[dict], hit) -> collections.Counter:
    """What the check did over a chain file's rows: every name it read, whether the name is a mineral of the sample
    and whether it objected; what replaced an objected name; the objected names that stood."""
    c: collections.Counter = collections.Counter()
    for r in rows:
        own = lambda a: any(hit(a, m) for m in r["names"])  # noqa: E731
        firsts = {}
        for ch in r.get("checks", []):
            firsts.setdefault(ch["k"], ch)  # a step's first check is the slot's own name; the rest are sampled names
        for ch in firsts.values():
            c["read: a right name" if own(ch["name"]) else "read: a wrong name"] += 1
            c[("objected: a right name" if own(ch["name"]) else "objected: a wrong name")] += bool(ch["objects"])
        for x in r.get("replaced", []):
            c[f"replaced: {'right' if own(x['from']) else 'wrong'} -> {'right' if own(x['to']) else 'wrong'}"] += 1
        for x in r.get("kept_objected", []):
            c["stood, objected: a right name" if own(x["name"]) else "stood, objected: a wrong name"] += 1
    return c


def chain_report(label: str, gates=A.GATES) -> str:
    import probe_xml7 as p7

    L = [f"# The chain with the check beside the slot ({label}; absent_probe.py --chain, §31n)", "",
         "The §31f tuples, 8 bands a mineral: the fresh chain as run, and with every name read against the whole block by the absent row (probe_xml7.CHECK) — a name the report objects to gives way to the first of up to seven sampled names it does not. Paired by sample; the 95 % interval in brackets. Minerals named in %.", ""]  # fmt: skip
    f3 = lambda v: "–" if not v else f"{100 * v[0]:.1f} → {100 * v[1]:.1f}, {100 * v[2]:+.1f} ({100 * v[3]:+.1f} … {100 * v[4]:+.1f})"  # noqa: E731
    for form, fname in (("libs", "with LIBS"), ("raman", "Raman only")):
        run_ = chain_rows(os.path.join(B10, f"chain_scaling_{label}.{form}.jsonl"))
        base = chain_rows(os.path.join(B10, f"chain_scaling_{BASE_LABEL}.{form}.jsonl"))
        if not run_:
            continue
        L += [f"## {fname}", "", "| minerals | the wiring | chains | minerals named, as run → with the check | names not in the sample, a chain: as run → with the check | against r61 as run: minerals named |", "|---|---|---|---|---|---|"]
        for gate in gates:
            chk = chain_rows(os.path.join(B10, f"absent_chain_{gate}_{label}.{form}.jsonl"))
            if not chk:
                continue
            for n in CHAIN_NS:
                a, b, c0 = ({k: r for k, r in d.items() if len(k[1]) == n} for d in (run_, chk, base))
                v, e, vb = ER.versus(a, b, lambda r: r["share"]), ER.versus(a, b, lambda r: float(r["extra"])), ER.versus(c0, b, lambda r: r["share"])
                ex = "–" if not e else f"{e[0]:.2f} → {e[1]:.2f}"
                L.append(f"| {n} | the gate `{gate}` | {v[5] if v else 0} | {f3(v)} | {ex} | {f3(vb)} |")
        for n in CHAIN_NS:
            a, c0 = ({k: r for k, r in d.items() if len(k[1]) == n} for d in (run_, base))
            vb = ER.versus(c0, a, lambda r: r["share"])
            L.append(f"| {n} | as run | {vb[5] if vb else 0} | | | {f3(vb)} |")
        for gate in gates:
            chk = chain_rows(os.path.join(B10, f"absent_chain_{gate}_{label}.{form}.jsonl"))
            if chk:
                c = census(list(chk.values()), p7.hit)
                rr, rw = c["read: a right name"], c["read: a wrong name"]
                L += ["", f"The check, gate `{gate}`: the slot's own names read {rr + rw} ({rr} minerals of the sample, {rw} not); objected to {pct(c['objected: a right name'], rr)} % of the right and {pct(c['objected: a wrong name'], rw)} % of the wrong. "
                      + "Replaced: " + ", ".join(f"{k[10:]} {v}" for k, v in sorted(c.items()) if k.startswith("replaced")) + f"; objected and stood: {c['stood, objected: a right name']} right, {c['stood, objected: a wrong name']} wrong."]  # fmt: skip
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build-tuples", action="store_true", help="write the tuples set's asks (no card)")
    ap.add_argument("--run", action="store_true", help="ask one model a set (bf16, greedy)")
    ap.add_argument("--set", choices=sorted(SETS), default="corpus")
    ap.add_argument("--asks", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--path", default="", help="--run: a model folder in place of a registry name")
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rows", default="")
    ap.add_argument("--labels", default="", help="the reads in the report, in order, comma-separated")
    ap.add_argument("--out", default="")
    ap.add_argument("--chain", default="", help="the chain report for this label: chain_scaling's rows as run against absent_chain_<gate>_<label>.<form>.jsonl")
    args = ap.parse_args()
    if args.chain:
        text = chain_report(args.chain)
        if args.out:
            with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(args.out + ".tmp", args.out)
        print(text)
        return 0
    if args.build_tuples:
        return build_tuples(args.asks or SETS["tuples"])
    if args.run:
        return run(args)
    text = report([x for x in args.labels.split(",") if x])
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
