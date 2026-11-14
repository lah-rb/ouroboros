#!/usr/bin/env python3
"""Where the elements line of the chain's second ask comes from, and what it is worth (PROCEDURE §31e; the operator,
2026-11-14: "Are the elements dropping between id requests able to come from the model?").

The fresh assign chain asks its second name on the remainder beside an elements line. Nothing in that line is looked
up: it is the model's own read of the LIBS block less the elements the model itself recalls for its first name (the
species -> elements fact row); code does the set difference. The corpus's remainder name rows show the line the
references give (the gold set less the first mineral's record elements). Two reads on a model's chain files:

  on file   (no model run) the line each chain showed against the references': right, the leader's elements left in
            (the recall missed them), the follower's dropped (the recall claimed them), both; the second name on a
            clean remainder by it; the same pairs in the Raman-only form, which has no line
  the arms  (inference) the second name re-asked on every clean LIBS remainder -- the first name right, its assignment
            left exactly the follower's own bands -- under four lines, the block the same:
              model      the chain's own line                        reference  the references' line
              read       the model's whole read (nothing dropped)    none       no line
            The re-ask is the name alone (the chain also drops a name its own assignment does not bear out); the
            report states how often it repeats the file's answer.

  E1  THE MODEL'S LINE SERVES if `reference` is less than 2 points over `model` (a lookup would add little)
  E2  THE DROP PAYS if `model` is 5 points or more over `read`
  E3  the line's worth, reported: `model` less `none`

  ./.venv/bin/python el_drop.py --run --model p31f-c7-xml10-r60-s2a --label p31f-s2a --device 0 --port 8171
  ./.venv/bin/python el_drop.py --label p31f-s2a --out bench/xml10/report_el_drop_p31f.md
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import statistics as st

import chain_lag as cl

HERE = os.path.dirname(os.path.abspath(__file__))
B10 = os.path.join(HERE, "bench", "xml10")
PROBES = (("dose", "dose_probe_pairs.json", "dose_chain_{}.jsonl"), ("staged", "staged_probe_pairs.json", "staged_chain_{}.jsonl"))
ARMS = ("model", "reference", "read", "none")
KINDS = ("right", "the leader's elements left in", "the follower's elements dropped", "both")
CLEAN = "exactly the other phase's"
RIGHT = "the second name right"
SERVE, PAY = 0.02, 0.05
F = frozenset


def kind(line: frozenset, ref: frozenset) -> str:
    """The line the chain showed against the references'."""
    return KINDS[0] if line == ref else KINDS[1] if line > ref else KINDS[2] if line < ref else KINDS[3]


def lines(r: dict, gold_read: str, lead: frozenset) -> dict:
    """A LIBS chain whose first name is right: the model's read, its recall of the first name's elements, the line the
    chain showed at the second ask and the references' line."""
    read = F((r.get("read") or "").split())
    recall = F(((r.get("name_elements") or {}).get(r["model_names"][0]) or "").split())
    gold = F(gold_read.split())
    return {"gold_read": gold, "read": read, "recall": recall, "lead": lead, "line": read - recall, "ref": gold - lead, "kind": kind(read - recall, gold - lead)}


def arm_lines(d: dict) -> dict:
    """The elements line of each arm, as the prompt takes it: the sorted list, or None for no line (an empty set)."""
    j = lambda e: " ".join(sorted(e)) or None  # noqa: E731
    return {"model": j(d["line"]), "reference": j(d["ref"]), "read": j(d["read"]), "none": None}


def answer_class(answer: str, gold: list[str], stop: str) -> str:
    a = cl.norm(answer)
    return "none" if not a else "the stop" if answer == stop else "right" if a == cl.norm(gold[1]) else "the leader again" if a == cl.norm(gold[0]) else "another mineral"


def serves(diff: tuple) -> str:
    """E1's registered rule on reference - model."""
    return "no read" if diff[0] is None else "THE MODEL'S LINE SERVES" if diff[0] < SERVE - 1e-9 else "A LOOKUP WOULD ADD TWO POINTS OR MORE"


def drop_pays(diff: tuple) -> str:
    """E2's registered rule on model - read."""
    return "no read" if diff[0] is None else "THE DROP PAYS" if diff[0] >= PAY - 1e-9 else "THE DROP DOES NOT PAY FIVE POINTS"


def rate(rows: list[dict], key: str = "right") -> float | None:
    return st.fmean(float(bool(r[key])) for r in rows) if rows else None


def paired(a: list[dict], b: list[dict], n: int = 2000, seed: int = 0) -> tuple[float | None, float | None, float | None, int]:
    """(mean of right(a) - right(b) over the remainders in both, 2.5 %, 97.5 %, remainders); the interval resamples
    followers, a mineral's remainders moving together."""
    key = lambda r: (r["probe"], r["i"])  # noqa: E731
    other = {key(r): r for r in b}
    by: dict = collections.defaultdict(list)
    for r in a:
        if key(r) in other:
            by[r["gold"][1]].append(float(bool(r["right"])) - float(bool(other[key(r)]["right"])))
    d = [x for v in by.values() for x in v]
    if len(by) < 2:
        return (st.fmean(d) if d else None, None, None, len(d))
    rng, groups = random.Random(seed), [by[k] for k in sorted(by)]
    bs = sorted(st.fmean([x for g in rng.choices(groups, k=len(groups)) for x in g]) for _ in range(n))
    return st.fmean(d), bs[int(0.025 * n)], bs[int(0.975 * n) - 1], len(d)


def pct(x, signed: bool = False) -> str:
    return "–" if x is None else f"{100 * x:+.1f}" if signed else f"{100 * x:.1f}"


def diff_cell(d: tuple) -> str:
    est, lo, hi, n = d
    return "–" if est is None else f"{pct(est, True)} ({pct(lo, True)} … {pct(hi, True)})" if lo is not None else pct(est, True)


# ── the chains on file ───────────────────────────────────────────────
def load(probe: str, pairs_file: str, chain_path: str) -> list[dict]:
    """Every two-phase chain of a probe file with its class (chain_lag) and, where it has LIBS and the first name is
    right, its lines; a clean one carries the remainder block."""
    import corpus_xml as cx
    import corpus_xml4 as x4
    import probe_steps as ps
    import probe_xml7 as p7

    _, every, _, _ = p7.load_refs(ps.pl.RECORDS)
    out = []
    for i, (r, positions, owners, s) in enumerate(cl.rows_with_blocks(pairs_file, chain_path)):
        if r["gold_n"] != 2:
            continue
        c = cl.classify(r, positions, owners, [n for n, _ in s.phases].index(r["gold"][0]))
        d = {"probe": probe, "i": i, "row": r, "c": c, "libs": bool(s.libs), "pair": (r["gold"][0], r["gold"][1], r.get("share")),
             "clean": c["first"] and c.get("left") == CLEAN, "file_right": c["end"] == RIGHT}  # fmt: skip
        if s.libs and c["first"]:
            d |= lines(r, x4.elements_of(s), F(cx.record_elements(every[r["gold"][0]]).split()))
        if d["clean"]:
            taken = set(r["groups"][0])
            d["rem"] = p7.remainder_sample(s, [b for b, _, _ in s.bands if b not in taken])
        out.append(d)
    return out


def load_all(label: str) -> list[dict]:
    return [d for probe, pairs, chain in PROBES for d in load(probe, os.path.join(B10, pairs), os.path.join(B10, chain.format(label)))]


# ── the arms (inference) ─────────────────────────────────────────────
def run(args) -> int:
    import probe_xml7 as p7
    import quantize_q8 as q8
    import registry

    data = [d for d in load_all(args.label) if d["clean"] and d["libs"]]
    asks = [(d, arm, line, p7.slot_prompt8(d["rem"], [], line)) for d in data for arm, line in arm_lines(d).items()]
    prompts = sorted({p for _, _, _, p in asks})  # an arm whose line equals another's is the same prompt: asked once
    backend = p7.Server(str(q8.gguf_path(registry.resolve(registry.load(), args.model))), args.device, args.port, log=args.server_log)
    gen = p7.make_gen(backend)
    try:
        got = dict(zip(prompts, gen(prompts, "slot")))
    finally:
        failed = backend.failed
        backend.close()
    out = args.rows or os.path.join(B10, f"el_drop_{args.label}.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as fh:
        for d, arm, line, prompt in asks:
            r, a = d["row"], p7.parse_slot(got[prompt])
            fh.write(json.dumps({"probe": d["probe"], "i": d["i"], "gold": r["gold"], "share": r.get("share"), "group": r.get("group"), "arm": arm, "line": line,
                                 "kind": d["kind"], "n_ref": len(d["ref"]), "n_left": d["c"]["n_left"], "answer": a, "class": answer_class(a, r["gold"], p7.STOP),
                                 "right": cl.norm(a) == cl.norm(r["gold"][1]), "file_right": d["file_right"],
                                 "file_answer": (r["model_names"][1] if len(r["model_names"]) > 1 else p7.STOP if r.get("model_stop") else None),
                                 "model": args.label, "backend": "q8"}, ensure_ascii=False) + "\n")  # fmt: skip
    os.replace(out + ".tmp", out)
    print(f"{len(data)} clean LIBS remainders, {len(asks)} asks as {len(prompts)} prompts ({failed} failed) -> {out}", flush=True)
    return 1 if failed else 0


# ── the report ───────────────────────────────────────────────────────
def on_file(data: list[dict]) -> list[str]:
    L = ["## On file: the line the chain showed", "",
         "Two-phase chains with LIBS. The line is the model's read less the elements the model recalls for its first name; the references' line is the gold set less the first mineral's record elements.", "",
         "| probe | chains | the read exact (first name right) | first name right | its elements recalled exactly | the line right | " + " | ".join(KINDS[1:]) + " |", "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    probes = [p for p, _, _ in PROBES if any(d["probe"] == p for d in data)]
    for p in probes:
        lib = [d for d in data if d["probe"] == p and d["libs"]]
        first = [d for d in lib if d["c"]["first"]]
        L.append(f"| {p} | {len(lib)} | {pct(st.fmean(d['read'] == d['gold_read'] for d in first) if first else None)} | {pct(rate([d['c'] for d in lib], 'first'))} | "
                 f"{pct(st.fmean(d['recall'] == d['lead'] for d in first) if first else None)} | " + " | ".join(pct(st.fmean(d["kind"] == k for d in first) if first else None) for k in KINDS) + " |")  # fmt: skip
    L += ["", "The second name on a clean remainder (the chain's own, a name its assignment does not bear out dropped), by the line shown:", "",
          "| probe | " + " | ".join(f"{k}: n | right" for k in KINDS) + " |", "|---|" + "---|---|" * len(KINDS)]
    for p in probes:
        cln = [d for d in data if d["probe"] == p and d["libs"] and d["clean"]]
        L.append(f"| {p} | " + " | ".join(f"{len(v)} | {pct(rate(v, 'file_right'))}" for k in KINDS for v in [[d for d in cln if d["kind"] == k]]) + " |")
    L += ["", "The same where the line is right, by how many elements it holds (none: no line is shown, the plain form):", "",
          "| probe | " + " | ".join(f"{k}{'+' if k == 4 else ''}: n | right" for k in range(5)) + " |", "|---|" + "---|---|" * 5]
    for p in probes:
        cln = [d for d in data if d["probe"] == p and d["libs"] and d["clean"] and d["kind"] == KINDS[0]]
        L.append(f"| {p} | " + " | ".join(f"{len(v)} | {pct(rate(v, 'file_right'))}" for k in range(5) for v in [[d for d in cln if (len(d["ref"]) == k if k < 4 else len(d["ref"]) >= 4)]]) + " |")
    L += ["", "The same pairs in both forms, clean in both (the Raman-only form has no line at either ask):", "",
          "| probe | pairs | Raman-only | with LIBS | difference |", "|---|---|---|---|---|"]
    for p in probes:
        idx: dict = collections.defaultdict(dict)
        for d in data:
            if d["probe"] == p and d["clean"]:
                idx[d["pair"]]["libs" if d["libs"] else "raman"] = d
        both = [v for v in idx.values() if len(v) == 2]
        a, b = rate([v["raman"] for v in both], "file_right"), rate([v["libs"] for v in both], "file_right")
        L.append(f"| {p} | {len(both)} | {pct(a)} | {pct(b)} | {pct(b - a, True) if both else '–'} |")
    return L + [""]


def arms_section(rows: list[dict]) -> list[str]:
    by = lambda sel: {a: [r for r in rows if r["arm"] == a and sel(r)] for a in ARMS}  # noqa: E731
    probes = [p for p, _, _ in PROBES if any(r["probe"] == p for r in rows)]
    L = ["## The arms: the second name re-asked on the same clean remainders", "",
         "| remainders | n | " + " | ".join(ARMS) + " | reference − model (E1) | model − read (E2) | model − none (E3) |", "|---|---|---|---|---|---|---|---|---|"]
    for name, sel in [(p, lambda r, p=p: r["probe"] == p) for p in probes] + [("both probes", lambda r: True)]:
        A = by(sel)
        L.append(f"| {name} | {len(A['model'])} | " + " | ".join(pct(rate(A[a])) for a in ARMS) + f" | {diff_cell(paired(A['reference'], A['model']))} | "
                 f"{diff_cell(paired(A['model'], A['read']))} | {diff_cell(paired(A['model'], A['none']))} |")
    A = by(lambda r: True)
    e1, e2 = paired(A["reference"], A["model"]), paired(A["model"], A["read"])
    L += ["", f"**E1: {serves(e1)}** (reference − model {diff_cell(e1)}). **E2: {drop_pays(e2)}** (model − read {diff_cell(e2)}). Intervals resample followers.", ""]
    m = A["model"]
    known = [r for r in m if r["file_answer"] is not None]
    L += [f"The re-ask against the file: the `model` arm repeats the chain's recorded answer on {pct(st.fmean(cl.norm(r['answer']) == cl.norm(r['file_answer']) for r in known) if known else None)} % "
          f"of the {len(known)} remainders whose answer the file keeps; the chain's own rate (gated) on these remainders is {pct(rate(m, 'file_right'))}.", "",
          "By the line the chain showed:", "", "| the model's line | n | " + " | ".join(ARMS) + " | reference − model |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for k in KINDS:
        K = by(lambda r, k=k: r["kind"] == k)
        L.append(f"| {k} | {len(K['model'])} | " + " | ".join(pct(rate(K[a])) for a in ARMS) + f" | {diff_cell(paired(K['reference'], K['model'], n=500))} |")
    L += ["", "By the elements in the references' line:", "", "| elements | n | " + " | ".join(ARMS) + " |", "|---|---|---|---|---|---|"]
    for k in range(5):
        K = by(lambda r, k=k: r["n_ref"] == k if k < 4 else r["n_ref"] >= 4)
        L.append(f"| {k}{' or more' if k == 4 else ''} | {len(K['model'])} | " + " | ".join(pct(rate(K[a])) for a in ARMS) + " |")
    L += ["", "By the bands left:", "", "| bands | n | " + " | ".join(ARMS) + " |", "|---|---|---|---|---|---|"]
    for lo, hi in cl.SIZES:
        K = by(lambda r, lo=lo, hi=hi: lo <= r["n_left"] <= hi)
        L.append(f"| {lo if lo == hi else f'{lo} – {hi}' if hi < 99 else f'{lo} or more'} | {len(K['model'])} | " + " | ".join(pct(rate(K[a])) for a in ARMS) + " |")
    classes = ("right", "the leader again", "another mineral", "the stop", "none")
    L += ["", "What was answered, share of the arm's asks:", "", "| arm | " + " | ".join(classes) + " |", "|---|" + "---|" * len(classes)]
    for a in ARMS:
        c = collections.Counter(r["class"] for r in A[a])
        L.append(f"| {a} | " + " | ".join(pct(c[k] / len(A[a]) if A[a] else None) for k in classes) + " |")
    return L + [""]


def report(label: str, rows: list[dict] | None, data: list[dict]) -> str:
    L = [f"# The elements line of the chain's second ask: {label} (§31e)", "",
         "The fresh assign chain's second name is asked on the remainder beside the read's elements the first name does not explain. The read is the model's, "
         "the first name's elements are the model's recall (the species → elements fact row), code subtracts. Rates in %.", ""]  # fmt: skip
    L += on_file(data)
    if rows:
        L += arms_section(rows)
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="store_true", help="ask the arms (inference); without it, the report from the files")
    ap.add_argument("--model", help="a registry name (--run)")
    ap.add_argument("--label", default="p31f-s2a")
    ap.add_argument("--device", default="0")
    ap.add_argument("--port", type=int, default=8171)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--rows", default="", help="the arms' rows (default bench/xml10/el_drop_<label>.jsonl)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.run:
        return run(args)
    path = args.rows or os.path.join(B10, f"el_drop_{args.label}.jsonl")
    rows = [json.loads(line) for line in open(path)] if os.path.exists(path) else None
    text = report(args.label, rows, load_all(args.label))
    if args.out:
        with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(args.out + ".tmp", args.out)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
