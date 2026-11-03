#!/usr/bin/env python3
"""The xml6 probe (PROCEDURE §28c; rock venv): the driver and its step readouts for a model trained on the phases-then-labels
format (corpus_xml6): count -> slots (the species of phase 1, then 2 given 1, ...) -> labels (every band's phase id, each
on its own) -> the groups fall out in code; the LIBS read first when the sample has lines (xml4 §27).

STEP readouts on GOLD inputs (teacher-forced): the count; slot 1 on the whole block and slot 2 given slot 1 (the lookup on
a MIXED block -- the hop no earlier format trained); every band's label given the gold slots (the one-hop the format
isolates; the all-1 baseline is the share of class 1); the clean key (the T group's k6 block, a slot with num="1"); the
recall (name -> bands). The e2e rows carry the names' score (probe_xml2.score_names), the labels' per-band accuracy with
the canonical ids and after the best matching of ids, and whether the whole partition is right. --ladder runs the driver
with nothing / the count / the count and the slots given (probe_steps' ladder, for this format).

Sets, seeds, scale and the floor are probe_steps.build's, so the readout pairs with the xml4 / xml5 models' on the same
samples. Prompts are corpus_xml6's own builders, byte-identical to training.

  ./.venv/bin/python probe_slots.py --model ~/models/rock-olmo/p28c-c7-xml6-r47-s2a/final --label p28c-s2a --device cuda:0 \\
      --sets single,impsingle,mixture,sortmix --floor --out bench/xml6/slots_p28c-s2a_a.jsonl
  ./.venv/bin/python probe_slots.py --report bench/xml6/slots_p28c-s2a_a.jsonl bench/xml6/slots_p28c-s2a_b.jsonl
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import re
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml6 as x6  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_steps as ps  # noqa: E402
import probe_xml2 as px  # noqa: E402

#: generation caps, each above the longest gold answer (2026-11-03 audit: the corpus's recall completions run to 181 tokens,
#: so recall's 160 could cut a long-listed species; the T-group probe's lists top out at 157 tokens and no verdict changed)
MAX_NEW = {"count": 4, "slot": 24, "label": 2, "recall": 256, "read": 40}
GIVEN_RUNGS = ("", "count", "count,slots")
ELEMENTS = True  # the read step and the <elements> line, as §27 and corpus_xml6 emit


# ── parsing and prompts (pure; tested) ───────────────────────────────
def parse_label(gen: str, n: int) -> int | None:
    m = re.search(r"\d", gen)
    return min(int(m.group(0)), n) if m else None


def fim(text: str) -> str:
    return x4.prompt(x6.split(text))


def count_prompt(s: x2.Sample, ctx: str) -> str:
    return fim(x6.doc(x6.MARK, ctx, "", x6.block(s)))


def slot_prompt(s: x2.Sample, ctx: str, n: int, names_before: list[str]) -> str:
    """Phase len(names_before)+1's slot: the earlier phases named, this one the blank, the later ones absent."""
    i = len(names_before)
    return fim(x6.doc(n, ctx, x6.phases_text(names_before + ["?"], i), x6.block(s) if s.bands else ""))


def label_prompt(s: x2.Sample, ctx: str, n: int, names: list[str], band: int) -> str:
    return fim(x6.doc(n, ctx, x6.phases_text(names), x6.block(s, {}, blank=band)))


def recall_prompt(name: str, grid: int) -> str:
    return fim(x6.doc(1, "", x6.phases_text([name]), f'<raman resolution_cm1="{grid}">{x6.MARK}</raman>'))


def gold_labels(s: x2.Sample) -> dict[int, int]:
    return x6.labels(x6.canonical(s))


def gold_names(s: x2.Sample) -> list[str]:
    return [n for n, _ in x6.canonical(s).phases]


def label_scores(pred: dict[int, int | None], gold: dict[int, int], n: int) -> dict:
    """Per-band accuracy with the canonical ids, after the best permutation of ids 1..n (0 stays 0), and whether the
    whole partition is right; a band with no parsed label is wrong."""
    bands = sorted(gold)
    exact = sum(pred.get(b) == gold[b] for b in bands) / len(bands)
    best = 0
    for perm in itertools.permutations(range(1, n + 1)):
        m = {0: 0, **{i + 1: perm[i] for i in range(n)}}
        best = max(best, sum(pred.get(b) is not None and m.get(pred[b], -1) == gold[b] for b in bands))
    return {"label_exact": round(exact, 3), "label_matched": round(best / len(bands), 3), "partition_right": exact == 1.0,
            "unparsed": sum(pred.get(b) is None for b in bands)}  # fmt: skip


# ── the driver ───────────────────────────────────────────────────────
def drive(gen, items: list[dict], trace: list | None = None, given: frozenset = frozenset()) -> list[dict]:
    """End to end: `gen(prompts, step) -> texts`. Each item: {"sample": x2.Sample}. Returns per item the count, the
    names (the slots), the labels (band -> id), the groups (id -> bands) and the remainder (the 0s). `given`: "count"
    (the gold's number of phases) and "slots" (the gold names, canonical order) in place of the model's."""
    res = [{"count": None, "names": [], "labels": {}, "groups": [], "remainder": [], "elements": None} for _ in items]
    note = (lambda **kw: trace.append(kw)) if trace is not None else (lambda **kw: None)  # noqa: E731
    ctx = [x6.ctx_text(it["sample"], False) for it in items]  # the raw LIBS block until the read replaces it
    if ELEMENTS:
        withl = [i for i, it in enumerate(items) if it["sample"].libs]
        reads = [x4.prompt(x4.read_parts(x4.libs_text(items[i]["sample"]))) for i in withl]
        for i, p, g in zip(withl, reads, gen(reads, "read")):
            res[i]["elements"] = ps.parse_elements(g)
            ctx[i] = x4.elements_line(res[i]["elements"])
            note(i=i, step="read", prompt=p, output=g, parsed=res[i]["elements"])
    # the count (a LIBS-only sample has one phase by construction)
    raman = [i for i, it in enumerate(items) if it["sample"].bands]
    if "count" in given:
        for i in raman:
            res[i]["count"] = min(len(items[i]["sample"].phases), x4.COUNT_MAX)
            note(i=i, step="count", prompt=None, output=None, parsed=res[i]["count"], given=True)
    else:
        cp = [count_prompt(items[i]["sample"], ctx[i]) for i in raman]
        for i, p, g in zip(raman, cp, gen(cp, "count")):
            res[i]["count"] = ps.parse_count(g)
            note(i=i, step="count", prompt=p, output=g, parsed=res[i]["count"])
    for i, it in enumerate(items):
        if not it["sample"].bands:
            res[i]["count"] = 1
    # the slots, phase by phase, each given the names before it
    if "slots" in given:
        for i, it in enumerate(items):
            res[i]["names"] = gold_names(it["sample"])[: res[i]["count"]]
            for k, nm in enumerate(res[i]["names"]):
                note(i=i, step="slot", k=k, prompt=None, output=None, parsed=nm, given=True)
    else:
        for k in range(x4.COUNT_MAX):
            live = [i for i in range(len(items)) if res[i]["count"] > k]
            if not live:
                break
            sp = [slot_prompt(items[i]["sample"], ctx[i], res[i]["count"], res[i]["names"]) for i in live]
            for i, p, g in zip(live, sp, gen(sp, "slot")):
                res[i]["names"].append(ps.parse_name(g))
                note(i=i, step="slot", k=k, prompt=p, output=g, parsed=res[i]["names"][-1])
    # the labels: every band of every sample, each on its own
    jobs = [(i, b) for i in raman for b, _, _ in sorted(items[i]["sample"].bands, key=lambda x: x[0])]
    lp = [label_prompt(items[i]["sample"], ctx[i], res[i]["count"], res[i]["names"], b) for i, b in jobs]
    for (i, b), p, g in zip(jobs, lp, gen(lp, "label")):
        res[i]["labels"][b] = parse_label(g, res[i]["count"])
        note(i=i, step="label", band=b, prompt=p, output=g, parsed=res[i]["labels"][b])
    for i in raman:
        lab = res[i]["labels"]
        res[i]["groups"] = [sorted(b for b, v in lab.items() if v == k) for k in range(1, res[i]["count"] + 1)]
        res[i]["remainder"] = sorted(b for b, v in lab.items() if not v)
    return res


# ── run ──────────────────────────────────────────────────────────────
def run(args) -> int:
    model = ps.Model(args.model, args.device)
    gen = lambda prompts, step: model.generate(prompts, MAX_NEW[step], batch=args.batch) if prompts else []  # noqa: E731
    items = ps.build(set(args.sets.split(",")), args.records, args.realmix, seed=args.seed, scale=args.scale, floor=args.floor, libs_all=args.libs_all)
    if args.subs:
        items = [it for it in items if it["sub"] in args.subs.split(",")]
    if args.limit:
        items = items[: args.limit]
    print(f"{len(items)} items: {dict(collections.Counter(i['cond'] for i in items))}", flush=True)
    t0, rows = time.time(), []
    meta = lambda it: {k: v for k, v in it.items() if k not in ("sample", "no_owners", "paper_bands", "floor")}  # noqa: E731
    e2e = [it for it in items if it["cond"] != "lookup"]
    rungs = GIVEN_RUNGS if args.ladder else ("",)
    for rung in rungs:
        given = frozenset(x for x in rung.split(",") if x)
        for it, r in zip(e2e, drive(gen, e2e, given=given)):
            s = it["sample"]
            sc = px.score_names(r["names"], it["gold"])
            own = None if it.get("no_owners") or not s.bands else [len(t) for _, _, t in x4.steps(s)[1]]
            ls = label_scores(r["labels"], gold_labels(s), len(s.phases)) if s.bands and not it.get("no_owners") else {}
            rows.append({**meta(it), "model": args.label, "step": "ladder" if args.ladder else "e2e", "given": rung, "gold_n": len(s.phases),
                         "count": r["count"], "names": r["names"], "groups": r["groups"], "remainder": r["remainder"], "elements": r["elements"],
                         **sc, "any_found": any(sc["found"]), **ls, "seed": args.seed, "own_bands": own, "floor": bool(args.floor)})  # fmt: skip
        print(f"[{time.time() - t0:.0f}s] end to end, {rung or 'nothing'} given: {len(e2e)} items", flush=True)
    if args.ladder:
        return finish(args, rows, t0)
    # the steps on gold inputs
    ctx = lambda s: (x4.elements_line(x4.elements_of(s)) if (ELEMENTS and s.libs) else x4.libs_text(s))  # noqa: E731
    if ELEMENTS:
        rd = [it for it in items if it["cond"] != "lookup" and it["sample"].libs]
        for it, g in zip(rd, gen([x4.prompt(x4.read_parts(x4.libs_text(it["sample"]))) for it in rd], "read")):
            rows.append({**meta(it), "model": args.label, "step": "read", "gold_elements": x4.elements_of(it["sample"]),
                         "elements": ps.parse_elements(g), "ok": ps.parse_elements(g) == x4.elements_of(it["sample"])})  # fmt: skip
    gold_items = [it for it in items if it["cond"] not in ("lookup", "realmix") and it["sample"].bands]
    for it, g in zip(gold_items, gen([count_prompt(it["sample"], ctx(it["sample"])) for it in gold_items], "count")):
        rows.append({**meta(it), "model": args.label, "step": "count", "gold_n": len(it["sample"].phases), "count": ps.parse_count(g)})
    # the slots on gold inputs: every phase, the earlier ones given; LIBS-only samples too
    sjobs = [(it, k) for it in items if it["cond"] not in ("lookup", "realmix") for k in range(len(it["sample"].phases))]
    sp = [slot_prompt(it["sample"], ctx(it["sample"]), len(it["sample"].phases), gold_names(it["sample"])[:k]) for it, k in sjobs]
    for (it, k), g in zip(sjobs, gen(sp, "slot")):
        gold = gold_names(it["sample"])[k]
        rows.append({**meta(it), "model": args.label, "step": "slot", "phase_index": k, "n": len(it["sample"].phases), "gold_name": gold,
                     "answer": ps.parse_name(g), "ok": px.score_names([ps.parse_name(g)], [gold])["first_ok"]})  # fmt: skip
    # the labels on gold slots
    ljobs = [(it, b) for it in gold_items if not it.get("no_owners") for b, _, _ in sorted(it["sample"].bands, key=lambda x: x[0])]
    lp = [label_prompt(it["sample"], ctx(it["sample"]), len(it["sample"].phases), gold_names(it["sample"]), b) for it, b in ljobs]
    for (it, b), g in zip(ljobs, gen(lp, "label")):
        gl = gold_labels(it["sample"])
        n = len(it["sample"].phases)
        rows.append({**meta(it), "model": args.label, "step": "label", "band": b, "n": n, "gold_label": gl[b], "label": parse_label(g, n),
                     "ok": parse_label(g, n) == gl[b], "own_bands": [len(t) for _, _, t in x4.steps(it["sample"])[1]]})  # fmt: skip
    # the clean key (a slot with num="1" on the T group's k6 block) and the recall
    lk = [it for it in items if it["cond"] == "lookup"]
    if lk:
        cp = [slot_prompt(it["sample"], "", 1, []) for it in lk]
        rp = [recall_prompt(it["gold"][0], it["sample"].grid) for it in lk]
        for it, g, rc in zip(lk, gen(cp, "slot"), gen(rp, "recall")):
            written = [int(b.replace(" ", "")) for b in ps._BAND.findall(rc.split("</raman>", 1)[0])]
            near = lambda b, c: any(abs(b - x) <= 2 for x in c)  # noqa: E731
            ok = bool(written) and all(near(t, written) for t in it["canon"][:4]) and statistics.fmean(near(b, it["canon"]) for b in written) >= 0.75
            rows.append({**meta(it), "model": args.label, "step": "lookup_clean", "answer": ps.parse_name(g), "ok": px.score_names([ps.parse_name(g)], it["gold"])["first_ok"]})
            rows.append({**meta(it), "model": args.label, "step": "recall", "written": written, "ok": ok})
    return finish(args, rows, t0)


def finish(args, rows: list[dict], t0: float) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=list) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}")
    print(report([args.out]))
    return 0


# ── report ───────────────────────────────────────────────────────────
def _m(xs) -> float:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float("nan")


def _key(r: dict) -> tuple:
    return (r["cond"], r["sub"], ps._minor(r) if r["cond"] in ("mixture", "sortmix") else "")


def _label(k: tuple) -> str:
    return f"{k[0]} · {k[1]}{' · minor ' + k[2] if k[2] else ''}"


def report(paths: list[str]) -> str:
    rows = [json.loads(x) for p in paths for x in open(p)]
    L = ["### the xml6 probe: the driver end to end (count -> slots -> labels), and each step on gold inputs", ""]
    for m in dict.fromkeys(r["model"] for r in rows):
        R = [r for r in rows if r["model"] == m]
        L += [f"#### {m}", ""]
        for step, title in (("e2e", "End to end (the driver)."), ("ladder", "The ladder: nothing / the count / the count and the slots given.")):
            E = [r for r in R if r["step"] == step]
            if not E:
                continue
            L += [f"**{title}**", "", "| set | given | n | first phase right | every gold phase named | any | exact set | labels exact | labels matched | partition right |",
                  "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            by = collections.defaultdict(list)
            for r in E:
                by[_key(r)].append(r)
            for k in sorted(by, key=lambda k: (ps.SETS.index(k[0]) if k[0] in ps.SETS else 9, k[1], k[2])):
                for rung in (GIVEN_RUNGS if step == "ladder" else ("",)):
                    rs = [r for r in by[k] if r["given"] == rung]
                    if rs:
                        lab = [r for r in rs if "label_exact" in r]
                        L.append(f"| {_label(k)} | {rung.replace(',', ' + ') or 'nothing'} | {len(rs)} | {_m(r['first_ok'] for r in rs):.3f} | {_m(all(r['found']) for r in rs):.3f} | "
                                 f"{_m(r['any_found'] for r in rs):.3f} | {_m(r['exact_set'] for r in rs):.3f} | "
                                 + (f"{_m(r['label_exact'] for r in lab):.3f} | {_m(r['label_matched'] for r in lab):.3f} | {_m(r['partition_right'] for r in lab):.3f} |" if lab else "– | – | – |"))  # fmt: skip
            two = [r for r in E if r["gold_n"] == 2 and r["cond"] in ("mixture", "sortmix") and "label_exact" in r]
            if two:
                meets = lambda r: bool(r.get("own_bands")) and all(b >= 4 for b in r["own_bands"])  # noqa: E731
                L += ["", "| two-phase mixtures | given | n | first right | every named | labels exact | labels matched | partition right |", "|---|---|---|---|---|---|---|---|"]
                for lab, sel in (("pooled", two), ("4 + 4 (the demo's floor)", [r for r in two if meets(r)]), ("a phase below the floor", [r for r in two if not meets(r)])):
                    for rung in (GIVEN_RUNGS if step == "ladder" else ("",)):
                        rs = [r for r in sel if r["given"] == rung]
                        if rs:
                            L.append(f"| {lab} | {rung.replace(',', ' + ') or 'nothing'} | {len(rs)} | {_m(r['first_ok'] for r in rs):.3f} | {_m(all(r['found']) for r in rs):.3f} | "
                                     f"{_m(r['label_exact'] for r in rs):.3f} | {_m(r['label_matched'] for r in rs):.3f} | {_m(r['partition_right'] for r in rs):.3f} |")  # fmt: skip
            L.append("")
        rd = [r for r in R if r["step"] == "read"]
        if rd:
            L += ["**The read step on gold inputs.**", "", "| set | n | exact |", "|---|---|---|"]
            for cond in dict.fromkeys(r["cond"] for r in rd):
                rs = [r for r in rd if r["cond"] == cond]
                L.append(f"| {cond} | {len(rs)} | {_m(r['ok'] for r in rs):.3f} |")
            L.append("")
        cr = [r for r in R if r["step"] == "count"]
        if cr:
            L += ["**The count on gold inputs.**", "", "| set | n | exact | confusion (gold -> written) |", "|---|---|---|---|"]
            for cond in dict.fromkeys(r["cond"] for r in cr):
                rs = [r for r in cr if r["cond"] == cond]
                conf = collections.Counter((r["gold_n"], r["count"]) for r in rs)
                L.append(f"| {cond} | {len(rs)} | {_m(r['count'] == r['gold_n'] for r in rs):.3f} | " + ", ".join(f"{g}->{c}: {v}" for (g, c), v in sorted(conf.items())) + " |")
            L.append("")
        sl = [r for r in R if r["step"] == "slot"]
        if sl:
            L += ["**The slots on gold inputs (the lookup on the whole block; slot 2 given slot 1).**", "", "| set | slot 1 | slot 2 | slot 3 |", "|---|---|---|---|"]
            by = collections.defaultdict(list)
            for r in sl:
                by[_key(r)].append(r)
            for k in sorted(by, key=lambda k: (ps.SETS.index(k[0]) if k[0] in ps.SETS else 9, k[1], k[2])):
                cells = []
                for i in range(3):
                    rs = [r for r in by[k] if r["phase_index"] == i]
                    cells.append(f"{_m(r['ok'] for r in rs):.3f} (n={len(rs)})" if rs else "–")
                L.append(f"| {_label(k)} | " + " | ".join(cells) + " |")
            L.append("")
        lb = [r for r in R if r["step"] == "label"]
        if lb:
            L += ["**The labels on gold slots (every band on its own).**", "", "| set | n bands | exact | class 0 | class 1 | class 2 | all-1 baseline |", "|---|---|---|---|---|---|---|"]
            by = collections.defaultdict(list)
            for r in lb:
                by[_key(r)].append(r)
            for k in sorted(by, key=lambda k: (ps.SETS.index(k[0]) if k[0] in ps.SETS else 9, k[1], k[2])):
                rs = by[k]
                cls = lambda c: [r for r in rs if r["gold_label"] == c]  # noqa: E731
                L.append(f"| {_label(k)} | {len(rs)} | {_m(r['ok'] for r in rs):.3f} | " + " | ".join(f"{_m(r['ok'] for r in cls(c)):.3f} ({len(cls(c))})" if cls(c) else "–" for c in (0, 1, 2))
                         + f" | {_m(r['gold_label'] == 1 for r in rs):.3f} |")  # fmt: skip
            two = [r for r in lb if r["n"] == 2]
            if two:
                meets = lambda r: all(b >= 4 for b in r["own_bands"])  # noqa: E731
                for lab, sel in (("two-phase pooled", two), ("two-phase, 4 + 4", [r for r in two if meets(r)])):
                    L.append(f"| {lab} | {len(sel)} | {_m(r['ok'] for r in sel):.3f} | " + " | ".join(f"{_m(r['ok'] for r in sel if r['gold_label'] == c):.3f}" for c in (0, 1, 2)) + f" | {_m(r['gold_label'] == 1 for r in sel):.3f} |")
            L.append("")
        lc = [r for r in R if r["step"] == "lookup_clean"]
        rc = [r for r in R if r["step"] == "recall"]
        if lc:
            L += [f"clean-key slot (T group, exact strongest 6 · rel): {_m(r['ok'] for r in lc):.3f} (n={len(lc)}); recall (name -> bands): {_m(r['ok'] for r in rc):.3f}", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=pl.RECORDS)
    ap.add_argument("--realmix", default=os.path.join(x4.V7, "stage2zb/real_multiphase.json"))
    ap.add_argument("--sets", default=",".join(ps.SETS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--libs-all", action="store_true", help="the mixture set's raman+libs twin at every two-phase share (probe_steps.build libs_all)")
    ap.add_argument("--subs", default="", help="keep only items of these subs (comma-separated), e.g. raman+libs")
    ap.add_argument("--ladder", action="store_true", help="the driver with nothing / the count / the count and the slots given; only those rows")
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="+")
    a = ap.parse_args()
    x2.GROUP_REL = True
    if a.report:
        print(report(a.report))
        return 0
    if not (a.model and a.label and a.out):
        ap.error("--model, --label and --out (or --report)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
