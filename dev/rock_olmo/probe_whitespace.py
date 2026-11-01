#!/usr/bin/env python3
"""The whitespace A/B (rock venv; operator, 2026-11-01: "the current format is presented in a fairly terse form. I know
whitespace has been implicated as a 'hidden factor' that is model dependent. Can you run a quick A/B on the fill in the
first mineral step with the prompt in its current form and the prompt beautified with whitespace and nesting?").

The FIRST fill on gold inputs (probe_steps' fill readout: the sample's whole raw block, num = the number of phases, the
target the strongest phase's bands) on the unfloored xml4 sets -- the two-phase mixture / sortmix samples and the
singles (one phase: the control) -- each prompt in three forms of the same document:
  terse    as trained: the raw block on one line, the phase opened on the next
  lines    one element a line, no indentation
  nested   one element a line, each level indented two spaces
Only the whitespace between elements differs (the beautified forms validate under xml4.rng; the band text is
untouched). Scored as the fill readout -- exact, precision, recall, claims every remaining band -- plus whether any
band parsed and the output's length in tokens, and paired across the arms (the same item, the same gold).

  ./.venv/bin/python probe_whitespace.py --model ~/models/rock-olmo/p28b-c7-xml5-r46-s2a/final --label p28b-s2a --device cuda:0
  ./.venv/bin/python probe_whitespace.py --report bench/xml4/whitespace_p28b-s2a.jsonl bench/xml4/whitespace_p27b.jsonl
"""

from __future__ import annotations

import argparse
import collections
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
import probe_libs as pl  # noqa: E402
import probe_steps as ps  # noqa: E402

OUT = os.path.join(HERE, "bench", "xml4")
ARMS = {"terse": None, "lines": "", "nested": "  "}
MARK = "\x00"
_TOK = re.compile(r"<(?:band|peak)[^>]*>[^<]*</(?:band|peak)>|<[^>]+>|[^<]+")


def beautify(pre: str, suf: str, indent: str = "  ") -> tuple[str, str]:
    """(prefix, suffix) of the same document with one element a line and each level indented by `indent`; a band
    (or peak) stays on one line with its text; the original whitespace between elements is dropped. The blank's
    position is kept: the prefix still ends at the opened element, the suffix starts at its closing tag."""
    out, depth = [], 0
    for m in _TOK.finditer(pre + MARK + suf):
        t = m.group(0)
        if t.startswith(("<band", "<peak")):
            out.append("\n" + indent * depth + t)
        elif t.startswith("</"):
            depth -= 1
            out.append("\n" + indent * depth + t)
        elif t.startswith("<"):
            out.append("\n" + indent * depth + t)
            depth += 1
        elif MARK in t:
            out.append(MARK)
        elif t.strip():
            out.append(t)
    p, q = "".join(out).lstrip("\n").split(MARK)
    return p, q


def terse(doc: str) -> str:
    """The document with the whitespace between elements removed (the inverse check of beautify)."""
    return re.sub(r">\s+<", "><", doc)


def first_fills(items: list[dict]) -> list[tuple[dict, int, list, list]]:
    """(item, num, remaining, target) of the first fill of every sample with bands and owners."""
    out = []
    for it in items:
        s = it["sample"]
        if not s.bands or it.get("no_owners"):
            continue
        n, fills, _ = x4.steps(s)
        num, rem, tgt = fills[0]
        out.append((it, num, rem, tgt))
    return out


def run(a) -> int:
    items = ps.build({"single", "mixture", "sortmix"}, a.records, "")
    jobs = first_fills(items)
    if a.limit:
        jobs = jobs[: a.limit] + [j for j in jobs if j[0]["cond"] != "single"][: a.limit]
    model = ps.Model(a.model, a.device)
    t0, rows = time.time(), []
    meta = lambda it: {k: v for k, v in it.items() if k not in ("sample", "no_owners", "paper_bands", "floor")}  # noqa: E731
    for arm, indent in ARMS.items():
        prompts = []
        for it, num, rem, tgt in jobs:
            pre, suf = x4.fill_parts(x4.raw_block(it["sample"].grid, rem, it["sample"].show_rel), num)
            if indent is not None:
                pre, suf = beautify(pre, suf, indent)
            prompts.append(x4.prompt((pre, suf)))
        outs = model.generate(prompts, a.max_new, batch=a.batch)
        for (it, num, rem, tgt), p, g in zip(jobs, prompts, outs):
            claimed = {b for b, _ in ps.parse_fill(g, rem)}
            gold = {b for b, _ in tgt}
            prec, rec = ps._pr(claimed, gold)
            imp = {b for b, _, o in it["sample"].bands if not o}
            rows.append({**meta(it), "model": a.label, "arm": arm, "n": len(it["sample"].phases), "num": num, "bands_shown": len(rem),
                         "claimed": sorted(claimed), "gold_group": sorted(gold), "exact": claimed == gold, "precision": round(prec, 3),
                         "recall": round(rec, 3), "all_bands": claimed == {b for b, _ in rem}, "parsed": bool(claimed),
                         "impurities_left_out": not (claimed & imp) if imp else None,
                         "well_formed": g.count("<raman") == 1 and "</raman>" in g, "ramans": g.count("<raman"), "closed": "</raman>" in g,
                         "out_tokens": len(model.tok(g, add_special_tokens=False)["input_ids"]), "prompt_tokens": len(model.tok(p, add_special_tokens=False)["input_ids"]),
                         "raw": g[:200]})  # fmt: skip
        print(f"[{time.time() - t0:.0f}s] {arm}: {len(prompts)} prompts", flush=True)
    out = a.out or os.path.join(OUT, f"whitespace_{a.label}.jsonl")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {out}")
    print(report([out]))
    return 0


def _m(xs) -> float:
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float("nan")


def _set(r: dict) -> str:
    if r["cond"] == "single":
        return "singles (one phase)"
    return f"{r['cond']} two-phase · minor {ps._minor(r)}" if r["n"] == 2 else f"{r['cond']} one phase left"


def report(paths: list[str]) -> str:
    rows = [json.loads(x) for p in paths for x in open(p)]
    L = ["### the whitespace A/B: the first fill on gold inputs, the prompt terse (as trained), one element a line, and nested", ""]
    for m in dict.fromkeys(r["model"] for r in rows):
        R = [r for r in rows if r["model"] == m]
        L += [f"#### {m}", "", "| set | arm | n | exact | precision | recall | claims every band | well-formed | out tokens | prompt tokens |",
              "|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        by = collections.defaultdict(list)
        for r in R:
            by[_set(r)].append(r)
        for s in sorted(by, key=lambda k: (not k.startswith("singles"), k)):
            for arm in ARMS:
                rs = [r for r in by[s] if r["arm"] == arm]
                if rs:
                    L.append(f"| {s} | {arm} | {len(rs)} | {_m(r['exact'] for r in rs):.3f} | {_m(r['precision'] for r in rs):.3f} | "
                             f"{_m(r['recall'] for r in rs):.3f} | {_m(r['all_bands'] for r in rs):.3f} | {_m(r['well_formed'] for r in rs):.3f} | "
                             f"{_m(r['out_tokens'] for r in rs):.1f} | {_m(r['prompt_tokens'] for r in rs):.0f} |")  # fmt: skip
        two = [r for r in R if r["n"] == 2 and r["cond"] != "single"]
        if two:
            L += ["", "| two-phase samples pooled | arm | n | exact | precision | recall | claims every band | well-formed | one raman / closed |",
                  "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
            for arm in ARMS:
                rs = [r for r in two if r["arm"] == arm]
                L.append(f"| pooled | {arm} | {len(rs)} | {_m(r['exact'] for r in rs):.3f} | {_m(r['precision'] for r in rs):.3f} | "
                         f"{_m(r['recall'] for r in rs):.3f} | {_m(r['all_bands'] for r in rs):.3f} | {_m(r['well_formed'] for r in rs):.3f} | "
                         f"{_m(r['ramans'] == 1 for r in rs):.3f} / {_m(r['closed'] for r in rs):.3f} |")  # fmt: skip
            wf = [r for r in two if r["well_formed"]]
            L += ["", "| two-phase, well-formed outputs only | arm | n | exact | precision | recall | claims every band |", "|---|---|---|---|---|---|---|"]
            for arm in ARMS:
                rs = [r for r in wf if r["arm"] == arm]
                if rs:
                    L.append(f"| pooled | {arm} | {len(rs)} | {_m(r['exact'] for r in rs):.3f} | {_m(r['precision'] for r in rs):.3f} | "
                             f"{_m(r['recall'] for r in rs):.3f} | {_m(r['all_bands'] for r in rs):.3f} |")  # fmt: skip
            key = lambda r: (r["cond"], r["sub"], r.get("a"), r.get("b"), r.get("share"), tuple(r["gold"]))  # noqa: E731
            base = {key(r): r for r in R if r["arm"] == "terse"}
            L += ["", "| paired against terse (the same item) | n | exact: both | terse only | arm only | neither | claimed set identical |", "|---|---|---|---|---|---|---|"]
            for arm in ("lines", "nested"):
                pairs = [(base[key(r)], r) for r in R if r["arm"] == arm and key(r) in base]
                both = sum(1 for t, r in pairs if t["exact"] and r["exact"])
                tonly = sum(1 for t, r in pairs if t["exact"] and not r["exact"])
                aonly = sum(1 for t, r in pairs if r["exact"] and not t["exact"])
                same = sum(1 for t, r in pairs if t["claimed"] == r["claimed"])
                L.append(f"| {arm} | {len(pairs)} | {both} | {tonly} | {aonly} | {len(pairs) - both - tonly - aonly} | {same / len(pairs):.3f} |")
        L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=pl.RECORDS)
    ap.add_argument("--max-new", type=int, default=320, help="above the fill readout's 220: the nested form spends tokens on newlines and indents")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="+")
    a = ap.parse_args()
    x2.GROUP_REL = True
    if a.report:
        print(report(a.report))
        return 0
    if not (a.model and a.label):
        ap.error("--model and --label (or --report)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
