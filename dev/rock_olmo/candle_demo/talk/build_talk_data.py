#!/usr/bin/env python3
"""The data behind the part-3 talk (talk_data.json): the two demo samples as the chain sees them (every band's element
string as the corpus renders it, the LIBS block), the rehearsal run of the fresh assign chain on r61 through the demo
engine (rehearse.py's trace: each step's prompt and output, so the page can show the inputs before anything runs, fill
"recorded" on a slide, and the node test can check the page's prompt builder byte for byte), and the numbers the results
slide reads from the readouts on record: the standard sets' chain steps by run and form, the first name's element
recall, and r61's first name against the number of minerals (phase_scaling).

  ./.venv/bin/python candle_demo/talk/build_talk_data.py --trace ~/tmp/demo_r61/trace_r61_Hematite_Quartz.json \\
      --out candle_demo/talk/talk_data.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml6 as x6  # noqa: E402
import probe_steps as ps  # noqa: E402

MODELS = [  # the loader's choices: key, label, the .gguf beside a served page (models/<file>)
    {"key": "r61", "label": "r61 · the new base, Nov 17 · p31g-c7-xml10-r61-s2a", "file": "olmo2-1b-p31g-r61-q8_0.gguf"},
    {"key": "r60", "label": "r60 · the run before, Nov 14 · p31f-c7-xml10-r60-s2a", "file": "olmo2-1b-p31f-r60-q8_0.gguf"},
    {"key": "base", "label": "OLMo 2 1B · no rock_olmo training at all", "file": "olmo2-1b-base-q8_0.gguf"},
]


def samples(pairs: list[list], shares: list[float]) -> list[dict]:
    """The probe's own mixtures (probe_steps.build: the sets' floor, LIBS for every share), the raman+libs twins."""
    pf = os.path.join(HERE, ".pairs.json")
    json.dump({"pairs": pairs}, open(pf, "w"))
    realmix = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2zb/real_multiphase.json")
    items = [it for it in ps.build({"mixture"}, ps.pl.RECORDS, realmix, seed=1, scale=1.0, floor=True, libs_all=True, minor_floor=2, pairs_file=pf)
             if it["sub"] == "raman+libs" and it.get("share") in shares]  # fmt: skip
    os.remove(pf)
    out = []
    for it in items:
        s = it["sample"]
        names = [n for n, _ in s.phases]
        bands = [{"b": b, "rel": round(r, 4), "el": x6.band_el(b, r if s.show_rel else None, None), "owners": [names[o] for o in sorted(own)]}
                 for b, r, own in sorted(s.bands, key=lambda x: x[0])]  # fmt: skip
        share = it["share"]
        a, b = it["a"], it["b"]
        label = f"{a} {round(100 * share)} · {b} {round(100 * (1 - share))}"
        out.append({"id": f"{a}-{b}-{round(100 * share)}", "label": label, "a": a, "b": b, "share": share, "gold": [n for n, _ in s.phases],
                    "grid": s.grid, "bands": bands, "libs": x4.libs_text(s), "elements": x4.elements_of(s),
                    "n_peaks": len(s.libs[0]) if s.libs else 0})  # fmt: skip
    return out


def rehearsal(trace_path: str, items: list[dict]) -> list[dict]:
    """Each sample's steps in the rehearsal run: {step: {"prompt", "output"}} (the elements recall: its parsed value)."""
    d = json.load(open(trace_path))
    by = [dict() for _ in items]
    order = {"read": "read", ("slot", 0): "name1", ("assign", 0): "assign1", ("slot", 1): "name2", ("assign", 1): "assign2", "confirm": "confirm"}
    for t in d["trace"]:
        i = t["i"]
        key = order.get(t["step"]) or order.get((t["step"], t.get("k")))
        if key and i >= 0:
            by[i][key] = {"prompt": t["prompt"], "output": t["output"]}
    recalls = {t["name"]: {"prompt": t["prompt"], "parsed": t["parsed"]} for t in d["trace"] if t["step"] == "elements"}
    for i, r in enumerate(d["results"]):
        n1 = r["names"][0] if r["names"] else None
        if n1 in recalls:
            by[i]["recall1"] = {"prompt": recalls[n1]["prompt"], "output": recalls[n1]["parsed"]}
    return by


def numbers() -> tuple[dict, int]:
    """r61's chain numbers against r60 and p31b, from the readouts on record (long_report / chain_product), and the
    two-phase mixtures a form behind them."""
    import long_report as L

    out, n = {}, set()
    for lab in ("p31b-s2a", "p31f-s2a", "p31g-s2a"):
        S = L.standard(lab)
        out[lab] = {form: {k: round(100 * S[libs][k], 1) for k in ("first", "whole1", "second", "whole2", "part", "exact", "every")}
                    for form, libs in (("libs", True), ("raman", False))}  # fmt: skip
        n |= {S[True]["n"], S[False]["n"]}
        out[lab]["matrix"] = {k: round(100 * v, 1) for k, v in {"first1": L.matrix(lab).get(("first", 1)), "first2": L.matrix(lab).get(("first", 2)),
                                                                   "elements": L.matrix(lab).get(("species_elements", None))}.items() if v is not None}  # fmt: skip
        out[lab]["recall"] = round(100 * L.elements_recall(lab), 1)  # the first name's elements, the standard two-phase chains with LIBS
    assert len(n) == 1, n
    return out, n.pop()


def scaling(label: str = "p31g-s2a") -> list[float]:
    """The leader named first at 2 … 5 minerals (the leader twice each other mineral, 16 bands shown, with LIBS):
    phase_scaling's S1 row, from its rows on record."""
    import phase_scaling as P

    rows = [json.loads(line) for line in open(os.path.join(P.B10, f"phase_scaling_{label}.jsonl"))]
    return [round(100 * P.mean(r["leader"] for r in P.at(rows, n, "twice", "16", "libs")), 1) for n in range(2, P.N_MAX + 1)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "talk_data.json"))
    args = ap.parse_args()
    d = json.load(open(args.trace))
    pairs = sorted({(it["gold"][0], it["gold"][1]) for it in d["items"]})
    shares = sorted({it["share"] for it in d["items"]}, reverse=True)
    items = samples([[a, b, "demo"] for a, b in [("Hematite", "Quartz")]], shares)
    assert [it["gold"] for it in items] == [it["gold"] for it in d["items"]] and len(items) == len(d["items"]), (pairs, [it["gold"] for it in items])
    reh = rehearsal(args.trace, items)
    for it, r in zip(items, reh):
        it["rehearsal"] = r
    nums, n_standard = numbers()
    doc = {"models": MODELS, "rehearsal_model": d["model"], "samples": items, "numbers": nums, "n_standard": n_standard, "scaling": scaling(),
           "mark": x6.MARK, "stop": "<|extra_id_0|>", "assign_min": 2,
           "max_new": {"read": 40, "slot": 24, "assign": 256, "elements": 40}}  # fmt: skip
    with open(args.out + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    os.replace(args.out + ".tmp", args.out)
    print(f"{len(items)} samples, {sum(len(r) for r in reh)} rehearsal steps -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
