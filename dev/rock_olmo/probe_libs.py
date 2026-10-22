#!/usr/bin/env python3
"""LIBS lines -> elements and the chained vs one-shot identification routes (PROCEDURE §23f; rock venv).

STEP 1, lines -> elements. The measured form (corpus_xml.libs_peaks_block: every predicted line as an
unlabeled peak, wavelength order, within-element relative intensity), the composition blank:

    <mineral elements="▢">
    <libs temperature_k="10000"><peak rel="43">2 1 2 . 4 1</peak>...</libs>
    </mineral>

  groups  trained (--n sampled, val excluded), val (the held-out 1 %), untouched (every species never
          rendered in stage 2; `novel` = an element set no trained species has)
  draws   `exact`: 10,000 K, catalogue positions;  `drawn`: one temperature from the 8-12 kK window
          with jittered positions (corpus_xml_resolution.libs_draw, its own seed namespace)
  scored  exact set match, and element precision / recall over the answer's element symbols

ROUTES, on the cue set's species (every trained species, val excluded: 1,666), bands at resolution 1,
digits, exactly as candle_demo/build_cue_probes renders bands > name:
  bands               bands -> name
  bands+lines         one-shot: bands + the measured lines (exact, 10,000 K) -> name
  bands+elements      bands + the TRUE element set -> name (the chain's ceiling)
  chained             bands + the element set the model itself answered in step 1 (exact draw) -> name

  ./.venv/bin/python probe_libs.py --model ~/models/rock-olmo/p23f-c7-xml2-s2a/final --label p23f \\
      --device cuda:0 --out bench/libs/p23f.jsonl
  ./.venv/bin/python probe_libs.py --report bench/libs/p23d.jsonl bench/libs/p23f.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus_xml as cx  # noqa: E402
import corpus_xml_resolution as cr  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

RECORDS = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2f/docs/xml_records.json")
SEED = 20261021
WATCH = ("Hematite", "Magnetite", "Calcite", "Aragonite", "Pyrite", "Marcasite", "Anatase", "Rutile")
_SYMBOL = re.compile(r"[A-Z][a-z]?")


def _prompt(text: str) -> str:
    pre, suf = text.split(cx.BLANK)
    return fim_wrap(pre, "", suf, "psm")


def element_set(answer: str) -> set[str]:
    return set(_SYMBOL.findall(answer.split('"', 1)[0].split("\n", 1)[0]))


def exact_peaks(rec: cx.XmlRecord) -> list[tuple[float, float]]:
    return [(nm, rel) for g in rec.libs_groups for nm, rel, _ in g["lines"]]


def load(records_path: str):
    d = json.load(open(records_path))
    trained = [cx.XmlRecord(**r) for r in d["trained"]]
    untouched = [cx.XmlRecord(**r) for r in d["untouched"]]
    if not all(r.libs_groups for r in trained + untouched):
        raise SystemExit(f"{records_path}: records without libs_groups (build with §23f's corpus_xml)")
    val = {r.species for r in trained if cx.is_val(f"xml:{r.species}")}
    return trained, untouched, val


def step1_probes(trained, untouched, val, n: int) -> list[dict]:
    seen_sets = {cx.record_elements(r) for r in trained if r.species not in val}
    pool = sorted((r for r in trained if r.species not in val), key=lambda r: r.species)
    groups = {"trained": random.Random(SEED).sample(pool, n), "val": [r for r in trained if r.species in val], "untouched": untouched}
    out = []
    for group, rs in groups.items():
        for rec in rs:
            for draw in ("exact", "drawn"):
                if draw == "exact":
                    peaks, t = exact_peaks(rec), cx.LIBS_T
                else:
                    peaks, t = cr.libs_draw(rec, "probe", "s1")
                text = cx.stripped_record(rec, {"lines"}, "elements", digits=True, libs_peaks=peaks, libs_temperature=t)
                out.append({"step": "lines>elements", "group": group, "draw": draw, "species": rec.species,
                            "gold": cx.record_elements(rec), "novel": cx.record_elements(rec) not in seen_sets,
                            "temperature_k": t, "prompt": _prompt(text)})  # fmt: skip
    return out


def route_text(rec: cx.XmlRecord, route: str, elements: str | None = None) -> str:
    if route == "bands":
        return cx.stripped_record(rec, {"bands"}, "name", raman_resolution=1, digits=True)
    if route == "bands+lines":
        return cx.stripped_record(rec, {"bands", "lines"}, "name", raman_resolution=1, digits=True,
                                  libs_peaks=exact_peaks(rec), libs_temperature=cx.LIBS_T)
    shown = elements if elements is not None else cx.record_elements(rec)
    text = cx.stripped_record(rec, {"bands", "elements"}, "name", raman_resolution=1, digits=True)
    return text.replace(f'elements="{cx.record_elements(rec)}"', f'elements="{cx._esc(shown)}"')


def run(args) -> int:
    import probe_chains as pc

    trained, untouched, val = load(args.records)
    t0 = time.time()
    s1 = step1_probes(trained, untouched, val, args.n)
    cue = [r for r in trained if r.species not in val and len(r.bands) >= 4]
    s1 += [{"step": "lines>elements", "group": "cue", "draw": "exact", "species": r.species, "gold": cx.record_elements(r),
            "novel": False, "temperature_k": cx.LIBS_T,
            "prompt": _prompt(cx.stripped_record(r, {"lines"}, "elements", digits=True, libs_peaks=exact_peaks(r),
                                                 libs_temperature=cx.LIBS_T))} for r in cue]  # fmt: skip
    gens = pc.generate(args.model, [p["prompt"] for p in s1], args.device, 48)
    rows = []
    predicted = {}
    for p, g in zip(s1, gens):
        ans = element_set(g)
        gold = set(p["gold"].split())
        row = {k: v for k, v in p.items() if k != "prompt"}
        row.update(model=args.label, answer=g.split('"', 1)[0].strip()[:200], exact=ans == gold,
                   tp=len(ans & gold), fp=len(ans - gold), fn=len(gold - ans))
        if p["group"] == "cue":
            predicted[p["species"]] = " ".join(sorted(ans))
        rows.append(row)
    jobs = []
    for rec in cue:
        for route in ("bands", "bands+lines", "bands+elements", "chained"):
            el = predicted.get(rec.species) if route == "chained" else None
            jobs.append({"step": "route", "route": route, "species": rec.species, "elements_shown": el,
                         "prompt": _prompt(route_text(rec, route, el))})
    gens = pc.generate(args.model, [j["prompt"] for j in jobs], args.device, 24)
    for j, g in zip(jobs, gens):
        ans = pc.extract(g, "xml", "name")
        row = {k: v for k, v in j.items() if k != "prompt"}
        row.update(model=args.label, answer=ans, status=pc.score("name", ans, {"name": j["species"]}))
        rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}")
    return 0


def chain_t60(args) -> int:
    """Lines -> elements -> name -> formula on the demo's T-60 species, every step fed the model's own
    previous answer. Step 2 two ways: `bands` = bands + elements -> name (the trained route), `elements`
    = elements alone -> name (never trained; 1,085 element sets for 1,685 species, so ill-posed)."""
    import probe_chains as pc
    sys.path.insert(0, os.path.join(HERE, "candle_demo"))
    from demo_scoring import composition

    trained, _, _ = load(args.records)
    by = {r.species: r for r in trained}
    t60 = list(dict.fromkeys(p["species"] for p in json.load(open(args.t60))["probes"]))
    recs = [by[s] for s in t60]
    s1 = pc.generate(args.model, [_prompt(cx.stripped_record(r, {"lines"}, "elements", digits=True, libs_peaks=exact_peaks(r),
                                                             libs_temperature=cx.LIBS_T)) for r in recs], args.device, 48)
    els = [" ".join(sorted(element_set(g))) for g in s1]
    rows = []
    for variant in ("bands", "elements"):
        prompts = []
        for r, e in zip(recs, els):
            known = {"bands", "elements"} if variant == "bands" else {"elements"}
            text = cx.stripped_record(r, known, "name", raman_resolution=1, digits=True)
            prompts.append(_prompt(text.replace(f'elements="{cx.record_elements(r)}"', f'elements="{cx._esc(e)}"')))
        names = [pc.extract(g, "xml", "name") for g in pc.generate(args.model, prompts, args.device, 24)]
        f_prompts = [_prompt(cx.stripped_record(cx.XmlRecord(**{**r.__dict__, "species": n}), {"name"}, "formula"))
                     for r, n in zip(recs, names)]
        forms = [pc.extract(g, "xml", "formula") for g in pc.generate(args.model, f_prompts, args.device, 24)]
        for r, e, n, f in zip(recs, els, names, forms):
            ca, cb = composition(f), composition(r.formula)
            comp_ok = bool(ca) and bool(cb) and set(ca) == set(cb) and all(abs(ca[k] - cb[k]) < 1e-6 for k in ca)
            rows.append({"variant": variant, "species": r.species, "gold_elements": cx.record_elements(r), "elements": e,
                         "elements_ok": e == cx.record_elements(r), "name": n,
                         "name_status": pc.score("name", n, {"name": r.species}), "formula": f, "gold_formula": r.formula,
                         "formula_ok": comp_ok})  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    for variant in ("bands", "elements"):
        rs = [r for r in rows if r["variant"] == variant]
        print(f"{variant:<9} elements {sum(r['elements_ok'] for r in rs)}/60  name HIT {sum(r['name_status'] == 'HIT' for r in rs)}/60  "
              f"formula (composition) {sum(r['formula_ok'] for r in rs)}/60  end-to-end (name HIT and formula) "
              f"{sum(r['name_status'] == 'HIT' and r['formula_ok'] for r in rs)}/60")
    return 0


def report(paths: list[str]) -> str:
    rows = [json.loads(line) for p in paths for line in open(p)]
    models = list(dict.fromkeys(r["model"] for r in rows))
    L = ["### lines -> elements", "", "| model | group | draw | n | exact set | element precision | element recall |", "|---|---|---|---|---|---|---|"]
    for m in models:
        for g in ("trained", "val", "untouched", "untouched·novel", "cue"):
            for d in ("exact", "drawn"):
                rs = [r for r in rows if r["model"] == m and r.get("step") == "lines>elements" and r["draw"] == d
                      and (r["group"] == g or (g == "untouched·novel" and r["group"] == "untouched" and r["novel"]))]
                if not rs:
                    continue
                tp, fp, fn = (sum(r[k] for r in rs) for k in ("tp", "fp", "fn"))
                L.append(f"| {m} | {g} | {d} | {len(rs)} | {sum(r['exact'] for r in rs) / len(rs):.3f} | "
                         f"{tp / max(1, tp + fp):.3f} | {tp / max(1, tp + fn):.3f} |")
    L += ["", "### identification routes (cue-set species)", "",
          "| model | bands | bands + lines (one-shot) | bands + true elements | chained (own elements) | one-shot vs bands: rescued / hurt | chained vs bands: rescued / hurt |",
          "|---|---|---|---|---|---|---|"]
    for m in models:
        hit = collections.defaultdict(dict)
        for r in rows:
            if r["model"] == m and r.get("step") == "route":
                hit[r["species"]][r["route"]] = r["status"] == "HIT"
        if not hit:
            continue

        def cnt(route):
            return sum(v.get(route, False) for v in hit.values())

        def rh(route):
            return (sum(1 for v in hit.values() if v.get(route) and not v.get("bands")),
                    sum(1 for v in hit.values() if v.get("bands") and not v.get(route)))
        L.append(f"| {m} | {cnt('bands')} | {cnt('bands+lines')} | {cnt('bands+elements')} | {cnt('chained')} | "
                 f"{'%d / %d' % rh('bands+lines')} | {'%d / %d' % rh('chained')} |")
    L += ["", "### watch cases (polymorph pairs; hematite / magnetite share elements, bands separate them)", ""]
    for r in rows:
        if r.get("step") == "route" and r["species"] in WATCH:
            L.append(f"- {r['model']} {r['species']} [{r['route']}{' ' + r['elements_shown'] if r.get('elements_shown') else ''}] "
                     f"→ {r['answer']} ({r['status']})")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=RECORDS)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="*")
    ap.add_argument("--chain-t60", action="store_true", help="lines -> elements -> name -> formula on the T-60 species")
    ap.add_argument("--t60", default=os.path.join(HERE, "bench", "notation", "validation_respelled.json"))
    args = ap.parse_args()
    if args.chain_t60:
        return chain_t60(args)
    if args.report:
        print(report(args.report))
        return 0
    if not (args.model and args.label and args.out):
        ap.error("--model, --label and --out (or --report)")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
