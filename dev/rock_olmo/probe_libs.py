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

§23g (--saha), for species with an abundance composition (corpus_xml_resolution.abundance_composition):
  step 1 again in the SAHA form (cross-element intensities, stated n_e), beside the per-element form above;
  STEP 1.5, lines + elements -> composition: `exact` = 10,000 K, n_e 1e17, no noise, catalogue positions;
          `drawn` = corpus_xml_resolution.saha_draw (drawn T and n_e, 10-20 % noise, jitter), the TRUE elements
          shown; scored per element in atomic % (mean absolute error, share within ±2 at%), exact element
          set, and the major-element order;
  ROUTES  bands+composition (the TRUE composition -> name) and chained+composition (lines -> the model's own
          elements -> its own composition -> bands + that composition -> name), beside the four above.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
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


_COMP = re.compile(r"([A-Z][a-z]?)\s+((?:\d\s*)+(?:\.\s*\d)?)")


def parse_composition(answer: str) -> dict[str, float]:
    """'O 6 0 . 0 Fe 4 0 . 0' -> {'O': 60.0, 'Fe': 40.0}; the first value wins for a repeated element."""
    out: dict[str, float] = {}
    for el, num in _COMP.findall(answer.split('"', 1)[0].split("\n", 1)[0]):
        try:
            out.setdefault(el, float(num.replace(" ", "")))
        except ValueError:
            continue
    return out


def gold_percent(composition: dict[str, float]) -> dict[str, float]:
    tot = sum(composition.values())
    return {el: round(100.0 * n / tot, 1) for el, n in composition.items()}


def score_composition(pred: dict[str, float], gold: dict[str, float]) -> dict:
    """Per-element errors over the union of elements (an absent one counts as 0 %), the exact element set,
    and whether the answer orders the gold elements as gold does (ties in gold ignored)."""
    els = set(pred) | set(gold)
    err = {el: abs(pred.get(el, 0.0) - gold.get(el, 0.0)) for el in els}
    rank = sorted(gold, key=lambda e: -gold[e])
    # the order is only judged when the answer gives every gold element a value: an answer with no numbers
    # ("H Mg O P") parses to {} and must fail, not pass vacuously (the zero-checkable-items rule)
    order_ok = set(gold) <= set(pred) and all(pred[a] >= pred[b] for a, b in zip(rank, rank[1:]) if gold[a] > gold[b])
    return {"set_ok": set(pred) == set(gold), "mae": sum(err.values()) / max(1, len(err)), "max_err": max(err.values(), default=0.0),
            "within2": sum(v <= 2.0 for k, v in err.items() if k in gold) / max(1, len(gold)), "order_ok": order_ok}


def saha_exact_peaks(rec: cx.XmlRecord, composition: dict[str, float]) -> list[tuple[float, str]]:
    import libs_saha as S

    return [(round(l["wavelength_nm_air"], 2), S.sig2(l["rel"])) for l in S.saha_lines(rec.formula, float(cx.LIBS_T), 1e17, composition)]


def abundance_probes(trained, untouched, val, n: int) -> list[dict]:
    seen_sets = {cx.record_elements(r) for r in trained if r.species not in val}
    pool = sorted((r for r in trained if r.species not in val and cr.abundance_composition(r)), key=lambda r: r.species)
    groups = {"trained": random.Random(SEED + 1).sample(pool, min(n, len(pool))),
              "val": [r for r in trained if r.species in val], "untouched": untouched}
    out = []
    for group, rs in groups.items():
        for rec in rs:
            comp = cr.abundance_composition(rec)
            if comp is None:
                continue
            for draw in ("exact", "drawn"):
                if draw == "exact":
                    peaks, t, ne = saha_exact_peaks(rec, comp), cx.LIBS_T, "1.0e17"
                else:
                    peaks, t, ne = cr.saha_draw(rec, comp, "probe", "s15")
                common = dict(group=group, draw=draw, species=rec.species, novel=cx.record_elements(rec) not in seen_sets,
                              temperature_k=t, electron_density_cm3=ne)
                s1 = cx.stripped_record(rec, {"lines"}, "elements", digits=True, libs_peaks=peaks, libs_temperature=t,
                                        libs_electron_density=ne)
                out.append({"step": "lines>elements·saha", "gold": cx.record_elements(rec), **common, "prompt": _prompt(s1)})
                for step, known in (("lines+elements>composition", {"lines", "elements"}), ("lines>composition", {"lines"})):
                    s15 = cx.stripped_record(rec, known, "composition", digits=True, libs_peaks=peaks, libs_temperature=t,
                                             libs_electron_density=ne, composition=comp)  # §23h: the masked step beside it
                    out.append({"step": step, "gold": cx.composition_str(comp), "gold_pct": gold_percent(comp), **common,
                                "prompt": _prompt(s15)})
    return out


COARSE_GRID = 10  # §23g's coarse twin test: the handheld class's grid, where bands alone begin to confuse twins


def route_text(rec: cx.XmlRecord, route: str, elements: str | None = None, composition: dict | None = None,
               composition_text: str | None = None) -> str:
    if route.endswith("@10"):  # the same route on canonical bands rounded to the coarse grid
        coarse = dataclasses.replace(rec, bands=[cr.quantize(b, COARSE_GRID) for b in rec.bands])
        text = route_text(coarse, route[:-3], elements, composition, composition_text)
        return text.replace('<raman resolution_cm1="1">', f'<raman resolution_cm1="{COARSE_GRID}">')
    if route in ("bands+composition", "chained+composition"):
        text = cx.stripped_record(rec, {"bands", "composition"}, "name", raman_resolution=1, digits=True, composition=composition)
        if composition_text is not None:
            text = text.replace(f'composition="{cx.composition_str(composition)}"', f'composition="{cx._esc(composition_text)}"')
        return text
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
    if args.cue_limit:
        cue = cue[: args.cue_limit]  # a smoke run only: every reported count assumes the whole cue set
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
    own_comp = {}
    if args.saha:
        ab = abundance_probes(trained, untouched, val, args.n)
        cue_ab = [r for r in cue if cr.abundance_composition(r)]
        # the chain on the cue set: the model's own Saha-form elements, then its own composition given them
        s1_cue = [_prompt(cx.stripped_record(r, {"lines"}, "elements", digits=True, libs_peaks=saha_exact_peaks(r, cr.abundance_composition(r)),
                                             libs_temperature=cx.LIBS_T, libs_electron_density="1.0e17")) for r in cue_ab]  # fmt: skip
        own_el = [" ".join(sorted(element_set(g))) for g in pc.generate(args.model, s1_cue, args.device, 48)]
        s15_cue = []
        for r, e in zip(cue_ab, own_el):
            comp = cr.abundance_composition(r)
            text = cx.stripped_record(r, {"lines", "elements"}, "composition", digits=True, libs_peaks=saha_exact_peaks(r, comp),
                                      libs_temperature=cx.LIBS_T, libs_electron_density="1.0e17", composition=comp)
            s15_cue.append(_prompt(text.replace(f'elements="{cx.record_elements(r)}"', f'elements="{cx._esc(e)}"')))
        for r, e, g in zip(cue_ab, own_el, pc.generate(args.model, s15_cue, args.device, 64)):
            own_comp[r.species] = (e, g.split('"', 1)[0].strip()[:200])
        gens = pc.generate(args.model, [p["prompt"] for p in ab], args.device, 64)
        for p, g in zip(ab, gens):
            row = {k: v for k, v in p.items() if k != "prompt"}
            if p["step"] == "lines>elements·saha":
                ans, gold = element_set(g), set(p["gold"].split())
                row.update(model=args.label, answer=g.split('"', 1)[0].strip()[:200], exact=ans == gold,
                           tp=len(ans & gold), fp=len(ans - gold), fn=len(gold - ans))
            else:
                ans = g.split('"', 1)[0].strip()[:200]
                row.update(model=args.label, answer=ans, **score_composition(parse_composition(ans), p["gold_pct"]))
            rows.append(row)
    jobs = []
    for rec in cue:
        for route in ("bands", "bands+lines", "bands+elements", "chained"):
            el = predicted.get(rec.species) if route == "chained" else None
            jobs.append({"step": "route", "route": route, "species": rec.species, "elements_shown": el,
                         "prompt": _prompt(route_text(rec, route, el))})
        if args.saha and cr.abundance_composition(rec):
            comp = cr.abundance_composition(rec)
            jobs.append({"step": "route", "route": "bands+composition", "species": rec.species, "elements_shown": None,
                         "prompt": _prompt(route_text(rec, "bands+composition", composition=comp))})
            e, own = own_comp[rec.species]
            jobs.append({"step": "route", "route": "chained+composition", "species": rec.species, "elements_shown": e,
                         "composition_shown": own,
                         "prompt": _prompt(route_text(rec, "chained+composition", composition=comp, composition_text=own))})
            for route, el_shown, own_shown in (("bands@10", None, None), ("chained@10", predicted.get(rec.species), None),
                                               ("chained+composition@10", e, own)):
                jobs.append({"step": "route", "route": route, "species": rec.species, "elements_shown": el_shown,
                             **({"composition_shown": own_shown} if own_shown else {}),
                             "prompt": _prompt(route_text(rec, route, el_shown, comp, own_shown))})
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


def twin_bins(records_path: str = RECORDS) -> dict[str, str]:
    """species -> its nearest same-element-set neighbour's gap bin (largest per-element |Δ at%|), over the cue
    species with an abundance composition (§23g's twin test); species with no same-set neighbour are absent."""
    trained, _, val = load(records_path)
    pct = {r.species: gold_percent(c) for r in trained if r.species not in val and (c := cr.abundance_composition(r))}
    by_set = collections.defaultdict(list)
    for sp, c in pct.items():
        by_set[frozenset(c)].append(sp)
    out = {}
    for group in by_set.values():
        for a in group:
            gaps = [max(abs(pct[a].get(e, 0) - pct[b].get(e, 0)) for e in pct[a]) for b in group if b != a]
            if gaps:
                g = min(gaps)
                out[a] = "<0.5" if g < 0.5 else "0.5-2" if g < 2 else "2-5" if g < 5 else "5-10" if g < 10 else ">=10"
    return out


def report(paths: list[str], records_path: str = RECORDS) -> str:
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
    if any(r.get("step") == "lines>elements·saha" for r in rows):
        L += ["", "### lines -> elements in the Saha form (§23g; abundance species)", "",
              "| model | group | draw | n | exact set | element precision | element recall |", "|---|---|---|---|---|---|---|"]
        for m in models:
            for g in ("trained", "val", "untouched", "untouched·novel"):
                for d in ("exact", "drawn"):
                    rs = [r for r in rows if r["model"] == m and r.get("step") == "lines>elements·saha" and r["draw"] == d
                          and (r["group"] == g or (g == "untouched·novel" and r["group"] == "untouched" and r["novel"]))]
                    if rs:
                        tp, fp, fn = (sum(r[k] for r in rs) for k in ("tp", "fp", "fn"))
                        L.append(f"| {m} | {g} | {d} | {len(rs)} | {sum(r['exact'] for r in rs) / len(rs):.3f} | "
                                 f"{tp / max(1, tp + fp):.3f} | {tp / max(1, tp + fn):.3f} |")
        for cstep, title in (("lines+elements>composition", "lines + elements -> composition (§23g; atomic %)"),
                             ("lines>composition", "lines -> composition, elements masked (§23h; atomic %)")):
          if not any(r.get("step") == cstep for r in rows):
            continue
          L += ["", f"### {title}", "",
                "| model | group | draw | n | element set exact | MAE (at%) | within ±2 at% | major-element order | max error ≤ 5 at% |",
                "|---|---|---|---|---|---|---|---|---|"]
          for m in models:
            for g in ("trained", "val", "untouched", "untouched·novel"):
                for d in ("exact", "drawn"):
                    rs = [r for r in rows if r["model"] == m and r.get("step") == cstep and r["draw"] == d
                          and (r["group"] == g or (g == "untouched·novel" and r["group"] == "untouched" and r["novel"]))]
                    if rs:
                        n = len(rs)
                        L.append(f"| {m} | {g} | {d} | {n} | {sum(r['set_ok'] for r in rs) / n:.3f} | {sum(r['mae'] for r in rs) / n:.2f} | "
                                 f"{sum(r['within2'] for r in rs) / n:.3f} | {sum(r['order_ok'] for r in rs) / n:.3f} | "
                                 f"{sum(r['max_err'] <= 5 for r in rs) / n:.3f} |")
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
    comp_models = [m for m in models if any(r["model"] == m and r.get("route") == "bands+composition" for r in rows)]
    if comp_models:
        bins = twin_bins(records_path)
        L += ["", "### composition routes (§23g; cue species with an abundance composition)", "",
              "| model | n | bands | bands + true elements | chained (elements) | bands + true composition | chained (composition) | chained composition vs bands: rescued / hurt |",
              "|---|---|---|---|---|---|---|---|"]
        abs_by = {}
        for m in comp_models:
            hit = collections.defaultdict(dict)
            for r in rows:
                if r["model"] == m and r.get("step") == "route":
                    hit[r["species"]][r["route"]] = r["status"] == "HIT"
            ab = abs_by[m] = {sp: v for sp, v in hit.items() if "bands+composition" in v}
            c = lambda route: sum(v.get(route, False) for v in ab.values())  # noqa: E731
            res = sum(1 for v in ab.values() if v.get("chained+composition") and not v.get("bands"))
            hurt = sum(1 for v in ab.values() if v.get("bands") and not v.get("chained+composition"))
            L.append(f"| {m} | {len(ab)} | {c('bands')} | {c('bands+elements')} | {c('chained')} | {c('bands+composition')} | "
                     f"{c('chained+composition')} | {res} / {hurt} |")
        for m in comp_models:  # every model's routes row first, then each model's twin table (they interleaved before)
            ab = abs_by[m]
            L += ["", f"twin test ({m}): HITs by the gap to the nearest same-element-set species; lab grid (1 cm-1) | coarse grid ({COARSE_GRID} cm-1)", "",
                  "| gap (at%) | n | bands | chained (elements) | chained (composition) | bands @10 | chained (elements) @10 | chained (composition) @10 |",
                  "|---|---|---|---|---|---|---|---|"]
            for b in ("<0.5", "0.5-2", "2-5", "5-10", ">=10"):
                sp = [s for s, g in bins.items() if g == b and s in ab]
                if sp:
                    cells = [sum(ab[s].get(r, False) for s in sp) for r in
                             ("bands", "chained", "chained+composition", "bands@10", "chained@10", "chained+composition@10")]
                    L.append(f"| {b} | {len(sp)} | " + " | ".join(map(str, cells)) + " |")
    L += ["", "### watch cases (polymorph pairs; hematite / magnetite share elements, bands separate them)", ""]
    for r in rows:
        if r.get("step") == "route" and r["species"] in WATCH:
            L.append(f"- {r['model']} {r['species']} [{r['route']}{' ' + r['elements_shown'] if r.get('elements_shown') else ''}"
                     f"{' / ' + r['composition_shown'] if r.get('composition_shown') else ''}] → {r['answer']} ({r['status']})")
    for r in rows:
        if r.get("step") == "lines+elements>composition" and r["species"] in WATCH:
            L.append(f"- {r['model']} {r['species']} composition [{r['draw']}]: {r['answer']} (gold {r['gold']}; MAE {r['mae']:.2f})")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=RECORDS)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--cue-limit", type=int, default=0, help="smoke runs only: the first N cue species")
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="*")
    ap.add_argument("--chain-t60", action="store_true", help="lines -> elements -> name -> formula on the T-60 species")
    ap.add_argument("--saha", action="store_true", help="§23g: the Saha-form step 1, lines + elements -> composition, the composition routes")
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
