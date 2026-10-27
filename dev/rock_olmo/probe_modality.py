#!/usr/bin/env python3
"""Predictions from real data: Raman alone, LIBS alone, both in context (PROCEDURE §26a; rock venv).

Set A -- the R group: 100 trained species with a held-out real RRUFF / ROD re-measurement (probe_resolution's
frozen group). The Raman is real. No measured LIBS exists for these samples, so the LIBS block is MODELLED: the
species' NIST lines in the measured form at a drawn temperature (corpus_xml_resolution.libs_draw, as training
drew them). Conditions:
  xml2 (p26's schema; the model writes the phases)
    raman        the re-measurement's strongest 8 with rel                       (trained shape)
    libs         the modelled LIBS block alone, no <raman>                       (UNTRAINED shape: every sample had a raman block)
    both         strongest 8 with rel + the modelled LIBS block                  (trained shape: half of training samples)
  xml1 (the single-mineral record; p23f and p26)
    bands            the re-measurement's strongest 4, intensity-ranked           (trained pair)
    bands+lines      + the modelled measured LIBS block                           (trained pair)
    elements         the species' element set alone                               (UNTRAINED shape)
    bands+elements   strongest 4 + the true element set                           (trained pair)
    chained          strongest 4 + the elements the model reads from the LIBS block (two trained steps)
Set B -- real Raman AND real LIBS from the papers: the 16 pack samples whose Raman peaks and element-labelled LIBS
lines share a sample id and whose phases the Sonnet swarm recorded (5 are in the held-out files; none has
intensities on either side; the LIBS lines are unverified). xml2 only: raman (sorted bands, no rel), libs (the
paper's lines as bare <peak>s: UNTRAINED shape), both. Scored: any of the sample's phases named (aliases and
groups through pack_check/unseen_classes/classes.json).

  ./.venv/bin/python probe_modality.py --model ~/models/rock-olmo/p26-c7-xml2-r38-s2a/final --label p26 --device cuda:0 --out bench/xml2/modality_p26.jsonl
  ./.venv/bin/python probe_modality.py --model ~/models/rock-olmo/p23f-c7-xml1-r21-s2a/final --label p23f --xml1-only --device cuda:1 --out bench/xml2/modality_p23f.jsonl
  ./.venv/bin/python probe_modality.py --report bench/xml2/modality_p23f.jsonl bench/xml2/modality_p26.jsonl
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml_resolution as cr  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_xml2 as px  # noqa: E402
import synth_variance as sv  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

DATASET = "/mnt/rockolmo/corpora/ouroboros-spectra/databank/dataset"
PACK_CHECK = os.path.expanduser("~/corpora/rock-olmo-training/v7/pack_check")
CLASSES = os.path.join(PACK_CHECK, "unseen_classes", "classes.json")


def _ranked4(peaks) -> list[int]:
    return [int(round(p)) for p, _ in sorted(peaks, key=lambda x: -x[1])[:4]]


CEILING_OF = {("xml2", "raman"): "bands8", ("xml2", "libs"): "elements", ("xml2", "both"): "bands8+elements",
              ("xml1", "bands"): "bands4", ("xml1", "bands+lines"): "bands4+lines", ("xml1", "elements"): "elements",
              ("xml1", "bands+elements"): "bands4+elements", ("xml1", "chained"): "bands4+elements"}  # fmt: skip


def ceilings(records: str) -> dict[str, float]:
    """The zero-parameter matcher (probe_resolution.Library) on set A's own inputs, mean top-1 credit over the R group.
    bands4: the re-measurement's strongest four on the records' key (§22l's 0.33); bands8: the strongest eight on the
    canonical-eight key; +lines: the modelled LIBS lines summed in (LINE_TOL against the records' four strongest lines);
    elements / +elements: the candidates restricted to the species whose LIBS element set is the true one, ties split.
    The element-restricted rows are the ceiling for a reader that gets the element set right (p26: 0.99)."""
    import numpy as np
    import probe_resolution as pr

    trained, _, _ = pl.load(records)
    by = {r.species: r for r in trained}
    canon, real, _ = cv.load_spectra()
    lib = pr.Library(records, spectra=canon)
    elements = {}
    for r in json.load(open(records))["trained"] + json.load(open(records))["untouched"]:
        elements[r["species"]] = cx.record_elements(cx.XmlRecord(**r))
    _, R = px.groups(records)
    acc: dict[str, list[float]] = collections.defaultdict(list)
    for sp in R:
        pk = [tuple(x) for x in real[sp]["peaks"]]
        b4, b8 = _ranked4(pk), [p for p, _ in sv.strongest(pk, 8)]
        lp, _ = cr.libs_draw(by[sp], "modality", sp)
        lines = [nm for nm, _ in lp]
        same = np.array([elements[n] == elements[sp] for n in lib.names])
        acc["bands4"].append(lib.top1(sp, b4))
        acc["bands8"].append(lib.top1(sp, b8, k=8))
        acc["lines"].append(lib.top1(sp, lines=lines))
        acc["bands4+lines"].append(lib.top1(sp, b4, lines))
        acc["bands8+lines"].append(lib.top1(sp, b8, lines, k=8))
        acc["elements"].append(lib.top1(sp, allowed=same))
        acc["bands4+elements"].append(lib.top1(sp, b4, allowed=same))
        acc["bands8+elements"].append(lib.top1(sp, b8, k=8, allowed=same))
        acc["bands8+lines+elements"].append(lib.top1(sp, b8, lines, k=8, allowed=same))
    return {k: _m(v) for k, v in acc.items()}


def libs_only_head(peaks, t: int) -> str:
    return "<sample>\n" + cx.libs_peaks_block(peaks, t, digits=True) + "\n"


def bare_libs_block(nms: list[float]) -> str:
    """A paper's LIBS lines, no intensities, no temperature (untrained shape)."""
    return "<libs>" + "".join(f"<peak>{cx.digit_str(f'{nm:.2f}')}</peak>" for nm in sorted(nms)) + "</libs>"


def set_a(records: str, xml1_only: bool) -> list[dict]:
    trained, _, _ = pl.load(records)
    by = {r.species: r for r in trained}
    _, real, _ = cv.load_spectra()
    _, R = px.groups(records)
    jobs = []
    for sp in R:
        rec = by[sp]
        pk = [tuple(x) for x in real[sp]["peaks"]]
        lp, t = cr.libs_draw(rec, "modality", sp)
        els = cx.record_elements(rec)
        base = {"set": "A", "species": sp, "gold": [sp], "temperature_k": t}
        if not xml1_only:
            top8 = sv.strongest(pk, 8)
            s = px._sample(top8, [frozenset({0})] * len(top8), [(sp, els)], rel=True, kind="real")
            jobs.append({**base, "schema": "xml2", "cond": "raman", "prompt": px.prompt_for(s)})
            jobs.append({**base, "schema": "xml2", "cond": "libs", "prompt": fim_wrap(libs_only_head(lp, t), "", "\n</sample>", "psm")})
            s.libs = (lp, t)
            jobs.append({**base, "schema": "xml2", "cond": "both", "prompt": px.prompt_for(s)})
        r4 = dataclasses.replace(rec, bands=_ranked4(pk))
        jobs.append({**base, "schema": "xml1", "cond": "bands",
                     "prompt": pl._prompt(cx.stripped_record(r4, {"bands"}, "name", raman_resolution=1, digits=True))})  # fmt: skip
        jobs.append({**base, "schema": "xml1", "cond": "bands+lines",
                     "prompt": pl._prompt(cx.stripped_record(r4, {"bands", "lines"}, "name", raman_resolution=1, digits=True,
                                                             libs_peaks=lp, libs_temperature=t))})  # fmt: skip
        jobs.append({**base, "schema": "xml1", "cond": "elements", "prompt": pl._prompt(cx.stripped_record(r4, {"elements"}, "name", digits=True))})
        jobs.append({**base, "schema": "xml1", "cond": "bands+elements",
                     "prompt": pl._prompt(cx.stripped_record(r4, {"bands", "elements"}, "name", raman_resolution=1, digits=True))})  # fmt: skip
        jobs.append({**base, "schema": "xml1", "cond": "chained:step1", "elements_gold": els,
                     "prompt": pl._prompt(cx.stripped_record(rec, {"lines"}, "elements", digits=True, libs_peaks=lp, libs_temperature=t)),
                     "r4_bands": r4.bands})  # fmt: skip
    return jobs


def set_b(records: str) -> list[dict]:
    recs = json.load(open(records))
    names = {r["species"].lower(): r["species"] for g in ("trained", "untouched") for r in recs[g]}
    classes = json.load(open(CLASSES)) if os.path.exists(CLASSES) else {}
    phases_of = {}
    for x in open(os.path.join(PACK_CHECK, "results.jsonl")):
        r = json.loads(x)
        if r.get("ok"):
            for s in r["reply"].get("samples") or []:
                if isinstance(s, dict) and s.get("sample"):
                    phases_of[(r["paper_key"], str(s["sample"]))] = [str(p) for p in s.get("phases") or []]
    jobs = []
    for f in sorted(os.listdir(DATASET)):
        if not f.endswith(".json"):
            continue
        try:
            p = json.load(open(os.path.join(DATASET, f)))
        except ValueError:
            continue
        d = p.get("data") or {}
        lines = [e for e in d.get("emission_line_nm") or [] if isinstance(e, dict) and e.get("element")]
        raman = [e for e in d.get("raman_peak_wavenumber_cm-1") or [] if isinstance(e, dict)]
        if not lines or not raman:
            continue
        key = p.get("paper_key") or f[:-5]
        by_l = collections.defaultdict(list)
        for e in lines:
            try:
                by_l[str(e.get("sample", ""))].append(float(e.get("wavelength_nm")))
            except (TypeError, ValueError):
                continue
        for sid, nms in by_l.items():
            phases = phases_of.get((key, sid))
            bands = sorted({int(round(float(e.get("peak_cm-1", e.get("wavenumber_cm-1", 0)) or 0))) for e in raman if str(e.get("sample", "")) == sid})
            bands = [b for b in bands if b > 0]
            if not sid or not phases or len(bands) < 2 or len(nms) < 1:
                continue
            targets = set()
            for ph in phases:
                if ph.lower() in names:
                    targets.add(names[ph.lower()])
                targets.update(classes.get(ph, {}).get("maps_to") or [])
            s = x2.Sample([(b, 1.0, frozenset()) for b in bands], 1, False, [(ph, "") for ph in phases], None, "pack")
            head = x2.head(s)
            base = {"set": "B", "paper_key": key, "sample": sid, "phases": phases, "gold": sorted(targets), "schema": "xml2",
                    "n_lines": len(nms), "n_bands": len(bands)}  # fmt: skip
            jobs.append({**base, "cond": "raman", "prompt": fim_wrap(head, "", "\n</sample>", "psm")})
            jobs.append({**base, "cond": "libs", "prompt": fim_wrap("<sample>\n" + bare_libs_block(nms) + "\n", "", "\n</sample>", "psm")})
            jobs.append({**base, "cond": "both", "prompt": fim_wrap(head + bare_libs_block(nms) + "\n", "", "\n</sample>", "psm")})
    return jobs


def run(args) -> int:
    import probe_chains as pc

    jobs = set_a(args.records, args.xml1_only) + ([] if args.xml1_only else set_b(args.records))
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"{len(jobs)} prompts: {dict(collections.Counter((j['set'], j['schema'], j['cond']) for j in jobs))}", flush=True)
    t0 = time.time()
    step1 = [j for j in jobs if j["cond"] == "chained:step1"]
    others = [j for j in jobs if j["cond"] != "chained:step1"]
    # an xml2 phase line (eight bands, elements, a name) runs past 64 tokens: probe_xml2's 256 for the chain, 24 for a name
    x2j = [j for j in others if j["schema"] == "xml2"]
    x1j = [j for j in others if j["schema"] == "xml1"]
    gens = dict(zip(map(id, x2j), pc.generate(args.model, [j["prompt"] for j in x2j], args.device, 256))) if x2j else {}
    gens.update(zip(map(id, x1j), pc.generate(args.model, [j["prompt"] for j in x1j], args.device, 24)))
    rows = []
    for j in others:
        g = gens[id(j)]
        pred = [p["species"] for p in px.parse_phases(g)] if j["schema"] == "xml2" else [pc.extract(g, "xml", "name")]
        hit = lambda p, t: pc.score("name", p, {"name": t}) == "HIT"  # noqa: E731
        row = {k: v for k, v in j.items() if k != "prompt"}
        row.update(model=args.label, pred=pred, first_ok=bool(pred) and any(hit(pred[0], t) for t in j["gold"]),
                   any_ok=any(hit(p, t) for p in pred for t in j["gold"]), raw=g[:300])  # fmt: skip
        rows.append(row)
    if step1:
        import probe_libs as pl_

        gens1 = pc.generate(args.model, [j["prompt"] for j in step1], args.device, 48)
        prompts2 = []
        for j, g in zip(step1, gens1):
            els = " ".join(sorted(pl_.element_set(g)))
            j["elements_pred"] = els
            rec = cx.XmlRecord(j["species"], "", "", j["r4_bands"], "", [], [{"element": e} for e in els.split()])
            prompts2.append(pl._prompt(cx.stripped_record(rec, {"bands", "elements"}, "name", raman_resolution=1, digits=True)))
        for j, g in zip(step1, pc.generate(args.model, prompts2, args.device, 24)):
            ans = pc.extract(g, "xml", "name")
            rows.append({**{k: v for k, v in j.items() if k not in ("prompt", "r4_bands")}, "cond": "chained", "model": args.label, "pred": [ans],
                         "elements_ok": j["elements_pred"] == j["elements_gold"],
                         "first_ok": pc.score("name", ans, {"name": j["species"]}) == "HIT", "any_ok": pc.score("name", ans, {"name": j["species"]}) == "HIT"})  # fmt: skip
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{time.time() - t0:.0f}s] {len(rows)} rows -> {args.out}")
    print(report([args.out]))
    return 0


def _m(xs) -> float:
    xs = list(xs)
    return statistics.fmean(xs) if xs else float("nan")


ORDER_A = (("xml2", "raman"), ("xml2", "libs"), ("xml2", "both"), ("xml1", "bands"), ("xml1", "bands+lines"), ("xml1", "elements"),
           ("xml1", "bands+elements"), ("xml1", "chained"))  # fmt: skip


def report(paths: list[str], records: str | None = None) -> str:
    rows = [json.loads(x) for p in paths for x in open(p)]
    models = list(dict.fromkeys(r["model"] for r in rows))
    ceil = ceilings(records) if records else {}
    L = ["### predictions from real data: Raman alone, LIBS alone, both", "",
         "Set A: 100 held-out real re-measurements; the LIBS block is MODELLED (NIST lines, measured form, drawn T). "
         "Untrained shapes: xml2 libs (no raman block), xml1 elements (no bands).", ""]  # fmt: skip
    if ceil:
        L += ["The matcher column is probe_resolution's zero-parameter peak matcher on the same inputs: bands on the records' key "
              "(strongest four) or the canonical-eight key (strongest eight); +lines sums the modelled LIBS lines against the records' "
              "four strongest lines; +elements restricts the candidates to the species with the true LIBS element set (ties split). "
              "Other matcher rows: " + ", ".join(f"{k} {v:.2f}" for k, v in ceil.items() if k not in CEILING_OF.values()) + ".", ""]  # fmt: skip
    L += ["| set A | " + " | ".join(models) + (" | matcher |" if ceil else " |"), "|---|" + "---|" * (len(models) + bool(ceil))]
    for schema, cond in ORDER_A:
        cells = []
        for m in models:
            rs = [r for r in rows if r["model"] == m and r["set"] == "A" and r["schema"] == schema and r["cond"] == cond]
            cells.append(f"{_m(r['first_ok'] for r in rs):.2f} (n={len(rs)})" if rs else "—")
        if ceil:
            cells.append(f"{ceil[CEILING_OF[(schema, cond)]]:.2f} ({CEILING_OF[(schema, cond)]})")
        L.append(f"| {schema} · {cond} | " + " | ".join(cells) + " |")
    ch = [r for r in rows if r["set"] == "A" and r["cond"] == "chained"]
    if ch:
        L.append("| xml1 · chained, step 1 element set exact | " + " | ".join(f"{_m(r['elements_ok'] for r in ch if r['model'] == m):.2f}" if any(r['model'] == m for r in ch) else "—" for m in models) + " |")
    b = [r for r in rows if r["set"] == "B"]
    if b:
        L += ["", f"Set B: {len({(r['paper_key'], r['sample']) for r in b})} real pack samples with Raman peaks and LIBS lines on one sample id "
                  "(no intensities; LIBS lines unverified). Any of the sample's phases named:", "",
              "| set B (xml2) | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]  # fmt: skip
        for cond in ("raman", "libs", "both"):
            cells = []
            for m in models:
                rs = [r for r in b if r["model"] == m and r["cond"] == cond]
                cells.append(f"{_m(r['any_ok'] for r in rs):.2f} (n={len(rs)}; phases written {_m(len(r['pred']) for r in rs):.1f})" if rs else "—")
            L.append(f"| {cond} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--label")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--records", default=pl.RECORDS)
    ap.add_argument("--xml1-only", action="store_true", help="a single-mineral model: the xml1 conditions of set A only")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--name-first", action="store_true", help="xml3 (§26c): the model writes the element reading, then name-first phases")
    a = ap.parse_args()
    if a.name_first:
        x2.NAME_FIRST = x2.GROUP_REL = True
    if a.report:
        print(report(a.report, a.records))
        return 0
    if not (a.model and a.label and a.out):
        ap.error("--model, --label and --out (or --report)")
    return run(a)


if __name__ == "__main__":
    raise SystemExit(main())
