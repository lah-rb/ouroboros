#!/usr/bin/env python3
"""The demo's sample probes: §26's multi-phase samples (xml2) for the "Sample → phases" and "Sort the bands" tabs
(operator, 2026-10-27: "the current state of multi-mineral handling and sorting"; rock venv).

Every sample is built by the same code the corpus and the §26b probes use (corpus_xml2.head / phase_line,
probe_xml2.prompt_for, probe_sort.mixture / forced_prompt), so the page shows the model exactly what training did
(including, since 2026-10-27, corpus_xml2.GROUP_REL: p26b's corpora were built --rel-in-group, so a gold phase line
given before a forced group carries each band's intensity when the sample shows them; the first build left them out):

  single      the canonical strongest six bands of a canned species, with intensities (probe_xml2's exact single)
  impurity    a measured-like reading of a canned species with one or two impurity bands (probe_sort's singles)
  single+libs the same with the measured LIBS block beside the Raman block
  libs_only   the LIBS block alone (§26b's L6: the field's LIBS-only hand-over)
  mix         two canned species, 75 / 25 and 50 / 50 by share x brightness (probe_sort.mixture): the merged
              strongest eight bands, each owned by one phase or both; 50 / 50 also with a LIBS block
  paper       a real two-phase sample from a corpus paper, its peaks assigned to phases by the paper (the §26
              held-out set real_multiphase.json), no intensities

Two probes per sample: the CHAIN (the observed blocks -> every phase line and the end of the sample; the model
decides how many phases) and, for each phase k, the FORCED GROUP (the sample plus the gold phases before k, then
"<phase>": the model writes phase k's bands and elements). LIBS-only samples get the chain only.

Writes sample_probes.json {meta, samples: [{id, kind, title, head, observed: [[band, rel, owners]], show_rel,
grid, phases: [{species, elements, bands, line}], libs, source}], probes: [{id, sample, pair, k, prompt,
max_new, stop}]}. page/probe_lib.js rebuilds every prompt from `head` and the phase lines; test_probe_lib.js
checks it; precompute.py runs them (demo_scoring.judge_sample scores them).

  cd dev/rock_olmo && ./.venv/bin/python candle_demo/build_sample_probes.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml_resolution as cr  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
import probe_libs as pl  # noqa: E402
import probe_mixtures as pm  # noqa: E402
import probe_sort as ps  # noqa: E402
import probe_xml2 as px  # noqa: E402
import synth_variance as sv  # noqa: E402
from demo_scoring import DEMO_RECORDS, use_records  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

x2.GROUP_REL = True  # the trained rendering (--rel-in-group): a phase line's bands carry their intensities
OUT = os.path.join(HERE, "sample_probes.json")
REAL_MULTIPHASE = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2tb/real_multiphase.json")
PAIRS = {"sample>phases": ("the observed blocks → every phase, strongest first", 256, ["</sample>"]),
         "sample>group": ("the sample and the phases before it → this phase's bands and elements", 128, ["</phase>", "\n"])}
SINGLES = ["Calcite", "Quartz", "Gypsum", "Pyrite"]
IMPURITY = ["Calcite", "Hematite", "Diopside"]
SINGLE_LIBS = ["Hematite", "Baryte"]
LIBS_ONLY = ["Calcite", "Pyrite", "Anatase"]
MIXES = [("Calcite", "Quartz"), ("Hematite", "Quartz"), ("Gypsum", "Calcite"), ("Pyrite", "Quartz"), ("Anatase", "Rutile"),
         ("Diopside", "Calcite"), ("Baryte", "Calcite")]
SHARES = (0.75, 0.5)
MIX_LIBS = [("Calcite", "Quartz"), ("Hematite", "Quartz")]
#: (paper key, sample) of the real two-phase samples shown: both phases trained, every band assigned by the paper
PAPERS = [("doi_10.1002_jrs.5941", "Room 28"), ("doi_10.1016_j.microc.2019.104404", "sublayer 80 µm"),
          ("doi_10.11606_d.46.2005.tde-23052007-112206", "1110T"), ("doi_10.1016_j.sab.2019.105687", "Hematite"),
          ("doi_10.1063_5.0157623", "Beryl Wadi Ghazala")]


def group_prompt(s: x2.Sample, k: int) -> str:
    """The forced group of phase k: the sample, the gold phase lines before k, then <phase> (probe_sort.forced_prompt
    for k = 1; k = 0 is the first phase, the free generation's first decision)."""
    return fim_wrap(x2.head(s) + "".join(x2.phase_line(s, i) + "\n" for i in range(k)) + "<phase>", "", "</phase>\n</sample>", "psm")


def entry(sid: str, kind: str, title: str, s: x2.Sample, *, source: str | None = None, note: str = "") -> dict:
    phases = [{"species": sp, "elements": el, "bands": sorted(b for b, _, o in s.bands if i in o), "line": x2.phase_line(s, i)}
              for i, (sp, el) in enumerate(s.phases)]
    out = {"id": sid, "kind": kind, "title": title, "head": x2.head(s), "show_rel": bool(s.show_rel), "grid": s.grid,
           "observed": [[b, round(r, 3), sorted(o)] for b, r, o in sorted(s.bands, key=lambda x: x[0])], "phases": phases,
           "libs": {"n": len(s.libs[0]), "temperature_k": s.libs[1]} if s.libs else None, "shares": s.meta.get("shares"),
           "source": source, "note": note}
    return out


def probes_for(e: dict, s: x2.Sample) -> list[dict]:
    label, max_new, stop = PAIRS["sample>phases"]
    out = [{"id": f"samples:{e['id']}:sample>phases", "sample": e["id"], "pair": "sample>phases", "k": None,
            "prompt": px.prompt_for(s), "max_new": max_new, "stop": stop}]
    if s.bands:  # a LIBS-only sample's group is its elements: the chain says it
        label, max_new, stop = PAIRS["sample>group"]
        for k in range(len(s.phases)):
            out.append({"id": f"samples:{e['id']}:sample>group:{k}", "sample": e["id"], "pair": "sample>group", "k": k,
                        "prompt": group_prompt(s, k), "max_new": max_new, "stop": stop})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", default=DEMO_RECORDS)
    ap.add_argument("--real-multiphase", default=REAL_MULTIPHASE)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    t0 = time.time()
    records = use_records(args.records)
    trained, _, _ = pl.load(records)
    by = {r.species: r for r in trained}
    canon, _, pool = cv.load_spectra()
    mpool, mpeaks, _ = pm.load_pool(records)
    samples, probes, skipped = [], [], []

    def add(sid, kind, title, s, **kw):
        e = entry(sid, kind, title, s, **kw)
        samples.append(e)
        probes.extend(probes_for(e, s))

    for sp in SINGLES:
        top6 = sv.strongest(canon[sp], 6)
        s = px._sample(top6, [frozenset({0})] * len(top6), [(sp, cx.record_elements(by[sp]))], rel=True, kind="single")
        add(f"single:{sp}", "single", f"{sp}, its six strongest bands", s, note="The canonical spectrum, intensities shown: the one-phase base case.")
    for sp in IMPURITY:
        for d in range(ps.DRAWS):
            s = x2.single_sample(by[sp], canon[sp], pool, "sort", d, exact=False, severity=(0.3, 0.6), libs=False)
            if any(not o for *_, o in s.bands):
                s.show_rel = True
                add(f"impurity:{sp}", "impurity", f"{sp}, a measured-like reading with an impurity", s,
                    note="A re-measurement on an instrument's grid, with a band no phase explains: the group should leave it out.")
                break
        else:
            skipped.append(f"impurity:{sp} (no draw with an impurity)")
    for sp in SINGLE_LIBS:
        top6 = sv.strongest(canon[sp], 6)
        s = px._sample(top6, [frozenset({0})] * len(top6), [(sp, cx.record_elements(by[sp]))], rel=True, kind="single")
        s.libs = (list(cr._peaks_at(by[sp].formula, cx.LIBS_T)), cx.LIBS_T)
        add(f"single+libs:{sp}", "single+libs", f"{sp}, bands and LIBS lines", s, note="Both blocks: the phase claims its bands and its elements.")
    for sp in LIBS_ONLY:
        s = x2.Sample([], 1, False, [(sp, cx.record_elements(by[sp]))], (list(cr._peaks_at(by[sp].formula, cx.LIBS_T)), cx.LIBS_T), "libs_only")
        add(f"libs_only:{sp}", "libs_only", f"{sp}, LIBS lines only", s, note="No Raman block at all (§26b's new row kind): the elements and the name come from the lines.")
    for a, b in MIXES:
        if a not in mpeaks or b not in mpeaks:
            skipped.append(f"mix:{a}+{b} (not in the mixture pool)")
            continue
        for share in SHARES:
            s = ps.mixture(by, mpeaks, a, b, share)
            maj, mnr = s.phases[0][0], s.phases[1][0]
            pct = int(round(100 * share)) if s.phases[0][0] == a else int(round(100 * (1 - share)))
            add(f"mix:{a}+{b}:{share}", "mix", f"{maj} {pct} % + {mnr} {100 - pct} %", s,
                note="Two canonical spectra merged by share × brightness, the strongest eight bands shown; a band both phases own is in both groups.")
            if share == 0.5 and (a, b) in MIX_LIBS:
                s2 = ps.mixture(by, mpeaks, a, b, share)
                s2.libs = (list(cr._peaks_at(by[a].formula + by[b].formula, cx.LIBS_T)), cx.LIBS_T)
                add(f"mix+libs:{a}+{b}:{share}", "mix+libs", f"{maj} {pct} % + {mnr} {100 - pct} %, with LIBS lines", s2,
                    note="The same even mixture with the LIBS lines of both formulas: each phase also claims its elements.")
    items = {(it["paper_key"], it["sample"]): it for it in json.load(open(args.real_multiphase))} if os.path.exists(args.real_multiphase) else {}
    for key, sample in PAPERS:
        it = items.get((key, sample))
        if not it or any(p not in by for p in it["phases"]):
            skipped.append(f"paper:{key}:{sample} (missing or a phase outside the records)")
            continue
        idx = {p: i for i, p in enumerate(it["phases"])}
        bands = sorted({(int(b), lab) for b, lab in it["bands"]})
        merged: dict[int, set] = {}
        for b, lab in bands:
            merged.setdefault(b, set()).add(idx[lab])
        s = x2.Sample([(b, 1.0, frozenset(o)) for b, o in sorted(merged.items())], 1, False, [(p, "") for p in it["phases"]], None, "realmix")
        add(f"paper:{key}:{sample}", "paper", f"{' + '.join(it['phases'])}, a paper's sample", s,
            source=f"{key.replace('doi_', 'doi:').replace('_', '/', 1)} · {sample}",
            note="A real sample from a corpus paper, its peaks assigned to phases by the paper; no intensities. Held out of training.")
    meta = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "records": records, "pairs": {k: v[0] for k, v in PAIRS.items()},
            "n_samples": len(samples), "n_probes": len(probes), "skipped": skipped, "rel_in_group": x2.GROUP_REL,
            "note": "corpus_xml2 / probe_xml2 / probe_sort build every sample; the chain and the forced groups as §26b probed them"}
    with open(args.out + ".tmp", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"meta": meta, "samples": samples, "probes": probes}, fh, ensure_ascii=False, indent=1)
    os.replace(args.out + ".tmp", args.out)
    kinds = {}
    for e in samples:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    print(f"[{time.time() - t0:.0f}s] wrote {args.out}: {len(samples)} samples {kinds}, {len(probes)} probes; skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
