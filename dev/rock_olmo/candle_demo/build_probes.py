#!/usr/bin/env python3
"""Canned probes for the candle demo (rock venv).

Writes probes.json (the canned probe source that build_page.py inlines into the page): a
fixed set of forward and backward probes on well-known trained species, with the token ids
the probes feed. The record pairs (formula -> name, name -> formula, name -> bands) are
byte-identical to the §22l probe prompts (corpus_xml.stripped_record / render_record +
fim_wrap, PSM). Since 2026-10-27 the spectrum pairs are asked in §26's SAMPLE syntax (xml2,
the form p26b trained on; the <top> / <next> record form before that):

  bands>name         the lookup (corpus_xml2's x2:lookup row): one phase's group -- the six
                     strongest canonical bands, position-sorted, each with its relative
                     intensity -- then <species> to fill. p26b names the T-60 at 57 / 60 this
                     way (59 in the record form; 53 with four bands; 48 without intensities).
  bands+lines>name   the chain (probe_xml2.prompt_for): the sample's observed Raman block
                     (the same six bands) and its LIBS block in §23f's measured form, then
                     the model writes the phase -- the bands and elements it claims, then the
                     name -- and closes the sample. 59 / 60 on the T-60 (59 in the record form).
  raman>name         the chain from the Raman block alone (the cue set's first condition,
                     build_cue_probes.py): 42 / 60 on the T-60 -- the name step after the
                     model's own group is §26b's open problem (H2), not the group (all 60 right).
  name>bands         keeps the record form: the sample syntax has no row that asks for a
                     spectrum from a name, and p26b writes none when asked (0 / 60 in three
                     spellings, 2026-10-27).

--reference adds the bf16 reference generations of the 2026-09 models (probe_chains.generate:
HF transformers, greedy); precompute.py is the reference since 2026-10-20, so the default is
none.

Also writes validation.json: the §22l T group (60 seeded species) on the three demo
pairs, so the quantized candle build can be checked on identical prompts (`spectra-demo
run`, check_quant.py --responses).

--records (default demo_scoring.DEMO_RECORDS, p23f's §23f record file) is the record file
the probes are built from: the formula spelling, the bands, and since 2026-10-27 the LIBS
lines in §23f's MEASURED form (every element's lines at LIBS_T, unlabeled, wavelength
order) for bands + lines → name, with name → formula allowed 64 new tokens (24 cut the long
formulas). The research T-60 file (bench/notation/validation_respelled.json) keeps 24.

Importing this module has no side effects beyond the imports (precompute.py and
check_quant.py import `judge` and `PAIRS` from it).

  cd dev/rock_olmo && ./.venv/bin/python candle_demo/build_probes.py
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from transformers import AutoTokenizer  # noqa: E402

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml_variation as cv  # noqa: E402
import probe_chains as pc  # noqa: E402
import probe_pairs as pp  # noqa: E402
import probe_xml2 as px  # noqa: E402
import synth_variance as sv  # noqa: E402
from demo_scoring import DEMO_RECORDS, answer_name, use_records  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402
from probe_scoring import score as score_fill  # noqa: E402

x2.GROUP_REL = True  # p26b's corpora were built --rel-in-group: a group's bands carry their intensities

TOKENIZER = os.path.expanduser("~/models/OLMo-2-0425-1B")  # every rock-olmo checkpoint keeps the base tokenizer
MODELS = {  # --reference only: the 2026-09 pair the first page compared
    "base": os.path.expanduser("~/models/OLMo-2-0425-1B"),
    "v3l": os.path.expanduser("~/models/olmo2-1b-spectra-full/v3_stage2l/final"),
}
# Two polymorph pairs first: the same formula, different spectra.
SPECIES = ["Calcite", "Aragonite", "Anatase", "Rutile", "Quartz", "Gypsum", "Hematite", "Baryte", "Pyrite", "Diopside"]
T_SEED = 20260922  # probe_resolution --seed default: the §22j-§22l T group

#: pair -> (direction, label, target, max_new, stop strings for the live server)
PAIRS = {
    "bands>name": ("backward", "Raman bands → name", "name", 24, ["</species>", "\n"]),  # the xml2 lookup (2026-10-27)
    "bands+lines>name": ("backward", "Raman bands + LIBS lines → name", "name", 256, ["</sample>"]),  # the xml2 chain, both blocks
    "raman>name": ("backward", "Raman block → phase", "name", 256, ["</sample>"]),  # the xml2 chain, the Raman block alone (the cue set)
    "formula>name": ("backward", "Formula → name", "name", 24, ['"', "\n"]),
    "name>formula": ("forward", "Name → formula", "formula", 64, ['"', "\n"]),  # 24 until 2026-10-27: it cut the long formulas
    "name>bands": ("forward", "Name → strongest Raman bands", "bands", 48, ["</raman>", "\n"]),
}
CANNED_PAIRS = ("bands>name", "bands+lines>name", "formula>name", "name>formula", "name>bands")
VALIDATION_PAIRS = ("bands>name", "name>formula", "name>bands")
K_BANDS = 6  # the sample forms show a species' six strongest bands (the sample tab's singles; K_SINGLE is 4-8)
BLANK_MARK = "▢"
#: name -> bands shows the laser (the record's laser_nm) only when True; the demo asks without it (2026-10-27). The
#: research T-60 file (bench/notation) was built with it and keeps it.
LASER_IN_NAME_TO_BANDS = False


def exact_peaks(full: cx.XmlRecord) -> list[tuple[float, float]]:
    """Every element's lines at LIBS_T with their within-element intensity, as probe_libs.exact_peaks reads them."""
    return [(nm, rel) for g in full.libs_groups for nm, rel, _ in g["lines"]]


def peaks_for_page(full: cx.XmlRecord) -> list[list[str]]:
    """[[wavelength, rel], ...] in the measured block's order and spelling (corpus_xml.libs_peaks_block), so
    page/probe_lib.js rebuilds the block byte for byte without reimplementing the rounding."""
    return [[f"{nm:.2f}", cx.rel_str(rel)] for nm, rel in sorted(exact_peaks(full))]


_CANON: dict | None = None


def canonical() -> dict:
    """{species: [(position, intensity)]}: the canonical spectra the xml2 samples are drawn from (corpus_xml_variation)."""
    global _CANON
    if _CANON is None:
        _CANON = cv.load_spectra()[0]
    return _CANON


def single(sp: str, full: cx.XmlRecord, *, libs: bool = False) -> x2.Sample:
    """The species as a one-phase xml2 sample: its K_BANDS strongest canonical bands with intensities (probe_xml2's
    exact single; the sample tab's singles), with the record's LIBS lines at LIBS_T as the observed LIBS block when
    `libs`. Needs the record's libs_groups (§23f's record file) for the elements the phase claims."""
    if not full.libs_groups:
        raise ValueError(f"{sp}: the record carries no libs_groups (a record file from before §23f); the sample forms need them")
    top = sv.strongest(canonical()[sp], K_BANDS)
    return px._sample(top, [frozenset({0})] * len(top), [(sp, cx.record_elements(full))], rel=True,
                      libs=(list(exact_peaks(full)), cx.LIBS_T) if libs else None, kind="single")


def bands_rel(s: x2.Sample) -> list[list[int]]:
    """[[position, intensity 1-100], ...] position-sorted, as corpus_xml2._band writes them, so page/probe_lib.js
    rebuilds the blocks byte for byte."""
    return [[b, max(1, int(round(100 * r)))] for b, r, _ in sorted(s.bands, key=lambda x: x[0])]


def record_text(pair: str, g: dict, full: cx.XmlRecord) -> tuple[str, str]:
    """(prefix, suffix) of the record around the one blank: the sample syntax for the spectrum -> name pairs (see the
    module docstring), §22l's stripped record for the rest."""
    rec = pp._rec(g)
    if pair == "bands>name":  # the lookup: "<sample>\n<phase>" + group + "<species>" ... (corpus_xml2.rows_for_sample, lookup=True)
        return "<sample>\n<phase>" + x2.group(single(g["name"], full), 0) + "<species>", "</species></phase>\n</sample>"
    elif pair in ("bands+lines>name", "raman>name"):  # the chain: the observed blocks, then the phases (probe_xml2.prompt_for)
        return x2.head(single(g["name"], full, libs=pair == "bands+lines>name")), "\n</sample>"
    elif pair == "formula>name":
        text = cx.stripped_record(rec, {"formula"}, "name")
    elif pair == "name>formula":
        text = cx.stripped_record(rec, {"name"}, "formula")
    elif pair == "name>bands":  # probe_xml_fill: raman blank, raman_only, held-out attribute order
        pre, _, suf = cx.blank(cx.render_record(full, cx.PROBE_PERM, "raman_only"), "raman")
        if not LASER_IN_NAME_TO_BANDS:
            # The laser is a stretch for a natural query (operator, 2026-10-27). The resolution header the stripped
            # records carry says nothing about the instrument; p26b scores the same with it as with the laser (T-60
            # 60 / 60 published, 57 strict), while a bare <raman> loses three and drifts to the sample schema twice.
            pre = re.sub(r' laser_nm="[^"]*"', ' resolution_cm1="1"', pre)
        return pre, suf
    else:
        raise ValueError(pair)
    pre, suf = text.split(cx.BLANK)
    return pre, suf


def judge(pair: str, gen: str, g: dict) -> tuple[str, str]:
    """(extracted answer, HIT / NEAR / MISS) with the probes' own rules."""
    target = PAIRS[pair][2]
    if target == "bands":
        ans = gen.lstrip().split("\n", 1)[0].strip()
        return ans, "HIT" if score_fill("bands", {"bands": [float(b) for b in g["bands"][:3]]}, gen) else "MISS"
    ans = answer_name(gen) if target == "name" else pc.extract(gen, "xml", target)  # a lookup or chain answer, or the record's
    return ans, pc.score(target, ans, g)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", default=DEMO_RECORDS, help="the record file the probes are built from (default: the demo's, "
                    "demo_scoring.DEMO_RECORDS)")
    ap.add_argument("--reference", action="store_true", help="also store the 2026-09 models' bf16 generations (GPU; needs both)")
    ap.add_argument("--out-dir", default=HERE, help="where probes.json and validation.json go (default: here)")
    args = ap.parse_args()
    t0 = time.time()
    use_records(args.records)
    recs = {r["species"]: cx.XmlRecord(**r) for r in json.load(open(pc.RECORDS))["trained"]}
    tok = AutoTokenizer.from_pretrained(TOKENIZER)

    def build(species: list[str], pairs: list[str]) -> list[dict]:
        out = []
        for sp in species:
            g = pc.load_gold(sp)
            assert g["xml_group"] == "trained", (sp, g["xml_group"])
            for pair in pairs:
                direction, label, target, max_new, stop = PAIRS[pair]
                pre, suf = record_text(pair, g, recs[sp])
                prompt = fim_wrap(pre, "", suf, "psm")
                gold = {"name": g["name"], "formula": g["formula"], "bands": cx.raman_inner(g["bands"])}[target]
                out.append({"id": f"{sp}:{pair}", "species": sp, "pair": pair, "direction": direction, "label": label,
                            "target": target, "record": pre + BLANK_MARK + suf, "prompt": prompt, "ids": tok(prompt)["input_ids"],
                            "max_new": max_new, "stop": stop, "gold": gold, "gold_rec": g})
        return out

    def reference(jobs: list[dict], model: str) -> None:
        for max_new in sorted({j["max_new"] for j in jobs}):
            sub = [j for j in jobs if j["max_new"] == max_new]
            gens = pc.generate(MODELS[model], [j["prompt"] for j in sub], "cuda:0", max_new)
            for j, gen in zip(sub, gens):
                ans, status = judge(j["pair"], gen, j["gold_rec"])
                j.setdefault("reference", {})[model] = {"text": gen, "answer": ans, "status": status}

    probes = build(SPECIES, list(CANNED_PAIRS))
    val = build(pp.sample_species({"T": 60, "V": 0, "U": 0}, T_SEED)["T"], list(VALIDATION_PAIRS))
    if args.reference:
        for m in MODELS:
            reference(probes, m)
        reference(val, "v3l")

    measured = all(recs[sp].libs_groups for sp in SPECIES)
    species = [{"name": sp, "formula": recs[sp].formula, "system": recs[sp].system, "bands": recs[sp].bands,
                "bands_rel": bands_rel(single(sp, recs[sp])),  # the sample forms' six bands with intensities, position-sorted
                "lines": recs[sp].libs, "laser_nm": recs[sp].laser_nm,
                **({"peaks": peaks_for_page(recs[sp]), "temperature_k": cx.LIBS_T} if recs[sp].libs_groups else {})} for sp in SPECIES]
    meta = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "records": pc.RECORDS,
        "libs_form": "measured: every element's lines at LIBS_T, unlabeled, wavelength order (§23f)" if measured else "legacy: the four strongest lines",
        "raman_form": f"xml2 (§26, 2026-10-27): bands -> name is the lookup (one phase's group: the {K_BANDS} strongest canonical bands, "
                      "position-sorted, with intensities; then <species>), bands + lines -> name the chain (the sample's Raman and "
                      "LIBS blocks -> the phase the model writes); name -> bands keeps the record form",
        "models": {"base": {"label": "OLMo 2 1B base", "path": MODELS["base"]},
                   "v3l": {"label": "v3l fine-tune", "path": MODELS["v3l"]}},
        "reference_runtime": "HF transformers, bf16, CUDA, greedy",
        # PROCEDURE §22l, trained species, canonical (exact) values
        "published": {"bands>name": 0.89, "name>formula": 0.79, "name>bands": 0.921},
    }
    for path, rows in (("probes.json", probes), ("validation.json", val)):
        for r in rows:
            r.pop("gold_rec")
        doc = {"meta": meta, "species": species, "probes": rows} if path == "probes.json" else {"meta": meta, "probes": rows}
        out = os.path.join(args.out_dir, path)
        with open(out + ".tmp", "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
        os.replace(out + ".tmp", out)
    for rows, name in ((probes, "canned"), (val, "validation T-60")):
        for m in MODELS:
            st = [r["reference"][m]["status"] for r in rows if m in r.get("reference", {})]
            if st:
                by = {}
                for r in rows:
                    if m in r.get("reference", {}):
                        by.setdefault(r["pair"], []).append(r["reference"][m]["status"] == "HIT")
                print(f"{name} {m}: " + ", ".join(f"{p} {sum(v)}/{len(v)}" for p, v in by.items()))
    print(f"[{time.time() - t0:.0f}s] wrote probes.json ({len(probes)}) and validation.json ({len(val)}) in {args.out_dir}; "
          f"records {pc.RECORDS}; LIBS {'measured' if measured else 'legacy'} form; the spectrum -> name pairs in the sample syntax "
          f"({K_BANDS} bands with intensities), name -> bands in the record form")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
