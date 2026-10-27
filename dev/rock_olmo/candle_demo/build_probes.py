#!/usr/bin/env python3
"""Canned probes for the candle demo (rock venv).

Writes probes.json (the canned probe source that build_page.py inlines into the page): a
fixed set of forward and backward probes on well-known trained species, byte-identical to
the §22l probe prompts (corpus_xml.stripped_record / render_record + fim_wrap, PSM), with
the token ids the probes feed. --reference adds the bf16 reference generations of the
2026-09 models (probe_chains.generate: HF transformers, greedy); precompute.py is the
reference since 2026-10-20, so the default is none.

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
import probe_chains as pc  # noqa: E402
import probe_pairs as pp  # noqa: E402
from demo_scoring import DEMO_RECORDS, use_records  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402
from probe_scoring import score as score_fill  # noqa: E402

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
    "bands>name": ("backward", "Raman bands → name", "name", 24, ['"', "\n"]),
    "bands+lines>name": ("backward", "Raman bands + LIBS lines → name", "name", 24, ['"', "\n"]),
    "formula>name": ("backward", "Formula → name", "name", 24, ['"', "\n"]),
    "name>formula": ("forward", "Name → formula", "formula", 64, ['"', "\n"]),  # 24 until 2026-10-27: it cut the long formulas
    "name>bands": ("forward", "Name → strongest Raman bands", "bands", 48, ["</raman>", "\n"]),
}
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


def record_text(pair: str, g: dict, full: cx.XmlRecord) -> tuple[str, str]:
    """(prefix, suffix) of the record around the one blank, as §22l probed it."""
    rec = pp._rec(g)
    if pair == "bands>name":
        text = cx.stripped_record(rec, {"bands"}, "name", raman_resolution=1, digits=True)
    elif pair == "bands+lines>name":
        if full.libs_groups:  # §23f's measured form (probe_libs.route_text "bands+lines"); the legacy four lines otherwise
            text = cx.stripped_record(rec, {"bands", "lines"}, "name", raman_resolution=1, digits=True,
                                      libs_peaks=exact_peaks(full), libs_temperature=cx.LIBS_T)
        else:
            text = cx.stripped_record(rec, {"bands", "lines"}, "name", raman_resolution=1, digits=True)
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
    ans = pc.extract(gen, "xml", target)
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

    probes = build(SPECIES, list(PAIRS))
    val = build(pp.sample_species({"T": 60, "V": 0, "U": 0}, T_SEED)["T"], ["bands>name", "name>formula", "name>bands"])
    if args.reference:
        for m in MODELS:
            reference(probes, m)
        reference(val, "v3l")

    measured = all(recs[sp].libs_groups for sp in SPECIES)
    species = [{"name": sp, "formula": recs[sp].formula, "system": recs[sp].system, "bands": recs[sp].bands,
                "lines": recs[sp].libs, "laser_nm": recs[sp].laser_nm,
                **({"peaks": peaks_for_page(recs[sp]), "temperature_k": cx.LIBS_T} if recs[sp].libs_groups else {})} for sp in SPECIES]
    meta = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "records": pc.RECORDS,
        "libs_form": "measured: every element's lines at LIBS_T, unlabeled, wavelength order (§23f)" if measured else "legacy: the four strongest lines",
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
          f"records {pc.RECORDS}; LIBS {'measured' if measured else 'legacy'} form")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
