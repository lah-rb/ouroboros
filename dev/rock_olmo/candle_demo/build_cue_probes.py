#!/usr/bin/env python3
"""The cue-comparison probe set: bands alone vs bands + LIBS lines, every trained species (rock venv).

For every trained species of the §22 XML records (probe_chains.RECORDS "trained", less the 19
held-out val species -- exactly what probe_chains.load_gold labels "trained": 1666 species, the
set the c7 stage-2 anneal trains) that has the 4 Raman bands and >= 4 LIBS lines the record
needs, two probes, byte-identical to the canned ones (build_probes.record_text + fim_wrap, PSM,
max_new 24):

  cues:<Species>:bands>name        <raman> only
  cues:<Species>:bands+lines>name  <raman> + <libs>

Writes cue_probes.json {meta, species: [{name, formula, bands, lines}], probes: [{id, species, pair,
target, prompt, max_new, stop}]}.
precompute.py --cue-model KEY generates one model's responses to it; build_page.py inlines the
species (the page rebuilds the prompts with probe_lib.js; test_probe_lib.js checks them).

  cd dev/rock_olmo && ./.venv/bin/python candle_demo/build_cue_probes.py
"""

from __future__ import annotations

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import corpus_xml as cx  # noqa: E402
import probe_chains as pc  # noqa: E402
from build_probes import PAIRS, record_text  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

CUE_PAIRS = ("bands>name", "bands+lines>name")
OUT = os.path.join(HERE, "cue_probes.json")


def cue_id(species: str, pair: str) -> str:
    return f"cues:{species}:{pair}"


def main() -> int:
    t0 = time.time()
    recs = json.load(open(pc.RECORDS))["trained"]
    species, probes, skipped = [], [], {}
    for r in sorted(recs, key=lambda r: r["species"]):
        sp = r["species"]
        g = pc.load_gold(sp)
        if g["xml_group"] != "trained":  # the held-out val species
            skipped[sp] = g["xml_group"]
            continue
        if len(g["bands"]) < 4 or len(g["lines"]) < 4:
            skipped[sp] = f"{len(g['bands'])} bands, {len(g['lines'])} lines"
            continue
        full = cx.XmlRecord(**r)
        for pair in CUE_PAIRS:
            direction, label, target, max_new, stop = PAIRS[pair]
            pre, suf = record_text(pair, g, full)
            probes.append({"id": cue_id(sp, pair), "species": sp, "pair": pair, "target": target,
                           "prompt": fim_wrap(pre, "", suf, "psm"), "max_new": max_new, "stop": stop})
        species.append({"name": g["name"], "formula": g["formula"], "bands": g["bands"][:4], "lines": g["lines"][:4]})
    meta = {"built_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "records": pc.RECORDS, "pairs": list(CUE_PAIRS),
            "n_species": len(species), "skipped": skipped,
            "note": "every trained species (val held out), bands>name and bands+lines>name, PSM, as build_probes.py"}
    with open(OUT + ".tmp", "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"meta": meta, "species": species, "probes": probes}, fh, ensure_ascii=False, indent=1)
    os.replace(OUT + ".tmp", OUT)
    print(f"[{time.time() - t0:.0f}s] wrote {OUT}: {len(species)} species, {len(probes)} probes; skipped {len(skipped)} "
          f"({', '.join(sorted(set(skipped.values())))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
