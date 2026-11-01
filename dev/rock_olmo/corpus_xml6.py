#!/usr/bin/env python3
"""xml6 (PROCEDURE §28c; operator, 2026-11-01): xml5 with the species-fact row split into two two-field rows.

The composition probe (§28b "The composition probe") found that xml5's three-field fact row
<phase><species/><formula/><elements/></phase> taught species -> formula and formula -> elements, and no direct
species -> elements leg: asked for its element set from the name alone, the model guesses (4 %); given the formula
beside the blank it transcribes (99.8 %). The operator's reading: that is part of why the LIBS element set does not
help the count ("Kleinite + Mackinawite … it only claims 1 mineral when Fe is blatantly not in Kleinite. It has no
direct association between species and elements. By training species + formula -> elements, we are giving it a
shortcut. Adjust the corpus to only train species -> elements and species -> formula").

So xml6's fact row (x6:fact) is the species with ONE of its facts, that fact the blank:
    <phase><species>Calcite</species><elements>C Ca O</elements></phase>     the elements the blank
    <phase><species>Calcite</species><formula>CaCO3</formula></phase>         the formula the blank
Nothing else changes: the rows, samplers, floor and §28b's mixtures are corpus_xml5's (build / main reused with the
fact rows swapped and the kinds under x6:). The profiles keep §28b's 24 / 12 fact rows a species (12 / 6 an ask in
place of 8 / 4 a blank). The grammar is schema/xml6.rng; tests/test_corpus_xml6.py and test_schema.py check the rows.

  ./.venv/bin/python corpus_xml6.py --profile budget28c --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --pack-check ~/corpora/rock-olmo-training/v7/pack_check --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json \\
      --out ~/corpora/rock-olmo-training/v7/stage2abb
"""

from __future__ import annotations

import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml as cx  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

FACT_ASKS = ("elements", "formula")
#: §28b's profiles with the fact rows at 12 / 6 an ask (24 / 12 a species, as before)
PROFILES = {
    "budget28c": {**x5.PROFILES["budget28b"], "fact_per_blank": 12},
    "anneal28c": {**x5.PROFILES["anneal28b"], "fact_per_blank": 6},
}


def fact_parts(species: str, formula: str, elements: str, ask: str) -> tuple[tuple[str, str], str]:
    """((prefix, suffix), middle) of the two-field fact row: the species, then `ask` (elements / formula) as the FIM
    middle. The formula is XML-escaped as xml5 escapes it."""
    if ask not in FACT_ASKS:
        raise ValueError(ask)
    fact = cx._esc(formula) if ask == "formula" else elements
    return (f"<sample>\n<phase><species>{cx._esc(species)}</species><{ask}>", f"</{ask}></phase>\n</sample>"), fact


def fact_rows(rec: cx.XmlRecord, n_per_ask: int, rng: random.Random, *, val: bool) -> list[dict]:
    """corpus_xml5.fact_rows's rows under xml6's shapes: `n_per_ask` draws of each ask (the same formula-with-HTML
    exclusion, the same order draw)."""
    elements = cx.record_elements(rec)
    if not rec.formula or not elements or re.search(r"</?[A-Za-z]+>", rec.formula):
        return []
    out = []
    for ask in FACT_ASKS:
        for d in range(n_per_ask):
            parts, mid = fact_parts(rec.species, rec.formula, elements, ask)
            order = cx.ORDERS[rng.random() < 0.5]
            out.append({"ex_id": f"x6:{rec.species}:fact:{ask}:{d}", "species": rec.species, "phases": [rec.species], "kind": "x6:fact",
                        "variant": "fact", "order": order, "prompt": fim_wrap(parts[0], "", parts[1], order), "completion": mid,
                        "val": val, "grid": None, "rel": None, "libs": False, "libs_bare": False, "phase_index": None, "n_phases": 1,
                        "bands_shown": [], "blank": ask})  # fmt: skip
    return out


def rows_for_sample(s, ex: str, rng: random.Random, *, val: bool, **kw) -> list[dict]:
    """corpus_xml5's sample rows under the x6: kind names."""
    return x5.rename_kinds(x5.rows_for_sample(s, ex, rng, val=val, **kw), "x6:")


def main(argv=None) -> int:
    return x5.main(argv, version="xml6", profiles=PROFILES, fact_rows_fn=fact_rows, kind_prefix="x6:")


if __name__ == "__main__":
    raise SystemExit(main())
