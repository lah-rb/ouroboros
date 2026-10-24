#!/usr/bin/env python3
"""The composition each species' abundance rows are computed from (§23g, operator rulings 2026-10-23).

    python dev/rock_olmo/composition_resolver.py          # -> ~/corpora/rock-olmo-training/composition_table.json

Tiers, in order:
  ideal           the formula fixes the proportions (formula_notations.composition parses it). Fixed-formula
                  species ALWAYS use the ideal formula, never a measured one (ruling).
  measured        a variable-site formula ((Ca,Mg,Fe)2Si2O6, ranges, x / n): the RRUFF microprobe chemistry of
                  the species' CANONICAL Raman sample (facts.raman_facts' richest-record rule), from the
                  `##MEASURED CHEMISTRY=` header every spectrum file of that sample carries.
  representative  else webmineral's empirical formula (one representative analysis per species).
  skip            else no abundance rows for the species.

Every resolved composition is RESTRICTED to the ideal formula's own elements (holdout.elements), so step 1's
element sets and the abundance rows always agree: augite's microprobe Al, Ti and Cr traces are dropped. A
measured or representative composition that lacks one of those elements (H that the microprobe does not
see, a note "C not analysed") falls through to the next tier, never filled in from the ideal formula.
"""

from __future__ import annotations

import argparse
import collections
import html
import json
import os
import re
import sys
import zipfile

import formula_notations as FN
from holdout import elements as ideal_elements

REF_ROOT = os.path.expanduser("~/corpora/mineral-refs")
RRUFF_DIR = os.path.join(REF_ROOT, "rruff")
RRUFF_ARCHIVES = ("excellent_unoriented.zip", "excellent_oriented.zip", "fair_oriented.zip", "LR-Raman.zip")
WEBMINERAL_DIR = os.path.join(REF_ROOT, "webmineral", "data")
OUT = os.path.expanduser("~/corpora/rock-olmo-training/composition_table.json")


def parse_rruff_measured(text: str) -> dict[str, float] | None:
    """RRUFF's header notation -> element counts. `_0.88_` subscripts, `^2+^` oxidation states (dropped),
    `[box]_0.31_` vacancies (dropped: a vacancy is no atom), and a trailing note after ';' (dropped)."""
    s = (text or "").split(";")[0]
    s = re.sub(r"\^[^^]*\^", "", s)
    s = re.sub(r"\[box\]_?\d*(?:\.\d+)?_?|□\d*(?:\.\d+)?", "", s)
    s = re.sub(r"Σ\s*=\s*\d+(?:\.\d+)?", "", s)
    s = s.replace("_", "").replace(" ", "").replace("()", "")
    return FN.composition(s) if s else None


_WM_EMPIRICAL = re.compile(r"Empirical Formula:\s*</b>\s*</td>\s*<td>(.*?)</td>", re.S | re.I)


def parse_webmineral_empirical(page_html: str) -> dict[str, float] | None:
    m = _WM_EMPIRICAL.search(page_html or "")
    if not m:
        return None
    s = re.sub(r"<sup>.*?</sup>", "", m.group(1), flags=re.S | re.I)
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    s = re.sub(r"\s+", "", s).replace("•", "·")
    return FN.composition(s) if s else None


def restrict(comp: dict[str, float] | None, elements: list[str]) -> dict[str, float] | None:
    """The composition on the ideal formula's elements only; None when one of them is absent or zero."""
    if not comp:
        return None
    out = {el: comp.get(el, 0.0) for el in elements}
    return out if all(v > 0 for v in out.values()) else None


def resolve(formula: str, measured: str | None, webmineral_html: str | None) -> dict:
    """{basis, composition (element -> count, restricted), note} for one species."""
    ideal = FN.composition(formula)
    if ideal:
        return {"basis": "ideal", "composition": ideal, "note": ""}
    els = ideal_elements(formula)
    if not els:
        return {"basis": "skip", "composition": None, "note": "no elements in the formula"}
    notes = []
    if measured is not None:
        c = restrict(parse_rruff_measured(measured), els)
        if c:
            return {"basis": "measured", "composition": c, "note": ""}
        notes.append("measured chemistry unparseable or missing an ideal element")
    else:
        notes.append("canonical sample has no measured chemistry")
    if webmineral_html is not None:
        c = restrict(parse_webmineral_empirical(webmineral_html), els)
        if c:
            return {"basis": "representative", "composition": c, "note": "; ".join(notes)}
        notes.append("webmineral empirical formula unparseable or missing an ideal element")
    else:
        notes.append("no webmineral page")
    return {"basis": "skip", "composition": None, "note": "; ".join(notes)}


def measured_by_sample() -> dict[str, str]:
    """RRUFF ID -> its `##MEASURED CHEMISTRY` header (the same sample carries the same header in every file)."""
    out = {}
    for z in RRUFF_ARCHIVES:
        path = os.path.join(RRUFF_DIR, z)
        if not os.path.exists(path):
            continue
        with zipfile.ZipFile(path) as zf:
            for n in zf.namelist():
                head = zf.open(n).read(2000).decode("utf-8", "replace")
                rid = re.search(r"^##RRUFFID=(\S+)", head, re.M)
                mc = re.search(r"^##MEASURED CHEMISTRY=(.+)$", head, re.M)
                if rid and mc and rid.group(1) not in out:
                    out[rid.group(1)] = mc.group(1).strip()
    return out


def canonical_samples() -> dict[str, tuple[str, str]]:
    """species -> (canonical RRUFF sample id, formula), by facts.raman_facts' own rule."""
    import facts as F

    ima = F.ima_formulas()
    return {f.species: (f.payload.get("sample_id", ""), f.formula) for f in F.raman_facts(ima, set()) if f.canonical}


def build(out: str = OUT) -> dict:
    canon = canonical_samples()
    meas = measured_by_sample()
    table, counts = {}, collections.Counter()
    for sp, (rid, formula) in sorted(canon.items()):
        page = os.path.join(WEBMINERAL_DIR, f"{sp}.shtml")
        wm = open(page, encoding="latin-1").read() if os.path.isfile(page) else None
        r = resolve(formula, meas.get(rid), wm)
        r.update(formula=formula, sample_id=rid)
        if r["basis"] == "measured":
            r["source"] = f"RRUFF {rid} measured chemistry: {meas[rid]}"
        elif r["basis"] == "representative":
            r["source"] = "webmineral empirical formula"
        table[sp] = r
        counts[r["basis"]] += 1
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"rulings": "PROCEDURE §23g (2026-10-23)", "counts": dict(counts), "species": table}, open(out, "w"),
              indent=1, ensure_ascii=False)  # fmt: skip
    return {"counts": dict(counts), "out": out}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    r = build(a.out)
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
