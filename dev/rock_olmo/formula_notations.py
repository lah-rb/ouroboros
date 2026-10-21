#!/usr/bin/env python3
"""A record formula in the other notations the collected sources write it in (PROCEDURE §23e).

WHY. formula_norm gives the model ONE spelling, and that stays the main defense: every formula a
model reads is normalised first. §23e asks a narrower question: can a SMALL share of stage-2 rows
that key formula -> name on the other spellings teach some robustness to them? Operator, 2026-10-20:
"a relatively small mix in stage 2 covering many forms seen in the various datasets we have
collected"; "formula normalization ... is still the main defense and should be applied without gap.
This is just to see if OLMo can pick up some robustness with a small section of training."

THE FAMILIES. Each is rendered from the species' mindat IMA HTML (the one source that keeps the
sup/sub structure, so the valence marks come off or go on whole), or from the record formula when
mindat has none. A rendering is kept only if it reads back to the record (normalize_formula for the
markup families, the element composition for the spaced ones).

  trained (TRAINED, the §23e mix)                        source
    unicode          Fe₂O₃                     the record formula typeset (papers, typed text)
    latex            Fe_{2}O_{3}               the record formula as OCR'd paper markdown writes it
    unicode_valence  Fe³⁺₂O₃                   mindat's IMA formula, valence marks kept
    caret            Fe^3+^2O3                 RRUFF's own ideal-chemistry string (else rendered
                                               from the IMA formula in RRUFF's style)
    webmineral       Fe++3Al2(SiO4)3           webmineral's own Chemical Formula line
    webmineral_emp   Fe2+ 3Al2(SiO4 )3         webmineral's own Empirical Formula line
    mindat_simple    FeS2                      mindat's own simplified formula, when it differs
    cif_sum          Fe2 O3                    ROD / CIF _chemical_formula_sum (Hill order), rendered
  probe only (never in a training row)
    ocr_spaced       Fe 2 O 3                  OCR spacing, rendered
    flattened        Fe3+2O3                   the tag-stripped IMA string the facts layer wrote
                                               into every reference frame until 2026-10-20 (§23d)

The authentic strings are collected once in the root venv (`build`: mindat, RRUFF through
reference_layer, webmineral through webmineral_text) into SOURCES; the corpus builder and the probe
read that file under either venv.

  ../../.venv/bin/python formula_notations.py build

Stdlib only; runs under either venv.
"""

from __future__ import annotations

import hashlib
import html as _html
import json
import os
import re

from formula_norm import ELEMENTS, normalize_formula

TRAINED = ("unicode", "latex", "unicode_valence", "caret", "webmineral", "webmineral_emp", "mindat_simple", "cif_sum")
PROBE_ONLY = ("ocr_spaced", "flattened")
FAMILIES = TRAINED + PROBE_ONLY
SEED = 20260824  # corpus_xml.SEED
MINDAT_IMA = os.path.expanduser("~/corpora/mineral-refs/mindat/minerals_ima.jsonl")
MINDAT_GEO = os.path.expanduser("~/corpora/mineral-refs/mindat/geomaterials.jsonl")
SOURCES = os.path.expanduser("~/corpora/rock-olmo-training/formula_sources.json")
#: the demo's canned species (candle_demo/build_probes.SPECIES): always in the mix
CANNED = ("Calcite", "Aragonite", "Anatase", "Rutile", "Quartz", "Gypsum", "Hematite", "Baryte", "Pyrite", "Diopside")

_SUB = str.maketrans("0123456789x-+", "₀₁₂₃₄₅₆₇₈₉ₓ₋₊")
_SUP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
_TAG = re.compile(r"<(sup|sub)>(.*?)</\1>", re.S)
_VACANCY = ("[box]", "□", "◻", "◽", "▢")


def in_mix(species: str) -> bool:
    """§23e's species split: half the trained species (seeded hash) plus the canned demo species
    get the notation rows; the other half is the transfer group."""
    if species in CANNED:
        return True
    return int(hashlib.sha256(f"{SEED}|notation:{species}".encode()).hexdigest()[:8], 16) % 2 == 0


def _jsonl(path: str):
    if os.path.exists(path):
        for line in open(path, errors="replace"):
            try:
                yield json.loads(line)
            except Exception:
                continue


def build_sources(path: str = SOURCES) -> dict[str, dict[str, str]]:
    """{species: {mindat_ima, mindat_simple, rruff, webmineral, webmineral_emp}}: each source's own
    string (root venv: RRUFF and webmineral go through their stage-1 readers)."""
    import collections

    import reference_layer as rl
    import webmineral_text as wt

    out: dict[str, dict[str, str]] = collections.defaultdict(dict)
    for r in _jsonl(MINDAT_IMA):
        if (r.get("name") or "").strip() and r.get("ima_formula"):
            out[r["name"].strip()]["mindat_ima"] = str(r["ima_formula"])
    for r in _jsonl(MINDAT_GEO):
        if (r.get("name") or "").strip() and r.get("mindat_formula"):
            out[r["name"].strip()].setdefault("mindat_simple", str(r["mindat_formula"]))
    rruff: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in rl.iter_rruff("excellent_unoriented.zip"):
        if r.get("ideal_formula"):
            rruff[r["species"]][r["ideal_formula"].strip()] += 1
    for sp, c in rruff.items():
        out[sp]["rruff"] = c.most_common(1)[0][0]
    for sp, text, _ in wt.iter_pages():
        for line in text.split("\n"):
            for label, key in (("Chemical Formula: ", "webmineral"), ("Empirical Formula: ", "webmineral_emp")):
                if line.startswith(label) and key not in out[sp]:
                    out[sp][key] = line[len(label) :].strip()
    json.dump(out, open(path, "w"), ensure_ascii=False, indent=0)
    return dict(out)


def load_sources(path: str = SOURCES) -> dict[str, dict[str, str]]:
    return json.load(open(path)) if os.path.exists(path) else {}


# ── structure: [(kind, text)], kind in base / sup / sub ───────────────
def segments(html: str) -> list[tuple[str, str]]:
    t = _html.unescape(html).strip()
    for v in _VACANCY:
        t = t.replace(v, "")
    t = re.sub(r"[•∙⋅]", "·", t)
    out, pos = [], 0
    for m in _TAG.finditer(t):
        if m.start() > pos:
            out.append(("base", t[pos : m.start()]))
        out.append((m.group(1), m.group(2).strip()))
        pos = m.end()
    if pos < len(t):
        out.append(("base", t[pos:]))
    return out


def plain_segments(formula: str) -> list[tuple[str, str]]:
    """A plain record formula as segments: digits after a symbol or a group are subscripts; a leading
    hydrate coefficient is not."""
    out = []
    for m in re.finditer(r"(?<=[A-Za-z)\]])(\d+(?:\.\d+)?)|([^0-9]+|\d+(?:\.\d+)?)", formula):
        out.append(("sub", m.group(1)) if m.group(1) else ("base", m.group(2)))
    return out


def _charge(sup: str) -> str:
    """'2+' / '+' / '3-' / '2-' → normalised charge text, or '' when the superscript is not a charge."""
    s = sup.replace(" ", "")
    m = re.fullmatch(r"(\d?)([+-])", s)
    return f"{m.group(1)}{m.group(2)}" if m else ""


def render(segs: list[tuple[str, str]], family: str) -> str | None:
    parts = []
    for kind, text in segs:
        if kind == "base":
            parts.append(text)
        elif kind == "sub":
            if family in ("unicode", "unicode_valence"):
                parts.append(text.translate(_SUB))
            elif family == "latex":
                parts.append(f"_{{{text}}}")
            else:  # caret, webmineral, flattened
                parts.append(text)
        else:  # sup: an oxidation state
            c = _charge(text)
            if not c:  # a coordination or site mark, not an oxidation state
                if family in ("unicode_valence", "caret", "webmineral", "flattened"):
                    return None
                continue
            if family == "unicode_valence":
                parts.append(c.translate(_SUP))
            elif family == "caret":
                parts.append(f"^{c}^")
            elif family == "webmineral":
                n = int(c[:-1] or 1)
                if n > 8:
                    return None
                parts.append(c[-1] * n)
            elif family == "flattened":
                parts.append(c)
            # unicode, latex: valence dropped
    return re.sub(r"\s+", "", "".join(parts))


# ── composition (for the spaced families) ────────────────────────────
def composition(plain: str) -> dict[str, float] | None:
    """Element -> count of a plain formula ('CaSO4·2H2O'); None for sites with alternatives,
    variables or ranges."""
    if not plain or re.search(r"[,x\-+?≈<>=]", plain):
        return None
    total: dict[str, float] = {}
    for part in plain.split("·"):
        m = re.match(r"^(\d+(?:\.\d+)?)(?=[A-Z(\[])", part)
        mult = float(m.group(1)) if m else 1.0
        body = part[m.end() :] if m else part
        stack: list[dict[str, float]] = [{}]
        i = 0
        while i < len(body):
            c = body[i]
            if c in "([":
                stack.append({})
                i += 1
            elif c in ")]":
                if len(stack) == 1:
                    return None
                mm = re.match(r"\d+(?:\.\d+)?", body[i + 1 :])
                n = float(mm.group(0)) if mm else 1.0
                i += 1 + (len(mm.group(0)) if mm else 0)
                top = stack.pop()
                for el, k in top.items():
                    stack[-1][el] = stack[-1].get(el, 0.0) + k * n
            else:
                mm = re.match(r"([A-Z][a-z]?)(\d+(?:\.\d+)?)?", body[i:])
                if not mm or mm.group(1) not in ELEMENTS:
                    return None
                stack[-1][mm.group(1)] = stack[-1].get(mm.group(1), 0.0) + (float(mm.group(2)) if mm.group(2) else 1.0)
                i += len(mm.group(0))
        if len(stack) != 1:
            return None
        for el, k in stack[0].items():
            total[el] = total.get(el, 0.0) + k * mult
    return total or None


def _n(x: float) -> str:
    return "" if x == 1 else (str(int(x)) if x == int(x) else f"{x:g}")


def cif_sum(plain: str) -> str | None:
    """Hill order (C, then H, then alphabetical; alphabetical throughout without C), space-separated."""
    comp = composition(plain)
    if not comp:
        return None
    first = [e for e in ("C", "H") if e in comp] if "C" in comp else []
    order = first + sorted(e for e in comp if e not in first)
    return " ".join(f"{e}{_n(comp[e])}" for e in order)


def ocr_spaced(plain: str) -> str | None:
    if not composition(plain):
        return None
    return re.sub(r"(?<=[A-Za-z)\]])(?=\d)|(?<=\d)(?=[A-Z(\[])", " ", plain)


def _same_comp(a: str, b: str) -> bool:
    ca, cb = composition(a), composition(b)
    return bool(ca) and bool(cb) and set(ca) == set(cb) and all(abs(ca[k] - cb[k]) < 1e-6 for k in ca)


def _loose(s: str) -> str:
    """A source string with its typography stripped for a composition check: webmineral's
    'Fe3+ 2O3' / 'Ca(SO4 )•2(H2O)', a CIF sum's spaces."""
    s = re.sub(r"(?<=[A-Za-z)\]])\d?[+-]+(?=\s)", "", s)  # a charge before a space ('Fe3+ 2O3')
    s = re.sub(r"(?<=[A-Za-z)\]])[+-]+", "", s)  # webmineral 'Fe++'
    return normalize_formula(re.sub(r"\s+", "", s.replace("•", "·")))


def variants(record_formula: str, src: dict[str, str] | None = None) -> dict[str, str]:
    """{family: spelling} for every family that renders AND reads back to the record formula; a
    spelling equal to the record's is dropped (it would be a canonical row)."""
    src = src or {}
    out: dict[str, str] = {}
    plain = plain_segments(record_formula)
    for fam in ("unicode", "latex"):
        s = render(plain, fam)
        if s and normalize_formula(s) == record_formula:
            out[fam] = s
    ima = src.get("mindat_ima", "")
    segs = segments(ima) if ima and normalize_formula(ima) == record_formula else None
    if segs and any(k == "sup" for k, _ in segs):
        s = render(segs, "unicode_valence")
        if s and normalize_formula(s) == record_formula:
            out["unicode_valence"] = s
        s = render(segs, "flattened")
        if s and normalize_formula(s) == s and re.search(r"[A-Za-z)\]]\d?[+-](?=[A-Z0-9(\[])", s):
            out["flattened"] = s
    rr = src.get("rruff", "")
    if rr and "^" in rr and normalize_formula(rr) == record_formula:
        out["caret"] = rr
    elif segs and any(k == "sup" for k, _ in segs):
        s = render(segs, "caret")
        if s and normalize_formula(s) == record_formula:
            out["caret"] = s
    for fam in ("webmineral", "webmineral_emp", "mindat_simple"):
        s = src.get(fam, "")
        if fam == "mindat_simple" and s:
            s = normalize_formula(s)
        if s and s != record_formula and "<" not in s and _same_comp(_loose(s), record_formula):
            out[fam] = s
    for fam, fn in (("cif_sum", cif_sum), ("ocr_spaced", ocr_spaced)):
        s = fn(record_formula)
        if s and _same_comp(re.sub(r"\s+", "", s), record_formula):
            out[fam] = s
    return {f: v for f, v in out.items() if v != record_formula}


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["build"]:
        d = build_sources()
        print(f"{len(d):,} species -> {SOURCES}")
    else:
        raise SystemExit("usage: formula_notations.py build")
