"""The demo's accounting (operator, 2026-10-20). The research probes keep their pre-registered rules
(probe_chains.score, probe_scoring.score); the demo page scores what a reader would call right or nearly right:

  formula -> name   naming a POLYMORPH (another species with the same composition) is NEAR, not MISS:
                    the formula alone cannot tell calcite from aragonite.
  name -> formula   the formula stated anywhere in the generation -- in parentheses, in prose, with valence
                    marks or subscript digits ("Hematite (Fe2O3)" for Fe3+2O3, "FeS₂" for Fe(S2)) -- or spelled
                    out ("titanium dioxide") is NEAR, not MISS. A HIT is still the formula in the slot.
  name -> bands     a HIT needs every reference band (the strongest four) within ±10 cm-1, one-to-one; some of
                    them is NEAR; none is MISS. (The research probe's rule is two of the strongest three.)

The name pairs (bands -> name, bands + lines -> name) score as probe_chains.score does. Since 2026-10-27 those pairs
are asked in §26's sample syntax (xml2): bands -> name is the lookup (a phase's group -> <species>), bands + lines ->
name the chain (the sample's observed blocks -> the phase the model writes). `answer_name` reads either answer: the
first <species> of a written phase, else the first line cut at the record's quote or the lookup's closing tag; a
chain that names the species first and then writes phases that are not there is NEAR (judge_sample's rule).
page/probe_lib.js mirrors every rule here; test_probe_lib.js checks the two agree on every stored response.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import probe_chains as pc  # noqa: E402

TOL_CM1 = 10.0
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "01234567890123456789+-")
#: element -> words that name it in prose (full names; stems only where adjective forms are common)
ELEMENT_WORDS = {
    "Li": ["lithium"], "Be": ["beryllium"], "B": ["boron", "borate", "boric"], "C": ["carbon"], "N": ["nitrogen", "nitrate", "nitride"],
    "F": ["fluor"], "Na": ["sodium"], "Mg": ["magnesi"], "Al": ["alumin"], "Si": ["silic"], "P": ["phosph"],
    "S": ["sulf", "sulph"], "Cl": ["chlor"], "K": ["potassium"], "Ca": ["calcium"], "Sc": ["scandium"],
    "Ti": ["titan"], "V": ["vanad"], "Cr": ["chrom"], "Mn": ["mangan"], "Fe": ["iron", "ferr"], "Co": ["cobalt"],
    "Ni": ["nickel"], "Cu": ["copper", "cupr"], "Zn": ["zinc"], "Ga": ["gallium"], "Ge": ["germanium"],
    "As": ["arsen"], "Se": ["selen"], "Br": ["brom"], "Rb": ["rubidium"], "Sr": ["strontium"], "Y": ["yttrium"],
    "Zr": ["zircon"], "Nb": ["niobium"], "Mo": ["molybd"], "Ru": ["ruthenium"], "Rh": ["rhodium"],
    "Pd": ["palladium"], "Ag": ["silver"], "Cd": ["cadmium"], "In": ["indium"], "Sn": [r"\btin\b", "stann"],
    "Sb": ["antimon"], "Te": ["tellur"], "I": ["iod"], "Cs": ["caesium", "cesium"], "Ba": ["barium"],
    "La": ["lanthanum"], "Ce": ["cerium"], "Pr": ["praseodymium"], "Nd": ["neodymium"], "Sm": ["samarium"],
    "Eu": ["europium"], "Gd": ["gadolinium"], "Tb": ["terbium"], "Dy": ["dysprosium"], "Ho": ["holmium"],
    "Er": ["erbium"], "Tm": ["thulium"], "Yb": ["ytterbium"], "Lu": ["lutetium"], "Hf": ["hafnium"],
    "Ta": ["tantal"], "W": ["tungst"], "Re": ["rhenium"], "Os": ["osmium"], "Ir": ["iridium"], "Pt": ["platin"],
    "Au": ["gold"], "Hg": ["mercur"], "Tl": ["thallium"], "Pb": [r"\blead\b"], "Bi": ["bismuth"], "Th": ["thorium"],
    "U": ["uranium", "uranyl"],
}
OXYGEN_WORDS = ["oxide", "oxid", "oxygen", "hydroxide", "hydrate", "water", "carbonate", "sulfate", "sulphate",
                "silicate", "phosphate", "borate", "nitrate", "arsenate", "vanadate", "chromate", "molybdate",
                "tungstate", "tellurate", "tellurite", "selenate", "selenite", "sulfite", "titanate", "niobate",
                "tantalate", "uranate", "aluminate", "ferrate", "manganate", "antimonate", "germanate", "iodate"]


# ── formulas as compositions ─────────────────────────────────────────
def _clean(f: str) -> str:
    f = f.translate(SUB)
    f = re.sub(r"([A-Z][a-z]?)\d*[+\-](?![A-Za-z(])", r"\1", f)  # valence marks: Fe3+2O3 -> Fe2O3, Fe2+ -> Fe
    f = re.sub(r"([A-Z][a-z]?)\d*[+\-]", r"\1", f)
    return f.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")


def composition(f: str) -> dict[str, float] | None:
    """Element -> count for a formula ('CaSO4·2H2O', 'Fe(S2)', 'Fe3+2O3'); None when a site holds alternatives
    ('(Fe,Mn)') or the string is not a formula."""
    f = _clean(f).strip()
    if not f or "," in f or not re.match(r"^[0-9]*[A-Z(]", f):
        return None
    total: dict[str, float] = {}
    for part in re.split(r"[·•∙.*]", f):
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(\d+(?:\.\d+)?)(.*)$", part)
        mult, body = (float(m.group(1)), m.group(2)) if m and m.group(2) and m.group(2)[0] in "ABCDEFGHIJKLMNOPQRSTUVWXYZ(" else (1.0, part)
        parsed = _parse(body)
        if parsed is None:
            return None
        for el, n in parsed.items():
            total[el] = total.get(el, 0.0) + n * mult
    return total or None


def _parse(s: str) -> dict[str, float] | None:
    stack: list[dict[str, float]] = [{}]
    i = 0
    while i < len(s):
        c = s[i]
        if c == "(":
            stack.append({})
            i += 1
        elif c == ")":
            if len(stack) == 1:
                return None
            m = re.match(r"\d+(?:\.\d+)?", s[i + 1 :])
            n = float(m.group(0)) if m else 1.0
            i += 1 + (len(m.group(0)) if m else 0)
            top = stack.pop()
            for el, k in top.items():
                stack[-1][el] = stack[-1].get(el, 0.0) + k * n
        else:
            m = re.match(r"([A-Z][a-z]?)(\d+(?:\.\d+)?)?", s[i:])
            if not m or m.group(1) not in ELEMENT_WORDS and m.group(1) not in ("H", "O"):
                return None
            stack[-1][m.group(1)] = stack[-1].get(m.group(1), 0.0) + (float(m.group(2)) if m.group(2) else 1.0)
            i += len(m.group(0))
    return stack[0] if len(stack) == 1 else None


def _same(a: dict | None, b: dict | None) -> bool:
    return bool(a) and bool(b) and set(a) == set(b) and all(abs(a[k] - b[k]) < 1e-6 for k in a)


def formula_stated(gen: str, formula: str) -> bool:
    """The formula appears somewhere in the generation: any formula-like token with the same composition, or
    the canonical string."""
    want = composition(formula)
    for tok in re.findall(r"[A-Z(\[][A-Za-z0-9()\[\]·•.+\-₀-₉⁰-⁹⁺⁻]*", gen.translate(SUB)):
        tok = tok.rstrip(".,;:)").lstrip("(") if tok.count("(") != tok.count(")") else tok
        if _same(composition(tok), want):
            return True
    return pc._canon(pc._norm(formula)) in pc._canon(pc._norm(gen.translate(SUB)))


def formula_spelled(gen: str, formula: str) -> bool:
    """Every element of the formula named in words ('titanium dioxide' for TiO2); oxygen by any oxide/oxyanion
    word; hydrogen not required."""
    comp = composition(formula)
    els = set(comp) if comp else set(re.findall(r"[A-Z][a-z]?", _clean(formula)))
    g = gen.lower()
    for el in els - {"O", "H"}:
        words = ELEMENT_WORDS.get(el)
        if not words or not any(re.search(w, g) for w in words):
            return False
    if "O" in els and not any(w in g for w in OXYGEN_WORDS):
        return False
    return bool(els - {"H"})


# ── polymorphs ───────────────────────────────────────────────────────
_POLY: dict[str, list[str]] | None = None


def polymorphs(species: str) -> list[str]:
    """Other species whose formula has the same composition (from the XML records)."""
    global _POLY
    if _POLY is None:
        d = json.load(open(pc.RECORDS))
        recs = [(r["species"], composition(r["formula"])) for g in ("trained", "untouched") for r in d[g]]
        _POLY = {}
        for sp, comp in recs:
            if comp:
                _POLY[sp] = [o for o, c in recs if o != sp and _same(c, comp)]
    return _POLY.get(species, [])


#: The record file the demo's probe files are built from since 2026-10-27: p23f's §23f records (the current formula
#: spelling; every element's LIBS lines, which the measured block needs). probe_chains.RECORDS stays the research default.
DEMO_RECORDS = os.path.expanduser("~/corpora/rock-olmo-training/v7/stage2f/docs/xml_records.json")


def use_records(path: str) -> str:
    """Point probe_chains (load_gold) and the polymorph table at `path`; the demo scripts call it from --records."""
    global _POLY
    path = os.path.expanduser(path)
    if path != pc.RECORDS:
        pc.RECORDS = path
        _POLY = None
    return path


def candidates(species: str) -> list[str]:
    """The species and its polymorphs: the names a formula alone cannot choose between."""
    return [species, *polymorphs(species)]


def shares(logprobs: dict[str, float]) -> dict[str, float]:
    """log P(name | cue) per candidate -> the model's odds among them: a softmax over the candidates, three decimals,
    largest first. The page shows them under the answer where a formula has polymorphs (operator, 2026-10-27)."""
    if not logprobs:
        return {}
    top = max(logprobs.values())
    w = {k: math.exp(v - top) for k, v in logprobs.items()}
    z = sum(w.values())
    return {k: round(v / z, 3) for k, v in sorted(w.items(), key=lambda kv: -kv[1])}


def names(ans: str, name: str) -> bool:
    """The answer names `name`: the whole name first, then probe_chains' first-segment rule."""
    return pc.score("name", ans, {"name": name}) == "HIT"


def answer_name(gen: str) -> str:
    """The name a generation answers with: the first <species> of a chain answer (the model wrote a phase), else the
    first line cut at the record form's closing quote or the lookup's closing tag (probe_chains.extract cut only at
    the quote; a lookup answer the server stops at </species> carries the tag)."""
    phases = parse_phases(gen)
    if phases:
        return phases[0]["species"]
    return re.split(r'["<]', gen.lstrip().split("\n", 1)[0], maxsplit=1)[0].strip()


# ── the judge ────────────────────────────────────────────────────────
def score_bands(gen: str, ref: list) -> str:
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", gen)[:12]]
    free = list(nums)
    hit = 0
    for b in ref:
        j = next((i for i, x in enumerate(free) if abs(x - b) <= TOL_CM1), None)
        if j is not None:
            hit += 1
            free.pop(j)
    return "HIT" if hit == len(ref) else ("NEAR" if hit else "MISS")


def judge(pair: str, gen: str, g: dict) -> tuple[str, str]:
    """(extracted answer, HIT / NEAR / MISS) under the demo's accounting."""
    if pair == "name>bands":
        return gen.lstrip().split("\n", 1)[0].strip(), score_bands(gen, [float(b) for b in g["bands"]])
    target = "formula" if pair == "name>formula" else "name"
    if target == "name":
        ans = answer_name(gen)
        status = pc.score(target, ans, g)
        if status == "HIT" and len(parse_phases(gen)) > 1:  # a chain answer: the species first, then phases that are not there
            status = "NEAR"
    else:
        ans = pc.extract(gen, "xml", target)
        status = pc.score(target, ans, g)
    if pair == "formula>name" and status == "MISS" and any(names(ans, p) for p in polymorphs(g["name"])):
        status = "NEAR"
    if pair == "name>formula" and status == "MISS" and (formula_stated(gen, g["formula"]) or formula_spelled(gen, g["formula"])):
        status = "NEAR"
    return ans, status


# ── §26's samples (the "Sample → phases" and "Sort the bands" tabs, 2026-10-27) ──────────────────
_PHASE = re.compile(r"<phase>(.*?)</phase>", re.S)
_SPECIES_TAG = re.compile(r"<species>(.*?)</species>", re.S)
_ELEMENTS_TAG = re.compile(r"<elements>(.*?)</elements>", re.S)
_BAND_TAG = re.compile(r"<band[^>]*>([\d ]+)</band>")


def parse_phases(gen: str) -> list[dict]:
    """[{species, bands, elements}] in the order written, up to the end of the sample (probe_xml2.parse_phases)."""
    text = gen.split("</sample>", 1)[0]
    out = []
    for m in _PHASE.finditer(text):
        sp = _SPECIES_TAG.search(m.group(1))
        el = _ELEMENTS_TAG.search(m.group(1))
        out.append({"species": sp.group(1).strip() if sp else "",
                    "bands": [int(b.replace(" ", "")) for b in _BAND_TAG.findall(m.group(1))],
                    "elements": el.group(1).strip() if el else ""})
    return out


def parse_group(gen: str) -> tuple[list[int], str]:
    """(the bands the first written group claims, the species it names), free or forced (probe_sort.parse_group)."""
    first = gen.split("</phase>", 1)[0].lstrip()
    if first.startswith("<phase>"):
        first = first[len("<phase>"):]
    bands = [int(b.replace(" ", "")) for b in _BAND_TAG.findall(first.split("<species>", 1)[0])]
    m = _SPECIES_TAG.search(first)
    return bands, (m.group(1).strip() if m else "")


def judge_sample(pair: str, gen: str, sample: dict, k: int | None = None) -> tuple[str, str, dict]:
    """(answer, HIT / NEAR / MISS, detail) for a sample probe.
    sample>phases: HIT when every gold phase is named and nothing else is (order free); NEAR when the strongest
    phase is named first but the set is wrong; MISS otherwise.
    sample>group (phase k, forced): HIT when the claimed bands are exactly phase k's; NEAR when precision and
    recall are both at least a half; MISS otherwise. page/probe_lib.js mirrors both."""
    if pair == "sample>phases":
        phases = parse_phases(gen)
        pred = [p["species"] for p in phases]
        gold = [p["species"] for p in sample["phases"]]
        found = [any(names(a, g) for a in pred) for g in gold]
        extra = [a for a in pred if not any(names(a, g) for g in gold)]
        first_ok = bool(pred) and names(pred[0], gold[0])
        status = "HIT" if all(found) and not extra else ("NEAR" if first_ok else "MISS")
        return " + ".join(pred), status, {"phases": phases, "found": found, "first_ok": first_ok, "n_extra": len(extra)}
    if pair == "sample>group":
        claimed, named = parse_group(gen)
        gold = set(sample["phases"][k]["bands"])
        c = set(claimed)
        precision = len(c & gold) / len(c) if c else 0.0
        recall = len(c & gold) / len(gold) if gold else 0.0
        status = "HIT" if c == gold and gold else ("NEAR" if precision >= 0.5 and recall >= 0.5 else "MISS")
        observed = {b for b, *_ in sample["observed"]}
        return " ".join(str(b) for b in claimed), status, {"claimed": claimed, "named": named, "precision": round(precision, 3),
                                                            "recall": round(recall, 3), "every_band": bool(observed) and observed <= c}
    raise ValueError(pair)


def probe_gold(p: dict, species: dict[str, dict], record: dict) -> dict:
    """The record's gold (name, bands, lines) with the FORMULA THE PROBE FILE CARRIES: its species entry (the canned
    file) or the probe's own gold (a validation name -> formula probe). precompute.py once judged name -> formula
    against the v6 record file alone, whose formulas predate §23d's respelling, so a model's exact v7 formula was
    marked NEAR (§23d's artifact, §26a) and the page understated the pair. The page's JS scorer always read the
    probe file; this keeps the two on one gold."""
    g = dict(record)
    s = species.get(p.get("species", ""))
    if s and s.get("formula"):
        g["formula"] = s["formula"]
    elif p.get("pair") == "name>formula" and isinstance(p.get("gold"), str) and p["gold"]:
        g["formula"] = p["gold"]
    return g
