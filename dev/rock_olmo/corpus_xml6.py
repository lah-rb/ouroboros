#!/usr/bin/env python3
"""xml6 (PROCEDURE §28c; the operator's design of 2026-11-01): the sample declares its phases, then labels its bands.

Why (the readouts of 2026-11-01): the fill row's loss was ≈ 95 % digit copying with the membership decision a side
effect of "which band comes next" (the ladder, the whitespace A/B); the attention over a bare block carries no phase
structure at any layer (the attention-spectral diagnostic); and the membership knowledge exists as name -> bands
(fill by recall: 0.76–0.79 exact with the right name). So the chain is reordered: declare WHAT is present, then
WHICH band belongs to which -- and the fact row binds species -> elements and species -> formula without the
formula beside the elements (the composition probe).

The document (schema/xml6.rng):
    <sample num="2">
    <elements>C Ca O Si</elements>                       the LIBS read's element set (or the raw <libs> block)
    <phase id="1"><species>Quartz</species></phase><phase id="2"><species>Calcite</species></phase>
    <raman resolution_cm1="1"><band phase="1" rel="100">4 6 5</band><band phase="2" rel="50">1 0 8 6</band>…</raman>
    </sample>
Phases are children of <sample> (not of <raman>): a LIBS-only sample has no block and still declares its phase,
and a later spectral block can label its features against the same ids. Id 1 is the phase owning the strongest
band, id 2 the owner of the strongest band no earlier phase owns, …; a shared band carries the lower id; a band no
phase owns (an impurity, a phase demoted under the floor) carries 0.

The rows (one blank each, FIM; kinds under x6:):
  count   <sample num="▢"> + the context + the unlabelled block                      the number of phases
  slot    the phases up to i (earlier ones filled, LATER ONES ABSENT) + the block;   phase i's species -- the lookup
          slot 2 is asked with slot 1 in the prefix (an elimination); a single-phase    on a MIXED block, the hop no
          draw is a slot row with num="1"                                              earlier format trained
  label   every phase declared; one band carries phase="▢"; the other bands carry no   the band's id (0..num)
          label (LABELS["mode"] masked, the operator's design) or the earlier bands
          theirs ("revealed", the comparison arm)
  recall  one phase declared, the block the blank                                     its bands (name -> bands)
  read    <libs> + <elements>, the blank the element set (xml4 §27)
  fact    <phase><species>X</species><elements|formula>▢</…></phase>                  (the two-field rows)
The rows, samplers, floor and §28b's mixtures are corpus_xml5's (build / main reused with the row functions
swapped). LABELS["bands"] = "all" or k: how many of a sample's bands get a label row an epoch (the token budget).

  ./.venv/bin/python corpus_xml6.py --profile budget28c --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --pack-check ~/corpora/rock-olmo-training/v7/pack_check --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json \\
      --out ~/corpora/rock-olmo-training/v7/stage2abb
"""

from __future__ import annotations

import collections
import copy
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

FACT_ASKS = ("elements", "formula")
MARK = "\x00"
#: the label rows' form and budget (main() sets them from the profile): mode "masked" (no other band labelled) or
#: "revealed" (the earlier bands labelled); bands_single / bands_mix: "all" or an int k of a sample's bands drawn for
#: label rows, for one-phase and for multi-phase samples (the token budget: every band a row is 2.5 x the xml tokens)
LABELS: dict = {"mode": "masked", "bands_single": "all", "bands_mix": "all"}
#: §28b's profiles with the fact rows at 12 / 6 an ask, the mixtures at 36 / 21 a species (§28b 24 / 14; the operator,
#: 2026-11-01 17:40: "taking the mixed-block slot to 36 makes sense while we are expanding") and the label budget (2, all):
#: two label rows a one-phase sample, every band of a multi-phase sample ("Let's go with the (2, all) recommendation")
PROFILES = {
    "budget28c": {**x5.PROFILES["budget28b"], "mixtures": 36, "fact_per_blank": 12, "label_mode": "masked", "label_bands_single": 2, "label_bands_mix": "all"},
    "anneal28c": {**x5.PROFILES["anneal28b"], "mixtures": 21, "fact_per_blank": 6, "label_mode": "masked", "label_bands_single": 2, "label_bands_mix": "all"},
    "budget28c-revealed": {**x5.PROFILES["budget28b"], "mixtures": 36, "fact_per_blank": 12, "label_mode": "revealed", "label_bands_single": 2, "label_bands_mix": "all"},
    "anneal28c-revealed": {**x5.PROFILES["anneal28b"], "mixtures": 21, "fact_per_blank": 6, "label_mode": "revealed", "label_bands_single": 2, "label_bands_mix": "all"},
    "budget28c-allbands": {**x5.PROFILES["budget28b"], "fact_per_blank": 12, "label_mode": "masked", "label_bands_single": "all", "label_bands_mix": "all"},
}


# ── the species-fact row (two fields) ─────────────────────────────────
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


# ── the sample: canonical ids and labels (pure; tested) ───────────────
def canonical(s: x2.Sample) -> x2.Sample:
    """The sample with its phases in id order: id 1 the phase owning the strongest band, id 2 the owner of the
    strongest band no earlier phase owns, and so on (a phase whose every band is shared falls back to the strongest
    band it owns at all; ties keep the sampler's order). Owners are remapped; the sample itself is untouched."""
    n = len(s.phases)
    bands = sorted(s.bands, key=lambda x: -x[1])
    order: list[int] = []
    left = set(range(n))
    while left:
        nxt = None
        for _, _, owners in bands:
            if owners and owners <= left:
                nxt = min(owners)
                break
        if nxt is None:
            nxt = next((min(o & left) for _, _, o in bands if o & left), min(left))
        order.append(nxt)
        left.discard(nxt)
    if order == list(range(n)):
        return s
    remap = {old: new for new, old in enumerate(order)}
    t = copy.copy(s)
    t.phases = [s.phases[i] for i in order]
    t.bands = [(b, r, frozenset(remap[o] for o in owners)) for b, r, owners in s.bands]
    return t


def labels(s: x2.Sample) -> dict[int, int]:
    """band position -> its id: the lowest owner + 1, or 0 for a band no phase owns."""
    return {b: (min(o) + 1 if o else 0) for b, _, o in s.bands}


# ── text ──────────────────────────────────────────────────────────────
def band_el(b: int, rel: float | None, label: int | str | None) -> str:
    attrs = (f' phase="{label}"' if label is not None else "") + (f' rel="{max(1, int(round(100 * rel)))}"' if rel is not None else "")
    return f"<band{attrs}>{cx.digit_str(b)}</band>"


def block(s: x2.Sample, shown: dict[int, int] | None = None, blank: int | None = None, bands=None) -> str:
    """The Raman block, position-sorted: a band's label shown when it is in `shown`, the MARK when it is `blank`."""
    bands = s.bands if bands is None else bands
    out = []
    for b, r, _ in sorted(bands, key=lambda x: x[0]):
        lab = MARK if b == blank else (shown or {}).get(b)
        out.append(band_el(b, r if s.show_rel else None, lab))
    return f'<raman resolution_cm1="{s.grid}">' + "".join(out) + "</raman>"


def phases_text(names: list[str], blank: int | None = None) -> str:
    return "".join(f'<phase id="{i + 1}"><species>{MARK if i == blank else cx._esc(n)}</species></phase>' for i, n in enumerate(names))


def doc(num, ctx: str, phases: str, raman: str) -> str:
    return "\n".join(x for x in (f'<sample num="{num}">', ctx, phases, raman, "</sample>") if x)


def split(text: str) -> tuple[str, str]:
    pre, suf = text.split(MARK)
    return pre, suf


def ctx_text(s: x2.Sample, elements: bool) -> str:
    return x4.elements_line(x4.elements_of(s)) if (elements and s.libs) else x4.libs_text(s)


# ── the rows ──────────────────────────────────────────────────────────
def pieces(s: x2.Sample, rng: random.Random | None = None, *, lookup_only: bool = False, lookup_libs: bool = True, recall: bool = False,
           elements: bool = False) -> list[tuple]:
    """[(kind, index, (prefix, suffix), middle)] for one sample -- the docstring's rows. `rng` draws the label rows'
    bands when the sample's LABELS budget (bands_single / bands_mix) is a number."""
    s = canonical(s)
    names = [n for n, _ in s.phases]
    n = len(names)
    ctx = ctx_text(s, elements)
    out: list[tuple] = []
    if elements and s.libs:
        out.append(("x6:read", None, x4.read_parts(x4.libs_text(s)), x4.elements_of(s)))
    if not s.bands:  # LIBS alone: the one slot, no block
        out.append(("x6:slot", 0, split(doc(1, ctx, phases_text(names[:1], 0), "")), cx._esc(names[0])))
        return out
    if lookup_only:  # a single-phase draw: the phase's own bands as the block, its slot (and its recall)
        own = [(b, r, o) for b, r, o in s.bands if 0 in o]
        out = out if lookup_libs else []
        out.append(("x6:slot", 0, split(doc(1, ctx if lookup_libs else "", phases_text(names[:1], 0), block(s, bands=own))), cx._esc(names[0])))
        if recall:
            out.append(("x6:recall", 0, split(doc(1, "", phases_text(names[:1]), f'<raman resolution_cm1="{s.grid}">{MARK}</raman>')),
                        "".join(band_el(b, r if s.show_rel else None, None) for b, r, _ in sorted(own, key=lambda x: x[0]))))  # fmt: skip
        return out
    out.append(("x6:count", None, split(doc(MARK, ctx, "", block(s))), str(n)))
    for i in range(n):
        out.append(("x6:slot", i, split(doc(n, ctx, phases_text(names[: i + 1], i), block(s))), cx._esc(names[i])))
    lab = labels(s)
    order = [b for b, _, _ in sorted(s.bands, key=lambda x: x[0])]
    budget = LABELS["bands_mix"] if n >= 2 else LABELS["bands_single"]
    chosen = set(order) if budget == "all" else set((rng or random.Random(0)).sample(order, min(len(order), int(budget))))
    for j, b in enumerate(order):
        if b not in chosen:
            continue
        shown = {} if LABELS["mode"] == "masked" else {c: lab[c] for c in order[:j]}
        out.append(("x6:label", j, split(doc(n, ctx, phases_text(names), block(s, shown, blank=b))), str(lab[b])))
    return out


def rows_for_sample(s: x2.Sample, ex: str, rng: random.Random, *, val: bool, **kw) -> list[dict]:
    out = []
    for kind, i, parts, mid in pieces(s, rng, **kw):
        order = cx.ORDERS[rng.random() < 0.5]
        out.append({"ex_id": f"{ex}:{kind}:{'' if i is None else i}".replace("x5:", "x6:", 1), "species": s.phases[0][0], "phases": [p for p, _ in canonical(s).phases],
                    "kind": kind, "variant": s.kind, "order": order, "prompt": fim_wrap(parts[0], "", parts[1], order), "completion": mid,
                    "val": val, "grid": s.grid, "rel": s.show_rel, "libs": bool(s.libs) and ("<libs" in parts[0] + parts[1] or "<elements>" in parts[0] + parts[1]),
                    "libs_bare": bool(s.libs) and s.libs_bare, "phase_index": i if kind != "x6:label" else None, "band_index": i if kind == "x6:label" else None,
                    "n_phases": len(s.phases), "bands_shown": sorted(b for b, _, _ in s.bands), **s.meta})  # fmt: skip
    return out


def worked_example(s: x2.Sample, elements: bool = False) -> str:
    """The sample written out whole (an xml_plain bundle document): the read row filled when there is LIBS, then the
    sample with its phases declared and every band labelled."""
    s = canonical(s)
    names = [n for n, _ in s.phases]
    parts = []
    if elements and s.libs:
        pre, suf = x4.read_parts(x4.libs_text(s))
        parts.append(pre + x4.elements_of(s) + suf)
    parts.append(doc(len(names), ctx_text(s, elements), phases_text(names), block(s, labels(s)) if s.bands else ""))
    return "\n".join(parts)


def census(rows: list[dict]) -> dict:
    """xml6's census for the manifest: rows by kind, the count classes, the slots by phase index, the labels by class
    and by the number of phases, and the label rows a sample."""
    train = [r for r in rows if not r["val"]]
    by_kind = collections.Counter(r["kind"] for r in train)
    counts = collections.Counter(r["completion"] for r in train if r["kind"] == "x6:count")
    lab = [r for r in train if r["kind"] == "x6:label"]
    per_sample = collections.Counter(r["ex_id"].rsplit(":", 2)[0] for r in lab)
    return {"rows_by_kind": dict(sorted(by_kind.items())),
            "count_classes": {k: round(v / max(1, sum(counts.values())), 3) for k, v in sorted(counts.items())},
            "slots_by_phase_index": dict(sorted(collections.Counter(r["phase_index"] for r in train if r["kind"] == "x6:slot").items())),
            "label_classes": {k: round(v / max(1, len(lab)), 3) for k, v in sorted(collections.Counter(r["completion"] for r in lab).items())},
            "label_rows_by_n_phases": dict(sorted(collections.Counter(r["n_phases"] for r in lab).items())),
            "label_rows_a_sample": round(sum(per_sample.values()) / max(1, len(per_sample)), 2),
            "label_mode": LABELS["mode"], "label_bands_single": LABELS["bands_single"], "label_bands_mix": LABELS["bands_mix"]}  # fmt: skip


def main(argv=None) -> int:
    import argparse

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--profile")
    known, _ = pre.parse_known_args(argv)
    if known.profile in PROFILES:
        pr = PROFILES[known.profile]
        LABELS.update(mode=pr["label_mode"], bands_single=pr["label_bands_single"], bands_mix=pr["label_bands_mix"])
    return x5.main(argv, version="xml6", profiles=PROFILES, fact_rows_fn=fact_rows, kind_prefix="x6:", rows_fn=rows_for_sample,
                   worked_fn=worked_example, census_fn=census)


if __name__ == "__main__":
    raise SystemExit(main())
