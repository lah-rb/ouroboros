#!/usr/bin/env python3
"""xml7 (PROCEDURE §28d; the operator's design of 2026-11-03): the basics, one field in and one field out.

Why: p28c's per-band label (xml6) grew the corpus 2.7x for a small gain over p28 / p28b, and counting was its one
clear win (the operator: "the increase in corpus size does not justify the small result ... I don't see a strong
reason to keep the per band label"). This set trains only the single-field pairs and asks whether the "+" skills
(two fields given: bands + elements -> species, the triad, the count, the fill) transfer without being trained:

    lines -> elements      <sample><libs …>…</libs><elements>▢</elements></sample>          every sample with LIBS
    element -> lines       <sample><libs temperature_k="T">▢</libs><elements>Fe</elements></sample>    67 elements
    bands -> species       <sample><phase id="1"><species>▢</species></phase><raman …>…</raman></sample>
      (the slot form)      a mixture's phase i sees phases 1..i-1 named; the slot after the last phase is STOP
    bands -> elements      <sample><raman …>…</raman><elements>▢</elements></sample>        every observed sample
    elements -> bands      <sample><raman …>▢</raman><elements>C Ca O</elements></sample>    singles (the recall draws)
    species -> bands       <sample><phase id="1"><species>X</species></phase><raman …>▢</raman></sample>
    species -> formula     <sample><phase><species>X</species><formula>▢</formula></phase></sample>
    species -> elements    <sample><phase><species>X</species><elements>▢</elements></phase></sample>
    formula -> elements    <sample><phase><formula>F</formula><elements>▢</elements></phase></sample>

STOP is the tokenizer's unused reserved token <|extra_id_0|> (one id, 100256; never trained in OLMo-2, never in our
corpora; kept by decode). The slot rows replace the count: the number of phases is where the model stops. The slot
after the last phase is asked on every multi-phase sample and on every mixture the floor left with one target (its
demoted minor's bands are still in the block: the hard negative), and on `stop_single_share` of the other
single-target samples, so slot 2's two answers (a name, the stop) come out near even.

Slot order (the operator, 2026-11-03: "don't break the tie. If it is ambiguous, either can come first"): phase 1 is
a phase owning the strongest band AS RENDERED (the rel integer); when several phases own a band at that value, or
the sample shows no rel at all (half the samples), any of them can come first and each draw picks one at random.
`next_candidates` is the rule the probes score against.

The read's target is the element set of every phase whose lines are in the block -- a phase the floor demoted
included (xml5 / xml6 wrote the targets' set only: 10.8 % of p28's and 20.6 % of p28c's read rows taught the model to
drop elements whose lines were there). bands -> elements writes the targets' set (what the Raman block supports).

No worked examples (xml_plain): a filled chain trains every "+" shape left to right, and they are the transfer test.
The samplers, the floor and the draws are corpus_xml5's (build / main reused, the rows swapped), at §28's profiles.
The grammar is schema/xml7.rng.

  ./.venv/bin/python corpus_xml7.py --profile budget28d --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --pack-check ~/corpora/rock-olmo-training/v7/pack_check --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json \\
      --out ~/corpora/rock-olmo-training/v7/stage2acb
"""

from __future__ import annotations

import collections
import copy
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import corpus_xml6 as x6  # noqa: E402
import corpus_xml_resolution as cr  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

STOP = "<|extra_id_0|>"
MARK = x6.MARK
TEMPERATURES = tuple(range(8000, 12001, 100))  # corpus_xml_resolution.LIBS_T_RANGE on the samplers' 100 K grid
FACT_ASKS = (("species", "formula"), ("species", "elements"), ("formula", "elements"))  # (given, blank)
#: §28's profiles (p28's draws, not §28b's extra mixtures: the size stays near p28's) with the fact pairs at 8 / 4 a
#: pair, element -> lines at 4 / 2 draws an (element, temperature), and the stop rows' share on single-target samples
PROFILES = {
    "budget28d": {**x5.PROFILES["budget"], "fact_per_blank": 8, "lines_draws": 4, "stop_single_share": 0.1},
    "anneal28d": {**x5.PROFILES["anneal"], "fact_per_blank": 4, "lines_draws": 2, "stop_single_share": 0.1},
}
#: §28e (operator, 2026-11-04): the corrected floor -- 4 own bands for the primary, 2 for every other member, a draw under
#: it skipped and redrawn (no one-phase hard negative) -- and the slot-2 balance set by the singles' stop draws alone:
#: names : stops about 2 : 1 ("2:1 seems like a sane balance to try"); `stop_single_share` sized from the build's census.
LEVERS_28E = {**x5.SAMPLE_LEVERS, "minor_floor": 2, "floor_skip": True}
PROFILES["budget28e"] = {**PROFILES["budget28d"], "sample_levers": LEVERS_28E, "stop_single_share": 0.47}
PROFILES["anneal28e"] = {**PROFILES["anneal28d"], "sample_levers": LEVERS_28E, "stop_single_share": 0.47}
#: set by main() from the profile and the records: the stop share, and every species' element set (the read of a
#: sample whose floor demoted a phase needs the demoted phase's elements)
STOPS: dict = {"single_share": 0.1}
SPECIES_ELEMENTS: dict[str, str] = {}


# ── slot order (pure; tested) ─────────────────────────────────────────
def shown_rel(rel: float) -> int:
    """The rel integer a band is rendered with (corpus_xml6.band_el)."""
    return max(1, int(round(100 * rel)))


def next_candidates(s: x2.Sample, chosen: list[int]) -> list[int]:
    """The phase indices that may take the next slot after `chosen`: the phases owning the strongest band, as rendered,
    that no chosen phase owns -- every phase still open when the sample shows no rel. A phase whose every band a
    chosen phase shares falls back to the strongest band it owns at all (corpus_xml6.canonical's fallback)."""
    left = [i for i in range(len(s.phases)) if i not in chosen]
    if not left:
        return []
    if not s.show_rel:
        return left
    free = [(shown_rel(r), o) for _, r, o in s.bands if o and o <= set(left)]
    pool = free or [(shown_rel(r), o & set(left)) for _, r, o in s.bands if o & set(left)]
    if not pool:
        return left
    top = max(v for v, _ in pool)
    return sorted({i for v, o in pool if v == top for i in o})


def ordered(s: x2.Sample, rng: random.Random) -> x2.Sample:
    """The sample with its phases in a slot order the rule allows, ties drawn by `rng`; owners remapped."""
    order: list[int] = []
    while len(order) < len(s.phases):
        c = next_candidates(s, order)
        order.append(c[0] if len(c) == 1 else rng.choice(c))
    if order == list(range(len(s.phases))):
        return s
    remap = {old: new for new, old in enumerate(order)}
    t = copy.copy(s)
    t.phases = [s.phases[i] for i in order]
    t.bands = [(b, r, frozenset(remap[o] for o in owners)) for b, r, owners in s.bands]
    return t


def valid_order(s: x2.Sample, names: list[str]) -> bool:
    """Whether `names` (a prefix of the slots, species names) is an order the rule allows -- the probes' scoring."""
    idx = {n: i for i, (n, _) in enumerate(s.phases)}
    chosen: list[int] = []
    for n in names:
        if n not in idx or idx[n] not in next_candidates(s, chosen):
            return False
        chosen.append(idx[n])
    return True


# ── element sets ──────────────────────────────────────────────────────
def libs_elements(s: x2.Sample) -> str:
    """The element set the sample's LIBS lines carry: every phase the block was built from, a demoted one included."""
    els = {e for _, es in s.phases for e in es.split()}
    for sp in s.meta.get("demoted") or []:
        els |= set(SPECIES_ELEMENTS[sp].split())
    return " ".join(sorted(els))


# ── text ──────────────────────────────────────────────────────────────
def doc(*parts: str) -> str:
    return "\n".join(["<sample>", *[p for p in parts if p], "</sample>"])


def own_block(s: x2.Sample, own) -> str:
    return "".join(x6.band_el(b, r if s.show_rel else None, None) for b, r, _ in sorted(own, key=lambda x: x[0]))


def lines_text(element: str, temperature_k: int) -> str:
    """An element's reference LIBS lines at `temperature_k` (the generator's, no position jitter), peaks only."""
    block = cx.libs_peaks_block(list(cr._peaks_at(element, temperature_k)), temperature_k, digits=True)
    return block[block.index(">") + 1 : -len("</libs>")]


def fact_parts(given: str, blank: str, species: str, formula: str, elements: str) -> tuple[tuple[str, str], str]:
    """((prefix, suffix), middle) of a fact pair: `given` (species / formula) then `blank` (formula / elements)."""
    if (given, blank) not in FACT_ASKS:
        raise ValueError((given, blank))
    val = {"species": cx._esc(species), "formula": cx._esc(formula), "elements": elements}
    return (f"<sample>\n<phase><{given}>{val[given]}</{given}><{blank}>", f"</{blank}></phase>\n</sample>"), val[blank]


# ── the rows ──────────────────────────────────────────────────────────
def pieces(s: x2.Sample, rng: random.Random, *, lookup_only: bool = False, lookup_libs: bool = True, recall: bool = False,
           elements: bool = False, stop: bool | None = None) -> list[tuple]:
    """[(kind, index, (prefix, suffix), middle)] for one sample. An observed sample: the read (LIBS), bands ->
    elements, a slot per phase and (`stop`, default: a multi-phase sample) the stop slot. A lookup draw (`lookup_only`):
    the read when its LIBS is shown, its slot on its own bands, and (`recall`) species -> bands and elements -> bands.
    A LIBS-only sample: the read alone."""
    s = ordered(s, rng)
    names = [n for n, _ in s.phases]
    n = len(names)
    out: list[tuple] = []
    if elements and s.libs and (lookup_libs or not lookup_only):
        out.append(("x7:read", None, x4.read_parts(x4.libs_text(s)), libs_elements(s)))
    if not s.bands:
        return out
    if lookup_only:
        own = [(b, r, o) for b, r, o in s.bands if 0 in o]
        out.append(("x7:slot", 0, x6.split(doc(x6.phases_text(names[:1], 0), x6.block(s, bands=own))), cx._esc(names[0])))
        if recall:
            grp = own_block(s, own)
            raman = f'<raman resolution_cm1="{s.grid}">{MARK}</raman>'
            out.append(("x7:recall", 0, x6.split(doc(x6.phases_text(names[:1]), raman)), grp))
            out.append(("x7:e2b", 0, x6.split(doc(raman, x4.elements_line(s.phases[0][1]))), grp))
        return out
    block = x6.block(s)
    out.append(("x7:b2e", None, x6.split(doc(block, f"<elements>{MARK}</elements>")), x4.elements_of(s)))
    for i in range(n):
        out.append(("x7:slot", i, x6.split(doc(x6.phases_text(names[: i + 1], i), block)), cx._esc(names[i])))
    if n >= 2 if stop is None else stop:
        out.append(("x7:slot", n, x6.split(doc(x6.phases_text(names + ["?"], n), block)), STOP))
    return out


def rows_for_sample(s: x2.Sample, ex: str, rng: random.Random, *, val: bool, **kw) -> list[dict]:
    """The sample's rows. An observed sample with one target asks the stop slot when it is a mixture the floor cut to
    one (the hard negative) and otherwise on `STOPS["single_share"]` of draws."""
    if s.bands and not kw.get("lookup_only") and len(s.phases) == 1:
        kw["stop"] = s.kind.startswith("mix") or rng.random() < STOPS["single_share"]
    out = []
    for kind, i, parts, mid in pieces(s, rng, **kw):
        order = cx.ORDERS[rng.random() < 0.5]
        out.append({"ex_id": f"{ex}:{kind}:{'' if i is None else i}".replace("x5:", "x7:", 1), "species": s.phases[0][0],
                    "phases": [p for p, _ in s.phases], "kind": kind, "variant": s.kind, "order": order,
                    "prompt": fim_wrap(parts[0], "", parts[1], order), "completion": mid, "val": val, "grid": s.grid, "rel": s.show_rel,
                    "libs": kind == "x7:read", "libs_bare": bool(s.libs) and s.libs_bare, "phase_index": i, "n_phases": len(s.phases),
                    "stop": mid == STOP, "bands_shown": sorted(b for b, _, _ in s.bands), **s.meta})  # fmt: skip
    return out


def fact_rows(rec: cx.XmlRecord, n_per_ask: int, rng: random.Random, *, val: bool) -> list[dict]:
    """species -> formula, species -> elements and formula -> elements, `n_per_ask` draws each (xml5's exclusion of a
    formula carrying HTML)."""
    elements = cx.record_elements(rec)
    if not rec.formula or not elements or re.search(r"</?[A-Za-z]+>", rec.formula):
        return []
    out = []
    for given, blank in FACT_ASKS:
        for d in range(n_per_ask):
            parts, mid = fact_parts(given, blank, rec.species, rec.formula, elements)
            order = cx.ORDERS[rng.random() < 0.5]
            out.append({"ex_id": f"x7:{rec.species}:fact:{given}-{blank}:{d}", "species": rec.species, "phases": [rec.species], "kind": "x7:fact",
                        "variant": "fact", "order": order, "prompt": fim_wrap(parts[0], "", parts[1], order), "completion": mid,
                        "val": val, "grid": None, "rel": None, "libs": False, "libs_bare": False, "phase_index": None, "n_phases": 1,
                        "bands_shown": [], "given": given, "blank": blank})  # fmt: skip
    return out


def element_rows(trained: list[cx.XmlRecord], val_sp: set, profile: dict) -> list[dict]:
    """element -> lines: every element of a trained species at every temperature of the grid, `lines_draws` draws
    each (the FIM order drawn per draw). An element the line generator does not know is skipped."""
    els = sorted({e for r in trained if r.species not in val_sp for e in cx.record_elements(r).split()})
    rng = random.Random("x7-lines")
    out = []
    for el in els:
        for t in TEMPERATURES:
            try:
                mid = lines_text(el, t)
            except (KeyError, ValueError, ZeroDivisionError):
                continue
            if not mid:
                continue
            parts = (f'<sample>\n<libs temperature_k="{t}">', f"</libs>\n{x4.elements_line(el)}\n</sample>")
            for d in range(profile["lines_draws"]):
                order = cx.ORDERS[rng.random() < 0.5]
                out.append({"ex_id": f"x7:{el}:lines:{t}:{d}", "species": el, "phases": [], "kind": "x7:lines", "variant": "element",
                            "order": order, "prompt": fim_wrap(parts[0], "", parts[1], order), "completion": mid, "val": False,
                            "grid": None, "rel": None, "libs": True, "libs_bare": False, "phase_index": None, "n_phases": 0,
                            "bands_shown": [], "temperature_k": t})  # fmt: skip
    return out


def census(rows: list[dict]) -> dict:
    """xml7's census for the manifest: rows by kind, the slot decisions by slot (a name or the stop), the read rows
    whose target carries a demoted phase's elements, the fact pairs and the elements with lines."""
    train = [r for r in rows if not r["val"]]
    by_kind = collections.Counter(r["kind"] for r in train)
    slots = collections.Counter((r["phase_index"] + 1, "stop" if r["completion"] == STOP else "name") for r in train if r["kind"] == "x7:slot")
    return {"rows_by_kind": dict(sorted(by_kind.items())),
            "slot_decisions": {f"slot {k} {w}": v for (k, w), v in sorted(slots.items())},
            "stop_rows_by_variant": dict(sorted(collections.Counter(r["variant"] for r in train if r.get("stop")).items())),
            "read_rows_with_a_demoted_phase": sum(1 for r in train if r["kind"] == "x7:read" and r.get("demoted")),
            "fact_pairs": dict(sorted(collections.Counter(f"{r['given']} -> {r['blank']}" for r in train if r["kind"] == "x7:fact").items())),
            "elements_with_lines": len({r["species"] for r in train if r["kind"] == "x7:lines"}),
            "slot_rows_without_rel": sum(1 for r in train if r["kind"] == "x7:slot" and r["n_phases"] > 1 and not r["rel"])}  # fmt: skip


def main(argv=None) -> int:
    import argparse

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--profile")
    pre.add_argument("--src")
    known, _ = pre.parse_known_args(argv)
    if known.profile in PROFILES:
        STOPS.update(single_share=PROFILES[known.profile]["stop_single_share"])
    if known.src:
        recs = json.load(open(os.path.join(os.path.expanduser(known.src), "docs", "xml_records.json")))
        SPECIES_ELEMENTS.update({r["species"]: cx.record_elements(cx.XmlRecord(**r)) for r in recs["trained"]})
    return x5.main(argv, version="xml7", profiles=PROFILES, fact_rows_fn=fact_rows, kind_prefix="x7:", rows_fn=rows_for_sample,
                   worked_fn=lambda s, el: None, census_fn=census, extra_rows_fn=element_rows)


if __name__ == "__main__":
    raise SystemExit(main())
