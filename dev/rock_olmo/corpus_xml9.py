#!/usr/bin/env python3
"""xml9 (PROCEDURE §31; the operator's rulings of 2026-11-09): xml8's rows plus the assignment row. p30-s2a's recipe
with the assignment component added and nothing else ("let's take the p30-s2a's base recipe ... and just add the
assignment component. Once we have this as a baseline we can see how adding in cross training elements ... moves the
base"). The new row, the prediction line last, the name given:

    <sample>
    <elements>Al Ba Ca …</elements>                        (when the sample has LIBS, as elslot's line)
    <raman …>the bands NOT yet assigned to an earlier phase</raman>
    <phase id="1"><species>A</species></phase>…<phase id="k"><species>K</species></phase>
    <assign id="k" content="bands">▢</assign>              -> one 0 / 1 a band of the block above, in block order:
    </sample>                                                  1 = phase k's band, 0 = left for the next step

One row a phase of every observed sample with bands (not the lookups, whose block is the phase's own bands): phase
k's block is the remainder after phases 1..k-1's bands are removed, as the chain re-renders it in deployment; a band
two phases share goes to the first that owns it; impurity bands are 0 at every step -- what the stop leaves. A clean
single's assignment is all ones, the floor the model must also learn, drawn on `assign_clean_share` of such samples
so the row does not double the corpus (`--plan` prints the share). `content` names the instrument's items the digits
run over, so a LIBS assignment ("lines") is specified under the same grammar later. Everything else is corpus_xml8:
the read, the slot rows on the FULL block as xml8 trained them, the fact pairs, the pair plan, the census (the
remainder-block NAME rows are not here: the baseline measures the assign row alone; §31's "cross training elements"
come after). The grammar is schema/xml9.rng; every row's kind is `x9:…`.

  ./.venv/bin/python corpus_xml9.py --profile budget31 --src ~/corpora/rock-olmo-training/v7/stage2fb \\
      --pack-check ~/corpora/rock-olmo-training/v7/pack_check --real-pool ~/corpora/rock-olmo-training/v7/stage2s_real/real_pool.json \\
      --out ~/corpora/rock-olmo-training/v7/stage2a9b [--plan]
"""

from __future__ import annotations

import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import corpus_xml as cx  # noqa: E402
import corpus_xml2 as x2  # noqa: E402
import corpus_xml4 as x4  # noqa: E402
import corpus_xml5 as x5  # noqa: E402
import corpus_xml6 as x6  # noqa: E402
import corpus_xml7 as x7  # noqa: E402
import corpus_xml8 as x8  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

STOP = x8.STOP
MARK = x8.MARK
ASSIGN_CLEAN_SHARE = 0.25  # the share of clean singles (an all-ones assignment) that get an assign row
PROFILES = {
    "budget31": {**x8.PROFILES["budget30"], "assign_clean_share": ASSIGN_CLEAN_SHARE},
    "anneal31": {**x8.PROFILES["anneal30"], "assign_clean_share": ASSIGN_CLEAN_SHARE},
}
ASSIGN: dict = {"clean_share": ASSIGN_CLEAN_SHARE, "form": "mask"}  # set by main() from the profile; corpus_xml10 sets form "bands"


# ── the assignment row ────────────────────────────────────────────────
def mask(remaining: list, k: int) -> list[str]:
    """One digit a band of `remaining` (position order): 1 when phase k owns the band."""
    return ["1" if k in o else "0" for _, _, o in sorted(remaining, key=lambda x: x[0])]


def written_bands(remaining: list, k: int) -> str:
    """Form 3 (§31b, corpus_xml10): phase k's bands of `remaining` written out as the grammar's band elements, in
    block order, the position only (`<band>1 8 6</band>`, no rel) -- the content-addressed twin of the mask."""
    return "".join(x6.band_el(b, None, None) for b, _, o in sorted(remaining, key=lambda x: x[0]) if k in o)


def assign_middle(remaining: list, k: int) -> str:
    """The assign row's completion: the mask (xml9) or the bands written out (xml10), by ASSIGN["form"]."""
    return written_bands(remaining, k) if ASSIGN["form"] == "bands" else " ".join(mask(remaining, k))


def assign_parts(s: x2.Sample, names: list[str], k: int, remaining: list) -> tuple[str, str]:
    """((prefix, suffix)) of phase k's assign document: the elements line when the sample has LIBS, the remainder
    block, the phases declared up to k, then the assign line with the blank."""
    el = x4.elements_line(x4.elements_of(s)) if s.libs else ""
    line = f'<assign id="{k + 1}" content="bands">{MARK}</assign>'
    return x6.split(x8.doc(el, x6.block(s, bands=remaining), x6.phases_text(names[: k + 1]), line))


def assign_pieces(s: x2.Sample, rng: random.Random) -> list[tuple]:
    """[(kind, k, (prefix, suffix), middle)] for an ORDERED observed sample: phase k's row over the remainder after
    phases 1..k-1, skipped when nothing of phase k is left (its bands all shared with earlier phases) and, for a clean
    single (all ones), drawn on ASSIGN["clean_share"]."""
    names = [n for n, _ in s.phases]
    remaining = sorted(s.bands, key=lambda x: x[0])
    out: list[tuple] = []
    for k in range(len(names)):
        if not any(k in o for _, _, o in remaining):
            continue
        m = mask(remaining, k)
        clean = len(names) == 1 and all(d == "1" for d in m)
        if not clean or rng.random() < ASSIGN["clean_share"]:
            out.append(("x9:assign", k, assign_parts(s, names, k, remaining), assign_middle(remaining, k)))
        remaining = [(b, r, o) for b, r, o in remaining if k not in o]
    return out


def pieces(s: x2.Sample, rng: random.Random, *, lookup_only: bool = False, lookup_libs: bool = True, elements: bool = False,
           stop: bool | None = None) -> list[tuple]:
    """xml8's pieces (the read, the slot rows on the full block, the stop) plus the assign rows, from ONE ordering of
    the sample so the names declared agree across its rows; a lookup draw gets no assign row."""
    s = x7.ordered(s, rng)
    names = [n for n, _ in s.phases]
    n = len(names)
    out: list[tuple] = []
    if elements and s.libs and (lookup_libs or not lookup_only):
        out.append(("x9:read", None, x4.read_parts(x4.libs_text(s)), x7.libs_elements(s)))
    if not s.bands:
        return out
    kind = "x9:" + x8.form_of(s)
    if lookup_only:
        own = [(b, r, o) for b, r, o in s.bands if 0 in o]
        out.append((kind, 0, x8.slot_parts(s, names[:1], 0, own=own), cx._esc(names[0])))
        return out
    for i in range(n):
        out.append((kind, i, x8.slot_parts(s, names[: i + 1], i), cx._esc(names[i])))
    if n >= 2 if stop is None else stop:
        out.append((kind, n, x8.slot_parts(s, names + ["?"], n), STOP))
    out += assign_pieces(s, rng)
    return out


def rows_for_sample(s: x2.Sample, ex: str, rng: random.Random, *, val: bool, **kw) -> list[dict]:
    """xml8's rows_for_sample over xml9's pieces: the stop rule unchanged; an assign row carries its mask's length
    and ones for the census."""
    kw.pop("recall", None)
    if s.bands and not kw.get("lookup_only") and len(s.phases) == 1:
        kw["stop"] = s.kind.startswith("mix") or rng.random() < x8.STOPS[x8.form_of(s)]
    out = []
    for kind, i, parts, mid in pieces(s, rng, **kw):
        order = cx.ORDERS[rng.random() < 0.5]
        row = {"ex_id": f"{ex}:{kind}:{'' if i is None else i}".replace("x5:", "x9:", 1), "species": s.phases[0][0],
               "phases": [p for p, _ in s.phases], "kind": kind, "variant": s.kind, "order": order, "form": kind[3:],
               "prompt": fim_wrap(parts[0], "", parts[1], order), "completion": mid, "val": val, "grid": s.grid, "rel": s.show_rel,
               "libs": bool(s.libs), "libs_bare": bool(s.libs) and s.libs_bare, "phase_index": i, "n_phases": len(s.phases),
               "stop": mid == STOP, "bands_shown": sorted(b for b, _, _ in s.bands), **s.meta}  # fmt: skip
        if kind == "x9:assign":  # the mask's length = the bands in the block; its ones = the bands phase k owns (either form)
            n_block = (parts[0] + parts[1]).count("<band")
            ones = mid.count("<band") if ASSIGN["form"] == "bands" else mid.split().count("1")
            row.update(mask_len=n_block, ones=ones)
        out.append(row)
    return out


def census(rows: list[dict]) -> dict:
    """xml8's census (its kinds read as x8's) plus the assign rows: their count, by phase count, the all-ones share,
    the mean mask length, the share of zeros, and the clean singles drawn."""
    as8 = [{**r, "kind": "x8:" + r["kind"][3:]} if r["kind"].startswith("x9:") else r for r in rows]
    out = x8.census(as8)
    train = [r for r in rows if not r["val"] and r["kind"] == "x9:assign"]
    by_n = collections.Counter(f"{r['n_phases']} phases, slot {r['phase_index'] + 1}" for r in train)
    digits = sum(r["mask_len"] for r in train)
    ones = sum(r["ones"] for r in train)
    out["assign"] = {"rows": len(train), "by_phases_and_slot": dict(sorted(by_n.items())),
                     "all_ones_share": round(sum(r["ones"] == r["mask_len"] for r in train) / max(1, len(train)), 4),
                     "mask_len_mean": round(digits / max(1, len(train)), 2), "zero_share": round(1 - ones / max(1, digits), 4),
                     "clean_single_rows": sum(r["n_phases"] == 1 and r["ones"] == r["mask_len"] for r in train),
                     "with_libs": sum(r["libs"] for r in train), "clean_share_lever": ASSIGN["clean_share"]}  # fmt: skip
    return out


# ── main ──────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    import argparse

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--profile")
    pre.add_argument("--src")
    known, _ = pre.parse_known_args(argv)
    if known.profile in PROFILES:
        x8.STOPS.update(PROFILES[known.profile]["stop_shares"])
        ASSIGN["clean_share"] = float(PROFILES[known.profile]["assign_clean_share"])
    if known.src:
        recs = json.load(open(os.path.join(os.path.expanduser(known.src), "docs", "xml_records.json")))
        x8.SPECIES_ELEMENTS.update({r.species: cx.record_elements(r) for r in x8.load_records(recs)})
    return x5.main(argv, version="xml9", profiles=PROFILES, fact_rows_fn=x7.fact_rows, kind_prefix="x9:", rows_fn=rows_for_sample,
                   worked_fn=lambda s, el: None, census_fn=census, plan_fn=x8.plan_rows, avoid_fn=x8.avoid_pairs, records_fn=x8.load_records)


if __name__ == "__main__":
    raise SystemExit(main())
