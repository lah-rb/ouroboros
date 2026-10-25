#!/usr/bin/env python3
"""The resolution stage-2 arm (PROCEDURE §22h; rock venv).

WHY. §22g showed the backward lookup IS learnable (bands → name 0.00 → 0.47 on trained
species) but as exact strings: a 1 cm-1 shift erased it. The tokenizer makes this easy to
fall into — OLMo-2 writes every three-digit band as ONE token, so 493 and 495 are unrelated
symbols. This arm keeps §22g's structure and changes only how the spectral cues are shown.

WHAT. Every backward row whose cues include bands is a FRESH INSTRUMENT DRAW
(synth_variance.sample_raman: lab / portable / handheld at .50 / .35 / .15, class-scaled
Gaussian position error, and the calibrated 25 % of non-lab units with a constant 4–9 cm-1
offset; no band loss, no re-ranking — that is the next arm). The jittered positions are
ROUNDED to the class's resolution grid and the grid is written into the record:

    <raman resolution_cm1="5"><top>1005</top><next>495</next><next>415</next><next>1140</next></raman>

    grid: lab 1, portable 5, handheld 10 cm-1

At a coarse grid most draws of a band land on the same rounded value, so the exact lookup
§22g proved learnable can generalise by COVERAGE; at grid 1 it needs genuine numeric
proximity. Mixing grids separates the two, and the field names the grid.

Everything else is §22g: §22's rows minus identity kept byte-identical; the 10 TRAIN_PAIRS;
formula → name, lines → name and lines → formula (no bands) repeated exactly as in §22g;
LIBS lines exact. Exposures per species: 16 for bands → name and bands + lines → name
(coverage of the grids), 8 for every other pair. Val species get two fresh draws per pair.

  ./.venv/bin/python corpus_xml_resolution.py --out ~/corpora/rock-olmo-training/v6/stage2r

§22i (--digits --jitter-lines --out v6/stage2d): the same arm, with band and line values
written digit by digit (corpus_xml.digit_str) and EVERY row that shows LIBS lines drawing
fresh line positions (synth_variance.LIBS_POS_JITTER: ±U(0.02, 0.10) nm, random sign per
line) — §22h left the lines exact and the model routed identification through them. The
band draws are identical to §22h's (same seed namespace), so on the bands only the
rendering changes.

§22j (--exposures "bands>name=64,bands+lines>name=16,formula>name=8" --digits --jitter-lines
--out v6/stage2b): the budget arm. Rows per species set per pair; a TRAIN_PAIR left out of
the spec is not rendered. Draw k of a pair is the same draw in every arm (the seed key is
species, split, kind, k), so the first 16 bands → name draws are §22i's and the rest are new.
Val species keep two draws of each rendered pair.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import functools
import json
import math
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import corpus_xml as cx  # noqa: E402
import corpus_xml_granular as cg  # noqa: E402
import synth_variance as sv  # noqa: E402
from fim_transform import fim_wrap  # noqa: E402

GRID = {"lab": 1, "portable": 5, "handheld": 10}
#: §23f pairs, rendered only when --exposures names them (TRAIN_PAIRS stays the older recipes' set)
LIBS_PAIRS = ((("lines",), "elements"), (("bands", "elements"), "name"))
#: §23g abundance pairs (--libs-saha): the chain's composition step and its identification route; §23h adds the
#: element-masked step (lines alone -> composition), rendered only when --exposures names it
ABUNDANCE_PAIRS = ((("lines", "elements"), "composition"), (("bands", "composition"), "name"), (("lines",), "composition"))
#: §23h (--vary-composition): each composition row draws its own composition around the species' (lines regenerated)
COMPOSITION_TRUE_SHARE = 0.25  # rows that keep the species' true composition
COMPOSITION_SIGMA = 0.35  # per-element log-normal factor on the counts...
COMPOSITION_CLIP = (0.5, 2.0)  # ...clipped to x0.5-2, then renormalised by the at% rendering
LIBS_T_RANGE = (8000, 12000)  # libs_layer.TEMPERATURE_PAIR: the LIBS plasma window a row's temperature is drawn from
NE_LOG10_RANGE = (16.0, 18.0)  # §23g: n_e drawn log-uniform over 1e16-1e18 cm^-3 and stated in the block
NOISE_SIGMA_RANGE = (0.10, 0.20)  # §23g: per-row multiplicative (log-normal) intensity noise, 10-20 %
COMPOSITION_TABLE = os.path.expanduser("~/corpora/rock-olmo-training/composition_table.json")
HEADLINE = ("g:bands>name", "g:bands+lines>name")
EXPOSURES_HEADLINE = 16
EXPOSURES_OTHER = 8
BAND_CUES = ("bands", "bands1", "bands2", "bands3")


def quantize(x: float, grid: int) -> int:
    return int(grid * round(x / grid))


def draw(rec: cx.XmlRecord, *key: object) -> tuple[cx.XmlRecord, int, str, float]:
    """(record with jittered + rounded bands, grid, instrument class, unit offset)."""
    rng = sv.rng_for("s2r", rec.species, *key)
    inst = sv.sample_raman(rng)
    grid = GRID[inst.klass]
    bands = [quantize(b + sv.jitter_raman(rng, inst), grid) for b in rec.bands]
    return dataclasses.replace(rec, bands=bands), grid, inst.klass, inst.offset_cm1


def jitter_lines(rec: cx.XmlRecord, *key: object) -> cx.XmlRecord:
    rng = sv.rng_for("s2d-lines", rec.species, *key)
    lo, hi = sv.LIBS_POS_JITTER
    return dataclasses.replace(rec, libs=[round(x + rng.choice((-1, 1)) * rng.uniform(lo, hi), 2) for x in rec.libs])


@functools.lru_cache(maxsize=None)
def _peaks_at(formula: str, temperature_k: int) -> tuple[tuple[float, float], ...]:
    from libs_layer import predict_species_lines

    return tuple((round(ln["wavelength_nm_air"], 2), ln["relative_intensity"])
                 for g in predict_species_lines(formula, float(temperature_k)) for ln in g["lines"])


def libs_draw(rec: cx.XmlRecord, *key: object, jitter: bool = True) -> tuple[list[tuple[float, float]], int]:
    """§23f: one measured LIBS spectrum — a plasma temperature drawn from LIBS_T_RANGE (100 K steps),
    every element's predicted lines at that temperature, positions jittered as §22i's lines were."""
    rng = sv.rng_for("s2f-libs", rec.species, *key)
    t = int(round(rng.uniform(*LIBS_T_RANGE) / 100.0) * 100)
    lo, hi = sv.LIBS_POS_JITTER
    peaks = [(round(nm + (rng.choice((-1, 1)) * rng.uniform(lo, hi) if jitter else 0.0), 2), rel)
             for nm, rel in _peaks_at(rec.formula, t)]
    return peaks, t


@functools.lru_cache(maxsize=1)
def _composition_table(path: str = COMPOSITION_TABLE) -> dict:
    return json.load(open(path))["species"] if os.path.exists(path) else {}


def abundance_composition(rec: cx.XmlRecord) -> dict[str, float] | None:
    """§23g: the composition a species' Saha spectra and abundance rows use, or None (no abundance).
    None when composition_resolver skipped it, when its elements are not exactly the record's LIBS
    elements, or when an element's lines carry no transition probabilities (no Saha intensity)."""
    r = _composition_table().get(rec.species)
    if not r or r.get("basis") == "skip" or not r.get("composition"):
        return None
    comp = r["composition"]
    if set(comp) != set(cx.record_elements(rec).split()):
        return None
    if any(g.get("basis") == "nist_listed" for g in rec.libs_groups):
        return None
    return comp


def composition_draw(rec: cx.XmlRecord, composition: dict[str, float], *key: object) -> dict[str, float]:
    """§23h: one row's composition. With COMPOSITION_TRUE_SHARE the species' own; otherwise every element's count times
    exp(N(0, COMPOSITION_SIGMA)) clipped to COMPOSITION_CLIP. The element set never changes, so step 1's answer stands;
    only the stoichiometry moves, and the lines are regenerated from it, so only the lines can carry the answer."""
    rng = sv.rng_for("s23h-comp", rec.species, *key)
    if rng.random() < COMPOSITION_TRUE_SHARE:
        return dict(composition)
    lo, hi = COMPOSITION_CLIP
    return {el: n * min(hi, max(lo, math.exp(rng.gauss(0.0, COMPOSITION_SIGMA)))) for el, n in sorted(composition.items())}


def ne_str(n_e: float) -> str:
    """Two significant figures, plain exponent: 3.2e17."""
    m, e = f"{n_e:.1e}".split("e")
    return f"{m}e{int(e)}"


def saha_draw(
    rec: cx.XmlRecord, composition: dict[str, float], *key: object, jitter: bool = True
) -> tuple[list[tuple[float, str]], int, str]:
    """§23g: one measured LIBS spectrum in the Saha form. T drawn from LIBS_T_RANGE (100 K steps), n_e
    log-uniform over NE_LOG10_RANGE (stated, two significant figures), libs_saha's cross-element
    intensities on libs_layer's line selection, each line multiplied by exp(N(0, σ)) with σ drawn per
    row from NOISE_SIGMA_RANGE, renormalised to the strongest = 100 at two significant figures, and
    positions jittered as §22i's lines were."""
    import libs_saha as S

    rng = sv.rng_for("s23g-libs", rec.species, *key)
    t = int(round(rng.uniform(*LIBS_T_RANGE) / 100.0) * 100)
    n_e = float(ne_str(10 ** rng.uniform(*NE_LOG10_RANGE)))
    sigma = rng.uniform(*NOISE_SIGMA_RANGE)
    lines = S.saha_lines(rec.formula, float(t), n_e, composition)
    noisy = [l["saha_intensity"] * math.exp(rng.gauss(0.0, sigma)) for l in lines]
    peak = max(noisy)
    lo, hi = sv.LIBS_POS_JITTER
    peaks = [(round(l["wavelength_nm_air"] + (rng.choice((-1, 1)) * rng.uniform(lo, hi) if jitter else 0.0), 2),
              S.sig2(100.0 * v / peak)) for l, v in zip(lines, noisy)]  # fmt: skip
    return peaks, t, ne_str(n_e)


def jittered_rows(
    rec: cx.XmlRecord, cues: tuple[str, ...], target: str, n: int, *, val: bool, ns: str,
    digits: bool = False, jitter_libs: bool = False, libs_full: bool = False, libs_saha: bool = False,
    vary_composition: bool = False,
) -> list[dict]:
    """`libs_full` (§23f): rows that show LIBS show the MEASURED form (cx.libs_peaks_block) at a drawn
    temperature instead of the four-line block. `libs_saha` (§23g): for a species with an abundance
    composition, the measured form is the Saha one (cross-element intensities, stated n_e, intensity
    noise), and the composition pairs can be rendered; other species keep the per-element form."""
    kind = cg.pair_kind(cues, target)
    both = cg._both_blocks(cues, target)
    has_bands = any(c in BAND_CUES for c in cues)
    comp = abundance_composition(rec) if libs_saha else None
    if ("composition" in cues or target == "composition") and comp is None:
        return []  # no abundance for this species: its composition pairs are not rendered
    rows = []
    for k in range(n):
        if has_bands:
            jrec, grid, klass, off = draw(rec, ns, kind, k)
        else:
            jrec, grid, klass, off = rec, None, "none", 0.0
        peaks, t_k, n_e = None, None, None
        row_comp = composition_draw(rec, comp, ns, kind, k) if (vary_composition and target == "composition") else comp
        if libs_full and "lines" in cues and row_comp is not None:
            peaks, t_k, n_e = saha_draw(rec, row_comp, ns, kind, k, jitter=jitter_libs)
        elif libs_full and "lines" in cues:
            peaks, t_k = libs_draw(rec, ns, kind, k, jitter=jitter_libs)
        elif jitter_libs and "lines" in cues:
            jrec = jitter_lines(jrec, ns, kind, k)
        order = cx.ORDERS[k % 2]
        libs_first = both and (k // 2) % 2 == 1
        text = cx.stripped_record(jrec, set(cues), target, libs_first=libs_first, raman_resolution=grid, digits=digits,
                                  libs_peaks=peaks, libs_temperature=t_k, libs_electron_density=n_e, composition=row_comp)
        pre, suf = text.split(cx.BLANK)
        rows.append(
            {
                "ex_id": f"xmlr:{rec.species}:{kind}:{ns}{k}",
                "species": rec.species,
                "kind": kind,
                "variant": "stripped·jitter",
                "perm": "libs_first" if libs_first else "raman_first",
                "order": order,
                "prompt": fim_wrap(pre, "", suf, order),
                "completion": cx.stripped_answer(rec, target, composition=row_comp),
                "val": val,
                "instrument": klass,
                "grid": grid,
                "offset": off,
                "bands_shown": jrec.bands,
                "lines_shown": peaks if peaks is not None else jrec.libs,
                **({"temperature_k": t_k} if t_k else {}),
                **({"electron_density_cm3": n_e, "libs_form": "saha"} if n_e else {}),
                **({"composition_varied": row_comp != comp} if vary_composition and target == "composition" else {}),
            }
        )
    return rows


def parse_exposures(spec: str) -> dict[str, int]:
    """'bands>name=64,formula>name=8' -> {'g:bands>name': 64, 'g:formula>name': 8}; every
    key must name a TRAIN_PAIR."""
    known = {cg.pair_kind(c, tg) for c, tg in cg.TRAIN_PAIRS + LIBS_PAIRS + ABUNDANCE_PAIRS}
    out = {}
    for part in filter(None, (x.strip() for x in spec.split(","))):
        key, n = part.rsplit("=", 1)
        kind = key if key.startswith("g:") else "g:" + key
        if kind not in known:
            raise SystemExit(f"--exposures: {key} is not a trained pair ({sorted(known)})")
        out[kind] = int(n)
    return out


def rows_for(
    rec: cx.XmlRecord, *, val: bool, digits: bool = False, jitter_libs: bool = False, exposures: dict[str, int] | None = None,
    libs_full: bool = False, libs_saha: bool = False, vary_composition: bool = False,
) -> list[dict]:
    """`exposures` (§22j) sets the train rows per pair and drops the pairs it omits; None is
    §22h/§22i's allocation (16 for the headline pairs, 8 for the rest, all ten pairs)."""
    out = []
    for cues, target in cg.TRAIN_PAIRS + ((LIBS_PAIRS + (ABUNDANCE_PAIRS if libs_saha else ())) if exposures else ()):
        kind = cg.pair_kind(cues, target)
        if exposures is not None and kind not in exposures:
            continue
        n_train = exposures[kind] if exposures is not None else (EXPOSURES_HEADLINE if kind in HEADLINE else EXPOSURES_OTHER)
        if any(c in BAND_CUES for c in cues) or ((jitter_libs or libs_full) and "lines" in cues):
            n = 2 if val else n_train
            out += jittered_rows(rec, cues, target, n, val=val, ns="v" if val else "t", digits=digits, jitter_libs=jitter_libs,
                                 libs_full=libs_full, libs_saha=libs_saha, vary_composition=vary_composition)
        else:
            out += cg.granular_rows(rec, val=val, pairs=((cues, target),), exposures=0 if val else n_train)
    return out


def abundance_census(trained: list[cx.XmlRecord], val_sp: set[str], rows: list[dict]) -> dict:
    """§23g: who gets abundance rows and why not, by composition basis."""
    table = _composition_table()
    why = collections.Counter()
    basis = collections.Counter()
    for rec in trained:
        if rec.species in val_sp:
            continue
        comp = abundance_composition(rec)
        if comp is not None:
            basis[table[rec.species]["basis"]] += 1
            continue
        r = table.get(rec.species)
        if not r:
            why["not in composition_table"] += 1
        elif r.get("basis") == "skip":
            why["resolver skip"] += 1
        elif any(g.get("basis") == "nist_listed" for g in rec.libs_groups):
            why["an element without transition probabilities"] += 1
        else:
            why["composition elements differ from the record's LIBS elements"] += 1
    saha_rows = sum(1 for r in rows if r.get("libs_form") == "saha")
    return {"species_with_abundance_by_basis": dict(basis), "species_without_abundance": dict(why), "saha_form_train_rows": saha_rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/corpora/rock-olmo-training/v6/stage2"))
    ap.add_argument("--out", default=os.path.expanduser("~/corpora/rock-olmo-training/v6/stage2r"))
    ap.add_argument("--digits", action="store_true", help="§22i: band and line values digit by digit")
    ap.add_argument("--jitter-lines", action="store_true", help="§22i: fresh LIBS line draws in every row that shows lines")
    ap.add_argument("--exposures", default="", help="§22j: train rows per pair, e.g. 'bands>name=64,formula>name=8'; omitted pairs dropped")
    ap.add_argument("--libs-full", action="store_true", help="§23f: LIBS rows in the measured form at drawn temperatures")
    ap.add_argument("--libs-saha", action="store_true", help="§23g: the Saha measured form + the composition pairs (needs --libs-full)")
    ap.add_argument("--vary-composition", action="store_true", help="§23h: every composition row draws its own composition (needs --libs-saha)")
    args = ap.parse_args()
    if args.vary_composition and not args.libs_saha:
        raise SystemExit("--vary-composition varies the abundance rows: give --libs-saha too")
    if args.libs_saha and not args.libs_full:
        raise SystemExit("--libs-saha shapes the measured form: give --libs-full too")
    exposures = parse_exposures(args.exposures) if args.exposures else None
    from package import load_tokenizer

    t0 = time.time()
    tok = load_tokenizer()
    src_docs = os.path.join(args.src, "docs")
    recs = json.load(open(os.path.join(src_docs, "xml_records.json")))
    trained = [cx.XmlRecord(**r) for r in recs["trained"]]
    val_sp = {r.species for r in trained if cx.is_val(f"xml:{r.species}")}
    kept = []
    with open(os.path.join(src_docs, "xml_fim.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["kind"] != "identity":
                kept.append(r)
    new_train, new_val = [], []
    for rec in trained:
        (new_val if rec.species in val_sp else new_train).extend(
            rows_for(rec, val=rec.species in val_sp, digits=args.digits, jitter_libs=args.jitter_lines, exposures=exposures,
                     libs_full=args.libs_full, libs_saha=args.libs_saha, vary_composition=args.vary_composition)
        )
    P = tok([r["prompt"] for r in new_train], add_special_tokens=False)["input_ids"]
    C = tok([r["completion"] for r in new_train], add_special_tokens=False)["input_ids"]
    new_tokens = sum(len(p) + len(c) + 1 for p, c in zip(P, C))
    tokens_by_kind = collections.Counter()
    for r, p, c in zip(new_train, P, C):
        tokens_by_kind[r["kind"]] += len(p) + len(c) + 1
    out_docs = os.path.join(args.out, "docs")
    os.makedirs(out_docs, exist_ok=True)
    with open(os.path.join(out_docs, "xml_fim.jsonl"), "w", encoding="utf-8") as fh:
        for r in kept + new_val + new_train:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    for f in ("xml_plain.jsonl", "xml_records.json"):
        shutil.copyfile(os.path.join(src_docs, f), os.path.join(out_docs, f))
    jit = [r for r in new_train if r.get("grid")]
    by_class = collections.Counter(r["instrument"] for r in jit)
    canon = {r.species: r.bands for r in trained}
    unchanged = collections.defaultdict(lambda: [0, 0])
    for r in jit:
        c = canon[r["species"]]
        for a, b in zip(r["bands_shown"], c):
            u = unchanged[r["instrument"]]
            u[0] += a == b
            u[1] += 1
    distinct = collections.defaultdict(set)
    for r in jit:
        if r["kind"] == "g:bands>name":
            distinct[r["species"]].add(tuple(r["bands_shown"]))
    man = {
        "arm": "budget (§22j)" if exposures else ("digits + jittered lines (§22i)" if args.digits else "resolution (§22h)"),
        "digits": args.digits,
        "jitter_lines": args.jitter_lines,
        "libs_full": args.libs_full,
        "libs_saha": args.libs_saha,
        "vary_composition": args.vary_composition,
        **({"abundance": abundance_census(trained, val_sp, new_train)} if args.libs_saha else {}),
        "grid": GRID,
        "exposures": {"per_pair": exposures} if exposures else {"headline": EXPOSURES_HEADLINE, "other": EXPOSURES_OTHER, "headline_pairs": HEADLINE},
        "train_rows_new": len(new_train),
        "train_tokens_new": new_tokens,
        "val_rows_new": len(new_val),
        "kept_rows": {"train": sum(1 for r in kept if not r.get("val")), "val": sum(1 for r in kept if r.get("val"))},
        "rows_by_kind": dict(sorted(collections.Counter(r["kind"] for r in new_train).items())),
        "train_tokens_by_kind": dict(sorted(tokens_by_kind.items())),
        "jittered_rows_by_instrument": dict(by_class),
        "share_of_bands_shown_equal_to_canonical": {k: round(v[0] / v[1], 3) for k, v in unchanged.items()},
        "distinct_band_tuples_per_species_bands_to_name_mean": round(sum(len(v) for v in distinct.values()) / max(1, len(distinct)), 2),
        "species_trained": len(trained) - len(val_sp),
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    json.dump(man, open(os.path.join(args.out, "docs_manifest.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in man.items() if k not in ("rows_by_kind", "train_tokens_by_kind")}, indent=1))
    print(f"[{time.time()-t0:.0f}s] new train rows {len(new_train):,} = {new_tokens:,} tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
