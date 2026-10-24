"""Cross-element LIBS line intensities through Saha–Boltzmann (§23g).

WHY THIS EXISTS. libs_layer predicts each element's lines with a Boltzmann weight, normalised to 100
WITHIN one element and stage, and refuses to compare elements: that needs the partition functions
U_s(T) and the Saha ionisation balance, which it did not have. nist_asd_full holds both inputs: every
stage I-III energy level (g, E) up to the ionisation limit, and every ionisation energy. With them,
an optically thin plasma in local thermodynamic equilibrium (the calibration-free LIBS assumptions)
emits a line of element el in stage s with

    I  ∝  x_el · f_s(T, n_e) · g_k A_ki exp(−E_k / kT) / (U_s(T) · λ)

where x_el is the element's atomic fraction and f_s its fraction in stage s (Saha). So intensities
now compare ACROSS elements, and composition (Fe:O, major against minor) enters the spectrum.

ASSUMPTIONS, STATED, NOT HIDDEN (§23g rulings, 2026-10-23):
  * LTE, optically thin (no self-absorption), stoichiometric ablation, no ambient atmosphere.
  * Stages I-III in the balance (III is not negligible for Ca, Sr, Ba, REE at 12 kK and low n_e);
    lines are drawn from I and II, as the records always were.
  * Partition functions sum every bound level below the ionisation limit; no lowering of the
    ionisation potential (~0.1 eV at 1e17 cm^-3). A stage with no level list falls back to its ground
    level's g and is labelled u_basis="ground_only".
  * Elements whose lines carry no transition probabilities (libs_layer's "nist_listed" basis) have no
    physical intensity here: saha_peaks refuses them, and §23g keeps such species out of the
    abundance rows.

LINE SELECTION is libs_layer's, unchanged (§23g v1): each element's top lines in its one chosen stage.
Only the intensities are rescaled, so the step-1 element signatures the model learned keep their lines.
"""

from __future__ import annotations

import csv
import functools
import math
import os
import re

import libs_layer as LL

ASD_FULL = os.path.join(LL.REF_ROOT, "nist_asd_full")
LEVELS_DIR = os.path.join(ASD_FULL, "levels")
IE_FILE = os.path.join(ASD_FULL, "ionization_energies.tsv")
ROMAN = {1: "I", 2: "II", 3: "III"}

# CODATA 2018, SI
M_E, K_B, H = 9.1093837015e-31, 1.380649e-23, 6.62607015e-34
#: 2 (2π m_e k / h²)^{3/2} in cm^-3 K^-3/2: n_e n_{s+1} / n_s = SAHA · T^1.5 · (U_{s+1} / U_s) · exp(−χ_s / kT)
SAHA_CM3 = 2.0 * (2.0 * math.pi * M_E * K_B / H**2) ** 1.5 * 1e-6

N_E_RANGE = (1e16, 1e18)  # cm^-3, drawn log-uniform per row (§23g)

_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _level_energy(text: str) -> float | None:
    """A level energy in cm^-1, or None. Bracketed (theoretical) and parenthesised values count;
    levels with an unknown offset ('+x', '+y') cannot be placed and are skipped."""
    t = (text or "").strip().strip('"')
    if not t or re.search(r"[a-wyzA-Z]|\+\s*[xyz]", t.replace("e", "").replace("E", "")):
        return None
    m = _NUM.search(t)
    return float(m.group(0)) if m else None


@functools.lru_cache(maxsize=None)
def _levels(element: str, stage: int) -> tuple[tuple[float, float], ...]:
    """(g, E cm^-1) for every bound level below the file's ionisation limit; () when no file."""
    path = os.path.join(LEVELS_DIR, f"levels_{element}_{ROMAN[stage]}.tsv")
    if not os.path.exists(path):
        return ()
    out = []
    with open(path, errors="ignore") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if "Limit" in (row.get("term") or ""):
                break  # the ionisation limit: every level past it is autoionising, not bound
            e = _level_energy(row.get("level(cm-1)"))
            g = LL._num(row.get("g"))
            if g is None:
                j = LL.parse_j(row.get("J"))
                g = 2.0 * j + 1.0 if j is not None else None
            if e is not None and g:
                out.append((g, e))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def _ie_table() -> dict:
    """(element, stage) -> (ionisation energy of that stage in cm^-1, ground-level g or None)."""
    out = {}
    with open(IE_FILE, errors="ignore") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            el = (row.get("element") or "").strip()
            charge = (row.get("ion_charge") or "").strip().lstrip("+")
            ie = LL._num(row.get("ie_cm-1"))
            if not el or not charge.isdigit() or ie is None:
                continue
            gl = re.search(r"<([\d/]+)>|(\d+(?:/\d+)?)\s*$", (row.get("ground_level") or "").strip())
            j = LL.parse_j(next(x for x in gl.groups() if x)) if gl else None
            out[(el, int(charge) + 1)] = (ie, 2.0 * j + 1.0 if j is not None else None)
    return out


@functools.lru_cache(maxsize=None)
def atomic_number(element: str) -> int:
    """Z, from the ionisation-energy table's at_num column."""
    with open(IE_FILE, errors="ignore") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if (row.get("element") or "").strip() == element and (row.get("at_num") or "").strip().isdigit():
                return int(row["at_num"])
    raise KeyError(f"no atomic number for {element}")


def ionization_cm(element: str, stage: int) -> float:
    """The energy (cm^-1) that ionises stage `stage` to stage + 1."""
    v = _ie_table().get((element, stage))
    if v is None:
        raise KeyError(f"no ionisation energy for {element} {ROMAN.get(stage, stage)}")
    return v[0]


@functools.lru_cache(maxsize=None)
def partition_function(element: str, stage: int, temperature_k: float) -> tuple[float, str]:
    """U_s(T) = Σ g_i exp(−E_i / kT) over the bound levels, and its basis ("levels" or "ground_only")."""
    kt = LL.K_B_CM * temperature_k
    lv = _levels(element, stage)
    if lv:
        return sum(g * math.exp(-e / kt) for g, e in lv), "levels"
    g0 = (_ie_table().get((element, stage)) or (None, None))[1]
    if element == "H" and stage == 2:
        return 1.0, "bare_nucleus"  # a proton: one state, no bound electron
    return (g0 or 1.0), "ground_only"


@functools.lru_cache(maxsize=None)
def stage_fractions(element: str, temperature_k: float, n_e: float) -> dict[int, float]:
    """The fraction of the element in stages I, II, III (Saha, sequentially), summing to 1."""
    kt = LL.K_B_CM * temperature_k
    pref = SAHA_CM3 * temperature_k**1.5 / n_e
    ratio = {1: 1.0}  # n_s / n_I
    for s in (1, 2):
        if (element, s) not in _ie_table():
            break
        u_s, _ = partition_function(element, s, temperature_k)
        u_next, _ = partition_function(element, s + 1, temperature_k)
        ratio[s + 1] = ratio[s] * pref * (u_next / u_s) * math.exp(-ionization_cm(element, s) / kt)
    tot = sum(ratio.values())
    return {s: r / tot for s, r in ratio.items()}


def atomic_fractions(composition: dict[str, float]) -> dict[str, float]:
    tot = sum(composition.values())
    if tot <= 0:
        raise ValueError("an empty composition")
    return {el: n / tot for el, n in composition.items()}


def sig2(x: float) -> str:
    """Two significant figures, never in exponent form: 100, 58, 3.1, 0.24, 0.0071."""
    if x <= 0:
        return "0"
    d = math.floor(math.log10(x))
    r = round(x, 1 - d)
    return f"{r:.0f}" if d >= 1 else f"{r:.{1 - d}f}"


def saha_lines(formula: str, temperature_k: float, n_e: float, composition: dict[str, float]) -> list[dict]:
    """libs_layer's line selection for `formula`, each line carrying its cross-element intensity
    (`saha_intensity`, arbitrary units) and `rel` (to the strongest line = 100). `composition` is the
    element -> count (or fraction) the plasma was ablated from; it must cover every element shown."""
    x = atomic_fractions(composition)
    out = []
    for grp in LL.predict_species_lines(formula, float(temperature_k)):
        el, stage = grp["element"], grp["stage"]
        if grp["basis"] != "boltzmann_lte":
            raise ValueError(f"{el}: lines without transition probabilities ({grp['basis']}) have no Saha intensity")
        if el not in x:
            raise ValueError(f"{el}: shown in the spectrum but absent from the composition")
        f = stage_fractions(el, float(temperature_k), float(n_e))[stage]
        u, _ = partition_function(el, stage, float(temperature_k))
        for ln in grp["lines"]:
            out.append(dict(ln, element=el, stage=stage, saha_intensity=x[el] * f * ln["raw"] / u))
    peak = max((l["saha_intensity"] for l in out), default=0.0)
    if peak <= 0:
        raise ValueError(f"{formula}: no line with a positive intensity")
    for l in out:
        l["rel"] = 100.0 * l["saha_intensity"] / peak
    return out


def saha_peaks(formula: str, temperature_k: float, n_e: float, composition: dict[str, float]) -> list[tuple[float, str]]:
    """(wavelength nm air, rel at two significant figures) for the measured LIBS block (§23g)."""
    return [(round(l["wavelength_nm_air"], 2), sig2(l["rel"])) for l in saha_lines(formula, temperature_k, n_e, composition)]
