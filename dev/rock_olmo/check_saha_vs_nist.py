#!/usr/bin/env python3
"""libs_saha against NIST's own Saha-LTE LIBS calculator (§23g): the check that has to pass before
any abundance row is built.

    python dev/rock_olmo/check_saha_vs_nist.py [--out bench/libs_saha/nist_check.json]

For each composition, temperature and electron density it queries
https://physics.nist.gov/cgi-bin/ASD/lines1.pl?libs=1 (the NIST LIBS Database form), reads the ion
abundances NIST prints and the line constants it ships to its plotting script, and compares:
  * every stage fraction of every element (ours: libs_saha.stage_fractions);
  * the cross-element intensity ratio of each element's strongest shown line to the first element's,
    with NIST's own expression (saha_lte.js: gA exp(-E_up/kT) * abundance / U * (E_up - E_low)).
One request per case, two seconds apart. Exits non-zero when any comparison is outside tolerance.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request

import formula_notations as FN
import libs_saha as S

URL = "https://physics.nist.gov/cgi-bin/ASD/lines1.pl"
K_EV = 8.617333262e-5  # eV per K
CASES = [  # (formula, temperature K, n_e cm^-3): four mineral classes across the drawn T range, plus n_e for one
    *[(f, t, 1e17) for f in ("Fe2O3", "CaCO3", "Mg2SiO4", "NaCl") for t in (8000, 10000, 12000)],
    ("Fe2O3", 10000, 1e16), ("Fe2O3", 10000, 1e18),
]
FRACTION_TOL = 2e-3  # absolute, on a stage fraction (a neutral fraction of ~1 % may differ by several % relative: NIST's U includes autoionising levels)
RATIO_TOL = 0.01  # relative, on a cross-element line ratio (air vs vacuum wavelength is ~0.03 %)


def query(comp_pct: dict[str, float], temperature_k: float, n_e: float) -> str:
    params = {
        "composition": ";".join(f"{el}:{p:.6g}" for el, p in comp_pct.items()),
        "spectra": ",".join(f"{el}0-2" for el in comp_pct),
        "low_w": "190", "upp_w": "950", "limits_type": "0", "show_av": "2", "unit": "1", "resolution": "1000",
        "temp": f"{temperature_k * K_EV:.6g}", "eden": f"{n_e:.3g}", "maxcharge": "2", "min_rel_int": "0.01",
        "int_scale": "1", "libs": "1",
    }  # fmt: skip
    req = urllib.request.Request(URL + "?" + urllib.parse.urlencode(params), headers={"User-Agent": "rock_olmo libs_saha check"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode("utf-8", "replace")


def nist_partition(page: str, z: int, stage: int, temperature_k: float) -> float | None:
    """NIST's own U from the level list it ships to saha_lte.js. NIST sums every listed level, including the
    autoionising ones above the ionisation limit (Ca I: 780 levels to 279,117 cm^-1 against a 49,306 limit);
    libs_saha stops at the limit, the usual bound-state truncation. Each side's intensity uses its own U."""
    lv = re.search(r"levels\[%d\]\[%d\] = \[([^\]]*)\]" % (z, stage), page)
    gv = re.search(r"gValues\[%d\]\[%d\] = \[([^\]]*)\]" % (z, stage), page)
    if not lv or not gv:
        return None
    e = [float(v) for v in lv.group(1).split(",") if v.strip()]
    g = [float(v) for v in gv.group(1).split(",") if v.strip()]
    kt = 0.695034800 * temperature_k
    return sum(gi * math.exp(-ei / kt) for gi, ei in zip(g, e))


def parse(page: str) -> tuple[dict, list]:
    ab = {}
    for m in re.finditer(r"spectra\[(\d+)\]\[(\d+)\]\['name'\] = '([^']+)';\s*spectra\[\1\]\[\2\]\['abundance'\] = '([^']+)'", page):
        el, rom = m.group(3).split()
        ab[(el, {"I": 1, "II": 2, "III": 3, "IV": 4}[rom])] = float(m.group(4))
    m = re.search(r"lines = (\[\[.*?\]\]);", page, re.S)
    return ab, (json.loads(m.group(1)) if m else [])


def check(formula: str, temperature_k: float, n_e: float) -> dict:
    comp = FN.composition(formula)
    x = S.atomic_fractions(comp)
    page = query({el: 100 * v for el, v in x.items()}, temperature_k, n_e)
    ab, nist_lines = parse(page)
    out = {"formula": formula, "temperature_k": temperature_k, "n_e": n_e, "fractions": [], "ratios": [], "ok": True}
    for el, xv in x.items():
        ours = S.stage_fractions(el, float(temperature_k), float(n_e))
        for stage in (1, 2, 3):
            if (el, stage) in ab:
                nist_f, our_f = ab[(el, stage)] / xv, ours.get(stage, 0.0)
                ok = abs(nist_f - our_f) <= FRACTION_TOL
                out["fractions"].append({"element": el, "stage": stage, "nist": nist_f, "ours": our_f, "ok": ok})
                out["ok"] &= ok
    z_of = {el: S.atomic_number(el) for el in x}
    ours = S.saha_lines(formula, float(temperature_k), float(n_e), comp)
    kt = 0.695034800 * temperature_k
    def nist_intensity(el, stage, wl):
        cand = [r for r in nist_lines if r[3] == z_of[el] and r[4] == stage and abs(r[0] - wl) < 0.02]
        if not cand:
            return None
        w, ga, up, z, sc, low = min(cand, key=lambda r: abs(r[0] - wl))
        u = nist_partition(page, z, sc, float(temperature_k))
        return None if not u else ga * math.exp(-up / kt) * ab[(el, sc)] / u * (up - low)
    strongest = {}
    for l in ours:
        if l["element"] not in strongest or l["saha_intensity"] > strongest[l["element"]]["saha_intensity"]:
            strongest[l["element"]] = l
    ref = next(iter(strongest.values()))
    ref_n = nist_intensity(ref["element"], ref["stage"], ref["wavelength_nm_air"])
    for el, l in strongest.items():
        n = nist_intensity(el, l["stage"], l["wavelength_nm_air"])
        if n is None or ref_n is None:
            out["ratios"].append({"element": el, "wavelength_nm": l["wavelength_nm_air"], "nist": None, "ok": False})
            out["ok"] = False
            continue
        ours_r, nist_r = l["saha_intensity"] / ref["saha_intensity"], n / ref_n
        ok = abs(ours_r / nist_r - 1) <= RATIO_TOL
        out["ratios"].append({"element": el, "vs": ref["element"], "wavelength_nm": l["wavelength_nm_air"], "ours": ours_r, "nist": nist_r, "ok": ok})
        out["ok"] &= ok
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench", "libs_saha", "nist_check.json"))
    ap.add_argument("--delay", type=float, default=2.0)
    a = ap.parse_args()
    results = []
    for i, (f, t, ne) in enumerate(CASES):
        if i:
            time.sleep(a.delay)
        r = check(f, t, ne)
        results.append(r)
        worst_f = max((abs(x["nist"] - x["ours"]) for x in r["fractions"]), default=0.0)
        worst_r = max((abs(x["ours"] / x["nist"] - 1) for x in r["ratios"] if x.get("nist")), default=0.0)
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {f:8} T {t:>5} K  n_e {ne:.0e}  max |Δ fraction| {worst_f:.2e}  max line-ratio error {worst_r:.2%}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"url": URL, "fraction_tol": FRACTION_TOL, "ratio_tol": RATIO_TOL, "cases": results}, open(a.out, "w"), indent=1)
    bad = sum(not r["ok"] for r in results)
    print(f"{len(results) - bad}/{len(results)} cases within tolerance -> {a.out}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
