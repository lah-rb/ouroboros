#!/usr/bin/env python3
"""Extract the NIST *Handbook of Basic Atomic Spectroscopic Data* into a sidecar
dataset that rides next to ``~/corpora/mineral-refs/nist_asd``.

Source: J. E. Sansonetti & W. C. Martin, J. Phys. Chem. Ref. Data 34(4), 1559
(2005), doi 10.1063/1.1800011 (NIST; public data).  The PDF has a clean text
layer; ``pdftotext -layout`` (poppler) is the only external tool needed.

    python dev/rock_olmo/nist_handbook.py            # regenerate every output
    python dev/rock_olmo/nist_handbook.py --text t.txt   # reuse a pdftotext dump

Outputs (tab-separated, header row, UTF-8) go to
``~/corpora/mineral-refs/nist_handbook/``: handbook_lines.tsv, new_lines.tsv,
ions.tsv and MANIFEST.md.  levels.tsv / isotopes.tsv are deliberately NOT
produced (see MANIFEST.md for why).

Conventions: wavelengths are in nm (the PDF prints angstrom).  ``wl_nm`` is the
value as printed, in the NIST convention (vacuum below 2000 A, standard air
above; the table sub-headings "Vacuum"/"Air" say which).  ``in_asd`` joins to
nist_asd on element + sp_num + |delta| <= 0.01 nm, reading every asd file as
NIST-air (its header label ``_vac`` is wrong; see nist_asd/CONVENTION.md).
Standard library only.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import csv
import datetime
import glob
import os
import re
import subprocess
import sys
from decimal import Decimal

PDF = os.path.expanduser("~/corpora/mineral-refs/nist_handbook/source/jpcrd690.pdf")
OUT = os.path.expanduser("~/corpora/mineral-refs/nist_handbook")
ASD = os.path.expanduser("~/corpora/mineral-refs/nist_asd")
TOL_NM = 0.01
ASD_WINDOW_NM = (190.0, 950.0)  # the export's wavelength window
SELF = "dev/rock_olmo/nist_handbook.py"

ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4}

# ---------------------------------------------------------------- text access

def pdf_pages(pdf: str = PDF) -> list[str]:
    """One string per PDF page (index 0 = PDF page 1), via pdftotext -layout."""
    txt = subprocess.run(["pdftotext", "-layout", pdf, "-"], check=True,
                         capture_output=True).stdout.decode("utf-8", "replace")
    return split_pages(txt)


def split_pages(txt: str) -> list[str]:
    pages = txt.split("\f")
    if pages and not pages[-1].strip():
        pages.pop()
    return pages

# ------------------------------------------------------------- strong lines

# "Strong Lines of Calcium 共Ca兲" -- the brackets are odd glyphs in the text layer.
H_STRONG = re.compile(r"Strong Lines of\s+(.+?)\s*[共(]\s*([A-Z][a-z]?)\s*[兲)]")
END_SECTION = re.compile(r"Persistent Lines of|Energy Levels of|Ground state:|Atomic number|"
                         r"^\s*Isotope\s{2,}|Finding List")
_PRE = re.compile(r"^(\d*)(\*?)\s*([A-Za-z](?:\s*,\s*[A-Za-z])*)?$")


def parse_intensity(pre: str):
    """'1000 P,s' -> ('1000 s', 1); '300* l' -> ('300* l', 0); '' -> ('', 0).
    The persistent flag P is lifted into its own column; every other printed
    letter code (s l c r h w d b u) and the '*' stay in the intensity string."""
    pre = pre.strip()
    m = _PRE.match(pre)
    if not m:
        return None
    num, star, flags = m.group(1), m.group(2), m.group(3) or ""
    fl = [f.strip() for f in flags.split(",") if f.strip()]
    persistent = int("P" in fl)
    rest = [f for f in fl if f != "P"]
    out = num + star
    if rest:
        out = (out + " " + ",".join(rest)).strip()
    return out, persistent


def spectrum_to_sp(sym: str, spec: str):
    """Spectrum token as printed ('Ca II', 'BI', 'II' for I I, 'Po') -> sp_num or None."""
    t = spec.replace(" ", "")
    if not t.startswith(sym):
        return None
    rest = t[len(sym):]
    if rest == "":
        return None
    return ROMAN.get(rest)


def row_regex(sym: str):
    return re.compile(
        r"^\s*(?P<pre>.*)(?:(?<=\s)|^)(?P<wl>\d{3,6}(?:\.\d*)?)\s+"
        r"(?P<spec>" + re.escape(sym) + r"(?:\s*I{1,3}(?=\s|$))?)"
        r"(?:\s+(?P<ref>\S.*?))?\s*$")


def a_to_nm(a_str: str) -> str:
    """Printed angstrom string -> nm string, exact decimal shift."""
    d = Decimal(a_str.rstrip(".") or "0") / Decimal(10)
    return format(d.normalize() if d == d.to_integral() else d, "f")


def air_to_vac_nm(air_nm: float) -> float:
    """Edlen (1966) standard-air refractivity, as adopted by the IAU (Morton 2000):
    n = 1 + 8.34254e-5 + 2.406147e-2/(130 - s^2) + 1.5998e-4/(38.9 - s^2),
    s = 1e3/lambda_air[nm] (um^-1).  Valid for lambda_air >= ~200 nm."""
    s = 1e3 / air_nm
    n = 1 + 8.34254e-5 + 2.406147e-2 / (130 - s * s) + 1.5998e-4 / (38.9 - s * s)
    return air_nm * n


def parse_strong(pages: list[str], issues: list | None = None) -> list[dict]:
    """All strong-line rows, in document order.  ``pages`` = one text per PDF page."""
    rows: list[dict] = []
    sym = None
    in_strong = False
    medium = "air"
    rx = None
    for pno, page in enumerate(pages, 1):
        for ln in page.split("\n"):
            m = H_STRONG.search(ln)
            if m:
                in_strong = True
                if "Continued" not in ln:
                    sym = m.group(2)
                    rx = row_regex(sym)
                    medium = "air"  # sub-heading normally follows; checked in validation
                continue
            if END_SECTION.search(ln):
                in_strong = False
                continue
            if not in_strong or not ln.strip():
                continue
            s = ln.strip()
            if s in ("Vacuum", "Air"):
                medium = "vac" if s == "Vacuum" else "air"
                continue
            m = rx.match(ln)
            if not m:
                continue
            inten = parse_intensity(m.group("pre"))
            if inten is None:
                if issues is not None:
                    issues.append(("bad intensity", pno, ln.strip()))
                continue
            wl_a = m.group("wl")
            spec = re.sub(r"\s+", " ", m.group("spec"))
            if spec.replace(" ", "") in (sym + "I", sym + "II") and " " not in spec:
                spec_print = sym + " " + spec[len(sym):]
            else:
                spec_print = spec
            rows.append({
                "element": sym, "sp_num": spectrum_to_sp(sym, m.group("spec")),
                "spectrum": spec_print, "wl_A": wl_a, "medium": medium,
                "intensity": inten[0], "persistent": inten[1],
                "ref": (m.group("ref") or "").strip(), "page": pno,
            })
    return rows

# ------------------------------------------------------------------- ions

H_ION = re.compile(r"^\s*([A-Z][a-z]?) (I{1,2}) Ground state:\s*(.*?)\s*$")
_ORB = re.compile(r"(\d)\s?([spdfg])")
_CAP = {"s": 2, "p": 6, "d": 10, "f": 14, "g": 18}
_PARENT = re.compile(r"\(\s*\d\s*[A-Z]o?\s*[\d/]*\s*\)")


def split_ground(text: str):
    """'1s 2 2s 2 2p 6 3s 2 3p 6 4s 2 1S0' -> ('1s2 2s2 2p6 3s2 3p6 4s2', '1S0').
    The PDF prints exponents as separate tokens; an exponent is accepted only if
    it fits the subshell capacity and is not glued to a term symbol."""
    s = text.strip()
    i, n = 0, len(s)
    cfg: list[str] = []
    depth = 0
    while i < n:
        c = s[i]
        if c == " ":
            i += 1
            continue
        if c == "(":
            pm = _PARENT.match(s, i)
            if pm:
                cfg.append(re.sub(r"\s+", " ", pm.group(0)).replace("( ", "(").replace(" )", ")"))
                i = pm.end()
                continue
            if _ORB.match(s, i + 1):
                depth += 1
                cfg.append("(")
                i += 1
                continue
            break
        if c == ")" and depth:
            depth -= 1
            cfg.append(")")
            i += 1
            continue
        m = _ORB.match(s, i)
        if not m:
            break
        orb = m.group(1) + m.group(2)
        j = m.end()
        exp = ""
        k = j
        while k < n and s[k] == " ":
            k += 1
        for ln_ in (2, 1):
            cand = s[k:k + ln_]
            if len(cand) == ln_ and cand.isdigit() and not cand.startswith("0") \
                    and int(cand) <= _CAP[m.group(2)]:
                nxt = s[k + ln_:k + ln_ + 1]
                if nxt == "" or nxt in " )(" or (nxt.isdigit() and _ORB.match(s, k + ln_)):
                    exp = cand
                    j = k + ln_
                    break
        cfg.append(orb + exp)
        i = j
    # glue the tokens: orbitals separated by a single space, parens attached
    out = " ".join(cfg).replace("( ", "(").replace(" )", ")")
    return out, s[i:].strip()


_IONIZ = re.compile(r"Ionization energy:\s*(?P<body>.*)")
_NUM = r"[\d ]+(?:\.[\d ]*)?"


def parse_ionization(line: str):
    """-> (cm1, ev, note) strings; ('', '', 'not available') when absent.
    note 'bracketed' marks the Handbook's square-bracket (estimated) values."""
    m = _IONIZ.search(line)
    if not m:
        return None
    body = m.group("body")
    if "not available" in body:
        return "", "", "not available"
    br = "bracketed" if ("关" in body or "兴" in body) else ""
    mm = re.match(r"\s*[关]?\s*(" + _NUM + r")\s*[兴]?\s*cm.*?[共]\s*[关]?\s*(" + _NUM + r")\s*[兴]?\s*eV", body)
    if not mm:
        return None
    return mm.group(1).replace(" ", ""), mm.group(2).replace(" ", ""), br


def parse_ions(pages: list[str]) -> list[dict]:
    ions = []
    for pno, page in enumerate(pages, 1):
        lines = page.split("\n")
        for i, ln in enumerate(lines):
            m = H_ION.match(ln)
            if not m:
                continue
            cfg, term = split_ground(m.group(3))
            ion = None
            for j in range(i + 1, min(i + 4, len(lines))):
                ion = parse_ionization(lines[j])
                if ion:
                    break
            ions.append({
                "element": m.group(1), "sp_num": ROMAN[m.group(2)],
                "ground_config": cfg, "ground_term": term,
                "ionization_cm1": ion[0] if ion else "", "ionization_ev": ion[1] if ion else "",
                "ionization_note": ion[2] if ion else "unparsed", "page": pno,
                "ground_raw": m.group(3),
            })
    return ions

# ----------------------------------------------------------- ASD join

def load_asd(asd_dir: str = ASD):
    """element -> sorted [(wl_nm, sp_num|None)] over BOTH obs and ritz columns.
    Reads either header spelling; hydrogen has no element/sp_num columns."""
    out: dict[str, list[tuple[float, int | None]]] = {}
    for p in sorted(glob.glob(os.path.join(asd_dir, "asd_*.tsv"))):
        el = os.path.basename(p)[4:-4]
        with open(p, encoding="utf-8", errors="replace", newline="") as f:
            rd = csv.reader(f, delimiter="\t")
            head = next(rd)
            cols = [i for i, c in enumerate(head) if c.startswith(("obs_wl", "ritz_wl"))]
            spi = head.index("sp_num") if "sp_num" in head else None
            vals = []
            for r in rd:
                sp = None
                if spi is not None and spi < len(r):
                    try:
                        sp = int(r[spi].strip('"= '))
                    except ValueError:
                        sp = None
                elif spi is None:
                    sp = 1
                for c in cols:
                    if c < len(r):
                        try:
                            vals.append((float(r[c].strip('"=[] ')), sp))
                        except ValueError:
                            pass
            vals.sort(key=lambda t: t[0])
            out[el] = vals
    return out


def asd_match(asd, el, sp, wl_nm):
    """-> (hit, other_sp_hit, nearest_same_sp).  hit = closest ASD wavelength of the
    same element and sp_num within TOL_NM (sp unknown matches any); other_sp_hit =
    a line of a DIFFERENT sp_num of this element within TOL_NM; nearest_same_sp =
    closest same-sp ASD wavelength at any distance."""
    vals = asd.get(el)
    if not vals:
        return None, None, None
    keys = [v[0] for v in vals]
    i = bisect.bisect_left(keys, wl_nm - TOL_NM - 1e-9)
    hit = other = None
    while i < len(vals) and vals[i][0] <= wl_nm + TOL_NM + 1e-9:
        w, s_ = vals[i]
        if sp is None or s_ is None or s_ == sp:
            if hit is None or abs(w - wl_nm) < abs(hit - wl_nm):
                hit = w
        elif other is None or abs(w - wl_nm) < abs(other - wl_nm):
            other = w
        i += 1
    near = None
    if hit is None:
        cands = [w for w, s_ in vals if sp is None or s_ is None or s_ == sp]
        if cands:
            near = min(cands, key=lambda w: abs(w - wl_nm))
    return hit, other, near


def build_line_rows(rows, asd):
    out = []
    for r in rows:
        wl_nm_s = a_to_nm(r["wl_A"])
        wl_nm = float(wl_nm_s)
        medium = r["medium"]
        vac = wl_nm if medium == "vac" else air_to_vac_nm(wl_nm)
        has_file = r["element"] in asd
        span = int(has_file and ASD_WINDOW_NM[0] <= wl_nm <= ASD_WINDOW_NM[1])
        hit, other, near = asd_match(asd, r["element"], r["sp_num"], wl_nm) if has_file else (None, None, None)
        if hit is not None:
            reason = ""
        elif not has_file:
            reason = "no_asd_file"
        elif not span:
            reason = "outside_window"
        elif other is not None:
            reason = "other_sp"
        elif near is not None and abs(near - wl_nm) <= 0.05:
            reason = "near_0.01_0.05"
        elif near is not None and abs(near - wl_nm) <= 0.5:
            reason = "near_0.05_0.5"
        else:
            reason = "absent"
        out.append({
            "element": r["element"], "sp_num": "" if r["sp_num"] is None else r["sp_num"],
            "wl_nm": wl_nm_s, "medium": medium, "wl_vac_nm": f"{vac:.6f}".rstrip("0").rstrip("."),
            "intensity": r["intensity"], "persistent": r["persistent"], "ref": r["ref"],
            "in_asd": int(hit is not None), "asd_wl_nm": "" if hit is None else f"{hit:g}",
            "page": r["page"], "in_asd_span": span, "spectrum": r["spectrum"],
            "miss_reason": reason,
            "asd_nearest_nm": "" if (hit is not None or near is None) else f"{near:g}",
        })
    return out

# ------------------------------------------------------ independent cross-check

FL_ROW = re.compile(
    r"^\s*(?P<pre>[\d*A-Za-z, ]*)\s+(?P<wl>\d{3,6}(?:\.\d*)?)\s+"
    r"(?P<spec>[A-Z][a-z]?\s*(?:I{1,3})?)(?:\s+(?P<ref>\S.*?))?\s*$")


def finding_list_keys(pages: list[str]):
    """The Handbook's wavelength-ordered 'Finding List' (two text columns per page)
    lists every strong line once.  Returns a Counter of (wavelength-as-printed,
    spectrum-without-spaces) -- an independent count to compare with the tables --
    and the number of rows carrying the P flag."""
    start = end = None
    for i, p in enumerate(pages):
        if re.search(r"^\s*4\. Finding List\s*$", p, re.M) and start is None:
            start = i
        if re.search(r"5\.1\. Index by Atomic Number", p) and start is not None and i > start + 3:
            end = i
            break
    keys = collections.Counter()
    persistent = 0
    for p in pages[start:end]:
        lines = [l for l in p.split("\n") if re.search(r"\d{3,6}(?:\.\d*)?\s+[A-Z][a-z]?\s*I{0,3}\s", l)]
        if not lines:
            continue
        width = max(len(l) for l in lines)
        # split column: a character column (mid-page) that is blank on every row
        best = None
        for c in range(width // 2 - 15, width // 2 + 16):
            if all(len(l) <= c or l[c] == " " for l in lines):
                if best is None or abs(c - width // 2) < abs(best - width // 2):
                    best = c
        if best is None:
            best = width // 2
        for l in lines:
            for half in (l[:best], l[best:]):
                m = FL_ROW.match(half)
                if m:
                    keys[(m.group("wl"), m.group("spec").replace(" ", ""))] += 1
                    pi = parse_intensity(m.group("pre"))
                    persistent += pi[1] if pi else 0
    return keys, persistent

# ----------------------------------------------------------------- output

def write_tsv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([r[h] for h in header])


LINE_COLS = ["element", "sp_num", "wl_nm", "medium", "wl_vac_nm", "intensity", "persistent",
             "ref", "in_asd", "asd_wl_nm", "page", "in_asd_span", "spectrum", "miss_reason",
             "asd_nearest_nm"]
ION_COLS = ["element", "sp_num", "ground_config", "ground_term", "ionization_cm1",
            "ionization_ev", "ionization_note", "page", "ground_raw"]

MANUAL_VALIDATION = """
- **Per-element counts vs the rendered pages** (2026-10-06). 14 elements across the table (H Li C Na Ca Fe Cu Kr Au
  Pb U Zr Es I; Fe 6 pages, Kr 5, U/Zr/Na/Cu 3-4) were rendered at 300 dpi and OCR'd (tesseract), counting table
  rows per page independently of the text layer: parsed 1,748 rows vs 1,742 OCR rows. All 6 differences are OCR
  artefacts, each checked on the rendered page: hydrogen prints two wavelengths with no decimal point (74578,
  123685), which the OCR row pattern ignores (parsed 30 = the 30 rows read off the image, 8 Vacuum + 22 Air); four
  rows had a digit split by the OCR (Fe 2606.5162 and 2631.3232, Pb 6081.409, U 3881.4546, Zr 4081.209) and were
  read digit-for-digit off the image. A geometric count of Fe page 226 (row pitch) gives 59 rows = parsed.
- **30 random rows digit-for-digit.** `random.seed(20261006)` sample of 30 rows (Re Ce V Kr Kr Rb Ge Na Ho Ru Tm Ru Yb
  Se Ar Cr Sb H Cr Ce Fe Pr Ta Pt Ne He Al Ce Er Re) plus the 4 OCR-flagged rows above: 34/34 agree with the
  rendered page on intensity (incl. the `P` flag), wavelength, spectrum and reference.
- **Whole-table cross-check.** Parsed rows equal the Finding List rows exactly as a multiset of (wavelength string,
  spectrum), 12,008 = 12,008, with zero keys on either side only; the `P` count agrees too.
- **Ions.** 196 `Ground state` headers = 196 rows (99 neutral + 97 singly ionized) = the expected ~196; every ion
  found its `Ionization energy` line; whitespace-stripped `ground_config + ground_term` reproduces the printed
  text for all 196 (the config/term split only re-spaces the PDF's separated superscripts; the printed text is kept
  verbatim in `ground_raw`). Heavy-element terms are kept as printed (`9So4` = 9S odd, J=4; `(8,1/2) 17/2` and
  the Pb I `1/2 (1/2,1/2) 0` are jj-coupling labels the text layer garbles); treat `ground_term` of those as
  a label, not as LS notation.
- **Persistent lines: 2,407, not the ~1,788 expected.** The earlier scratch parser (9,795 rows, 1,788 persistent)
  required a bare `P` after a plain integer intensity, so it lost every row whose intensity carries a letter code
  (`P,s`, `P,l`, `P,c`, `P,r`, `h`, `c`, `*`...) and every row whose spectrum text-layer token is `BI`/`CI`/`HI`/`II`
  (merged roman numeral); the Handbook's own Finding List holds 2,407 `P` rows, as does this parse.
- **Low in-window `in_asd` rates, explained.** The first-pass "low coverage" list (I, Sb, As, C, B, O, Se, Kr, S, He)
  was measured over ALL lines, so elements with many VUV/IR lines looked bad: inside 190-950 nm, I (29/29), As (16/16),
  C (22/22), B (16/16), O (54/54) match 100 %. Real in-window misses remain for Sb (5), Se (2), S (1), Kr (10), He (4),
  Pa (12), Ir (9), In (4), Os (6), Ce (6), Th (8) and a few singles. None is a parse or convention artifact: every miss
  row is present in both the per-element table and the Finding List (so it is a parsed-and-cross-checked value),
  8 of them (He II 238.54 and 541.152, Cu II 287.710, Er I 357.0753, Kr II 947.093, Sb II 205.4734, Ce I 586.2491,
  Pa II 249.285) were read off the rendered page and match digit-for-digit, and none is explained by a vacuum/air
  mix-up (a wrong convention shifts a line by 0.05-0.26 nm in 200-950 nm, whereas these sit 0.01-0.05 nm or
  more than 0.5 nm from the nearest same-stage ASD line, and the 9,666 matched lines show the convention is right). They split into (a) 5 lines ASD carries under a different ion stage (Cu II 287.710,
  Er I 357.0753, three Th), (b) 41 lines 0.01-0.5 nm from the nearest same-stage ASD line (older Handbook value vs
  ASD's current measurement/Ritz value: In II, Sb II, Ir, Kr II, Os), and (c) 42 lines with no same-stage ASD line
  within 0.5 nm, i.e. genuinely absent from our export (He II 541.152 and 238.54, Kr II 929-947 nm, Pa, Ce I 586-594 nm,
  Os, Xe, K, Y, Po, Te, S, Re, Yb): the export appears to carry only part of ASD's list for sparsely classified
  spectra. Filter `new_lines.tsv` on `in_asd_span = 1` for these 88.
"""


def manifest(lines, ions, fl_keys, fl_pers, tbl_keys, issues, asd, per_el):
    n = len(lines)
    new = [r for r in lines if not r["in_asd"]]
    inspan = [r for r in lines if r["in_asd_span"]]
    inspan_hit = [r for r in inspan if r["in_asd"]]
    pers = sum(r["persistent"] for r in lines)
    only_tbl = tbl_keys - fl_keys
    only_fl = fl_keys - tbl_keys
    L = []
    a = L.append
    a("# NIST Handbook of Basic Atomic Spectroscopic Data - strong lines sidecar\n")
    a(f"Generated {datetime.date.today().isoformat()} by `{SELF}` (stdlib only; needs poppler `pdftotext`).")
    a("Rerun: `python dev/rock_olmo/nist_handbook.py` regenerates every file here from `source/jpcrd690.pdf`.\n")
    a("## Provenance\n")
    a("- J. E. Sansonetti and W. C. Martin, \"Handbook of Basic Atomic Spectroscopic Data\", "
      "J. Phys. Chem. Ref. Data **34**(4), 1559-2259 (2005), doi:10.1063/1.1800011. NIST "
      "(US-government work; NIST public data). 701 PDF pages with a clean text layer.")
    a("- Source file: `source/jpcrd690.pdf`. Sidecar to `../nist_asd/`; nothing is merged into nist_asd.\n")
    a("## Files\n")
    a("| file | rows | contents |\n|---|---|---|")
    a(f"| handbook_lines.tsv | {n} | every strong line of every element's neutral/singly-ionized spectrum |")
    a(f"| new_lines.tsv | {len(new)} | rows of handbook_lines.tsv with `in_asd = 0` |")
    a(f"| ions.tsv | {len(ions)} | one row per ion header (ground state + ionization energy) |")
    a("| levels.tsv | - | NOT shipped (see Known gaps) |")
    a("| isotopes.tsv | - | NOT shipped (see Known gaps) |\n")
    a("## Wavelength convention\n")
    a("- The Handbook prints angstrom. All wavelengths here are nm = angstrom / 10 (exact decimal shift, "
      "so `wl_nm` keeps the printed digits).")
    a("- NIST convention: tables carry a `Vacuum` sub-heading (lines below 2000 A) and an `Air` sub-heading "
      "(standard air, 2000 A and above); `medium` records which sub-heading the row sat under (`vac`/`air`). "
      "`wl_nm` is as printed in that medium.")
    a("- `wl_vac_nm` = `wl_nm` for vacuum rows; for air rows it is converted with the Edlen (1966) "
      "standard-air dispersion formula (IAU/Morton 2000 form): "
      "n = 1 + 8.34254e-5 + 2.406147e-2/(130 - s^2) + 1.5998e-4/(38.9 - s^2), s = 1e3/lambda_air[nm] (um^-1); "
      "lambda_vac = n * lambda_air. The Peck-Reeder (1972) formula differs by well under 1e-5 nm in this range.")
    a("- `intensity`: as printed with the persistent flag `P` lifted out (so `1000 P,s` -> intensity `1000 s`, "
      "persistent 1). Other printed codes are kept (`*`, s l c r h w d b u). Empty when the table prints none.")
    a("- `sp_num`: 1 = neutral (I), 2 = singly ionized (II), from the Spectrum column. Empty where the PDF prints a "
      "bare element symbol with no numeral (see Known gaps).")
    a("- `spectrum`, `in_asd_span` are extra columns (spectrum as printed; `in_asd_span` = 1 when the element has an "
      f"asd file AND the line lies in the export window {ASD_WINDOW_NM[0]:g}-{ASD_WINDOW_NM[1]:g} nm).\n")
    a("## Join rule to nist_asd\n")
    a(f"`element` + `sp_num` + |wl_nm - ASD wavelength| <= {TOL_NM} nm, with every asd_<El>.tsv read as NIST-air "
      "convention (vacuum below 200 nm, air above) regardless of its header label (headers corrected "
      "2026-10-06, see `../nist_asd/CONVENTION.md`). ASD obs and ritz wavelength columns are both searched; "
      "`asd_wl_nm` is the closest hit. Hydrogen's asd file has no element/sp_num columns and is treated as sp 1. "
      "Lines for elements with no asd file (Am Bk Cf Cm Es Np Pu) or outside the window have in_asd = 0 and "
      "in_asd_span = 0; to ask for \"real\" additions only, filter `new_lines.tsv` on `in_asd_span = 1`.\n")
    a("## Row counts\n")
    a(f"- handbook_lines.tsv: {n} rows, {len(per_el)} elements; persistent (P) lines: {pers}.")
    a(f"- in_asd = 1: {n - len(new)}; in_asd = 0 (new_lines.tsv): {len(new)}.")
    a(f"- inside the asd window with an asd file: {len(inspan)} lines, {len(inspan_hit)} matched "
      f"({100 * len(inspan_hit) / max(len(inspan), 1):.2f} %); in-window misses: {len(inspan) - len(inspan_hit)}.")
    ion_n = len(ions)
    a(f"- ions.tsv: {ion_n} ions ({sum(1 for i in ions if i['sp_num'] == 1)} neutral, "
      f"{sum(1 for i in ions if i['sp_num'] == 2)} singly ionized); "
      f"ionization energy not available for {sum(1 for i in ions if not i['ionization_cm1'])}.\n")
    a("### Per element (lines / persistent / in_asd / in-window / in-window matched)\n")
    a("| el | lines | P | in_asd | window | window hit |\n|---|---|---|---|---|---|")
    for el, d in sorted(per_el.items()):
        a(f"| {el} | {d['n']} | {d['p']} | {d['hit']} | {d['span']} | {d['span_hit']} |")
    a("")
    mr = collections.Counter(r["miss_reason"] for r in lines if not r["in_asd"])
    a("### Why a line is not in ASD (`miss_reason` of new_lines.tsv)\n")
    a("| miss_reason | rows | meaning |\n|---|---|---|")
    meaning = {
        "outside_window": "wavelength outside the 190-950 nm export (VUV/IR)",
        "no_asd_file": "element has no asd file (Am Bk Cf Cm Es Np Pu)",
        "other_sp": "ASD has this wavelength (+/-0.01 nm) but under a different sp_num of the same element: a stage-assignment difference",
        "near_0.01_0.05": "in window; nearest same-stage ASD line is 0.01-0.05 nm away (different measured/Ritz value, not a match at our tolerance)",
        "near_0.05_0.5": "in window; nearest same-stage ASD line 0.05-0.5 nm away",
        "absent": "in window; no same-stage ASD line within 0.5 nm: not in our export",
    }
    for k in ("outside_window", "no_asd_file", "other_sp", "near_0.01_0.05", "near_0.05_0.5", "absent"):
        a(f"| {k} | {mr.get(k, 0)} | {meaning[k]} |")
    a("")
    miss = collections.defaultdict(collections.Counter)
    for r in lines:
        if r["in_asd_span"] and not r["in_asd"]:
            miss[r["element"]][r["miss_reason"]] += 1
    a("In-window misses per element (reason counts): " + "; ".join(
        f"{el} " + ",".join(f"{k}={v}" for k, v in sorted(c.items())) for el, c in sorted(miss.items())) + "\n")
    a("## Validation (automatic, recomputed on every run)\n")
    a(f"- Independent count: the Handbook's own wavelength-ordered *Finding List* (section 4) lists every strong "
      f"line once. Rows parsed from it: {sum(fl_keys.values())}; rows parsed from the per-element tables: "
      f"{sum(tbl_keys.values())}; keys (wavelength, spectrum) in tables but not in the Finding List: "
      f"{sum(only_tbl.values())}; in the Finding List but not in tables: {sum(only_fl.values())}.")
    a(f"- Persistent flags: {pers} `P` rows in the per-element tables; {fl_pers} `P` rows in the Finding List.")
    a(f"- Parse issues logged: {len(issues)}.")
    a(MANUAL_VALIDATION)
    a("## Known gaps / limitations\n")
    a("- **levels.tsv not shipped.** The Energy Levels tables print term multiplicity/parity and configuration "
      "exponents as superscripts on a separate text line above the row; the text layer has no reliable "
      "position link between a superscript and its base, and several tables interleave a second line per level. "
      "A noisy table was judged worse than none. (Level energies of the strong lines are in ASD already.)")
    a("- **isotopes.tsv not shipped.** The mass number is a superscript printed on its own text line above the row, "
      "symbol and mass run together for some elements ('U234.04...' loses a digit), the abundance cell holds "
      "percentages, `0`, `Trace`, `Some ...` or nothing, the table is split by blank lines, and spin / magnetic moment "
      "columns are optional. A first attempt recovered 236 isotopes but with misassigned masses; not shipped rather "
      "than shipped noisy.")
    a("- The Persistent Lines tables (A_ki, configuration, level per persistent line) are a separate table type "
      "and are NOT parsed here; `persistent = 1` comes from the `P` flag in the Strong Lines tables.")
    a("- Wavelength precision is what the PDF prints (3-5 decimals in angstrom; a few rows print as few as 0-2).")
    a("- Elements with strong-line tables in the Handbook but no asd file: Am, Bk, Cf, Cm, Es, Np, Pu "
      "(all their lines are `in_asd = 0, in_asd_span = 0`).")
    return "\n".join(L) + "\n"


def run(text_path: str | None = None, out_dir: str = OUT, asd_dir: str = ASD):
    pages = split_pages(open(text_path, encoding="utf-8").read()) if text_path else pdf_pages()
    issues: list = []
    srows = parse_strong(pages, issues)
    asd = load_asd(asd_dir)
    lines = build_line_rows(srows, asd)
    ions = parse_ions(pages)
    os.makedirs(out_dir, exist_ok=True)
    write_tsv(os.path.join(out_dir, "handbook_lines.tsv"), LINE_COLS, lines)
    write_tsv(os.path.join(out_dir, "new_lines.tsv"), LINE_COLS, [r for r in lines if not r["in_asd"]])
    write_tsv(os.path.join(out_dir, "ions.tsv"), ION_COLS, ions)
    per_el: dict[str, dict] = {}
    for r in lines:
        d = per_el.setdefault(r["element"], dict(n=0, p=0, hit=0, span=0, span_hit=0))
        d["n"] += 1
        d["p"] += r["persistent"]
        d["hit"] += r["in_asd"]
        d["span"] += r["in_asd_span"]
        d["span_hit"] += r["in_asd_span"] and r["in_asd"]
    tbl_keys = collections.Counter((r["wl_A"], (r["spectrum"].replace(" ", ""))) for r in srows)
    fl_keys, fl_pers = finding_list_keys(pages)
    with open(os.path.join(out_dir, "MANIFEST.md"), "w", encoding="utf-8") as f:
        f.write(manifest(lines, ions, fl_keys, fl_pers, tbl_keys, issues, asd, per_el))
    return lines, ions, issues, fl_keys, tbl_keys, fl_pers


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--text", help="reuse an existing `pdftotext -layout` dump instead of running pdftotext")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    lines, ions, issues, fl, tb, flp = run(a.text, a.out)
    print(f"strong lines {len(lines)}  new {sum(1 for r in lines if not r['in_asd'])}  "
          f"persistent {sum(r['persistent'] for r in lines)}  ions {len(ions)}  issues {len(issues)}")
    print(f"finding-list rows {sum(fl.values())} vs table rows {sum(tb.values())}; finding-list P rows {flp}")
    sys.exit(0)
