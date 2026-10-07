"""NBS Monograph 145 (Meggers, Corliss & Scribner, 1975) -> intensity_lines.tsv.

WHY. NIST ASD intensities are only comparable inside one species (see
libs_layer.py). Monograph 145 prints ~39,000 lines of ~70 elements on ONE
relative-radiant-power scale measured in a copper arc, so it is the only
source here that ranks lines across elements. The authors caveat that scale:
volatility and ease of excitation can shift it between elements, and the
within-element error is 15-25 %.

INPUT. The PDFs' own text layer is ~81 % right (scan OCR), so we re-OCR the
embedded 300 ppi scan with tesseract (CPU, `--psm 6`, TSV output, see
ocr/run_ocr.sh) and keep the raw output per page:
    ocr/p1/NNNN.tsv   Part I (arranged by elements), PDF page NNNN
    ocr/p2/NNNN.tsv   Part II (Table 2, all lines by wavelength)
This module rebuilds EVERYTHING from ocr/ (+ source/ for hashes); it never
re-runs OCR. stdlib only.

LAYOUT (verified on the page images).
  Part I  : two side-by-side panels per page, each Intensity+Character |
            Wavelength (A, NORMAL AIR, 0.01 A) | Spectrum (I/II/III) |
            Energy levels (lower - upper, vacuum cm-1; blank if unclassified).
            Reading order: left panel top->bottom, then right panel.
            One element per table; each element starts a new page with a title
            block; a strong-line list may precede "<Name> - all observed lines".
  Part II : three panels per page, Intensity+Character | Wavelength | Element
            | Spectrum.
  A 'd' (unresolved double) line prints its intensity once, before the first
  component; the second component has a wavelength and NO intensity. A doubly
  classified line prints its second level pair on the next row, alone.

CHECKS (each its own column; never merged silently):
  a  the Part I row joins to a Part II Table 2 row on element, spectrum,
     wavelength (+-0.01 A) and identical intensity (both blank counts as equal).
  b  energy levels: |(E_upper - E_lower) - 1e8/lambda_vac| <= level_tolerance(lambda): 1 cm-1
     (two integer levels) + 1e8*0.005/lambda^2 (wavelength printed to 0.01 A) + 0.5 cm-1 measured slop. lambda_vac comes
     from the printed air wavelength with Edlen (1966) standard air:
        (n-1)*1e8 = 8342.13 + 2406030/(130-s^2) + 15997/(38.9-s^2),
        s = 1e4/lambda_vac[A]  (um^-1),  lambda_vac = n * lambda_air,
     solved by fixed-point iteration. Rows with no printed levels get NA.
     A row with two printed level pairs passes if either pair does.
  c  the row parses cleanly: well-formed wavelength / intensity / character /
     spectrum / levels AND it is on the longest non-decreasing wavelength
     subsequence of its element's table (so one misread digit is isolated
     instead of poisoning its neighbours).
  validated = a AND (b is pass or NA) AND c.
Rows that fail go to needs_review.tsv with the reason; fragments that look like
data but yield no wavelength are listed there too (kind=unparsed). Nothing is
dropped silently; build_summary.json carries every count.

Run:  python nbs_mono145.py [--root ~/corpora/mineral-refs/nbs_mono145]
"""
from __future__ import annotations

import argparse
import bisect
import csv
import glob
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from difflib import get_close_matches

ROOT_DEFAULT = os.path.expanduser("~/corpora/mineral-refs/nbs_mono145")

# ---------------------------------------------------------------- elements
_ELEMENTS = """H Hydrogen|He Helium|Li Lithium|Be Beryllium|B Boron|C Carbon|N Nitrogen|O Oxygen|F Fluorine|Ne Neon|
Na Sodium|Mg Magnesium|Al Aluminum|Si Silicon|P Phosphorus|S Sulfur|Cl Chlorine|Ar Argon|K Potassium|Ca Calcium|
Sc Scandium|Ti Titanium|V Vanadium|Cr Chromium|Mn Manganese|Fe Iron|Co Cobalt|Ni Nickel|Cu Copper|Zn Zinc|Ga Gallium|
Ge Germanium|As Arsenic|Se Selenium|Br Bromine|Kr Krypton|Rb Rubidium|Sr Strontium|Y Yttrium|Zr Zirconium|
Nb Niobium|Mo Molybdenum|Tc Technetium|Ru Ruthenium|Rh Rhodium|Pd Palladium|Ag Silver|Cd Cadmium|In Indium|Sn Tin|
Sb Antimony|Te Tellurium|I Iodine|Xe Xenon|Cs Cesium|Ba Barium|La Lanthanum|Ce Cerium|Pr Praseodymium|Nd Neodymium|
Pm Promethium|Sm Samarium|Eu Europium|Gd Gadolinium|Tb Terbium|Dy Dysprosium|Ho Holmium|Er Erbium|Tm Thulium|
Yb Ytterbium|Lu Lutetium|Hf Hafnium|Ta Tantalum|W Tungsten|Re Rhenium|Os Osmium|Ir Iridium|Pt Platinum|Au Gold|
Hg Mercury|Tl Thallium|Pb Lead|Bi Bismuth|Po Polonium|Ra Radium|Ac Actinium|Th Thorium|Pa Protactinium|U Uranium|
Np Neptunium|Pu Plutonium|Am Americium|Cm Curium"""
NAME2SYM: dict[str, str] = {}
for _e in _ELEMENTS.replace("\n", "").split("|"):
    _s, _n = _e.split()
    NAME2SYM[_n.lower()] = _s
SYMBOLS = set(NAME2SYM.values())
# Part I OCR renders "Iridium"/"Iron" as "Tridium"/"Tron" (capital I -> T)
NAME_FIXES = {"tridium": "iridium", "tron": "iron", "indlum": "indium"}


def element_from_name(token: str):
    """Return (name, symbol) for a (possibly OCR-damaged) element name token."""
    t = re.sub(r"[^A-Za-z]", "", token).lower()
    t = NAME_FIXES.get(t, t)
    if t in NAME2SYM:
        return t.capitalize(), NAME2SYM[t]
    m = get_close_matches(t, list(NAME2SYM), n=1, cutoff=0.8)
    if m:
        return m[0].capitalize(), NAME2SYM[m[0]]
    return None, None


def element_symbol(token: str):
    """Part II element column: 'Eu', "U'", 'u', 'Vv', 'WwW', 'Tbh' -> symbol or None.

    The 'Vv'/'WwW'/'Yy' spellings are tesseract reading the capital + a stray
    stroke; any rescue here is still gated by check (a), which also needs the
    wavelength, intensity and spectrum to match.
    """
    t = re.sub(r"[^A-Za-z]", "", token)
    if not t:
        return None
    cand = t[0].upper() + t[1:].lower()
    if cand in SYMBOLS:
        return cand
    if len(set(t.lower())) == 1 and t[0].upper() in SYMBOLS:  # 'Vv', 'WwW', 'Yy'
        return t[0].upper()
    if len(t) == 3 and (t[:2].capitalize() in SYMBOLS) and t[2] in "hHkK":  # 'Tbh'
        return t[:2].capitalize()
    return None


# ---------------------------------------------------------------- fields
_ION_MAP = str.maketrans({c: "I" for c in "IiLl1|]!JjtTf[}{()/\\"})
_BAND_RE = re.compile(r"^([A-Z][a-z]?)O$")


def norm_spectrum(tok: str | None):
    """OCR spectrum token -> 'I' | 'II' | 'III' | band head 'LuO' | None.

    tesseract renders the Roman numerals as I, II, Il, I], 1], if, il ... and
    sometimes prefixes a stray 'M'. Oxide band heads (LaO, TiO ...) are printed
    in the Spectrum column in place of an ion stage.
    """
    if not tok:
        return None
    t = tok.strip()
    if t in ("H", "n", "N", "u"):
        return "II"
    mb = _BAND_RE.match(t)
    if mb and mb.group(1) in SYMBOLS:
        return t
    if len(t) > 1 and t[0] in "MN" and set(t[1:]) <= set("IiLl1|]!Jjf"):
        t = t[1:]
    t = t.translate(_ION_MAP)
    return t if t in ("I", "II", "III") else None


CHAR_OK = set("bcdhlsw")


def norm_chars(ch: str | None):
    """Character letters after the intensity -> (normalised, ok). I/i read for l."""
    if not ch:
        return "", True
    c = ch.replace("I", "l").replace("i", "l").replace("o", "").replace("O", "")  # stray 'o' ('oh') is a speck
    return c, all(x in CHAR_OK for x in c)


_SEP = r"[^\d\s]{1,3}"
_SPEC = r"[A-Za-z|\]\[!1{}()/\\]{1,5}"
P1_ROW = re.compile(r"^(?P<head>.*?)(?<![\d.])(?P<wl>\d{4}\.\d\d)\b(?P<rest>.*)$")
_PAIR = rf"(?P<lo>\d{{1,6}})(?:\s*{_SEP}\s*|\s+[17]\s+)(?P<hi>\d{{1,6}})"  # dash read as 7/1 too
P1_REST = re.compile(rf"^[\s.,:;'`~]*(?P<spec>{_SPEC})?[\s.,:;'`~]*(?:{_PAIR})?\W*$")
LEVELS_ONLY = re.compile(rf"^\W*{_PAIR}\W*$")
P2_ROW = re.compile(
    r"^(?P<head>.*?)(?<![\d.])(?P<wl>\d{4}\.\d\d)\s+(?P<el>[A-Za-z][A-Za-z'`.]{0,2})[\s_=~.:'`|-]*\s+"
    r"(?P<spec>" + _SPEC + r")\W*$"
)
P2_ROW_NOSPEC = re.compile(
    r"^(?P<head>.*?)(?<![\d.])(?P<wl>\d{4}\.\d\d)\s+(?P<el>[A-Za-z][A-Za-z'`.]{0,2})\W*$"
)
_HEAD_INT = re.compile(r"^\W*(\d{1,5})(?!\d)(.*)$")
_LONE_L = re.compile(r"(?<![\w])[1|\]](?![\w])")
PAGE_NUMBER = re.compile(r"^\W*\d{1,3}\W*$")


def parse_head(head: str):
    """Text left of the wavelength -> (intensity str|None, character letters str|None).

    The intensity is the first number; the character code is the last letter run
    after it. A lone '1' or '|' there is tesseract's reading of the letter 'l'.
    """
    mi = _HEAD_INT.match(head)
    if not mi:
        if re.fullmatch(r"\W*[lI|]{2}\W*", head):  # the intensity 11 read as 'll'
            return "11", None
        return None, None
    # the code c printed after an intensity is read as a cent or copyright sign ('45 ¢ 6016.79'): 34 validated
    # lines had lost it, and all five checked on the page print c (tail adjudication, 2026-10-07)
    tail = mi.group(2).replace("¢", "c").replace("©", "c")
    letters = re.findall(r"[A-Za-z]+", tail)
    ch = letters[-1] if letters else ""
    if not ch and _LONE_L.search(tail):
        ch = "l"
    return mi.group(1), (ch or None)


_DEC_SPACE = re.compile(r"(\d{4})\s*\.\s*(\d\d)\b")


_DIGIT_FIXES = (
    (re.compile(r"(?<=\d)[\]\[|!]"), "1"),      # '4799.9]' '912]'  (the digit 1 read as a bracket)
    (re.compile(r"[$§](?=\d)"), "5"),             # '$157.43'
    (re.compile(r"\+(?=\d)"), "4"),               # '+1761' (the digit 4 read as a plus)
    (re.compile(r"(?<=\d)O(?=\d|\b)|\bO(?=\d)"), "0"),
)


def clean_row_text(text: str) -> str:
    """Undo systematic tesseract slips before parsing: split decimal points
    ('4053 .96'), and bracket/dollar glyphs read for the digits 1 and 5. Each
    rescued row is still held to checks a, b and c."""
    text = _DEC_SPACE.sub(r"\1.\2", text.strip())
    for rx, rep in _DIGIT_FIXES:
        text = rx.sub(rep, text)
    return text


def parse_part1_row(text: str):
    """One Part I row string -> dict, or None if it has no wavelength.

    Keys: int, ch, wl, spec_raw, lo, hi (strings/None), rest_ok (bool).
    A row that is only a level pair returns {'levels_only': (lo, hi)}.
    """
    text = clean_row_text(text)
    m = LEVELS_ONLY.match(text)
    if m:
        return {"levels_only": (int(m["lo"]), int(m["hi"]))}
    m = P1_ROW.match(text)
    if not m:
        return None
    rest = m["rest"]
    r = P1_REST.match(rest)
    iv, ch = parse_head(m["head"])
    d = {"int": iv, "ch": ch, "wl": m["wl"], "rest_ok": bool(r), "rest": rest.strip(),
         "spec_raw": None, "lo": None, "hi": None}
    if r:
        d["spec_raw"], d["lo"], d["hi"] = r["spec"], r["lo"], r["hi"]
    return d


def parse_part2_row(text: str):
    text = clean_row_text(text)
    m = P2_ROW.match(text)
    if not m:
        m = P2_ROW_NOSPEC.match(text)       # the page prints no spectrum for this line
        if not m or element_symbol(m["el"]) is None:
            return None
        iv, ch = parse_head(m["head"])
        return {"int": iv, "ch": ch, "wl": m["wl"], "el": m["el"], "spec_raw": None}
    iv, ch = parse_head(m["head"])
    return {"int": iv, "ch": ch, "wl": m["wl"], "el": m["el"], "spec_raw": m["spec"]}


# ---------------------------------------------------------------- physics
def edlen_n_minus_1(sigma_um: float) -> float:
    s2 = sigma_um * sigma_um
    return (8342.13 + 2406030.0 / (130.0 - s2) + 15997.0 / (38.9 - s2)) * 1e-8


def air_to_vac(wl_air_A: float) -> float:
    """Edlen (1966) standard air -> vacuum wavelength in Angstrom."""
    wv = wl_air_A
    for _ in range(6):
        wv = wl_air_A * (1.0 + edlen_n_minus_1(1e4 / wv))  # sigma in um^-1 = 1e4/lambda[A]
    return wv


def level_residual(wl_air: float, lo: int, hi: int) -> float:
    """(E_hi - E_lo) - 1e8/lambda_vac, in cm-1."""
    return (hi - lo) - 1e8 / air_to_vac(wl_air)


LEVEL_ROUNDING_CM1 = 1.0     # two integer levels, each +-0.5, so their difference is good to +-1
WL_PRINT_A = 0.005           # wavelengths are printed to 0.01 A
BOOK_SLOP_CM1 = 0.5          # empirical allowance, see level_tolerance


def level_tolerance(wl_air: float) -> float:
    """Per-row tolerance (cm-1) of check b, from the rounding budget plus a measured allowance.

    budget = 1.0 (levels) + 1e8 * 0.005 / lambda^2 (wavelength printed to 0.01 A; 0.01 cm-1 at 9000 A,
    0.08 cm-1 at 2500 A); the air->vacuum formula adds < 0.01 cm-1 (Edlen vs the older tables differ by
    ~1e-8 in n) and is ignored. On the 26,910 lines that tesseract, paddle AND Part II all agree on, 0.6 %
    exceed that budget (up to ~1 cm-1 beyond it; the book's own wavelengths and levels are not perfectly
    mutually consistent), and 30 of 30 hand-checked lines at 1-2 cm-1 had correctly read levels. The
    99.9th percentile of the excess over the budget is 0.43 cm-1, hence BOOK_SLOP_CM1 = 0.5. Larger
    allowances (2 cm-1 fixed) would stop catching 2 cm-1 digit errors (about half would pass).
    """
    return LEVEL_ROUNDING_CM1 + 1e8 * WL_PRINT_A / (wl_air * wl_air) + BOOK_SLOP_CM1


def level_ok(wl_air: float, lo: int, hi: int) -> bool:
    return abs(level_residual(wl_air, lo, hi)) <= level_tolerance(wl_air)


def lnds_weighted(values: list[float], weights: list[int]) -> set[int]:
    """Indices of the maximum-WEIGHT non-decreasing subsequence (Fenwick tree, O(n log n)).

    Rows that are clean and independently confirmed weigh more than garbled leftovers, so when two
    neighbours contradict each other the garbled one is the one reported out of order."""
    n = len(values)
    if n == 0:
        return set()
    ranks = {v: k + 1 for k, v in enumerate(sorted(set(values)))}
    size = len(ranks)
    tree = [(0, -1)] * (size + 1)

    def query(r):
        best = (0, -1)
        while r > 0:
            if tree[r][0] > best[0]:
                best = tree[r]
            r -= r & -r
        return best

    def update(r, val):
        while r <= size:
            if val[0] > tree[r][0]:
                tree[r] = val
            r += r & -r

    parent = [-1] * n
    score = [0] * n
    for i, v in enumerate(values):
        best = query(ranks[v])
        score[i] = best[0] + weights[i]
        parent[i] = best[1]
        update(ranks[v], (score[i], i))
    i = max(range(n), key=lambda k: score[k])
    out = set()
    while i >= 0:
        out.add(i)
        i = parent[i]
    return out


def row_weight(rec) -> int:
    clean = not [x for x in rec["_reasons"] if x != "wl_out_of_order"]
    return 1 + (2 if clean else 0) + (1 if rec.get("_image_ok") else 0)


def lnds_members(values: list[float]) -> set[int]:
    """Indices of one longest non-decreasing subsequence (patience, O(n log n))."""
    tails: list[float] = []
    tidx: list[int] = []
    prev = [-1] * len(values)
    for i, v in enumerate(values):
        k = bisect.bisect_right(tails, v)
        if k == len(tails):
            tails.append(v)
            tidx.append(i)
        else:
            tails[k] = v
            tidx[k] = i
        prev[i] = tidx[k - 1] if k else -1
    out: set[int] = set()
    i = tidx[-1] if tidx else -1
    while i >= 0:
        out.add(i)
        i = prev[i]
    return out


# ---------------------------------------------------------------- TSV pages
def read_tsv_words(path: str):
    words = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        rd = csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rd, None)
        for r in rd:
            if len(r) < 12 or r[0] != "5" or not r[11].strip():
                continue
            left, top, w, h = (int(x) for x in r[6:10])
            words.append({"line": (int(r[2]), int(r[3]), int(r[4])), "left": left, "top": top, "w": w, "h": h,
                          "conf": float(r[10]), "text": r[11].strip(),
                          "xc": left + w / 2.0, "yc": top + h / 2.0})
    return words


def page_width(words):
    return max((w["left"] + w["w"] for w in words), default=1)


def cluster_rows(words, gap=18.0):
    """Cluster words (one panel) into rows by vertical centre; returns [(y, text)]."""
    rows, cur, cy = [], [], None
    for w in sorted(words, key=lambda w: (w["yc"], w["left"])):
        if cur and abs(w["yc"] - cy) > gap:
            rows.append(cur)
            cur = []
        cur.append(w)
        cy = sum(x["yc"] for x in cur) / len(cur)
    if cur:
        rows.append(cur)
    out = []
    for r in rows:
        r.sort(key=lambda w: w["left"])
        out.append((sum(x["yc"] for x in r) / len(r), " ".join(x["text"] for x in r)))
    return out


def split_panels(words, fractions, width):
    edges = [f * width for f in fractions]
    panels = [[] for _ in range(len(edges) + 1)]
    for w in words:
        panels[bisect.bisect_right(edges, w["xc"])].append(w)
    return panels


HEADER_RE = re.compile(r"observed\s*lines|all\s*observed", re.I)
DATA_LIKE = re.compile(r"\d{3,}")
P1_PANELS = (0.5,)
P2_PANELS = (0.355, 0.66)


def header_info(words):
    """(y, name_token) of the '<Name> - all observed lines' header, else None."""
    lines = defaultdict(list)
    for w in words:
        lines[w["line"]].append(w)
    for key, ws in sorted(lines.items(), key=lambda kv: min(w["top"] for w in kv[1])):
        ws.sort(key=lambda w: w["left"])
        txt = " ".join(w["text"] for w in ws)
        mo = re.match(r"\W*Observed\s+lines?\s+of\s+(\w+)", txt, re.I)  # tables of 1-2 lines (carbon)
        if mo:
            return min(w["yc"] for w in ws), mo.group(1)
        if HEADER_RE.search(txt) and not re.search(r"\d", txt[:30]):
            first = re.split(r"[—–\-\s]+", txt.strip())[0]
            return min(w["yc"] for w in ws), first
    return None


def has_title(words):
    txt = " ".join(w["text"] for w in words)
    return bool(re.search(r"Normal\s+state", txt)) and bool(re.search(r"Z\s*[=:]", txt))


# ---------------------------------------------------------------- Part I / II scan
SPARSE_SUFFIX = "_sparse"   # ocr/p1_sparse = tesseract --psm 11, same render, recovers rows psm 6 drops
MERGE_TOL_PX = 14           # same panel + vertical centres this close = the same printed row


def _page_rows(words, width, fractions, ymin):
    body = [w for w in words if w["yc"] > ymin]
    out = []
    for pi, panel in enumerate(split_panels(body, fractions, width)):
        for y, text in cluster_rows(panel):
            out.append((pi, y, text))
    return out


def merge_passes(primary, extra, tol=MERGE_TOL_PX):
    """Align row clusters of two OCR passes of the SAME render by (panel, y).

    Returns [{'panel', 'y', 'texts': [primary_text, extra_text]}] in reading order;
    a row only one pass saw has one text.
    """
    out = [{"panel": p, "y": y, "texts": [t]} for p, y, t in primary]
    for p, y, t in extra:
        best = None
        for c in out:
            if c["panel"] == p and abs(c["y"] - y) <= tol and len(c["texts"]) == 1:
                if best is None or abs(c["y"] - y) < abs(best["y"] - y):
                    best = c
        if best is not None:
            best["texts"].append(t)
        else:
            out.append({"panel": p, "y": y, "texts": [t]})
    out.sort(key=lambda c: (c["panel"], c["y"]))
    return out


def scan_part1(ocr_dir: str):
    """Walk Part I pages in order -> row clusters (reading order) with 1-2 OCR texts each.

    The element comes from the '<Name> - all observed lines' header of the psm-6 pass;
    the psm-11 pass (if present) only contributes row texts at the same coordinates.
    """
    state = None  # (name, symbol) while inside a main table
    clusters = []
    for path in sorted(glob.glob(os.path.join(ocr_dir, "p1", "*.tsv"))):
        pg = int(os.path.basename(path)[:4])
        words = read_tsv_words(path)
        if not words:
            continue
        if has_title(words):
            state = None
        hdr = header_info(words)
        if state is None and not hdr:
            continue
        ymin = -1.0
        if hdr:
            ymin = hdr[0]
            name, sym = element_from_name(hdr[1])
            if sym:
                state = (name, sym)
            elif state is None:  # new element whose name OCR could not resolve: keep the raw token
                state = (hdr[1], None)
            # else: damaged header on a continuation page -> stay with the current element
        if state is None:
            continue
        width = page_width(words)
        rows_a = _page_rows(words, width, P1_PANELS, ymin + 20)
        sp = os.path.join(ocr_dir, "p1" + SPARSE_SUFFIX, os.path.basename(path))
        rows_b = _page_rows(read_tsv_words(sp), width, P1_PANELS, ymin + 20) if os.path.exists(sp) else []
        for c in merge_passes(rows_a, rows_b):
            c.update(element=state[0], symbol=state[1], page=pg)
            clusters.append(c)
    return clusters


def scan_part2(ocr_dir: str):
    """Part II Table 2 rows from both OCR passes (from the first page headed 'Table 2')."""
    rows, unparsed = [], []
    start = None
    for path in sorted(glob.glob(os.path.join(ocr_dir, "p2", "*.tsv"))):
        words = read_tsv_words(path)
        first = " ".join(w["text"] for w in sorted(words, key=lambda w: (w["top"] // 40, w["left"]))[:6])
        if re.match(r"\W*table\s*2\b", first, re.I):
            start = int(os.path.basename(path)[:4])
            break
    if start is None:
        return rows, unparsed
    for suffix in ("", SPARSE_SUFFIX):
        for path in sorted(glob.glob(os.path.join(ocr_dir, "p2" + suffix, "*.tsv"))):
            pg = int(os.path.basename(path)[:4])
            if pg <= start:
                continue
            words = read_tsv_words(path)
            if not words:
                continue
            width = page_width(words)
            for pi, y, text in _page_rows(words, width, P2_PANELS, 260):
                p = parse_part2_row(text)
                if p is None:
                    if DATA_LIKE.search(text) and not PAGE_NUMBER.match(text):
                        unparsed.append({"page": pg, "panel": pi, "raw": text, "pass": suffix or "psm6"})
                    continue
                p.update(page=pg, panel=pi, y=round(y), raw=text, **{"pass": suffix or "psm6"})
                rows.append(p)
    return rows, unparsed


# ---------------------------------------------------------------- build
# Part II prints Scandium's 'Sc' as 'Se' (Selenium, only 5 lines in the whole book) so
# 'Se' rows are also indexed as 'Sc'; the join still needs wavelength+intensity+spectrum.
ELEMENT_OCR_ALIASES = {"Se": ("Sc",)}


UNCLASSIFIED = "unclassified"     # the page prints no spectrum for the line


def build_part2_index(rows):
    idx = defaultdict(list)
    n_ok = 0
    for r in rows:
        sym = element_symbol(r["el"])
        if not sym:
            continue
        spec = norm_spectrum(r["spec_raw"]) if r["spec_raw"] else UNCLASSIFIED
        if not spec:
            continue
        n_ok += 1
        iv = int(r["int"]) if r["int"] else None
        for sy in (sym,) + tuple(ELEMENT_OCR_ALIASES.get(sym, ())):
            idx[(sy, spec)].append((float(r["wl"]), iv))
            idx[("*", sy)].append((float(r["wl"]), iv, spec))      # every reading of this element, for twin lookups
    for v in idx.values():
        v.sort(key=lambda t: t[0])
    return idx, n_ok


def part2_twins(idx, sym, wl, iv):
    """Spectra of the Part II rows that are the same printed line (element, +-0.01 A, same intensity)."""
    lst = idx.get(("*", sym), [])
    keys = [x[0] for x in lst]
    i = bisect.bisect_left(keys, wl - 0.0101)
    out = []
    while i < len(lst) and lst[i][0] <= wl + 0.0101:
        if lst[i][1] == iv:
            out.append(lst[i][2])
        i += 1
    return out


def part2_join(idx, sym, spec, wl, iv):
    """True if a Part II row of this element/spectrum is within 0.01 A with the same intensity."""
    lst = idx.get((sym, spec))
    if not lst:
        return False
    keys = [x[0] for x in lst]
    i = bisect.bisect_left(keys, wl - 0.0101)
    while i < len(lst) and lst[i][0] <= wl + 0.0101:
        if lst[i][1] == iv:
            return True
        i += 1
    return False


LOW_YIELD_SHARE = 0.60
OUT_COLS = ["line_id", "element", "symbol", "ion_stage", "spectrum_printed", "spectrum_ocr", "wavelength_A_air_printed",
            "wavelength_nm_air", "wavelength_A_vac", "intensity_printed", "intensity_value", "char_codes",
            "e_lower_cm1", "e_upper_cm1", "e2_lower_cm1", "e2_upper_cm1", "ion_stage_2", "b_residual_cm1",
            "check_a_part2_join", "check_d_two_engine", "check_b_levels", "check_c_parse", "validated", "reasons", "flags", "intensity_note", "prev_row_has_d", "ocr_repair", "ruling",
            "pdf_page", "panel", "row_y_px300", "ocr_pass", "ocr_row", "ocr_row_alt", "paddle_row"]


def _resolve_row(r):
    reasons = []
    iv = int(r["int"]) if r["int"] else None
    chars, ch_ok = norm_chars(r["ch"])
    if not ch_ok:
        reasons.append("bad_char_code")
    spec = norm_spectrum(r["spec_raw"])
    if spec is None:
        reasons.append("bad_spectrum")
    if not r["rest_ok"]:
        reasons.append("rest_unparsed")
    lo = int(r["lo"]) if r["lo"] else ""
    hi = int(r["hi"]) if r["hi"] else ""
    if lo != "" and hi != "" and not (hi > lo):
        reasons.append("levels_not_ordered")
    wl = float(r["wl"])
    if not (1000.0 <= wl <= 12000.0):
        reasons.append("wl_range")
    if iv is not None and not (1 <= iv <= 90000):
        reasons.append("intensity_range")
    if r["symbol"] is None:
        reasons.append("unknown_element")
    return {"element": r["element"], "symbol": r["symbol"] or "", "_symbol": r["symbol"], "ion_stage": spec or "",
            "spectrum_printed": r["spec_raw"] or "", "wavelength_A_air_printed": r["wl"], "_wl": wl, "_int": iv,
            "intensity_printed": r["int"] or "", "char_codes": chars, "e_lower_cm1": lo, "e_upper_cm1": hi,
            "e2_lower_cm1": "", "e2_upper_cm1": "", "ion_stage_2": "", "pdf_page": r["page"], "panel": r["panel"],
            "row_y_px300": r["y"], "ocr_row": r["raw"], "_page": r["page"], "_reasons": reasons, "_spec": spec}


# ---------------------------------------------------------------- repair by check (b)
_CONFUSED = {"1": "47", "4": "19", "7": "12", "2": "7", "3": "85", "5": "683", "6": "580", "8": "3569", "0": "689",
             "9": "408"}


def _digit_variants(num: str):
    """All single-digit substitutions of a digit string with plausible OCR confusions."""
    for i, c in enumerate(num):
        for r in _CONFUSED.get(c, ""):
            yield num[:i] + r + num[i + 1:]


NEAR_MISS_CM1 = 5.0   # residuals up to this are genuine data slop; repair only bigger ones


def try_repair(rec) -> bool:
    """Fix ONE misread digit in wavelength / lower / upper level when that is the
    unique single-digit change making check (b) pass.

    Check (b) is independent evidence: a wrong substitution would have to land
    within ~1 cm-1 of 1e8/lambda_vac by accident. Checks (a) and (c) still apply
    afterwards. Only rows with exactly one printed level pair are considered.
    """
    lo, hi = rec["e_lower_cm1"], rec["e_upper_cm1"]
    if lo == "" or hi == "" or rec["e2_lower_cm1"] != "":
        return False
    wl_s = rec["wavelength_A_air_printed"]
    if hi > lo and abs(level_residual(rec["_wl"], lo, hi)) <= NEAR_MISS_CM1:
        return False   # a near miss (rounding / improved wavelength), not a misread digit: leave it alone
    hits = []
    ip, fp = wl_s.split(".")
    for v in _digit_variants(ip + fp):
        w = float(v[:-2] + "." + v[-2:])
        if hi > lo and level_ok(w, lo, hi):
            hits.append(("wl", f"{v[:-2]}.{v[-2:]}", lo, hi))
    for v in _digit_variants(str(lo)):
        if hi > int(v) and level_ok(rec["_wl"], int(v), hi):
            hits.append(("lo", wl_s, int(v), hi))
    for v in _digit_variants(str(hi)):
        if int(v) > lo and level_ok(rec["_wl"], lo, int(v)):
            hits.append(("hi", wl_s, lo, int(v)))
    if len(hits) != 1:
        return False
    what, wl_new, lo_new, hi_new = hits[0]
    rec["ocr_repair"] = {"wl": f"wl {wl_s}->{wl_new}", "lo": f"E_lower {lo}->{lo_new}",
                         "hi": f"E_upper {hi}->{hi_new}"}[what]
    rec["wavelength_A_air_printed"], rec["_wl"] = wl_new, float(wl_new)
    rec["e_lower_cm1"], rec["e_upper_cm1"] = lo_new, hi_new
    rec["_reasons"] = [x for x in rec["_reasons"] if x not in ("levels_not_ordered", "wl_range")]
    if not (1000.0 <= rec["_wl"] <= 12000.0):
        rec["_reasons"].append("wl_range")
    return True


def _finish(rec, p2_idx, legend=False):
    wl, iv = rec["_wl"], rec["_int"]
    rec["wavelength_nm_air"] = f"{wl / 10:.3f}"
    rec["wavelength_A_vac"] = f"{air_to_vac(wl):.3f}"
    rec["intensity_value"] = "" if iv is None else iv
    # a missing intensity is legal only for the 2nd component of a 'd' double; judged vs previous in build order
    # (handled by caller via _prev_d); here: flag, relaxed in build_all.
    if iv is None and not (rec.get("_second_component_ok") or rec.get("_blank_int_ok")):
        rec["_reasons"].append("no_intensity")
    # (a)
    a = bool(rec["_spec"]) and bool(rec["_symbol"]) and part2_join(p2_idx, rec["_symbol"], rec["_spec"], wl, iv)
    rec["check_a_part2_join"] = "pass" if a else "fail"
    # (d) two independent engines agree (tesseract vs paddle); NA when paddle never read this line
    dflag = rec.get("_d")
    rec["check_d_two_engine"] = "NA" if dflag is None else ("pass" if dflag else "fail")
    d = dflag is True
    # (b)
    pairs = []
    if rec["e_lower_cm1"] != "" and rec["e_upper_cm1"] != "":
        pairs.append((rec["e_lower_cm1"], rec["e_upper_cm1"]))
    if rec["e2_lower_cm1"] != "" and rec["e2_upper_cm1"] != "":     # half a pair is not checkable
        pairs.append((rec["e2_lower_cm1"], rec["e2_upper_cm1"]))
    if pairs:
        res = [level_residual(wl, lo, hi) for lo, hi in pairs]
        best = min(res, key=abs)
        rec["b_residual_cm1"] = f"{best:.2f}"
        b = any(level_ok(wl, lo, hi) for lo, hi in pairs)
        rec["check_b_levels"] = "pass" if b else "fail"
    else:
        rec["b_residual_cm1"] = ""
        rec["check_b_levels"] = "NA"
    # every code is held to the legend at the end: a code restored from tesseract onto an adopted paddle read
    # ('S' for the 5 of "15", 'WlG', 'ee') never met the parse check and validated unseen (2026-10-07)
    # (only once the rulings are in -- legend=True from the weighted finalize -- so the paddle merge's adoption
    # decisions are the same as before: there a restored junk letter would revert a good paddle read)
    if legend and not all(ch in CHAR_OK for ch in rec["char_codes"]) and "bad_char_code" not in rec["_reasons"]:
        rec["_reasons"].append("bad_char_code")
    # (c)
    c = not rec["_reasons"]
    rec["check_c_parse"] = "pass" if c else "fail"
    flags = []
    # printed levels that disagree with the printed wavelength, but a and d (Part II and a second engine) confirm
    # that the page really carries these numbers: a faithful transcription of an inconsistent source line
    # (or an adjudicator read every field of the row on the page image: the image is what a and d stand in for)
    src_incons = rec["check_b_levels"] == "fail" and c and ((a and d) or bool(rec.get("_image_ok")))
    if src_incons:
        flags.append("source_levels_inconsistent")
    if rec.get("_blank_spec"):
        flags.append("ion_stage_unclassified")
    if rec.get("_blank_int_ok"):
        flags.append("intensity_blank_three_reads")
    rec["flags"] = ";".join(flags)
    img = bool(rec.get("_image_ok"))     # a human read the page image (rulings_batch_N.tsv 'confirmed' / corrections)
    if img:
        flags.append("image_confirmed")
    if rec.get("_image_unreadable"):
        flags.append("image_unreadable")
    flags.extend(f for f in rec.get("_extra_flags", []) if f not in flags)
    rec["flags"] = ";".join(flags)
    rec["validated"] = "yes" if ((a or d or img) and (rec["check_b_levels"] != "fail" or src_incons) and c) else "no"
    reasons = list(rec["_reasons"])
    if not a and not d and not img:
        reasons.append("no_part2_match")
    if rec.get("_contested") and rec["validated"] == "yes":
        # tesseract's read validated, but paddle read intensity / wavelength / ion stage differently and its
        # own read passes b and c: neither is trusted until someone looks at the page
        rec["validated"] = "contested"
        reasons.append("contested")
    if rec["check_b_levels"] == "fail" and not src_incons:
        reasons.append("levels_inconsistent")
    if rec["validated"] == "no" and rec.get("_ruled"):
        rec["validated"] = "ruled"     # corrected on the page image but the checks cannot confirm it
    rec["reasons"] = ",".join(reasons)


def mark_second_components(recs):
    """A blank-intensity row directly after a 'd' row (same element) is the 2nd component."""
    for i, rec in enumerate(recs):
        if rec["_int"] is None and i > 0:
            p = recs[i - 1]
            if p["element"] == rec["element"] and "d" in p["char_codes"] and 0 < rec["_wl"] - p["_wl"] < 1.0:
                rec["_second_component_ok"] = True


def _local_score(rec, p2_idx):
    """(all three local checks pass, #checks passing) for choosing between the two OCR reads.

    Neighbour-dependent evidence (wavelength order) is NOT used here, so choosing
    a read cannot hide an ordering error; every final flag is recomputed in _finish.
    """
    wl, iv = rec["_wl"], rec["_int"]
    a = bool(rec["_spec"]) and bool(rec["_symbol"]) and part2_join(p2_idx, rec["_symbol"], rec["_spec"], wl, iv)
    lo, hi = rec["e_lower_cm1"], rec["e_upper_cm1"]
    b = None if (lo == "" or hi == "") else (hi > lo and level_ok(wl, lo, hi))
    c = not rec["_reasons"]
    n = int(a) + int(b is not False) + int(c)
    return (a and c and b is not False, n)


def build_all(root: str):
    ocr = os.path.join(root, "ocr")
    clusters = scan_part1(ocr)
    p2_rows, p2_unparsed = scan_part2(ocr)
    idx, p2_ok = build_part2_index(p2_rows)
    prelim, p1_unparsed, furniture = [], [], 0
    n_two_reads = n_alt_won = 0
    for c in clusters:
        info = {"element": c["element"], "symbol": c["symbol"], "page": c["page"], "panel": c["panel"],
                "y": round(c["y"])}
        reads = []
        for k, text in enumerate(c["texts"]):
            p = parse_part1_row(text)
            if p is not None:
                p.update(info, raw=text)
            reads.append((k, text, p))
        lines = [(k, t, p) for k, t, p in reads if p is not None and "wl" in p]
        if lines:
            recs = []
            for k, t, p in lines:
                rec = _resolve_row(p)
                try_repair(rec)
                rec["ocr_pass"] = "psm6" if k == 0 else "psm11"
                rec["ocr_row_alt"] = next((tt for kk, tt, _ in reads if kk != k), "")
                recs.append((_local_score(rec, idx), -k, rec))
            n_two_reads += len(c["texts"]) == 2
            best = max(recs, key=lambda r: (r[0], r[1]))
            n_alt_won += best[2]["ocr_pass"] == "psm11" and len(c["texts"]) == 2
            prelim.append(best[2])
            continue
        lv = [p for _, _, p in reads if p is not None and "levels_only" in p]
        if lv:
            # a second level pair belongs to the row above ONLY if that row printed a first pair; a lone
            # level fragment under a row without levels (Dy p82 4176.60, Ho p135 7593.64) is not its levels
            if (prelim and prelim[-1]["_page"] == c["page"] and prelim[-1]["e2_lower_cm1"] == ""
                    and prelim[-1]["e_lower_cm1"] != ""):
                prelim[-1]["e2_lower_cm1"], prelim[-1]["e2_upper_cm1"] = lv[0]["levels_only"]
            else:
                p1_unparsed.append({"element": c["element"], "symbol": c["symbol"], "page": c["page"],
                                    "panel": c["panel"], "y": round(c["y"]), "raw": " || ".join(c["texts"])})
            continue
        data = [t for _, t, _ in reads if DATA_LIKE.search(t) and not PAGE_NUMBER.match(t)]
        if data:
            p1_unparsed.append({"element": c["element"], "symbol": c["symbol"], "page": c["page"],
                                "panel": c["panel"], "y": round(c["y"]), "raw": " || ".join(data)})
        else:
            furniture += 1
    finalize(prelim, idx)
    paddle = {}
    baseline = _page_stats(prelim)
    paddle_dir = os.path.join(ocr, "p1_paddle")
    paddle_review = []
    if os.path.isdir(paddle_dir):
        prelim, paddle, paddle_review = merge_paddle(prelim, idx, paddle_dir)
        paddle["pages_before"] = {p: baseline[p] for p in paddle.pop("pages")}
        paddle["pages_after"] = {p: _page_stats(prelim).get(p, [0, 0]) for p in paddle["pages_before"]}
    n_repaired = sum(1 for r in prelim if r.get("ocr_repair"))
    assign_line_ids(prelim, root)
    stats = {"clusters_with_two_reads": n_two_reads, "clusters_where_psm11_read_won": n_alt_won}
    stats["blank_rules"] = settle_blanks(prelim, idx)
    finalize(prelim, idx)
    stats["rulings"] = apply_rulings(prelim, idx, os.path.join(root, "rulings.tsv"))
    st_po, paddle_review, p1_unparsed, resolved = apply_paddle_only_rulings(prelim, paddle_review, p1_unparsed, root)
    stats["paddle_only_rulings"], stats["_paddle_only_resolved"] = st_po, resolved
    stats["rulings_on_added_lines"] = apply_rulings(prelim, idx, os.path.join(root, "rulings.tsv"), only_added=True)
    junk = [r for r in prelim if r.get("_not_a_line") is not None]
    prelim = [r for r in prelim if r.get("_not_a_line") is None]
    stats["not_a_line_removed"] = len(junk)
    stats["_not_a_line"] = [{"line_id": r["line_id"], "pdf_page": r["pdf_page"], "panel": r["panel"],
                             "wavelength_A": r["wavelength_A_air_printed"], "ocr_row": r.get("ocr_row", ""),
                             "evidence_note": r["_not_a_line"]} for r in junk]
    prelim, removed = dedupe_lines(prelim, idx)
    prelim, n_moved = reposition_corrected(prelim)
    stats["rows_repositioned"] = n_moved
    for rec in prelim:
        if rec.get("_image_ok"):
            _accept_page_blanks(rec)
    finalize(prelim, idx, weighted=True)   # the weighted order check is only used once the rulings are in
    stats["spectrum_labels_canonicalised"] = canonical_spectrum_labels(prelim)
    stats["duplicates_removed"] = len(removed)
    stats["_duplicates"] = removed
    return prelim, p1_unparsed, furniture, p2_rows, p2_unparsed, p2_ok, n_repaired, stats, paddle, paddle_review


def canonical_spectrum_labels(recs):
    """spectrum_printed carries the label as the PAGE prints it; the OCR text moves to spectrum_ocr. It held the raw
    read ('Il', 'I]', ']', '|', '1' ...: 3,124 lines, 2026-10-07), which every check already normalised into
    ion_stage. Runs last: nothing in the build reads spectrum_printed after this."""
    n = 0
    for rec in recs:
        raw = rec.get("spectrum_printed", "")
        rec["spectrum_ocr"] = raw
        canon = "" if rec["ion_stage"] in ("", UNCLASSIFIED) else rec["ion_stage"]
        if raw != canon and (norm_spectrum(raw) == rec["ion_stage"] or canon == ""):
            rec["spectrum_printed"] = canon
            n += 1
    return n


def assign_line_ids(prelim, root):
    """PERMANENT line_ids for parsed lines (2026-10-07). They were the build position, so any parser change that
    reads one more row renumbered every later line -- and rulings, audits and added-line ids all cite them.
    line_ids.tsv maps (page, panel, wavelength as parsed before any ruling, occurrence on that panel) -> id,
    append-only. The first run writes it with exactly the old position numbering, so no id moves; later a new
    parsed row takes the next number and a row the parser no longer produces leaves its id unused."""
    path = os.path.join(root, "line_ids.tsv")
    seen = Counter()
    keys = []
    for rec in prelim:
        k0 = (int(rec["_page"]), int(rec["panel"]), rec["wavelength_A_air_printed"])
        seen[k0] += 1
        keys.append(k0 + (seen[k0],))
    reg = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                reg[(int(row["pdf_page"]), int(row["panel"]), row["wavelength_parsed"], int(row["occurrence"]))] = row["line_id"]
    first = not reg
    nxt = 1 + max((int(v.split("-")[1]) for v in reg.values()), default=0)
    fresh = []
    for rec, k in zip(prelim, keys):
        if first:
            reg[k] = f"M145-{len(fresh) + 1:06d}"
            fresh.append(k)
        elif k not in reg:
            reg[k] = f"M145-{nxt:06d}"
            nxt += 1
            fresh.append(k)
        rec["line_id"] = reg[k]
    if fresh:
        with open(path, "a", encoding="utf-8", newline="") as fh:
            if first:
                fh.write("line_id\tpdf_page\tpanel\twavelength_parsed\toccurrence\n")
            for k in fresh:
                fh.write(f"{reg[k]}\t{k[0]}\t{k[1]}\t{k[2]}\t{k[3]}\n")
    return len(fresh)


# ---------------------------------------------------------------- rulings (human page-image decisions)
ROW_FLAGS = {"damaged_glyph", "printed_out_of_order"}
RULING_FIELDS = {"char_codes", "intensity", "ion_stage", "wavelength_A", "e_lower_cm1", "e_upper_cm1",
                 "e2_lower_cm1", "e2_upper_cm1", "ion_stage_2", "row_y_px300"}   # row_y: where the line prints
# e2_* / ion_stage_2: the second classification of a doubly classified line, printed on the next row as
# "<spectrum> <lower> - <upper>"; ion_stage_2 is set only when that spectrum differs from the first (Nb 3804.74: I, II)


def _ruling_targets(recs, ru):
    """The records a ruling names: page + printed wavelength; else its line_id on that page. The fallback is for a
    ruling keyed by a wavelength an EARLIER ruling corrected (the build applies wavelength corrections last, so the
    record still carries the old value when the later round's rows are matched: p112 9252.14 -> 5252.14)."""
    page, wl = ru["pdf_page"].strip(), ru["wavelength_A"].strip()
    cands = [r for r in recs if str(r["pdf_page"]) == page and r["wavelength_A_air_printed"] == wl]
    if not cands and ru.get("line_id", "").strip():
        cands = [r for r in recs if str(r["pdf_page"]) == page and r.get("line_id") == ru["line_id"].strip()]
    return cands


def apply_rulings(recs, idx, path, only_added=False):
    """Apply rulings.tsv (and every rulings_batch_N.tsv next to it) LAST, so the build stays rerunnable.

    Each row names a line (pdf_page + printed wavelength, line_id as a tie-break, the old value as
    a final guard) and ONE field to change to the value read off the page image. Rows with
    fields_changed '-' only record a decision. After the corrections everything is re-validated:
    a ruled line stays validated=yes only if it still passes the join (a), level check (b) and
    parse check (c); otherwise it is marked validated=ruled (the ruling is kept, the checks cannot
    confirm it, e.g. because Part II's own OCR carries the old misread).

    Batch files (rulings_batch_N.tsv, written by the image adjudicators) use the same schema plus three
    decisions: 'confirmed' (fields '-': the page prints exactly the current record), 'unreadable'
    (the page cannot be read: the row stays unvalidated, flagged image_unreadable) and 'not_a_line' (the
    record is OCR junk, not a printed row: build_all removes it to not_a_line_removed.tsv). In a batch file a
    human reading of the page stands in for check a/d: a confirmed or corrected row validates if it
    passes b and c (flag image_confirmed).
    """
    settled = []
    st = {"rows": 0, "decisions_only": 0, "contests_settled_tesseract": 0, "applied": 0, "unmatched": [],
          "ruled_still_validated": 0, "ruled_not_confirmed": 0, "image_confirmed": 0, "image_unreadable": 0,
          "batch_files": 0}
    paths = [(path, False)] if os.path.exists(path) else []
    base = os.path.dirname(path)
    for bp in sorted(glob.glob(os.path.join(base, "rulings_batch_*.tsv"))):
        paths.append((bp, True))
        st["batch_files"] += 1
    rules = []
    for p, batch in paths:
        with open(p, encoding="utf-8", newline="") as fh:
            for ru in csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
                ru["_batch"] = batch
                rules.append(ru)
    if not rules:
        return st
    rules.sort(key=lambda ru: ru["fields_changed"].strip() == "wavelength_A")   # wavelength last: it is the lookup key
    touched = []
    for ru in rules:
        st["rows"] += 1
        field = ru["fields_changed"].strip()
        # A ruling on a line ADDED from a page reading (M145-I...) waits for that line: it exists only after
        # apply_paddle_only_rulings, which runs this function again with only_added=True.
        if ru["line_id"].strip().startswith("M145-I") != only_added:
            if not only_added:
                st["deferred_to_added_lines"] = st.get("deferred_to_added_lines", 0) + 1
            continue
        if field == "flag":
            # annotate a row: new_value = damaged_glyph | printed_out_of_order (no value is changed)
            cands = _ruling_targets(recs, ru)
            if len(cands) > 1:
                cands = [r for r in cands if r.get("line_id") == ru["line_id"]] or cands
            if len(cands) != 1 or ru["new_value"] not in ROW_FLAGS:
                st["unmatched"].append(ru["line_id"])
                continue
            rec = cands[0]
            rec.setdefault("_extra_flags", [])
            if ru["new_value"] not in rec["_extra_flags"]:
                rec["_extra_flags"].append(ru["new_value"])
            if ru["new_value"] == "printed_out_of_order":
                rec["_printed_out_of_order"] = True     # the book itself prints this line out of order
            st["flags_added"] = st.get("flags_added", 0) + 1
            settled.append(rec)
            continue
        if field in ("", "-") and ru["decision"].strip() in ("confirmed", "unreadable", "not_a_line") or (
                field in ("", "-") and ru["_batch"] and ru["decision"].strip() in ("tesseract", "paddle")):
            cands = _ruling_targets(recs, ru)
            if len(cands) > 1:
                cands = [r for r in cands if r.get("line_id") == ru["line_id"]] or cands
            if len(cands) != 1:
                st["unmatched"].append(ru["line_id"])
                continue
            if ru["decision"].strip() == "unreadable":
                cands[0]["_image_unreadable"] = True
                st["image_unreadable"] += 1
            elif ru["decision"].strip() == "not_a_line":
                # OCR junk read as a row (a header, furniture, a stray level fragment): build_all removes it
                cands[0]["_not_a_line"] = ru.get("evidence_note", "")
                st["not_a_line"] = st.get("not_a_line", 0) + 1
            else:
                cands[0]["_image_ok"] = True
                cands[0]["_contested"] = False
                cands[0].pop("_image_unreadable", None)
                st["image_confirmed"] += 1
            cands[0]["ruling"] = (cands[0].get("ruling", "") + f"; {ru['decision']} (page image)").lstrip("; ")
            settled.append(cands[0])
            continue
        if field in ("", "-"):
            st["decisions_only"] += 1
            if ru["decision"].strip() == "tesseract":      # the page supports tesseract's read: settle a contest
                cands = [r for r in recs if str(r["pdf_page"]) == ru["pdf_page"].strip()
                         and r["wavelength_A_air_printed"] == ru["wavelength_A"].strip() and r.get("_contested")]
                if len(cands) > 1:
                    cands = [r for r in cands if r.get("line_id") == ru["line_id"]] or cands
                if len(cands) == 1:
                    cands[0]["_contested"] = False
                    cands[0]["ruling"] = (cands[0].get("ruling", "") + "; contest settled: tesseract (page image)").lstrip("; ")
                    settled.append(cands[0])
                    st["contests_settled_tesseract"] += 1
            continue
        if field not in RULING_FIELDS:
            raise ValueError(f"rulings.tsv: unknown field {field!r} for {ru['line_id']}")
        cands = _ruling_targets(recs, ru)
        if len(cands) > 1:
            cands = [r for r in cands if r.get("line_id") == ru["line_id"]] or cands
        if len(cands) > 1:
            cands = [r for r in cands if _get_field(r, field) == ru["old_value"]] or cands
        if len(cands) == 1 and _get_field(cands[0], field) == ru["new_value"] != ru["old_value"]:
            # the record already holds the page's value (e.g. the paddle read was adopted for this row)
            cands[0]["_contested"] = False
            if ru["_batch"]:
                cands[0]["_image_ok"] = True
            settled.append(cands[0])
            st["already_applied"] = st.get("already_applied", 0) + 1
            continue
        if len(cands) != 1 or _get_field(cands[0], field) != ru["old_value"]:
            st["unmatched"].append(ru["line_id"])
            continue
        rec = cands[0]
        _set_field(rec, field, ru["new_value"])
        rec["_contested"] = False                      # a human reading of the page supersedes the contest
        if ru["_batch"] and ru["decision"].strip() in ("paddle", "neither", "tesseract"):
            rec["_image_ok"] = True                    # adjudicated corrections stand in for a/d (see docstring)
            rec.pop("_image_unreadable", None)         # a later round read it (p372 3882.25 -> 3882.36)
        if rec.get("_prec") is not None:
            rec["_d"] = _agree(rec, rec["_prec"])      # does paddle now agree with the corrected read?
        note = f"{field}: {ru['old_value'] or '(blank)'} -> {ru['new_value'] or '(blank)'} ({ru['decision']}; page image)"
        rec["ruling"] = (rec.get("ruling", "") + "; " + note).lstrip("; ")
        rec["_ruled"] = True
        if not any(rec is t for t in touched):
            touched.append(rec)
        st["applied"] += 1
    if touched or settled:
        finalize(recs, idx, weighted=True)
        for rec in touched:
            if rec["validated"] == "yes":
                st["ruled_still_validated"] += 1
            else:
                rec["validated"] = "ruled"
                st["ruled_not_confirmed"] += 1
    return st


def _get_field(rec, field):
    return {"char_codes": lambda: rec["char_codes"], "intensity": lambda: rec["intensity_printed"],
            "ion_stage": lambda: rec["ion_stage"], "wavelength_A": lambda: rec["wavelength_A_air_printed"],
            "e_lower_cm1": lambda: str(rec["e_lower_cm1"]), "e_upper_cm1": lambda: str(rec["e_upper_cm1"]),
            "e2_lower_cm1": lambda: str(rec["e2_lower_cm1"]), "e2_upper_cm1": lambda: str(rec["e2_upper_cm1"]),
            "ion_stage_2": lambda: rec.get("ion_stage_2", ""), "row_y_px300": lambda: str(rec.get("row_y_px300", ""))}[field]()


def _set_field(rec, field, value):
    base = rec["_base_reasons"]
    if field == "ion_stage_2":
        rec["ion_stage_2"] = value
        return
    if field == "row_y_px300":     # a position, not a printed value: no check depends on it
        rec["row_y_px300"] = int(value)
        return
    if field == "char_codes":
        rec["char_codes"] = value
        base[:] = [x for x in base if x != "bad_char_code"]
        if not all(c in CHAR_OK for c in value):
            base.append("bad_char_code")
    elif field == "intensity":
        # a blank cell is legal (a 'd' double prints its intensity once); _accept_page_blanks takes it
        rec["_int"], rec["intensity_printed"] = (int(value) if value != "" else None), value
        base[:] = [x for x in base if x not in ("no_intensity", "intensity_range")]
    elif field == "ion_stage":
        rec["_spec"], rec["ion_stage"], rec["spectrum_printed"] = (value or None), value, value
        base[:] = [x for x in base if x != "bad_spectrum"]
    elif field == "wavelength_A":
        rec["wavelength_A_air_printed"], rec["_wl"] = value, float(value)
        rec["_wl_corrected"] = True
    else:
        rec[field] = int(value) if value != "" else ""
        lo, hi = rec["e_lower_cm1"], rec["e_upper_cm1"]
        base[:] = [x for x in base if x != "levels_not_ordered"]
        if lo != "" and hi != "" and not hi > lo:
            base.append("levels_not_ordered")


def finalize(prelim, idx, weighted=False):
    """Neighbour-dependent evidence + all three checks for every row (idempotent)."""
    for rec in prelim:
        rec["_reasons"] = list(rec.setdefault("_base_reasons", list(rec["_reasons"])))
        if rec.get("_image_ok"):
            # a human read the whole row on the page: leftovers of the garbled OCR text are not defects any more
            rec["_reasons"] = [x for x in rec["_reasons"] if x != "rest_unparsed"]
        rec.pop("_second_component_ok", None)
    mark_second_components(prelim)
    by_el = defaultdict(list)
    for i, rec in enumerate(prelim):
        by_el[(rec["element"], rec["_symbol"])].append(i)
    for idxs in by_el.values():
        idxs = [i for i in idxs if not prelim[i].get("_printed_out_of_order")]   # printed out of order by the book itself
        if weighted:
            mem = lnds_weighted([prelim[i]["_wl"] for i in idxs], [row_weight(prelim[i]) for i in idxs])
        else:
            mem = lnds_members([prelim[i]["_wl"] for i in idxs])
        for k, i in enumerate(idxs):
            if k not in mem:
                prelim[i]["_reasons"].append("wl_out_of_order")
    for rec in prelim:
        _finish(rec, idx, legend=weighted)
    for i, rec in enumerate(prelim):
        shared = rec["_int"] is None and (rec.get("_second_component_ok") or rec.get("_blank_int_ok"))
        rec["intensity_note"] = "intensity_shared_with_previous" if shared else ""
        if shared and i > 0 and prelim[i - 1]["element"] == rec["element"]:
            rec["prev_row_has_d"] = "yes" if "d" in prelim[i - 1]["char_codes"] else "no"
        else:
            rec["prev_row_has_d"] = ""


def settle_blanks(recs, idx):
    """Rules 1-2: accept a blank spectrum / a blank intensity only when INDEPENDENT reads all show the blank.

    * blank ion stage -> ion_stage 'unclassified': tesseract and paddle both read the spectrum blank, neither
      shows levels, they agree on intensity and wavelength, the tesseract row is otherwise clean, and every Part II
      twin (where one exists) has a blank spectrum too. A dropped glyph cannot satisfy that.
    * blank intensity -> 'intensity_shared_with_previous' (the book prints a double line's intensity once, before
      its first wavelength): tesseract, paddle AND a Part II twin all read the intensity blank. The number is
      never invented; a column records whether the row above carries the 'd' code.
    """
    st = {"blank_spectrum_accepted": 0, "blank_intensity_accepted": 0}
    for rec in recs:
        prec = rec.get("_prec")
        if prec is None or rec.get("ocr_pass") == "paddle" or not rec["_symbol"]:
            continue
        same_line = (abs(rec["_wl"] - prec["_wl"]) <= 0.0101 and rec["_int"] == prec["_int"] and
                     (rec["e_lower_cm1"], rec["e_upper_cm1"]) == (prec["e_lower_cm1"], prec["e_upper_cm1"]))
        if (rec["_spec"] is None and rec["spectrum_printed"] == "" and prec["spectrum_printed"] == ""
                and prec["_spec"] is None and same_line and rec["e_lower_cm1"] == "" and rec["e2_lower_cm1"] == ""
                and "rest_unparsed" not in rec["_base_reasons"]):
            twins = part2_twins(idx, rec["_symbol"], rec["_wl"], rec["_int"])
            if all(t == UNCLASSIFIED for t in twins):
                rec["_spec"] = prec["_spec"] = UNCLASSIFIED
                rec["_d"] = _agree(rec, prec)           # blank == blank now counts as agreement
                rec["ion_stage"] = UNCLASSIFIED
                rec["_blank_spec"] = True
                rec["_base_reasons"][:] = [x for x in rec["_base_reasons"] if x != "bad_spectrum"]
                st["blank_spectrum_accepted"] += 1
        if (rec["_int"] is None and rec["_spec"] is not None and prec["_int"] is None and prec["_spec"] == rec["_spec"]
                and same_line and UNCLASSIFIED is not None):
            twins = part2_twins(idx, rec["_symbol"], rec["_wl"], None)
            if rec["_spec"] in twins:
                rec["_blank_int_ok"] = True
                rec["_base_reasons"][:] = [x for x in rec["_base_reasons"] if x != "no_intensity"]
                st["blank_intensity_accepted"] += 1
    return st


def _page_stats(recs):
    d = defaultdict(lambda: [0, 0])
    for r in recs:
        d[r["pdf_page"]][0] += 1
        d[r["pdf_page"]][1] += r["validated"] == "yes"
    return dict(d)


# ---------------------------------------------------------------- PaddleOCR-VL third read
PADDLE_TAG = re.compile(r"(<[a-z]+cel>|<nl>)")
PADDLE_NAME = re.compile(r"^(\d{4})_p(\d)_h(\d)\.txt$")


_DASHLESS = re.compile(r"(\b(?:I{1,3}|[A-Z][a-z]?O)) (\d{1,6}) (\d{1,6})$")
RESTART_DROP_A = 1.0     # a wavelength falling back by more than this inside one piece = the model started a loop


def paddle_rows(text: str, capped: bool = False):
    """PaddleOCR-VL 'Table Recognition' markup -> row strings shaped like a tesseract row.

    <nl> ends a row; <fcel> starts a filled cell, <ecel>/<lcel>/<ucel>/<xcel> are empty or
    merged cells (dropped). Header/furniture rows have no 'dddd.dd' wavelength and are
    skipped. A spectrum such as 'Be O' is closed up to 'BeO'; a level pair printed without
    its dash ('21154 39160') gets the dash back; repeated identical rows (a loop) collapse.
    A piece that hit the token cap (`capped`) may end mid-row and mid-loop: everything from
    the first wavelength restart on is dropped, and so is its last row (the other, overlapping
    half of the panel supplies that row if it is real).
    """
    rows, seen = [], set()
    for chunk in text.split("<nl>"):
        parts = PADDLE_TAG.split(chunk)
        cells, tag = [], None
        for part in parts:
            if PADDLE_TAG.fullmatch(part):
                tag = part
            elif tag == "<fcel>" and part.strip():
                cells.append(part.strip())
        row = " ".join(cells)
        row = re.sub(r"\b([A-Z][a-z]?) (O)\b", r"\1\2", row)
        row = row.replace("\u2014", "-").replace("\u2013", "-")
        row = _DASHLESS.sub(r"\1 \2 - \3", row)
        row = re.sub(r"(\d+ - \d+) \1$", r"\1", row)          # level pair emitted twice
        if re.search(r"(?<![\d.])\d{4}\.\d\d\b", row) and len(row) < 80 and row not in seen:
            seen.add(row)
            rows.append(row)
    wl_count = Counter(re.search(r"(?<![\d.])(\d{4}\.\d\d)\b", r).group(1) for r in rows)
    rows = [r for r in rows if wl_count[re.search(r"(?<![\d.])(\d{4}\.\d\d)\b", r).group(1)] < 3]  # copied wavelength column
    if capped or len(rows) > 100:
        kept, top = [], 0.0
        for row in rows:
            wl = float(re.search(r"(?<![\d.])(\d{4}\.\d\d)\b", row).group(1))
            if wl < top - RESTART_DROP_A:
                break
            top = max(top, wl)
            kept.append(row)
        rows = kept
    if capped and rows:
        rows = rows[:-1]
    return rows


def _agree(a, b) -> bool:
    """Check d: two independent reads agree on intensity, wavelength (+-0.01 A), ion stage and both levels.
    Character codes are left out on purpose (paddle invents and drops them)."""
    return (a["_spec"] is not None and a["_spec"] == b["_spec"] and a["_int"] == b["_int"]
            and abs(a["_wl"] - b["_wl"]) <= 0.0101
            and (a["e_lower_cm1"], a["e_upper_cm1"]) == (b["e_lower_cm1"], b["e_upper_cm1"]))


def _levels_ok(rec) -> bool:
    lo, hi = rec["e_lower_cm1"], rec["e_upper_cm1"]
    return True if (lo == "" or hi == "") else (hi > lo and level_ok(rec["_wl"], lo, hi))


def _fields(rec):
    return (rec["_int"], round(rec["_wl"], 2), rec["_spec"], rec["e_lower_cm1"], rec["e_upper_cm1"], rec["char_codes"])


def _similar(old, prec):
    """Same intensity and the same spectrum or a shared energy level."""
    if old["_int"] != prec["_int"]:
        return False
    return (old["_spec"] == prec["_spec"] or old["e_lower_cm1"] == prec["e_lower_cm1"] != ""
            or old["e_upper_cm1"] == prec["e_upper_cm1"] != "")


def align_panel(olds, pads):
    """Pair tesseract rows (reading order) with paddle rows (wavelength order) of one panel.

    1. anchors: wavelength within 0.02 A, or an identical level pair when the wavelength was misread;
       anchors that break the shared order are dropped;
    2. between consecutive anchors the unmatched rows of the two reads occupy the same gap, so they are
       paired in order when the counts agree, else greedily by similarity (intensity + ion/level).
    Returns {id(paddle rec): tesseract rec}.
    """
    pair = {}
    taken = set()
    for j, (_, prec, _) in enumerate(pads):          # phase 0: reads that agree outright (two engines, same line)
        for i, o in enumerate(olds):
            if i not in taken and _agree(o, prec):
                pair[j] = i
                taken.add(i)
                break
    for j, (_, prec, _) in enumerate(pads):          # phase 1: wavelength anchors only
        if j in pair:
            continue
        best = None
        for i, o in enumerate(olds):
            if i in taken:
                continue
            d = abs(o["_wl"] - prec["_wl"])
            if d <= 0.0201 and (best is None or d < best[0]):
                best = (d, i)
        if best is not None:
            pair[j] = best[1]
            taken.add(best[1])
    for j, (_, prec, _) in enumerate(pads):          # phase 2: identical level pair (wavelength misread)
        if j in pair or prec["e_lower_cm1"] == "" or not _levels_ok(prec):
            continue   # paddle's level column drifts by whole rows in some pieces: trust it only if it fits ITS wavelength
        same = [i for i, o in enumerate(olds) if i not in taken and o["_symbol"] == prec["_symbol"] and
                o["_int"] == prec["_int"] and
                (o["e_lower_cm1"], o["e_upper_cm1"]) == (prec["e_lower_cm1"], prec["e_upper_cm1"])]
        if len(same) == 1:
            pair[j] = same[0]
            taken.add(same[0])
    # keep a monotone chain of anchors
    chain, last = {}, -1
    for j in sorted(pair):
        if pair[j] > last:
            chain[j] = pair[j]
            last = pair[j]
    anchors = sorted(chain.items())
    bounds = [(-1, -1)] + anchors + [(len(pads), len(olds))]
    result = dict(chain)
    for (j0, i0), (j1, i1) in zip(bounds, bounds[1:]):
        pj = list(range(j0 + 1, j1))
        oi = [i for i in range(i0 + 1, i1)]
        if not pj or not oi:
            continue
        if len(pj) == len(oi):
            result.update(dict(zip(pj, oi)))
            continue
        free = list(oi)
        for j in pj:
            hit = next((i for i in free if _similar(olds[i], pads[j][1])), None)
            if hit is not None:
                result[j] = hit
                free.remove(hit)
    return {id(pads[j][1]): olds[i] for j, i in result.items()}


def _tesseract_saw_char(old) -> bool:
    """Did either tesseract read of this row show a character-code letter?"""
    if old["char_codes"]:
        return True
    alt = parse_part1_row(clean_row_text(old.get("ocr_row_alt", ""))) if old.get("ocr_row_alt") else None
    return bool(alt and alt.get("ch") and norm_chars(alt["ch"])[0])


HEADER_CELL = re.compile(r"\s*(Character|Intensity)\b")


def merge_paddle(prelim, idx, paddle_dir):
    """Merge PaddleOCR-VL as a third, independent read of every table page.

    * check d: where a tesseract row and a paddle row are the same printed line and agree
      (intensity, wavelength, ion stage, both levels) the row gets d=pass, which can validate it
      without Part II (Part II was read by the same tesseract engine);
    * a row whose best read still fails is replaced by the paddle read if that passes a, b, c
      (reverted if it breaks the wavelength order);
    * a tesseract-VALIDATED row is never overwritten. If paddle disagrees on intensity,
      wavelength or ion stage and paddle's own read passes b and c the row is `contested`
      (needs_review with both reads); character-code-only differences keep tesseract's read;
    * paddle-only rows are kept if they pass, else routed to needs_review as 'paddle_only'.
    Pieces that hit the token cap are trimmed (see paddle_rows); pages without tesseract rows
    (front matter) are ignored.
    """
    capped = set()
    log = os.path.join(paddle_dir, "run_log.jsonl")
    if os.path.exists(log):
        with open(log) as fh:
            for line in fh:
                try:
                    j = json.loads(line)
                except ValueError:
                    continue
                if j.get("completion_tokens", 0) >= 5990:
                    capped.add((j["page"], j["panel"], j["half"]))
    have_pages = {r["_page"] for r in prelim}
    by_page = defaultdict(lambda: defaultdict(list))
    for name in sorted(os.listdir(paddle_dir)):
        m = PADDLE_NAME.match(name)
        if not m or int(m[1]) not in have_pages:
            continue
        key = (int(m[1]), int(m[2]), int(m[3]))
        with open(os.path.join(paddle_dir, name), encoding="utf-8", errors="replace") as fh:
            by_page[key[0]][key[1]].append(paddle_rows(fh.read(), capped=key in capped))
    out = {"pages": sorted(by_page), "capped_pieces": sorted(capped), "rows_parsed": 0,
           "rows_after_overlap_dedupe": 0, "matched": 0, "d_agree": 0, "d_disagree": 0,
           "matched_validated_agree": 0, "matched_validated_disagree": 0, "matched_not_validated": 0,
           "contested": 0, "validated_disagree_char_or_weak": 0, "adopted": 0, "paddle_char_dropped": 0,
           "paddle_char_restored": 0, "adopt_reverted_order": 0, "not_adopted_paddle_failed": 0,
           "paddle_only_total": 0, "paddle_alt_reads_dropped": 0, "paddle_only_dropped_no_intensity": 0, "paddle_only_kept_validated": 0,
           "paddle_only_to_review": 0, "disagreements": [], "adopted_rows": []}
    review, only, noint = [], [], []
    pairs_all = []
    page_index = defaultdict(list)
    for r in prelim:
        page_index[r["_page"]].append(r)
    for pg in out["pages"]:
        page_recs = page_index[pg]
        info = {"element": page_recs[0]["element"], "symbol": page_recs[0]["_symbol"], "page": pg}
        cands = []
        for panel, halves in by_page[pg].items():
            for rows in halves:
                for text in rows:
                    p = parse_part1_row(clean_row_text(text))
                    if p is None or "wl" not in p:
                        continue
                    out["rows_parsed"] += 1
                    p.update(info, panel=panel, y=0, raw=text)
                    rec = _resolve_row(p)   # no b-driven repair here: paddle's level column drifts by whole rows
                    cands.append((panel, rec, _local_score(rec, idx)))
        kept = []   # de-duplicate the h0/h1 overlap on panel + wavelength (+-0.01 A), keep the better read
        for panel, rec, sc in sorted(cands, key=lambda c: (c[0], c[1]["_wl"])):
            dup = next((k for k in kept if k[0] == panel and abs(k[1]["_wl"] - rec["_wl"]) <= 0.0101
                        and (k[1]["_spec"] == rec["_spec"] or k[1]["_spec"] is None or rec["_spec"] is None)
                        and (k[1]["_int"] == rec["_int"] or k[1]["_int"] is None or rec["_int"] is None)), None)
            if dup is None:
                kept.append((panel, rec, sc))
            elif (rec["_int"] is not None, rec["_spec"] is not None, sc) > (
                    dup[1]["_int"] is not None, dup[1]["_spec"] is not None, dup[2]):
                kept[kept.index(dup)] = (panel, rec, sc)   # a read with an intensity beats one that lost it
        out["rows_after_overlap_dedupe"] += len(kept)
        pairs = {}   # id(paddle rec) -> old rec
        for panel in sorted({k[0] for k in kept}):
            olds = [r for r in page_recs if r["panel"] == panel]
            pads = sorted((k for k in kept if k[0] == panel), key=lambda k: k[1]["_wl"])
            pairs.update(align_panel(olds, pads))
        for panel, prec, sc in kept:
            old = pairs.get(id(prec))
            if old is None and prec["_spec"] is not None and any(
                    abs(r["_wl"] - prec["_wl"]) <= 0.0101 and r["_spec"] == prec["_spec"] for r in page_recs):
                out["paddle_alt_reads_dropped"] += 1     # a second, worse paddle read of a line that is already paired
                continue
            if old is None:
                out["paddle_only_total"] += 1
                if prec["_int"] is None:     # junk cells ('Character', 'Intensity and') read as rows
                    out["paddle_only_dropped_no_intensity"] += 1
                    noint.append(prec)       # ...or a printed blank-intensity line tesseract also lost (see below)
                    continue
                prec["ocr_pass"], prec["ocr_row_alt"], prec["paddle_row"] = "paddle", "", prec["ocr_row"]
                only.append((prec, sc))
                continue
            out["matched"] += 1
            old["_prec"], old["paddle_row"] = prec, prec["ocr_row"]
            old["_d"] = _agree(old, prec)
            out["d_agree" if old["_d"] else "d_disagree"] += 1
            pairs_all.append((old, prec, sc, pg))
    finalize(prelim, idx)          # d is now known: rows with d=pass may validate without Part II
    adopted, contested = [], []
    for old, prec, sc, pg in pairs_all:
        if old["validated"] == "yes":
            if old["_d"]:
                out["matched_validated_agree"] += 1
                continue
            out["matched_validated_disagree"] += 1
            # a blank tesseract intensity is the 2nd component of a 'd' double: paddle's number there is the
            # neighbouring row's intensity (column shift), not a competing read, so it is not contested
            core = ((old["_int"] is not None and old["_int"] != prec["_int"])
                    or abs(old["_wl"] - prec["_wl"]) > 0.0101 or old["_spec"] != prec["_spec"])
            if core and _levels_ok(prec) and not prec["_reasons"] and prec["_int"] is not None:
                old["_contested"] = True
                contested.append(old)
                out["contested"] += 1
            else:
                out["validated_disagree_char_or_weak"] += 1
            out["disagreements"].append({"pdf_page": pg, "symbol": old["symbol"], "tesseract": old["ocr_row"],
                                         "paddle": prec["ocr_row"], "paddle_passes_local": bool(sc[0]),
                                         "contested": old.get("_contested", False),
                                         "row_y_px300": old["row_y_px300"], "panel": old["panel"]})
            continue
        out["matched_not_validated"] += 1
        if old["_d"] or not sc[0]:
            out["not_adopted_paddle_failed"] += not sc[0]
            continue
        if prec["char_codes"] and not _tesseract_saw_char(old):
            # paddle sometimes invents a character letter (Eu p101: 'h' on rows printed without one);
            # a letter neither tesseract read shows is dropped, the numbers are kept
            prec["char_codes"] = ""
            prec["_reasons"] = [x for x in prec["_reasons"] if x != "bad_char_code"]
            out["paddle_char_dropped"] += 1
        if not prec["char_codes"] and old["char_codes"]:
            prec["char_codes"] = old["char_codes"]   # paddle drops letters too: keep the one tesseract saw
            out["paddle_char_restored"] += 1
        prec["ocr_pass"], prec["ocr_row_alt"], prec["paddle_row"] = "paddle", old["ocr_row"], prec["ocr_row"]
        prec["row_y_px300"], prec["panel"] = old["row_y_px300"], old["panel"]
        prec["_d"] = False
        adopted.append((old, prec))
    only_new = []
    for prec, sc in only:
        if sc[0]:
            only_new.append(prec)
        else:
            _finish(prec, idx)
            prec["reasons"] += ",paddle_only"
            review.append(prec)
            out["paddle_only_to_review"] += 1
    # apply: replacements in place, paddle-only rows inserted by (page, panel, wavelength)
    pos = {id(r): i for i, r in enumerate(prelim)}
    new = list(prelim)
    for old, prec in adopted:
        new[pos[id(old)]] = prec
    if only_new:
        buckets = defaultdict(list)
        for r in new:
            buckets[r["_page"]].append(r)
        for prec in only_new:
            bucket = buckets[prec["_page"]]
            key = prec["panel"]
            at = -1
            for i, r in enumerate(bucket):
                if r["panel"] < key or (r["panel"] == key and r["_wl"] <= prec["_wl"]):
                    at = i
            bucket.insert(at + 1, prec)
        new = [r for pg in sorted(buckets) for r in buckets[pg]]
    finalize(new, idx)
    # in context some adopted rows may break the wavelength order: revert those; drop failing paddle-only rows
    bad_old = {id(prec): old for old, prec in adopted if prec["validated"] != "yes"}
    bad_only = [p for p in only_new if p["validated"] != "yes"]
    if bad_old or bad_only:
        drop = {id(p) for p in bad_only}
        new = [bad_old.get(id(r), r) for r in new if id(r) not in drop]
        finalize(new, idx)
        for p in bad_only:
            p["reasons"] += ",paddle_only"
            review.append(p)
        out["paddle_only_to_review"] += len(bad_only)
    out["adopt_reverted_order"] = len(bad_old)
    out["adopted"] = len(adopted) - len(bad_old)
    out["paddle_only_kept_validated"] = len(only_new) - len(bad_only)
    # A blank intensity is legal (the 2nd component of a 'd' double prints none), so a paddle row with a wavelength
    # and no intensity may be a printed line that tesseract failed to parse: 2026-10-07, p31 4722.55 I was in no
    # list at all. Those no record covers (same page and element, +-0.01 A) go to review for the page image.
    have = defaultdict(list)
    for r in new:
        have[(r["_page"], r["_symbol"])].append(r["_wl"])
    seen = set()
    for p in noint:
        if HEADER_CELL.match(p.get("ocr_row") or ""):
            continue    # header text in the intensity cell: paddle's degenerate loop (p352 read 151 such rows, past the page)
        k = (p["_page"], p["_symbol"], round(p["_wl"], 2))
        if k in seen or any(abs(w - p["_wl"]) <= 0.0101 for w in have.get((p["_page"], p["_symbol"]), ())):
            continue
        seen.add(k)
        p["ocr_pass"], p["ocr_row_alt"], p["paddle_row"] = "paddle", "", p["ocr_row"]
        _finish(p, idx)
        p["reasons"] += ",paddle_only,paddle_no_intensity"
        review.append(p)
    out["paddle_only_no_intensity_to_review"] = len(seen)
    out["adopted_rows"] = [(prec["pdf_page"], prec["row_y_px300"], prec["panel"]) for _, prec in adopted
                           if id(prec) not in bad_old]
    out["capped_pieces"] = [list(c) for c in out["capped_pieces"]]
    return new, out, review


def _accept_page_blanks(rec):
    """An image-confirmed row has had every printed field read off the page by the adjudicator, so a field that is
    still blank after the corrections is blank on the page: no spectrum -> 'unclassified', no intensity ->
    intensity shared with the previous line. (14 such rows were re-checked on the images: 14/14 print the blank.)"""
    # text in the spectrum cell that is no spectrum at all is a speck the adjudicator saw on a blank cell
    # (p305 3762.74 'A'); with a real stage recorded (set by a ruling), the raw text was a misread of that stage
    junk = rec["spectrum_printed"] != "" and norm_spectrum(rec["spectrum_printed"]) is None
    if rec["_spec"] is not None and junk:
        rec["spectrum_printed"] = rec["ion_stage"]
    if rec["_spec"] is None and (rec["spectrum_printed"] == "" or junk) and not rec.get("_blank_spec"):
        rec["spectrum_printed"] = ""
        rec["_spec"], rec["ion_stage"], rec["_blank_spec"] = UNCLASSIFIED, UNCLASSIFIED, True
        rec["_base_reasons"][:] = [x for x in rec["_base_reasons"] if x != "bad_spectrum"]
    if rec["_int"] is None:
        rec["_blank_int_ok"] = True
        rec["_base_reasons"][:] = [x for x in rec["_base_reasons"] if x != "no_intensity"]


def reposition_corrected(recs):
    """A row whose wavelength was corrected by a ruling keeps the table position of its garbled read, and a
    paddle-only row has no OCR position at all (it was slotted in beside garbled neighbours): put both where their
    wavelength belongs among the other rows of the same page, panel and element."""
    def movable(r):
        return (r.get("_wl_corrected") or r.get("_image_added")
                or (r.get("ocr_pass") == "paddle" and not r.get("ocr_row_alt"))) \
            and not r.get("_printed_out_of_order")

    groups = defaultdict(list)
    for i, r in enumerate(recs):
        groups[(r["_page"], r["panel"], r["element"])].append(i)
    out = list(recs)
    moved = 0
    for idxs in groups.values():
        rows = [recs[i] for i in idxs]
        mv = [r for r in rows if movable(r)]
        if not mv:
            continue
        others = [r for r in rows if not movable(r)]
        for r in sorted(mv, key=lambda r: r["_wl"]):
            pos = sum(1 for o in others if o["_wl"] <= r["_wl"])
            others.insert(pos, r)
        if others != rows:
            moved += sum(1 for a, b in zip(others, rows) if a is not b)
        for i, r in zip(idxs, others):
            out[i] = r
    return out, moved


def _compatible(a, b) -> bool:
    """Same printed line: wavelength within 0.01 A, intensity / spectrum / levels equal where both are present."""
    if a["_symbol"] != b["_symbol"] or a["_page"] != b["_page"] or abs(a["_wl"] - b["_wl"]) > 0.0101:
        return False
    if a["_int"] is not None and b["_int"] is not None and a["_int"] != b["_int"]:
        return False
    sa, sb = a["_spec"], b["_spec"]
    if sa and sb and sa != sb and UNCLASSIFIED not in (sa, sb):
        return False
    la, lb = (a["e_lower_cm1"], a["e_upper_cm1"]), (b["e_lower_cm1"], b["e_upper_cm1"])
    if la[0] != "" and lb[0] != "" and la != lb:
        return False
    return True


def _keep_score(r):
    paddle_only = r.get("ocr_pass") == "paddle" and not r.get("ocr_row_alt")
    return (bool(r.get("_image_ok")), r.get("validated") == "yes", not paddle_only)   # new lines: not finalized yet


PO_COLS = ["item", "pdf_page", "panel", "paddle_wavelength_A", "outcome", "line_id", "row_y_px300", "intensity",
           "char_codes", "wavelength_A", "spectrum", "e_lower_cm1", "e_upper_cm1", "e2_lower_cm1", "e2_upper_cm1",
           "evidence_note"]


def apply_paddle_only_rulings(recs, review, unparsed, root):
    """paddle_only_rulings_N.tsv: an image adjudicator's outcome for each row only PaddleOCR reported (and each
    unparsed fragment carrying a wavelength), none of which is in the dataset (tail round, 2026-10-07).

    * new_line: the page prints a row no dataset line represents. It is built from the fields the adjudicator read
      off the page (the same parser rules as an OCR row), flagged image_added, given an id in its own series
      (M145-Innnnn, so no existing line_id moves) and inserted at its page/panel position by wavelength; checks
      b and c still apply, the image reading stands in for a/d.
    * existing_line (the read is a second, worse read of a line already recorded), part_of_line (a fragment of
      a recorded line's print, e.g. its second classification, entered on that line by rulings_batch rows),
      not_printed (no printed row corresponds) and not_a_line (page furniture): the review row is closed and
      listed in paddle_only_resolved.tsv.
    * unreadable: the review row stays.
    Rows are matched by page, panel and paddle's wavelength; a fragment by its row position (optional column
    fragment_y) or else by the wavelength in its raw text."""
    st = Counter()
    rules = []
    for path in sorted(glob.glob(os.path.join(root, "paddle_only_rulings_*.tsv"))):
        with open(path, encoding="utf-8", newline="") as fh:
            rules += list(csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rules:
        return dict(st), review, unparsed, []
    known_ids = {r["line_id"] for r in recs}
    closed_review, closed_frag, resolved, added = set(), set(), [], []
    for ru in rules:
        st["rows"] += 1
        item, outcome = ru["item"].strip(), ru["outcome"].strip()
        page, panel, pwl = int(ru["pdf_page"]), int(ru["panel"]), ru["paddle_wavelength_A"].strip()
        if item == "fragment" and (ru.get("fragment_y") or "").strip():
            # phase 2: fragments are keyed by their position (a level-pair row carries no wavelength)
            fy = int(float(ru["fragment_y"]))
            cands = [u for u in unparsed if int(u["page"]) == page and int(u["panel"]) == panel
                     and int(u["y"]) == fy and id(u) not in closed_frag]
        elif item == "fragment":
            cands = [u for u in unparsed if int(u["page"]) == page and int(u["panel"]) == panel
                     and pwl and pwl in u["raw"] and id(u) not in closed_frag]
        else:
            cands = [r for r in review if int(r["pdf_page"]) == page and int(r["panel"]) == panel
                     and r["wavelength_A_air_printed"] == pwl and id(r) not in closed_review]
        if not cands and outcome == "new_line":
            # an adjudicator found a printed row beside a worklist row that no OCR list carried (p31 4722.55 I):
            # its element is that of the dataset lines around it on the same page and panel
            near = sorted((r for r in recs if r["_page"] == page and r["panel"] == panel),
                          key=lambda r: abs(r["_wl"] - float(ru["wavelength_A"])))
            if near:
                cands = [{"element": near[0]["element"], "_symbol": near[0]["_symbol"], "paddle_row": ""}]
                st["new_line_off_list"] += 1
        if not cands:
            st["unmatched"] += 1
            continue
        src = cands[0]
        st[outcome] += 1
        if outcome == "unreadable":
            continue
        lid = ru["line_id"].strip()
        if outcome == "existing_line" and lid not in known_ids and not lid.startswith("M145-I"):
            st["existing_line_id_unknown"] += 1      # (M145-I ids are assigned below, after this loop)
        if outcome in ("existing_line", "part_of_line") and (ru.get("row_y_px300") or "").strip():
            # paddle-adopted rows carry no position (y 0); the adjudicator located the printed row
            tgt = next((r for r in recs if r.get("line_id") == ru["line_id"].strip()), None)   # new lines: no id yet
            if tgt is not None and str(tgt.get("row_y_px300") or "0") in ("0", ""):
                tgt["row_y_px300"] = int(float(ru["row_y_px300"]))
                st["row_y_filled"] += 1
        if outcome == "new_line":
            sym = src.get("_symbol") if item != "fragment" else src.get("symbol")
            rec = _resolve_row({"int": ru["intensity"].strip() or None, "ch": ru["char_codes"].strip() or None,
                                "wl": ru["wavelength_A"].strip(), "rest_ok": True,
                                "spec_raw": ru["spectrum"].strip() or None, "lo": ru["e_lower_cm1"].strip() or None,
                                "hi": ru["e_upper_cm1"].strip() or None, "element": src["element"], "symbol": sym or None,
                                "page": page, "panel": panel, "y": int(ru["row_y_px300"] or 0), "raw": ""})
            for f in ("e2_lower_cm1", "e2_upper_cm1"):
                rec[f] = int(ru[f]) if ru[f].strip() else ""
            rec["_base_reasons"] = list(rec["_reasons"])   # built after finalize: _accept_page_blanks edits these
            rec.update({"ocr_pass": "image", "ocr_row_alt": "", "ocr_repair": "", "_image_ok": True,
                        "_image_added": True, "_extra_flags": ["image_added"],
                        "paddle_row": src.get("paddle_row") or src.get("raw", ""),
                        "ruling": f"new line read off the page image ({ru['evidence_note'].strip()})"})
            at = None
            for i, r in enumerate(recs):
                if r["_page"] == page and (r["panel"] < panel or (r["panel"] == panel and r["_wl"] <= rec["_wl"])):
                    at = i + 1
                elif at is None and r["_page"] > page:
                    at = i
                    break
            recs.insert(len(recs) if at is None else at, rec)
            added.append(rec)
        (closed_frag if item == "fragment" else closed_review).add(id(src))
        resolved.append({c: ru.get(c, "") for c in PO_COLS})
    # ids are PERMANENT: added_line_ids.tsv maps (page, panel, printed wavelength) -> id, append-only, so a
    # later round's additions never renumber an id already published (numbering by position did, 2026-10-07)
    reg_path = os.path.join(root, "added_line_ids.tsv")
    reg = {}
    if os.path.exists(reg_path):
        with open(reg_path, encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                reg[(int(row["pdf_page"]), int(row["panel"]), row["wavelength_A"])] = row["line_id"]
    nxt = 1 + max((int(v.rsplit("I", 1)[1]) for v in reg.values()), default=0)
    fresh = []
    for rec in sorted(added, key=lambda r: (r["_page"], r["panel"], r["_wl"])):
        k = (rec["_page"], rec["panel"], rec["wavelength_A_air_printed"])
        if k not in reg:
            reg[k] = f"M145-I{nxt:05d}"
            nxt += 1
            fresh.append(k)
        rec["line_id"] = reg[k]
    if fresh:
        new_file = not os.path.exists(reg_path)
        with open(reg_path, "a", encoding="utf-8", newline="") as fh:
            if new_file:
                fh.write("line_id\tpdf_page\tpanel\twavelength_A\n")
            for k in fresh:
                fh.write(f"{reg[k]}\t{k[0]}\t{k[1]}\t{k[2]}\n")
    st["lines_added"], st["ids_new"] = len(added), len(fresh)
    return (dict(st), [r for r in review if id(r) not in closed_review],
            [u for u in unparsed if id(u) not in closed_frag], resolved)


def dedupe_lines(recs, idx):
    """One record per printed line. Merging paddle-only rows into a tesseract row that pairing missed, and
    image corrections of a garbled row, can leave two records for one line (same page, element, wavelength,
    compatible fields). The better-supported one is kept (image-confirmed, then validated, then not paddle-only);
    the other is removed and listed in duplicates_removed.tsv. Two rows that both validate independently with
    different levels or intensities are different transitions and are never merged."""
    removed = []
    by_key = defaultdict(list)
    for i, r in enumerate(recs):
        by_key[(r["_page"], r["_symbol"])].append(i)
    drop = set()
    for idxs in by_key.values():
        idxs.sort(key=lambda i: recs[i]["_wl"])
        for a_pos, i in enumerate(idxs):
            if i in drop:
                continue
            for j in idxs[a_pos + 1:]:
                if recs[j]["_wl"] - recs[i]["_wl"] > 0.0101:
                    break
                if j in drop or not _compatible(recs[i], recs[j]):
                    continue
                a, b = recs[i], recs[j]
                if a.get("validated") == "yes" and b.get("validated") == "yes" and not (a.get("_image_ok") or b.get("_image_ok")) \
                        and not (a.get("ocr_pass") == "paddle" or b.get("ocr_pass") == "paddle"):
                    continue          # two independently validated tesseract rows: leave alone
                keep, gone = (i, j) if _keep_score(a) >= _keep_score(b) else (j, i)
                drop.add(gone)
                removed.append({"kept_line_id": recs[keep]["line_id"], "dropped_line_id": recs[gone]["line_id"],
                                "pdf_page": recs[keep]["pdf_page"], "wavelength_A": recs[keep]["wavelength_A_air_printed"],
                                "kept_validated": recs[keep].get("validated", ""), "dropped_validated": recs[gone].get("validated", ""),
                                "dropped_ocr_row": recs[gone].get("ocr_row", ""), "kept_ocr_row": recs[keep].get("ocr_row", "")})
                if gone == i:
                    break
    new = [r for k, r in enumerate(recs) if k not in drop]
    return new, removed



# ---------------------------------------------------------------- worklists for the image adjudicators
WORK_COLS = ["line_id", "pdf_page", "panel", "row_y_px300", "printed_wavelength_A", "tesseract_read", "paddle_read",
             "part2_read", "fields_uncertain", "element", "current_record", "reasons"]


def _fields_of(p):
    if not p or "wl" not in p:
        return None
    return {"intensity": p["int"] or "", "wavelength": p["wl"], "ion_stage": norm_spectrum(p["spec_raw"]) or (p["spec_raw"] or ""),
            "levels": f"{p['lo']}-{p['hi']}" if p["lo"] else ""}


def _read_text(rec):
    """(tesseract read, paddle read) text of a record."""
    if rec.get("ocr_pass") == "paddle":
        return rec.get("ocr_row_alt", ""), rec.get("ocr_row", "")
    return rec.get("ocr_row", ""), rec.get("paddle_row", "")


def uncertain_fields(rec, p2_by_el):
    """Fields on which the independent reads do not all agree, or that only one read covers."""
    t_txt, p_txt = _read_text(rec)
    reads = {"tesseract": _fields_of(parse_part1_row(clean_row_text(t_txt))) if t_txt else None,
             "paddle": _fields_of(parse_part1_row(clean_row_text(p_txt))) if p_txt else None}
    twins = [r for r in p2_by_el.get(rec["_symbol"], []) if abs(float(r["wl"]) - rec["_wl"]) <= 0.0201]
    out = []
    for f in ("intensity", "wavelength", "ion_stage", "levels"):
        vals = []
        for src, d in reads.items():
            if d is not None:
                vals.append(d[f] if f != "wavelength" else f"{float(d[f]):.2f}")
        if f != "levels":
            for r in twins:
                if f == "intensity":
                    vals.append(r["int"] or "")
                elif f == "ion_stage":
                    vals.append(norm_spectrum(r["spec_raw"]) if r["spec_raw"] else UNCLASSIFIED)
                else:
                    vals.append(f"{float(r['wl']):.2f}")
        if len(vals) < 2 or len(set(vals)) > 1:
            out.append(f)
    return out


def part2_reads(rec, p2_by_el):
    reads = []
    for r in p2_by_el.get(rec["_symbol"], []):
        if abs(float(r["wl"]) - rec["_wl"]) <= 0.0201:
            reads.append(f"{r['int'] or ''} {r['ch'] or ''} {r['wl']} {r['el']} {r['spec_raw'] or ''}".replace("  ", " ").strip())
    return " | ".join(dict.fromkeys(reads))


def repair_candidates(rec, prev_wl, next_wl):
    """Single-digit substitutions of the printed wavelength that restore table order (prev <= w <= next) and,
    where levels are printed, make check b pass. Every candidate is listed."""
    wl_s = rec["wavelength_A_air_printed"]
    ip, fp = wl_s.split(".")
    digits = ip + fp
    lo, hi = rec["e_lower_cm1"], rec["e_upper_cm1"]
    out = []
    for i, c in enumerate(digits):
        for r in "0123456789":
            if r == c:
                continue
            v = digits[:i] + r + digits[i + 1:]
            w = float(v[:-2] + "." + v[-2:])
            if prev_wl is not None and w < prev_wl - 1e-9:
                continue
            if next_wl is not None and w > next_wl + 1e-9:
                continue
            if lo != "" and hi != "" and not (hi > lo and level_ok(w, lo, hi)):
                continue
            out.append(f"{v[:-2]}.{v[-2:]}")
    return sorted(set(out), key=float)


def write_worklists(root, recs, p2_rows):
    """adjudicate_unconfirmed.tsv, adjudicate_order.tsv and three combined slices by page."""
    p2_by_el = defaultdict(list)
    for r in p2_rows:
        sym = element_symbol(r["el"])
        if sym:
            for sy in (sym,) + tuple(ELEMENT_OCR_ALIASES.get(sym, ())):
                p2_by_el[sy].append(r)
    by_el = defaultdict(list)
    for i, r in enumerate(recs):
        by_el[(r["element"], r["_symbol"])].append(i)
    prev_next = {}
    for idxs in by_el.values():
        idxs = [i for i in idxs if not recs[i].get("_printed_out_of_order")]
        mem = lnds_members([recs[i]["_wl"] for i in idxs])
        okpos = sorted(mem)
        for k, i in enumerate(idxs):
            if k in mem:
                continue
            pv = max((p for p in okpos if p < k), default=None)
            nx = min((p for p in okpos if p > k), default=None)
            prev_next[id(recs[i])] = (recs[idxs[pv]]["_wl"] if pv is not None else None,
                                      recs[idxs[nx]]["_wl"] if nx is not None else None)

    def row(rec, kind):
        t_txt, p_txt = _read_text(rec)
        d = {"line_id": rec["line_id"], "pdf_page": rec["pdf_page"], "panel": rec["panel"],
             "row_y_px300": rec["row_y_px300"], "printed_wavelength_A": rec["wavelength_A_air_printed"],
             "tesseract_read": t_txt, "paddle_read": p_txt, "part2_read": part2_reads(rec, p2_by_el),
             "fields_uncertain": ",".join(uncertain_fields(rec, p2_by_el)), "element": rec["element"],
             "current_record": " ".join(str(x) for x in (rec["intensity_printed"], rec["char_codes"],
                                                         rec["wavelength_A_air_printed"], rec["ion_stage"],
                                                         rec["e_lower_cm1"], rec["e_upper_cm1"]) if x != ""),
             "reasons": rec["reasons"], "source_list": kind}
        return d

    unconf = [row(r, "unconfirmed") for r in recs
              if r["validated"] != "yes" and r["check_b_levels"] != "fail" and r["check_c_parse"] == "pass"
              and r["check_a_part2_join"] != "pass" and r["check_d_two_engine"] != "pass"
              and not r.get("_image_unreadable")]
    order = []
    ncand = Counter()
    for r in recs:
        if r["validated"] != "yes" and "wl_out_of_order" in r["reasons"] and not r.get("_image_unreadable"):
            pv, nx = prev_next.get(id(r), (None, None))
            d = row(r, "order")
            cands = repair_candidates(r, pv, nx)
            d["candidate_repairs"] = ";".join(cands)
            ncand["none" if not cands else ("one" if len(cands) == 1 else "several")] += 1
            order.append(d)
    key = lambda d: (int(d["pdf_page"]), int(d["panel"]), int(d["row_y_px300"] or 0))
    unconf.sort(key=key)
    order.sort(key=key)
    write_tsv(os.path.join(root, "adjudicate_unconfirmed.tsv"), WORK_COLS, unconf)
    write_tsv(os.path.join(root, "adjudicate_order.tsv"), WORK_COLS + ["candidate_repairs"], order)
    allrows = sorted(unconf + order, key=lambda d: (int(d["pdf_page"]), d["source_list"], int(d["panel"]), int(d["row_y_px300"] or 0)))
    # three slices of roughly equal size, cut only at page boundaries
    n = len(allrows)
    boundaries = [i for i in range(1, n) if allrows[i]["pdf_page"] != allrows[i - 1]["pdf_page"]]
    cuts = []
    for k in (1, 2):
        if boundaries:
            cuts.append(min(boundaries, key=lambda i: abs(i - n * k / 3.0)))
    cuts = sorted(set(cuts))
    bounds = [0] + cuts + [n]
    sizes = []
    for k in range(3):
        sl = allrows[bounds[k]:bounds[k + 1]] if k + 1 < len(bounds) else []
        write_tsv(os.path.join(root, f"adjudicate_slice_{k + 1}.tsv"), ["source_list"] + WORK_COLS + ["candidate_repairs"], sl)
        sizes.append((len(sl), sl[0]["pdf_page"] if sl else None, sl[-1]["pdf_page"] if sl else None))
    return {"unconfirmed": len(unconf), "order": len(order), "order_candidates": dict(ncand), "slices": sizes}


def write_tsv(path, cols, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, escapechar="\\")
        w.writerow(cols)
        for r in rows:
            w.writerow([str(r.get(c, "")).replace("\t", " ") for c in cols])
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT_DEFAULT)
    a = ap.parse_args(argv)
    root = a.root
    recs, unparsed, furniture, p2_rows, p2_unparsed, p2_ok, n_repaired, stats, paddle, paddle_review = build_all(root)
    write_tsv(os.path.join(root, "intensity_lines.tsv"), OUT_COLS, recs)
    review = [dict(r, kind="line") for r in recs if r["validated"] != "yes"]
    review += [dict(r, kind="paddle_only") for r in paddle_review]
    for u in unparsed:
        review.append({"kind": "unparsed", "element": u["element"], "symbol": u["symbol"] or "", "pdf_page": u["page"],
                       "panel": u["panel"], "row_y_px300": u["y"], "ocr_row": u["raw"], "reasons": "no_wavelength_found",
                       "validated": "no"})
    write_tsv(os.path.join(root, "needs_review.tsv"), ["kind"] + OUT_COLS, review)
    if paddle:
        write_tsv(os.path.join(root, "paddle_disagreements.tsv"),
                  ["pdf_page", "symbol", "panel", "row_y_px300", "paddle_passes_local", "contested", "tesseract", "paddle"],
                  paddle["disagreements"])
    write_tsv(os.path.join(root, "duplicates_removed.tsv"),
              ["kept_line_id", "dropped_line_id", "pdf_page", "wavelength_A", "kept_validated", "dropped_validated",
               "kept_ocr_row", "dropped_ocr_row"], stats.pop("_duplicates", []))
    write_tsv(os.path.join(root, "paddle_only_resolved.tsv"), PO_COLS, stats.pop("_paddle_only_resolved", []))
    write_tsv(os.path.join(root, "not_a_line_removed.tsv"),
              ["line_id", "pdf_page", "panel", "wavelength_A", "ocr_row", "evidence_note"], stats.pop("_not_a_line", []))
    work = write_worklists(root, recs, p2_rows)
    write_tsv(os.path.join(root, "part2_lines.tsv"), ["pdf_page", "panel", "pass", "int", "ch", "wl", "el", "spec_raw", "raw"],
              p2_rows)
    # pages whose validated share is low: the candidates for a GPU/vision re-read later
    pg = defaultdict(lambda: [0, 0, set()])
    for r in recs:
        pg[r["pdf_page"]][0] += 1
        pg[r["pdf_page"]][1] += r["validated"] == "yes"
        pg[r["pdf_page"]][2].add(r["symbol"])
    low = [{"pdf_page": p, "elements": ",".join(sorted(v[2])), "lines": v[0], "validated": v[1],
            "validated_share": f"{v[1] / v[0]:.2f}"} for p, v in sorted(pg.items())
           if v[0] >= 8 and v[1] / v[0] < LOW_YIELD_SHARE]
    write_tsv(os.path.join(root, "low_yield_pages.tsv"),
              ["pdf_page", "elements", "lines", "validated", "validated_share"], low)
    n = len(recs)
    ctr = Counter()
    for r in recs:
        ctr["validated"] += r["validated"] == "yes"
        ctr["a_pass"] += r["check_a_part2_join"] == "pass"
        ctr["b_pass"] += r["check_b_levels"] == "pass"
        ctr["b_fail"] += r["check_b_levels"] == "fail"
        ctr["b_na"] += r["check_b_levels"] == "NA"
        ctr["c_pass"] += r["check_c_parse"] == "pass"
        for reason in r["reasons"].split(","):
            if reason:
                ctr["reason:" + reason] += 1
    per_el = Counter(r["symbol"] or r["element"] for r in recs)
    per_el_val = Counter(r["symbol"] or r["element"] for r in recs if r["validated"] == "yes")
    summary = {"part1_lines": n, "unparsed_fragments": len(unparsed), "furniture_rows_ignored": furniture,
               "part2_rows_parsed": len(p2_rows), "part2_rows_usable_for_join": p2_ok,
               "part2_unparsed_fragments": len(p2_unparsed), "rows_repaired_by_check_b": n_repaired, **stats, "low_yield_pages": len(low), "worklists": work,
               "paddle": {k: v for k, v in paddle.items() if k not in ("disagreements", "adopted_rows")}, "counts": dict(ctr),
               "per_element": {k: [per_el[k], per_el_val[k]] for k in sorted(per_el)},
               "source_sha256": {os.path.basename(p): sha256(p)
                                 for p in sorted(glob.glob(os.path.join(root, "source", "*.pdf")))}}
    with open(os.path.join(root, "build_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_element"}, indent=1))


if __name__ == "__main__":
    main()
