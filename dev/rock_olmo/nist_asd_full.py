#!/usr/bin/env python3
"""Fuller NIST Atomic Spectra Database (ASD, SRD 78) re-export -> ~/corpora/mineral-refs/nist_asd_full/.

    python nist_asd_full.py --fetch      # download (resumable) then rebuild
    python nist_asd_full.py              # rebuild every output from raw/ only (no network)

A SIDECAR next to nist_asd/ (which training reads); nothing existing is touched.

Three ASD forms, one request per unit, every raw response saved verbatim under raw/:

  Lines   /cgi-bin/ASD/lines1.pl   "<El> I-III", empty wavelength limits (= the whole range ASD holds),
                                   show_av=2 (NIST convention: vacuum < 200 nm, air 200-2000 nm,
                                   vacuum > 2000 nm), tab-delimited.
  Levels  /cgi-bin/ASD/energy1.pl  "<El> <I|II|III>", energy ordered, tab-delimited.
  IE      /cgi-bin/ASD/ie.pl       "H-Ds" (every element, every stage), cm-1 once and eV once.

ONE WAVELENGTH CONVENTION.  The Lines CGI prints a fresh header row at each medium change *inside* one
response (vac / air / vac segments, each header spelled obs_wl_vac(nm) or obs_wl_air(nm)).  This is what
once produced mislabelled concatenated files.  The parser therefore reads every header, records the
segment's medium on each row (`medium_nist`), and writes ONE header per output file.  `obs_wl_nist(nm)` /
`ritz_wl_nist(nm)` are the printed values (medium_nist says which medium each is in);
`obs_wl_allvac(nm)` / `ritz_wl_allvac(nm)` are vacuum wavelengths for every row (as printed where
medium_nist=vac; converted from air with Peck & Reeder (1972) where medium_nist=air).
"""

import argparse
import collections
import csv
import hashlib
import html
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path.home() / "corpora" / "mineral-refs" / "nist_asd_full"
MINERAL_REFS = Path.home() / "corpora" / "mineral-refs"

UA = "ouroboros-research-refs/1.0 (single-user academic research)"
BASE = "https://physics.nist.gov"
LINES_URL = BASE + "/cgi-bin/ASD/lines1.pl"
LEVELS_URL = BASE + "/cgi-bin/ASD/energy1.pl"
IE_URL = BASE + "/cgi-bin/ASD/ie.pl"
MIN_DELAY = 2.0  # seconds between the end of one request and the start of the next (>= 1.5 required)
RETRY_WAITS = (5, 20, 60, 180)

ACCESS_DATE = "2026-10-06"
STAGES = (1, 2, 3)
ROMAN = {1: "I", 2: "II", 3: "III"}

SYMBOLS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
    "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf "
    "Db Sg Bh Hs Mt Ds"
).split()
ATOMIC_NUMBER = {s: i + 1 for i, s in enumerate(SYMBOLS)}

VALIDATION_ELEMENTS = ("Na", "Ca", "Fe", "H", "K", "O", "Mg", "Li", "As", "U")

PAGES = {  # raw/pages/<name>: url (form pages, terms, citation, version; robots.txt answers 404 there)
    "robots_physics.nist.gov.txt": BASE + "/robots.txt",
    "lines_form.html": BASE + "/PhysRefData/ASD/lines_form.html",
    "levels_form.html": BASE + "/PhysRefData/ASD/levels_form.html",
    "ionEnergy.html": BASE + "/PhysRefData/ASD/ionEnergy.html",
    "asd_home.html": BASE + "/PhysRefData/ASD/index.html",
    "version_history_citation.html": BASE + "/PhysRefData/ASD/Html/verhist.shtml",
    "database_disclaimer.html": "https://www.nist.gov/pml/database-disclaimer",
    "robots_www.nist.gov.txt": "https://www.nist.gov/robots.txt",
}

# --------------------------------------------------------------------------------------------------
# Query parameters (the exact values sent; recorded in MANIFEST.md)
# --------------------------------------------------------------------------------------------------


def lines_params(spectra, show_av=2):
    return [
        ("spectra", spectra), ("output_type", "0"), ("low_w", ""), ("upp_w", ""), ("unit", "1"),
        ("format", "3"), ("line_out", "0"), ("en_unit", "0"), ("output", "0"), ("bibrefs", "1"),
        ("page_size", "15"), ("show_obs_wl", "1"), ("show_calc_wl", "1"), ("show_diff_obs_calc", "1"),
        ("show_wn", "1"), ("unc_out", "1"), ("order_out", "0"), ("show_av", str(show_av)),
        ("A_out", "0"), ("f_out", "on"), ("S_out", "on"), ("loggf_out", "on"), ("intens_out", "on"),
        ("allowed_out", "1"), ("forbid_out", "1"), ("conf_out", "on"), ("term_out", "on"),
        ("enrg_out", "on"), ("J_out", "on"), ("g_out", "on"), ("submit", "Retrieve Data"),
    ]


def levels_params(spectrum):
    return [
        ("spectrum", spectrum), ("units", "0"), ("format", "3"), ("output", "0"),
        ("multiplet_ordered", "1"), ("conf_out", "on"), ("term_out", "on"), ("level_out", "on"),
        ("unc_out", "1"), ("j_out", "on"), ("g_out", "on"), ("lande_out", "on"), ("perc_out", "on"),
        ("biblio", "on"), ("submit", "Retrieve Data"),
    ]


def ie_params(spectra, units):
    # NB: this CGI rejects `output` as an unknown parameter (unlike the Lines and Levels CGIs).
    return [
        ("spectra", spectra), ("units", str(units)), ("format", "3"), ("order", "0"),
        ("at_num_out", "on"), ("sp_name_out", "on"), ("ion_charge_out", "on"), ("el_name_out", "on"),
        ("seq_out", "on"), ("shells_out", "on"), ("conf_out", "on"), ("level_out", "on"),
        ("ion_conf_out", "on"), ("e_out", "0"), ("unc_out", "on"), ("biblio", "on"),
        ("submit", "Retrieve Data"),
    ]


# --------------------------------------------------------------------------------------------------
# Raw layout
# --------------------------------------------------------------------------------------------------


def raw_lines_path(root, el, stage=None):
    name = f"asd_{el}.tsv" if stage is None else f"asd_{el}_{ROMAN[stage]}.tsv"
    return root / "raw" / "lines" / name


def raw_levels_path(root, el, stage):
    return root / "raw" / "levels" / f"levels_{el}_{ROMAN[stage]}.tsv"


def raw_vac_path(root, el):
    return root / "raw" / "validation_vac" / f"asd_{el}_allvac.tsv"


def raw_ie_path(root, unit):
    return root / "raw" / f"ionization_energies_{unit}.tsv"


# --------------------------------------------------------------------------------------------------
# Response classification
# --------------------------------------------------------------------------------------------------

NODATA_MARKERS = ("No lines are available in ASD", "No data are available in ASD")


def classify(kind, text):
    """'ok' (a tab table), 'nodata' (ASD's own empty-result message) or 'bad' (anything else)."""
    head = text.lstrip("﻿").split("\n", 1)[0]
    if kind == "lines" and head.startswith(("element\t", "obs_wl_", "ritz_wl_")):
        return "ok"
    if kind == "levels" and head.startswith("Configuration\t"):
        return "ok"
    if kind == "ie" and head.startswith("At. num\t"):
        return "ok"
    if any(m in text[:3000] for m in NODATA_MARKERS) and "Unknown parameter" not in text:
        return "nodata"  # ASD's own empty-result message (with or without the "Input Error" page title)
    return "bad"


def decode(raw):
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


# --------------------------------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------------------------------


class Fetcher:
    def __init__(self, root, delay=MIN_DELAY):
        self.root = root
        self.delay = max(delay, 1.5)
        self.last_end = 0.0
        self.requests = 0
        self.log_path = root / "raw" / "request_log.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _get(self, url):
        wait = self.delay - (time.monotonic() - self.last_end)
        if wait > 0:
            time.sleep(wait)
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                body = resp.read()
                status = resp.status
        except urllib.error.HTTPError as e:
            body, status = e.read(), e.code
        finally:
            self.last_end = time.monotonic()
            self.requests += 1
        return status, body, time.time() - t0

    def get(self, url, kind):
        """GET with backoff; returns (verdict, body) where verdict is ok|nodata|http<N> and body bytes,
        or raises RuntimeError after the retries are exhausted."""
        last = None
        for attempt in range(len(RETRY_WAITS) + 1):
            try:
                status, body, dt = self._get(url)
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                last = f"network error: {e!r}"
                status, body, dt = None, b"", 0.0
            else:
                verdict = None
                if status == 200:
                    verdict = "ok" if kind == "page" else classify(kind, decode(body))
                    if verdict == "bad":
                        last = "unrecognised 200 response: " + decode(body)[:200].replace("\n", " ")
                if status == 404 and kind == "page":
                    verdict = "http404"  # robots.txt on physics.nist.gov: recorded, not an error
                if verdict in ("ok", "nodata", "http404"):
                    self._log(url, status, body, dt, verdict)
                    return verdict, body
                if status != 200:
                    last = f"HTTP {status}"
            if attempt < len(RETRY_WAITS):
                print(f"  retry in {RETRY_WAITS[attempt]} s ({last}): {url[:120]}", flush=True)
                time.sleep(RETRY_WAITS[attempt])
        raise RuntimeError(f"giving up on {url}: {last}")

    def _log(self, url, status, body, dt, verdict):
        rec = {
            "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "url": url, "status": status, "verdict": verdict,
            "bytes": len(body), "seconds": round(dt, 2), "sha256": hashlib.sha256(body).hexdigest(),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def save(self, path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(body)
        tmp.replace(path)

    def unit(self, path, url, kind, label):
        """One resumable unit: skip when the raw file is already saved. Returns the verdict."""
        if path.exists():
            return classify(kind, decode(path.read_bytes())) if kind else "ok"
        verdict, body = self.get(url, kind)
        self.save(path, body)
        print(f"  {label}: {verdict} {len(body):,} B", flush=True)
        return verdict


def query_url(base, params):
    return base + "?" + urllib.parse.urlencode(params)


def fetch_all(root, delay, only=None, validation=True):
    f = Fetcher(root, delay)
    started = time.time()
    # form / terms / citation pages
    for name, url in PAGES.items():
        p = root / "raw" / "pages" / name
        if not p.exists():
            verdict, body = f.get(url, "page")
            f.save(p, body)
            print(f"  page {name}: {verdict}", flush=True)
    # ionization energies: every element, every stage, one request per unit
    for unit, code in (("cm-1", 0), ("eV", 1)):
        f.unit(raw_ie_path(root, unit), query_url(IE_URL, ie_params("H-Ds", code)), "ie", f"IE {unit}")
    elements = [e for e in SYMBOLS if not only or e in only]
    # lines: one query per element (I-III).  When the response carries no element/sp_num columns (one
    # spectrum only) the stage is unknown from the text, so each stage is queried alone instead.
    for el in elements:
        p = raw_lines_path(root, el)
        verdict = f.unit(p, query_url(LINES_URL, lines_params(f"{el} I-III")), "lines", f"lines {el} I-III")
        if verdict == "ok" and "sp_num" not in decode(p.read_bytes()).split("\n", 1)[0]:
            for st in STAGES:
                if st > ATOMIC_NUMBER[el]:
                    continue
                f.unit(raw_lines_path(root, el, st),
                       query_url(LINES_URL, lines_params(f"{el} {ROMAN[st]}")), "lines",
                       f"lines {el} {ROMAN[st]}")
    # levels: one query per spectrum I, II, III (stage <= Z)
    for el in elements:
        for st in STAGES:
            if st > ATOMIC_NUMBER[el]:
                continue
            f.unit(raw_levels_path(root, el, st),
                   query_url(LEVELS_URL, levels_params(f"{el} {ROMAN[st]}")), "levels",
                   f"levels {el} {ROMAN[st]}")
    # all-vacuum copies of the validation elements (to check the computed vacuum column against ASD)
    if validation:
        for el in VALIDATION_ELEMENTS:
            if only and el not in only:
                continue
            f.unit(raw_vac_path(root, el), query_url(LINES_URL, lines_params(f"{el} I-III", show_av=3)),
                   "lines", f"allvac {el} I-III")
    print(f"fetch done: {f.requests} requests in {time.time() - started:.0f} s", flush=True)
    return f.requests


# --------------------------------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------------------------------


def unquote(cell):
    if len(cell) >= 2 and cell[0] == '"' and cell[-1] == '"':
        return cell[1:-1]
    return cell


def split_row(line):
    """Split one tab row, drop the trailing empty cell ASD appends, unquote every cell."""
    cells = line.rstrip("\r\n").split("\t")
    if cells and cells[-1] == "":
        cells.pop()
    return [unquote(c) for c in cells]


LINE_FIELDS = [
    "element", "sp_num", "medium_nist",
    "obs_wl_nist(nm)", "unc_obs_wl", "ritz_wl_nist(nm)", "ritz_wl_flag", "unc_ritz_wl", "obs-ritz", "wn(cm-1)",
    "obs_wl_allvac(nm)", "ritz_wl_allvac(nm)",
    "intens", "Aki(s^-1)", "fik", "S(a.u.)", "log_gf", "Acc", "Ei(cm-1)", "Ek(cm-1)",
    "conf_i", "term_i", "J_i", "conf_k", "term_k", "J_k", "g_i", "g_k", "Type", "tp_ref", "line_ref",
]
_PASSTHROUGH = [f for f in LINE_FIELDS if f not in (
    "element", "sp_num", "medium_nist", "obs_wl_nist(nm)", "ritz_wl_nist(nm)", "ritz_wl_flag",
    "obs_wl_allvac(nm)", "ritz_wl_allvac(nm)")]
_WL_HEADER = re.compile(r"^(obs|ritz)_wl_(vac|air)\(nm\)$")


def peck_reeder_air_to_vac(air_nm):
    """Vacuum wavelength (nm) for a standard-air wavelength (nm), by the five-parameter Peck & Reeder (1972,
    J. Opt. Soc. Am. 62, 958) dispersion formula that ASD documents for its own air/vacuum conversion
    (standard air: 15 C, 101.325 kPa):
        n - 1 = 1e-8 * (8060.51 + 2480990/(132.274 - s^2) + 17455.7/(39.32957 - s^2)),  s = 1/lambda_vac in um^-1,
    lambda_vac = lambda_air * n(lambda_vac), solved by fixed-point iteration."""
    vac = air_nm
    for _ in range(8):
        s2 = (1e3 / vac) ** 2
        n = 1 + 1e-8 * (8060.51 + 2480990 / (132.274 - s2) + 17455.7 / (39.32957 - s2))
        vac = air_nm * n
    return vac


_WL_CELL = re.compile(r"^(\d+(?:\.\d+)?)([+*]?)$")


def split_wl(cell):
    """('362.37724+') -> ('362.37724', '+'). ASD appends '*' (Ritz value computed online) or '+' (computed online,
    and the level energies carry no evaluated uncertainty) to some Ritz wavelengths. Anything else is an error."""
    if cell == "":
        return "", ""
    m = _WL_CELL.match(cell)
    if not m:
        raise ValueError(f"unexpected wavelength cell {cell!r}")
    return m.group(1), m.group(2)


def decimals(text):
    return len(text.split(".", 1)[1]) if "." in text else 0


def to_allvac(text, medium):
    """All-vacuum wavelength string for a printed wavelength string in `medium` ('vac' | 'air')."""
    if text == "" or medium == "vac":
        return text
    try:
        air = float(text)
    except ValueError:
        return ""
    return f"{peck_reeder_air_to_vac(air):.{decimals(text)}f}"


def parse_lines(text, element=None, sp_num=None):
    """Parse one Lines response (any number of vac/air/vac segments, each with its own header).

    Returns (rows, info). rows are dicts keyed by LINE_FIELDS. `element`/`sp_num` supply the identity when
    the response has no such columns (one-spectrum response).  info counts segments and skipped lines.
    """
    rows, header, medium = [], None, None
    info = {"segments": [], "skipped": 0}
    for line in text.split("\n"):
        if not line.strip():
            continue
        cells = split_row(line)
        if cells[0] in ("element",) or cells[0].startswith(("obs_wl_", "ritz_wl_")):
            header, medium = cells, None
            for c in cells:
                m = _WL_HEADER.match(c)
                if m:
                    if medium not in (None, m.group(2)):
                        raise ValueError(f"header mixes media: {cells}")
                    medium = m.group(2)
            if medium is None:
                raise ValueError(f"no wavelength medium in header: {cells}")
            info["segments"].append(medium)
            continue
        if header is None or len(cells) != len(header):
            info["skipped"] += 1
            continue
        d = dict(zip(header, cells))
        obs, obs_flag = split_wl(d.get(f"obs_wl_{medium}(nm)", ""))
        ritz, ritz_flag = split_wl(d.get(f"ritz_wl_{medium}(nm)", ""))
        if obs_flag:
            raise ValueError(f"observed wavelength carries a flag: {d}")
        row = {
            "element": d.get("element", element), "sp_num": d.get("sp_num", sp_num), "medium_nist": medium,
            "obs_wl_nist(nm)": obs, "ritz_wl_nist(nm)": ritz, "ritz_wl_flag": ritz_flag,
        }
        for k in _PASSTHROUGH:
            row[k] = d.get(k, "")
        row["obs_wl_allvac(nm)"] = to_allvac(row["obs_wl_nist(nm)"], medium)
        row["ritz_wl_allvac(nm)"] = to_allvac(row["ritz_wl_nist(nm)"], medium)
        if row["element"] is None or row["sp_num"] is None:
            raise ValueError("row has no identity: pass element/sp_num")
        rows.append(row)
    return rows, info


LEVEL_FIELDS = ["element", "sp_num", "configuration", "term", "J", "g", "prefix", "level(cm-1)", "suffix",
                "unc(cm-1)", "lande_g", "leading_pct", "reference"]
_LEVEL_HEADER = {
    "Configuration": "configuration", "Term": "term", "J": "J", "g": "g", "Prefix": "prefix",
    "Level (cm-1)": "level(cm-1)", "Suffix": "suffix", "Uncertainty (cm-1)": "unc(cm-1)",
    "Lande": "lande_g", "Leading percentages": "leading_pct", "Reference": "reference",
}


def parse_levels(text, element, sp_num):
    header, rows = None, []
    for line in text.split("\n"):
        if not line.strip():
            continue
        cells = split_row(line)
        if header is None:
            if cells[0] != "Configuration":
                raise ValueError(f"levels response does not start with a header: {line[:80]!r}")
            unknown = [c for c in cells if c not in _LEVEL_HEADER]
            if unknown:
                raise ValueError(f"unknown levels columns {unknown}")
            header = [_LEVEL_HEADER[c] for c in cells]
            continue
        if len(cells) != len(header):
            raise ValueError(f"levels row has {len(cells)} cells, header {len(header)}: {line[:80]!r}")
        d = dict(zip(header, cells))
        d["leading_pct"] = " ".join(d.get("leading_pct", "").split())
        d["element"], d["sp_num"] = element, str(sp_num)
        rows.append({k: d.get(k, "") for k in LEVEL_FIELDS})
    return rows


IE_FIELDS = ["at_num", "sp_name", "ion_charge", "el_name", "isoel_seq", "ground_shells", "ground_config",
             "ground_level", "ionized_level", "ie_prefix", "ie_cm-1", "ie_suffix", "unc_cm-1", "references"]


def parse_ie(text):
    """Rows of one IE response by column position (ASD's header text varies with footnote letters)."""
    rows, header_seen = [], False
    for line in text.split("\n"):
        if line.startswith("At. num"):
            header_seen = True
            if len(split_row(line)) != len(IE_FIELDS):
                raise ValueError("IE header column count changed")
            continue
        if not header_seen or not line.startswith('"'):
            continue
        cells = split_row(line)
        if len(cells) != len(IE_FIELDS):
            raise ValueError(f"IE row has {len(cells)} cells: {line[:80]!r}")
        rows.append(dict(zip(IE_FIELDS, cells)))
    return rows


def join_ie(rows_cm, rows_ev):
    ev = {(r["at_num"], r["sp_name"]): r for r in rows_ev}
    out, lonely = [], 0
    for r in rows_cm:
        e = ev.get((r["at_num"], r["sp_name"]))
        r = dict(r)
        if e is None:
            lonely += 1
            r.update({"ie_prefix_eV": "", "ie_eV": "", "ie_suffix_eV": "", "unc_eV": ""})
        else:
            r.update({"ie_prefix_eV": e["ie_prefix"], "ie_eV": e["ie_cm-1"], "ie_suffix_eV": e["ie_suffix"],
                      "unc_eV": e["unc_cm-1"]})
        r["element"] = r["sp_name"].split()[0]
        out.append(r)
    return out, lonely


IE_OUT_FIELDS = ["at_num", "element", "sp_name", "ion_charge", "el_name", "isoel_seq", "ground_shells",
                 "ground_config", "ground_level", "ionized_level", "ie_prefix", "ie_cm-1", "ie_suffix",
                 "unc_cm-1", "ie_prefix_eV", "ie_eV", "ie_suffix_eV", "unc_eV", "references"]

# --------------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------------


def write_tsv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_NONE, quotechar=None,
                       escapechar=None)
        w.writerow(fields)
        for r in rows:
            vals = [str(r.get(k, "")) for k in fields]
            if any("\t" in v or "\n" in v for v in vals):
                raise ValueError(f"tab/newline inside a value: {vals}")
            w.writerow(vals)
    tmp.replace(path)


def read_tsv(path):
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    header = lines[0].split("\t")
    return [dict(zip(header, ln.split("\t"))) for ln in lines[1:] if ln]


def read_raw(path, kind):
    text = decode(path.read_bytes())
    return text, classify(kind, text)


def build_lines(root):
    """lines/asd_<El>.tsv. Returns (counts {el: {stage: n}}, details)."""
    counts, details = {}, {"nodata": [], "stagewise": [], "skipped": 0, "segments": collections.Counter()}
    for el in SYMBOLS:
        p = raw_lines_path(root, el)
        if not p.exists():
            continue
        text, verdict = read_raw(p, "lines")
        if verdict == "nodata":
            details["nodata"].append(el)
            continue
        if "sp_num" in text.split("\n", 1)[0]:
            rows, info = parse_lines(text)
            infos = [info]
        else:  # one spectrum only: identity comes from the stage-wise queries
            rows, infos = [], []
            details["stagewise"].append(el)
            for st in STAGES:
                sp = raw_lines_path(root, el, st)
                if not sp.exists():
                    continue
                t, v = read_raw(sp, "lines")
                if v != "ok":
                    continue
                r, info = parse_lines(t, element=el, sp_num=str(st))
                rows += r
                infos.append(info)
        for info in infos:
            details["skipped"] += info["skipped"]
            details["segments"].update(info["segments"])
        write_tsv(root / "lines" / f"asd_{el}.tsv", LINE_FIELDS, rows)
        c = collections.Counter(int(r["sp_num"]) for r in rows)
        counts[el] = {st: c.get(st, 0) for st in STAGES}
    return counts, details


def build_levels(root):
    counts, nodata = {}, []
    for el in SYMBOLS:
        for st in STAGES:
            p = raw_levels_path(root, el, st)
            if not p.exists():
                continue
            text, verdict = read_raw(p, "levels")
            if verdict != "ok":
                nodata.append(f"{el} {ROMAN[st]}")
                continue
            rows = parse_levels(text, el, st)
            write_tsv(root / "levels" / f"levels_{el}_{ROMAN[st]}.tsv", LEVEL_FIELDS, rows)
            counts[(el, st)] = len(rows)
    return counts, nodata


def build_ie(root):
    pc, pe = raw_ie_path(root, "cm-1"), raw_ie_path(root, "eV")
    if not (pc.exists() and pe.exists()):
        return None
    rows_cm, rows_ev = parse_ie(decode(pc.read_bytes())), parse_ie(decode(pe.read_bytes()))
    rows, lonely = join_ie(rows_cm, rows_ev)
    write_tsv(root / "ionization_energies.tsv", IE_OUT_FIELDS, rows)
    return {"rows": len(rows), "rows_ev": len(rows_ev), "unjoined": lonely}


# --------------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------------


def fnum(s):
    """float of a wavelength/number cell; a trailing '*' or '+' flag (ASD's Ritz qualifiers) is ignored."""
    try:
        return float(s.rstrip("*+")) if isinstance(s, str) else float(s)
    except (TypeError, ValueError):
        return None


def wl_index(rows):
    """(element, sp_num) -> sorted list of every printed wavelength (obs and ritz), for tolerance search."""
    idx = collections.defaultdict(list)
    for r in rows:
        for k in ("obs_wl_nist(nm)", "ritz_wl_nist(nm)"):
            v = fnum(r[k])
            if v is not None:
                idx[(r["element"], int(r["sp_num"]))].append(v)
    for v in idx.values():
        v.sort()
    return idx


def has_within(sorted_vals, x, tol):
    import bisect
    i = bisect.bisect_left(sorted_vals, x - tol)
    return i < len(sorted_vals) and sorted_vals[i] <= x + tol


def load_new_lines(root):
    rows = []
    for p in sorted((root / "lines").glob("asd_*.tsv")):
        rows += read_tsv(p)
    return rows


def validate(root):
    v = {}
    new_rows = load_new_lines(root)
    by_el = collections.defaultdict(list)
    for r in new_rows:
        by_el[r["element"]].append(r)
    idx = wl_index(new_rows)
    # --- 1. coverage of the current nist_asd export, 190-950 nm
    old_dir = MINERAL_REFS / "nist_asd"
    cov = {}
    for el in VALIDATION_ELEMENTS:
        p = old_dir / f"asd_{el}.tsv"
        if not p.exists():
            continue
        total = hit = 0
        misses = []
        with open(p, encoding="utf-8") as f:
            header = f.readline().rstrip("\n").split("\t")
            for line in f:
                cells = [unquote(c) for c in line.rstrip("\n").split("\t")]
                d = dict(zip(header, cells))
                if d.get("element") == "element":  # the embedded second header row
                    continue
                el_ = d.get("element", el)
                sp = int(d["sp_num"]) if d.get("sp_num") else 1
                vals = [fnum(d.get(k)) for k in header if k.startswith(("obs_wl_", "ritz_wl_"))]
                vals = [x for x in vals if x is not None]
                if not vals:
                    continue
                total += 1
                if any(has_within(idx.get((el_, sp), []), x, 0.001) for x in vals):
                    hit += 1
                else:
                    misses.append((el_, sp, vals))
        cov[el] = {"old_lines": total, "present": hit, "missing": [list(m) for m in misses[:10]],
                   "n_missing": len(misses)}
    v["vs_nist_asd"] = cov
    # --- 2. coverage of the Handbook's new lines
    hb = MINERAL_REFS / "nist_handbook" / "new_lines.tsv"
    if hb.exists():
        hb_rows = read_tsv(hb)
        vac_idx = collections.defaultdict(list)
        idx = collections.defaultdict(list, idx)
        for r in new_rows:
            for k in ("obs_wl_allvac(nm)", "ritz_wl_allvac(nm)"):
                x = fnum(r[k])
                if x is not None:
                    vac_idx[(r["element"], int(r["sp_num"]))].append(x)
        for x in vac_idx.values():
            x.sort()
        tot = collections.Counter()
        absent_hits = []
        reasons = collections.defaultdict(collections.Counter)
        for r in hb_rows:
            sp = int(r["sp_num"]) if r["sp_num"] else None  # 28 handbook rows carry no stage
            wl, wlv = fnum(r["wl_nm"]), fnum(r["wl_vac_nm"])
            keys = [(r["element"], sp)] if sp is not None else [(r["element"], st) for st in STAGES]
            printed = wl is not None and any(has_within(idx.get(k, []), wl, 0.01) for k in keys)
            vac = wlv is not None and any(has_within(vac_idx.get(k, []), wlv, 0.01) for k in keys)
            covered = printed or vac
            reason = r.get("miss_reason", "")
            groups = ["all"]
            groups.append("stage_unknown" if sp is None else ("stage_le3" if sp <= 3 else "stage_gt3"))
            if reason == "absent":
                groups.append("in_window_absent (the 42)")
                if covered:
                    absent_hits.append(f"{r['element']} {r['sp_num'] or '?'} {r['wl_nm']} nm ({r['medium']})")
            if reason in ("absent", "near_0.05_0.5", "near_0.01_0.05", "other_sp"):
                groups.append("in_window_all_misses (88)")
            for g in groups:
                tot[g, "n"] += 1
                tot[g, "covered"] += covered
                tot[g, "covered_printed_convention"] += printed
            reasons[reason]["n"] += 1
            reasons[reason]["covered"] += covered
            reasons[reason]["stage_le3"] += sp is not None and sp <= 3
            reasons[reason]["stage_le3_covered"] += sp is not None and sp <= 3 and covered
        v["vs_handbook_new_lines"] = {
            "groups": {g: {"n": tot[g, "n"], "covered": tot[g, "covered"],
                           "covered_printed_convention": tot[g, "covered_printed_convention"]}
                       for g in sorted({k[0] for k in tot})},
            "by_miss_reason": {k: dict(c) for k, c in reasons.items()},
            "absent_now_covered": absent_hits,
        }
    # --- 3. known lines
    def near(el, sp, target, tol, key="obs_wl_nist(nm)"):
        hits = [r for r in by_el[el] if int(r["sp_num"]) == sp and fnum(r[key]) is not None
                and abs(fnum(r[key]) - target) <= tol]
        return [(r[key], r["medium_nist"], r["intens"], r["Aki(s^-1)"]) for r in hits[:3]]
    known = {
        "Na I 588.995 (air)": near("Na", 1, 588.995, 0.001), "Na I 589.592 (air)": near("Na", 1, 589.592, 0.001),
        "Ca II 393.366 (air)": near("Ca", 2, 393.366, 0.001), "Ca II 396.847 (air)": near("Ca", 2, 396.847, 0.001),
        "H I 656.28 (air, Halpha)": near("H", 1, 656.28, 0.01), "H I 121.567 (vac, Lyalpha)": near("H", 1, 121.567, 0.001),
        "Fe I 371.993": near("Fe", 1, 371.993, 0.001),
    }
    v["known_lines"] = known
    ie_p = root / "ionization_energies.tsv"
    if ie_p.exists():
        ie = {r["sp_name"]: r for r in read_tsv(ie_p)}
        v["known_ie"] = {}
        for sp, want in (("Na I", 5.139), ("Fe I", 7.902), ("Ca II", 11.872)):
            r = ie.get(sp)
            got = fnum(r["ie_eV"]) if r else None
            v["known_ie"][sp] = {"expected_eV": want, "got_eV": got, "cm-1": r["ie_cm-1"] if r else None,
                                 "ok": got is not None and abs(got - want) < 0.001}
    # --- 4. duplicates and headers
    dup, headers = {}, {}
    for p in sorted((root / "lines").glob("asd_*.tsv")):
        txt = p.read_text(encoding="utf-8").split("\n")
        n_hdr = sum(1 for ln in txt if ln.split("\t", 1)[0] in ("element", "obs_wl_air(nm)"))
        headers[p.name] = n_hdr
        body = [ln for ln in txt[1:] if ln]
        d = len(body) - len(set(body))
        if d:
            dup[p.name] = d
    v["files_with_header_count_not_1"] = {k: n for k, n in headers.items() if n != 1}
    v["files_with_duplicate_rows"] = dup
    # --- 5. computed vacuum vs ASD's own all-vacuum output
    vac_val = {}
    for el in VALIDATION_ELEMENTS:
        pv, pa = raw_vac_path(root, el), raw_lines_path(root, el)
        if not (pv.exists() and pa.exists()):
            continue
        tv, tl = decode(pv.read_bytes()), decode(pa.read_bytes())
        if "sp_num" not in tl.split("\n", 1)[0]:
            ra, _ = parse_lines(tl, element=el, sp_num="1")
            rv, _ = parse_lines(tv, element=el, sp_num="1")
        else:
            ra, _ = parse_lines(tl)
            rv, _ = parse_lines(tv)
        if len(ra) != len(rv):
            vac_val[el] = {"error": f"row counts differ {len(ra)} vs {len(rv)}"}
            continue
        n = ok_half = ok_one = bad_align = 0
        worst_units = 0.0
        for a, b in zip(ra, rv):
            if (a["Ei(cm-1)"], a["Ek(cm-1)"]) != (b["Ei(cm-1)"], b["Ek(cm-1)"]):
                bad_align += 1
                continue
            for k in ("obs_wl_allvac(nm)", "ritz_wl_allvac(nm)"):
                kp = k.replace("allvac", "nist")
                if a["medium_nist"] != "air" or not a[k] or not b[kp]:
                    continue
                n += 1
                unit = 10 ** -min(decimals(a[kp]), decimals(b[kp]))  # last digit of the coarser printed value
                diff = abs(float(a[k]) - float(b[kp]))
                worst_units = max(worst_units, diff / unit)
                ok_half += diff <= 0.5 * unit + 2e-7
                ok_one += diff <= unit + 2e-7
        vac_val[el] = {"air_values_compared": n, "within_half_last_digit": ok_half,
                       "within_one_last_digit": ok_one, "max_diff_in_last_digits": round(worst_units, 2),
                       "misaligned_rows": bad_align}
    v["computed_vac_vs_asd_vac"] = vac_val
    return v


# --------------------------------------------------------------------------------------------------
# MANIFEST
# --------------------------------------------------------------------------------------------------


def page_text(root, name):
    p = root / "raw" / "pages" / name
    if not p.exists():
        return ""
    h = re.sub(r"(?s)<script.*?</script>|<style.*?</style>", "", decode(p.read_bytes()))
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h)))


def asd_version(root):
    t = page_text(root, "asd_home.html")
    m = re.search(r"Version\s+([0-9.]+)\s+Last Update to Data Content:\s*([A-Za-z]+ \d{4})", t)
    return (m.group(1), m.group(2)) if m else ("unknown", "unknown")


def request_stats(root):
    p = root / "raw" / "request_log.jsonl"
    if not p.exists():
        return None
    recs = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    if not recs:
        return None
    return {"requests": len(recs), "first": recs[0]["t"], "last": recs[-1]["t"],
            "bytes": sum(r["bytes"] for r in recs)}


def build_manifest(root, line_counts, line_details, level_counts, level_nodata, ie_info, val):
    ver, upd = asd_version(root)
    rs = request_stats(root)
    L = []
    a = L.append
    a("# nist_asd_full: NIST Atomic Spectra Database re-export (sidecar)\n")
    a("Built by `dev/rock_olmo/nist_asd_full.py` (stdlib only; `--fetch` downloads/resumes, no flag rebuilds "
      "everything from `raw/`). Additive: `../nist_asd/`, `../nist_asd.bak-20261006/` and `../nist_handbook/` "
      "are untouched, and training still reads `nist_asd/`.\n")
    a("## Citation and provenance\n")
    a(f"- Kramida, A., Ralchenko, Yu., Reader, J., and NIST ASD Team (2024). *NIST Atomic Spectra Database* "
      f"(ver. {ver}), [Online]. Available: https://physics.nist.gov/asd. National Institute of Standards and "
      f"Technology, Gaithersburg, MD. DOI: https://doi.org/10.18434/T4W30F")
    a(f"- Version reported by the site on {ACCESS_DATE}: **{ver}**, last update to data content: **{upd}** "
      "(NIST Standard Reference Database 78). Page captures in `raw/pages/`.")
    a(f"- Access date: **{ACCESS_DATE}**. Source: https://physics.nist.gov/cgi-bin/ASD/ (lines1.pl, energy1.pl, ie.pl).")
    if rs:
        a(f"- Requests logged in `raw/request_log.jsonl`: {rs['requests']} ({rs['bytes'] / 1e6:.1f} MB received), "
          f"{rs['first']} to {rs['last']}. User-Agent `{UA}`, one request at a time, at least {MIN_DELAY} s "
          "between requests, backoff retries, resumable.")
    a("\n## Robots and terms\n")
    a("- `https://physics.nist.gov/robots.txt` answers **HTTP 404** (no robots file for the host that serves "
      "the ASD CGIs); nothing is disallowed. The host `www.nist.gov` has a robots.txt (saved as "
      "`raw/pages/robots_www.nist.gov.txt`), which concerns the Drupal site and does not govern "
      "`physics.nist.gov/cgi-bin/ASD/`.")
    a("- ASD home page: \"Copyright by the U.S. Department of Commerce on behalf of the United States. All rights "
      "reserved. NIST reserves the right to charge for these data in the future.\" The database disclaimer "
      "(https://www.nist.gov/pml/database-disclaimer, captured) says NIST makes no warranty and is not liable "
      "for errors. The site offers tab-delimited and CSV output for exactly this use; no page forbids "
      "automated retrieval. This is a single-user, research-only local copy: do not redistribute; cite as above.")
    a("\n## Query parameters (exactly as sent; GET)\n")
    a("Lines: `https://physics.nist.gov/cgi-bin/ASD/lines1.pl` with")
    a("```\n" + "&".join(f"{k}={v}" for k, v in lines_params("<El> I-III")) + "\n```")
    a("- `low_w`/`upp_w` empty = whole range ASD holds (vacuum UV to far IR). `unit=1` nm; `show_av=2` = NIST "
      "convention (vacuum < 200 nm, air 200-2000 nm, vacuum > 2000 nm); `format=3` tab-delimited; "
      "`line_out=0` all lines; `allowed_out`/`forbid_out` both on (E1 and the M1/E2 lines ASD lists with `Type`); "
      "`show_wn=1` adds wn(cm-1); `show_diff_obs_calc` adds obs-ritz; bibrefs on (tp_ref, line_ref). "
      "The `include_Ritz_*` options (computed Ritz wavelengths for ALL possible transitions, added in 5.12) are "
      "**not** requested: only lines ASD itself lists are exported.")
    a("Levels: `https://physics.nist.gov/cgi-bin/ASD/energy1.pl` with")
    a("```\n" + "&".join(f"{k}={v}" for k, v in levels_params("<El> <I|II|III>")) + "\n```")
    a("IE: `https://physics.nist.gov/cgi-bin/ASD/ie.pl` with")
    a("```\n" + "&".join(f"{k}={v}" for k, v in ie_params("H-Ds", "<0|1>")) + "\n```")
    a("`units=0` (cm-1) and `units=1` (eV) are two requests, joined by (atomic number, spectrum). The IE CGI "
      "rejects `output` as an unknown parameter.\n")
    a("## Wavelength convention (ONE, stated everywhere)\n")
    a("- `obs_wl_nist(nm)`, `ritz_wl_nist(nm)`: values exactly as ASD printed them under `show_av=2`: **vacuum "
      "below 200 nm, standard air from 200 to 2000 nm, vacuum above 2000 nm**. `medium_nist` (`vac`/`air`) "
      "says which medium each ROW is in. A row's `obs` and `ritz` share the medium.")
    a("- `obs_wl_allvac(nm)`, `ritz_wl_allvac(nm)`: vacuum wavelength for every row. Where `medium_nist=vac` "
      "it is the printed value; where `medium_nist=air` it is computed: lambda_vac = lambda_air x n(lambda_vac) with "
      "the five-parameter Peck & Reeder (1972, J. Opt. Soc. Am. 62, 958) formula, n-1 = 1e-8 x (8060.51 + "
      "2480990/(132.274-s^2) + 17455.7/(39.32957-s^2)), s = 1/lambda_vac in um^-1, fixed-point iteration, rounded "
      "to the printed decimals. This is the formula ASD's help page (raw/pages/lineshelp.html) says ASD itself "
      "uses for air wavelengths. ASD's own all-vacuum output (`show_av=3`) cannot be had in the same query; it was "
      "fetched for 10 elements only to check this column (see Validation).")
    a("- `ritz_wl_flag`: ASD's suffix on some Ritz wavelengths, split off so the wavelength columns are numeric: "
      "`*` = Ritz value calculated online from the level energies; `+` = calculated online AND the level "
      "energies carry no evaluated uncertainty (its estimate assumes trailing zeros are insignificant; the real "
      "accuracy may be better) (ASD lines help, captured). Observed wavelengths never carry a flag.")
    a("- `wn(cm-1)` is ASD's vacuum wavenumber of the observed line, as printed.")
    a("- Why this is spelled out: in ONE Lines response ASD prints a fresh header row at every medium change "
      "(`obs_wl_vac(nm)` ... `obs_wl_air(nm)` ... `obs_wl_vac(nm)`); concatenating or reading only the first "
      "header is what mislabelled the old `nist_asd/` files. The parser reads every header, tags each row, and "
      "each output file has exactly one header.")
    a("- Values are strings as printed (quotes removed). Brackets/parentheses/`*`-style qualifiers that ASD "
      "prints inside energy columns (e.g. `[109610.2232]` = theoretical, `(...)` = uncertain) are preserved.")
    a("- Hydrogen: ASD returns no element/sp_num columns for a single-spectrum response, so `H I`, `H II` ... are "
      "queried alone and the stage comes from the query (`raw/lines/asd_H_I.tsv`).")
    a("\n## Files\n")
    a("- `lines/asd_<El>.tsv`: one file per element with lines in ASD, stages I, II, III; columns: "
      + ", ".join(f"`{f}`" for f in LINE_FIELDS) + ".")
    a("- `levels/levels_<El>_<I|II|III>.tsv`: columns " + ", ".join(f"`{f}`" for f in LEVEL_FIELDS)
      + " (Lande g only where ASD has it; `leading_pct` whitespace-collapsed).")
    a("- `ionization_energies.tsv`: every spectrum ASD lists (Z=1..110, all stages), columns "
      + ", ".join(f"`{f}`" for f in IE_OUT_FIELDS) + ". Blank IE = unknown in ASD.")
    a("- `raw/`: every response exactly as received (`lines/`, `levels/`, `validation_vac/`, `pages/`, "
      "`ionization_energies_{cm-1,eV}.tsv`, `request_log.jsonl`). `raw/` responses that were ASD \"no data\" "
      "pages are kept as HTML.")
    a("\n## Counts\n")
    tot = collections.Counter()
    for el, c in line_counts.items():
        for st, n in c.items():
            tot[st] += n
    a(f"- Lines: **{sum(tot.values()):,}** rows in {len(line_counts)} element files "
      f"(I: {tot[1]:,}; II: {tot[2]:,}; III: {tot[3]:,}). Medium segments seen in responses: "
      + ", ".join(f"{k} x{n}" for k, n in sorted(line_details['segments'].items())) + ".")
    a(f"- Elements queried (Z=1..110) with no lines at all in ASD ({len(line_details['nodata'])}): "
      + ", ".join(line_details["nodata"]) + ".")
    a(f"- Rows skipped by the parser (wrong cell count / no header): {line_details['skipped']}.")
    a(f"- Single-spectrum responses queried stage-wise: {', '.join(line_details['stagewise']) or 'none'}.")
    ltot = sum(level_counts.values())
    a(f"- Levels: **{ltot:,}** levels in {len(level_counts)} spectra (stage I-III, Z>=stage); "
      f"spectra with no data in ASD: {len(level_nodata)} ({', '.join(level_nodata[:60])}"
      f"{', ...' if len(level_nodata) > 60 else ''}).")
    if ie_info:
        a(f"- Ionization energies: **{ie_info['rows']:,}** spectra (cm-1 file) / {ie_info['rows_ev']:,} (eV file); "
          f"unjoined: {ie_info['unjoined']}.")
    a("\n### Lines per element and stage\n")
    a("| element | I | II | III | total |\n|---|---|---|---|---|")
    for el in SYMBOLS:
        if el in line_counts:
            c = line_counts[el]
            a(f"| {el} | {c[1]} | {c[2]} | {c[3]} | {sum(c.values())} |")
    a("\n### Levels per spectrum\n")
    a("| element | I | II | III |\n|---|---|---|---|")
    for el in SYMBOLS:
        row = [level_counts.get((el, st)) for st in STAGES]
        if any(x is not None for x in row):
            a(f"| {el} | " + " | ".join("-" if x is None else str(x) for x in row) + " |")
    a("\n## Wavelength coverage\n")
    a(coverage_text(root))
    a("\n## Validation\n")
    a(validation_text(val))
    a("\n## Notes on the request count\n")
    a("`raw/request_log.jsonl` has one line per SUCCESSFUL request that produced a saved raw file. Besides those, "
      "3 attempts were retried after ASD's empty-result page (Mt/Ds levels) was not yet recognised as 'no data' "
      "(fixed in `classify`), and about 70 requests during development (form discovery, parameter probes, a scratch "
      "test fetch) produced nothing that was kept.")
    a("\n## Not done / caveats\n")
    a("- Stages above III are not exported (ionization energies are, for every stage).")
    a("- `Aki`, `fik`, `S`, `log_gf` and `Acc` are blank where ASD has no transition probability; `intens` is "
      "source dependent and only a guide (ASD's own caveat).")
    a("- Exact duplicate rows inside a file (see Validation) are ASD's own: they occur inside ONE query response "
      "(e.g. Ce II 362.374 nm and 419.867 nm, In II 1082.054 nm each listed twice) and are kept as received; they "
      "are not an artifact of overlapping queries (there are none: one query per unit).")
    a("- ASD changes over time: re-fetching needs a new `raw/` (delete it) and a new access date.")
    return "\n".join(L) + "\n"


def coverage_text(root):
    bands = [(0, 100), (100, 190), (190, 950), (950, 2500), (2500, 1e5), (1e5, 1e99)]
    n_band = collections.Counter()
    lo, hi = {}, {}
    for p in sorted((root / "lines").glob("asd_*.tsv")):
        for r in read_tsv(p):
            x = fnum(r["obs_wl_allvac(nm)"])
            if x is None:
                x = fnum(r["ritz_wl_allvac(nm)"])
            if x is None:
                n_band["no wavelength"] += 1
                continue
            for a_, b_ in bands:
                if a_ <= x < b_:
                    n_band[(a_, b_)] += 1
            el = r["element"]
            lo[el] = min(lo.get(el, x), x)
            hi[el] = max(hi.get(el, x), x)
    if not lo:
        return "(no lines)"
    out = [f"All-vacuum wavelengths span **{min(lo.values()):.4g} nm ({min(lo, key=lo.get)}) to "
           f"{max(hi.values()):.6g} nm ({max(hi, key=hi.get)})**; the existing `nist_asd/` stopped at 190-950 nm. "
           "Lines per all-vacuum band (obs, else Ritz):\n", "| band (nm) | lines |\n|---|---|"]
    for a_, b_ in bands:
        label = f"{a_:g}-{b_:g}" if b_ < 1e90 else f">{a_:g}"
        out.append(f"| {label} | {n_band[(a_, b_)]:,} |")
    if n_band["no wavelength"]:
        out.append(f"| no wavelength (energy-only rows) | {n_band['no wavelength']:,} |")
    huge = sorted(((hi[e], e) for e in hi if hi[e] > 1e5), reverse=True)[:6]
    out.append("\nElements with lines beyond 100 um (all-vacuum nm): "
               + ", ".join(f"{e} {w:.4g}" for w, e in huge) + " (high-n Rydberg/radio lines, mostly H).")
    out.append("\nPer-element min/max are not tabulated; read them from the `lines/` files.")
    return "\n".join(out)


def validation_text(v):
    L = []
    a = L.append
    cov = v.get("vs_nist_asd", {})
    a("### Coverage of the current `nist_asd/` export (190-950 nm, NIST air convention, +/-0.001 nm, same element and stage)\n")
    a("| element | old lines | present | missing |\n|---|---|---|---|")
    to = tp = 0
    for el, c in cov.items():
        a(f"| {el} | {c['old_lines']} | {c['present']} | {c['n_missing']} |")
        to += c["old_lines"]
        tp += c["present"]
    if to:
        a(f"\nTotal: {tp:,} of {to:,} ({100 * tp / to:.2f} %).")
    for el, c in cov.items():
        if c["n_missing"]:
            a(f"- {el} first misses (element, stage, wavelengths): {c['missing'][:5]}")
    hb = v.get("vs_handbook_new_lines")
    if hb:
        a("\n### Coverage of `nist_handbook/new_lines.tsv` (+/-0.01 nm, same element and stage; match on the "
          "handbook's printed value in the new file's printed column, OR its vacuum value in the all-vacuum column)\n")
        a("| group | lines | covered | covered via printed convention alone |\n|---|---|---|---|")
        for g, c in hb["groups"].items():
            a(f"| {g} | {c['n']} | {c['covered']} | {c['covered_printed_convention']} |")
        a(f"\nIn-window absences now covered: {hb.get('absent_now_covered') or 'none'}. Rows with no stage in the "
          "handbook (28) are matched against stages I-III of their element.")
        a("\nBy handbook `miss_reason`:\n")
        a("| miss_reason | lines | covered | stage<=III | stage<=III covered |\n|---|---|---|---|---|")
        for k, c in sorted(hb["by_miss_reason"].items()):
            a(f"| {k or '(blank)'} | {c['n']} | {c['covered']} | {c['stage_le3']} | {c['stage_le3_covered']} |")
    a("\n### Known lines\n")
    for k, hits in v.get("known_lines", {}).items():
        a(f"- {k}: {hits if hits else 'NOT FOUND'}")
    for sp, c in v.get("known_ie", {}).items():
        a(f"- IE {sp}: {c['got_eV']} eV ({c['cm-1']} cm-1), expected {c['expected_eV']} eV: {'OK' if c['ok'] else 'MISMATCH'}")
    a("\n### Structure\n")
    a(f"- Files with header count != 1: {v.get('files_with_header_count_not_1') or 'none'}.")
    a(f"- Files with exact duplicate rows: {v.get('files_with_duplicate_rows') or 'none'}.")
    cv = v.get("computed_vac_vs_asd_vac")
    if cv:
        a("\n### Computed all-vacuum column vs ASD's own `show_av=3` output (air-segment values only)\n")
        a("| element | air values compared | within 0.5 last digit | within 1 last digit | max diff (last digits) | misaligned rows |\n|---|---|---|---|---|---|")
        for el, c in cv.items():
            if "error" in c:
                a(f"| {el} | {c['error']} | | | | |")
            else:
                a(f"| {el} | {c['air_values_compared']} | {c['within_half_last_digit']} | "
                  f"{c['within_one_last_digit']} | {c['max_diff_in_last_digits']} | {c['misaligned_rows']} |")
        a("\n\"Last digit\" is the last decimal of the coarser of the two printed values (ASD sometimes prints the air value with fewer decimals than its own vacuum value). A difference of one unit is "
          "expected: ASD converts the unrounded Ritz/observed energy, this column converts the rounded printed air "
          "value, so the all-vacuum column is good to about +/-1 unit of the air value's last printed digit "
          "(e.g. Li I Ritz 1680.9 nm air -> 1681.4 here, 1681.3 from ASD; uncertainty printed 1.4 nm).")
    return "\n".join(L)


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------


def rebuild(root, validate_outputs=True):
    line_counts, line_details = build_lines(root)
    level_counts, level_nodata = build_levels(root)
    ie_info = build_ie(root)
    val = validate(root) if validate_outputs else {}
    (root / "MANIFEST.md").write_text(
        build_manifest(root, line_counts, line_details, level_counts, level_nodata, ie_info, val),
        encoding="utf-8")
    (root / "validation.json").write_text(json.dumps(val, indent=1, default=str), encoding="utf-8")
    n_lines = sum(sum(c.values()) for c in line_counts.values())
    print(f"built: {len(line_counts)} line files / {n_lines:,} lines; {len(level_counts)} level files / "
          f"{sum(level_counts.values()):,} levels; IE {ie_info}")
    return val


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download missing raw responses first")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--delay", type=float, default=MIN_DELAY, help="seconds between requests (>= 1.5)")
    ap.add_argument("--only", help="comma-separated element symbols (testing)")
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args(argv)
    only = set(args.only.split(",")) if args.only else None
    if args.fetch:
        fetch_all(args.root, args.delay, only)
    rebuild(args.root, not args.no_validate)


if __name__ == "__main__":
    main()
