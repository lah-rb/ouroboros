#!/usr/bin/env python3
"""NIST X-ray Transition Energies Database (SRD 128) -> TSV.

Stdlib only.  Default run parses ~/corpora/mineral-refs/nist_xray/raw/ and
writes xray_transitions.tsv; `--fetch` re-downloads (per-element tab-delimited
CGI downloads, one request at a time, >=1.2 s apart).  The CGI refuses
element=All & trans=All, so the fetch is per element (Z=10..100).
"""
import argparse, html, os, re, sys, time, urllib.request, urllib.parse

ROOT = os.path.expanduser("~/corpora/mineral-refs/nist_xray")
RAW = os.path.join(ROOT, "raw")
OUT = os.path.join(ROOT, "xray_transitions.tsv")
BASE = "https://physics.nist.gov/cgi-bin/XrayTrans/search.pl"
FORM = "https://physics.nist.gov/PhysRefData/XrayTrans/Html/search.html"
UA = "ouroboros-research-refs/1.0 (single-user academic research)"
HC_EV_NM = 1239.841984  # h*c in eV*nm

COLS = ["Z", "element", "transition_iupac", "transition_siegbahn", "type", "series",
        "energy_theory_ev", "unc_theory_ev", "energy_direct_ev", "unc_direct_ev",
        "energy_combined_ev", "unc_combined_ev", "energy_vapor_ev", "unc_vapor_ev",
        "blend", "ref", "mass_number", "energy_recommended_ev", "recommended_source",
        "wavelength_nm"]

OPT_RE = re.compile(r'<option value="([^"]+)">([^<\n]*)')


def form_options(text):
    """Return (elements [(sym, Z, name)], trans {code: siegbahn_label})."""
    els, trans = [], {}
    sel = re.split(r'<select name="trans"', text, maxsplit=1)
    for sym, label in OPT_RE.findall(sel[0]):
        m = re.match(r"(\d+) (.+) \((\w+)\)", label.strip())
        if m:
            els.append((sym, int(m.group(1)), m.group(2)))
    if len(sel) > 1:
        body = sel[1].split("</select>")[0]
        for code, label in OPT_RE.findall(body):
            m = re.match(r"\S+ \((.+)\)", label.strip())
            if m:
                trans[code] = m.group(1)
    return els, trans


def iupac(code):
    """'KL3' -> 'K-L3'; 'L1M2' -> 'L1-M2'; 'K edge' -> 'K edge'."""
    code = code.strip()
    if code.endswith("edge"):
        return code
    m = re.match(r"([KLMN]\d?)([KLMNOP]\d*)$", code)
    return f"{m.group(1)}-{m.group(2)}" if m else code


def siegbahn_name(label):
    """'Kalpha1' -> 'Kα1'; 'Kbeta5 II' -> 'Kβ5 II'."""
    return label.replace("alpha", "α").replace("beta", "β").replace("gamma", "γ").replace("eta", "η") \
        if label else ""


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def parse_tab(text, trans_map, z_of):
    """Parse one per-element tab download into row dicts."""
    rows, header = [], None
    for line in text.splitlines():
        if line.startswith("Ele.\t"):
            header = line.split("\t")
            continue
        if header is None or not line.strip():
            continue
        f = line.split("\t")
        f += [""] * (len(header) - len(f))
        # header-driven: older/lighter files (Ne..) omit the Combined/Vapor columns
        names = ["Ele", "A", "Trans"]
        if "Combined (eV)" in header:
            names += ["theory", "utheory", "direct", "udirect", "comb", "ucomb", "vap", "uvap", "blend", "ref"]
        else:
            names += ["theory", "utheory", "direct", "udirect", "blend", "ref"]
        d = dict(zip(names, f))
        sym, a, tr = d["Ele"], d["A"], d["Trans"]
        theory, utheory, direct, udirect = d["theory"], d["utheory"], d["direct"], d["udirect"]
        comb, ucomb, vap, uvap = (d.get(k, "") for k in ("comb", "ucomb", "vap", "uvap"))
        blend, ref = d["blend"], d["ref"]
        edge = tr.endswith("edge")
        # recommended energy: combined > direct > theory (edge: combined > theory)
        if comb:
            rec, src = comb, "combined"
        elif direct and not edge:
            rec, src = direct, "direct"
        elif theory:
            rec, src = theory, "theory"
        else:
            rec, src = "", ""
        e = fnum(rec)
        rows.append({
            "Z": z_of.get(sym, ""), "element": sym, "transition_iupac": iupac(tr),
            "transition_siegbahn": siegbahn_name(trans_map.get(tr.replace(" ", ""), "")),
            "type": "absorption_edge" if edge else "emission_line",
            "series": tr[0],
            "energy_theory_ev": theory, "unc_theory_ev": utheory,
            "energy_direct_ev": direct, "unc_direct_ev": udirect,
            "energy_combined_ev": comb, "unc_combined_ev": ucomb,
            "energy_vapor_ev": vap, "unc_vapor_ev": uvap,
            "blend": blend, "ref": ref, "mass_number": a,
            "energy_recommended_ev": rec, "recommended_source": src,
            "wavelength_nm": f"{HC_EV_NM / e:.6f}" if e else "",
        })
    return rows


def parse_all(raw=RAW):
    els, trans = form_options(open(os.path.join(raw, "search.html"), encoding="latin-1").read())
    z_of = {s: z for s, z, _ in els}
    rows = []
    for sym, z, _ in sorted(els, key=lambda x: x[1]):
        p = os.path.join(raw, "tab", f"{sym}.txt")
        if not os.path.exists(p):
            print(f"missing raw for {sym}", file=sys.stderr)
            continue
        rows += parse_tab(open(p, encoding="utf-8", errors="replace").read(), trans, z_of)
    return rows


def write_tsv(rows, out=OUT):
    with open(out, "w", encoding="utf-8", newline="") as fh:
        fh.write("\t".join(COLS) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in COLS) + "\n")


def get(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as fh:
        fh.write(data)
    return data


def fetch():
    data = get(FORM, os.path.join(RAW, "search.html"))
    time.sleep(1.2)
    els, _ = form_options(data.decode("latin-1"))
    for sym, z, _ in els:
        q = urllib.parse.urlencode({"download": "tab", "element": sym, "trans": "All",
                                    "lower": "", "upper": "", "units": "eV"})
        get(f"{BASE}?{q}", os.path.join(RAW, "tab", f"{sym}.txt"))
        print("fetched", sym, flush=True)
        time.sleep(1.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="re-download raw responses first")
    a = ap.parse_args()
    if a.fetch:
        fetch()
    rows = parse_all()
    write_tsv(rows)
    print(f"{len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
