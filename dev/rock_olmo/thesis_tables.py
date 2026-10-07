#!/usr/bin/env python3
"""Curated thesis tables -> page-image-validated reference datasets.

WHY (operator ruling 2026-10-07, split handling of the oversize theses). Two
oversize theses went to the corpus as text and their data tables to
mineral-refs/_dataset_staging. The tables worth stating as reference facts
become two datasets here; the rest stay staged.

  sc_mantle_stats  M. Chassé (2017), Appendix B: distribution statistics of Sc
                   in rock-forming minerals, lithotypes, garnet classes and
                   mantle-derived melts (GEMOC-CCFS + GEOROC compilation), and
                   modal olivine/pyroxene/garnet by lithotype (B.1, B.4, B.10,
                   B.14).
  khao_wong_slag   T. O. Pryce (2009), ch. 5/6/8: SEM-EDS phase analyses of
                   prehistoric copper-smelting slag, slag-skins and crucible
                   slag from Non Pa Wai and Nil Kham Haeng (Khao Wong Prachan
                   Valley, central Thailand) and their bulk [P]ED-XRF means.

VALIDATION. OCR'd table headers and columns fail often and invisibly (the
dropped-first-header fault), so every printed cell is read independently:
  A  the OCR (paddle) html the corpus copy carries;
  B  an Opus agent reading the 200-dpi page image, blind to A;
  C  a second blind agent reading, for tables or rows A cannot check
     (degenerate OCR loops, merged or missing cells);
  R  an image ruling where the readings disagree.
A cell is VALIDATED when two independent readings agree (A=B, B=C) or it
was ruled (R). Every cell keeps its status in cells.tsv; an unvalidated cell
never becomes a fact. Values stay EXACTLY as printed (no recomputation: the
source's own inconsistencies are listed in the MANIFEST, not corrected).

    python dev/rock_olmo/thesis_tables.py stage --work ~/tmp/ref_tables   # copy readings in
    python dev/rock_olmo/thesis_tables.py build                          # resolve + write

Outputs per dataset (~/corpora/mineral-refs/<name>/): tables/<table>.tsv,
cells.tsv, reference_facts.jsonl (read by facts.curated_table_facts),
MANIFEST.md, validation/ (pages, readings, rulings). Standard library only.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import difflib
import glob
import hashlib
import json
import os
import re
import shutil

REF = os.path.expanduser("~/corpora/mineral-refs")
DOCS = os.path.expanduser("~/corpora/ouroboros-spectra")
SELF = "dev/rock_olmo/thesis_tables.py"

SC_SRC = "the GEMOC–CCFS and GEOROC compilation of Chassé (2017)"
NPW = ("Non Pa Wai", "NPW3/MeP2, Khao Wong Prachan Valley, central Thailand")
NKH = ("Nil Kham Haeng", "NKH3/MeP3, Khao Wong Prachan Valley, central Thailand")
SLAG = "prehistoric copper-smelting slag"
SKIN = "slag-skins of prehistoric copper-smelting ceramics"
CRUC = "slag on prehistoric copper-smelting crucibles"

DATASETS = {
    "sc_mantle_stats": {
        "prefix": "sc",
        "paper_key": "title_processus_géochimiques_et_cristallochimiques_d_enrichissement_en_scandium_depuis",
        "citation": "M. Chassé (2017), Processus géochimiques et cristallochimiques d'enrichissement en "
        "scandium depuis le manteau jusqu'aux latérites (PhD thesis, Université Pierre et Marie Curie), "
        "Appendix B",
        "tables": ("B.1", "B.4", "B.10", "B.14"),
    },
    "khao_wong_slag": {
        "prefix": "cu",
        "paper_key": "title_prehistoric_copper_production_and_technological_reproduction__in_the_khao_wong_p",
        "citation": "T. O. Pryce (2009), Prehistoric copper production and technological reproduction in "
        "the Khao Wong Prachan Valley of central Thailand (PhD thesis, UCL Institute of Archaeology)",
        "tables": ("5.10", "5.11", "5.16", "5.17", "5.18", "5.19", "5.20", "5.21", "6.9", "6.10",
                   "6.11", "6.12", "6.17", "6.18", "6.19", "6.20", "6.21", "6.22", "8.2"),
    },
}  # fmt: skip

#: copper tables -> phase facts: (phase, phase_desc, material, site, mean-row label)
CU_PHASES = {
    "5.10": ("glass", "glass phases", CRUC, NPW, "mean"),
    "5.11": ("slag matrix", "slag matrices", CRUC, NPW, "NPWTC mean"),
    "5.16": ("olivine", "olivine crystals", SLAG, NPW, "mean"),
    "5.17": ("magnetite spinel", "magnetite spinel crystals", SLAG, NPW, "mean"),
    "5.18": ("residual magnetite", "residual magnetite inclusions", SLAG, NPW, "mean"),
    "5.19": ("glass", "glass phases", SLAG, NPW, "mean"),
    "5.20": ("prills", "copper and matte prills", SLAG, NPW, "mean"),
    "5.21": ("slag matrix", "slag matrices", SLAG, NPW, "NPWMS mean"),
    "6.9": ("olivine", "olivine crystals", SKIN, NKH, "mean"),
    "6.10": ("magnetite", "magnetite crystals", SKIN, NKH, "mean"),
    "6.11": ("glass", "glass phases", SKIN, NKH, "mean"),
    "6.12": ("slag matrix", "slag matrices", SKIN, NKH, "NKHTC mean"),
    "6.17": ("olivine", "olivine crystals", SLAG, NKH, "mean"),
    "6.18": ("magnetite spinel", "magnetite spinel crystals", SLAG, NKH, "mean"),
    "6.19": ("residual magnetite", "residual magnetite phases", SLAG, NKH, "mean"),
    "6.20": ("glass", "slag glass", SLAG, NKH, "mean"),
    "6.21": ("prills", "copper and matte prills", SLAG, NKH, "mean"),
    "6.22": ("slag matrix", "slag matrices", SLAG, NKH, "NKHMS mean"),
}  # fmt: skip

SC_MINERALS = {"Alkali-feldspar", "Plagioclase", "Olivine", "Mica", "Orthopyroxene",
               "Amphibole", "Clinopyroxene", "Garnet"}  # fmt: skip
SC_MELTS = {"MORB": "mid-ocean-ridge basalts (MORB)", "OIB": "ocean-island basalts (OIB)",
            "Boninites": "boninites", "Komatiites": "komatiites"}  # fmt: skip
STAT_COLS = {"n": "Num. Obs.", "min": "Min", "p1": "1 %", "p5": "5 %", "p10": "10 %",
             "q1": "25 %", "median": "Median", "mean": "Mean", "q3": "75 %", "p90": "90 %",
             "p95": "95 %", "p99": "99 %", "max": "Max", "sd": "Std. Dev."}  # fmt: skip
MIN_N = 5  # a "distribution" of fewer observations is not stated as a fact


# ------------------------------------------------------------- comparison
def norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def norm_cell(s: str) -> str:
    s = s.strip().replace("−", "-").replace("–", "-").replace(" ", "")
    return re.sub(r"\$|\\text\{|\}|\{|_", "", s).rstrip("?")


def _cell_matches(b_vals: list[str], a_vals: list[str]) -> list[bool]:
    """Per B cell: does an in-order matching block of A cover it? Empty cells
    are layout (OCR drops them) and count as matched when the row matches."""
    bn, an = [norm_cell(x) for x in b_vals], [norm_cell(x) for x in a_vals]
    bi = [j for j, x in enumerate(bn) if x]
    ai = [j for j, x in enumerate(an) if x]
    ok = [False] * len(b_vals)
    sm = difflib.SequenceMatcher(
        a=[bn[j] for j in bi], b=[an[j] for j in ai], autojunk=False
    )
    for blk in sm.get_matching_blocks():
        for j in range(blk.a, blk.a + blk.size):
            ok[bi[j]] = True
    if all(ok[j] for j in bi):
        for j, x in enumerate(bn):
            if not x:
                ok[j] = True
    return ok


def align(b_rows: list[list[str]], other: list[list[str]]) -> list[int | None]:
    """Index into `other` for each B row: by label (k-th occurrence), else by
    the closest value sequence (an OCR misspelled label, a merged label cell)."""
    index = collections.defaultdict(list)
    for i, r in enumerate(other):
        if r:
            index[norm_label(r[0])].append(i)
    used: set[int] = set()
    out: list[int | None] = []
    for br in b_rows:
        cands = [i for i in index.get(norm_label(br[0]), []) if i not in used]
        if not cands:
            bv = [norm_cell(x) for x in br[1:] if norm_cell(x)]
            best, score = None, 0.0
            for i, r in enumerate(other):
                if i in used or not r:
                    continue
                av = [norm_cell(x) for x in r if norm_cell(x)]
                sc = difflib.SequenceMatcher(a=bv, b=av, autojunk=False).ratio()
                if sc > score:
                    best, score = i, sc
            cands = [best] if best is not None and score >= 0.85 else []
        out.append(cands[0] if cands else None)
        if cands:
            used.add(cands[0])
    return out


def resolve(
    b: dict, a_grid: list[list[str]], c: dict | None, rulings: list[dict]
) -> list[list[dict]]:
    """Per printed cell (label included): value + status (A=B / B=C / R / single)."""
    rule = {(r["row"], r["column"]): r for r in rulings}
    a_idx = align(b["rows"], a_grid)
    c_idx = align(b["rows"], c["rows"]) if c else [None] * len(b["rows"])
    cols = b["columns"]
    out = []
    for ri, br in enumerate(b["rows"]):
        ar = a_grid[a_idx[ri]] if a_idx[ri] is not None else None
        cr = c["rows"][c_idx[ri]] if c_idx[ri] is not None else None
        a_ok = _cell_matches(br[1:], ar[1:]) if ar else [False] * (len(br) - 1)
        c_ok = (
            [norm_cell(x) == norm_cell(y) for x, y in zip(br[1:], cr[1:])]
            if cr and len(cr) == len(br) else [False] * (len(br) - 1)
        )  # fmt: skip
        row = []
        for ci, val in enumerate(br):
            r = rule.get((ri, cols[ci]))
            if r:
                row.append(
                    {"value": r["value"], "status": "R", "note": r.get("note", "")}
                )
                continue
            if ci == 0:  # the label: the OCR label, or the second reading's
                st = ("A=B" if ar and norm_label(ar[0]) == norm_label(val)
                      else "B=C" if cr and norm_label(cr[0]) == norm_label(val) else "single")  # fmt: skip
            else:
                st = "A=B" if a_ok[ci - 1] else ("B=C" if c_ok[ci - 1] else "single")
            row.append(
                {"value": val.rstrip("?") if st != "single" else val, "status": st}
            )
        out.append(row)
    return out


# ------------------------------------------------------------------ facts
def _stats(cols: list[str], row: list[dict]) -> dict | None:
    by = {c: cell for c, cell in zip(cols, row)}
    out = {}
    for key, col in STAT_COLS.items():
        cell = by.get(col)
        if cell is None:
            continue
        if cell["status"] == "single":
            return None
        out[key] = cell["value"]
    return out


def sc_facts(tables: dict, meta: dict) -> tuple[list[dict], list[str]]:
    facts, skipped = [], []
    base = {"element": "Sc", "element_name": "scandium", "unit": "ppm",
            "source_phrase": SC_SRC, "citation": "Chassé (2017)"}  # fmt: skip

    def emit(kind, fid, species, payload, table, label):
        facts.append({"fact_id": fid, "kind": kind, "species": species, "formula": "",
                      "payload": payload, "source": "sc_mantle_stats",
                      "provenance": {"table": table, "row": label, **meta[table]}})  # fmt: skip

    for table in ("B.1", "B.4", "B.14"):
        cols, rows = tables[table]["columns"], tables[table]["cells"]
        block = 1
        for i, row in enumerate(rows):
            label = row[0]["value"]
            if table == "B.4":
                block = 1 if i < 8 else (2 if re.fullmatch(r"G\d+", label) else 3)
            st = _stats(cols, row)
            if st is None or row[0]["status"] == "single":
                skipped.append(f"{table} {label}: unvalidated cell")
                continue
            if not st["n"].isdigit() or int(st["n"]) < MIN_N:
                skipped.append(f"{table} {label}: n = {st['n']} < {MIN_N}")
                continue
            if table == "B.1":
                host = label.lower()
                ctx = (
                    " from mostly mafic and ultramafic xenoliths"
                    if label in SC_MINERALS
                    else ""
                )
            elif table == "B.14":
                host, ctx = SC_MELTS.get(label, label.lower()), ""
            elif block == 1:
                host = {
                    "Xenocryst": "garnet xenocrysts",
                    "Megacryst": "garnet megacrysts",
                }.get(label, f"garnet from {label.lower()} host rocks")
                ctx = ""
            elif block == 2:
                host, ctx = (
                    f"{label} garnets",
                    " of the Grütter et al. (2004) classification",
                )
            else:
                name = {"Group A ecl.": "Group A eclogitic", "Group B ecl.": "Group B eclogitic",
                        "Group C ecl.": "Group C eclogitic", "Lherzolite": "lherzolitic",
                        "Harzburgite": "harzburgitic"}.get(label, label.lower())  # fmt: skip
                host, ctx = f"{name} garnets", " of the Schulze (2003) classification"
            fid = f"trace:sc_mantle_stats:{table}:{norm_label(label)}:{i}"
            emit(
                "trace_content",
                fid,
                label,
                {**base, "host": host, "host_ctx": ctx, **st},
                table,
                label,
            )
    cols, rows = tables["B.10"]["columns"], tables["B.10"]["cells"]
    seen = set()
    for i, row in enumerate(rows):
        rock, mineral = row[0]["value"], row[1]["value"]
        key = (rock, mineral)
        if key in seen:  # the printed duplicate (Clinopyroxenite/Orthopyroxene twice)
            skipped.append(f"B.10 {rock}/{mineral}: printed twice, second skipped")
            continue
        seen.add(key)
        st = _stats(cols, row)
        if st is None or row[0]["status"] == "single" or row[1]["status"] == "single":
            skipped.append(f"B.10 {rock}/{mineral}: unvalidated cell")
            continue
        if not st["n"].isdigit() or int(st["n"]) < MIN_N:
            skipped.append(f"B.10 {rock}/{mineral}: n = {st['n']} < {MIN_N}")
            continue
        payload = {"mineral": mineral.lower(), "rock": rock.lower(), "unit": "wt%", "n_unit": "samples",
                   "source_phrase": SC_SRC, "citation": "Chassé (2017)", **st}  # fmt: skip
        emit("modal_content", f"modal:sc_mantle_stats:B.10:{norm_label(rock)}:{norm_label(mineral)}",
             mineral, payload, "B.10", f"{rock}/{mineral}")  # fmt: skip
    return facts, skipped


def _component(col: str) -> tuple[str, str] | None:
    m = re.fullmatch(r"(\S+) (wt%|ppm)", col)
    if not m or m.group(1) in ("Total",):
        return None
    return m.group(1), m.group(2)


def _composition(cols: list[str], row: list[dict]) -> list[list[str]] | None:
    comp = []
    for col, cell in zip(cols[1:], row[1:]):
        c = _component(col)
        if not c or c[1] != "wt%":
            continue
        if cell["status"] == "single":
            return None
        v = cell["value"]
        try:
            x = float(v)
        except ValueError:
            continue  # n.a / n.d / empty
        if x > 0:
            comp.append([c[0], v, x])
    comp.sort(key=lambda t: -t[2])
    return [[c, v] for c, v, _ in comp]


def cu_facts(tables: dict, meta: dict) -> tuple[list[dict], list[str]]:
    facts, skipped = [], []

    def add(
        table, phase, desc, material, site, comp, n, n_unit, method, basis, row_label
    ):
        facts.append({
            "fact_id": f"phase:khao_wong_slag:{table}:{norm_label(row_label)}",
            "kind": "phase_composition", "species": phase[0].upper() + phase[1:], "formula": "",
            "payload": {"phase": phase, "phase_desc": desc, "material": material, "site": site[0],
                        "site_ctx": site[1], "method": method, "citation": "Pryce (2009)",
                        "comp": comp, "unit": "wt%", "basis": basis, "n": n, "n_unit": n_unit},
            "source": "khao_wong_slag",
            "provenance": {"table": table, "row": row_label, **meta[table]},
        })  # fmt: skip

    for table, (phase, desc, material, site, mean_label) in CU_PHASES.items():
        t = tables[table]
        cols, rows = t["columns"], t["cells"]
        labels = [r[0]["value"] for r in rows]
        if mean_label not in labels:
            skipped.append(f"{table}: no '{mean_label}' row")
            continue
        mrow = rows[labels.index(mean_label)]
        comp = _composition(cols, mrow)
        if not comp:
            skipped.append(f"{table}: mean row has an unvalidated cell")
            continue
        spectra = [l for l in labels if re.search(r"spectrum \d", l)]
        if spectra:
            n = str(len({l.split(" spectrum")[0] for l in spectra}))
            n_unit = f"samples, {len(spectra)} spectra"
        else:
            sample = [
                l
                for l in labels[: labels.index(mean_label)]
                if l and not re.search(r"mean|std|CV", l)
            ]
            n, n_unit = str(len(sample)), "samples" if len(sample) != 1 else "sample"
        basis = "normalised" if "normalis" in t["caption"] else ""  # the caption says
        add(
            table,
            phase,
            desc,
            material,
            site,
            comp,
            n,
            n_unit,
            "SEM-EDS",
            basis,
            mean_label,
        )
    t = tables["8.2"]
    cols, rows = t["columns"], t["cells"]
    site = None
    for row in rows:
        label = row[0]["value"]
        if label == "Non Pa Wai":
            site = NPW
        elif label == "Nil Kham Haeng":
            site = NKH
        elif label == "mean" and site:
            comp = _composition(cols, row)
            if not comp:
                skipped.append(f"8.2 {site[0]}: mean row has an unvalidated cell")
                continue
            # 8.2 prints no sample count: the tail reads only the basis
            add("8.2", "bulk slag", "bulk samples", SLAG, site, comp, "", "", "ED-XRF",
                "normalised", f"{site[0]} mean")  # fmt: skip
            facts[-1]["payload"]["rel"] = "of"
    return facts, skipped


#: what the readers found in the PRINTED tables (two independent readers
#: each; kept as printed -- the facts use mean rows' components only, never
#: totals, ratios or CVs) and what the OCR got wrong
QUIRKS = {
    "sc_mantle_stats": [
        "B.1: mean above the 75th percentile for alkali-feldspar, dunite, harzburgite and granite "
        "(skewed distributions; as printed).",
        "B.4: Group C eclogitic garnets n = 1 (Std. Dev. and Rel. Std. Dev. printed NA; no fact). "
        "Megacryst, Lherzolite and Harzburgite appear in two blocks with different values: the "
        "host-rock block and the Schulze (2003) block.",
        "B.10: 'Clinopyroxenite / Orthopyroxene' is printed twice with identical values (the second "
        "presumably meant Clinopyroxene; skipped, not guessed). Wehrlite/Orthopyroxene mean 1.8 above "
        "its 75th percentile 0.6. 'Median' and 'Mean' print run together over two columns.",
        "B.14: MORB median 42 above its mean 39; OIB max 277 against a 99th percentile of 53; "
        "Rel. Std. Dev. 0 on all four rows.",
        "OCR faults caught: B.1 header split ('Num.' / 'Obs.') and one duplicated cell per row; "
        "B.14 Rel. Std. Dev. column dropped; B.10 'Garnet peridotite' OCR'd 'Garnet peroxiditate'.",
    ],
    "khao_wong_slag": [
        "5.11: NPWTC3 mean Total 84.7 against spectra averaging ~83.2.",
        "5.18: CuO mean 0.2 with std dev and CV printed n.a.",
        "5.19: mean Total 99.1 against sample totals near 80; its NPWMS18 row nearly repeats NPWMS18 "
        "of the olivine table 5.16 (possibly one analysis reused). Caption does not say normalised.",
        "5.20: Fe CV printed 71 % (the text says 85 %). Caption does not say normalised.",
        "5.21: NPWMS3 spectrum 2 Total 100.1 against 90.5 / 93.7; inter-sample ZnO CV printed n.a.",
        "6.11: mean Total 98.8 against sample totals ~80.4.",
        "6.12: 'NHKTC4/5/6 spectrum 1' (for NKHTC) and CV rows labelled 'NPWTC8/5/6 CV' (they belong "
        "to NKHTC4/5/6); NKHTC6 mean MnO n.a although its spectra read 0.5-0.6.",
        "6.22: CV rows labelled 'NPWMS8/5/6 CV' under the NKHMS groups; NKHMS7 mean MgO 0.7 vs rows "
        "~0.63, NKHMS4 mean P2O5 0.5 vs ~0.43, NKHMS18 K2O std dev 0.0 with CV 7 %.",
        "8.2: caption 'from MeP2 and MeP2 contexts' (MeP2 and MeP3 meant); the Cu column is printed "
        "'Cu wt%' (not CuO); some CV cells and headers print run together (split by column position).",
        "OCR faults caught: 5.11 is a degenerate loop (every row the same junk); 5.21, 6.12, 6.19, "
        "6.21, 6.22 and 8.2 lost or misaligned rows -- these were validated by a second blind reading.",
    ],
}


def write_manifest(name: str, summary: dict, tables: dict) -> None:
    ds = DATASETS[name]
    st = summary["status"]
    lines = [
        f"# {name} -- validated thesis tables (built {datetime.date.today()})",
        "",
        f"Generated by `{SELF}` (stdlib only). Rerun: `python {SELF} build` regenerates every file "
        "here from `validation/`.",
        "",
        "## Source",
        "",
        f"- {ds['citation']}.",
        f"- Corpus record `{ds['paper_key']}` (the thesis text is in the training corpus with these "
        "tables cut out; operator ruling 2026-10-07, split handling).",
        f"- PDF sha256 `{summary['source_pdf_sha256']}`; the page renders read are in "
        "`validation/pages/`.",
        "",
        "## Files",
        "",
        "| file | contents |",
        "|---|---|",
        "| tables/<table>.tsv | each table, every cell EXACTLY as printed (header = printed columns) |",
        "| cells.tsv | every cell with its validation status |",
        "| reference_facts.jsonl | the facts (dev/rock_olmo/facts.py `curated_table_facts`) |",
        "| validation/ | reading A (OCR grids), B and C (blind agent readings), rulings, page renders |",
        "| build_summary.json | counts, skipped facts |",
        "",
        "## Tables",
        "",
        "| table | rows | caption |",
        "|---|---|---|",
    ]
    for t, d in tables.items():
        lines.append(f"| {t} | {len(d['cells'])} | {d['caption'][:150]} |")
    lines += [
        "",
        "## Validation",
        "",
        "Every printed cell was read independently twice: A = the OCR (paddle) html of the corpus "
        "copy, B = an Opus agent reading the 200-dpi page image blind to A, and C = a second blind "
        "agent reading wherever A could not check a row. A cell is validated when two readings "
        "agree; disagreements are ruled from the image (R).",
        "",
        f"- cells: {summary['cells']} -- A=B {st.get('A=B', 0)}, B=C {st.get('B=C', 0)}, "
        f"ruled {st.get('R', 0)}, unvalidated {st.get('single', 0)}",
        f"- facts: {summary['facts']} {json.dumps(summary['facts_by_kind'])} -- only validated "
        "cells become facts",
        "",
        "Not stated as facts: " + ("; ".join(summary["skipped"]) or "nothing") + ".",
        "",
        "## As printed (source quirks, kept)",
        "",
    ]
    lines += [f"- {q}" for q in QUIRKS[name]]
    with open(os.path.join(REF, name, "MANIFEST.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


# --------------------------------------------------------------- commands
def stage(work: str) -> None:
    """Copy one validation round (pages, readings A/B/C, rulings) in."""
    ocr = json.load(open(os.path.join(work, "ocr", "ocr_grids.json"), encoding="utf-8"))
    for name, ds in DATASETS.items():
        v = os.path.join(REF, name, "validation")
        for sub in ("pages", "reading_b", "reading_c"):
            os.makedirs(os.path.join(v, sub), exist_ok=True)
        p = ds["prefix"]
        for f in glob.glob(os.path.join(work, "pages", f"{p}_p*.png")):
            shutil.copy2(f, os.path.join(v, "pages"))
        for src, dst in (("readings", "reading_b"), ("readings2", "reading_c")):
            for f in glob.glob(os.path.join(work, src, f"{p}_*.json")):
                shutil.copy2(f, os.path.join(v, dst))
        grids = {k[len(p) + 1 :]: g for k, g in ocr.items() if k.startswith(p + "_")}
        json.dump(grids, open(os.path.join(v, "reading_a_ocr.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=0)  # fmt: skip
        rf = os.path.join(work, "rulings", f"{p}.json")
        if os.path.exists(rf):
            shutil.copy2(rf, os.path.join(v, "rulings.json"))
        print(f"staged {name}: {len(glob.glob(os.path.join(v, 'reading_b', '*.json')))} B, "
              f"{len(glob.glob(os.path.join(v, 'reading_c', '*.json')))} C")  # fmt: skip


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(name: str) -> dict:
    ds = DATASETS[name]
    root = os.path.join(REF, name)
    v = os.path.join(root, "validation")
    a = json.load(open(os.path.join(v, "reading_a_ocr.json"), encoding="utf-8"))
    rulings = json.load(open(os.path.join(v, "rulings.json"), encoding="utf-8")) if os.path.exists(
        os.path.join(v, "rulings.json")) else []  # fmt: skip
    tables, meta, counts = {}, {}, collections.Counter()
    os.makedirs(os.path.join(root, "tables"), exist_ok=True)
    cells_out = ["table\trow\trow_label\tcolumn\tvalue\tstatus"]
    for t in ds["tables"]:
        b = json.load(
            open(
                os.path.join(v, "reading_b", f"{ds['prefix']}_{t}.json"),
                encoding="utf-8",
            )
        )
        cp = os.path.join(v, "reading_c", f"{ds['prefix']}_{t}.json")
        c = json.load(open(cp, encoding="utf-8")) if os.path.exists(cp) else None
        cells = resolve(b, a.get(t, []), c, [r for r in rulings if r["table"] == t])
        tables[t] = {"columns": b["columns"], "cells": cells, "caption": b["caption"]}
        meta[t] = {"page_pdf": b["pages"], "page_printed": b.get("printed_page_numbers", []),
                   "paper_key": ds["paper_key"]}  # fmt: skip
        with open(
            os.path.join(root, "tables", f"{t}.tsv"), "w", encoding="utf-8"
        ) as fh:
            fh.write("\t".join(b["columns"]) + "\n")
            for row in cells:
                fh.write("\t".join(x["value"] for x in row) + "\n")
        for ri, row in enumerate(cells):
            for col, x in zip(b["columns"], row):
                counts[x["status"]] += 1
                cells_out.append(
                    f"{t}\t{ri}\t{row[0]['value']}\t{col}\t{x['value']}\t{x['status']}"
                )
    with open(os.path.join(root, "cells.tsv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(cells_out) + "\n")
    facts, skipped = (sc_facts if name == "sc_mantle_stats" else cu_facts)(tables, meta)
    with open(os.path.join(root, "reference_facts.jsonl"), "w", encoding="utf-8") as fh:
        for f in facts:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    pdf = os.path.join(DOCS, "pdfs", f"{ds['paper_key']}.pdf")
    summary = {"dataset": name, "tables": len(tables), "cells": sum(counts.values()),
               "status": dict(counts), "facts": len(facts),
               "facts_by_kind": dict(collections.Counter(f["kind"] for f in facts)),
               "skipped": skipped, "source_pdf_sha256": _sha(pdf) if os.path.exists(pdf) else ""}  # fmt: skip
    json.dump(
        summary,
        open(os.path.join(root, "build_summary.json"), "w"),
        indent=1,
        ensure_ascii=False,
    )
    write_manifest(name, summary, tables)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stage")
    s.add_argument("--work", required=True)
    sub.add_parser("build")
    a = ap.parse_args()
    if a.cmd == "stage":
        stage(os.path.expanduser(a.work))
        return 0
    for name in DATASETS:
        print(json.dumps(build(name), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
