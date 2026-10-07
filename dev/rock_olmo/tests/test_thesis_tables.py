"""thesis_tables: a cell is validated only by two agreeing readings; facts
come from validated mean rows, values as printed."""

import thesis_tables as tt

B = {
    "columns": ["", "MgO wt%", "FeO wt%", "SiO2 wt%", "Total wt%"],
    "rows": [
        ["S1", "1.3", "64.3", "27.6", "96.0"],
        ["S2", "0.6", "61.9", "31.2", "92.0"],
        ["mean", "1.0", "63.1", "29.4", ""],
    ],
}


def test_ocr_agreement_validates_and_a_duplicated_ocr_cell_is_tolerated():
    ocr = [["S1", "1.3", "1.3", "64.3", "27.6", "96.0"], ["S2", "0.6", "61.9", "31.2", "92.0"],
           ["mean", "1.0", "63.1", "29.4"]]  # fmt: skip
    cells = tt.resolve(B, ocr, None, [])
    assert {c["status"] for row in cells for c in row} == {"A=B"}


def test_a_disagreement_needs_the_second_reading_or_a_ruling():
    ocr = [["S1", "1.3", "64.8", "27.6", "96.0"], ["S2", "0.6", "61.9", "31.2", "92.0"],
           ["mean", "1.0", "63.1", "29.4"]]  # fmt: skip
    assert tt.resolve(B, ocr, None, [])[0][2]["status"] == "single"
    c = {"columns": B["columns"], "rows": [list(r) for r in B["rows"]]}
    assert tt.resolve(B, ocr, c, [])[0][2]["status"] == "B=C"
    c["rows"][0][2] = "64.5"
    ruled = tt.resolve(
        B, ocr, c, [{"table": "x", "row": 0, "column": "FeO wt%", "value": "64.3"}]
    )
    assert ruled[0][2] == {"value": "64.3", "status": "R", "note": ""}


def test_rows_align_by_values_when_the_ocr_misspells_the_label():
    ocr = [["Garnet peroxiditate", "1.3", "64.3", "27.6", "96.0"]]
    b = {
        "columns": B["columns"],
        "rows": [["Garnet peridotite", "1.3", "64.3", "27.6", "96.0"]],
    }
    row = tt.resolve(b, ocr, None, [])[0]
    assert row[0]["status"] == "single" and {c["status"] for c in row[1:]} == {"A=B"}


def test_composition_keeps_printed_strings_drops_totals_zeros_and_na():
    cols = ["", "MgO wt%", "Al2O3 wt%", "FeO wt%", "SO3 wt%", "Total wt%", "Zn ppm"]
    row = [
        {"value": v, "status": "A=B"}
        for v in ["mean", "1.40", "0.0", "62.6", "n.a", "96", "120"]
    ]
    assert tt._composition(cols, row) == [["FeO", "62.6"], ["MgO", "1.40"]]
    row[3]["status"] = "single"
    assert tt._composition(cols, row) is None


def test_sc_facts_skip_tiny_n_and_the_printed_duplicate():
    cols = ["Lithotype", "Mineral"] + list(tt.STAT_COLS.values())

    def r(rock, mineral, n):
        return [{"value": v, "status": "A=B"} for v in [rock, mineral, n] + ["1"] * 13]

    stat_cols = ["Host"] + list(tt.STAT_COLS.values())

    def s(label, n):
        return [{"value": v, "status": "A=B"} for v in [label, n] + ["2"] * 13]

    tables = {
        "B.1": {"columns": stat_cols, "cells": [s("Olivine", "1054")]},
        "B.4": {"columns": stat_cols, "cells": [s("Xenocryst", "10539")] + [s("x", "9")] * 7
                + [s("G10", "894"), s("Group C ecl.", "1")]},
        "B.14": {"columns": stat_cols, "cells": [s("MORB", "300")]},
        "B.10": {"columns": cols, "cells": [r("Dunite", "Olivine", "62"), r("Dunite", "Olivine", "62")]},
    }  # fmt: skip
    meta = {t: {} for t in tables}
    facts, skipped = tt.sc_facts(tables, meta)
    hosts = {f["payload"].get("host") for f in facts}
    assert (
        "G10 garnets" in hosts and "garnet xenocrysts" in hosts and "olivine" in hosts
    )
    assert any("Group C ecl." in x for x in skipped) and any(
        "printed twice" in x for x in skipped
    )
    assert sum(f["kind"] == "modal_content" for f in facts) == 1
