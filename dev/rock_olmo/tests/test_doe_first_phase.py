"""doe_first_phase: the first-species reads by set from chain, matrix and shapes rows; the identification index; the
contrast table's arithmetic on recorded and computed sides."""

from __future__ import annotations

import doe_first_phase as D

STOP = "<|extra_id_0|>"


def test_the_chain_first_step_is_read_by_set():
    rows = [{"cond": "single", "sub": "exact·k6·rel", "gold_n": 1, "gold": ["Quartz"], "model_names": ["Quartz"]},
            {"cond": "single", "sub": "exact·k6·rel", "gold_n": 1, "gold": ["Calcite"], "model_names": ["Quartz"]},
            {"cond": "mixture", "sub": "raman+libs", "gold_n": 2, "gold": ["Quartz", "Calcite"], "model_names": ["Quartz", "Calcite"]},
            {"cond": "mixture", "sub": "raman+libs", "gold_n": 2, "gold": ["Quartz", "Calcite"], "model_names": []},
            {"cond": "real", "sub": "k8·rel", "gold_n": 1, "gold": ["Albite"], "model_names": ["Albite"]}]
    d = D.chain_first(rows)
    assert d["exact k6 singles"] == 50.0 and d["LIBS pairs"] == 50.0 and d["real k8"] == 100.0 and d["Raman pairs"] is None
    assert d["pooled"] == 60.0


def test_matrix_and_shapes_reads_and_the_index():
    m = [{"ask": "first", "cond": "single", "sub": "varied·rel", "n": 1, "ok": True}, {"ask": "first", "cond": "single", "sub": "varied·rel", "n": 1, "ok": False},
         {"ask": "second", "cond": "single", "sub": "varied·rel", "n": 1, "ok": True}, {"ask": "first", "cond": "modality", "sub": "both", "n": 1, "ok": True}]
    d = D.matrix_first(m)
    assert d["varied-rel singles"] == 50.0 and d["a single with LIBS"] == 100.0 and d["pooled"] == 100 * 2 / 3
    s = [{"step": "slot", "k": 1, "gold_stop": False, "cond": "real", "sub": "k4·rel", "n": 1, "ok": True}, {"step": "slot", "k": 2, "gold_stop": False, "cond": "real", "sub": "k4·rel", "n": 1, "ok": False},
         {"step": "clean_key", "ok": False}, {"step": "clean_key", "ok": True}]
    e = D.shapes_first(s)
    assert e["real k4"] == 100.0 and e["clean key"] == 50.0 and e["exact k6 singles"] is None
    assert D.ident_index({"exact k6 singles": 80, "varied-rel singles": 40, "real k8": 60}) == 60.0 and D.ident_index({}) is None


def test_the_contrast_table_reads_recorded_and_computed_sides():
    reads = {"p27b-s2a": {"exact k6 singles": 99.2, "varied-rel singles": 65.3, "real k8": 55.5, "real k6": 55.0, "real k4": 47.0, "Raman pairs": 71.1, "LIBS pairs": 70.9, "a single with LIBS": 87.0, "pooled": 67.4},
             "p28b-s2a": {"exact k6 singles": 91.7, "varied-rel singles": 53.7, "real k8": 48.0, "real k6": 41.5, "real k4": 29.0, "Raman pairs": 58.6, "LIBS pairs": 60.7, "a single with LIBS": 79.5, "pooled": 57.7}}
    L = D.contrasts(reads)
    line = next(l for l in L if "top-k training keys -> the floor, read on the mf2 sets" in l)
    assert "99 → 92 (-8)" in line and "56 → 48 (-8)" in line and "67.4 → 57.7 (-9.7)" in line  # 91.7 - 99.2 = -7.5 rounds half to even
    tile = next(l for l in L if "raw LIBS lines in the lookups" in l)
    assert "0 → 67 (+67)" in tile and "53 → 81 (+28)" in tile  # the §28c tiles, recorded
