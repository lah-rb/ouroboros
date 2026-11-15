"""corpus_long (§31e, r61): the rows an added mixture keeps, the pairings owed, the dose arm, the quarters' shares."""

from __future__ import annotations

import collections
import json

import corpus_long as L


def test_an_added_mixture_keeps_its_names_and_assignments():
    rows = [{"kind": "x10:read", "stop": False}, {"kind": "x10:elslot", "stop": False}, {"kind": "x10:slot", "stop": False}, {"kind": "x10:elslot", "stop": True},
            {"kind": "x10:slot", "stop": True}, {"kind": "x10:assign", "stop": False}]  # fmt: skip
    assert [L.keep_row(r) for r in rows] == [False, True, True, False, False, True]


def test_the_pairings_owed_count_what_the_base_shows():
    units = {"u1": ("mix2", ("A", "B")), "u2": ("mix2", ("A", "C")), "u3": ("single", ("A",)), "u4": ("fact", ("A",)), "u5": ("mix3", ("A", "B", "C"))}
    base = L.base_pairings(units)
    assert base == collections.Counter({"A": 3, "B": 2, "C": 2})  # singles and facts are no pairing
    assert L.owed({"A": 500, "B": 2, "C": 1, "D": 4}, base) == {"A": 497, "B": 0, "C": 0, "D": 4}


def test_the_dose_arm_is_drawn_from_the_flat_tail():
    level = {f"T{i}": 3500 for i in range(5)} | {f"M{i:03d}": 1400 - i for i in range(400)} | {f"F{i:03d}": 505 for i in range(100)}
    tiered = {f"T{i}" for i in range(5)} | {"F000"}  # a tiered mineral never joins the arm, whatever its level
    lifted, held = L.dose_arm(level, tiered, n=10, tail=510, seed=7)
    assert (lifted, held) == L.dose_arm(level, tiered, n=10, tail=510, seed=7) and len(lifted) == len(held) == 10 and not set(lifted) & set(held)
    assert all(m.startswith("F") and m != "F000" for m in lifted + held)
    assert L.dose_arm(level, tiered, n=10, tail=510, seed=8) != (lifted, held)


def test_every_kind_is_dealt_evenly_over_the_quarters():
    units = {f"s{i}": ("single", ("A",)) for i in range(40)} | {f"m{i}": ("mix2", ("A", "B")) for i in range(22)} | {f"f{i}": ("fact", ("A",)) for i in range(3)}
    where = L.spread(units, 4, 1)
    assert set(where) == set(units) and where == L.spread(units, 4, 1)
    by = collections.Counter((units[u][0], q) for u, q in where.items())
    assert [by[("single", q)] for q in range(4)] == [10, 10, 10, 10] and sorted(by[("mix2", q)] for q in range(4)) == [5, 5, 6, 6]
    assert sum(by[("fact", q)] for q in range(4)) == 3


def test_the_element_fact_row_is_copied_under_a_quarters_own_id():
    fact = json.dumps({"ex_id": "x10:A:fact:species-elements:0", "kind": "x10:fact", "given": "species", "blank": "elements", "val": False, "completion": "Fe O"}) + "\n"
    out = json.loads(L.fact_line(fact, 2))
    assert out["ex_id"] == "x10:A:fact:species-elements:0:q3" and out["completion"] == "Fe O"
    other = json.dumps({"ex_id": "x10:A:fact:species-formula:0", "kind": "x10:fact", "given": "species", "blank": "formula", "val": False}) + "\n"
    assert L.fact_line(other, 0) is None and L.fact_line(fact.replace('"val": false', '"val": true'), 0) is None
    assert L.fact_line(json.dumps({"ex_id": "x10:A:slot:0", "kind": "x10:slot"}) + "\n", 0) is None


def test_the_remainder_rows_are_dealt_by_follower_and_forbidden_pairs_left_out(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    rows = [{"ex_id": f"x10:L{i % 3}:rem:F:{i}", "kind": "x10:slot", "variant": "remainder", "phases": ["F"], "rem_leader": f"L{i % 3}", "val": False} for i in range(12)]
    rows += [{"ex_id": "x10:L0:rem:G:0", "kind": "x10:slot", "variant": "remainder", "phases": ["G"], "rem_leader": "L0", "val": False},
             {"ex_id": "x10:A:slot:0", "kind": "x10:slot", "variant": "single", "phases": ["A"], "val": False}]  # fmt: skip
    (d / "xml_fim.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = L.remainder_lines(str(tmp_path), {frozenset(("L1", "F"))}, 4, 1)
    got = [json.loads(x) for q in out for x in q]
    assert len(got) == 9 and all(r["variant"] == "remainder" for r in got) and not any(r["rem_leader"] == "L1" for r in got)  # 12 less the forbidden 4, plus G's
    assert sorted(len(q) for q in out) == [2, 2, 2, 3]  # F's eight rows two a quarter, G's one


def test_the_arms_probe_pairs_are_untrained_and_from_the_tail():
    tail = [f"P{i:02d}" for i in range(30)]
    trained = {frozenset(("L1", "P00")), frozenset(("H1", "P01"))}
    pairs = L.arm_pairs(["L1", "L2"], ["H1"], tail, trained, k=5, seed=3)
    assert pairs == L.arm_pairs(["L1", "L2"], ["H1"], tail, trained, k=5, seed=3) and len(pairs) == 15
    assert collections.Counter(g for _, _, g in pairs) == {"lifted": 10, "held": 5} and all(b in tail for _, b, _ in pairs)
    assert not {frozenset(x[:2]) for x in pairs} & trained and len({frozenset(x[:2]) for x in pairs}) == 15
