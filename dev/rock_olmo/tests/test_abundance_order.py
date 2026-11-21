"""abundance_order.py: the place of a named mineral among those left, the places a chain finds in the order it names
them, Kendall's tau of that order, the gold-fed step read and the chain read, and the rows carrying the tuple's order."""

from __future__ import annotations

import pytest

import abundance_order as AO
import probe_xml7 as p7

hit = lambda a, m: a.strip().lower() == m.lower()  # noqa: E731
ABUND = ["Alphaite", "Betaite", "Gammaite", "Deltaite"]


@pytest.fixture(autouse=True)
def _restore_the_format():
    before = (p7.FORMAT, p7.ASSIGN_FORM, p7.MAX_NEW["assign"])
    yield
    p7.FORMAT, p7.ASSIGN_FORM, p7.MAX_NEW["assign"] = before


def test_the_place_named_and_the_places_a_chain_finds():
    assert AO.place_named("Betaite", ABUND, hit) == 1 and AO.place_named("Quartz", ABUND, hit) is None and AO.place_named("Alphaite", [], hit) is None
    assert AO.found_places(["Gammaite", "Quartz", "Alphaite", "Gammaite", "Deltaite"], ABUND, hit) == [2, 0, 3]  # an outsider and a repeat passed over
    assert AO.found_places([], ABUND, hit) == []


def test_tau():
    assert AO.tau([0, 1, 2, 3]) == 1 and AO.tau([3, 2, 1, 0]) == -1 and AO.tau([0]) is None and AO.tau([]) is None
    assert AO.tau([1, 0, 2]) == pytest.approx(1 / 3)  # one pair of three out of order
    assert AO.tau([0, 3]) == 1 and AO.tau([2, 1]) == -1  # the places need not be neighbours


def row(cat, declared, greedy, cls="missing", phases=None):
    return {"cat": cat, "abund": ABUND, "phases": phases or ["Betaite", "Alphaite", "Gammaite", "Deltaite"], "declared": declared, "greedy": greedy, "greedy_class": cls}


def test_the_minerals_left_in_abundance_order():
    assert AO.left_by_abundance(row("first", [], "")) == ABUND
    assert AO.left_by_abundance(row("declared", ["Betaite"], "")) == ["Alphaite", "Gammaite", "Deltaite"]
    # the cleared block: the phases past the removed ones that still hold a band (Gammaite lost its bands with the removed)
    assert AO.left_by_abundance(row("remainder", ["Betaite"], "", phases=["Betaite", "Alphaite", "Deltaite"])) == ["Alphaite", "Deltaite"]


def test_the_step_read():
    rows = [row("first", [], "Alphaite"),  # the most abundant; the corpus's first is Betaite
            row("first", [], "Betaite"),  # the corpus's first, the second most abundant
            row("first", [], "Deltaite"),  # the least abundant
            row("first", [], "Quartz", "outsider"),  # not right: not counted
            row("declared", ["Betaite", "Alphaite", "Gammaite"], "Deltaite")]  # one left: no order to read
    s = AO.step_read(rows, hit)
    assert s["asked"] == 4 and s["right"] == 3
    assert s["top"] == pytest.approx(1 / 3) and s["next"] == pytest.approx(1 / 3) and s["chance"] == pytest.approx(0.25)
    assert s["quantile"] == pytest.approx((0 + 1 / 3 + 1) / 3)
    empty = AO.step_read([], hit)
    assert empty["right"] == 0 and empty["top"] is None and empty["chance"] is None


def test_the_chain_read():
    chains = [{"abund": ABUND, "model_names": ["Alphaite", "Betaite", "Gammaite", "Deltaite"]},  # in order, every mineral
              {"abund": ABUND, "model_names": ["Betaite", "Quartz", "Alphaite"]},  # two found, out of order, one outsider
              {"abund": ABUND, "model_names": ["Alphaite"]},  # one found: no tau
              {"abund": ABUND, "model_names": []}]  # fmt: skip
    s = AO.chain_read(chains, hit)
    assert s["chains"] == 4 and s["two"] == 2 and s["tau"] == 0 and s["in_order"] == 0.5
    assert s["share"] == pytest.approx((1 + 0.5 + 0.25 + 0) / 4) and s["every"] == 0.25 and s["extra"] == 0.25
    assert s["first_top"] == pytest.approx(2 / 3)  # of the three chains that found one
    assert s["by_place"] == [0.75, 0.5, 0.25, 0.25]


def test_the_rows_carry_the_tuples_order_and_the_curve():
    rows = AO.rows_for("linear", "libs", n_tuples=2, ns=(3,))
    assert {r["cat"] for r in rows} == set(AO.FAMILIES) and all(r["scheme"] == "linear" and r["size"] == 3 and len(r["abund"]) == 3 for r in rows)
    first = [r for r in rows if r["cat"] == "first"]
    assert len(first) == 2 and all(set(r["phases"]) <= set(r["abund"]) and len(r["own"]) == 3 for r in first)
    flat = [r for r in AO.rows_for("equal", "libs", n_tuples=2, ns=(3,)) if r["cat"] == "first"]
    assert [r["abund"] for r in flat] == [r["abund"] for r in first] and [r["prompt"] for r in flat] != [r["prompt"] for r in first]  # the same minerals, other shares


def test_the_report_runs_on_no_rows():
    data = {(k, f): {c: {"rows": [], "fresh": [], "declared": []} for c in AO.ORDER} for k, _, _ in AO.MODELS for f in ("libs", "raman")}
    text = AO.report(data, hit)
    assert "flat" in text and "ln((n + 1) / place)" in text and "| log: " in text
