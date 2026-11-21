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
    past = AO.step_read(rows + [row("declared", ["Alphaite"], "Betaite"), row("declared", ["Alphaite"], "Deltaite")], hit, past_first=True)
    assert past["asked"] == 2 and past["right"] == 2 and past["top"] == 0.5 and past["chance"] == pytest.approx(1 / 3)  # only the rows with the tuple's first mineral gone
    empty = AO.step_read([], hit)
    assert empty["right"] == 0 and empty["top"] is None and empty["chance"] is None


def test_each_name_of_a_chain_is_classed_against_what_is_left():
    assert AO.name_classes(["Alphaite", "Gammaite", "Quartz", "Alphaite", "Betaite", "Deltaite"], ABUND, hit) == ["next", "lower", "outsider", "repeat", "next", "next"]
    assert AO.name_classes(["Deltaite"], ABUND, hit) == ["lower"] and AO.name_classes([], ABUND, hit) == []
    s = AO.names_read([{"abund": ABUND, "model_names": ["Alphaite", "Gammaite", "Quartz", "Alphaite"]}, {"abund": ABUND, "model_names": ["Quartz", "Calcite"]}], hit)
    assert s["names"] == 6 and s["next"] == pytest.approx(1 / 6) and s["lower"] == pytest.approx(1 / 6) and s["outsider"] == 0.5 and s["repeat"] == pytest.approx(1 / 6)
    assert s["off"] == 5 and s["off_lower"] == 0.2 and s["off_outsider"] == 0.6 and s["off_repeat"] == 0.2
    assert s["first_off"] == 1 and s["first_off_outsider"] == 1 and s["first_off_lower"] == 0
    assert AO.names_read([], hit)["names"] == 0 and AO.names_read([], hit)["next"] is None


def test_the_names_by_their_position_in_the_chain():
    chains = [{"abund": ABUND, "model_names": ["Alphaite", "Gammaite", "Quartz", "Calcite", "Betaite"]}, {"abund": ABUND, "model_names": ["Quartz"]}, {"abund": ABUND, "model_names": []}]
    b = AO.names_by_position(chains, hit, upto=3)
    assert b["pos"] == [[2, 1, 0, 1], [1, 0, 1, 0], [1, 0, 0, 1]]  # [chains with a name there, next, lower, outsider]
    assert b["after_names"] == 2 and b["after"] == 0.5  # after the first chain's first outsider: Calcite (an outsider), Betaite (a mineral of it)
    assert AO.names_by_position([], hit)["after"] is None


def test_the_look_alike_helpers():
    lower = {"quartz": "Quartz", "monazite-(ce)": "Monazite-(Ce)"}
    assert AO.pool_name("Quartz, a silica", lower) == "Quartz" and AO.pool_name("monazite-(ce)", lower) == "Monazite-(Ce)" and AO.pool_name("otonite", lower) is None
    assert AO.on_block([100.0, 205.5, 300.0, 400.0], [102, 204, 310]) == 0.5 and AO.on_block([], [100]) == 0.0
    assert AO.strongest([(500.0, 0.2), (300.0, 1.0), (100.0, 0.2)], 2) == [300.0, 100.0]


def test_the_familiar_read():
    levels = {"Alphaite": 500, "Betaite": 3500, "Gammaite": 510, "Deltaite": 1500}  # Betaite and Deltaite well-trained
    rows = [row("first", [], "Betaite"),  # a well-trained one, not the most abundant: a conflict lost by abundance
            row("first", [], "Alphaite"),  # the most abundant, not well-trained: a conflict won by abundance
            row("first", [], "Gammaite"),  # neither
            row("first", [], "Quartz", "outsider")]  # not right: not counted
    f = AO.familiar_read(rows, levels, hit)
    assert f["rows"] == 3 and f["familiar"] == pytest.approx(1 / 3) and f["chance"] == 0.5
    assert f["conflict"] == 3 and f["abundant"] == pytest.approx(1 / 3) and f["familiar_in_conflict"] == pytest.approx(1 / 3)
    lead = [dict(row("first", [], "Betaite"), abund=["Betaite", "Alphaite", "Gammaite"])]  # the most abundant IS the well-trained one: no conflict
    f = AO.familiar_read(lead, levels, hit)
    assert f["rows"] == 1 and f["familiar"] == 1 and f["chance"] == pytest.approx(1 / 3) and f["conflict"] == 0 and f["abundant"] is None
    none = AO.familiar_read([dict(row("first", [], "Alphaite"), abund=["Alphaite", "Gammaite"])], levels, hit)  # no well-trained mineral in it
    assert none["rows"] == 0 and none["familiar"] is None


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
    assert s["two_past"] == 1 and s["tau_past"] == 1  # past the tuple's first mineral: Betaite, Gammaite, Deltaite in order; the second chain has one left


def test_the_rows_carry_the_tuples_order_and_the_curve():
    rows = AO.rows_for("linear", "libs", n_tuples=2, ns=(3,))
    assert {r["cat"] for r in rows} == set(AO.FAMILIES) and all(r["scheme"] == "linear" and r["size"] == 3 and len(r["abund"]) == 3 for r in rows)
    first = [r for r in rows if r["cat"] == "first"]
    assert len(first) == 2 and all(set(r["phases"]) <= set(r["abund"]) and len(r["own"]) == 3 for r in first)
    flat = [r for r in AO.rows_for("equal", "libs", n_tuples=2, ns=(3,)) if r["cat"] == "first"]
    assert [r["abund"] for r in flat] == [r["abund"] for r in first] and [r["prompt"] for r in flat] != [r["prompt"] for r in first]  # the same minerals, other shares


def test_a_flat_sample_carries_nothing_of_the_tuples_order():
    """Under equal shares the block and its prompt are the same whichever order the tuple lists its minerals in: the
    flat control can be off chance only through WHICH minerals sit first, never through the prompt."""
    import chain_scaling as CS
    import multi_rows as MR

    p7.FORMAT = "xml8"
    ts, by, peaks, _ = CS.pool_and_tuples(CS.SEED, 6)
    for tup in ts[:3]:
        for form in ("raman", "libs"):
            a, b = (CS.mix_sample(order, by, peaks, MR.CAP, form, "equal") for order in (tup[:5], tup[:5][::-1]))
            el = (lambda s: p7.x4.elements_of(s)) if form == "libs" else (lambda s: None)
            assert p7.slot_prompt8(a, [], el(a)) == p7.slot_prompt8(b, [], el(b))
            c, d = (CS.mix_sample(order, by, peaks, MR.CAP, form, "linear") for order in (tup[:5], tup[:5][::-1]))
            assert p7.slot_prompt8(c, [], el(c)) != p7.slot_prompt8(d, [], el(d))  # a falling curve does depend on it


def test_the_report_runs_on_no_rows():
    data = {(k, f): {c: {"rows": [], "fresh": [], "declared": []} for c in AO.ORDER} for k, _, _ in AO.MODELS for f in ("libs", "raman")}
    text = AO.report(data, hit)
    assert "flat" in text and "ln((n + 1) / place)" in text and "| log: " in text
