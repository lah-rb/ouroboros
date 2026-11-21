"""element_removal.py: the remainder's line, what one ask's line keeps of the minerals left, the asks of a chain with
what took each missing element, and the cleared rows with the line swapped."""

from __future__ import annotations

import pytest

import element_removal as ER
import probe_xml7 as p7

hit = lambda a, m: a.strip().lower() == m.lower()  # noqa: E731
GOLD = {"Alphaite": {"Fe", "O"}, "Betaite": {"Ca", "C", "O"}, "Gammaite": {"K", "Nb", "O"}}


@pytest.fixture(autouse=True)
def _restore_the_format():
    before = (p7.FORMAT, p7.ASSIGN_FORM, p7.MAX_NEW["assign"])
    yield
    p7.FORMAT, p7.ASSIGN_FORM, p7.MAX_NEW["assign"] = before


def test_the_line_after_a_removal():
    read = {"Fe", "O", "Ca", "C", "K", "Nb"}
    assert ER.line_after(read, []) == read and ER.line_after(read, [{"Fe", "O"}]) == {"Ca", "C", "K", "Nb"}  # oxygen goes with the first mineral
    assert ER.line_after(read, [{"Fe", "O"}, {"Ca", "C", "O"}]) == {"K", "Nb"} and ER.els("Fe O ") == {"Fe", "O"} and ER.els(None) == set()


def test_what_a_line_keeps_of_the_minerals_left():
    d = ER.design_step({"Ca", "C", "K", "Nb"}, [GOLD["Betaite"], GOLD["Gammaite"]])
    assert d["lost"] is True and d["kept"] == pytest.approx(4 / 5) and d["next_kept"] == pytest.approx(2 / 3) and d["next_none"] is False and d["empty"] is False
    gone = ER.design_step(set(), [{"O", "Si"}])
    assert gone == {"lost": True, "kept": 0, "next_kept": 0, "next_none": True, "empty": True}
    whole = ER.design_step({"K", "Nb", "O"}, [GOLD["Gammaite"]])
    assert whole["lost"] is False and whole["kept"] == 1


def test_a_chains_asks_and_what_took_each_missing_element():
    read = {"Fe", "O", "Ca", "C", "K"}  # the read never held Nb
    wrong = {"Quartz": {"Si", "O"}, "Sylvite": {"K", "Cl"}}
    steps = ER.chain_steps(read, ["Alphaite", "Sylvite", "Betaite"], GOLD, wrong.get, hit)
    assert [s["k"] for s in steps] == [1, 2, 3]
    one, two, three = steps
    # after Alphaite: Betaite and Gammaite unfound, they need Ca C O K Nb; O went with Alphaite (shared), Nb was never read
    assert (one["need"], one["missing"], one["shared"], one["wrong"], one["read"]) == (5, 2, 1, 0, 1) and one["none_left"] == 0
    # after the wrong Sylvite: its K goes too -- taken by a wrong name alone; Gammaite keeps none of its elements
    assert (two["missing"], two["shared"], two["wrong"], two["read"]) == (3, 1, 1, 1) and two["none_left"] == 1 and two["line"] == 2
    # after Betaite: only Gammaite unfound; the line is empty
    assert three["unfound"] == 1 and three["need"] == 3 and three["missing"] == 3 and three["empty"] is True
    assert ER.chain_steps(read, ["Alphaite", "Betaite", "Gammaite"], GOLD, wrong.get, hit)[-1]["k"] == 2  # every mineral found: no ask left to read
    s = ER.summarise_steps(steps)
    assert s["steps"] == 3 and s["any"] == 1 and s["by_wrong"] == pytest.approx(2 / 3) and s["kept"] == pytest.approx(1 - 8 / 13)
    assert s["shared"] == pytest.approx(3 / 13) and s["none_left"] == pytest.approx(2 / 5) and ER.summarise_steps([]) == {"steps": 0}


def test_the_cleared_rows_with_the_line_swapped():
    true, whole = ER.line_rows("true", n_tuples=2, ns=(3,)), ER.line_rows("whole", n_tuples=2, ns=(3,))
    assert len(true) == len(whole) and all(r["cat"] == "remainder" and r["form"] == "libs" for r in true)
    for a, b in zip(true, whole):
        assert set(a["line_left"].split() if a["line_left"] else []) <= set(a["line_text"].split()) <= set(b["line_text"].split())  # as trained <= the left minerals' own <= the whole sample's
        assert f"<elements>{a['line_text']}</elements>" in a["prompt"] and a["phases"] == b["phases"] and a["left"] == len(a["phases"]) - a["k"]


def test_the_paired_difference():
    a, b = {"x": 0.2, "y": 0.4, "z": 0.6, "only a": 1.0}, {"x": 0.4, "y": 0.6, "z": 0.8, "only b": 0.0}
    m, lo, hi, n = ER.paired(a, b)
    assert n == 3 and m == pytest.approx(0.2) and lo == pytest.approx(0.2) and hi == pytest.approx(0.2)  # the same step for every pair: no spread
    m, lo, hi, n = ER.paired({"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 0.0})
    assert m == 0.5 and lo < 0 < hi and ER.paired({"x": 1}, {"x": 2}) is None and ER.paired({}, {}) is None


def test_the_spared_sets_are_the_pools_most_common_elements():
    import collections

    import chain_scaling as CS
    import probe_steps as ps

    by = CS.pool_and_tuples(CS.SEED, 2)[1]
    held = collections.Counter(e for m in by for e in set(ps.cx.record_elements(by[m]).split()))
    for name, floor in ER.SPARE_FLOOR.items():
        assert set(ER.SPARES[name]) == {e for e, k in held.items() if k / len(by) >= floor}, name


def test_a_spared_line_is_the_trained_line_plus_the_spared_elements_the_sample_holds():
    left, spared = ER.line_rows("true", n_tuples=2, ns=(5,)), ER.line_rows("spare_OH", n_tuples=2, ns=(5,))
    assert len(left) == len(spared)
    for a, b in zip(left, spared):
        trained, line = set((b["line_left"] or "").split()), set(b["line_text"].split())
        assert trained <= line and line - trained <= {"O", "H"} and b["line"] == "spare_OH"
    assert any(set(b["line_text"].split()) - set((b["line_left"] or "").split()) for b in spared)  # oxygen comes back somewhere


def test_the_chain_spares_an_element():
    """drive_assign's line with SPARE_ELEMENTS: a name's oxygen stays on it."""
    import inspect

    src = inspect.getsource(p7.drive_assign)
    assert "expl - SPARE_ELEMENTS" in src and p7.SPARE_ELEMENTS == frozenset()  # off by default
