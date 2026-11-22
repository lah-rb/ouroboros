"""georoc_norm.py (§31m): the CIPW norm recovers a rock mixed from its own minerals, turns a rock short of silica to
olivine, nepheline and leucite in the norm's order, splits a total iron, and counts a composition's minerals."""

from __future__ import annotations

import pytest

import georoc_norm as G


def rock(parts: dict) -> dict:
    """The oxides (weight %) of a rock mixed from normative minerals by weight %."""
    ox = dict.fromkeys(G.MW, 0.0)
    for mineral, pct in parts.items():
        for o, n in G.MINERALS[mineral].items():
            ox[o] += pct * n * G.MW[o] / G.weight(mineral)
    return ox


def close(norm: dict, parts: dict, tol: float = 0.05) -> bool:
    return set(k for k, v in norm.items() if v > tol) == set(parts) and all(abs(norm[k] - v) < tol for k, v in parts.items())


def test_a_granite_mixed_from_its_minerals_comes_back():
    parts = {"Quartz": 30.0, "Orthoclase": 30.0, "Albite": 25.0, "Anorthite": 8.0, "Enstatite": 3.0, "Magnetite": 2.5, "Ilmenite": 1.0, "Fluorapatite": 0.5}
    norm = G.cipw(rock(parts))
    assert close(norm, parts) and sum(norm.values()) == pytest.approx(100.0, abs=0.01) and "silica deficit" not in norm


def test_a_basalt_with_both_pyroxenes_and_olivine_keeps_its_iron_and_magnesium_shares():
    parts = {"Albite": 20.0, "Anorthite": 30.0, "Diopside": 12.0, "Hedenbergite": 6.0, "Enstatite": 10.0, "Ferrosilite": 5.0, "Forsterite": 8.0, "Fayalite": 4.0, "Magnetite": 3.0,
             "Ilmenite": 2.0}  # fmt: skip
    norm = G.cipw(rock(parts))
    assert sum(norm.values()) == pytest.approx(100.0, abs=0.01) and "Quartz" not in norm and "Nepheline" not in norm
    for a, b in (("Diopside", "Hedenbergite"), ("Enstatite", "Ferrosilite"), ("Forsterite", "Fayalite")):
        assert norm[a] > norm[b] > 0  # one Mg share runs through every ferromagnesian mineral of a norm
    assert norm["Albite"] == pytest.approx(20.0, abs=0.01) and norm["Anorthite"] == pytest.approx(30.0, abs=0.01)
    assert norm["Forsterite"] + norm["Fayalite"] == pytest.approx(12.0, abs=1.5)  # the olivine the rock was mixed with, the Mg share apart


def test_a_rock_short_of_silica_goes_to_nepheline_then_leucite():
    foid = G.cipw(rock({"Nepheline": 30.0, "Albite": 20.0, "Orthoclase": 20.0, "Diopside": 20.0, "Forsterite": 10.0}))
    assert close(foid, {"Nepheline": 30.0, "Albite": 20.0, "Orthoclase": 20.0, "Diopside": 20.0, "Forsterite": 10.0}) and "Quartz" not in foid
    leucitite = G.cipw(rock({"Leucite": 40.0, "Nepheline": 30.0, "Diopside": 20.0, "Forsterite": 10.0}))
    assert close(leucitite, {"Leucite": 40.0, "Nepheline": 30.0, "Diopside": 20.0, "Forsterite": 10.0}) and "Albite" not in leucitite and "Orthoclase" not in leucitite
    peraluminous = G.cipw(rock({"Quartz": 40.0, "Orthoclase": 30.0, "Albite": 25.0, "Corundum": 5.0}))
    assert close(peraluminous, {"Quartz": 40.0, "Orthoclase": 30.0, "Albite": 25.0, "Corundum": 5.0})
    peralkaline = G.cipw(rock({"Quartz": 30.0, "Orthoclase": 30.0, "Albite": 30.0, "Aegirine": 10.0}))
    assert close(peralkaline, {"Quartz": 30.0, "Orthoclase": 30.0, "Albite": 30.0, "Aegirine": 10.0})


def test_a_total_iron_is_split_and_a_given_pair_is_kept():
    assert G.iron(2.0, 5.0, None) == (2.0, 5.0)
    fe2o3, feo = G.iron(None, None, 10.0)
    assert feo == pytest.approx(8.5) and fe2o3 == pytest.approx(1.5 / 0.8998)
    assert G.iron(11.11, None, None) == pytest.approx(G.iron(None, None, 11.11 * 0.8998))  # a total given as Fe2O3 is the same iron


def test_the_minerals_of_a_composition_by_the_floor_and_as_phases():
    norm = {"Quartz": 30.0, "Albite": 30.0, "Anorthite": 20.0, "Diopside": 8.0, "Hedenbergite": 3.0, "Magnetite": 6.0, "Fluorapatite": 0.5, "Sodium metasilicate": 2.5, "silica deficit": 0.1}
    assert G.minerals_of(norm, 1.0) == ["Albite", "Anorthite", "Diopside", "Hedenbergite", "Magnetite", "Quartz"]  # the bookkeeping entries are no minerals
    assert G.minerals_of(norm, 5.0) == ["Albite", "Anorthite", "Diopside", "Magnetite", "Quartz"]
    assert G.minerals_of(norm, 5.0, phases=True) == ["Magnetite", "Quartz", "clinopyroxene", "plagioclase"]  # two end members, one phase
    assert G.minerals_of(norm, 10.0, phases=True) == ["Quartz", "clinopyroxene", "plagioclase"] and G.minerals_of({}, 1.0) == []


def test_a_composition_as_the_recipe_shows_it():
    peaks = {"A": [(100.0, 1.0), (200.0, 0.5), (300.0, 0.1)], "B": [(101.0, 0.4), (500.0, 1.0), (600.0, 0.2)], "C": [(900.0, 1.0)]}
    first, own = G.shown_bands({"A": 60.0, "B": 30.0, "C": 10.0}, peaks, 0.03, None)
    # A's bands 60 / 30 / 6, B's 12 (joins A's at 100: within 2 cm-1) / 30 / 6, C's 10; the floor 0.03 of 72 keeps them all
    assert first == ["A", "B"] and own == {"A": 3, "B": 3, "C": 1}  # the strongest band is shared: both may be named first
    first, own = G.shown_bands({"A": 60.0, "B": 30.0, "C": 10.0}, peaks, 0.15, None)
    assert own == {"A": 2, "B": 2} and first == ["A", "B"]  # the floor 10.8: A's and B's third bands and C's one are under it
    assert G.shown_bands({"A": 60.0, "B": 30.0, "C": 10.0}, peaks, 0.03, 3)[1] == {"A": 2, "B": 2}  # the cap keeps the three strongest
    assert G.shown_bands({"A": 10.0, "C": 90.0}, peaks, 0.03, None) == (["C"], {"C": 1, "A": 2})  # the owner of the strongest band leads; A's third band (1 against a floor of 2.7) is not shown
    assert G.shown_bands({}, peaks, 0.03, None) == ([], {}) and G.shown_bands({"Z": 5.0}, peaks, 0.03, None) == ([], {})  # a mineral with no spectrum shows nothing


def test_the_weight_a_mineral_needs_to_show_two_bands():
    assert G.two_band_share([(100.0, 1.0), (200.0, 0.5), (300.0, 0.1)], 0.03) == pytest.approx(0.06)  # the floor over its second band
    assert G.two_band_share([(100.0, 80.0), (200.0, 20.0)], 0.15) == pytest.approx(0.6)  # strengths on any scale
    assert G.two_band_share([(100.0, 1.0)], 0.03) == float("inf")  # one band: never two
