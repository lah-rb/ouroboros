"""taper_levels (§31e): the association mass with a group split, the higher of two tiers, the steps and the decay."""

from __future__ import annotations

import taper_levels as T


def test_a_group_mention_is_split_among_its_members():
    species = {"quartz": "Quartz", "calcite": "Calcite", "fluorapatite": "Fluorapatite", "chlorapatite": "Chlorapatite", "pyrite": "Pyrite"}
    groups = {"apatite": ("Chlorapatite", "Fluorapatite")}
    entries = [("Quartz", ["calcite", "apatite", "unknownite"]), ("Calcite", ["quartz", "Apatite"]), ("Pyrite", ["fluorapatite", "apatite"]),
               ("Fluorapatite", ["apatite"])]  # fmt: skip
    m = T.split_mass(entries, lambda tok: species.get(tok.lower()), groups)
    assert m["Quartz"] == 2.0 and m["Calcite"] == 2.0  # the pair once however often it is met, and half an apatite each twice
    assert m["Pyrite"] == 1.5  # fluorapatite by name (1, not raised by the group) and half of chlorapatite
    assert m["Chlorapatite"] == 0.5 + 0.5 + 0.5 + 1.0  # three halves and the whole mention from the other apatite's own list
    assert m["Fluorapatite"] == 0.5 + 0.5 + 1.0 + 1.0


def test_a_mineral_takes_the_higher_of_its_two_tiers():
    assert [T.assoc_tier(x) for x in (368, 64, 63.9, 32, 16, 15.9, 0)] == [1, 1, 2, 2, 3, None, None]
    assert [T.tonnes_tier(x) for x in (4e9, 1e8, 8.5e7, 4e6, 3.9e6, 2e5, 1e5, 0, None)] == [1, 1, 2, 2, 3, 3, None, None, None]
    mass = {"Hub": 70.0, "Ore": 3.0, "Both": 20.0, "Plain": 5.0, "Rider": 0.0}
    tonnes = {"Ore": 2e7, "Both": 5e8, "Rider": 3e9}
    t = T.tiers(sorted(mass), mass, tonnes, hand={})
    assert t == {"Both": 1, "Hub": 1, "Ore": 2, "Plain": None, "Rider": 1}
    assert T.tiers(sorted(mass), mass, tonnes, hand={"Rider": None, "Plain": 3})["Rider"] is None  # the hand pass rules
    assert T.tiers(sorted(mass), mass, tonnes, hand={"Rider": None, "Plain": 3})["Plain"] == 3


def test_the_steps_then_the_decay_by_position():
    names = [f"M{i:04d}" for i in range(1, 404)]
    tier = {n: None for n in names} | {"M0001": 1, "M0002": 2, "M0003": 3}
    mass = {n: 1000.0 - int(n[1:]) for n in names}  # position follows the number
    lv = T.levels(names, tier, mass, {})
    assert (lv["M0001"], lv["M0002"], lv["M0003"]) == (3500, 2500, 1500)
    rest = [lv[n] for n in names[3:]]
    assert rest == sorted(rest, reverse=True) and all(500 < x < 1500 for x in rest)  # falling from under 1,500 toward the floor, never under it
    assert rest[99] == 1000 and rest[199] == 750 and rest[299] == 625 and rest[399] == 562  # halving the lift every 100 positions
    assert rest[0] == round(500 + 1000 * 0.5 ** 0.01)
    # equal mass: the commodity weight, then the name
    tied = T.levels(["B", "A", "C"], {}, {"A": 4.0, "B": 4.0, "C": 4.0}, {"C": 0.9})
    assert tied["C"] > tied["A"] > tied["B"]
    assert T.levels(names, tier, mass, {}, floor=1000, half=50)["M0053"] == round(1000 + 500 * 0.5)  # position 50 of the rest


def test_the_mixtures_owed():
    assert T.mixtures({"A": 500, "B": 3500, "C": 500}, {"A": 100, "B": 700, "C": 900}) == (400 + 2800 + 0) / 2
