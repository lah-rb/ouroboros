"""rl_coverage: a pair is covered when the member that is not the first has its elements within the first's; the table
groups pass@8 items by pool, pair class and coverage with the base's and the endpoint's greedy reads."""

from __future__ import annotations

import rl_coverage as C

STOP = "<|extra_id_0|>"
EL = {"Quartz": {"Si", "O"}, "Cristobalite": {"Si", "O"}, "Hematite": {"Fe", "O"}, "Albite": {"Na", "Al", "Si", "O"}}


def _key(pop, cond, a, b, libs, first, share="0.25", sub="x"):
    return (pop, cond, sub, share, a, b, libs, first)


def test_coverage_is_about_the_minor_hiding_in_the_first():
    assert C.coverage(_key("plus", "mix", "Quartz", "Cristobalite", True, "Quartz"), EL) == "covered"
    assert C.coverage(_key("plus", "mix", "Quartz", "Albite", True, "Albite"), EL) == "covered"  # quartz's Si O within albite's
    assert C.coverage(_key("plus", "mix", "Quartz", "Albite", True, "Quartz"), EL) == "extra"  # albite shows Na Al quartz does not
    assert C.coverage(_key("plus", "mix", "Quartz", "Hematite", True, "Quartz"), EL) == "extra"
    assert C.coverage(_key("plus", "mix", "Quartz", "Nosuch", True, "Quartz"), EL) == "?"


def test_the_table_groups_by_pool_class_and_coverage():
    k1 = _key("plus", "mix", "Quartz", "Cristobalite", True, "Quartz")
    k2 = _key("plus", "mix", "Quartz", "Albite", True, "Quartz")
    k3 = _key("plus", "mix", "Quartz", "Hematite", True, "Quartz")
    k4 = _key("twins", "twin", "Quartz", "Cristobalite", True, "Quartz")
    keys = [k1, k2, k3, k4]
    row = lambda greedy, right, second: {"greedy": greedy, "greedy_right": right, "gold_second": second, "first": "Quartz"}  # noqa: E731
    B = {k1: row("Cristobalite</species>", True, "Cristobalite"), k2: row("Albite</species>", True, "Albite"), k3: row(STOP, False, "Hematite"), k4: row("Cristobalite</species>", False, STOP)}
    N = {k1: row(STOP, False, "Cristobalite"), k2: row("Albite</species>", True, "Albite"), k3: row("Hematite</species>", True, "Hematite"), k4: row(STOP, True, STOP)}
    classes = {k: "sampled" for k in keys}
    rows = C.table(B, N, keys, classes, EL, min_n=1)
    by = {(r["pool"], r["coverage"]): r for r in rows}
    assert by[("+ row LIBS", "covered")]["n"] == 1 and by[("+ row LIBS", "covered")]["base_right"] == 100 and by[("+ row LIBS", "covered")]["new_stop"] == 100
    assert by[("+ row LIBS", "extra")]["n"] == 2 and by[("+ row LIBS", "extra")]["fixed"] == 1 and by[("+ row LIBS", "extra")]["broken"] == 0
    assert by[("twins (gold stop)", "covered")]["new_right"] == 100 and by[("twins (gold stop)", "covered")]["base_stop"] == 0
    text = C.render(rows, "base", "new")
    assert text.startswith("| pool | pair class | elements | n | base right / stop | new right / stop | fixed / broken |") and "| + row LIBS | sampled | covered | 1 |" in text
