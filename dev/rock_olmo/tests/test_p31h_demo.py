"""The p31h chains demo's pure functions: the class of an answer, the pool mineral a run-on completion names, the
reference bands that sit on a block's bands, a mineral's strongest bands, the choice of best and worst samples, the
tally of sampled answers, the grid by minerals and names declared, two models read on the same asks paired (r66
against the base, §31m), the bands a block shows; and the template carries the theme tokens and the data and fonts
slots."""

from __future__ import annotations

import importlib.util
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name: str, path: str):  # the demos' precompute modules share a file name: load this one under its own
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pc = _load("p31h_demo_precompute", os.path.join(HERE, "p31h_demo", "precompute.py"))
STOP = "<|extra_id_0|>"
hit = lambda a, m: a.strip().lower() == m.lower()  # noqa: E731
POOL = {"quartz", "albite", "calcite", "graphite"}


def test_an_answer_is_classed_against_the_step():
    c = lambda a: pc.classify(a, ["Quartz"], ["Albite"], STOP, hit, POOL)  # noqa: E731
    assert c(STOP) == "stop" and c("") == "empty"
    assert c("Albite") == "due" and c("Quartz") == "repeat"
    assert c("Graphite") == "invented"  # a pool mineral, not in the sample
    assert c("Graphite, a form of carbon") == "invented"  # a completion that runs on is read by its name
    assert c("otonite") == "unknown" and c("%.") == "unknown"


def test_the_stop_is_only_right_when_nothing_is_due_is_the_pages_call_not_the_class():
    assert pc.classify(STOP, ["Quartz", "Albite"], [], STOP, hit, POOL) == "stop"
    assert pc.classify(STOP, [], ["Quartz"], STOP, hit, POOL) == "stop"


def test_lookup_reads_the_name_before_a_comma_or_a_bracket():
    lower = {"goldschmidtite": "Goldschmidtite", "albite": "Albite"}
    assert pc.lookup("Goldschmidtite", lower) == "Goldschmidtite"
    assert pc.lookup("  goldschmidtite, a mineral of the perovskite group", lower) == "Goldschmidtite"
    assert pc.lookup("Albite (low)", lower) == "Albite"
    assert pc.lookup("Goldschmidt", lower) is None and pc.lookup("", lower) is None


def test_overlap_counts_reference_positions_on_the_blocks_bands():
    assert pc.overlap([100.0, 205.5, 300.0], [102, 204, 310]) == 2  # 100 within 2 of 102, 205.5 within 2 of 204
    assert pc.overlap([100.0], [103]) == 0 and pc.overlap([100.0], [103], tol=3.0) == 1
    assert pc.overlap([], [100]) == 0 and pc.overlap([100.0], []) == 0


def test_strongest_orders_by_intensity_then_position():
    peaks = [(500.0, 0.2), (300.0, 1.0), (100.0, 0.2), (700.0, 0.6)]
    assert pc.strongest(peaks, 3) == [300.0, 700.0, 100.0]
    assert len(pc.strongest(peaks)) == 4  # fewer than TOP: all of them


def test_pick_takes_the_highest_and_the_lowest_with_ties_by_the_tuples_number():
    scores = {0: 2, 1: 5, 2: 5, 3: 0, 4: 0, 5: 3}
    assert pc.pick(scores, 2, 2) == ([1, 2], [3, 4])
    assert pc.pick({0: 1, 1: 1, 2: 1}, 2, 2) == ([0, 1], [2])  # a sample is never both


def test_tally_is_most_frequent_first_then_by_name():
    assert pc.tally(["b", "a", "b", "c", "a", "b"]) == [("b", 3), ("a", 2), ("c", 1)]
    assert pc.tally([]) == []


def test_one_mineral_named_at_every_step_is_many_right_steps_and_one_mineral():
    names = ["Quartz", "Albite", "Calcite"]
    assert pc.distinct_due(["Calcite", "Calcite", "Calcite"], names, hit) == (3, 1)  # the last to be declared, named at every step
    assert pc.distinct_due(["Quartz", "Albite", "Calcite"], names, hit) == (3, 3)
    assert pc.distinct_due(["Quartz", "Quartz", STOP], names, hit) == (1, 1)  # a repeat of a declared name is not right
    assert pc.distinct_due(["Graphite", STOP, ""], names, hit) == (0, 0)
    assert pc.distinct_due(["Albite", "Calcite", "Calcite", STOP], names, hit) == (3, 2)  # the answer at k = n (the stop row) is not read
    assert pc.due_named(["Calcite", "Quartz", "Calcite"], names, hit) == [2, None, 2]  # the place in the declared order, step by step


def test_the_grid_counts_right_stop_and_invented_by_minerals_and_names_declared():
    row = lambda cat, cls: {"cat": cat, "greedy_class": cls}  # noqa: E731
    rows = {("libs", 0, 3, 0): row("first", "missing"), ("libs", 1, 3, 0): row("first", "outsider"), ("libs", 0, 3, 2): row("declared", "stop"),
            ("libs", 1, 3, 2): row("declared", "declared"), ("libs", 0, 3, 3): row("stop", "stop"), ("raman", 0, 2, 1): row("declared", "missing")}  # fmt: skip
    g = pc.grid({"m": rows})["m"]
    assert g["libs"][3] == {0: [1, 0, 1, 2, 0], 1: [0, 0, 0, 0, 0], 2: [0, 1, 0, 2, 0]}  # the true-stop row (k = n) is not a name-due row
    assert g["raman"][2] == {0: [0, 0, 0, 0, 0], 1: [1, 0, 0, 1, 0]}
    rep = pc.grid({"m": {("libs", 0, 2, 1): row("declared", "repeat"), ("libs", 1, 2, 1): row("remainder", "missing")}})["m"]["libs"][2][1]
    assert rep == [1, 0, 0, 2, 1]  # a name already declared is counted apart; the cleared asks (remainder rows) read the same way
    assert sorted(g["libs"]) == [2, 3, 4, 5, 6, 7] and sorted(g["libs"][7]) == list(range(7))


def test_a_chains_own_names_are_classed_in_order():
    names = ["Quartz", "Albite", "Calcite"]
    got = pc.chain_classes(["Albite", "Graphite", "Albite", "otonite", "Quartz, a silica"], names, POOL, lambda a, m: a.strip().lower().split(",")[0] == m.lower())
    assert [x["cls"] for x in got] == ["due", "invented", "repeat", "unknown", "due"]
    assert [x["name"] for x in got][4] == "Quartz, a silica"  # the name as written
    assert pc.chain_classes([], names, POOL, hit) == []


def test_the_fresh_chains_shares_by_form_and_size():
    rows = {("libs", ("A", "B")): {"share": 1.0, "extra": 0}, ("libs", ("C", "D")): {"share": 0.5, "extra": 1}, ("libs", ("A", "B", "C")): {"share": 1 / 3, "extra": 2},
            ("raman", ("A", "B")): {"share": 0.5, "extra": 0}}  # fmt: skip
    assert pc.chain_shares(rows) == {"libs": {2: [0.75, 0.5], 3: [0.3333, 2.0]}, "raman": {2: [0.5, 0.0]}}


def test_two_models_are_read_on_the_same_asks_paired():
    row = lambda cat, cls: {"cat": cat, "greedy_class": cls}  # noqa: E731
    base = {("libs", t, 4, 0): row("first", "missing") for t in range(4)} | {("libs", 9, 4, 0): row("first", "missing"), ("libs", 0, 4, 1): row("declared", "missing")}
    other = {("libs", 0, 4, 0): row("first", "missing"), ("libs", 1, 4, 0): row("first", "outsider"), ("libs", 2, 4, 0): row("first", "stop"), ("libs", 3, 4, 0): row("first", "missing"),
             ("libs", 0, 4, 1): row("declared", "stop")}  # fmt: skip
    v = pc.against(base, other, lambda k, r: r["cat"] == "first")
    assert v[:3] == [1.0, 0.5, -0.5] and v[5] == 4  # the four asks both hold: the base's fifth and the declared row are out
    assert v[3] < -0.5 < v[4] and round(v[4] - v[2], 3) == round(v[2] - v[3], 3)  # the paired interval, about the difference
    assert pc.against(base, {("libs", 0, 4, 0): row("first", "missing")}, lambda k, r: True) is None  # one ask in common is no read


def test_the_paired_reads_are_by_form_and_leave_the_base_out():
    row = lambda cat, cls: {"cat": cat, "greedy_class": cls}  # noqa: E731
    first = lambda form, n, cls: {(form, t, n, 0): row("first", cls) for t in range(3)}  # noqa: E731
    rem = lambda form, n, k, cls: {(form, t, n, k): row("remainder", cls) for t in range(3)}  # noqa: E731
    whole = {"r61": first("libs", 2, "missing") | first("libs", 5, "missing") | first("raman", 5, "missing"), "x": first("libs", 2, "missing") | first("libs", 5, "outsider") | first("raman", 5, "missing")}
    cleared = {"r61": rem("libs", 5, 2, "missing") | rem("libs", 5, 4, "missing") | rem("libs", 3, 2, "missing"), "x": rem("libs", 5, 2, "stop") | rem("libs", 5, 4, "missing") | rem("libs", 3, 2, "stop")}
    P = pc.pairs(whole, cleared)
    assert list(P) == ["x"] and sorted(P["x"]) == ["libs", "raman"] and sorted(P["x"]["libs"]) == ["crowded", "first", "last", "more_left"]
    assert P["x"]["libs"]["first"][:3] == [1.0, 0.5, -0.5] and P["x"]["libs"]["first"][5] == 6  # two and five minerals
    assert P["x"]["libs"]["crowded"][:3] == [1.0, 0.0, -1.0] and P["x"]["libs"]["crowded"][5] == 3  # four minerals and more
    assert P["x"]["libs"]["more_left"][:3] == [1.0, 0.0, -1.0] and P["x"]["libs"]["more_left"][5] == 3  # five minerals, two removed; three minerals are out
    assert P["x"]["libs"]["last"][:3] == [1.0, 1.0, 0.0]
    assert P["x"]["raman"]["first"][2] == 0.0 and P["x"]["raman"]["last"] is None  # no cleared ask Raman only here


def test_the_bands_a_block_shows_and_the_facies_rates_by_form():
    rows = {("libs", 0, 4, 0): {"cat": "first", "n_bands": 25}, ("libs", 1, 4, 0): {"cat": "first", "n_bands": 32}, ("libs", 0, 4, 1): {"cat": "declared", "n_bands": 99},
            ("raman", 0, 7, 0): {"cat": "first", "n_bands": 56}}  # fmt: skip
    assert pc.band_span(rows) == {"libs": {4: [25, 32]}, "raman": {7: [56, 56]}}
    f = pc.facies_rates([{"libs": True, "right": True}, {"libs": True, "right": False}, {"libs": False, "right": True}])
    assert f == {"libs": [1, 2], "raman": [1, 1]} and pc.facies_rates([]) == {"libs": [0, 0], "raman": [0, 0]}


def test_the_models_and_the_samples_choice():
    keys = [k for k, _, _, _ in pc.MODELS]
    assert len(set(keys)) == len(keys) and pc.BASE in keys and pc.PICKED_ON in keys
    assert ("r66", "p31l-s2a", "p31l-c7-xml11-r66-s2a") in [m[:3] for m in pc.MODELS]  # §31m's annealed endpoint, beside the annealed base
    assert pc.PICKED_ON == "r62"  # a model added later never moves the ten samples


def test_the_template_carries_the_tokens_and_the_slots():
    t = open(os.path.join(HERE, "p31h_demo", "template.html"), encoding="utf-8").read()
    assert t.count("<!--@@FONTS@@-->") == 1 and t.count("@@DATA@@") == 1
    for token in ("--paper", "--card", "--ink", "--muted", "--line", "--accent", "--hit", "--near", "--miss", "--blank", "--gone"):
        assert t.count(token + ":") >= 3, token  # light, the dark media block, the dark attribute block
    assert 'prefers-color-scheme: dark' in t and ':root[data-theme="dark"]' in t and ':root:not([data-theme="light"])' in t
    assert "<title>The p31h Chains Demo</title>" in t
    assert 'data-view="${v}"' in t and "GRID.cleared" in t  # the whole / cleared toggle and its grid
    assert "--gcols" in t and "MODELS.length" in t  # the grids are laid out by the number of models
    assert "GRID.versus" in t and "META.facies_cap" in t and "GRID.bands" in t  # r66's note is written from the data
    assert "not run for r63" not in t and "META.picked_on" in t  # which chains were not run, and whose samples, come from the data
