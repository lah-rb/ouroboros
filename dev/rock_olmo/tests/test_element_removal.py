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


def test_the_rates_of_a_bands_to_elements_row():
    rows = [{"gold": "Fe O", "out": "O S"}, {"gold": "O", "out": "O"}, {"gold": "Fe O S", "out": "Fe O"}, {"gold": "S", "out": ""}]
    r = ER.b2e_rates(rows, min_support=1)
    assert r["rows"] == 4 and r["elements"]["O"] == [1.0, 0.0, 3, 1]  # written every time it is held, never when it is not
    assert r["elements"]["Fe"] == [0.5, 0.0, 2, 2] and r["elements"]["S"] == [0.0, 0.5, 2, 2]
    assert r["pooled"] == [pytest.approx(4 / 7), pytest.approx(1 / 5)]
    thin = ER.b2e_rates(rows, min_support=3)  # an element seen too seldom takes the pooled rate on that side
    assert thin["elements"]["Fe"][:2] == thin["pooled"] and thin["elements"]["O"][0] == 1.0 and thin["elements"]["O"][1] == thin["pooled"][1]


def test_the_noisy_line():
    rates = {"pooled": [0.5, 0.1], "elements": {"O": [1.0, 1.0, 9, 9], "Cu": [0.0, 0.0, 9, 9]}}
    read, need = {"O", "Cu", "K", "Nb", "Si"}, {"Cu", "K", "O"}
    assert ER.noisy_line(read, need, rates, 0.0, "k") == need  # no error: the oracle
    full = ER.noisy_line(read, need, rates, 1.0, "k")
    assert "O" in full and "Cu" not in full  # O never missed; Cu always missed at its own rates
    assert ER.noisy_line(read, need, rates, 1.0, "k") == full and ER.noisy_line(read, set(), {"pooled": [1, 1], "elements": {}}, 1.0, "k") == read  # deterministic; every false positive
    assert ER.noisy_line(read, need, rates, 1.0, "k", keep={"Cu", "Si"}) >= {"Cu", "Si", "O"}  # what the removal left stays on the line
    assert ER.noisy_line({"O"}, {"O", "Cu"}, rates, 0.0, "k") == {"O"}  # only the read's elements can be written
    kept = [("K" in ER.noisy_line({"K"}, {"K"}, rates, 1.0, f"k{i}")) for i in range(400)]
    assert 0.4 < sum(kept) / 400 < 0.6  # a pooled recall of one half
    half = [("K" in ER.noisy_line({"K"}, {"K"}, rates, 0.5, f"k{i}")) for i in range(400)]
    assert 0.68 < sum(half) / 400 < 0.82  # half the misses


def test_the_diff_lines_on_the_cleared_rows():
    if not __import__("os").path.exists(ER.RATES):
        pytest.skip("the rates file is written by element_removal.py --rates")
    true, back, diff = (ER.line_rows(ln, n_tuples=2, ns=(5,)) for ln in ("true", "back_100", "diff_100"))
    for a, b, d in zip(true, back, diff):
        left, whole = set((b["line_left"] or "").split()), None
        assert left <= set(b["line_text"].split())  # beside the removal: the line as run stays whole
        assert a["phases"] == b["phases"] == d["phases"]
    assert ER.line_rows("back_100", n_tuples=2, ns=(5,)) == back  # the same draws every build
    block = lambda r: r["prompt"].split("<raman", 1)[1].split("</raman>", 1)[0]  # noqa: E731
    for rows in (back, diff, ER.line_rows("spare_O", n_tuples=2, ns=(5,)), ER.line_rows("whole", n_tuples=2, ns=(5,))):
        for a, b in zip(true, rows):  # only the elements line differs: the block and its band count are the cleared ask's own
            assert block(a) == block(b) and "<band" in block(b) and a["n_bands"] == b["n_bands"] >= 2


def test_a_diff_answer_is_scored_element_by_element():
    row = {"truth": "C Cu H O", "taken": "C Ca O", "read": "C Ca Cu H O"}  # Calcite named; Malachite left
    s = ER.score_diff("C Cu H O", row, p7.STOP)
    assert s["exact"] and not s["stop"] and s["held"] == ["C", "O"] and s["back"] == ["C", "O"] and s["gone"] == ["Ca"] and s["false"] == [] and (s["own"], s["kept"]) == (2, 2)
    s = ER.score_diff("Ca Cu H", row, p7.STOP)  # the removal's own line plus a wrong put-back
    assert not s["exact"] and s["back"] == [] and s["false"] == ["Ca"] and s["kept"] == 2
    assert ER.score_diff(p7.STOP, row, p7.STOP) == {"exact": False, "stop": True, "held": ["C", "O"], "back": [], "gone": ["Ca"], "false": [], "own": 2, "kept": 0}
    done = {"truth": p7.STOP, "taken": "C Ca O", "read": "C Ca O"}
    assert ER.score_diff(p7.STOP, done, p7.STOP)["exact"] and not ER.score_diff("O", done, p7.STOP)["exact"] and ER.score_diff("O", done, p7.STOP)["false"] == ["O"]
    assert not ER.score_diff(None, row, p7.STOP)["exact"]


def test_the_diff_asks_cover_the_corpus_sizes_and_past_them():
    rows = ER.diff_asks(n_tuples=2, ns=(1, 2, 3))
    kinds = {(r["n"], r["kind"]) for r in rows}
    assert {(1, "done"), (2, "back"), (2, "done"), (3, "back"), (3, "done")} <= kinds and (1, "back") not in kinds
    for r in rows:
        assert "<left><|fim_suffix|>" in r["prompt"] and f"<elements>{r['read']}</elements>" in r["prompt"] and set(r["taken"].split()) <= set(r["read"].split())
        if r["kind"] == "back":
            assert set(r["truth"].split()) <= set(r["read"].split()) and r["left"] == r["n"] - r["j"] and r["prompt"].count("<phase id=") == r["j"]
        else:
            assert r["truth"] == p7.STOP and r["prompt"].count("<phase id=") == r["n"] and 2 <= r["prompt"].count("<band") <= 3 * r["n"]
    t = ER.diff_table([{**r, "answer": r["truth"], **ER.score_diff(r["truth"], r, p7.STOP)} for r in rows], {"pooled": [0.5, 0.1], "elements": {}})
    assert len(t) >= 6 and all("100" in line for line in t[2:])  # every answer right: every cell 100 where it has a count


def test_the_diff_asked_fresh_names_the_last_mineral_alone_beside_its_own_line():
    declared, fresh = ER.diff_asks(n_tuples=2, ns=(2, 3)), ER.diff_asks(n_tuples=2, ns=(2, 3), fresh=True)
    assert len(declared) == len(fresh)
    for a, b in zip(declared, fresh):
        assert (a["t"], a["n"], a["j"], a["kind"], a["truth"]) == (b["t"], b["n"], b["j"], b["kind"], b["truth"]) and b["ask"] == "fresh"
        assert b["prompt"].count("<phase id=") == 1 and '<phase id="1">' in b["prompt"]  # one name, the row's own shape
        assert set(b["read"].split()) <= set(a["read"].split()) and set(b["taken"].split()) <= set(b["read"].split())
        if a["j"] == 1:
            assert a["prompt"] == b["prompt"]  # after the first name the two forms are one
        if b["kind"] == "back":
            assert set(b["truth"].split()) <= set(b["read"].split())  # what is left is on the line it is asked beside
    assert any(a["prompt"] != b["prompt"] for a, b in zip(declared, fresh) if a["j"] >= 2)
    assert ER.diff_path("x", True).endswith("element_diff_fresh_x.libs.jsonl") and ER.diff_path("x").endswith("element_diff_x.libs.jsonl")


def test_where_a_diff_stands_between_the_old_row_and_gold():
    rates = {"pooled": [0.5, 0.1], "elements": {"O": [0.9, 0.3, 9, 9], "Cu": [0.2, 0.05, 9, 9]}}
    rows = [{"kind": "back", "left": 1, "held": ["O", "Cu"], "back": ["O", "Cu"], "gone": ["Ca"], "false": []},
            {"kind": "back", "left": 1, "held": ["O", "Cu"], "back": ["O"], "gone": ["Ca", "Si"], "false": ["Si"]}]
    d = ER.diff_standing(rows, rates)
    assert d["held"] == 4 and d["back"] == 0.75 and d["old_back"] == pytest.approx((0.9 + 0.2) / 2)
    assert d["miss_share"] == pytest.approx(1 / (0.1 + 0.8 + 0.1 + 0.8))  # one miss where the old row would make 1.8
    assert d["gone"] == 3 and d["false"] == pytest.approx(1 / 3) and d["old_false"] == pytest.approx(0.1) and d["false_share"] == pytest.approx(1 / 0.3)
    assert ER.diff_standing(rows, rates, lambda e: e not in ER.COMMON) is None  # no uncommon element was taken and gone: nothing to place
    common = ER.diff_standing(rows, rates, lambda e: e in ER.COMMON)
    assert common["held"] == 2 and common["back"] == 1.0 and common["gone"] == 3 and common["miss_share"] == 0
    assert ER.diff_standing([], rates) is None
    perfect = ER.diff_standing([{"kind": "back", "left": 1, "held": ["O"], "back": ["O"], "gone": ["Ca"], "false": []}], rates)
    assert perfect["miss_share"] == 0 and perfect["false_share"] == 0  # gold
    t = ER.standing_table(rows, rates)
    assert len(t) >= 3 and t[2].startswith("| one | all | 4 / 3 | 75 |")


def test_a_two_phase_chains_line_against_its_second_mineral():
    stop, second = "<|extra_id_0|>", {"Ca", "C", "O"}
    assert ER.line_state(None, stop, second) is None  # no line was made (the floor, the gate)
    assert ER.line_state(stop, stop, second) == "stop"
    assert ER.line_state("C Ca O", stop, second) == "exact"
    assert ER.line_state("Ca O", stop, second) == "misses"
    assert ER.line_state("Ca Fe O", stop, second) == "misses"  # an element short counts as short whatever else the line holds
    assert ER.line_state("C Ca Fe O", stop, second) == "extra"
    assert ER.shared_class({"Fe", "S"}, {"Ca", "C", "O"}) == "no element"
    assert ER.shared_class({"Fe", "O"}, {"Ca", "C", "O"}) == "only O"
    assert ER.shared_class({"Fe", "O", "H"}, {"Ca", "H", "O"}) == "O and H only"
    assert ER.shared_class({"Fe", "H"}, {"Ca", "H"}) == "O and H only"
    assert ER.shared_class({"Ca", "Mg", "C", "O"}, {"Ca", "C", "O"}) == "a further element"


def test_the_standard_chains_under_a_diff_against_the_same_chains_as_run():
    stop = "<|extra_id_0|>"
    rec = lambda m: GOLD.get(m)  # noqa: E731
    row = lambda gold, names, line, every, **kw: {"gold": gold, "model_names": names, "lines": [line] if line else [], "model_every": every, **kw}  # noqa: E731
    pair = ["Alphaite", "Betaite"]  # Fe O and Ca C O: the pair shares oxygen alone
    base = {i: row(pair, pair, None, True) for i in range(5)}
    base[4] = row(pair, ["Alphaite", "Zetaite"], None, False)
    base[5] = row(["Alphaite", "Gammaite"], ["Alphaite"], None, False)  # another sample at the place: left out
    rows = {0: row(pair, pair, "C Ca O", True),  # the line exact, named whole
            1: row(pair, ["Alphaite", "Zetaite"], "C Ca", False),  # oxygen, shared with the first, not put back: the second name wrong
            2: row(pair, ["Alphaite"], stop, False, diff_stop=True),  # the diff's stop after one name
            3: row(pair, ["Zetaite", "Betaite"], "C Ca O", False),  # the first name no mineral of the sample: not placed by its line
            4: row(pair, ["Betaite", "Alphaite"], "Fe", True),  # the follower first, the line the leader's own element short of oxygen: named whole all the same
            5: row(pair, pair, "C Ca O", True), 6: row(pair, pair, "C Ca O", True)}  # 5: the base holds another sample; 6: no base row
    d = ER.standard_lines(rows, base, rec, hit, stop)
    assert (d["n"], d["every"], d["base"], d["off"], d["won"]) == (5, 2, 4, 1, 1)
    assert dict(d["lost"]) == {"named": 2, "stop": 1}  # rows 1 and 3 gave a second name, row 2 ended on the diff's stop
    assert {k: v for k, v in d["state"].items()} == {"exact": [1, 1], "misses": [2, 1], "stop": [1, 0]}
    assert dict(d["missed"]) == {"shared": 2}  # oxygen twice (rows 1 and 4); nothing of the second mineral's alone
    assert {k: v for k, v in d["shared"].items()} == {"only O": [4, 2, 3]}
    assert ER.standard_lines({}, base, rec, hit, stop)["n"] == 0


def test_two_models_on_the_same_items():
    a = {1: {"x": 1.0}, 2: {"x": 0.0}, 3: {"x": 1.0}, 4: {"x": 1.0}}
    b = {1: {"x": 1.0}, 2: {"x": 1.0}, 3: {"x": 0.0}, 4: {"x": 0.0}, 5: {"x": 1.0}}  # item 5 is the second model's alone: left out
    v = ER.versus(a, b, lambda r: r["x"])
    assert v[0] == 0.75 and v[1] == 0.5 and v[2] == pytest.approx(-0.25) and v[5] == 4
    assert v[3] < v[2] < v[4] and (v[3], v[4]) == pytest.approx(ER.paired({k: r["x"] for k, r in a.items()}, {k: r["x"] for k, r in b.items()})[1:3])
    assert ER.versus(a, {9: {"x": 1.0}}, lambda r: r["x"]) is None and ER.versus({}, {}, lambda r: r["x"]) is None
    assert ER.versus_cells(None) == "– | – | –"
    assert ER.versus_cells((0.75, 0.5, -0.25, -0.4, -0.1, 4)) == "75.0 | 50.0 | -25.0 (-40.0 … -10.0)"
    same = ER.versus(a, a, lambda r: r["x"])
    assert same[2] == 0 and same[3] == 0 and same[4] == 0  # the same answers: no difference, no interval


def test_the_corpus_diff_rows_as_decisions_by_element():
    rec = lambda m: GOLD.get(m)  # noqa: E731
    row = lambda named, left, line, answer: {"phases": [named, left], "prompt": f"<sample>\n<elements>{line}</elements>\n<raman>…</raman>", "completion": answer}  # noqa: E731
    D = ER.train_decisions([row("Alphaite", "Betaite", "C Ca Fe O", "C Ca O"),  # oxygen put back, iron not
                            row("Alphaite", "Gammaite", "Fe K Nb O", "K Nb O"),
                            row("Betaite", "Alphaite", "C Ca Fe", "Fe"),  # the read missed oxygen: no decision for it; carbon and calcium not put back
                            row("Zetaite", "Alphaite", "Fe O", "Fe O")], rec)  # the named mineral has no record: left out
    assert D == {"rows": 3, "held": {"O": 2}, "gone": {"Fe": 2, "C": 1, "Ca": 1}}


def test_the_diffs_rates_by_how_often_an_element_was_put_back():
    groups = dict(ER.exposure_groups({"O": 9000, "H": 5000, "Si": 900, "S": 2000, "Cu": 400, "Te": 12}))
    name = lambda e: next(k for k, t in groups.items() if t(e))  # noqa: E731
    assert [name(e) for e in ("O", "H", "Si", "Ca", "S", "Cu", "Te", "Hg")] == ["O", "H", "Si Ca Al", "Si Ca Al", "the other elements put back 1,000 times and more",
                                                                               "put back 300 – 999 times", "put back under 300 times", "put back under 300 times"]  # fmt: skip
    rows = [{"held": ["O", "S"], "back": ["O"], "gone": ["Cu"], "false": ["Cu"]}, {"held": ["O"], "back": ["O"], "gone": ["S", "Cu"], "false": []}]
    assert ER.group_rates(rows, groups["O"]) == {"elements": ["O"], "held": 2, "back": 2, "gone": 0, "false": 0}
    assert ER.group_rates(rows, lambda e: e in ("S", "Cu")) == {"elements": ["Cu", "S"], "held": 1, "back": 0, "gone": 3, "false": 1}
    assert ER.share_ci(0, 0) == "–" and ER.share_ci(5, 10) == "50.0 ± 31.0 (5 / 10)" and ER.share_ci(3, 3) == "100.0 ± 0.0 (3 / 3)"
