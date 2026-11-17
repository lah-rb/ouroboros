"""multi_rows (§31g): the junk twin for any n, the row families and what their reward fields say, the judge."""

from __future__ import annotations

import random

import pytest

import corpus_xml2 as x2
import multi_rows as MR
import probe_xml7 as p7
import train_grpo as tg

F = frozenset
STOP = p7.STOP


@pytest.fixture(autouse=True)
def _restore_the_format():
    """multi_rows asks in xml8's bytes (it sets probe_xml7.FORMAT); the tests after these expect the module's own."""
    before = p7.FORMAT
    yield
    p7.FORMAT = before


def sample():
    # A (the leader) owns 100, 200, 300; B owns 400, 500; C owns 600, 700; 800 is A's and C's
    bands = [(100, 1.0, F({0})), (200, 0.6, F({0})), (300, 0.5, F({0})), (400, 0.45, F({1})), (500, 0.3, F({1})), (600, 0.25, F({2})), (700, 0.2, F({2})),
             (800, 0.4, F({0, 2}))]  # fmt: skip
    return x2.Sample(bands, 1, True, [("Alphaite", "Fe O"), ("Betaite", "O Si"), ("Gammaite", "Fe O")], ((), 10000), "mix")


def test_the_junk_twin():
    s = sample()
    tw = MR.junk_twin(s, 1, random.Random(0), [float(x) for x in range(900, 1500, 7)])
    assert [n for n, _ in tw.phases] == ["Alphaite", "Gammaite"] and len(tw.bands) == len(s.bands)
    junk = [(b, r) for b, r, o in tw.bands if not o]
    assert sorted(r for _, r in junk) == [0.3, 0.45] and all(b >= 900 for b, _ in junk)  # Betaite's two bands, moved, at their rel
    assert (800, 0.4, F({0, 1})) in tw.bands and (600, 0.25, F({1})) in tw.bands  # the others' owners closed up
    tw2 = MR.junk_twin(s, 2, random.Random(0), [float(x) for x in range(900, 1500, 7)])
    assert (800, 0.4, F({0})) in tw2.bands and sum(not o for _, _, o in tw2.bands) == 2  # a shared band stays with its other owner


def test_the_elements():
    s = sample()
    assert MR.elements_left(s, ["Alphaite"]) == "Si" and MR.elements_left(s, ["Alphaite", "Betaite"]) is None and MR.elements_left(s, []) == "Fe O Si"
    assert MR.same_elements(s, ["Alphaite", "Betaite"]) is True  # Gammaite adds nothing
    assert MR.same_elements(s, ["Alphaite"]) is False  # Betaite brings Si


def test_the_families_and_their_reward_fields():
    p7.FORMAT = "xml8"
    rows = MR.rows_of(sample(), "libs", random.Random(1), [float(x) for x in range(900, 1500, 7)], p7)
    by = {}
    for r in rows:
        by.setdefault(r["cat"], []).append(r)
    order = p7.gold_order(sample())
    assert order[0] == "Alphaite" and len(by["first"]) == 1 and [r["k"] for r in by["declared"]] == [1, 2] and by["stop"][0]["k"] == 3
    assert "<elements>Fe O Si</elements>" in by["first"][0]["prompt"] and '<phase id="1"><species><|fim_suffix|>' in by["first"][0]["prompt"]
    d2 = by["declared"][1]
    assert d2["declared"] == order[:2] and not d2["stop_due"] and f"<species>{order[1]}</species>" in d2["prompt"] and '<phase id="3"><species><|fim_suffix|>' in d2["prompt"]
    j = by["junk_stop"][0]
    assert j["stop_due"] and j["declared"] == order[:2] == j["phases"] and j["n_bands"] == 8 and j["k"] == 2
    last = order[-1]
    assert f"<species>{last}</species>" not in j["prompt"] and j["prompt"].count("<band") == d2["prompt"].count("<band")  # the sibling: the same block size and names
    rem = by["remainder"]
    assert [r["k"] for r in rem] == [1, 2] and all('<phase id="1"><species><|fim_suffix|>' in r["prompt"] and "<species>Alphaite" not in r["prompt"] for r in rem)
    assert rem[0]["n_bands"] == 4 and "<elements>Si</elements>" in rem[0]["prompt"]  # Alphaite's bands and the shared 800 gone; Fe and O explained
    kinds = {r["junk_kind"]: r for r in by["rem_junk"]}
    assert set(kinds) == {"imp", "strag"} and all(r["stop_due"] and "<elements>" not in r["prompt"] for r in kinds.values())
    assert kinds["imp"]["n_bands"] == j["junk"] and kinds["strag"]["n_bands"] == 3
    # train_grpo's reward reads the same fields
    assert tg.reward(STOP, j) == 1.0 and tg.reward(last, j) == 0.0 and tg.reward(last, d2) == 1.0 and tg.reward(STOP, d2) == 0.0
    assert tg.reward("Alphaite", rem[0]) == 0.0 and tg.reward(order[1], rem[0]) == 1.0 and tg.reward(STOP, kinds["strag"]) == 1.0


def test_the_judge():
    row = {"phases": ["A", "B", "C"], "declared": ["A"]}
    assert MR.judge("b", row, STOP, p7.hit) == ("missing", True) and MR.judge(STOP, row, STOP, p7.hit) == ("stop", False)
    assert MR.judge("A", row, STOP, p7.hit) == ("repeat", False) and MR.judge("Zed", row, STOP, p7.hit) == ("outsider", False)
    done = {"phases": ["A"], "declared": ["A"]}
    assert MR.judge(STOP, done, STOP, p7.hit) == ("stop", True) and MR.judge("B", done, STOP, p7.hit) == ("outsider", False)


def test_the_rows_build_from_the_pool():
    rows = MR.build(n_tuples=1, ns=(2, 3))
    assert {r["form"] for r in rows} == {"libs", "raman"} and {r["cat"] for r in rows} >= {"first", "declared", "stop", "remainder"}
    assert all(r["prompt"].startswith("<|fim_prefix|><sample>") and r["prompt"].endswith("<|fim_middle|>") for r in rows)
    assert MR.build(n_tuples=1, ns=(2, 3)) == rows  # deterministic


def test_the_training_population():
    forbid = MR.probe_pairs()
    probe = MR.CS.pool_and_tuples(MR.CS.SEED, 5)[0]  # a slice of the registered draw
    assert tuple(sorted(probe[0][:2])) in forbid and len(forbid) > 4000
    assert MR.clean_tuples([probe[0], ["x", "y", "z"]], forbid) == [["x", "y", "z"]]
    assert [MR.category({"cat": "declared", "k": k}) for k in (1, 2, 3, 6)] == ["m_dec1", "m_dec2", "m_dec3p", "m_dec3p"]
    train, held, notes = MR.population([2], 12, 0.25, tg.held_out, ns=(1, 2, 3))
    assert set(train) == set(MR.CATEGORIES) and notes["tuples_kept"] <= 12 and notes["tuples_held"] >= 1
    rows = [r for v in train.values() for r in v] + [r for v in held.values() for r in v]
    assert all(not any(tuple(sorted((a, b))) in forbid for i, a in enumerate(r["phases"]) for b in r["phases"][i + 1 :]) for r in rows)
    assert {tuple(r["pair"]) for v in train.values() for r in v}.isdisjoint({tuple(r["pair"]) for v in held.values() for r in v})  # a tuple is the eval's or the stream's
    assert {r["n"] for r in rows} == {1, 2, 3} and {r["kind"] for r in rows} == {"x8:elslot", "x8:slot"} and len({r["scheme"] for r in rows}) > 1
    one = [r for r in rows if r["n"] == 1]
    assert {r["category"] for r in one} == {"m_first", "m_stop"} and all(tg.reward(tg.STOP, r) == 1.0 for r in one if r["category"] == "m_stop")
    try:
        MR.population([1], 4, 0.1, tg.held_out)
        raise AssertionError("the probe's seed must be refused")
    except ValueError:
        pass


def test_the_trainer_takes_the_multi_population():
    assert tg.MULTI == MR.CATEGORIES and set(tg.MULTI) <= set(tg.CATEGORIES) and all(tg.DEFAULT_WEIGHTS[c] == 0.0 for c in tg.MULTI)
    cfg = {"corpus": [], "holdout_frac": 0.25, "multi_seeds": "2", "multi_tuples": 10, "seed": 1}
    train, held, notes = tg.population(cfg)
    assert notes["multi"]["tuples_kept"] <= 10 and sum(len(train[c]) for c in tg.MULTI) > 0 and not train["pair2"]
    w = tg.parse_weights("pair2=0,single_stop=0,pair_stop=0,triple=0,m_first=1,m_dec1=1,m_stop=1")
    stream = tg.make_stream(cfg, train, w)
    drawn = stream.draw(40)
    assert {r["category"] for r in drawn} <= {"m_first", "m_dec1", "m_stop"} and {tg.form(r) for r in drawn} == {"libs", "raman"}
    slices = tg.eval_slices(held, [], 8, 1)
    assert any(slices[c] for c in tg.MULTI)
