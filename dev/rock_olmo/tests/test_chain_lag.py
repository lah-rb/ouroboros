"""chain_lag (§31e): one two-phase fresh assign chain read against the gold owners -- what the first assignment left and
where the chain ended -- and the tables over classified chains."""

from __future__ import annotations

import chain_lag as C

POS = [100, 200, 300, 400, 500, 600]
OWN = [frozenset({0}), frozenset({0}), frozenset({0, 1}), frozenset({1}), frozenset({1}), frozenset({1})]  # the lead's 100 200 300; the other's own 400 500 600


def row(names, groups, **kw):
    return {"gold": ["A", "B"], "model_names": names, "groups": groups, "model_every": [n.lower() for n in names] == ["a", "b"], **kw}


def test_a_chain_against_the_gold_owners():
    c = C.classify(row(["A", "B"], [[100, 200, 300], [400, 500, 600]]), POS, OWN, 0)
    assert c["first"] and c["whole"] and c["left"] == "exactly the other phase's" and c["n_left"] == 3 and c["end"] == "the second name right" and c["every"]
    c = C.classify(row(["A", "X"], [[100, 200, 300, 400], [500, 600]]), POS, OWN, 0)  # the first phase took one of the other's
    assert not c["whole"] and c["left"] == "short of the other phase's" and c["end"] == "the second name wrong"
    c = C.classify(row(["A", "B"], [[100, 300], [200, 400, 500, 600]]), POS, OWN, 0)  # it left one of its own behind
    assert c["left"] == "first-phase bands still in it" and c["end"] == "the second name right"
    c = C.classify(row(["A"], [[100, 200, 300, 400, 500]]), POS, OWN, 0)  # one band left: under the floor, no second name asked
    assert c["left"] == "under the floor" and c["end"] == "too few bands left: no second name asked"
    assert C.classify(row(["X", "B"], [[100], [200]]), POS, OWN, 0)["end"] == "the first name wrong"
    assert C.classify(row(["A"], [[100, 200, 300]], assign_failed="gated"), POS, OWN, 0)["end"].endswith("(gated)")
    assert C.classify(row(["A"], [[100, 200, 300]], model_stop=True), POS, OWN, 0)["end"] == "the stop after the first phase"
    assert C.classify(row(["A"], [[]]), POS, OWN, 0)["end"] == "the first assignment empty or unparsed"
    # the gold first phase may be the sample's second: the lead index turns the owners
    c = C.classify({"gold": ["B", "A"], "model_names": ["B", "A"], "groups": [[300, 400, 500, 600], [100, 200]], "model_every": True}, POS, OWN, 1)
    assert c["whole"] and c["left"] == "exactly the other phase's" and c["n_left"] == 2


def test_the_tables_over_chains():
    cls = [C.classify(row(["A", "B"], [[100, 200, 300], [400, 500, 600]]), POS, OWN, 0), C.classify(row(["A", "X"], [[100, 200, 300], [400, 500, 600]]), POS, OWN, 0),
           C.classify(row(["X"], [[100]]), POS, OWN, 0), C.classify(row(["A"], [[100, 200, 300, 400, 500]]), POS, OWN, 0)]  # fmt: skip
    T = C.tables(cls)
    assert T["n"] == 4 and T["first"] == 0.75 and T["every"] == 0.25 and T["whole"] == 2 / 3
    assert T["ends"]["the second name right"] == 0.25 and T["ends"]["the first name wrong"] == 0.25
    assert T["clean"] == {"n": 2, "right": 0.5} and T["by_size"][1] == {"lo": 3, "hi": 3, "n": 2, "right": 0.5}
    assert T["left"]["under the floor"] == 1 / 3
