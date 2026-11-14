"""chain_product (§31e): a chain's place on the exact path, the steps' product and where the named chains come from."""

from __future__ import annotations

import chain_product as C

F = frozenset
# six bands: 100 / 200 the leader's own, 300 shared, 400 / 500 / 600 the follower's own
BANDS = [(100, F({0})), (200, F({0})), (300, F({0, 1})), (400, F({1})), (500, F({1})), (600, F({1}))]


def _row(names, groups, every, exact=None, part=False):
    return {"gold": ["Alphaite", "Betaite"], "model_names": names, "groups": groups, "model_every": every, "model_exact_set": every if exact is None else exact, "partition_right": part}


def test_a_chains_place_on_the_exact_path():
    whole = C.facts(_row(["Alphaite", "Betaite"], [[100, 200, 300], [400, 500, 600]], True, part=True), BANDS, 0)
    assert whole["first"] == C.FIRST[0] and whole["left"] == C.LEFT[0] and whole["strict"] == 4 and whole["wrong_bands"] == 0
    assert C.facts(_row(["Alphaite", "Betaite"], [[100, 200, 300], [400, 500]], True), BANDS, 0)["strict"] == 3  # the second assignment short
    assert C.facts(_row(["Alphaite", "Gammaite"], [[100, 200, 300], [400, 500, 600]], False), BANDS, 0)["strict"] == 2  # the second name wrong
    short = C.facts(_row(["Alphaite", "Betaite"], [[100, 200, 300, 400], [500, 600]], True), BANDS, 0)
    assert short["left"] == C.LEFT[2] and short["strict"] == 1 and short["every"] and short["wrong_bands"] == 1  # named all the same, off the path
    assert C.facts(_row(["Alphaite"], [[100, 300]], False), BANDS, 0)["left"] == C.LEFT[3]  # 200 left in
    assert C.facts(_row(["Alphaite"], [[100, 300, 400]], False), BANDS, 0)["left"] == C.LEFT[4]
    assert C.facts(_row(["Alphaite"], [[100, 200]], False), BANDS, 0)["left"] == C.LEFT[1]  # only the shared band stays
    assert C.facts(_row(["Alphaite"], [[100, 200, 300, 400, 500]], False), BANDS, 0)["left"] == C.LEFT[5]  # one band left: no second ask
    assert C.facts(_row(["Alphaite"], [], False), BANDS, 0)["left"] == C.LEFT[6]
    swapped = C.facts(_row(["Betaite", "Alphaite"], [[400, 500, 600], [100, 200, 300]], True, part=True), BANDS, 0)
    assert swapped["first"] == C.FIRST[1] and swapped["strict"] == 0 and swapped["every"]
    assert C.facts(_row(["Gammaite"], [[100]], False), BANDS, 0)["first"] == C.FIRST[2]
    # the gold first phase second in the sample's own order (lead 1): its own bands are 400 - 600, the shared band goes with it
    assert C.facts(_row(["Alphaite", "Betaite"], [[300, 400, 500, 600], [100, 200]], True), BANDS, 1)["strict"] == 4
    assert C.facts(_row(["Alphaite", "Betaite"], [[400, 500, 600], [100, 200, 300]], True), BANDS, 1)["left"] == C.LEFT[1]


def _chains():
    rows = [_row(["Alphaite", "Betaite"], [[100, 200, 300], [400, 500, 600]], True, part=True)] * 2  # the exact path
    rows += [_row(["Alphaite", "Betaite"], [[100, 200, 300], [400, 500]], True)]  # clean, named, the second assignment short
    rows += [_row(["Alphaite", "Gammaite"], [[100, 200, 300], [400, 500, 600]], False)]  # clean, the second name wrong
    rows += [_row(["Alphaite", "Betaite"], [[100, 200, 300, 400], [500, 600]], True)] * 2  # short remainder, named all the same
    rows += [_row(["Alphaite"], [[100, 300]], False)]  # the leader's band left in, not named
    rows += [_row(["Betaite", "Alphaite"], [[400, 500, 600], [100, 200, 300]], True, part=True)]  # the other order
    rows += [_row(["Gammaite"], [[100]], False)] * 2
    return [C.facts(r, BANDS, 0) for r in rows]


def test_the_product_is_the_share_of_chains_on_the_exact_path():
    s = C.steps(_chains())
    assert s["n"] == 10 and s["first"] == 0.7 and abs(s["whole1"] - 4 / 7) < 1e-9 and s["second"] == 0.75 and abs(s["whole2"] - 2 / 3) < 1e-9
    assert abs(s["product"] - 0.2) < 1e-9 and abs(s["names_product"] - 0.3) < 1e-9  # two of ten on the path; three named on a clean remainder
    assert s["part"] == 0.3 and s["every"] == 0.6  # the other order is right as well; the short remainders were named all the same
    assert C.steps([])["product"] is None


def test_the_parts_sum_to_the_headline():
    D = _chains()
    B = C.budget(D)
    assert abs(sum(b["share"] for b in B) - 1) < 1e-9 and abs(sum(b["yield"] for b in B) - C.steps(D)["every"]) < 1e-9
    by = {(b["first"], b["left"]): b for b in B}
    assert by[(C.FIRST[0], C.LEFT[0])]["share"] == 0.4 and by[(C.FIRST[0], C.LEFT[0])]["every"] == 0.75
    assert by[(C.FIRST[0], C.LEFT[2])]["every"] == 1.0 and by[(C.FIRST[1], None)]["yield"] == 0.1 and by[(C.FIRST[2], None)]["every"] == 0.0
