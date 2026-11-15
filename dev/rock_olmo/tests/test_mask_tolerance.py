"""mask_tolerance (§31e): the three arms' blocks, the chain's own elements line, the registered rules and the sums."""

from __future__ import annotations

import chain_product as C
import mask_tolerance as M

F = frozenset
# six bands: 100 / 200 the leader's own, 300 shared, 400 / 500 / 600 the follower's own
BANDS = [(100, F({0})), (200, F({0})), (300, F({0, 1})), (400, F({1})), (500, F({1})), (600, F({1}))]


def test_the_three_blocks_differ_in_the_mask_alone():
    b = M.blocks(BANDS, {100, 300, 400}, 0)
    assert b == {"as assigned": [200, 500, 600], "whole mask": [400, 500, 600], "no mask": [100, 200, 300, 400, 500, 600]}
    assert M.blocks(BANDS, {100, 200, 300, 400, 500}, 0)["as assigned"] is None  # one band left: the chain asks no second name
    assert M.blocks(BANDS, set(), 0)["as assigned"] is None  # no first assignment
    assert M.blocks(BANDS, {400, 500, 600}, 1)["whole mask"] == [100, 200]  # the gold first phase second in the sample's order


def test_the_line_is_the_chains_own():
    r = {"read": "C Ca Fe O S", "model_names": ["Alphaite"], "name_elements": {"Alphaite": "Ca O"}}
    assert M.chain_line(r) == "C Fe S"  # the model's read less its own recall, the leader's C left in
    assert M.chain_line(r | {"name_elements": {"Alphaite": "C Ca Fe O S"}}) is None and M.chain_line(r | {"read": None}) is None


def test_the_registered_rules():
    assert M.works(2 / 3, 1.0, 1 / 3) == "THE PARTIAL MASK WORKS" and M.works(0.4, 0.9, 0.2) == "THE PARTIAL MASK KEEPS UNDER HALF"
    assert M.works(0.5, 0.5, 0.5) == "THE PARTIAL MASK KEEPS UNDER HALF" and M.works(None, 0.9, 0.2) == "no read"  # a whole mask adding nothing: nothing to keep
    assert M.makes_delta(0.2, 0.4) == "THE PARTIAL MASK MAKES MOST OF THE DELTA" and M.makes_delta(0.1, 0.3) == "UNDER HALF OF THE DELTA IS THE PARTIAL MASK'S"
    assert M.holds(0.12, 0.103) == "THE ESTIMATE HOLDS" and M.holds(0.14, 0.103) == "THE ESTIMATE IS OFF BY MORE THAN THREE POINTS" and M.holds(None, 0.1) == "no read"
    assert M.holds(0.12, None) == "no estimate on record" and M.ESTIMATES["p31f-s2a"] == {True: 0.103, False: 0.208}


def _row(names, groups, every, part=False):
    return {"gold": ["Alphaite", "Betaite"], "model_names": names, "groups": groups, "model_every": every, "model_exact_set": every, "partition_right": part}


def test_the_sums_over_planted_chains():
    chains = [_row(["Alphaite", "Betaite"], [[100, 200, 300], [400, 500, 600]], True, True)] * 3 + [_row(["Alphaite", "Gammaite"], [[100, 200, 300], [400, 500, 600]], False)]
    chains += [_row(["Alphaite", "Betaite"], [[100, 200, 300, 400], [500, 600]], True)] * 2 + [_row(["Alphaite"], [[100, 300]], False)]
    chains += [_row(["Betaite", "Alphaite"], [[400, 500, 600], [100, 200, 300]], True, True)] + [_row(["Gammaite"], [[100]], False)] * 2
    facts = [C.facts(r, BANDS, 0) for r in chains]
    arms = lambda cls, a, w, n: [{"cls": cls, "arm": arm, "ok": ok} for arm, ok in zip(M.ARMS, (a, w, n))]  # noqa: E731
    rows = arms(C.LEFT[0], True, True, False) * 3 + arms(C.LEFT[0], False, False, False)  # the clean class: as assigned is the whole mask
    rows += arms(C.LEFT[2], True, True, True) + arms(C.LEFT[2], True, True, False) + arms(C.LEFT[3], False, True, False)
    S = M.summarize(facts, rows)
    assert S["n"] == 10 and S["headline"] == 0.6 and abs(S["exact"] - 0.3) < 1e-9 and abs(S["delta"] - 0.3) < 1e-9
    assert [c["cls"] for c in S["classes"]] == [C.LEFT[0], C.LEFT[2], C.LEFT[3]] and [c["share"] for c in S["classes"]] == [0.4, 0.2, 0.1]
    assert abs(S["partial_share"] - 0.3) < 1e-9 and abs(S["partial"]["as assigned"] - 2 / 3) < 1e-9 and S["partial"]["whole mask"] == 1.0
    assert abs(S["via_partial"] - 0.2) < 1e-9 and abs(S["own"] - 0.1) < 1e-9 and abs(S["without"] - 0.1) < 1e-9  # two of the partial chains named; one would be with no mask
    assert abs(S["gain_whole"] - 0.1) < 1e-9 and abs(S["gain_none"] + 0.4) < 1e-9  # a whole mask recovers the leaky chain; no mask loses four


def test_what_the_second_step_came_to():
    base = {"ok": False, "right": False, "ends": None}
    assert M.answered(base | {"ok": True, "right": True}) == "the follower, kept" and M.answered(base | {"right": True}) == "the follower, dropped by its assignment"
    assert [M.answered(base | {"ends": e}) for e in ("the stop", "the leader again", "none", None)] == ["the stop", "the leader again", "none", "another mineral"]
