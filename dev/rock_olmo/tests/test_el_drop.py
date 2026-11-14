"""el_drop (§31e): the chain's elements line against the references', the four arms' lines, the registered rules."""

from __future__ import annotations

import corpus_xml2 as x2
import el_drop as E
import probe_xml7 as p7

F = frozenset


def _row(read: str, recall: str) -> dict:
    return {"read": read, "model_names": ["Alphaite", "Betaite"], "name_elements": {"Alphaite": recall}}


def test_the_line_is_the_models_read_less_its_own_recall():
    lead = F("C Ca O".split())
    d = E.lines(_row("C Ca Fe O S", "C Ca O"), "C Ca Fe O S", lead)
    assert d["line"] == d["ref"] == F({"Fe", "S"}) and d["kind"] == "right"
    assert E.lines(_row("C Ca Fe O S", "Ca O"), "C Ca Fe O S", lead)["kind"] == "the leader's elements left in"  # the recall missed C
    assert E.lines(_row("C Ca Fe O S", "C Ca O S"), "C Ca Fe O S", lead)["kind"] == "the follower's elements dropped"  # the recall claimed S
    assert E.lines(_row("C Ca Fe O S", "Ca O S"), "C Ca Fe O S", lead)["kind"] == "both"
    assert E.kind(F(), F()) == "right"


def test_the_arms_take_the_same_remainder_under_four_lines(monkeypatch):
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    d = E.lines(_row("C Ca Fe O S", "Ca O"), "C Ca Fe O S", F("C Ca O".split()))
    arms = E.arm_lines(d)
    assert arms == {"model": "C Fe S", "reference": "Fe S", "read": "C Ca Fe O S", "none": None}
    assert E.arm_lines(d | {"line": F(), "ref": F()})["model"] is None  # nothing left: no line, as the chain asks it
    s = x2.Sample([(450, 0.3, F({1})), (620, 0.2, F({1}))], 1, True, [("Alphaite", "C Ca O"), ("Betaite", "Fe O S")], ["libs"], "mix2", {}, False)
    prompts = {a: p7.slot_prompt8(s, [], line) for a, line in arms.items()}
    assert "<elements>Fe S</elements>" in prompts["reference"] and "<elements>" not in prompts["none"] and len(set(prompts.values())) == 4
    assert all("Alphaite" not in p and '<phase id="1">' in p for p in prompts.values())  # the name asked fresh, as slot 1


def test_the_registered_rules_and_the_paired_difference():
    assert E.serves((0.019, None, None, 9)) == "THE MODEL'S LINE SERVES" and E.serves((0.02, None, None, 9)) == "A LOOKUP WOULD ADD TWO POINTS OR MORE"
    assert E.drop_pays((0.05, None, None, 9)) == "THE DROP PAYS" and E.drop_pays((0.049, None, None, 9)) == "THE DROP DOES NOT PAY FIVE POINTS"
    assert E.serves((None, None, None, 0)) == "no read" and E.drop_pays((None, None, None, 0)) == "no read"
    a = [{"probe": "dose", "i": i, "gold": ["L", f"F{i % 3}"], "right": True} for i in range(6)]
    b = [{"probe": "dose", "i": i, "gold": ["L", f"F{i % 3}"], "right": i % 2 == 0} for i in range(6)] + [{"probe": "staged", "i": 0, "gold": ["L", "F0"], "right": False}]
    est, lo, hi, n = E.paired(a, b)
    assert n == 6 and est == 0.5 and 0.0 <= lo <= est <= hi <= 1.0  # the staged row has no partner in a: left out
    assert E.paired(a[:1], b)[1] is None  # one follower: no interval


def test_what_was_answered():
    gold = ["Alphaite", "Betaite"]
    assert [E.answer_class(a, gold, "STOP") for a in ("betaite", "Alphaite", "Gammaite", "STOP", "")] == ["right", "the leader again", "another mineral", "the stop", "none"]
