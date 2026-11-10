"""The §31 probe additions: the assign prompt is corpus_xml9's bytes; the mask parser and scorer; the gold-prefix assign
run and the model-assignment chain on a stub generator partition the block as the owners say."""

from __future__ import annotations

import argparse

import pytest

import corpus_xml2 as x2
import corpus_xml4 as x4
import corpus_xml9 as x9
import probe_xml7 as p7

LIBS = ([(193.09, 100.0), (251.61, 100.0)], 10000)


def mix(libs=None) -> x2.Sample:
    # block order 128 156 205 282 300 465 712 1086 1435: Quartz owns 128, 205, 465; 282 is shared; 300 is an impurity;
    # Calcite owns 156, 712, 1086, 1435 (four own bands, so the remainder after Quartz clears the chain's FLOOR)
    bands = [(1086, 0.8, frozenset({1})), (465, 1.0, frozenset({0})), (282, 0.4, frozenset({0, 1})), (205, 0.3, frozenset({0})),
             (300, 0.1, frozenset()), (128, 0.2, frozenset({0})), (712, 0.3, frozenset({1})), (156, 0.2, frozenset({1})), (1435, 0.2, frozenset({1}))]  # fmt: skip
    return x2.Sample(bands, 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2")


def test_the_assign_prompt_is_the_corpus_bytes():
    names = ["Quartz", "Calcite"]
    for s, el in ((mix(LIBS), "C Ca O Si"), (mix(), None)):
        remaining = sorted(s.bands, key=lambda x: x[0])
        assert p7.assign_prompt9(s, names, 0, remaining, el) == x4.prompt(x9.assign_parts(s, names, 0, remaining))
        rem2 = [b for b in remaining if 0 not in b[2]]
        assert p7.assign_prompt9(s, names, 1, rem2, el) == x4.prompt(x9.assign_parts(s, names, 1, rem2))
    assert x4.elements_of(mix(LIBS)) == "C Ca O Si"


def test_the_mask_parser_and_scorer():
    assert p7.parse_mask("1 0 1 1", 4) == [1, 0, 1, 1]
    assert p7.parse_mask("1 0 1 1</assign>\n</sample>", 4) == [1, 0, 1, 1]
    assert p7.parse_mask("1 0 1 1 0 0", 4) == [1, 0, 1, 1] and p7.parse_mask("1 0", 4) is None and p7.parse_mask("Quartz", 2) is None
    sc = p7.score_mask([1, 0, 1, 1], [1, 1, 1, 0])
    assert sc["band_acc"] == 0.5 and sc["exact"] is False and sc["all_ones_acc"] == 0.75 and sc["precision"] == pytest.approx(2 / 3) and sc["recall"] == pytest.approx(2 / 3)
    assert p7.score_mask([1, 1], [1, 1])["exact"] is True
    sc0 = p7.score_mask(None, [1, 0])
    assert sc0["band_acc"] == 0.0 and sc0["parsed"] is False and sc0["precision"] is None


def test_run_assign_asks_the_gold_prefixes_and_scores_the_masks(monkeypatch):
    it = {"cond": "mixture", "sub": "raman", "share": 0.5, "a": "Quartz", "b": "Calcite", "gold": ["Quartz", "Calcite"], "sample": mix()}
    monkeypatch.setattr(p7, "items_for", lambda args: [it])
    seen = []

    def gen(prompts, step):
        assert step == "assign"
        seen.extend(prompts)
        return ["1 0 1 1 0 1 0 0 0", "0 0 0 0 0"]  # Quartz right over the whole block; Calcite wrong over the remainder 156 300 712 1086 1435

    rows = p7.run_assign(argparse.Namespace(), gen, None)
    assert [r["k"] for r in rows] == [0, 1] and rows[0]["gold_mask"] == [1, 0, 1, 1, 0, 1, 0, 0, 0] and rows[1]["gold_mask"] == [1, 0, 1, 1, 1]
    assert rows[0]["exact"] and rows[0]["band_acc"] == 1.0 and rows[1]["band_acc"] == pytest.approx(0.2) and not rows[1]["exact"]
    assert rows[0]["names"] == ["Quartz"] and rows[1]["names"] == ["Quartz", "Calcite"] and rows[1]["all_ones_acc"] == pytest.approx(0.8)
    assert "2 0 5</band>" in seen[0] and "2 0 5</band>" not in seen[1] and '<assign id="2" content="bands">' in seen[1]


def test_drive_assign_partitions_the_block_with_the_models_own_masks(monkeypatch):
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    items = [{"cond": "mixture", "sub": "raman", "gold": ["Quartz", "Calcite"], "sample": mix()}]
    slot_answers = iter(["Quartz", "Calcite", p7.STOP, p7.STOP])

    def gen(prompts, step):
        if not prompts:
            return []
        if step == "slot":
            return [next(slot_answers) for _ in prompts]
        if step == "elements":
            return ["O Si" if "Quartz" in p else "C Ca O" for p in prompts]
        if step == "assign":
            return ["1 0 1 1 0 1 0 0 0" if p.count("<band") == 9 else "1 0 1 1 1" for p in prompts]
        raise AssertionError(step)

    res = p7.drive_assign(gen, items, p7.Fmt8())
    r = res[0]
    assert r["names"] == ["Quartz", "Calcite"] and r["groups"] == [[128, 205, 282, 465], [156, 712, 1086, 1435]] and r["leftover"] == [300]
    assert r["masks"] == {"Quartz": [1, 0, 1, 1, 0, 1, 0, 0, 0], "Calcite": [1, 0, 1, 1, 1]} and r["assign_failed"] is None
    sc = p7.score_chain(items[0], r)
    assert sc["bands_right"] == 1.0 and sc["partition_right"] is True and sc["model_every"] and sc["model_exact_set"]
    # an empty assignment ends the chain
    slot_answers2 = iter(["Quartz", p7.STOP])

    def gen2(prompts, step):
        if not prompts:
            return []
        if step == "slot":
            return [next(slot_answers2) for _ in prompts]
        if step == "elements":
            return ["O Si" for _ in prompts]
        return ["0 0 0 0 0 0 0 0 0" for _ in prompts]

    r2 = p7.drive_assign(gen2, [{"cond": "mixture", "sub": "raman", "gold": ["Quartz", "Calcite"], "sample": mix()}], p7.Fmt8())[0]
    assert r2["names"] == ["Quartz"] and r2["assign_failed"] == "empty" and r2["groups"] == [[]] and len(r2["leftover"]) == 9


def test_the_fresh_variant_asks_slot_1_on_the_remainder_and_gates_a_thin_assignment(monkeypatch):
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    monkeypatch.setattr(p7, "ASSIGN_NAMES", "fresh")
    seen = []

    def gen(prompts, step):
        if not prompts:
            return []
        if step == "slot":
            seen.extend(prompts)
            return ["Quartz" if p.count("<band") == 9 else "Calcite" for p in prompts]
        if step == "elements":
            return ["O Si" if "Quartz" in p else "C Ca O" for p in prompts]
        if step == "assign":
            return ["1 0 1 1 0 1 0 0 0" if p.count("<band") == 9 else "1 0 1 1 1" for p in prompts]
        raise AssertionError(step)

    r = p7.drive_assign(gen, [{"cond": "mixture", "sub": "raman", "gold": ["Quartz", "Calcite"], "sample": mix()}], p7.Fmt8())[0]
    remainder_slot = [p for p in seen if p.count("<band") == 5][0]
    assert '<phase id="1"><species>' in remainder_slot and "Quartz" not in remainder_slot  # slot 1 on the remainder, no names declared
    assert r["names"] == ["Quartz", "Calcite"] and r["groups"][1] == [156, 712, 1086, 1435]

    def gen_thin(prompts, step):
        if not prompts:
            return []
        if step == "slot":
            return ["Quartz" if p.count("<band") == 9 else "Calcite" for p in prompts]
        if step == "elements":
            return ["O Si" for _ in prompts]
        return ["1 0 1 1 0 1 0 0 0" if p.count("<band") == 9 else "0 0 0 1 0" for p in prompts]

    r2 = p7.drive_assign(gen_thin, [{"cond": "mixture", "sub": "raman", "gold": ["Quartz", "Calcite"], "sample": mix()}], p7.Fmt8())[0]
    assert r2["names"] == ["Quartz"] and r2["assign_failed"] == "gated" and r2["leftover"] == [156, 300, 712, 1086, 1435]


def test_a_later_phase_is_asked_down_to_the_sets_minor_floor(monkeypatch):
    """A two-band minor (the mf2 sets' minor floor) is asked for when ASSIGN_MIN is 2, and cut off at the primary's 4."""
    bands = [(205, 0.3, frozenset({0})), (465, 1.0, frozenset({0})), (128, 0.2, frozenset({0})), (282, 0.4, frozenset({0})), (712, 0.3, frozenset({1})), (1086, 0.8, frozenset({1}))]
    s = x2.Sample(bands, 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], None, "mix2")
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    monkeypatch.setattr(p7, "ASSIGN_NAMES", "fresh")

    def gen(prompts, step):
        if not prompts:
            return []
        if step == "slot":
            return ["Quartz" if p.count("<band") == 6 else "Calcite" for p in prompts]
        if step == "elements":
            return ["O Si" if "Quartz" in p else "C Ca O" for p in prompts]
        return ["1 1 1 1 0 0" if p.count("<band") == 6 else "1 1" for p in prompts]

    item = lambda: [{"cond": "mixture", "sub": "raman", "gold": ["Quartz", "Calcite"], "sample": s}]  # noqa: E731
    monkeypatch.setattr(p7, "ASSIGN_MIN", 4)
    r4 = p7.drive_assign(gen, item(), p7.Fmt8())[0]
    assert r4["names"] == ["Quartz"] and r4["leftover"] == [712, 1086]
    monkeypatch.setattr(p7, "ASSIGN_MIN", 2)
    r2 = p7.drive_assign(gen, item(), p7.Fmt8())[0]
    assert r2["names"] == ["Quartz", "Calcite"] and r2["groups"] == [[128, 205, 282, 465], [712, 1086]] and r2["leftover"] == []


def test_the_written_bands_parse_to_the_mask_with_their_extras(monkeypatch):
    """§31b: xml10's completion maps onto the block's positions, so p31b scores on p31's mask; a band not in the block
    is stray (not a mark), a repeat marks once, nothing written is unparsed."""
    pos = [128, 156, 205, 282, 300]
    m, ex = p7.parse_written("<band>1 2 8</band><band>2 0 5</band><band>2 8 2</band></assign>\n</sample>", pos)
    assert m == [1, 0, 1, 1, 0] and ex == {"n_written": 3, "stray": 0, "repeats": 0, "in_order": True, "complete": True}
    m, ex = p7.parse_written("<band>2 0 5</band><band>1 2 8</band><band>2 0 5</band><band>9 9 9</band><band>1 0", pos)
    assert m == [1, 0, 1, 0, 0] and ex["stray"] == 1 and ex["repeats"] == 1 and not ex["in_order"] and not ex["complete"]  # cut inside an element
    assert p7.parse_written("<band>1 2 8</band><band>2 0 5</band>", pos)[1]["complete"]  # the EOS is not returned: a whole last band is complete
    assert p7.parse_written("</assign>", pos)[0] is None
    monkeypatch.setattr(p7, "ASSIGN_FORM", "bands")
    assert p7.parse_assign("<band>1 5 6</band>", pos)[0] == [0, 1, 0, 0, 0]
    monkeypatch.setattr(p7, "ASSIGN_FORM", "mask")
    assert p7.parse_assign("0 1 0 0 0", pos) == ([0, 1, 0, 0, 0], {})


def test_run_assign_in_the_written_form_scores_on_the_same_gold(monkeypatch):
    it = {"cond": "mixture", "sub": "raman", "share": 0.5, "a": "Quartz", "b": "Calcite", "gold": ["Quartz", "Calcite"], "sample": mix()}
    monkeypatch.setattr(p7, "items_for", lambda args: [it])
    monkeypatch.setattr(p7, "ASSIGN_FORM", "bands")
    out = ["<band>1 2 8</band><band>2 0 5</band><band>2 8 2</band><band>4 6 5</band></assign>", "<band>1 5 6</band><band>7 1 2</band></assign>"]
    rows = p7.run_assign(argparse.Namespace(), lambda prompts, step: out[: len(prompts)], None)
    assert rows[0]["gold_mask"] == [1, 0, 1, 1, 0, 1, 0, 0, 0] and rows[0]["exact"] and rows[0]["n_written"] == 4
    assert rows[1]["pred_mask"] == [1, 0, 1, 0, 0] and rows[1]["band_acc"] == pytest.approx(0.6) and rows[1]["assign_form"] == "bands"
    text = p7.report_assign([{**r, "model": "m"} for r in rows])
    assert "The bands written out" in text and "| m | 2 | 3.00 | 4.00 | 0.0 |" in text
