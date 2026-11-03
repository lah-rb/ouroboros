"""xml6_demo (2026-11-03): the audit's failure patterns over probe rows, and the page template's tokens."""

from __future__ import annotations

import importlib.util
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mod(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pre = _mod("xml6_demo/precompute.py", "xml6_precompute")


def slot(k, gold_name, answer, ok, sub="raman", gold=("Quartz", "Calcite")):
    return {"step": "slot", "cond": "mixture", "sub": sub, "n": 2, "phase_index": k, "gold_name": gold_name, "answer": answer, "ok": ok, "gold": list(gold)}


def test_a_wrong_slot_answer_is_classed_by_what_it_names():
    names = {"Quartz", "Calcite", "Dolomite"}
    assert pre.slot_class(slot(0, "Quartz", "Quartz", True), names) == "right"
    assert pre.slot_class(slot(0, "Quartz", "Calcite", False), names) == "the other phase"
    assert pre.slot_class(slot(1, "Calcite", "Quartz", False), names) == "repeated the major"
    assert pre.slot_class(slot(1, "Calcite", "Dolomite", False), names) == "another trained species"
    assert pre.slot_class(slot(1, "Calcite", "Quartzite-X", False), names) == "not a trained name"
    assert pre.slot_class(slot(1, "Calcite", "", False), names) == "nothing written"


def test_slot_identity_pairs_the_two_slots_of_a_sample_and_splits_by_slot_one():
    rows = [slot(0, "Quartz", "Dolomite", False), slot(1, "Calcite", "dolomite", False),  # slot 1 wrong, slot 2 repeats it
            slot(0, "Quartz", "Quartz", True, gold=("Quartz", "Gypsum")), slot(1, "Gypsum", "Gypsum", True, gold=("Quartz", "Gypsum")),
            slot(0, "Quartz", "Quartz", True, sub="raman+libs", gold=("Quartz", "Albite")), slot(1, "Albite", "Quartz", False, sub="raman+libs", gold=("Quartz", "Albite"))]  # fmt: skip
    got = pre.slot_identity({1: rows})
    assert got == {"libs|right": {"same": 1, "n": 1, "share": 1.0}, "raman|right": {"same": 0, "n": 1, "share": 0.0}, "raman|wrong": {"same": 1, "n": 1, "share": 1.0}}


def test_label_patterns_count_the_confusion_and_whole_samples():
    lab = lambda b, g, w, a="A": {"step": "label", "cond": "mixture", "sub": "raman", "n": 2, "a": a, "b": "B", "share": 0.25, "gold": ["A", "B"], "band": b, "gold_label": g, "label": w, "ok": g == w}  # noqa: E731
    rows = [lab(1, 1, 1), lab(2, 2, 1), lab(3, 0, 1), lab(1, 1, 1, "C"), lab(2, 2, 2, "C")]
    got = pre.label_patterns({1: rows})
    assert got["samples"] == 2 and got["every_band_1"] == 0.5 and got["any_2"] == 0.5 and got["partition_right"] == 0.5
    assert [0, 1, 1] in got["confusion"] and [2, 1, 1] in got["confusion"] and [2, 2, 1] in got["confusion"]


def test_read_patterns_split_dropped_from_added_elements():
    rd = lambda gold, got: {"step": "read", "cond": "mixture", "gold_elements": gold, "elements": got, "ok": gold == got}  # noqa: E731
    got = pre.read_patterns({1: [rd("C Ca O Si", "C Ca O"), rd("Fe O S", "Fe O S"), rd("Cu O", "Cu O Zn")]})["mixture"]
    assert got["n"] == 3 and got["wrong"] == 2 and got["kinds"] == {"missing only": 1, "extra only": 1} and got["missed"] == [("Si", 1)]


def test_the_template_carries_each_token_once():
    t = open(os.path.join(HERE, "xml6_demo", "template.html"), encoding="utf-8").read()
    assert t.count("<!--@@FONTS@@-->") == 1 and t.count("@@DATA@@") == 1 and t.startswith("<title>The xml6 Audit</title>")
