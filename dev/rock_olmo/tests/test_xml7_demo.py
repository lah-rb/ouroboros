"""The xml7 chain demo's pattern functions: what a slot answer is, how a set read goes wrong, why a chain fell short;
and the template carries the theme tokens and the data slot."""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "xml7_demo"))

import precompute as pc  # noqa: E402
import probe_xml7 as p7  # noqa: E402


def test_what_a_slot_answer_is():
    gold = ["Quartz", "Calcite"]
    trained = {"Quartz", "Calcite", "Dolomite"}
    assert pc.slot_class("Calcite", ["Calcite"], ["Quartz"], gold, trained) == "right"
    assert pc.slot_class(p7.STOP, ["Calcite"], ["Quartz"], gold, trained) == "stopped early"
    assert pc.slot_class(p7.STOP, [], ["Quartz", "Calcite"], gold, trained) == "right"
    assert pc.slot_class("Quartz", ["Calcite"], ["Quartz"], gold, trained) == "repeated an earlier name"
    assert pc.slot_class("Calcite", ["Quartz"], [], gold, trained) == "the other phase"
    assert pc.slot_class("Dolomite", ["Calcite"], ["Quartz"], gold, trained) == "another trained species"
    assert pc.slot_class("Quartzite", ["Calcite"], ["Quartz"], gold, trained) == "not a trained name"


def test_set_reads_and_chain_failures():
    assert pc.set_kind("C Ca O", "C Ca O") == "right" and pc.set_kind("C O", "C Ca O") == "missing only"
    assert pc.set_kind("C Ca O Si", "C Ca O") == "extra only" and pc.set_kind("C O Si", "C Ca O") == "both"
    base = {"checked_every": False, "checked_first_ok": True, "leftover": [1, 2, 3]}
    assert pc.chain_failure({**base, "checked_every": True}) == "every phase named"
    assert pc.chain_failure({**base, "checked_first_ok": False}) == "the first name wrong"
    assert pc.chain_failure(base) == "the first recall left under 4 bands"
    assert pc.chain_failure({**base, "leftover": [1, 2, 3, 4]}) == "the remainder named wrong or claimed under 4"


def test_the_template_has_the_tokens_and_the_data_slot():
    t = open(os.path.join(HERE, "xml7_demo", "template.html"), encoding="utf-8").read()
    assert "@@DATA@@" in t and "<!--@@FONTS@@-->" in t and t.startswith("<title>The xml7 Chain Demo</title>")
    assert ':root:not([data-theme="light"])' in t and ':root[data-theme="dark"]' in t and "env(safe-area-inset-left" in t
