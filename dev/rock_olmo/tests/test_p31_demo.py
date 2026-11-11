"""The p31 demo's pattern functions: the mask summary over assign rows, why a two-phase assign chain fell short; and the
template carries the theme tokens, the data and fonts slots, and the smoke hook."""

from __future__ import annotations

import importlib.util
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name: str, path: str):  # the demos' precompute modules share a file name: load this one under its own
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pc = _load("p31_demo_precompute", os.path.join(HERE, "p31_demo", "precompute.py"))


def test_the_mask_summary():
    rows = [{"band_acc": 1.0, "all_ones_acc": 0.5, "exact": True, "precision": 1.0, "recall": 1.0, "parsed": True},
            {"band_acc": 0.5, "all_ones_acc": 0.5, "exact": False, "precision": None, "recall": 0.0, "parsed": True}]
    s = pc.mask_summary(rows)
    assert s["n"] == 2 and s["band_acc"] == 0.75 and s["exact"] == 0.5 and s["precision"] == 1.0 and s["recall"] == 0.5
    assert pc.mask_summary([]) == {}


def test_why_an_assign_chain_fell_short():
    base = {"model_every": False, "model_first_ok": True, "assign_failed": None, "model_stop": False, "leftover": [1, 2, 3, 4, 5], "model_names": ["A"]}
    assert pc.assign_failure({**base, "model_every": True}) == "every phase named"
    assert pc.assign_failure({**base, "model_first_ok": False}) == "the first name wrong"
    assert pc.assign_failure({**base, "assign_failed": "gated"}).startswith("the second name's assignment under 2")
    assert pc.assign_failure({**base, "assign_failed": "empty"}) == "the first assignment empty"
    assert pc.assign_failure({**base, "model_stop": True}) == "stopped after the first phase"
    assert pc.assign_failure({**base, "leftover": [1]}) == "the first assignment left under 2 bands"
    assert pc.assign_failure(base) == "the second name not kept (a repeat or no name)"
    # a kept wrong second name is the second name, whatever its own assignment left (§31b Erratum)
    assert pc.assign_failure({**base, "model_names": ["A", "B"], "leftover": [1]}) == "the second name wrong"


def test_the_template_has_the_tokens_the_slots_and_the_smoke_hook():
    t = open(os.path.join(HERE, "p31_demo", "template.html"), encoding="utf-8").read()
    assert t.startswith("<title>The p31 Assign Demo</title>") and t.count("@@DATA@@") == 1 and t.count("<!--@@FONTS@@-->") == 1
    assert '@media (prefers-color-scheme: dark)' in t and ':root[data-theme="dark"]' in t and '"#smoke"' in t
