"""The p31d dose demo's pattern functions: a staged mineral's appearances at each checkpoint, the card's choice of probe
mixtures, full MMLU raw and position-debiased, the training log's eval rounds and closing line, the same exposure split
by checkpoint; and the template carries the theme tokens, the data and fonts slots, and the smoke hook."""

from __future__ import annotations

import importlib.util
import os
import random

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name: str, path: str):  # the demos' precompute modules share a file name: load this one under its own
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pc = _load("p31d_demo_precompute", os.path.join(HERE, "p31d_demo", "precompute.py"))


def test_a_minerals_appearances_at_each_checkpoint():
    v = {"base": 200, "by_quarter": [75, 75, 75, 75]}
    assert [pc.seen_at(v, q) for q in range(5)] == [200, 275, 350, 425, 500]


def test_the_cards_mixtures_take_a_partner_each_and_rotate_the_share_and_the_form():
    recs = [{"b": b, "share": s, "sub": sub} for b in ("P", "Q", "R") for s in (0.9, 0.75, 0.5) for sub in ("raman", "raman+libs")]
    ex = pc.pick_examples(recs, 4)
    assert [(e["b"], e["share"], e["sub"]) for e in ex[:3]] == [("P", 0.75, "raman"), ("Q", 0.9, "raman+libs"), ("R", 0.5, "raman")]
    assert len(ex) == 4 and ex[3] is recs[0]  # past the partners, the file's order
    assert pc.pick_examples(recs, 4) == ex  # the same records every build
    only = [{"b": "P", "share": 0.9, "sub": "raman+libs"}]  # a partner without the wanted record gives its first
    assert pc.pick_examples(only) == only and pc.pick_examples([]) == []


def test_mmlu_raw_debiased_and_the_letters():
    # a model that prefers position B whatever the question: every raw answer is B, the debiased read recovers the content
    rng, flat, nested = random.Random(0), [], []
    for _ in range(400):
        t = rng.randrange(4)
        ll = [rng.gauss(0, 0.1) + (2.0 if j == t else 0.0) + (5.0 if j == 1 else 0.0) for j in range(4)]
        flat.append({"target": str(t), "filtered_resps": [[str(x), "False"] for x in ll]})
        nested.append({"target": t, "resps": [[[str(x), "False"]] for x in ll]})
    m = pc.mmlu_read(flat)
    assert m["n"] == 400 and m["letters"] == {"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0}
    assert m["raw"] < 0.35 and m["debiased"] > 0.95
    assert pc.mmlu_read(nested) == m  # lm-eval's unfiltered form reads the same
    assert pc.mmlu_read([]) == {}


def test_the_training_logs_eval_rounds_and_closing_line():
    text = "\n".join([
        "[00:29:14] gated OK",
        "{'eval_fim_loss': '2.588', 'eval_fim_runtime': '11.23', 'epoch': 0, 'num_input_tokens_seen': 0}",
        "{'eval_xml_fim_loss': '1.054', 'eval_xml_fim_runtime': '29.78', 'epoch': 0, 'num_input_tokens_seen': 0}",
        "{'loss': '1.21', 'epoch': '0.01'}",
        "{'eval_fim_loss': '2.6', 'epoch': '0.0208', 'num_input_tokens_seen': 3211264}",
        "{'eval_xml_fim_loss': '1.1', 'epoch': '0.0208', 'num_input_tokens_seen': 3211264}",
        "{'eval_broken",
        "[06:15:10] DONE stage 2: 4701 steps, 154,042,368 tokens, 26.55M tok/h, peak {'cuda:0': 14.96}; endpoint /x/final",
    ])  # fmt: skip
    assert pc.loss_series(text) == [{"step": 0, "fim": 2.588, "xml_fim": 1.054}, {"step": 98, "fim": 2.6, "xml_fim": 1.1}]
    f = pc.run_facts(text)
    assert f["steps"] == 4701 and f["tokens"] == 154042368 and f["tok_h"] == pytest.approx(26.55e6)
    assert pc.run_facts("no closing line") == {} and pc.loss_series("nothing") == []


def test_the_same_exposure_split_by_checkpoint():
    staged = {"a": {"base": 200, "by_quarter": [100] * 4}, "b": {"base": 200, "by_quarter": [600] * 4}}
    points = {"a": [(0, 0.1), (0, 0.2), (0, 0.3), (0, 0.4), (0, 0.5)], "b": [(0, 0.1), (0, 0.6), (0, 0.7), (0, 0.8), (0, 0.9)]}
    out = pc.by_exposure(points, staged, ((0, 300), (300, 700), (700, 10**9)))
    assert [c["n"] for c in out[0]["cells"]] == [2, 0, 0, 0, 0]  # both at 200 at the fork
    assert [c["n"] for c in out[1]["cells"]] == [0, 1, 1, 1, 1] and out[1]["cells"][1] == {"n": 1, "rate": 0.2}  # a at 300 ... 600
    assert out[2]["hi"] is None and [c["rate"] for c in out[2]["cells"]] == [None, 0.6, 0.7, 0.8, 0.9]  # b at 800 and up


def test_mask_strings():
    assert pc.mask_str([1, 0, True, False]) == "1010" and pc.mask_str(None) is None


def test_the_template_has_the_tokens_the_slots_and_the_smoke_hook():
    t = open(os.path.join(HERE, "p31d_demo", "template.html"), encoding="utf-8").read()
    assert t.startswith("<title>The p31d Dose Demo</title>") and t.count("@@DATA@@") == 1 and t.count("<!--@@FONTS@@-->") == 1
    assert "@media (prefers-color-scheme: dark)" in t and ':root[data-theme="dark"]' in t and '"#smoke"' in t
    for token in ("--s-end:", "--s-ctrl:", "--shadow:"):  # the page's own colours: light on :root, dark under the media query and the toggle
        assert t.count(token) == 3, token
    assert ".tip[hidden] { display: none; }" in t  # the tooltip stays hidden without the publisher's reset
