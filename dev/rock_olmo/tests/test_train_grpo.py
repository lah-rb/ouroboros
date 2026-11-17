"""GRPO on the slot-2 decision (§30e): the reward is one for the gold decision only; the held-out split is stable and
leaks no pair; the stream draws by category weight; advantages are group-normalised with no signal from a flat group;
the batch builder aligns completions to the kept logits; the loss's gradient pushes a rewarded completion up."""

from __future__ import annotations

import json
import random

import pytest

import probe_xml7 as p7
import train_grpo as tg

STOP = p7.STOP


def row(phases, declared, kind="x8:elslot"):
    return {"phases": phases, "declared": declared, "kind": kind}


def test_the_reward_is_one_for_the_gold_decision_only():
    pair = row(["Quartz", "Calcite"], ["Quartz"])
    assert tg.reward("Calcite</species></phase>\n</sample><|endoftext|>", pair) == 1.0
    assert tg.reward("Calcite", pair) == 1.0 and tg.reward(" calcite</species>", pair) == 1.0  # the lineage's name match
    assert tg.reward("Quartz</species>", pair) == 0.0  # a repeat
    assert tg.reward("Dolomite</species>", pair) == 0.0 and tg.reward("", pair) == 0.0 and tg.reward("</species>", pair) == 0.0
    assert tg.reward(STOP + "</species>", pair) == 0.0  # the stop too early
    single = row(["Quartz"], ["Quartz"])
    assert tg.reward(STOP, single) == 1.0 and tg.reward("Calcite</species>", single) == 0.0
    triple = row(["Quartz", "Calcite", "Dolomite"], ["Quartz"])
    assert tg.reward("Dolomite</species>", triple) == 1.0 and tg.reward("Calcite</species>", triple) == 1.0  # either remaining phase
    assert tg.reward(STOP, row(["Quartz", "Calcite", "Dolomite"], ["Quartz", "Calcite", "Dolomite"])) == 1.0


def test_the_categories_and_the_declared_names():
    p = '<sample>\n<raman resolution_cm1="1"><band>1 2 0</band></raman>\n<phase id="1"><species>Quartz</species></phase><phase id="2"><species>Monazite-(Ce)</species></phase><phase id="3"><species><|fim_middle|>'
    assert tg.declared(p) == ["Quartz", "Monazite-(Ce)"]
    assert tg.category({"kind": "x8:elslot", "n_phases": 2, "phase_index": 1}) == "pair2"
    assert tg.category({"kind": "x8:slot", "n_phases": 2, "phase_index": 2}) == "pair_stop"
    assert tg.category({"kind": "x8:elslot", "n_phases": 1, "phase_index": 1}) == "single_stop"
    assert tg.category({"kind": "x8:slot", "n_phases": 3, "phase_index": 2}) == "triple"
    assert tg.category({"kind": "x8:elslot", "n_phases": 2, "phase_index": 0}) is None and tg.category({"kind": "x8:read", "n_phases": 2, "phase_index": 1}) is None


def test_the_split_is_stable_and_leaks_no_held_out_pair(tmp_path):
    rng = random.Random(0)
    species = [f"Sp{i}" for i in range(60)]
    rows = []
    for i in range(400):
        n = rng.choice([1, 2, 2, 3])
        ph = rng.sample(species, n)
        for k in range(1, n + 1):
            decl = "".join(f'<phase id="{j + 1}"><species>{ph[j]}</species></phase>' for j in range(k))
            rows.append({"kind": "x8:slot", "n_phases": n, "phase_index": k, "phases": ph, "completion": ph[k] if k < n else STOP, "libs": False,
                         "prompt": f"<sample>\n<raman></raman>\n{decl}<phase id=\"{k + 1}\"><species><|fim_middle|>"})  # fmt: skip
    f = tmp_path / "xml_fim.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    train, held = tg.load_rows([str(f)], 0.2)
    train2, held2 = tg.load_rows([str(f)], 0.2)
    assert {c: len(v) for c, v in train.items()} == {c: len(v) for c, v in train2.items()}  # the hash split is stable
    held_pairs = {frozenset(p) for c in held for r in held[c] if len(r["phases"]) >= 2 for p in [(a, b) for i, a in enumerate(r["phases"]) for b in r["phases"][i + 1 :]] if tg.held_out("pair|" + "|".join(sorted(p)), 0.2)}
    for c in train:
        for r in train[c]:
            ph = r["phases"]
            assert all(frozenset((a, b)) not in held_pairs for i, a in enumerate(ph) for b in ph[i + 1 :])
            if len(ph) == 1:
                assert not tg.held_out("sp|" + ph[0], 0.2)
    assert sum(len(v) for v in held.values()) > 0 and all(r["declared"] == r["phases"][: r["phase_index"]] for c in train for r in train[c])
    s = tg.Stream(train, {"pair2": 0.5, "single_stop": 0.5, "pair_stop": 0.0, "triple": 0.0}, seed=1)
    draw = s.draw(400)
    cats = {r["category"] for r in draw}
    assert cats <= {"pair2", "single_stop"} and 120 < sum(r["category"] == "pair2" for r in draw) < 280


def test_advantages_are_group_normalised():
    a = tg.advantages([1, 0, 0, 0, 1, 1, 1, 1], 4)
    assert a[4:] == [0.0] * 4 and a[0] > 0 and a[1] < 0 and abs(a[1] - a[2]) < 1e-9 and abs(sum(a[:4])) < 1e-6
    assert tg.advantages([0, 0], 2) == [0.0, 0.0]


class Tok:
    pad_token_id, eos_token_id = 9, 8

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [int(c) for c in text]}


def test_the_batch_builder_aligns_completions_to_the_kept_logits():
    torch = pytest.importorskip("torch")
    ids, att, pos, cmask, lc = tg.build_batch(Tok(), ["123", "45"], [[6, 8], [7, 6, 6, 8]], "cpu")
    assert lc == 4 and ids.shape == (2, 7)
    assert ids[0].tolist() == [1, 2, 3, 6, 8, 9, 9] and ids[1].tolist() == [9, 4, 5, 7, 6, 6, 8]
    assert att[1].tolist() == [0, 1, 1, 1, 1, 1, 1] and pos[1].tolist() == [0, 0, 1, 2, 3, 4, 5]  # positions count from the first real token
    assert cmask.tolist() == [[1, 1, 0, 0], [1, 1, 1, 1]]
    # the loss: a rewarded completion's log-probability rises, a punished one falls; a flat group only pays the KL
    lp = torch.tensor([[-1.0, -1.0, 0.0, 0.0], [-2.0, -2.0, -2.0, -2.0]], requires_grad=True)
    lp_ref = lp.detach().clone()
    loss, kl = tg.grpo_loss(lp, lp_ref, cmask, torch.tensor([1.0, -1.0]), beta=0.04)
    loss.backward()
    assert kl.item() == pytest.approx(0.0) and lp.grad[0, 0] < 0 and lp.grad[1, 0] > 0 and lp.grad[0, 2] == 0  # d loss / d lp: negative = push up
    lp2 = torch.tensor([[-1.0, -1.0, 0.0, 0.0]], requires_grad=True)
    loss2, kl2 = tg.grpo_loss(lp2, torch.tensor([[-0.5, -0.5, 0.0, 0.0]]), cmask[:1], torch.tensor([0.0]), beta=0.04)
    assert kl2.item() > 0 and loss2.item() == pytest.approx(0.04 * kl2.item())


def test_the_weights_parse():
    w = tg.parse_weights("pair2=0.5,single_stop=0.5,pair_stop=0,triple=0")
    assert {k: v for k, v in w.items() if k not in tg.MULTI} == {"pair2": 0.5, "single_stop": 0.5, "pair_stop": 0.0, "triple": 0.0, "xpair": 0.0, "xstop": 0.0}
    assert all(w[c] == 0.0 for c in tg.MULTI) and tg.parse_weights("") == tg.DEFAULT_WEIGHTS  # §31g's rows take no weight unless given one


def test_the_probe_draws_become_xpair_and_xstop_rows():
    items = [{"a": "Quartz", "b": "Calcite", "share": 0.25, "first": "Quartz", "label": 1, "gold": ["Quartz", "Calcite"], "prompt": "P1", "n_bands": 10},
             {"a": "Quartz", "b": "Calcite", "share": 0.25, "first": "Quartz", "label": 0, "gold": ["Quartz"], "prompt": "P0", "n_bands": 10}]
    got = tg.rows_from_items(items, "gold", 0.0)
    assert [r["category"] for r in got["xpair"]] == ["xpair"] and got["xpair"][0]["gold"] == "Calcite" and got["xpair"][0]["declared"] == ["Quartz"]
    assert got["xstop"][0]["gold"] == STOP and got["xstop"][0]["phases"] == ["Quartz"] and got["xstop"][0]["kind"] == "x8:elslot" and got["xstop"][0]["libs"]
    assert tg.reward("Calcite", got["xpair"][0]) == 1.0 and tg.reward(STOP, got["xstop"][0]) == 1.0 and tg.reward("Calcite", got["xstop"][0]) == 0.0
    plain = tg.rows_from_items(items, "none", 0.0)
    assert plain["xpair"][0]["kind"] == "x8:slot" and not plain["xpair"][0]["libs"]
    assert tg.rows_from_items(items, "gold", 1.0) == {"xpair": [], "xstop": []}  # every pair held out
    with pytest.raises(ValueError):
        tg.probe_rows("x", "y", [1], 0.1)
    assert "xpair" in tg.CATEGORIES and tg.DEFAULT_WEIGHTS["xstop"] == 0.0


def test_budget_chunks():
    L = [900, 60, 450, 450, 60, 880, 300]
    ch = tg.budget_chunks(L, 1800, 8)
    assert sorted(i for c in ch for i in c) == list(range(len(L)))  # every item once
    assert ch[0] == [0, 5] and all(len(c) * max(L[i] for i in c) <= 1800 for c in ch)  # 2 x 900 fits, a third would not
    assert tg.budget_chunks(L, 500, 8)[0] == [0]  # over the budget alone
    assert all(len(c) <= 2 for c in tg.budget_chunks([10] * 7, 10**6, 2)) and tg.budget_chunks([], 100, 4) == []


def test_split_load_balances_and_keeps_every_index():
    L = [900, 60, 450, 450, 60, 880, 300]
    parts = tg.split_load(L, 2)
    assert sorted(i for p in parts for i in p) == list(range(len(L))) and parts[0][0] == 0 and parts[1][0] == 5  # the two longest lead a part each
    loads = [sum(L[i] for i in p) for p in parts]
    assert loads == [1470, 1630] and tg.split_load([5], 2) == [[0], []] and tg.split_load([], 2) == [[], []]  # each item to the lighter part: within the last large item of each other


def test_the_rollout_is_split_between_the_policy_and_its_copies(monkeypatch):
    import argparse

    calls = []

    def fake(model, tok, prompts, group, temperature, max_new, chunk):
        calls.append((model, list(prompts)))
        return [[[len(p)] * 2 for _ in range(group)] for p in prompts]  # a completion that names its prompt

    monkeypatch.setattr(tg, "sample_shared", fake)
    args = argparse.Namespace(shared_prefill=True, gen_tokens=0, group=2, temperature=1.0, max_new=4, gen_chunk=8)
    tok = lambda p, add_special_tokens=False: {"input_ids": list(range(len(p)))}  # noqa: E731
    prompts = ["a" * n for n in (9, 2, 5, 5, 1, 8, 3)]
    alone = tg.sample_rows("policy", tok, prompts, args)
    assert len(calls) == 1 and calls[0][0] == "policy"
    calls.clear()
    copy = type("R", (), {"model": "copy", "tok": staticmethod(tok)})()
    monkeypatch.setattr(tg, "_REPLICAS", [copy])
    both = tg.sample_rows("policy", tok, prompts, args)
    assert both == alone  # the same completions, in the prompts' order
    assert sorted(m for m, _ in calls) == ["copy", "policy"] and sorted(p for _, ps_ in calls for p in ps_) == sorted(prompts)
    assert all(ps_ for _, ps_ in calls)  # each card took a share
