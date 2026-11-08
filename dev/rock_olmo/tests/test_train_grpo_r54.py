"""§30i's levers on the GRPO trainer: the epoch stream's form repetitions (a Raman-form pair2 row visited twice an epoch)
and its progress clock; the rollout's top-up under --drop-unanimous and the update taking only the kept groups; the
corpus twins restricted to same-element pairs and the LIBS form; the replay walking a run's per-step prompt counts."""

from __future__ import annotations

import argparse
import collections
import json
import random

import pytest

import rl_flips as F
import train_grpo as tg
from test_train_grpo_fast import COMPS, PROMPTS, Tok, policy  # noqa: F401  (the fixture and the tiny world)

torch = pytest.importorskip("torch")


def _row(a, b, kind, i):
    return {"prompt": f"{a}|{b}|{kind}|{i}", "phases": [a, b], "declared": [a], "kind": kind, "category": "pair2", "gold": b}


def test_form_reps_visit_raman_pairs_twice_an_epoch_and_the_clock_counts_it():
    train = {"pair2": []}
    for i, (a, b, kinds) in enumerate([("a", "b", ("x8:slot",)), ("c", "d", ("x8:elslot",)), ("e", "f", ("x8:slot", "x8:elslot")), ("g", "h", ("x8:slot",))]):
        for k in kinds:
            train["pair2"] += [_row(a, b, k, j) for j in range(3)]
    s = tg.EpochStream(train, {"pair2": 1.0}, seed=3, form_reps={"pair2": {"x8:slot": 2, "x8:elslot": 1}})
    assert s.queue_len["pair2"] == 2 + 1 + 3 + 2 and s.progress("pair2") == 0.0
    drawn = s.draw(8)
    assert s.epochs["pair2"] == 1 and s.progress("pair2") == pytest.approx(1.0)
    seen = collections.Counter((tg.pair_key(r), r["kind"]) for r in drawn)
    assert seen[(("a", "b"), "x8:slot")] == 2 and seen[(("c", "d"), "x8:elslot")] == 1
    assert seen[(("e", "f"), "x8:slot")] == 2 and seen[(("e", "f"), "x8:elslot")] == 1 and seen[(("g", "h"), "x8:slot")] == 2
    s.draw(3)  # into the second epoch
    assert s.epochs["pair2"] == 2 and s.progress("pair2") == pytest.approx(1 + 3 / 8)
    # reps of one are the §30g queue: one random row a pair, the same draws as a stream without reps
    a = tg.EpochStream(train, {"pair2": 1.0}, seed=5)
    b = tg.EpochStream(train, {"pair2": 1.0}, seed=5, form_reps={"pair2": {"x8:slot": 1, "x8:elslot": 1}})
    assert not b.form_reps and [r["prompt"] for r in a.draw(9)] == [r["prompt"] for r in b.draw(9)]
    assert a.queue_len["pair2"] == 4 and a.steps_per_epoch(2) == 2.0


class _Tok(Tok):
    def decode(self, ids, skip_special_tokens=False):
        return {1: "a", 2: "b"}[ids[0]]


def test_the_rollout_tops_up_until_the_batch_carries_a_signal(monkeypatch):
    """Unanimous prompts (every sample rewarded alike) leave the batch and more are drawn, up to topup x batch."""
    calls = []

    def fake_sample(model, tok, prompts, group, temperature, max_new, chunk, greedy=False):
        calls.append(len(prompts))
        return [[[1] if (k % 2 == 0 or "flat" in p) else [2] for k in range(group)] for p in prompts]

    monkeypatch.setattr(tg, "sample_shared", fake_sample)
    monkeypatch.setattr(tg, "reward", lambda text, row: 1.0 if text == "a" else 0.0)
    flats = [{"prompt": f"flat{i}", "category": "single_stop", "kind": "x8:slot"} for i in range(6)]
    lives = [{"prompt": f"live{i}", "category": "pair2", "kind": "x8:slot"} for i in range(6)]
    pool = [r for pair in zip(flats, lives) for r in pair]  # flat, live, flat, live, ...
    it = iter(pool)
    draw = lambda n: [next(it) for _ in range(n)]  # noqa: E731
    args = argparse.Namespace(group=4, temperature=1.0, max_new=3, gen_chunk=8, batch=3, drop_unanimous=True, topup=3, shared_prefill=True)
    ro = tg.rollout(None, _Tok(), draw(3), args, draw=draw)
    live = [i for i, r in enumerate(ro["rows"]) if "live" in r["prompt"]]
    assert ro["keep"] == live and len(ro["keep"]) == 3 and ro["n_prompts"] == 6 and calls == [3, 2, 1]
    assert ro["signal"] == pytest.approx(0.5) and len(ro["R"]) == 24
    # all flat: the cap stops the draw with nothing to keep
    it = iter([{"prompt": f"flat{i}", "category": "single_stop", "kind": "x8:slot"} for i in range(20)])
    ro = tg.rollout(None, _Tok(), draw(3), args, draw=draw)
    assert ro["keep"] == [] and ro["n_prompts"] == 9
    # without the flag the batch is what was drawn and keep is None
    it = iter(pool)
    args.drop_unanimous = False
    ro = tg.rollout(None, _Tok(), draw(3), args, draw=draw)
    assert ro["keep"] is None and ro["n_prompts"] == 3


def test_the_update_takes_only_the_kept_groups(policy):
    model, tok = policy
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3)
    rows = [{"prompt": p, "category": "pair2", "kind": "x8:slot"} for p in PROMPTS]
    flat_rows, flat_comps = [r for r in rows for _ in range(2)], [c for cs in COMPS for c in cs]
    A = [1.0, -1.0, 0.0, 0.0, 0.5, -0.5]
    base = dict(group=2, kl=0.04, clip=0.2, max_grad_norm=10.0, micro=4, grouped_logprobs=True)
    ro_keep = {"rows": rows, "comps": COMPS, "flat_rows": flat_rows, "flat_comps": flat_comps, "R": [1, 0, 1, 1, 1, 0], "A": A, "signal": 2 / 3, "keep": [0, 2], "n_prompts": 3}
    u_keep = tg.update(model, tok, opt, params, rows, ro_keep, argparse.Namespace(**base), step=False)
    g_keep = torch.cat([p.grad.flatten().clone() for p in params])
    sub = [rows[0], rows[2]]
    ro_sub = {"rows": sub, "comps": [COMPS[0], COMPS[2]], "flat_rows": [sub[0], sub[0], sub[1], sub[1]], "flat_comps": COMPS[0] + COMPS[2],
              "R": [1, 0, 1, 0], "A": [1.0, -1.0, 0.5, -0.5], "signal": 1.0, "keep": None, "n_prompts": 2}  # fmt: skip
    u_sub = tg.update(model, tok, opt, params, sub, ro_sub, argparse.Namespace(**base), step=False)
    g_sub = torch.cat([p.grad.flatten().clone() for p in params])
    assert u_keep["loss"] == pytest.approx(u_sub["loss"], rel=1e-5) and torch.allclose(g_keep, g_sub, rtol=1e-4, atol=1e-7)
    # with keep None and a KL every group is taken: a different loss (the flat group's KL enters)
    ro_all = dict(ro_keep, keep=None)
    u_all = tg.update(model, tok, opt, params, rows, ro_all, argparse.Namespace(**base), step=False)
    assert u_all["loss"] != pytest.approx(u_keep["loss"], rel=1e-5)


def test_same_element_twins_keep_only_covered_pairs_in_the_libs_form():
    import corpus_xml as cx
    import probe_block_geometry as pbg
    import probe_steps as ps

    recs, _, _ = pbg.pool_species(ps.pl.RECORDS)
    els = {r.species: set(cx.record_elements(r).split()) for r in recs}
    names = [r.species for r in recs]
    rng = random.Random(1)
    covered, extra = [], []
    while len(covered) < 6 or len(extra) < 6:
        a, b = rng.sample(names, 2)
        (covered if (els[a] <= els[b] or els[b] <= els[a]) else extra).append((a, b))
    pairs = covered[:6] + extra[:6]
    tr, hd, skipped = tg.corpus_twin_rows(pairs, ps.pl.RECORDS, 0.0, 1, forms=("gold",), same_element=True)
    rows = tr["xstop"] + hd["xstop"]
    assert rows and all(r["kind"] == "x8:elslot" and r["libs"] for r in rows)
    for r in rows:
        first = r["phases"][0]
        minor = next(x for x in r["pair"] if x != first)
        assert els[minor] <= els[first], (first, minor)
    assert skipped.get("extra-element pair", 0) >= 1
    assert {tuple(sorted(r["pair"])) for r in rows} <= {tuple(sorted(p)) for p in covered[:6]}
    both = tg.corpus_twin_rows(pairs, ps.pl.RECORDS, 0.0, 1)[0]["xstop"]  # the §30g call: both forms, every pair
    assert len(both) >= 2 * len(rows) and {r["kind"] for r in both} == {"x8:elslot", "x8:slot"}


def test_the_replay_walks_the_per_step_prompt_counts(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    with open(out / "train.jsonl", "w") as f:
        f.write(json.dumps({"step": 0, "eval": {}}) + "\n")
        for s, n in ((1, 5), (2, 7), (3, 4)):
            f.write(json.dumps({"step": s, "reward": 0.5, "n_prompts": n}) + "\n")
    run = {"out": str(out), "batch": 32}
    assert F.step_counts(run) == [5, 7, 4]
    assert F.step_counts({"out": str(tmp_path / "none"), "batch": 32}) is None and F.step_counts({"batch": 32}) is None
    train = {"pair2": [_row("a", "b", "x8:slot", i) for i in range(3)] + [_row("c", "d", "x8:slot", i) for i in range(3)]}
    pairs, _, cats = F.sampled_from(tg.Stream(train, {"pair2": 1.0}, 1), 3, 32, counts=[5, 7, 4])
    assert sum(cats.values()) == 16 and sum(pairs.values()) == 16
