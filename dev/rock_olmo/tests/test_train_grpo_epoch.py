"""§30g additions to train_grpo: the without-replacement epoch stream, the population builder the replay shares, and
the corpus-pair twins."""

from __future__ import annotations

import collections
import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import train_grpo as T  # noqa: E402

STOP = T.STOP


def _row(phases, cat, pair=None):
    r = {"prompt": "", "gold": "", "phases": list(phases), "declared": [], "kind": "x8:slot", "libs": False, "category": cat, "n_phases": len(phases), "phase_index": 1}
    if pair:
        r["pair"] = list(pair)
    return r


def test_the_epoch_stream_visits_every_pair_once_an_epoch():
    """pair2 and xstop are drawn without replacement over PAIRS (one of a pair's rows each epoch, a fresh shuffle every
    epoch); single_stop stays uniform with replacement; steps_per_epoch is the arithmetic of the largest category."""
    pairs = [("A", "B"), ("C", "D"), ("E", "F"), ("G", "H"), ("I", "J")]
    train = {"pair2": [_row(p if k % 2 else p[::-1], "pair2") for p in pairs for k in range(3)],  # three rows a pair, either order
             "xstop": [_row((a,), "xstop", pair=(a, b)) for a, b in pairs[:4]],  # a twin names one phase, belongs to its pair
             "single_stop": [_row(("S1",), "single_stop"), _row(("S2",), "single_stop")], "pair_stop": [], "triple": [], "xpair": []}  # fmt: skip
    w = {"pair2": 0.5, "xstop": 0.3, "single_stop": 0.2}
    s = T.EpochStream(train, w, seed=3)
    assert s.epoch_cats == ["pair2", "xstop"] and len(s.by_pair["pair2"]) == 5 and len(s.by_pair["xstop"]) == 4
    assert s.steps_per_epoch(8) == pytest.approx(max(5 / (8 * 0.5), 4 / (8 * 0.3)))
    seq = collections.defaultdict(list)
    for _ in range(40):
        for r in s.draw(8):
            seq[r["category"]].append(T.pair_key(r))
    for c, n in (("pair2", 5), ("xstop", 4)):
        drawn = seq[c]
        assert len(drawn) > 3 * n
        for e in range(len(drawn) // n):  # every full epoch is a permutation of the pairs
            assert sorted(drawn[e * n : (e + 1) * n]) == sorted(s.by_pair[c])
        assert drawn[:n] != drawn[n : 2 * n]  # and the order changes between epochs
    assert s.epochs["pair2"] >= 3 and set(seq["single_stop"]) <= {("S1",), ("S2",)}
    # deterministic in the seed
    s2 = T.EpochStream(train, w, seed=3)
    assert [T.pair_key(r) for r in s2.draw(8)] == [T.pair_key(r) for r in T.EpochStream(train, w, seed=3).draw(8)]


def test_population_and_the_replay_share_one_builder(tmp_path):
    """A run.json's design (corpus, holdout, stream kind, seed) rebuilds the same population and the same stream that
    trained it, so rl_flips.replay can say which pairs a run drew."""
    import rl_flips as F

    rng = random.Random(0)
    species = [f"Sp{i}" for i in range(40)]
    rows = []
    for i in range(300):
        n = rng.choice([1, 2, 2, 3])
        ph = rng.sample(species, n)
        for k in range(1, n + 1):
            decl = "".join(f'<phase id="{j + 1}"><species>{ph[j]}</species></phase>' for j in range(k))
            rows.append({"kind": "x8:slot", "n_phases": n, "phase_index": k, "phases": ph, "completion": ph[k] if k < n else STOP, "libs": False,
                         "prompt": f"<sample>\n<raman></raman>\n{decl}<phase id=\"{k + 1}\"><species><|fim_middle|>"})  # fmt: skip
    f = tmp_path / "xml_fim.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    cfg = {"corpus": [str(f)], "holdout_frac": 0.2, "seed": 5, "stream": "epoch", "twin_seeds": "", "corpus_twins": False,
           "weights": {"pair2": 0.6, "single_stop": 0.3, "pair_stop": 0.05, "triple": 0.05}, "steps": 12, "batch": 8}  # fmt: skip
    train, held, notes = T.population(cfg)
    assert notes == {} and sum(len(v) for v in train.values()) > 0
    stream = T.make_stream(cfg, train, cfg["weights"])
    assert isinstance(stream, T.EpochStream)
    want = collections.Counter()
    for _ in range(cfg["steps"]):
        for r in stream.draw(cfg["batch"]):
            for p in T.pairs_in(r["phases"]):
                want[p] += 1
    got = F.replay(cfg)
    assert got["sampled"] == want and got["trained"] >= set(want)
    assert all(F.pair_class(a, b, got["trained"], got["held"], got["sampled"]) == "sampled" for a, b in (tuple(p) for p in want))


@pytest.mark.skipif(not os.path.exists(T.ps.pl.RECORDS), reason="the reference records are not on this machine")
def test_corpus_twin_rows_build_the_stop_shape_from_known_pairs():
    """For a known pair: a floored two-phase mixture at a corpus share, its impurity twin, the slot-2 prompt given the
    major's name in both forms, the gold the stop; the holdout hash routes the pair; deterministic in the seed."""
    pairs = [("Quartz", "Calcite"), ("Hematite", "Quartz"), ("Nosuchmineral", "Quartz")]
    train, held, skipped = T.corpus_twin_rows(pairs, T.ps.pl.RECORDS, frac=0.0, seed=1)
    assert skipped.get("unknown species") == 1 and held == {"xstop": []}
    rows = train["xstop"]
    assert rows and len(rows) % 2 == 0
    by_pair = collections.defaultdict(list)
    for r in rows:
        by_pair[tuple(r["pair"])].append(r)
    assert set(by_pair) <= {("Calcite", "Quartz"), ("Hematite", "Quartz")}
    for pair, rr in by_pair.items():
        forms = {r["kind"] for r in rr}
        assert forms == {"x8:elslot", "x8:slot"} and all(r["gold"] == STOP and r["category"] == "xstop" for r in rr)
        assert all(r["phases"] == r["declared"] and len(r["phases"]) == 1 and r["phases"][0] in pair for r in rr)
        assert all(r["share"] in T.CORPUS_SHARES and r["phase_index"] == 1 for r in rr)
        el = next(r for r in rr if r["kind"] == "x8:elslot")
        pl = next(r for r in rr if r["kind"] == "x8:slot")
        assert "<elements>" in el["prompt"] and "<elements>" not in pl["prompt"] and el["libs"] and not pl["libs"]
        assert f"<species>{el['declared'][0]}</species>" in el["prompt"] and el["prompt"].rstrip().endswith("<|fim_middle|>")
    again, _, _ = T.corpus_twin_rows(pairs, T.ps.pl.RECORDS, frac=0.0, seed=1)
    assert again["xstop"] == rows
    other, _, _ = T.corpus_twin_rows(pairs, T.ps.pl.RECORDS, frac=0.0, seed=2)
    assert other["xstop"] != rows
    _, held_all, _ = T.corpus_twin_rows(pairs, T.ps.pl.RECORDS, frac=1.0, seed=1)
    assert len(held_all["xstop"]) == len(rows)
