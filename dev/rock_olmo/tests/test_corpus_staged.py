"""corpus_staged (§31d): the minerals drawn evenly to the levels from the eligible band, the pairing giving every
mineral its quota, the quarters splitting each mineral's additions evenly, the rehearsal leaving out every sample
that shows a staged mineral, and the base's appearances counted by sample (facts are none)."""

from __future__ import annotations

import collections
import json
import random

import corpus_staged as S


def test_choose_draws_the_levels_evenly_from_the_eligible_band():
    counts = collections.Counter({f"m{i}": 150 + i for i in range(120)})
    counts.update({"common": 3000, "rare": 40})
    lv = S.choose(counts, sorted(counts), (500, 1000, 5000), 10, (150, 250), 1)
    assert len(lv) == 30 and collections.Counter(lv.values()) == {500: 10, 1000: 10, 5000: 10}
    assert "common" not in lv and "rare" not in lv and all(150 <= counts[m] <= 250 for m in lv)
    assert lv == S.choose(counts, sorted(counts), (500, 1000, 5000), 10, (150, 250), 1)  # the seed fixes it


def test_choose_keeps_an_earlier_plans_minerals_and_draws_the_rest():
    counts = collections.Counter({f"m{i}": 150 + i % 100 for i in range(300)})
    names = sorted(counts)
    keep = ["m7", "m11", "m42"]
    lv = S.choose(counts, names, (500,), 10, (150, 250), 1, include=keep)
    assert len(lv) == 10 and set(keep) <= set(lv) and set(lv.values()) == {500}
    assert S.choose(counts, names, (500,), 10, (150, 250), 1) == S.choose(counts, names, (500,), 10, (150, 250), 1, include=())  # none included: the draw as before
    import pytest

    with pytest.raises(SystemExit):
        S.choose(collections.Counter({"a": 200, "b": 900}), ["a", "b"], (500,), 1, (150, 250), 1, include=["b"])  # an included mineral outside the band


def test_the_pairing_gives_every_mineral_its_quota_and_no_self_pairs():
    need = {"a": 40, "b": 38, "c": 31, "d": 7}
    pairs = S.pair_stubs(need, random.Random(0))
    got = collections.Counter(x for p in pairs for x in p)
    assert all(a != b for a, b in pairs) and got == need  # balanced quotas pair out exactly
    # one mineral's surplus over all the others cannot pair: unforced it waits, forced it takes partners over their need
    big = {"a": 400, "b": 90, "c": 31, "d": 7}
    got = collections.Counter(x for p in S.pair_stubs(big, random.Random(0)) for x in p)
    assert (got["a"], got["b"], got["c"], got["d"]) == (128, 90, 31, 7)
    forced = collections.Counter(x for p in S.pair_stubs(big, random.Random(0), force=True) for x in p)
    assert forced["a"] == 400 and forced["b"] + forced["c"] + forced["d"] == 400


def test_the_quarters_split_each_minerals_additions_evenly():
    rng = random.Random(3)
    q = S.Quarters(4)
    names = [f"m{i}" for i in range(12)]
    for _ in range(4000):
        a, b = rng.sample(names, 2)
        q.place(a, b)
    assert max(q.size) - min(q.size) <= 1
    assert all(max(v) - min(v) <= 2 for v in q.by.values())


def test_the_rehearsal_leaves_out_every_sample_with_a_staged_mineral():
    units = {f"x10:A{i}:lookup:e{i}": ("lookup", (f"A{i}",)) for i in range(40)}
    units.update({f"x10:S:mix:{i}": ("mix", ("S", f"A{i}")) for i in range(20)})
    units.update({f"x10:A{i}:mix:0": ("mix", (f"A{i}", f"A{i + 1}")) for i in range(20)})
    reh = S.rehearsal_units(units, {"S"}, 0.25, 4, 1)
    assert len(reh) == 10 + 5 and not any(":S:" in u for u in reh)  # a quarter of each kind's units without S
    assert collections.Counter(reh.values()) == {0: 4, 1: 4, 2: 4, 3: 3}


def test_the_base_index_counts_samples_not_rows_and_no_facts(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    rows = [{"ex_id": "x10:Quartz:mix:1:x9:slot:0", "phases": ["Quartz", "Calcite"], "val": False},
            {"ex_id": "x10:Quartz:mix:1:x9:assign:0", "phases": ["Quartz", "Calcite"], "val": False},
            {"ex_id": "x10:Quartz:lookup:e0:x9:slot:0", "phases": ["Quartz"], "val": False},
            {"ex_id": "x10:Quartz:fact:species-elements:0", "phases": ["Quartz"], "val": False},
            {"ex_id": "x10:Albite:lookup:e0:x9:slot:0", "phases": ["Albite"], "val": True}]
    (d / "xml_fim.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    counts, units, val = S.base_index(str(tmp_path))
    assert counts == {"Quartz": 2, "Calcite": 1} and len(units) == 3 and len(val) == 1
    assert units["x10:Quartz:fact:species-elements:0"][0] == "fact"
