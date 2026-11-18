"""chain_scaling (§31f): the draw and the designs, reading a chain (how it ended, each depth, the confirm), the gold
stop's classes and the two registered rules."""

from __future__ import annotations

import types

import chain_scaling as CS

F = frozenset
STOP = "<|extra_id_0|>"


def hit(a, b):
    return a.strip().lower() == b.strip().lower()


def test_the_draw_and_the_designs():
    pool = [f"m{i:03d}" for i in range(60)]
    high = set(pool[:20])
    ts = CS.draw(pool, high, n=10, seed=1, size=7)
    assert len(ts) == 10 and all(len(t) == len(set(t)) == 7 for t in ts)
    assert len({t[0] for t in ts}) == 10 and sum(t[0] in high for t in ts) == 5
    assert CS.draw(pool, high, n=10, seed=1, size=7) == ts
    d = CS.designs()
    assert d == [(1, "16"), (2, "16"), (3, "16"), (3, "8 a phase"), (5, "16"), (5, "8 a phase"), (7, "16"), (7, "8 a phase")]


def test_fewer_probe_tuples_are_a_slice_of_the_registered_draw():
    full = CS.pool_and_tuples(CS.SEED, CS.TUPLES)[0]
    assert CS.pool_and_tuples(CS.SEED, 100)[0] == full[::2] and CS.pool_and_tuples(CS.SEED, 4)[0] == [full[0], full[50], full[100], full[150]]
    assert CS.subset(list(range(10)), 10) == list(range(10)) and CS.subset(list(range(10)), 3) == [0, 3, 6]
    other = CS.pool_and_tuples(2, 6)[0]
    assert len(other) == 6 and not any(t in full for t in other)


def test_the_samples_build_from_the_pool():
    items = CS.build(n_tuples=2)
    assert len(items) == 2 * 8 * 2
    for it in items:
        s = it["sample"]
        assert it["names"] == [p for p, _ in s.phases] or sorted(it["names"]) == sorted(p for p, _ in s.phases)
        assert len(it["own"]) == it["n"] and bool(s.libs) == (it["form"] == "libs")
        assert len(s.bands) <= (16 if it["cap"] == "16" else 8 * it["n"])
    seven = [it for it in items if it["n"] == 7 and it["t"] == 0]
    assert seven[0]["names"][:3] == [it for it in items if it["n"] == 3 and it["t"] == 0][0]["names"]  # a tuple's samples share their minerals


def test_the_gold_stop_classes():
    assert CS.classify(STOP, ["A"], ["B"], STOP, hit) == "stop"
    assert CS.classify("b", ["A"], ["B"], STOP, hit) == "missing"
    assert CS.classify("A", ["A"], ["B"], STOP, hit) == "repeat"
    assert CS.classify("Zed", ["A"], ["B"], STOP, hit) == "outsider" and CS.classify("", ["A"], ["B"], STOP, hit) == "empty"


def test_how_a_chain_ended():
    assert CS.ended({"assign_failed": "gated"}, []) == "gate" and CS.ended({"assign_failed": "empty"}, []) == "assign failed"
    assert CS.ended({"model_stop": True}, [{"step": "slot", "k": 1, "parsed": STOP}]) == "stop"
    assert CS.ended({}, [{"step": "slot", "k": 0, "parsed": "A"}, {"step": "floor", "k": 1}]) == "floor"
    assert CS.ended({}, [{"step": "slot", "k": 0, "parsed": "A"}, {"step": "slot", "k": 1, "parsed": "A"}]) == "repeat"
    assert CS.ended({}, [{"step": "slot", "k": 8, "parsed": "H"}], max_phases=8) == "name cap"


def sample():
    # A owns 100 and 200, B owns 300 and 400, 500 is shared
    bands = [(100, 1.0, F({0})), (200, 0.5, F({0})), (300, 0.4, F({1})), (400, 0.3, F({1})), (500, 0.2, F({0, 1}))]
    return types.SimpleNamespace(phases=[("A", "Fe O"), ("B", "O Si")], bands=bands)


def test_each_depth_of_a_chain():
    it = {"sample": sample(), "names": ["A", "B"], "n": 2}
    notes = [{"step": "slot", "k": 0, "parsed": "A", "left": [100, 200, 300, 400, 500]},
             {"step": "assign", "k": 0, "parsed": [1, 1, 0, 0, 1], "positions": [100, 200, 300, 400, 500], "complete": True},
             {"step": "slot", "k": 1, "parsed": "B", "left": [300, 400]},
             {"step": "assign", "k": 1, "parsed": [1, 0], "positions": [300, 400], "complete": True},
             {"step": "slot", "k": 2, "parsed": "A", "left": [400]}]  # fmt: skip
    d = CS.depth_steps(it, notes, hit, STOP)
    assert [x["cls"] for x in d] == ["missing", "missing", "repeat"]
    assert d[0]["whole"] is True and d[0]["own_left"] == 3  # 500 is A's as well as B's
    assert d[1]["whole"] is False and d[1]["claimed"] == 1 and "whole" not in d[2]


def test_a_chain_row_and_its_confirm():
    it = {"sample": sample(), "names": ["A", "B"], "n": 2, "t": 0, "cap": "16", "form": "libs", "level": 500, "own": [2, 2]}
    r = {"model_names": ["A"], "read": "Fe O Si", "model_stop": False, "assign_failed": None}
    notes = [{"step": "slot", "k": 0, "parsed": "A", "left": []}, {"step": "floor", "k": 1}, {"step": "confirm", "parsed": "B"}]
    score = {"model_n_extra": 0, "model_every": False, "model_exact_set": False, "bands_right": 0.6, "partition_right": False}
    row = CS.chain_row(it, r, notes, score, hit, STOP)
    assert row["share"] == 0.5 and row["count"] == "short" and row["ended"] == "floor" and row["nameable"] == 2 and row["nameable_found"] == 1
    assert row["confirm_stop"] is False and row["confirm_names_missing"] is True and row["complete"] is False


def test_the_registered_rules():
    chains = [{"kind": "chain", "t": t, "n": n, "share": s, "form": "libs", "cap": "8 a phase" if n > 2 else "16"}
              for t in range(4) for n, s in ((2, 1.0), (3, 0.95), (5, 0.85), (7, 0.5))]  # fmt: skip
    assert CS.x1(chains, 3) == "THE CHAIN EXTENDS" and CS.x1(chains, 5) == "THE CHAIN FALLS" and CS.x1(chains, 7) == "THE CHAIN FALLS"
    assert abs(CS.paired(chains, 5)[0] + 0.15) < 1e-9
    stops = [{"kind": "stop", "n": 3, "k": 3, "cls": "stop"}] * 9 + [{"kind": "stop", "n": 3, "k": 3, "cls": "missing"}]
    stops += [{"kind": "stop", "n": 3, "k": 1, "cls": "missing"}] * 19 + [{"kind": "stop", "n": 3, "k": 2, "cls": "stop"}]
    at, early, v = CS.x2(stops, 3)
    assert abs(at - 0.9) < 1e-9 and abs(early - 0.05) < 1e-9 and v == "THE STOP HOLDS"
    assert CS.x2(stops + [{"kind": "stop", "n": 3, "k": 2, "cls": "stop"}] * 2, 3)[2] == "THE STOP FAILS"  # premature 3 of 22


def test_the_passk_prompts_and_the_right_answer():
    it = {"t": 0, "n": 3, "cap": "8 a phase", "form": "libs", "names": ["A", "B", "C"], "sample": types.SimpleNamespace(libs=True)}
    calls = []
    asks = CS.passk_prompts([it, {**it, "cap": "16"}, {**it, "n": 1, "cap": "16"}], lambda s, names, el: calls.append((names, el)) or f"{names}", lambda s: "Fe O")
    assert [a["k"] for a in asks] == [0, 1, 2, 3] and calls[0] == ([], "Fe O") and calls[3] == (["A", "B", "C"], "Fe O")
    assert CS.right("stop", 3, 3) and not CS.right("stop", 2, 3) and CS.right("missing", 0, 3) and not CS.right("outsider", 1, 3)


def test_the_assignment_truth_and_f1():
    s = sample()
    assert CS.assign_truth(s, 0, [100, 200, 300, 400, 500]) == [1, 1, 0, 0, 1] and CS.assign_truth(s, 1, [300, 500]) == [1, 1]
    assert CS.band_f1([1, 1, 0, 0, 1], [1, 1, 0, 0, 1]) == 1.0 and CS.band_f1(None, [1, 0]) == 0.0
    assert abs(CS.band_f1([1, 0, 1, 0], [1, 1, 0, 0]) - 0.5) < 1e-9


def test_how_the_declared_chain_ended():
    assert CS.declared_end({"model_stop": True}, {"k": 2, "parsed": STOP}) == "stop"
    assert CS.declared_end({}, {"k": 8, "parsed": "H"}, max_phases=8) == "name cap" and CS.declared_end({}, {"k": 2, "parsed": "A"}) == "repeat"
    assert CS.declared_end({}, {"k": 1, "parsed": ""}) == "empty" and CS.declared_end({}, None) == "empty"
    rows = [{"kind": "declared_chain", "form": "libs", "n": 3, "cap": "8 a phase", "every": True, "share": 1.0, "extra": 0, "exact_set": True, "count": "exact", "ended": "stop"},
            {"kind": "declared_chain", "form": "libs", "n": 3, "cap": "8 a phase", "every": False, "share": 2 / 3, "extra": 1, "exact_set": False, "count": "exact", "ended": "stop"}]  # fmt: skip
    text = "\n".join(CS.declared_report(rows))
    assert "| 3 | with LIBS | **50.0** | 83.3 | 0.50 | 50.0 | 0.0 / 100.0 / 0.0 | 100.0 / 0.0 / 0.0 |" in text


def test_the_slot_decisions_route_to_the_other_model():
    import collections

    def make(tag):
        def gen(prompts, step):
            gen.calls[step] += len(prompts)
            return [f"{tag}:{step}" for _ in prompts]

        gen.calls = collections.Counter()
        return gen

    base, slot = make("base"), make("slot")
    assert CS.route_gen(base) is base
    gen = CS.route_gen(base, slot)
    assert gen(["p"], "slot") == ["slot:slot"] and gen(["p", "q"], "assign") == ["base:assign"] * 2 and gen(["p"], "read") == ["base:read"] and gen(["p"], "elements") == ["base:elements"]
    assert dict(gen.calls) == {"assign": 2, "read": 1, "elements": 1} and dict(gen.slot_calls) == {"slot": 1}
