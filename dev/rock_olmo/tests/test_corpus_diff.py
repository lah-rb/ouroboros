"""corpus_diff.py (xml11, §31k): the bands the named phases leave, the diff's answer, the leftover an under-claiming
assignment leaves, the three rows and their validity under xml11.rng, the steered flat plan, and the refresh draw."""

from __future__ import annotations

import collections
import random

import pytest

import corpus_diff as D
import corpus_xml2 as x2
import schema_check as sc

F = frozenset


def double(libs=True):
    # Calcite (C Ca O) leads: 150 / 280 / 1086 its own, 712 shared; Malachite (C Cu H O): 180 / 430 / 1490 its own; 999 an impurity
    bands = [(150, 0.30, F({0})), (180, 0.20, F({1})), (280, 0.55, F({0})), (430, 0.35, F({1})), (712, 0.25, F({0, 1})), (999, 0.05, F()), (1086, 1.0, F({0})),
             (1490, 0.12, F({1}))]  # fmt: skip
    return x2.Sample(bands, 1, True, [("Calcite", "C Ca O"), ("Malachite", "C Cu H O")], ((), 10000) if libs else None, "mix2")


def lone():
    bands = [(150, 0.30, F({0})), (280, 0.55, F({0})), (712, 0.08, F({0})), (1086, 1.0, F({0})), (999, 0.05, F())]
    return x2.Sample(bands, 1, True, [("Calcite", "C Ca O")], ((), 10000), "single")


def doc(row):
    return sc.rebuild(row)


def test_the_bands_left_and_the_elements_held():
    s = double()
    assert [b for b, _, _ in D.left_bands(s, 0)] == [150, 180, 280, 430, 712, 999, 1086, 1490]
    assert [b for b, _, _ in D.left_bands(s, 1)] == [180, 430, 999, 1490]  # the shared 712 goes with the first phase; the impurity stays
    assert [b for b, _, _ in D.left_bands(s, 2)] == [999]
    assert D.held(s, 0) == "C Ca Cu H O" and D.held(s, 1) == "C Cu H O" and D.held(s, 2) is None


def test_the_diff_row_puts_back_what_the_block_still_holds():
    r = D.diff_row(double(), "x8:Calcite:diff:Malachite:1", random.Random(1), diff_share=0.75)
    assert r["kind"] == "x11:diff" and r["variant"] == "diff" and r["completion"] == "C Cu H O" and r["stop"] is False and r["phase_index"] == 1
    d = doc(r)
    assert d.startswith("<sample>\n<elements>C Ca Cu H O</elements>\n<raman") and '<phase id="1"><species>Calcite</species></phase>\n<left>C Cu H O</left>\n</sample>' in d
    assert "Malachite" not in d and "<band rel=\"100\">1 0 8 6</band>" not in d and r["bands_shown"] == [180, 430, 999, 1490]  # the first phase's bands are gone
    assert sc.check(d, "xml11") == ("valid", "") and sc.check(d, "xml10")[0] == "invalid" and sc.row_version(r["kind"], "xml1") == "xml11"
    assert D.diff_row(double(libs=False), "x", random.Random(1)) is None  # no read, no diff
    assert sc.check(d.replace("<left>C Cu H O</left>", "<left>C Cu H Zn</left>"), "xml11")[0] == "invalid"  # an element the line does not hold
    assert sc.check(d.replace("<left>C Cu H O</left>", "<left>O H</left>"), "xml11")[0] == "invalid"  # out of the line's order


def test_the_name_row_carries_the_line_as_the_diff_writes_it():
    s = double()
    r = D.name_row(s, "x8:Calcite:diff:Malachite:1", random.Random(1))
    d = doc(r)
    assert r["kind"] == "x10:elslot" and r["variant"] == "remainder_diff" and r["completion"] == "Malachite" and r["phases"] == ["Malachite"] and r["rem_leader"] == "Calcite"
    assert d.startswith("<sample>\n<elements>C Cu H O</elements>\n<raman") and d.endswith('<phase id="1"><species>Malachite</species></phase>\n</sample>')
    assert sc.check(d, "xml10") == ("valid", "") and sc.check(d, "xml11") == ("valid", "")
    import corpus_remainder as R

    old = doc(R.remainder_row(s, "x", random.Random(1)))
    assert "<elements>Cu H</elements>" in old and d.replace("<elements>C Cu H O</elements>", "<elements>Cu H</elements>") == old  # the removal's line; the rest byte for byte


def test_the_nothing_left_rows_stand_on_real_leftover_bands():
    r = D.done_row(double(), "x8:Calcite:diff:Malachite:1", random.Random(1))
    d = doc(r)
    assert r["variant"] == "diff_done" and r["completion"] == D.STOP and r["stop"] is True and r["phase_index"] == 2
    assert r["bands_shown"] == [150, 1490]  # each phase's weakest own band; never the impurity at 999
    assert '<phase id="1"><species>Calcite</species></phase><phase id="2"><species>Malachite</species></phase>\n<left><|extra_id_0|></left>' in d
    assert sc.check(d, "xml11") == ("valid", "")
    one = D.done_row(lone(), "x8:Calcite:diffsingle:0", random.Random(3))
    assert one["completion"] == D.STOP and set(one["bands_shown"]) <= {150, 280, 712} and 2 <= len(one["bands_shown"]) <= 3 and 999 not in one["bands_shown"]
    assert sc.check(doc(one), "xml11") == ("valid", "")
    thin = x2.Sample([(150, 0.3, F({0})), (280, 1.0, F({0}))], 1, True, [("Calcite", "C Ca O")], ((), 10000), "single")
    assert D.done_row(thin, "x", random.Random(1)) is None  # two bands: an assignment that left both claimed nothing


def test_the_plan_is_flat_and_steered():
    names = ["CuA", "CuB", "TeA", "TeB", "X", "Y", "Z"]
    el = {"CuA": F({"Cu", "O"}), "CuB": F({"Cu", "O", "H"}), "TeA": F({"Te", "O"}), "TeB": F({"Te", "O", "H"}), "X": F({"O", "Si"}), "Y": F({"O", "Si", "H"}), "Z": F({"O", "Fe"})}
    need = lambda: dict.fromkeys(names, 30)  # noqa: E731
    flat = D.plan(names, D.weights(names, el, 0.0, 1.0), need(), need(), {}, 1)
    steered = D.plan(names, D.weights(names, el, 4.0, 1.0), need(), need(), {}, 1)
    for pairs in (flat, steered):
        a, b = collections.Counter(x for x, _ in pairs), collections.Counter(y for _, y in pairs)
        assert set(a.values()) == {30} and max(b.values()) <= 30 and all(x != y for x, y in pairs)
    share = lambda pairs: sum((a, b) in (("TeA", "TeB"), ("TeB", "TeA"), ("CuA", "CuB"), ("CuB", "CuA")) for a, b in pairs) / len(pairs)  # noqa: E731
    assert share(steered) > share(flat) + 0.15
    barred = D.plan(names, D.weights(names, el, 4.0, 1.0), need(), need(), {"TeA": {"TeB"}, "TeB": {"TeA"}}, 1)
    assert not any({a, b} == {"TeA", "TeB"} for a, b in barred)
    assert D.plan(names, D.weights(names, el, 1.0, 3.0), need(), need(), {}, 7) == D.plan(names, D.weights(names, el, 1.0, 3.0), need(), need(), {}, 7)
    W = D.weights(names, el, 1.0, 3.0)
    assert W[names.index("CuA"), names.index("CuB")] > W[names.index("CuA"), names.index("X")] > 0  # a shared rarer element counts


def test_the_refresh_draws_within_each_kind_and_leaves_the_stale_rows():
    units = {f"m{i}": ("mix2", ()) for i in range(100)} | {f"s{i}": ("single", ()) for i in range(20)} | {"f1": ("fact", ()), "f2": ("fact", ())}
    keep = D.refresh_units(units, 0.1, 1, "q1")
    assert sum(u.startswith("m") for u in keep) == 10 and sum(u.startswith("s") for u in keep) == 2 and D.refresh_units(units, 0.1, 1, "q1") == keep
    assert D.refresh_units(units, 0.1, 1, "q2") != keep  # each quarter its own draw
    assert D.stale({"variant": "remainder", "kind": "x10:elslot"}) and not D.stale({"variant": "remainder", "kind": "x10:slot"}) and not D.stale({"variant": "mix2", "kind": "x10:elslot"})


# ── the chain asks the diff as the corpus writes it ───────────────────
def test_the_chains_diff_prompt_is_the_corpus_bytes_and_its_answer_parses():
    import probe_xml7 as p7

    s = double()
    row = D.diff_row(s, "x", random.Random(2))
    asked = {"prompt": p7.diff_prompt(s, ["Calcite"], D.left_bands(s, 1), "C Ca Cu H O"), "completion": row["completion"]}
    assert sc.rebuild(asked) == sc.rebuild(row)
    assert p7.parse_left("C Cu H O</left>\n</sample>", "C Ca Cu H O") == "C Cu H O"
    assert p7.parse_left(" O Cu Zn H", "C Ca Cu H O") == "Cu H O"  # the line's order; an element the line does not hold is dropped
    assert p7.parse_left(p7.STOP + "</left>", "C Ca O") == p7.STOP and p7.parse_left("", "C Ca O") is None and p7.MAX_NEW["diff"] >= 24


def _chain(monkeypatch, diff_answer):
    import probe_xml7 as p7
    from test_probe_assign import LIBS, mix

    monkeypatch.setattr(p7, "FORMAT", "xml8")
    monkeypatch.setattr(p7, "REMAINDER_ELEMENTS", "diff")
    slots, seen = iter(["Quartz", "Calcite", p7.STOP]), collections.defaultdict(list)

    def gen(prompts, step):
        seen[step] += prompts
        if step == "read":
            return ["C Ca O Si" for _ in prompts]
        if step == "slot":
            return [next(slots) for _ in prompts]
        if step == "elements":
            return ["O Si" if "Quartz" in p else "C Ca O" for p in prompts]
        if step == "assign":
            return ["1 0 1 1 0 1 0 0 0" if p.count("<band") == 9 else "1 0 1 1 1" for p in prompts]
        if step == "diff":
            return [diff_answer for _ in prompts]
        raise AssertionError(step)

    r = p7.drive_assign(gen, [{"cond": "mixture", "sub": "raman+libs", "gold": ["Quartz", "Calcite"], "sample": mix(LIBS)}], p7.Fmt8())[0]
    return r, seen


def test_the_chain_asks_the_diff_before_the_second_name_and_uses_its_line(monkeypatch):
    r, seen = _chain(monkeypatch, "C Ca O</left>")
    assert r["names"] == ["Quartz", "Calcite"] and r["lines"] == ["C Ca O"] and not r.get("diff_stop")
    assert len(seen["diff"]) == 1 and "<elements>C Ca O Si</elements>" in seen["diff"][0] and '<phase id="1"><species>Quartz</species></phase>\n<left>' in seen["diff"][0]
    assert "4 6 5" not in seen["diff"][0] and "1 0 8 6" in seen["diff"][0]  # Quartz's bands are taken; Calcite's are the block
    first, second = seen["slot"][:2]
    assert "<elements>C Ca O Si</elements>" in first and "<elements>C Ca O</elements>" in second  # oxygen is back on the line the name is asked with
    assert "<elements>C Ca O</elements>" in seen["assign"][1]  # and on the line its assignment is asked with


def test_the_diffs_stop_ends_the_chain(monkeypatch):
    import probe_xml7 as p7

    r, seen = _chain(monkeypatch, p7.STOP)
    assert r["names"] == ["Quartz"] and r["model_stop"] is True and r["diff_stop"] is True and r["lines"] == [p7.STOP]
    assert len(seen["assign"]) == 1 and len(seen["slot"]) == 2  # no second name is asked: the first ask, then only the chain's closing confirm on the whole block
    assert '<phase id="1"><species>Quartz</species></phase><phase id="2"><species>' in seen["slot"][1] and "4 6 5" in seen["slot"][1]


def test_the_removal_as_run_is_unchanged_by_default(monkeypatch):
    import probe_xml7 as p7
    from test_probe_assign import LIBS, mix

    monkeypatch.setattr(p7, "FORMAT", "xml8")
    assert p7.REMAINDER_ELEMENTS == "left"
    slots, seen = iter(["Quartz", "Calcite", p7.STOP]), collections.defaultdict(list)

    def gen(prompts, step):
        seen[step] += prompts
        return {"read": ["C Ca O Si"], "slot": [next(slots)] if step == "slot" else None, "elements": ["O Si" if "Quartz" in p else "C Ca O" for p in prompts],
                "assign": ["1 0 1 1 0 1 0 0 0" if p.count("<band") == 9 else "1 0 1 1 1" for p in prompts]}[step]  # fmt: skip

    r = p7.drive_assign(gen, [{"cond": "mixture", "sub": "raman+libs", "gold": ["Quartz", "Calcite"], "sample": mix(LIBS)}], p7.Fmt8())[0]
    assert r["names"] == ["Quartz", "Calcite"] and "diff" not in seen and "<elements>C Ca</elements>" in seen["slot"][1]  # oxygen went with Quartz


def test_the_chain_asks_the_diff_fresh_with_the_last_name_and_the_line_it_was_asked_with(monkeypatch):
    import probe_xml7 as p7
    from test_probe_assign import LIBS

    F3 = frozenset
    # three minerals: Quartz (O Si) 128 205 465; Calcite (C Ca O) 156 712 1086; Halite (Cl Na) 300 350 400
    bands = [(128, 0.2, F3({0})), (205, 0.3, F3({0})), (465, 1.0, F3({0})), (156, 0.2, F3({1})), (712, 0.3, F3({1})), (1086, 0.8, F3({1})), (300, 0.1, F3({2})), (350, 0.15, F3({2})),
             (400, 0.12, F3({2}))]  # fmt: skip
    s = x2.Sample(bands, 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O"), ("Halite", "Cl Na")], LIBS, "mix3")
    own = {"Quartz": {128, 205, 465}, "Calcite": {156, 712, 1086}, "Halite": {300, 350, 400}}
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    monkeypatch.setattr(p7, "ASSIGN_FORM", "bands")
    monkeypatch.setattr(p7, "ASSIGN_NAMES", "fresh")  # the chain as chain_scaling runs it: each later name asked fresh, down to two bands left
    monkeypatch.setattr(p7, "ASSIGN_MIN", 2)
    slots, diffs, seen = iter(["Quartz", "Calcite", "Halite", p7.STOP]), iter(["C Ca Cl Na O", "Cl Na", p7.STOP]), collections.defaultdict(list)

    def gen(prompts, step):
        seen[step] += prompts
        if step == "read":
            return ["C Ca Cl Na O Si" for _ in prompts]
        if step == "slot":
            return [next(slots) for _ in prompts]
        if step == "diff":
            return [next(diffs) for _ in prompts]
        if step == "elements":
            return [{"Quartz": "O Si", "Calcite": "C Ca O", "Halite": "Cl Na"}[next(n for n in own if n in p)] for p in prompts]
        if step == "assign":  # the last declared phase's own bands, written out
            last = lambda p: [n for n in own if f"<species>{n}</species>" in p][-1]  # noqa: E731
            return ["".join(f"<band>{' '.join(str(b))}</band>" for b in sorted(own[last(p)])) for p in prompts]
        raise AssertionError(step)

    for mode, want in (("diff_fresh", 1), ("diff", 2)):
        slots, diffs = iter(["Quartz", "Calcite", "Halite", p7.STOP]), iter(["C Ca Cl Na O", "Cl Na", p7.STOP])
        seen.clear()
        monkeypatch.setattr(p7, "REMAINDER_ELEMENTS", mode)
        r = p7.drive_assign(gen, [{"cond": "mixture", "sub": "raman+libs", "gold": ["Quartz", "Calcite", "Halite"], "sample": s}], p7.Fmt8())[0]
        assert r["names"] == ["Quartz", "Calcite", "Halite"] and r["lines"][:2] == ["C Ca Cl Na O", "Cl Na"], mode
        second = seen["diff"][1]
        assert second.count("<phase id=") == want  # fresh: the last name alone; declared: both names
        if mode == "diff_fresh":
            assert "<elements>C Ca Cl Na O</elements>" in second and '<phase id="1"><species>Calcite</species></phase>' in second and "Quartz" not in second
        else:
            assert "<elements>C Ca Cl Na O Si</elements>" in second and '<phase id="2"><species>Calcite</species></phase>' in second
        assert "<elements>Cl Na</elements>" in seen["slot"][2]  # the diff's line reaches the third name either way


def test_the_diff_beside_the_removal_keeps_what_no_name_took_and_stops_only_on_an_empty_line(monkeypatch):
    import probe_xml7 as p7
    from test_probe_assign import LIBS, mix

    def run(diff_answer, read="C Ca O Si"):
        monkeypatch.setattr(p7, "FORMAT", "xml8")
        monkeypatch.setattr(p7, "REMAINDER_ELEMENTS", "diff_beside")
        slots, seen = iter(["Quartz", "Calcite", p7.STOP]), collections.defaultdict(list)

        def gen(prompts, step):
            seen[step] += prompts
            return {"read": [read], "slot": [next(slots)] if step == "slot" else None, "elements": ["O Si" if "Quartz" in p else "C Ca O" for p in prompts],
                    "assign": ["1 0 1 1 0 1 0 0 0" if p.count("<band") == 9 else "1 0 1 1 1" for p in prompts], "diff": [diff_answer for _ in prompts]}[step]  # fmt: skip

        r = p7.drive_assign(gen, [{"cond": "mixture", "sub": "raman+libs", "gold": ["Quartz", "Calcite"], "sample": mix(LIBS)}], p7.Fmt8())[0]
        return r, seen

    # Quartz (O Si) named: the removal leaves C Ca. The diff writes only "O": oxygen is put back, and C Ca stay though the diff left them out.
    r, seen = run("O</left>")
    assert r["lines"] == ["C Ca O"] and "<elements>C Ca O</elements>" in seen["slot"][1] and r["names"] == ["Quartz", "Calcite"]
    # The diff writes Si back and a stray C: only what Quartz holds can be put back; C was never taken (it stays anyway).
    r, _ = run("C Si</left>")
    assert r["lines"] == ["C Ca Si"]
    # The diff says nothing is left while the removal leaves C Ca: the removal wins, the chain goes on with its line.
    r, seen = run(p7.STOP)
    assert r["lines"] == ["C Ca"] and r["names"] == ["Quartz", "Calcite"] and not r.get("diff_stop") and "<elements>C Ca</elements>" in seen["slot"][1]
    # ... and it ends on the diff's stop only when the removal leaves nothing either.
    r, seen = run(p7.STOP, read="O Si")
    assert r["names"] == ["Quartz"] and r["diff_stop"] is True and r["lines"] == [p7.STOP]
