"""probe_hybrid (§31c option C): the namer's prompt is xml4's lookup as trained (rel as the block shows it, the read's
whole element set), the count arm adds only `num` = the phases still to name; the assigner reads, assigns and its
bands come off before the next name; the gold count stops every arm; the gate and the floor end a chain."""

from __future__ import annotations

import corpus_xml2 as x2
import corpus_xml4 as x4
import probe_hybrid as H
import probe_xml7 as p7

LIBS = ([(193.09, 100.0), (251.61, 100.0)], 10000)


def mix(libs=None) -> x2.Sample:
    # Quartz owns 128, 205, 465 (282 shared); Calcite owns 156, 712, 1086, 1435; 300 is an impurity (test_probe_assign's)
    bands = [(1086, 0.8, frozenset({1})), (465, 1.0, frozenset({0})), (282, 0.4, frozenset({0, 1})), (205, 0.3, frozenset({0})),
             (300, 0.1, frozenset()), (128, 0.2, frozenset({0})), (712, 0.3, frozenset({1})), (156, 0.2, frozenset({1})), (1435, 0.2, frozenset({1}))]  # fmt: skip
    return x2.Sample(bands, 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2")


def item(libs=None):
    return {"cond": "mixture", "sub": "raman+libs" if libs else "raman", "share": 0.5, "a": "Quartz", "b": "Calcite", "gold": ["Quartz", "Calcite"], "sample": mix(libs)}


def setup(monkeypatch):
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    monkeypatch.setattr(p7, "ASSIGN_FORM", "bands")
    monkeypatch.setattr(p7, "ASSIGN_MIN", 2)


def assigner(assigns):
    seen = {"assign": [], "slot": []}

    def gen(prompts, step):
        seen.setdefault(step, []).extend(prompts)
        if step == "read":
            return ["C Ca O Si"] * len(prompts)
        if step == "elements":
            return ["O Si" if "Quartz" in p else "C Ca O" for p in prompts]
        if step == "assign":
            return [assigns.pop(0) for _ in prompts]
        if step == "slot":
            return [["Quartz", "Calcite"][len(seen["slot"]) - len(prompts) + j] if len(seen["slot"]) <= 2 else "x" for j in range(len(prompts))]
        raise AssertionError(step)

    gen.seen = seen
    return gen


def namer(answers):
    seen = []

    def gen(prompts, step):
        assert step == "slot"
        seen.extend(prompts)
        return [answers.pop(0) for _ in prompts]

    gen.seen = seen
    return gen


QUARTZ = "<band>1 2 8</band><band>2 0 5</band><band>2 8 2</band><band>4 6 5</band>"
CALCITE = "<band>1 5 6</band><band>7 1 2</band><band>1 0 8 6</band><band>1 4 3 5</band>"


def test_the_lookup_prompt_is_xml4s_bytes_and_the_count_only_adds_num():
    s = mix()
    plain = H.lookup_prompt(s, "C Ca O Si")
    assert plain == x4.prompt(x4.lookup_parts(x4.group_text([(b, r) for b, r, _ in sorted(s.bands)], True), x4.elements_line("C Ca O Si")))
    counted = H.lookup_prompt(s, "C Ca O Si", 2)
    assert counted == plain.replace("<sample>", '<sample num="2">', 1) and counted != plain
    assert 'rel="80"' in plain  # the mixture's intensities, not renormalised to the group


def test_the_count_arm_differs_only_in_num_and_the_bands_come_off(monkeypatch):
    setup(monkeypatch)
    out = {}
    for arm in (False, True):
        ga, gn = assigner([QUARTZ, CALCITE]), namer(["Quartz", "Calcite"])
        r = H.drive(ga, gn, [item(LIBS)], "lookup", arm)[0]
        out[arm] = (r, gn.seen, ga.seen["assign"])
    (r0, n0, a0), (r1, n1, a1) = out[False], out[True]
    for r in (r0, r1):
        assert r["model_names"] == ["Quartz", "Calcite"] and r["end"] == "count reached" and r["leftover"] == [300]
        assert r["groups"] == [[128, 205, 282, 465], [156, 712, 1086, 1435]]
    assert [p.replace(' num="2"', "").replace(' num="1"', "") for p in n1] == n0  # the count arm adds num and nothing else
    assert '<sample num="2">' in n1[0] and '<sample num="1">' in n1[1] and "num=" not in n0[0]
    assert "2 0 5</band>" in n0[0] and "2 0 5</band>" not in n0[1] and "<elements>C Ca O Si</elements>" in n0[1]  # the remainder; the whole read
    assert a0 == a1 and '<phase id="2"><species>Calcite</species></phase>' in a0[1]
    sc = p7.score_chain(item(LIBS), r0)
    assert sc["model_every"] and sc["partition_right"]


def test_the_gate_the_floor_and_the_self_arm(monkeypatch):
    setup(monkeypatch)
    r = H.drive(assigner([QUARTZ, "<band>1 5 6</band>"]), namer(["Quartz", "Calcite"]), [item()], "lookup", False)[0]
    assert r["end"] == "gated" and r["model_names"] == ["Quartz"]  # a later name whose assignment marks one band
    r = H.drive(assigner(["<band>1 2 8</band><band>1 5 6</band><band>2 0 5</band><band>2 8 2</band><band>3 0 0</band><band>4 6 5</band><band>7 1 2</band><band>1 0 8 6</band>"]),
                namer(["Quartz"]), [item()], "lookup", False)[0]
    assert r["end"] == "floor" and r["leftover"] == [1435]  # the first assignment over-claims: one band left
    ga = assigner([QUARTZ, CALCITE])
    r = H.drive(ga, ga, [item()], "self", False)[0]
    assert r["model_names"] == ["Quartz", "Calcite"] and len(ga.seen["slot"]) == 2 and "<sample>" in ga.seen["slot"][0]
    assert H.first_group_exact(mix(), r) is True


def test_the_report_renders():
    base = {"cond": "mixture", "sub": "raman", "gold": ["Quartz", "Calcite"], "gold_n": 2, "seed": 1, "model_first_ok": True, "model_every": True,
            "model_exact_set": True, "bands_right": 1.0, "partition_right": True, "end": "count reached", "model_names": ["Quartz", "Calcite"],
            "answers": ["Quartz", "Calcite"], "first_group_exact": True}
    rows = [{**base, "arm": a} for a in ("self", "nocount", "count")] + [{**base, "arm": "count", "gold_n": 1, "gold": ["Quartz"], "model_names": ["Quartz"]}]
    text = H.report(rows)
    assert "p27b names, the count in context" in text and "Where each two-phase chain ended" in text and "| p31b names (reference) | 100.0 |" in text


def test_the_first_assignments_errors_and_the_count_pairing():
    s = mix()
    r = {"model_names": ["Quartz", "Calcite"], "groups": [[128, 205, 282, 1086], [156, 712]]}
    assert H.first_errors(s, r) == {"own": 4, "missed_own": 1, "others": 4, "took_other": 1, "took_impurity": 0}  # 465 missed, 1086 taken
    base = {"cond": "mixture", "sub": "raman", "gold": ["Quartz", "Calcite"], "gold_n": 2, "seed": 1, "idx": 0, "model_first_ok": True, "model_every": False,
            "model_exact_set": False, "bands_right": 0.8, "partition_right": False, "end": "count reached", "model_names": ["Quartz", "Dolomite"],
            "answers": ["Quartz", "Dolomite"], "first_group_exact": False, "first_errors": {"own": 4, "missed_own": 1, "others": 4, "took_other": 1, "took_impurity": 0}}
    rows = [{**base, "arm": "nocount"}, {**base, "arm": "count", "answers": ["Quartz", "Calcite"], "model_names": ["Quartz", "Calcite"]}]
    text = H.report(rows)
    assert "How much p27b uses the count" in text and "| step 2, two-phase (num 1) | 1 | 100.0 | 0.0 | 100.0 | 0.0 |" in text
    assert "The first assignment, when step 1 named a gold phase" in text and "| p27b names, no count | 25.0 | 25.0 | 0.0 | 0.0 | 0.0 | 100.0 |" in text


def test_the_split_arm_asks_the_first_name_of_the_xml8_model(monkeypatch):
    setup(monkeypatch)
    ga, gn, gf = assigner([QUARTZ, CALCITE]), namer(["Calcite"]), namer(["Quartz"])
    r = H.drive(ga, gn, [item(LIBS)], "lookup", False, gen_first=gf)[0]
    assert r["model_names"] == ["Quartz", "Calcite"] and len(gf.seen) == 1 and len(gn.seen) == 1
    assert '<phase id="1"><species>' in gf.seen[0] and "<elements>C Ca O Si</elements>" in gf.seen[0]  # xml8 slot 1 on the whole block
    assert "2 0 5</band>" not in gn.seen[0]  # p27b's lookup on the remainder


def test_assign_first_asks_the_assignment_without_a_name_then_names_the_group(monkeypatch):
    setup(monkeypatch)
    ga, gn = assigner([QUARTZ, CALCITE]), namer(["Quartz", "Calcite"])
    r = H.drive(ga, gn, [item()], "lookup", False, assign_first=True)[0]
    assert r["model_names"] == ["Quartz", "Calcite"] and r["groups"] == [[128, 205, 282, 465], [156, 712, 1086, 1435]] and r["end"] == "count reached"
    a1, a2 = ga.seen["assign"]
    assert "<species>" not in a1 and '<assign id="1" content="bands">' in a1 and '<assign id="1" content="bands">' in a2 and "2 0 5</band>" not in a2
    assert "1 5 6</band>" not in gn.seen[0] and "2 0 5</band>" in gn.seen[0]  # the name asked on the assigned bands alone
