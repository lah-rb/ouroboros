"""The xml7 probe: its prompts are corpus_xml7's rows byte for byte; a slot's answer parses to a name or the stop; a slot
is right on any order the tie rule allows; recalled positions claim the block's bands within the grid's tolerance; a
remainder block renormalises rel; the chain's score separates the model alone from the checks; a LIBS block goes where
--libs-at says and the read's element line where --elements-at says; the LIBS twins pair with the Raman-only rows in
order."""

from __future__ import annotations

import dataclasses
import json
import random

import pytest

import corpus_xml as cx
import corpus_xml2 as x2
import corpus_xml4 as x4
import corpus_xml6 as x6
import corpus_xml7 as x7
import corpus_xml_resolution as cr
import corpus_xml8 as x8
import probe_xml7 as p7
from fim_transform import fim_wrap


def mix(quartz_top=1.0, rel=True, libs=None) -> x2.Sample:
    q = [(465, quartz_top, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0})), (394, 0.1, frozenset({0}))]
    c = [(1086, 1.0 if quartz_top < 1.0 else 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1})), (155, 0.1, frozenset({1}))]
    return x2.Sample(q + c + [(300, 0.05, frozenset())], 1, rel, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2", {})


def psm(parts):
    return fim_wrap(parts[0], "", parts[1], "psm")


def test_the_prompts_are_the_corpus_rows():
    s = mix(libs=([(193.09, 100.0), (251.61, 100.0)], 10000))
    P = {(k, i): parts for k, i, parts, _ in x7.pieces(s, random.Random(0), elements=True)}
    assert p7.read_prompt(s) == psm(P[("x7:read", None)])
    assert p7.b2e_prompt(s) == psm(P[("x7:b2e", None)])
    assert p7.slot_prompt(s, []) == psm(P[("x7:slot", 0)])
    assert p7.slot_prompt(s, ["Quartz"]) == psm(P[("x7:slot", 1)])
    assert p7.slot_prompt(s, ["Quartz", "Calcite"]) == psm(P[("x7:slot", 2)])
    one = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.3, frozenset({0})), (712, 0.2, frozenset({0})), (155, 0.2, frozenset({0}))], 1, True,
                    [("Calcite", "C Ca O")], None, "single", {})  # fmt: skip
    L = {k: parts for k, _, parts, _ in x7.pieces(one, random.Random(0), lookup_only=True, recall=True)}
    assert p7.recall_prompt("Calcite", 1) == psm(L["x7:recall"]) and p7.e2b_prompt("C Ca O", 1) == psm(L["x7:e2b"])
    CAL = cx.XmlRecord("Calcite", "CaCO3", "trigonal", [1086], "532", [], [{"element": e, "stage": 1, "lines": []} for e in ("C", "Ca", "O")])
    F = {(r["given"], r["blank"]): r["prompt"] for r in x7.fact_rows(CAL, 4, random.Random(1), val=False) if r["order"] == "psm"}
    assert p7.fact_prompt("species", "formula", "Calcite") == F[("species", "formula")]
    assert p7.fact_prompt("formula", "elements", "CaCO3") == F[("formula", "elements")]
    lines = [r for r in x7.element_rows([CAL], set(), {"lines_draws": 4}) if r["order"] == "psm" and r["species"] == "Ca" and r["temperature_k"] == 9000]
    assert p7.lines_prompt("Ca", 9000) == lines[0]["prompt"]


def test_the_slot_answer_the_tie_and_the_order():
    assert p7.parse_slot("<|extra_id_0|><|endoftext|>") == x7.STOP and p7.parse_slot("Calcite<|endoftext|>") == "Calcite"
    tie = mix(quartz_top=0.998)
    assert p7.slot_right(tie, [], "Calcite") and p7.slot_right(tie, [], "Quartz")
    assert p7.slot_right(mix(), [], "Quartz") and not p7.slot_right(mix(), [], "Calcite")
    assert p7.slot_right(mix(), ["Quartz"], "Calcite") and not p7.slot_right(mix(), ["Quartz"], x7.STOP)
    assert p7.slot_right(mix(), ["Quartz", "Calcite"], x7.STOP) and not p7.slot_right(mix(), ["Quartz", "Calcite"], "Calcite")
    assert p7.gold_order(mix()) == ["Quartz", "Calcite"]


def test_claims_tolerance_and_the_remainder_block():
    assert p7.tol(1) == 3 and p7.tol(5) == 5 and p7.tol(10) == 8
    assert p7.claim([1086, 283, 999], [1086, 282, 712, 155, 300], set(), 1) == [282, 1086]
    assert p7.claim([1086, 283], [1086, 282], {282}, 1) == [1086]
    sub = p7.sub_sample(mix(), [1086, 282, 712, 155])
    assert {b: r for b, r, _ in sub.bands} == {1086: 1.0, 282: 0.4, 712: 0.2, 155: 0.2} and sub.libs is None
    assert p7.recall_ok([1086, 282, 712, 155, 300], [1086, 282, 712, 155, 1500]) and not p7.recall_ok([1086, 282], [1086, 282, 712, 155])
    assert p7.parse_lines('<peak rel="100">2 4 8 . 3 3</peak><peak rel="68">2 4 8 . 8 1</peak></libs>') == [(248.33, "100"), (248.81, "68")]


def test_the_chain_score_separates_the_model_from_the_checks():
    s = mix()
    it = {"sample": s, "gold": ["Quartz", "Calcite"]}
    r = {"model_names": ["Quartz"], "checked_names": ["Quartz", "Calcite"], "groups": [[128, 205, 355, 394, 465], [155, 282, 712, 1086]], "model_stop": True}
    sc = p7.score_chain(it, r)
    assert sc["model_first_ok"] and not sc["model_every"] and sc["checked_every"] and sc["checked_exact_set"]
    assert sc["partition_right"] and sc["bands_right"] == 1.0 and not sc["model_stop_right"]


def test_the_baseline_prompts_are_their_formats_own():
    import probe_slots as psl

    s = mix()
    assert p7.Fmt6().single(s)[0] == psl.slot_prompt(s, "", 1, []) and p7.Fmt6().recall("Quartz", 1)[0] == psl.recall_prompt("Quartz", 1)
    assert p7.Fmt5().recall("Quartz", 1)[0] == x4.prompt(x4.recall_parts("Quartz"))
    assert p7.Fmt5.lookup(s, "").startswith("<|fim_prefix|><sample>\n<phase><species><|fim_suffix|></species><raman>")


def test_the_libs_block_in_the_slot_prompt(monkeypatch):
    s = mix(libs=([(193.09, 100.0), (251.61, 100.0)], 10000))
    raman_only = p7.slot_prompt(s, ["Quartz"])
    phases, raman, libs = x6.phases_text(["Quartz", "?"], 1), x6.block(s), x4.libs_text(s)
    assert libs and libs not in raman_only  # the default is every xml7 slot row: Raman only
    monkeypatch.setattr(p7, "LIBS_AT", "before")
    assert p7.slot_prompt(s, ["Quartz"]) == p7.fim(x7.doc(libs, phases, raman))
    assert p7.slot_prompt(mix(), ["Quartz"]) == raman_only.replace(libs, "")  # no lines, nothing added
    monkeypatch.setattr(p7, "LIBS_AT", "after")
    assert p7.slot_prompt(s, ["Quartz"]) == p7.fim(x7.doc(phases, raman, libs))


def test_libs_twins_and_their_pairing(tmp_path):
    rec = lambda n, f: cx.XmlRecord(n, f, "", [], "532", [], [])  # noqa: E731
    by = {"Quartz": rec("Quartz", "SiO2"), "Calcite": rec("Calcite", "CaCO3")}
    one = x2.Sample([(1086, 1.0, frozenset({0})), (282, 0.3, frozenset({0}))], 1, True, [("Calcite", "C Ca O")], None, "single", {})
    items = [{"cond": "mixture", "sub": "raman", "a": "Quartz", "b": "Calcite", "share": 0.75, "gold": ["Quartz", "Calcite"], "sample": mix()},
             {"cond": "mixture", "sub": "raman+libs", "a": "Quartz", "b": "Calcite", "share": 0.75, "gold": ["Quartz", "Calcite"], "sample": mix(libs=([(1.0, 1.0)], 1))},
             {"cond": "single", "sub": "varied·rel", "gold": ["Calcite"], "sample": one},
             {"cond": "realmix", "sub": "pack", "gold": ["Calcite"], "sample": one, "no_owners": True}]  # fmt: skip
    tw = p7.libs_twins(items, by)
    assert [t["cond"] for t in tw] == ["mixture", "single"] and all(t["libs_twin"] for t in tw)
    assert tw[0]["sample"].libs == (list(cr._peaks_at("SiO2CaCO3", cx.LIBS_T)), cx.LIBS_T)
    assert tw[1]["sample"].libs == (list(cr._peaks_at("CaCO3", cx.LIBS_T)), cx.LIBS_T) and one.libs is None
    assert [p7.twinnable(it) for it in items] == [p7.twinnable_row(p7.meta(it)) for it in items]
    raman, twin = tmp_path / "r.jsonl", tmp_path / "t.jsonl"
    raman.write_text("".join(json.dumps({**p7.meta(it), "step": "chain"}) + "\n" for it in items))
    twin.write_text("".join(json.dumps({**p7.meta(t), "step": "chain"}) + "\n" for t in tw))
    assert [(a["cond"], b["libs_twin"]) for a, b in p7.pair_twins(str(raman), str(twin))] == [("mixture", True), ("single", True)]
    twin.write_text("".join(json.dumps({**p7.meta(t), "step": "chain"}) + "\n" for t in tw[::-1]))
    with pytest.raises(SystemExit):
        p7.pair_twins(str(raman), str(twin))


def test_the_read_as_an_element_line_in_the_slot_prompt(monkeypatch):
    s = dataclasses.replace(mix(), meta={"read": "C Ca O Si"})
    raman_only = p7.slot_prompt(mix(), ["Quartz"])
    assert p7.slot_prompt(s, ["Quartz"]) == raman_only  # off by default, the read on the sample or not
    monkeypatch.setattr(p7, "ELEMENTS_AT", "before")
    assert p7.slot_prompt(s, ["Quartz"]) == p7.slot_ctx_prompt(s, "C Ca O Si", ["Quartz"])  # the "+" ask's layout
    assert p7.slot_prompt(mix(), ["Quartz"]) == raman_only  # no read, no line
    assert p7.slot_prompt(p7.sub_sample(s, [1086, 282, 712, 155]), []).count("<elements>C Ca O Si</elements>") == 1  # a remainder keeps it
    monkeypatch.setattr(p7, "ELEMENTS_AT", "after")
    assert p7.slot_prompt(s, ["Quartz"]) == p7.fim(x7.doc(x6.phases_text(["Quartz", "?"], 1), x6.block(s), x4.elements_line("C Ca O Si")))


def test_the_probe_sets_follow_the_corrected_floor():
    import probe_steps as ps

    q = [(465, 1.0, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0})), (394, 0.1, frozenset({0}))]
    two = x2.Sample(q + [(1086, 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (300, 0.05, frozenset())], 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], None, "mix2", {})
    one = x2.Sample(q + [(1086, 0.5, frozenset({1})), (300, 0.05, frozenset())], 1, True, [("Quartz", "O Si"), ("Calcite", "C Ca O")], None, "mix2", {})
    it = lambda s: {"cond": "mixture", "sub": "raman", "share": 0.75, "gold": ["Quartz", "Calcite"], "sample": s}  # noqa: E731
    assert ps.floored([it(two)]) == []  # §28: the two-band minor demoted, the mixture dropped as a single in disguise
    kept = ps.floored([it(two)], minor_floor=2)
    assert len(kept) == 1 and kept[0]["gold"] == ["Quartz", "Calcite"] and kept[0]["floor"]
    assert ps.floored([it(one)], minor_floor=2) == []


def test_the_gate_on_the_models_own_names():
    groups = {"Quartz": [128, 205, 465], "Calcite": [1086, 282, 712, 155], "Pyrite": [343, 379]}
    kept, freed = p7.gate_names(["Quartz", "Calcite", "Pyrite"], groups)
    assert kept == ["Quartz", "Calcite"] and freed == {343, 379}  # the first always kept, a later name needs four claims
    kept, freed = p7.gate_names(["Quartz", "Pyrite"], groups)
    assert kept == ["Quartz"] and freed == {343, 379}
    assert p7.gate_names(["Quartz"], groups) == (["Quartz"], set())
    assert p7.gate_names(["Quartz", "Calcite", "Pyrite"], groups, floor=2) == (["Quartz", "Calcite", "Pyrite"], set())


# ── xml8 (§30) ────────────────────────────────────────────────────────
def test_the_xml8_prompts_are_the_corpus_rows(monkeypatch):
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    x8.STOPS.update(x8.STOP_SHARES)
    s = mix(libs=([(193.09, 100.0), (251.61, 100.0)], 10000))
    P = {(k, i): parts for k, i, parts, _ in x8.pieces(s, random.Random(0), elements=True)}
    assert p7.read_prompt(s) == psm(P[("x8:read", None)])
    assert p7.slot_prompt(s, []) == psm(P[("x8:elslot", 0)])  # the gold elements on a gold prefix
    assert p7.slot_prompt(s, ["Quartz"]) == psm(P[("x8:elslot", 1)])
    assert p7.slot_prompt(s, ["Quartz", "Calcite"]) == psm(P[("x8:elslot", 2)])
    assert p7.slot_prompt(s, []).startswith("<|fim_prefix|><sample>\n<elements>C Ca O Si</elements>\n<raman") and p7.slot_prompt(s, []).endswith("<|fim_middle|>")
    r = mix()
    R = {(k, i): parts for k, i, parts, _ in x8.pieces(r, random.Random(0), elements=True)}
    assert p7.slot_prompt(r, []) == psm(R[("x8:slot", 0)]) and "<elements>" not in p7.slot_prompt(r, [])
    read = dataclasses.replace(s, meta={**s.meta, "read": "Ca O Si"})  # the chain's own read replaces the gold set
    assert p7.slot_prompt(read, []) == p7.slot_prompt8(s, [], "Ca O Si") and "<elements>Ca O Si</elements>" in p7.slot_prompt(read, [])
    empty = dataclasses.replace(s, meta={**s.meta, "read": ""})  # an empty read: the plain form, never an empty line
    assert "<elements>" not in p7.slot_prompt(empty, [])
    sub = p7.sub_sample(read, [1086, 282, 712, 155])
    sub.meta["read_left"] = "Ca"
    monkeypatch.setattr(p7, "REMAINDER_ELEMENTS", "left")
    assert p7.Fmt8().single(sub)[0] == p7.slot_prompt8(sub, [], "Ca")
    monkeypatch.setattr(p7, "REMAINDER_ELEMENTS", "read")
    assert p7.Fmt8().single(sub)[0] == p7.slot_prompt8(sub, [], "Ca O Si")
    monkeypatch.setattr(p7, "REMAINDER_ELEMENTS", None)
    assert p7.Fmt8().single(sub)[0] == p7.slot_prompt8(sub, [], None) and "<elements>" not in p7.Fmt8().single(sub)[0]
    sub.meta["read_left"] = ""
    monkeypatch.setattr(p7, "REMAINDER_ELEMENTS", "left")
    assert "<elements>" not in p7.Fmt8().single(sub)[0]  # nothing unexplained: the plain form
    assert p7.Fmt8().confirm(read, ["Quartz", "Calcite"])[0] == p7.slot_prompt(read, ["Quartz", "Calcite"])
    assert p7.Fmt8().recall("Quartz", 1)[0] == p7.recall_prompt("Quartz", 1)


def test_the_xml8_chain_reads_then_slots_with_the_read_and_asks_the_remainder_with_the_unexplained_elements(monkeypatch):
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    monkeypatch.setattr(p7, "REMAINDER_ELEMENTS", "left")
    s = mix(libs=([(193.09, 100.0), (251.61, 100.0)], 10000))
    quartz = "<raman>" + "".join(f"<band>{' '.join(str(b))}</band>" for b in (128, 205, 355, 394, 465)) + "</raman>"
    calcite = "<raman>" + "".join(f"<band>{' '.join(str(b))}</band>" for b in (155, 282, 712, 1086)) + "</raman>"

    def gen(P, step):
        out = []
        for p in P:
            if step == "read":
                out.append("C Ca O Si</elements>")
            elif step == "slot" and "<elements>C Ca O Si</elements>" in p and '<phase id="2">' not in p:
                out.append("Quartz</species>")
            elif step == "slot" and "<elements>C Ca O Si</elements>" in p and '<phase id="3">' not in p:
                out.append(p7.STOP)  # the stop after one name: the remainder must catch Calcite
            elif step == "slot" and "<elements>C Ca</elements>" in p:
                out.append("Calcite</species>")  # the remainder, asked with the unexplained elements
            elif step == "slot":
                out.append(p7.STOP)
            elif step == "recall":
                out.append((quartz if "Quartz" in p else calcite) + "</raman>")
            elif step == "elements":
                out.append(("O Si" if "Quartz" in p else "C Ca O") + "</elements>")
            else:
                out.append("")
        return out

    trace: list = []
    res = p7.drive(gen, [{"sample": s, "gold": ["Quartz", "Calcite"]}], p7.Fmt8(), trace)[0]
    assert res["read"] == "C Ca O Si" and res["model_names"] == ["Quartz"] and res["model_stop"]
    assert res["checked_names"] == ["Quartz", "Calcite"] and res["unexplained"] == [] and res["leftover"] == [300]
    rem = [t for t in trace if t.get("step") == "remainder"]
    assert len(rem) == 1 and "<elements>C Ca</elements>" in rem[0]["prompt"] and rem[0]["prompt"].index("</raman>") < rem[0]["prompt"].index('<phase id="1">')
    slots = [t for t in trace if t.get("step") == "slot"]
    assert all("<elements>C Ca O Si</elements>\n<raman" in t["prompt"] for t in slots)
    conf = [t for t in trace if t.get("step") == "confirm"]
    assert len(conf) == 1 and '<phase id="3"><species>' in conf[0]["prompt"] and res["confirm"]


# ── the recall forms (§30 H3b) ───────────────────────────────────────
QUARTZ_S1 = {  # the stage-1 reference documents of Quartz's canonical Raman fact (v7/stage1/docs/reference.jsonl), frames 8, 9, 6, 5
    8: "The strongest-region Raman features of Quartz (SiO2) sit at 204.8, 265.5, 356.1, 403.9, 465.1, 509.5, 809.3 cm-1, peak-picked from the RRUFF spectrum (R110108).",
    9: "If you measure Quartz (SiO2) by Raman spectroscopy at 532 nm excitation, expect bands near 204.8, 265.5, 356.1, 403.9, 465.1, 509.5, 809.3 cm-1 — peak-picked from the RRUFF spectrum (R110108).",
    6: "Quartz: Raman bands 204.8, 265.5, 356.1, 403.9, 465.1, 509.5, 809.3 cm-1 (peak-picked from the RRUFF spectrum (R110108)).",
    5: "A Raman measurement of Quartz at 532 nm excitation gives 204.8, 265.5, 356.1, 403.9, 465.1, 509.5, 809.3 cm-1, peak-picked from the RRUFF spectrum (R110108).",
}


def test_the_stage1_recall_prompt_is_the_trained_documents_own_bytes(tmp_path):
    choice = p7.s1_frame_choice("Quartz")
    assert [i for i, _ in choice] == [8, 9, 6, 5] and choice[0][1] == ") sit at"  # stage 1's rank order; every frame names the species
    assert p7.s1_prompt_from_doc(QUARTZ_S1[8], ") sit at") == "The strongest-region Raman features of Quartz (SiO2) sit at"
    assert p7.s1_prompt_from_doc(QUARTZ_S1[6], " bands") == "Quartz: Raman bands"
    assert p7.s1_prompt_from_doc("no list here", ") sit at") is None
    docs = tmp_path / "reference.jsonl"
    rows = [{"doc_id": f"ref:raman:canonical:Quartz:f{i}", "text": t} for i, t in QUARTZ_S1.items()]
    rows += [{"doc_id": "ref:raman:canonical:Quartz:inv2", "text": "Bands at 204.8 cm-1 identify Quartz."}, {"doc_id": "ref:formula:Quartz:f1", "text": "x"}]
    docs.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    P = p7.s1_recall_prompts(str(docs))
    assert P == {"Quartz": "The strongest-region Raman features of Quartz (SiO2) sit at"}  # the first-ranked frame, the inverse rows ignored
    assert p7.parse_prose_bands(" 204.8, 265.5, 356.1, 403.9, 465.1, 509.5, 809.3 cm-1, peak-picked from the RRUFF spectrum (R110108).<|endoftext|>") == [205, 266, 356, 404, 465, 510, 809]
    assert p7.parse_prose_bands(" 414, 492.6 and 618 then nothing\nmore 5") == [414, 493, 618]  # no unit: the first line
    assert p7.recall_lookup(P, "quartz") == P["Quartz"] and p7.recall_lookup(P, "Calcite") is None


def test_the_chain_recalls_through_the_form_asked(monkeypatch):
    monkeypatch.setattr(p7, "FORMAT", "xml8")
    s = mix()
    prompts = {"Quartz": "The strongest-region Raman features of Quartz (SiO2) sit at", "Calcite": "Calcite: Raman bands"}
    lists = {"Quartz": " 128, 204.8, 355, 394.1, 465 cm-1, peak-picked", "Calcite": " 155.2, 282, 712, 1086 cm-1 (peak-picked)"}

    def gen(P, step):
        out = []
        for p in P:
            if step == "slot" and '<phase id="2">' not in p:
                out.append("Quartz</species>")
            elif step == "slot" and '<phase id="3">' not in p:
                out.append("Calcite</species>")
            elif step == "slot":
                out.append(p7.STOP)
            elif step == "recall":
                assert not p.startswith("<|fim_prefix|>") and p in prompts.values()  # the trained statement, no sentinel
                out.append(lists["Quartz" if "Quartz" in p else "Calcite"])
            elif step == "elements":
                out.append(("O Si" if "Quartz" in p else "C Ca O") + "</elements>")
            else:
                out.append("")
        return out

    monkeypatch.setattr(p7, "RECALL_FORM", "s1prose")
    monkeypatch.setattr(p7, "S1_PROMPTS", prompts)
    trace: list = []
    res = p7.drive(gen, [{"sample": s, "gold": ["Quartz", "Calcite"]}], p7.Fmt8(), trace)[0]
    assert res["model_names"] == ["Quartz", "Calcite"] and res["recalled"] == {"Quartz": [128, 205, 355, 394, 465], "Calcite": [155, 282, 712, 1086]}
    assert res["groups"] == [[128, 205, 355, 394, 465], [155, 282, 712, 1086]] and res["leftover"] == [300]
    rec = [t for t in trace if t.get("step") == "recall"]
    assert [t["form"] for t in rec] == ["s1prose", "s1prose"] and {t["name"]: t["prompt"] for t in rec} == prompts  # asked in name order
    # a name no statement covers recalls nothing and is noted without a prompt
    monkeypatch.setattr(p7, "S1_PROMPTS", {"Quartz": prompts["Quartz"]})
    trace.clear()
    res = p7.drive(gen, [{"sample": s, "gold": ["Quartz", "Calcite"]}], p7.Fmt8(), trace)[0]
    assert res["recalled"]["Calcite"] == [] and [t for t in trace if t.get("step") == "recall" and t.get("prompt") is None][0]["name"] == "Calcite"
    # canon: the reference layer's list, no generation
    monkeypatch.setattr(p7, "RECALL_FORM", "canon")
    monkeypatch.setattr(p7, "CANON", {"Quartz": [(465.1, 1.0), (204.8, 0.3), (128.0, 0.2), (355.0, 0.1), (394.0, 0.1)], "Calcite": [(1086.0, 1.0), (282.0, 0.2), (712.0, 0.1), (155.0, 0.1)]})
    calls = []

    def gen2(P, step):
        calls.append((step, len(P)))
        return gen(P, step)

    trace.clear()
    res = p7.drive(gen2, [{"sample": s, "gold": ["Quartz", "Calcite"]}], p7.Fmt8(), trace)[0]
    assert not [c for c in calls if c[0] == "recall" and c[1]] and res["recalled"]["Quartz"] == [465, 205, 128, 355, 394] and res["groups"][1] == [155, 282, 712, 1086]
    assert all(t["form"] == "canon" for t in trace if t.get("step") == "recall")
    with pytest.raises(ValueError):
        p7.set_recall_form("xml1", ({}, {}, {}, {}))
