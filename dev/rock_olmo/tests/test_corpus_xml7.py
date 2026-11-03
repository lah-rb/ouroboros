"""xml7 (§28d, the operator's design of 2026-11-03): the basics, one field in and one field out. The rows -- read,
element -> lines, the slot (with the stop after the last phase), recall, bands -> elements, elements -> bands and the
three fact pairs -- are valid under schema/xml7.rng; the slot order follows the strongest band as rendered and
leaves a tie (or a block without rel) open ("don't break the tie"); the read's target carries a demoted phase's
elements; the stop is one trained token; xml6's shapes are not xml7."""

from __future__ import annotations

import os
import random

import pytest

import corpus_xml as cx
import corpus_xml2 as x2
import corpus_xml6 as x6
import corpus_xml7 as x7
import corpus_xml_resolution as cr
import schema_check as sc

CAL = cx.XmlRecord("Calcite", "CaCO3", "trigonal", [1086, 282, 155, 712], "532", [422.67], [{"element": e, "stage": 1, "lines": []} for e in ("C", "Ca", "O")])
LIBS = ([(193.09, 100.0), (251.61, 100.0)], 10000)


def mix(libs=None, rel=True, quartz_top=1.0, meta=None) -> x2.Sample:
    """Quartz (5 own bands) with Calcite (4) and an impurity at 300; Quartz's strongest band at `quartz_top`."""
    q = [(465, quartz_top, frozenset({0})), (205, 0.3, frozenset({0})), (128, 0.2, frozenset({0})), (355, 0.1, frozenset({0})), (394, 0.1, frozenset({0}))]
    c = [(1086, 1.0 if quartz_top < 1.0 else 0.5, frozenset({1})), (282, 0.2, frozenset({1})), (712, 0.1, frozenset({1})), (155, 0.1, frozenset({1}))]
    return x2.Sample(q + c + [(300, 0.05, frozenset())], 1, rel, [("Quartz", "O Si"), ("Calcite", "C Ca O")], libs, "mix2", dict(meta or {"shares": [0.9, 0.1]}))


def tie() -> x2.Sample:
    """Both phases' strongest bands render rel 100 (0.998 and 1.0)."""
    return mix(quartz_top=0.998)


def single(libs=None) -> x2.Sample:
    b = [(1086, 1.0, frozenset({0})), (282, 0.3, frozenset({0})), (712, 0.2, frozenset({0})), (155, 0.2, frozenset({0})), (300, 0.05, frozenset())]
    return x2.Sample(b, 1, True, [("Calcite", "C Ca O")], libs, "single", {})


def valid(pre, mid, suf):
    status, err = sc.check(pre + mid + suf, "xml7")
    assert status == "valid", (err, pre + mid + suf)


def test_the_slot_order_follows_the_rendered_strongest_band_and_leaves_a_tie_open():
    assert x7.next_candidates(mix(), []) == [0] and x7.next_candidates(mix(), [0]) == [1]
    assert x7.next_candidates(tie(), []) == [0, 1]  # 99.8 and 100 both render as 100
    assert x7.next_candidates(mix(rel=False), []) == [0, 1]  # no rel shown: no order is visible
    firsts = {x7.ordered(tie(), random.Random(seed)).phases[0][0] for seed in range(40)}
    assert firsts == {"Quartz", "Calcite"}
    assert {x7.ordered(mix(), random.Random(seed)).phases[0][0] for seed in range(40)} == {"Quartz"}
    s = x7.ordered(tie(), random.Random(1))
    first = s.phases[0][0]
    assert {b for b, _, o in s.bands if 0 in o} == ({465, 205, 128, 355, 394} if first == "Quartz" else {1086, 282, 712, 155})  # owners remapped
    assert x7.valid_order(tie(), ["Calcite", "Quartz"]) and x7.valid_order(tie(), ["Quartz", "Calcite"])
    assert x7.valid_order(mix(), ["Quartz", "Calcite"]) and not x7.valid_order(mix(), ["Calcite"]) and not x7.valid_order(mix(), ["Quartz", "Quartz"])


def test_a_mixture_gives_bands_to_elements_a_slot_per_phase_and_the_stop():
    P = x7.pieces(mix(), random.Random(0))
    assert [(k, i, mid) for k, i, _, mid in P] == [("x7:b2e", None, "C Ca O Si"), ("x7:slot", 0, "Quartz"), ("x7:slot", 1, "Calcite"), ("x7:slot", 2, x7.STOP)]
    (_, _, (pre, suf), _) = P[3]
    assert pre == '<sample>\n<phase id="1"><species>Quartz</species></phase><phase id="2"><species>Calcite</species></phase><phase id="3"><species>'
    assert suf.startswith("</species></phase>\n<raman resolution_cm1=\"1\">") and "num=" not in pre + suf and 'phase="' not in pre + suf
    assert P[1][2][0] == '<sample>\n<phase id="1"><species>' and "<phase id=\"2\">" not in P[1][2][1]  # later slots absent
    for _, _, (pre, suf), mid in P:
        valid(pre, mid, suf)
        assert "<elements>" not in pre + suf or (pre + suf).count("<elements>") == 1 and "<phase" not in pre + suf  # no slot shows elements


def test_a_single_asks_the_stop_only_when_told_and_a_floor_cut_mixture_always():
    assert [k for k, *_ in x7.pieces(single(), random.Random(0), stop=False)] == ["x7:b2e", "x7:slot"]
    assert x7.pieces(single(), random.Random(0), stop=True)[-1][3] == x7.STOP
    cut = x2.Sample(single().bands, 1, True, [("Calcite", "C Ca O")], None, "mix2", {"demoted": ["Quartz"]})
    before = dict(x7.STOPS)
    x7.STOPS.update(single_share=0.0)
    try:
        rows = x7.rows_for_sample(cut, "x5:Calcite:mix:0", random.Random(0), val=False)
        assert rows[-1]["completion"] == x7.STOP and rows[-1]["stop"]  # the hard negative
        assert not any(r["stop"] for r in x7.rows_for_sample(single(), "x5:Calcite:single:e0", random.Random(0), val=False))
    finally:
        x7.STOPS.update(before)


def test_a_lookup_draw_gives_its_slot_recall_and_elements_to_bands_with_no_context():
    P = x7.pieces(single(libs=LIBS), random.Random(0), lookup_only=True, lookup_libs=False, recall=True, elements=True)
    assert [k for k, *_ in P] == ["x7:slot", "x7:recall", "x7:e2b"]  # LIBS not shown: no read
    grp = '<band rel="20">1 5 5</band><band rel="30">2 8 2</band><band rel="20">7 1 2</band><band rel="100">1 0 8 6</band>'
    assert P[1][3] == grp and P[2][3] == grp  # the own bands, the impurity left out
    assert P[2][2] == ('<sample>\n<raman resolution_cm1="1">', "</raman>\n<elements>C Ca O</elements>\n</sample>")
    for _, _, (pre, suf), mid in P:
        valid(pre, mid, suf)
    assert [k for k, *_ in x7.pieces(single(libs=LIBS), random.Random(0), lookup_only=True, lookup_libs=True, elements=True)] == ["x7:read", "x7:slot"]


def test_the_read_carries_a_demoted_phases_elements():
    x7.SPECIES_ELEMENTS.update({"Quartz": "O Si"})
    s = x2.Sample(single().bands, 1, True, [("Calcite", "C Ca O")], LIBS, "mix2", {"demoted": ["Quartz"]})
    P = x7.pieces(s, random.Random(0), elements=True, stop=True)
    assert P[0][0] == "x7:read" and P[0][3] == "C Ca O Si"  # its lines are in the block
    assert P[1][0] == "x7:b2e" and P[1][3] == "C Ca O"  # the Raman block supports the target only
    for _, _, (pre, suf), mid in P:
        valid(pre, mid, suf)


def test_the_fact_pairs_and_element_lines():
    rows = x7.fact_rows(CAL, 2, random.Random(0), val=False)
    assert sorted({(r["given"], r["blank"], r["completion"]) for r in rows}) == [("formula", "elements", "C Ca O"), ("species", "elements", "C Ca O"),
                                                                                  ("species", "formula", "CaCO3")]
    for r in rows:
        assert sc.check(sc.rebuild(r), "xml7")[0] == "valid"
    assert sc.check("<sample>\n<phase><species>Calcite</species><formula>CaCO3</formula><elements>C Ca O</elements></phase>\n</sample>", "xml7")[0] == "invalid"
    mid = x7.lines_text("Fe", 10000)
    assert mid == "".join(f'<peak rel="{cx.rel_str(r)}">{cx.digit_str(f"{nm:.2f}")}</peak>' for nm, r in sorted(cr._peaks_at("Fe", 10000)))
    lines = x7.element_rows([CAL], set(), {"lines_draws": 2})
    assert len(lines) == 3 * len(x7.TEMPERATURES) * 2 and {r["species"] for r in lines} == {"C", "Ca", "O"}
    for r in lines[:: len(x7.TEMPERATURES)]:
        assert sc.check(sc.rebuild(r), "xml7")[0] == "valid"


def test_the_stop_is_only_valid_last_and_xml6_shapes_are_not_xml7():
    assert sc.RESERVED == {x7.STOP: "<stop/>"}
    block = '<raman resolution_cm1="1"><band rel="100">4 6 5</band></raman>'
    assert sc.check(f'<sample>\n<phase id="1"><species>Quartz</species></phase><phase id="2"><species>{x7.STOP}</species></phase>\n{block}\n</sample>', "xml7")[0] == "valid"
    assert sc.check(f'<sample>\n<phase id="1"><species>{x7.STOP}</species></phase><phase id="2"><species>Quartz</species></phase>\n{block}\n</sample>', "xml7")[0] == "invalid"
    for k, _, (pre, suf), mid in x6.pieces(mix()):
        if k in ("x6:count", "x6:label"):
            assert sc.check(pre + mid + suf, "xml7")[0] == "invalid", k


def test_the_stop_is_one_token():
    transformers = pytest.importorskip("transformers")
    tok_dir = os.path.expanduser("~/models/OLMo-2-0425-1B")
    if not os.path.isdir(tok_dir):
        pytest.skip("tokenizer not on this machine")
    tok = transformers.AutoTokenizer.from_pretrained(tok_dir)
    assert tok(x7.STOP, add_special_tokens=False)["input_ids"] == [100256]
    assert tok.decode([100256], skip_special_tokens=True) == x7.STOP  # kept on decode
