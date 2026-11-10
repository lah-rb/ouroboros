"""train_pairs: a packed corpus's multi-phase samples read back from the row ids and the decoded rows -- the declared
<species> and a slot row's FIM middle (the stop, a special token, is not a name); every pair of a sample counted once,
with the phase order and the per-species sample counts."""

from __future__ import annotations

import train_pairs as tp

SLOT1 = ('<|fim_prefix|><sample>\n<raman><band>1 5 2</band></raman>\n<phase id="1"><species>Schuilingite-(Nd)</species></phase>'
         '<phase id="2"><species><|fim_suffix|></species></phase>\n</sample><|fim_middle|>Manjiroite<|endoftext|>')
STOP2 = ('<|fim_prefix|><sample>\n<phase id="1"><species>Gypsum</species></phase><phase id="2"><species>Jeremejevite</species></phase>'
         '<phase id="3"><species><|fim_suffix|></species></phase>\n</sample><|fim_middle|><|extra_id_0|><|endoftext|>')
ASSIGN1 = ('<|fim_prefix|><sample>\n<phase id="1"><species>Dolomite</species></phase><phase id="2"><species>Calcite</species></phase>\n'
           '<assign id="2" content="bands"><|fim_suffix|></assign>\n</sample><|fim_middle|>0 1 1<|endoftext|>')


def test_stem_kind_reads_the_sample_and_the_row():
    assert tp.stem_kind("x9:Manjiroite:mix:4:x9:elslot:1") == ("x9:Manjiroite:mix:4", "mix", "elslot", 1)
    assert tp.stem_kind("x9:Anatase:plan:Titanite:clean:x9:read:") == ("x9:Anatase:plan:Titanite:clean", "plan", "read", 0)
    assert tp.stem_kind("x9:pack:5:0:lookup:x9:slot:0")[1] == "pack"
    assert tp.stem_kind("x9:Cornetite:fact:species-elements:0") is None  # facts carry no row part
    assert tp.stem_kind("paper:abc") is None


def test_phases_of_takes_the_middle_name_but_not_the_stop():
    assert tp.phases_of(SLOT1, "elslot") == ["Schuilingite-(Nd)", "Manjiroite"]
    assert tp.phases_of(STOP2, "elslot") == ["Gypsum", "Jeremejevite"]
    assert tp.phases_of(ASSIGN1, "assign") == ["Dolomite", "Calcite"]  # an assign row's middle is the mask, never a name


def test_pair_table_counts_each_pair_of_a_sample_with_order_and_species():
    per = {"c1": ({"x9:A:mix:0": ["A", "B", "C"], "x9:B:plan:A:0.5:0": ["B", "A"], "x9:A:single:v0": ["A"]},
                  {"x9:A:mix:0": True}, {"x9:A:mix:0": "mix", "x9:B:plan:A:0.5:0": "plan", "x9:A:single:v0": "single"})}
    tab = tp.pair_table(per)
    pairs = {frozenset(d["pair"]): d for d in tab["pairs"]}
    assert set(pairs) == {frozenset("AB"), frozenset("AC"), frozenset("BC")}
    ab = pairs[frozenset("AB")]
    assert ab["n"] == 2 and ab["n_assign"] == 1 and ab["first"] == {"A": 1, "B": 1} and ab["by_kind"] == {"mix": 1, "plan": 1}
    assert tab["species"] == {"A": 3, "B": 2, "C": 1}  # the single counts for A's familiarity, not as a pair
    assert tab["samples"] == {"c1 mix 3-phase": 1, "c1 plan 2-phase": 1}


def test_an_xml10_id_keeps_its_inner_row_tag():
    assert tp.stem_kind("x10:Foo:mix:4:x9:assign:0") == ("x10:Foo:mix:4", "mix", "assign", 0)
    assert tp.stem_species("x10:Foo:mix:4") == "Foo"
