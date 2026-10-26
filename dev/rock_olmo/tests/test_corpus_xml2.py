"""xml2 (§26): the multi-phase sample -- what is observed, the phases in one syntax (group, then name), the rows
that teach each step, and which pack samples may become rows."""

from __future__ import annotations

import json
import os
import random

import pytest

import corpus_xml as cx
import corpus_xml2 as x2
import libs_saha as S

needs_data = pytest.mark.skipif(not (os.path.isfile(S.IE_FILE) and os.path.isdir(S.LEVELS_DIR)), reason="nist_asd_full absent")

GROUPS = [{"element": "C", "stage": 1, "basis": "boltzmann_lte", "lines": [[193.09, 100.0, False]]},
          {"element": "Ca", "stage": 1, "basis": "boltzmann_lte", "lines": [[422.67, 100.0, False]]},
          {"element": "O", "stage": 1, "basis": "boltzmann_lte", "lines": [[777.19, 100.0, False]]}]  # fmt: skip
CAL = cx.XmlRecord("Calcite", "CaCO3", "", [1086, 282, 155, 712], "532", [422.67], GROUPS)
QTZ = cx.XmlRecord("Quartz", "SiO2", "", [465, 206, 128, 355], "532", [251.61], [GROUPS[2], {**GROUPS[0], "element": "Si"}])
CAL_PK = [(155.2, 0.165), (281.6, 0.414), (712.6, 0.086), (1086.2, 1.0), (1435.0, 0.05)]
QTZ_PK = [(128.0, 0.3), (206.0, 0.4), (355.0, 0.1), (465.0, 1.0)]


def two_phase() -> x2.Sample:
    bands = [(1086, 1.0, frozenset({0})), (465, 0.6, frozenset({1})), (282, 0.4, frozenset({0})), (206, 0.25, frozenset({1})),
             (300, 0.1, frozenset())]  # fmt: skip
    return x2.Sample(bands, 5, True, [("Calcite", "C Ca O"), ("Quartz", "O Si")], ([(193.09, 100.0), (251.61, 100.0)], 10000), "mix2")


def test_the_document_shows_sorted_bands_and_one_line_per_phase():
    doc = x2.document(two_phase())
    lines = doc.split("\n")
    assert lines[0] == "<sample>"
    assert lines[1] == ('<raman resolution_cm1="5"><band rel="25">2 0 6</band><band rel="40">2 8 2</band><band rel="10">3 0 0</band>'
                        '<band rel="60">4 6 5</band><band rel="100">1 0 8 6</band></raman>')  # position-sorted, rel on every band
    assert lines[2].startswith('<libs temperature_k="10000"><peak')
    assert lines[3] == ("<phase><raman><band>2 8 2</band><band>1 0 8 6</band></raman><elements>C Ca O</elements>"
                        "<species>Calcite</species></phase>")  # the group first, then the name
    assert lines[4] == "<phase><raman><band>2 0 6</band><band>4 6 5</band></raman><elements>O Si</elements><species>Quartz</species></phase>"
    assert lines[5] == "</sample>" and "3 0 0" not in lines[3] + lines[4]  # the impurity band is claimed by no phase


def test_without_rel_or_libs_the_fields_are_absent_not_blank():
    s = two_phase()
    s.show_rel, s.libs = False, None
    doc = x2.document(s)
    assert "rel=" not in doc and "<libs" not in doc and "<elements>" not in doc


def test_rows_teach_the_chain_and_each_step_in_order():
    rows = x2.rows_for_sample(two_phase(), "t", random.Random(0), val=False)
    kinds = [r["kind"] for r in rows]
    assert kinds == ["x2:chain", "x2:group", "x2:name", "x2:group", "x2:name"]
    chain, g0, n0, g1, n1 = rows
    assert chain["completion"].count("<phase>") == 2 and chain["prompt"].count("<phase>") == 0  # the model writes every phase
    assert g0["completion"].startswith("<raman><band>2 8 2</band>") and "<species>" not in g0["prompt"]  # the group, before any name
    assert n0["completion"] == "Calcite" and "<raman><band>2 8 2</band>" in n0["prompt"]
    assert "Calcite</species></phase>" in g1["prompt"] and "Quartz" not in g1["prompt"]  # phase 2 sees phase 1, never itself
    assert n1["completion"] == "Quartz"
    look = x2.rows_for_sample(two_phase(), "t", random.Random(0), val=False, lookup=True)
    assert [r["kind"] for r in look] == ["x2:lookup", "x2:lookup"] and "<libs" not in look[0]["prompt"]


def test_a_single_exact_sample_is_the_species_own_strongest_bands():
    s = x2.single_sample(CAL, CAL_PK, [], "t", 0, exact=True, libs=False)
    assert s.grid == 1 and len(s.phases) == 1 and all(o == frozenset({0}) for *_, o in s.bands)
    strongest = sorted(CAL_PK, key=lambda x: -x[1])[: len(s.bands)]
    assert sorted(b for b, *_ in s.bands) == sorted(int(round(p)) for p, _ in strongest)


def test_varied_singles_are_seeded_and_impurities_belong_to_no_phase():
    pool = [600.0, 610.0, 990.0]
    draws = [x2.single_sample(CAL, CAL_PK, pool, "t", d, exact=False, severity=(0.6, 0.6), libs=False) for d in range(40)]
    assert x2.single_sample(CAL, CAL_PK, pool, "t", 3, exact=False, severity=(0.6, 0.6), libs=False).bands == draws[3].bands
    assert any(not o for s in draws for *_, o in s.bands)  # some impurity shown
    assert all(any(o for *_, o in s.bands) for s in draws)  # the species always keeps a band


def test_a_mixture_orders_phases_by_shown_intensity_and_keeps_two_bands_each():
    made = [x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], "t", a, libs=False) for a in range(30)]
    ok = [s for s in made if s is not None]
    assert ok
    for s in ok:
        assert {p for p, _ in s.phases} == {"Calcite", "Quartz"}
        for i in range(2):
            assert sum(i in o for *_, o in s.bands) >= x2.MIN_PHASE_BANDS
        contrib = [sum(r for _, r, o in s.bands if i in o) for i in range(2)]
        assert contrib[0] >= contrib[1] - 0.35  # strongest first (shared bands count for both here)


@needs_data
def test_a_mixture_plasma_shows_the_union_of_elements():
    for a in range(20):
        s = x2.mixture_sample([CAL, QTZ], [CAL_PK, QTZ_PK], "libs", a, libs=True)
        if s is not None:
            break
    text = x2.head(s)
    assert "<libs" in text and s.libs[1] % 100 == 0
    assert {p for p, _ in s.phases} == {"Calcite", "Quartz"} and x2.group(s, 0).endswith("</elements>")


def test_pack_samples_keep_only_verified_single_phase_natural_ambient(tmp_path, monkeypatch):
    ds = tmp_path / "dataset"
    ds.mkdir()
    peaks = [{"peak_cm-1": 1086}, {"peak_cm-1": 282}, {"peak_cm-1": 465}, {"peak_cm-1": 712}, {"peak_cm-1": 155}]
    (ds / "k1.json").write_text(json.dumps({"data": {"raman_peak_wavenumber_cm-1": peaks}}))
    monkeypatch.setattr(x2, "DATASET", str(ds))
    reply = {"peaks": [{"i": 0, "found": True, "measured": True, "phase": "calcite", "sample": "A"},
                       {"i": 1, "found": True, "measured": True, "phase": "Calcite", "sample": "A"},
                       {"i": 4, "found": True, "measured": False, "phase": "Calcite", "sample": "A"},  # quoted: dropped
                       {"i": 2, "found": True, "measured": True, "phase": "Quartz", "sample": "B"},
                       {"i": 0, "found": True, "measured": True, "phase": "Calcite", "sample": "B"},
                       {"i": 3, "found": True, "measured": True, "phase": "Calcite", "sample": "C"},
                       {"i": 1, "found": True, "measured": True, "phase": "Calcite", "sample": "C"},
                       {"i": 3, "found": True, "measured": True, "phase": "Kaolinite", "sample": "D"},
                       {"i": 4, "found": True, "measured": True, "phase": "Kaolinite", "sample": "D"}],
             "samples": [{"sample": "A", "phases": ["Calcite"], "natural": True, "ambient": True},
                         {"sample": "B", "phases": ["Calcite", "Quartz"], "natural": True, "ambient": True},
                         {"sample": "C", "phases": ["Calcite"], "natural": False, "ambient": True},
                         {"sample": "D", "phases": ["Kaolinite", "Calcite"], "natural": True, "ambient": True}]}  # fmt: skip
    (tmp_path / "results.jsonl").write_text(json.dumps({"job": "k1", "paper_key": "k1", "ok": True, "reply": reply}) + "\n")
    unseen = []
    singles, multis, census = x2.pack_samples(str(tmp_path), {"Calcite": CAL, "Quartz": QTZ}, unseen)
    assert [(u["sample"], u["phases"], u["record_phases"]) for u in unseen] == [("D", ["Kaolinite", "Calcite"], {"Calcite": "Calcite"})]
    assert [(s["sample"], s["bands"]) for s in singles] == [("A", [(282, "Calcite"), (1086, "Calcite")])]
    assert [m["sample"] for m in multis] == ["B"] and census["samples_not_natural_or_ambient"] == 1
    s = x2.pack_sample(singles[0], CAL)
    assert x2.document(s).split("\n")[1] == '<raman resolution_cm1="1"><band>2 8 2</band><band>1 0 8 6</band></raman>'


def test_a_real_spectrum_is_used_as_measured():
    spec = {"sample_id": "R1", "source": "RRUFF", "laser_nm": "785", "same_sample": False,
            "peaks": [[154.0, 0.2], [283.0, 0.5], [713.0, 0.1], [1087.0, 1.0], [1436.0, 0.05]]}  # fmt: skip
    s0 = x2.real_sample(CAL, spec, "t", 0, variant=0, libs=False)
    assert s0.grid == 1 and s0.kind == "real" and s0.meta["spectrum"] == "R1|785"
    strongest = sorted(spec["peaks"], key=lambda x: -x[1])[: len(s0.bands)]
    assert sorted(b for b, *_ in s0.bands) == sorted(int(p) for p, _ in strongest)  # its own peaks, no jitter
    later = [x2.real_sample(CAL, spec, "t", 0, variant=v, libs=False) for v in range(1, 30)]
    assert all(all(b % s.grid == 0 for b, *_ in s.bands) for s in later) and {s.grid for s in later} > {1}


def test_real_spectra_drop_copies_of_the_canonical_and_prefer_other_samples():
    copy = {"sample_id": "C", "source": "RRUFF", "laser_nm": "532", "same_sample": True, "peaks": [list(p) for p in CAL_PK]}
    same = {"sample_id": "C", "source": "RRUFF", "laser_nm": "785", "same_sample": True, "peaks": [[1086.0, 1.0], [282.0, 0.9], [155.0, 0.1], [712.0, 0.3]]}
    other = {"sample_id": "B", "source": "ROD", "laser_nm": "", "same_sample": False, "peaks": [[1085.0, 1.0], [281.0, 0.3], [154.0, 0.2], [711.0, 0.1]]}
    got = x2.real_spectra({"Calcite": [copy, same, other]}, "Calcite", CAL_PK, cap=8)
    assert [g["sample_id"] for g in got] == ["B", "C"] and got[1]["laser_nm"] == "785"
    assert len(x2.real_spectra({"Calcite": [copy, same, other]}, "Calcite", CAL_PK, cap=1)) == 1


def test_pack_variants_stay_real_anchored():
    item = {"paper_key": "k", "sample": "A", "phases": ["Calcite"], "bands": [(155, "Calcite"), (282, "Calcite"), (712, "Calcite"), (1086, "Calcite")]}
    v0 = x2.pack_sample(item, CAL, 0)
    assert [b for b, *_ in v0.bands] == [155, 282, 712, 1086] and v0.grid == 1
    for v in range(1, 6):
        s = x2.pack_sample(item, CAL, v)
        assert len(s.bands) == 3 and all(b % s.grid == 0 for b, *_ in s.bands)  # one band left out, on its grid


def test_intensity_codes_map_to_rel_and_a_pack_sample_carries_them_on_every_band_or_none():
    assert [x2.code_rel(v) for v in ("vs", "s", "m", "w", "vw", "vw, sh", "sh", "s br", "40", None)] == [1.0, 0.75, 0.5, 0.25, 0.1, 0.1, None, 0.75, 40.0, None]
    item = {"paper_key": "k", "sample": "A", "phases": ["Calcite"], "bands": [(282, "Calcite"), (1086, "Calcite")], "rel": {"282": 0.41, "1086": 1.0}}
    s = x2.pack_sample(item, CAL, 0)
    assert s.show_rel and x2.document(s).split("\n")[1] == '<raman resolution_cm1="1"><band rel="41">2 8 2</band><band rel="100">1 0 8 6</band></raman>'
    v = x2.pack_sample(item, CAL, 1)
    assert v.show_rel and all(r in (0.41, 1.0) for _, r, _ in v.bands)  # the paper's values follow the bands onto the grid
    assert not x2.pack_sample({**item, "rel": None}, CAL, 0).show_rel


def test_the_group_carries_rel_only_when_asked_and_shown():
    s = two_phase()
    assert "rel=" not in x2.group(s, 0)
    assert x2.group(s, 0, rel=True) == '<raman><band rel="40">2 8 2</band><band rel="100">1 0 8 6</band></raman><elements>C Ca O</elements>'
    s.show_rel = False
    assert "rel=" not in x2.group(s, 0, rel=True)  # no intensities shown: none claimed
