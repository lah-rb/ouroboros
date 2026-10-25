"""§23g: the composition answer, the Saha measured form, and which species get abundance rows."""

from __future__ import annotations

import math
import os

import pytest

import corpus_xml as cx
import corpus_xml_resolution as cr
import libs_saha as S

needs_data = pytest.mark.skipif(not (os.path.isfile(S.IE_FILE) and os.path.isdir(S.LEVELS_DIR)), reason="nist_asd_full absent")

GROUPS = [
    {"element": "Fe", "stage": 1, "basis": "boltzmann_lte", "lines": [[248.33, 100.0, False]]},
    {"element": "O", "stage": 1, "basis": "boltzmann_lte", "lines": [[777.19, 100.0, False]]},
]
HEM = cx.XmlRecord("Hematite", "Fe2O3", "", [1320, 410, 290, 225], "532", [248.33, 777.19], GROUPS)


def test_composition_is_atomic_percent_largest_first_digit_by_digit():
    assert cx.composition_str({"Fe": 2, "O": 3}) == "O 6 0 . 0 Fe 4 0 . 0"
    assert cx.composition_str({"Ca": 1, "C": 1, "O": 3}) == "O 6 0 . 0 C 2 0 . 0 Ca 2 0 . 0"  # ties alphabetical
    assert cx.composition_str({"Fe": 3, "O": 4}) == "O 5 7 . 1 Fe 4 2 . 9"
    assert cx.composition_str({"C": 1}) == "C 1 0 0 . 0"
    with pytest.raises(ValueError):
        cx.composition_str({})


def test_the_saha_block_states_n_e_and_keeps_its_string_intensities():
    block = cx.libs_peaks_block([(777.2, "0.12"), (248.3, "100")], 9300, digits=True, electron_density="3.2e17")
    assert block == ('<libs temperature_k="9300" electron_density_cm3="3.2e17"><peak rel="100">2 4 8 . 3 0</peak>'
                     '<peak rel="0.12">7 7 7 . 2 0</peak></libs>')
    assert "electron_density" not in cx.libs_peaks_block([(248.3, 100.0)], 9300)  # the per-element form is unchanged


def test_composition_as_target_and_as_cue():
    comp = {"Fe": 2.0, "O": 3.0}
    t = cx.stripped_record(HEM, {"lines", "elements"}, "composition", libs_peaks=[(248.3, "100")], libs_temperature=9300,
                           libs_electron_density="3.2e17", composition=comp)
    assert t.startswith(f'<mineral elements="Fe O" composition="{cx.BLANK}">')
    assert cx.stripped_answer(HEM, "composition", composition=comp) == "O 6 0 . 0 Fe 4 0 . 0"
    t2 = cx.stripped_record(HEM, {"bands", "composition"}, "name", composition=comp)
    assert t2.startswith(f'<mineral species="{cx.BLANK}" composition="O 6 0 . 0 Fe 4 0 . 0">') and "<libs" not in t2
    with pytest.raises(ValueError):
        cx.stripped_record(HEM, {"bands", "composition"}, "name")


def test_who_gets_abundance(monkeypatch):
    table = {"Hematite": {"basis": "ideal", "composition": {"Fe": 2.0, "O": 3.0}},
             "Augite": {"basis": "skip", "composition": None},
             "Wrongite": {"basis": "measured", "composition": {"Fe": 1.0, "O": 1.0, "Mg": 1.0}}}
    monkeypatch.setattr(cr, "_composition_table", lambda path=cr.COMPOSITION_TABLE: table)
    assert cr.abundance_composition(HEM) == {"Fe": 2.0, "O": 3.0}
    assert cr.abundance_composition(cx.XmlRecord("Augite", "(Ca,Mg,Fe)2Si2O6", "", [1], "", [], GROUPS)) is None
    assert cr.abundance_composition(cx.XmlRecord("Wrongite", "FeMgO", "", [1], "", [], GROUPS)) is None  # Mg has no lines shown
    listed = [dict(GROUPS[0]), {**GROUPS[1], "basis": "nist_listed"}]
    assert cr.abundance_composition(cx.XmlRecord("Hematite", "Fe2O3", "", [1], "", [], listed)) is None


@needs_data
def test_a_saha_draw_is_seeded_bounded_and_noisy():
    comp = {"Fe": 2.0, "O": 3.0}
    a = cr.saha_draw(HEM, comp, "t", "g:lines>elements", 0)
    assert a == cr.saha_draw(HEM, comp, "t", "g:lines>elements", 0)  # the same key is the same draw
    peaks, t, ne = a
    assert 8000 <= t <= 12000 and t % 100 == 0
    assert 1e16 <= float(ne) <= 1e18 and re_two_sig(ne)
    assert max(float(r) for _, r in peaks) == 100.0 and all(isinstance(r, str) for _, r in peaks)
    clean = {round(l["wavelength_nm_air"], 2): 100 * l["saha_intensity"] for l in S.saha_lines("Fe2O3", t, float(ne), comp)}
    top = max(clean.values())
    ratios = [float(r) / (100 * v / top) for (_, r), v in zip(sorted(peaks), [clean[k] for k in sorted(clean)])]
    assert any(abs(x - 1) > 0.02 for x in ratios)  # the noise moved at least one line off the clean ratio


def re_two_sig(s: str) -> bool:
    m, _, e = s.partition("e")
    return len(m.replace(".", "")) == 2 and e.lstrip("-").isdigit()


@needs_data
def test_rows_use_the_saha_form_only_for_abundance_species(monkeypatch):
    monkeypatch.setattr(cr, "_composition_table", lambda path=cr.COMPOSITION_TABLE: {"Hematite": {"basis": "ideal", "composition": {"Fe": 2.0, "O": 3.0}}})
    rows = cr.jittered_rows(HEM, ("lines", "elements"), "composition", 2, val=False, ns="t", digits=True, jitter_libs=True,
                            libs_full=True, libs_saha=True)
    assert len(rows) == 2 and all(r["libs_form"] == "saha" and r["completion"] == "O 6 0 . 0 Fe 4 0 . 0" for r in rows)
    assert all('electron_density_cm3="' in r["prompt"] for r in rows)
    other = cx.XmlRecord("Otherite", "Fe2O3", "", [1320, 410, 290, 225], "532", [248.33], GROUPS)
    assert cr.jittered_rows(other, ("lines", "elements"), "composition", 2, val=False, ns="t", digits=True, libs_full=True,
                            libs_saha=True) == []
    old = cr.jittered_rows(other, ("lines",), "elements", 1, val=False, ns="t", digits=True, jitter_libs=True, libs_full=True,
                           libs_saha=True)
    assert len(old) == 1 and "libs_form" not in old[0] and "electron_density" not in old[0]["prompt"]


def test_a_varied_composition_keeps_the_element_set_and_is_seeded():
    comp = {"Fe": 2.0, "O": 3.0}
    draws = [cr.composition_draw(HEM, comp, "t", "g:lines>composition", k) for k in range(200)]
    assert all(set(d) == {"Fe", "O"} for d in draws)
    assert draws[7] == cr.composition_draw(HEM, comp, "t", "g:lines>composition", 7)
    lo, hi = cr.COMPOSITION_CLIP
    assert all(lo * comp[e] - 1e-9 <= d[e] <= hi * comp[e] + 1e-9 for d in draws for e in d)
    kept = sum(d == comp for d in draws) / len(draws)
    assert 0.15 < kept < 0.35  # COMPOSITION_TRUE_SHARE = 0.25


@needs_data
def test_varied_rows_regenerate_the_lines_and_the_masked_pair_hides_the_elements(monkeypatch):
    monkeypatch.setattr(cr, "_composition_table", lambda path=cr.COMPOSITION_TABLE: {"Hematite": {"basis": "ideal", "composition": {"Fe": 2.0, "O": 3.0}}})
    rows = cr.jittered_rows(HEM, ("lines",), "composition", 12, val=False, ns="t", digits=True, jitter_libs=True,
                            libs_full=True, libs_saha=True, vary_composition=True)
    assert len({r["completion"] for r in rows}) > 3  # the answers vary...
    assert all("elements=" not in r["prompt"] for r in rows)  # ...and the element set is masked
    varied = [r for r in rows if r["composition_varied"]]
    assert varied and any(r["lines_shown"] != rows[0]["lines_shown"] for r in varied)
    fixed = cr.jittered_rows(HEM, ("lines", "elements"), "composition", 4, val=False, ns="t", digits=True, libs_full=True, libs_saha=True)
    assert {r["completion"] for r in fixed} == {"O 6 0 . 0 Fe 4 0 . 0"} and "composition_varied" not in fixed[0]
