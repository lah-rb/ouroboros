"""The mixture probe: how two spectra and two compositions mix, and what the single-phase prompts show."""

from __future__ import annotations

import os

import pytest

import corpus_xml as cx
import libs_saha as S
import probe_mixtures as pm

needs_data = pytest.mark.skipif(not (os.path.isfile(S.IE_FILE) and os.path.isdir(S.LEVELS_DIR)), reason="nist_asd_full absent")

A = [(100, 50.0), (200, 100.0), (300, 20.0), (400, 10.0), (500, 5.0)]
B = [(201, 40.0), (600, 80.0), (700, 10.0), (800, 5.0)]


def test_a_pure_share_is_the_species_own_strongest_four():
    assert pm.mix_bands(A, B, 1.0) == ([200, 100, 300, 400], ["A", "A", "A", "A"])
    assert pm.mix_bands(A, B, 0.0) == ([600, 201, 700, 800], ["B", "B", "B", "B"])


def test_equal_shares_scale_each_spectrum_to_its_own_strongest_band_and_merge_close_bands():
    spec = pm.mix_spectrum(A, B, 0.5)
    # A's 200 (50) and B's 201 (0.5 * 100 * 40/80 = 25) are within MERGE_TOL: one band, summed, at A's position
    assert spec[0] == (200.0, 75.0, frozenset({"A", "B"}))
    assert spec[1] == (600.0, 50.0, frozenset({"B"}))
    bands, srcs = pm.mix_bands(A, B, 0.5)
    assert bands == [200, 600, 100, 300] and srcs == ["AB", "B", "A", "A"]


def test_a_component_never_merges_with_itself():
    close = [(100, 100.0), (101, 90.0), (300, 10.0), (400, 5.0)]
    assert pm.mix_bands(close, B, 1.0)[0] == [100, 101, 300, 400]


def test_mixed_composition_weights_atomic_percent_and_keeps_the_union():
    mix = pm.mix_composition({"Ca": 1, "C": 1, "O": 3}, {"Si": 1, "O": 2}, 0.5)
    assert mix == pytest.approx({"C": 10.0, "Ca": 10.0, "O": 63.35, "Si": 16.65})
    assert pm.mix_composition({"Fe": 2, "O": 3}, {"Si": 1, "O": 2}, 1.0) == {"Fe": 40.0, "O": 60.0}  # B's Si dropped at 0


def test_the_mixed_record_shows_the_union_and_no_name():
    rec = pm.mixed_record([200, 600, 100, 300], {"O": 1, "Ca": 1, "Si": 1})
    assert cx.record_elements(rec) == "Ca O Si"
    text = cx.stripped_record(rec, {"bands"}, "name", raman_resolution=1, digits=True)
    assert text.startswith(f'<mineral species="{cx.BLANK}">') and "<top>2 0 0</top><next>6 0 0</next>" in text


def test_random_pairs_are_seeded_distinct_and_follow_the_assemblages():
    pool = {n: None for n in ("Quartz", "Calcite", "X1", "X2", "X3", "X4", "X5")}
    pairs = pm.pairs_for(pool, 6)
    assert pairs[0] == ("Quartz", "Calcite", "assemblage") and sum(g == "random" for *_, g in pairs) == 6
    assert len({frozenset(p[:2]) for p in pairs}) == len(pairs)
    assert pairs == pm.pairs_for(pool, 6)


@needs_data
def test_the_mixture_plasma_shows_lines_of_every_element_present():
    comp = pm.mix_composition({"Ca": 1, "C": 1, "O": 3}, {"Si": 1, "O": 2}, 0.5)
    peaks = pm.saha_mix_peaks(comp)
    assert peaks and max(float(r) for _, r in peaks) == 100.0
    els = {l["element"] for l in S.saha_lines("CCaOSi", float(cx.LIBS_T), 1e17, comp)}
    assert els == {"C", "Ca", "O", "Si"}


def test_l1_counts_an_absent_element_as_zero():
    assert pm.l1({"Ca": 20.0, "O": 60.0}, {"O": 50.0, "Si": 10.0}) == pytest.approx(40.0)
