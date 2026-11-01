"""§28b: the sampler's fixed share and floor scale (corpus_xml2.mixture_sample), and that the §28 draws are unchanged."""

from __future__ import annotations

import corpus_xml as cx
import corpus_xml2 as x2
import corpus_xml_variation as cv
import probe_libs as pl
import pytest


def groups(*elements):
    return [{"element": e, "stage": 1, "lines": []} for e in elements]


@pytest.fixture(scope="module")
def pair():
    import os

    if not os.path.exists(pl.RECORDS):
        pytest.skip("records not on this machine")
    trained, _, _ = pl.load(pl.RECORDS)
    canon, _, pool = cv.load_spectra()
    by = {r.species: r for r in trained}
    q, c = by["Quartz"], by["Calcite"]
    return [q, c], [canon["Quartz"], canon["Calcite"]], pool


def test_major_share_fixes_the_first_records_share(pair):
    recs, peaks, pool = pair
    for share in (0.9, 0.25):
        s = x2.mixture_sample(recs, peaks, "common", 0, 0, inst_floor=True, major_share=share)
        assert s is not None
        own = {p: sh for (p, _), sh in zip(s.phases, s.meta["shares"])}
        assert own["Quartz"] == pytest.approx(share, abs=1e-3) and own["Calcite"] == pytest.approx(1 - share, abs=1e-3)
        assert s.meta["major_share"] == share and s.meta["floor_scale"] == 1.0
    s25 = x2.mixture_sample(recs, peaks, "common", 0, 0, inst_floor=True, major_share=0.25)
    assert s25.phases[0][0] == "Calcite"  # at 25 % Quartz is the minor and is written second


def test_floor_scale_changes_how_many_bands_are_shown(pair):
    recs, peaks, pool = pair
    for i in range(12):  # the first draw key under which all three scales keep both phases
        ss = {sc: x2.mixture_sample(recs, peaks, "common", i, 0, inst_floor=True, major_share=0.5, floor_scale=sc) for sc in (0.5, 1.0, 2.0)}
        if all(ss.values()):
            break
    else:
        pytest.fail("no draw kept both phases at every scale")
    shown = {sc: len(s.bands) for sc, s in ss.items()}
    assert shown[0.5] >= shown[1.0] >= shown[2.0] and shown[0.5] > shown[2.0]


def test_the_defaults_reproduce_the_section_28_draw(pair):
    recs, peaks, pool = pair
    a = x2.mixture_sample(recs, peaks, 3, 0, inst_floor=True)
    b = x2.mixture_sample(recs, peaks, 3, 0, inst_floor=True, major_share=None, floor_scale=1.0)
    assert a.bands == b.bands and a.meta == b.meta and "major_share" not in a.meta
