"""2026-10-21: spectra RRUFF publishes under two minerals are flagged; a ruled copy is dropped."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from facts import Fact, filter_duplicate_spectra  # noqa: E402


def _f(sp, sample, bands, rel=(100.0, 50.0)):
    return Fact(f"raman:RRUFF:{sample}", "raman_bands", sp, "", {"bands_cm1": list(bands), "rel": list(rel)},
                {"sample_id": sample, "laser_nm": "532"}, "RRUFF", canonical=False)


def test_ruled_copy_dropped_owner_and_genuine_samples_kept():
    facts = [_f("Diadochite", "R120021", (1054, 970)), _f("Gelosaite", "R120031", (1054, 970)),
             _f("Margarite", "R060839", (392, 311)), _f("Tundrite-(Ce)", "R060837", (392, 311)),
             _f("Tundrite-(Ce)", "R130563", (256, 296)), _f("Crocoite", "R160016", (364, 404)),
             _f("Paratacamite", "R160009", (364, 404))]
    kept, flagged = filter_duplicate_spectra(facts, {"Gelosaite": "Diadochite", "Tundrite-(Ce)": "Margarite"})
    ids = {f.fact_id for f in kept}
    assert "raman:RRUFF:R120031" not in ids and "raman:RRUFF:R060837" not in ids
    assert {"raman:RRUFF:R120021", "raman:RRUFF:R060839", "raman:RRUFF:R130563"} <= ids
    # an unruled cross-species pair is flagged and kept
    assert {"raman:RRUFF:R160016", "raman:RRUFF:R160009"} <= ids
    assert len(flagged) == 3 and sum(len(g["dropped"]) for g in flagged) == 2


def test_same_species_repeats_are_not_flagged():
    kept, flagged = filter_duplicate_spectra([_f("Quartz", "R040031", (464, 206)), _f("Quartz", "R050125", (464, 206))])
    assert len(kept) == 2 and flagged == []
