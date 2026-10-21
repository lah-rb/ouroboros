"""§23e notation renderer: every kept spelling reads back to the record formula."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import formula_notations as fn  # noqa: E402
from formula_norm import normalize_formula  # noqa: E402

HEMATITE = {
    "mindat_ima": "Fe<sup>3+</sup><sub>2</sub>O<sub>3</sub>",
    "rruff": "Fe^3+^2O3",
    "webmineral": "Fe2O3",
    "webmineral_emp": "Fe3+ 2O3",
}
GYPSUM = {
    "mindat_ima": "CaS<sup>6+</sup>O<sub>4</sub>·2H<sub>2</sub>O",
    "webmineral": "CaSO4•2(H2O)",
    "webmineral_emp": "Ca(SO4 )•2(H2O)",
}


def test_hematite_families():
    v = fn.variants("Fe2O3", HEMATITE)
    assert v["unicode"] == "Fe₂O₃" and v["latex"] == "Fe_{2}O_{3}"
    assert v["unicode_valence"] == "Fe³⁺₂O₃" and v["caret"] == "Fe^3+^2O3"
    assert v["webmineral_emp"] == "Fe3+ 2O3" and "webmineral" not in v  # equal to the record: no row
    assert v["cif_sum"] == "Fe2 O3" and v["ocr_spaced"] == "Fe 2 O 3" and v["flattened"] == "Fe3+2O3"


def test_markup_families_read_back_and_hydrates_keep_their_coefficient():
    v = fn.variants("CaSO4·2H2O", GYPSUM)
    assert v["unicode"] == "CaSO₄·2H₂O" and v["unicode_valence"] == "CaS⁶⁺O₄·2H₂O"
    assert v["webmineral"] == "CaSO4•2(H2O)" and v["cif_sum"] == "Ca H4 O6 S"
    for fam in ("unicode", "latex", "unicode_valence", "caret"):
        assert normalize_formula(v[fam]) == "CaSO4·2H2O", (fam, v[fam])
    assert "flattened" not in v  # S6+O4 normalises clean: never a repair case


def test_no_source_still_typesets_and_never_invents_valence():
    v = fn.variants("CaCO3")
    assert set(v) == {"unicode", "latex", "cif_sum", "ocr_spaced"}
    assert v["cif_sum"] == "C Ca O3"  # Hill order: C first, then alphabetical (no H here)


def test_variable_sites_skip_the_composition_families():
    v = fn.variants("(Mg,Fe)2SiO4")
    assert "cif_sum" not in v and "ocr_spaced" not in v and v["unicode"] == "(Mg,Fe)₂SiO₄"


def test_a_source_string_that_disagrees_is_dropped():
    v = fn.variants("Fe2O3", {"webmineral": "Fe3O4", "rruff": "Fe^2+^Fe^3+^2O4"})
    assert "webmineral" not in v and "caret" not in v


def test_mix_split_holds_the_canned_species_and_half_the_rest():
    assert all(fn.in_mix(s) for s in fn.CANNED)
    names = [f"Species{i}" for i in range(2000)]
    share = sum(map(fn.in_mix, names)) / len(names)
    assert 0.45 < share < 0.55
