"""libs_saha (§23g): partition functions, the Saha balance and cross-element intensities, against physics
that does not depend on our code (closed shells, hydrogen, the direction of every dependence)."""

from __future__ import annotations

import math
import os

import pytest

import libs_saha as S

DATA = os.path.isfile(S.IE_FILE) and os.path.isdir(S.LEVELS_DIR)
needs_data = pytest.mark.skipif(not DATA, reason="nist_asd_full is not on this machine")


def test_two_significant_figures_never_in_exponent_form():
    assert [S.sig2(x) for x in (100.0, 99.6, 58.4, 3.14, 0.236, 0.00712, 0.0)] == ["100", "100", "58", "3.1", "0.24", "0.0071", "0"]


def test_the_saha_constant_is_2_times_the_thermal_de_broglie_density():
    assert math.isclose(S.SAHA_CM3, 4.8294e15, rel_tol=1e-4)


@needs_data
def test_partition_functions_where_the_answer_is_known():
    assert math.isclose(S.partition_function("H", 1, 10000.0)[0], 2.0, rel_tol=0.01)  # n = 2 is 10.2 eV up
    assert S.partition_function("H", 2, 10000.0) == (1.0, "bare_nucleus")
    for el in ("Na", "Al"):  # closed-shell ions (Ne-like Na II, Mg-like Al II): first excitation > 7 eV
        assert math.isclose(S.partition_function(el, 2, 10000.0)[0], 1.0, rel_tol=0.06)
    assert S.partition_function("Fe", 1, 12000.0)[0] > S.partition_function("Fe", 1, 8000.0)[0] > 9.0  # > ground g


@needs_data
def test_the_ionisation_balance_moves_the_way_physics_says():
    for el in ("Na", "Ca", "Fe", "Si", "O"):
        f = S.stage_fractions(el, 10000.0, 1e17)
        assert math.isclose(sum(f.values()), 1.0, rel_tol=1e-12)
        assert S.stage_fractions(el, 12000.0, 1e17)[1] < S.stage_fractions(el, 8000.0, 1e17)[1]  # hotter: more ionised
        assert S.stage_fractions(el, 10000.0, 1e18)[1] > S.stage_fractions(el, 10000.0, 1e16)[1]  # denser: more neutral
    assert S.stage_fractions("Na", 10000.0, 1e17)[2] > 0.9  # IE 5.1 eV: mostly ionised in a LIBS plasma
    assert S.stage_fractions("O", 10000.0, 1e17)[1] > 0.99  # IE 13.6 eV: stays neutral


@needs_data
def test_the_line_selection_is_libs_layers_and_composition_scales_intensity():
    import libs_layer as LL

    want = [round(ln["wavelength_nm_air"], 2) for g in LL.predict_species_lines("Fe2O3", 10000.0) for ln in g["lines"]]
    assert [nm for nm, _ in S.saha_peaks("Fe2O3", 10000, 1e17, {"Fe": 2, "O": 3})] == want
    a = {l["wavelength_nm_air"]: l["saha_intensity"] for l in S.saha_lines("Fe2O3", 10000, 1e17, {"Fe": 2, "O": 3})}
    b = {l["wavelength_nm_air"]: l["saha_intensity"] for l in S.saha_lines("Fe2O3", 10000, 1e17, {"Fe": 2, "O": 6})}
    o_lines = [nm for nm, l in a.items() if nm > 700]
    fe_lines = [nm for nm in a if nm < 300]
    # doubling O's count: O's atomic fraction 3/5 -> 6/8, Fe's 2/5 -> 2/8
    assert all(math.isclose(b[nm] / a[nm], (6 / 8) / (3 / 5)) for nm in o_lines)
    assert all(math.isclose(b[nm] / a[nm], (2 / 8) / (2 / 5)) for nm in fe_lines)


@needs_data
def test_hematite_and_magnetite_differ_only_by_their_stoichiometry():
    h = S.saha_lines("Fe2O3", 10000, 1e17, {"Fe": 2, "O": 3})
    m = S.saha_lines("Fe3O4", 10000, 1e17, {"Fe": 3, "O": 4})
    o_to_fe = lambda ls: sum(l["saha_intensity"] for l in ls if l["element"] == "O") / sum(l["saha_intensity"] for l in ls if l["element"] == "Fe")
    assert math.isclose(o_to_fe(h) / o_to_fe(m), (3 / 2) / (4 / 3))  # 1.125: the whole signal is the O:Fe ratio


@needs_data
def test_refusals():
    with pytest.raises(ValueError):
        S.saha_lines("Fe2O3", 10000, 1e17, {"Fe": 2})  # O shown but not in the composition
    with pytest.raises(ValueError):
        S.atomic_fractions({})
