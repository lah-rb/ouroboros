"""Every convention the 2026-09-10 census found, pinned to the textbook target."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import formula_norm as fn  # noqa: E402
from formula_norm import normalize_formula, normalize_text_formulas  # noqa: E402

MAGNETITE = [
    "Fe3O4",
    "Fe^2+^Fe^3+^2O4",  # RRUFF
    "Fe<sup>2+</sup>Fe<sup>3+</sup><sub>2</sub>O<sub>4</sub>",  # mindat
    "Fe3 O4",  # ROD / CIF
    "Fe₃O₄",  # unicode
    "Fe_{3}O_{4}",  # paper markdown LaTeX
    "Fe$_{3}$O$_{4}$",
    "Fe_3O_4",
    "Fe 3 O 4",  # OCR
]


def test_magnetite_all_conventions_converge():
    # the mixed-valence spellings are a separate fact; every ONE-formula spelling must agree
    for s in MAGNETITE:
        assert normalize_formula(s) in ("Fe3O4", "FeFe2O4"), (s, normalize_formula(s))
    assert normalize_formula("Fe++Fe+++2O4") == "FeFe2O4"  # webmineral: charges dropped, structure kept


def test_calcite_grouping_and_cif_order():
    assert normalize_formula("Ca(CO3)") == "CaCO3"
    assert normalize_formula("CaCO<sub>3</sub>") == "CaCO3"
    assert normalize_formula("C Ca O3") == "CaCO3"
    assert normalize_formula("CaCO_{3}") == "CaCO3"


def test_quartz_and_cif_sums():
    assert normalize_formula("O2 Si") == "SiO2"
    assert normalize_formula("SiO₂") == "SiO2"
    assert normalize_formula("F4 Li Y") == "LiYF4"
    assert normalize_formula("C31 H32 N4 Ni") == "NiC31H32N4"  # abelsonite, RRUFF's order


def test_hydration_one_dot_no_spaces():
    for s in ("CaSO4·2H2O", "CaSO4•2H2O", "CaSO4.2H2O", "CaSO4 · 2H2O", "Ca(SO4)·2H2O", "CaSO4·2(H2O)"):
        assert normalize_formula(s) == "CaSO4·2H2O", (s, normalize_formula(s))
    assert normalize_formula("K(UO2)(AsO4)•4(H2O)") == "K(UO2)(AsO4)·4H2O"
    assert normalize_formula("Al2O3•(SiO2)1.3-2•((H2O))2.5-3") == "Al2O3·(SiO2)1.3-2·(H2O)2.5-3"


def test_vacancy_charges_ranges_dropped_or_kept_as_ascii():
    assert normalize_formula("[box]Ca2(Mg4.5-2.5Fe^2+^0.5-2.5)Si8O22(OH)2") == "Ca2(Mg4.5-2.5Fe0.5-2.5)Si8O22(OH)2"
    assert normalize_formula("&#9723;Ca<sub>2</sub>(Mg<sub>4.5-2.5</sub>Fe<sup>2+</sup><sub>0.5-2.5</sub>)Si<sub>8</sub>O<sub>22</sub>(OH)<sub>2</sub>") == "Ca2(Mg4.5-2.5Fe0.5-2.5)Si8O22(OH)2"
    assert normalize_formula("Ca2(Mg,Fe++)5Si8O22(OH)2") == "Ca2(Mg,Fe)5Si8O22(OH)2"
    assert normalize_formula("Ni++C31H32N4") == "NiC31H32N4"
    assert normalize_formula("Ag1-xSbx(x=0.009-0.16)") == "Ag1-xSbx(x=0.009-0.16)"
    assert normalize_formula("(ZnO)ₓ(TiO₂)₁₋ₓ") == "(ZnO)x(TiO2)1-x"


def test_groups_with_multipliers_stay():
    assert normalize_formula("Ca5(PO4)3(OH)") == "Ca5(PO4)3(OH)"
    assert normalize_formula("Ca<sub>5</sub>(PO<sub>4</sub>)<sub>3</sub>(OH)") == "Ca5(PO4)3(OH)"
    assert normalize_formula("NaPb2(CO3)2(OH)") == "NaPb2(CO3)2(OH)"
    assert normalize_formula("(Mg,Fe)2SiO4") == "(Mg,Fe)2SiO4"


def test_greek_prefix_and_dashes():
    assert normalize_formula("α–Fe2 O3") == "α-Fe2O3"


def test_prose_pass_rewrites_formulas_and_leaves_math():
    t = "Magnetite (Fe_{3}O_{4}) and hematite (α-Fe₂O₃) nanoparticles; SiO$_{2}$ substrate, TiO_2} films."
    out = normalize_text_formulas(t)
    assert "Fe3O4" in out and "α-Fe2O3" in out and "SiO2" in out and "TiO2" in out, out
    assert "_{" not in out and "₂" not in out
    math = "the energy $E = mc^2$ and index x_{i} with T_{c} = 4 K"
    assert normalize_text_formulas(math) == math
    ions = "Fe<sup>3+</sup> and Fe³⁺ and Fe^{3+} substitute for Al<sup>3+</sup>"
    out2 = normalize_text_formulas(ions)
    assert out2.count("Fe3+") == 3 and "Al3+" in out2, out2
    assert normalize_text_formulas("the Fe 3 O 4 phase") == "the Fe3O4 phase"


def test_dumbbell_anions_unwrap_after_a_cation():
    # PROCEDURE §23d: IMA brackets the persulfide, marcasite's IMA does not; textbooks write both FeS2
    assert normalize_formula("Fe<sup>2+</sup>(S<sub>2</sub>)<sup>2-</sup>") == "FeS2"  # pyrite
    assert normalize_formula("FeS<sub>2</sub>") == "FeS2"  # marcasite
    assert normalize_formula("Fe<sup>3+</sup>(AsS)<sup>3-</sup>") == "FeAsS"  # arsenopyrite
    assert normalize_formula("Fe(As2)") == "FeAs2"
    assert normalize_formula("Co(SbS)") == "CoSbS"
    assert normalize_formula("Cu(Se2)") == "CuSe2"
    assert normalize_formula("Ca(C2)O4·H2O") == "CaC2O4·H2O"  # whewellite
    # not after a cation, multiplied, or one of several groups: the brackets stay
    assert normalize_formula("HgSb4S6(S2)") == "HgSb4S6(S2)"
    assert normalize_formula("V(S2)2") == "V(S2)2"
    assert normalize_formula("CoFe(AsS)2") == "CoFe(AsS)2"
    assert normalize_formula("(Ni,Co,Cu)(Se2)") == "(Ni,Co,Cu)(Se2)"
    assert normalize_formula("Ca2(SiO4)") == "Ca2SiO4"  # the oxyanion rule is unchanged


def test_ima_formulas_normalise_from_the_html(tmp_path, monkeypatch):
    # stripping the tags first left 'Fe3+2O3': a charge no parser can split from its subscript
    import json as _json

    import assemble

    d = tmp_path / "mindat"
    d.mkdir()
    rows = [
        {"name": "Hematite", "ima_formula": "Fe<sup>3+</sup><sub>2</sub>O<sub>3</sub>"},
        {"name": "Almandine", "ima_formula": "Fe<sup>2+</sup><sub>3</sub>Al<sub>2</sub>(SiO<sub>4</sub>)<sub>3</sub>"},
        {"name": "Pyrite", "ima_formula": "Fe<sup>2+</sup>(S<sub>2</sub>)<sup>2-</sup>"},
        {"name": "Bavenite", "ima_formula": "Ca<sub>4</sub>Be<sub>2+x</sub>Al<sub>2-x</sub>Si<sub>9</sub>O<sub>26-x</sub>(OH)<sub>2+x</sub>"},
    ]
    (d / "minerals_ima.jsonl").write_text("\n".join(_json.dumps(r) for r in rows) + "\n")
    monkeypatch.setattr(assemble, "REF_ROOT", str(tmp_path))
    assert assemble.load_ima()["Hematite"] == "Fe3+2O3"  # the legacy key, kept for the holdout
    f = assemble.ima_formulas()
    assert f["Hematite"] == "Fe2O3"
    assert f["Almandine"] == "Fe3Al2(SiO4)3"
    assert f["Pyrite"] == "FeS2"
    assert f["Bavenite"] == "Ca4Be2+xAl2-xSi9O26-x(OH)2+x"


def test_prose_drops_oxidation_states_inside_formulas_and_keeps_ion_charges():
    t = "andradite Ca₃Fe³⁺₂(SiO₄)₃; hematite Fe<sup>3+</sup><sub>2</sub>O<sub>3</sub>; Fe^{3+}_{2}O_{3}"
    out = normalize_text_formulas(t)
    assert "Ca3Fe2(SiO4)3" in out and out.count("Fe2O3") == 2, out
    ions = normalize_text_formulas("Fe³⁺ and SO₄²⁻; the Fe<sup>3+</sup>/Fe<sup>2+</sup> ratio; Mg<sub>2-3</sub>")
    assert "Fe3+ and SO42-" in ions and "Fe3+/Fe2+" in ions and "Mg2-3" in ions, ions


def test_prose_repairs_flattened_ima_strings_and_hydrate_points(monkeypatch):
    import formula_norm as fn

    monkeypatch.setattr(fn, "_FLAT", {"Fe3+2O3": "Fe2O3", "Cu2+2Pb2+2Fe3+2Si5O17·6H2O": "Cu2Pb2Fe2Si5O17·6H2O",
                                      "(NH4,K)9Fe2+4(SO4)5Cl8": "(NH4,K)9Fe4(SO4)5Cl8"})
    out = normalize_text_formulas(
        "Hematite (Fe3+2O3). Formula of Creaseyite — Cu2+2Pb2+2Fe3+2Si5O17.6H2O. X is (NH4,K)9Fe2+4(SO4)5Cl8."
    )
    assert "(Fe2O3)." in out and "Cu2Pb2Fe2Si5O17·6H2O." in out and "(NH4,K)9Fe4(SO4)5Cl8." in out, out
    assert normalize_text_formulas("gypsum CaSO4.2H2O and 0.5H2O") == "gypsum CaSO4·2H2O and 0.5H2O"
    # never a guess: an unknown ASCII string with a glued sign stays as written
    assert normalize_text_formulas("Sb3+2S2-6 and Mg4.5-2.5") == "Sb3+2S2-6 and Mg4.5-2.5"


def test_prose_unwraps_a_one_cation_dumbbell():
    assert normalize_text_formulas("pyrite, Fe(S2), and Co(AsS)") == "pyrite, FeS2, and CoAsS"
    assert normalize_text_formulas("HgSb4S6(S2) and V(S2)2") == "HgSb4S6(S2) and V(S2)2"


def test_style_tags_inside_a_subscript_are_stripped_before_the_subscript_pass():
    # mindat's italic variable: Gianellaite, the one record the fact rows excluded for HTML (§30)
    assert fn.strip_style_tags("[(NHg2)2](SO4)(H2O)<sub><i>x</i></sub>") == "[(NHg2)2](SO4)(H2O)<sub>x</sub>"
    assert fn.normalize_formula("[(NHg2)2](SO4)(H2O)<sub><i>x</i></sub>") == "[(NHg2)2](SO4)(H2O)x"
    assert fn.normalize_formula("Fe<sup>3+</sup><sub>2</sub>O<sub>3</sub>") == "Fe2O3"  # unchanged by the style pass
