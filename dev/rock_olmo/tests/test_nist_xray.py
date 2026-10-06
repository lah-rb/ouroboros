"""Pins the NIST X-ray transition energies parser on literal raw snippets."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import nist_xray as nx

TRANS = {"KL2": "Kalpha2", "KL3": "Kalpha1", "KM3": "Kbeta1", "L3M5": "Lalpha1"}
Z = {"Cu": 29, "U": 92, "Ne": 10}

CU = (
    "Element: Copper\nTransitions: All\nSorted by Transition\n\n"
    "Ele.\tA\tTrans.\tTheory (eV)\tUnc. (eV)\tDirect (eV)\tUnc. (eV)\tCombined (eV)\tUnc. (eV)\tVapor (eV)\tUnc. (eV)\tBlend\tRef.\n"
    "Cu\t\tKL1\t7884.83\t0.68\t\t\t\t\t\t\t\t\n"
    "Cu\t\tKL3\t8048.11\t0.45\t8047.8227\t0.0026\t\t\t\t\t\t7d\n"
    "Cu\t\tKM3\t8906.9\t1.2\t8905.413\t0.038\t\t\t\t\tKM2,3\t7d\n"
    "Cu\t\tK edge\t8987.96\t0.15\t8980.476\t0.020\t8980.5\t1.0\t8987.89\t0.50\t\t13d 17v\n"
)
NE = (  # older layout: no Combined/Vapor columns
    "Ele.\tA\tTrans.\tTheory (eV)\tUnc. (eV)\tDirect (eV)\tUnc. (eV)\tBlend\tRef.\n"
    "Ne\t\tKL2\t849.09\t0.54\t848.61\t0.26\tKL2,3\t1d\n"
)
U = (
    "Ele.\tA\tTrans.\tTheory (eV)\tUnc. (eV)\tDirect (eV)\tUnc. (eV)\tCombined (eV)\tUnc. (eV)\tVapor (eV)\tUnc. (eV)\tBlend\tRef.\n"
    "U\t233\tKL1\t93843.7\t3.4\t\t\t\t\t\t\t\t\n"
    "U\t238\tKL1\t93842.0\t3.4\t\t\t\t\t\t\t\t\n"
)


def rows(text):
    return nx.parse_tab(text, TRANS, Z)


def test_cu_line_and_blend():
    r = rows(CU)
    assert [x["transition_iupac"] for x in r] == ["K-L1", "K-L3", "K-M3", "K edge"]
    kl3 = r[1]
    assert kl3["transition_siegbahn"] == "Kα1" and kl3["Z"] == 29
    assert kl3["energy_direct_ev"] == "8047.8227" and kl3["unc_direct_ev"] == "0.0026"
    assert kl3["energy_theory_ev"] == "8048.11" and kl3["recommended_source"] == "direct"
    assert abs(float(kl3["wavelength_nm"]) - 1239.841984 / 8047.8227) < 1e-6
    assert r[2]["blend"] == "KM2,3" and r[2]["ref"] == "7d"
    assert r[0]["recommended_source"] == "theory" and r[0]["energy_direct_ev"] == ""


def test_edge_uses_combined():
    e = rows(CU)[3]
    assert e["type"] == "absorption_edge" and e["energy_combined_ev"] == "8980.5"
    assert e["energy_vapor_ev"] == "8987.89" and e["recommended_source"] == "combined"


def test_short_layout():
    r = rows(NE)[0]
    assert r["energy_direct_ev"] == "848.61" and r["blend"] == "KL2,3" and r["energy_combined_ev"] == ""


def test_isotope_rows_distinct():
    r = rows(U)
    assert [x["mass_number"] for x in r] == ["233", "238"]
    assert len({(x["element"], x["mass_number"], x["transition_iupac"]) for x in r}) == 2


def test_iupac_and_names():
    assert nx.iupac("L1M2") == "L1-M2" and nx.iupac("L3 edge") == "L3 edge"
    assert nx.siegbahn_name("Kbeta5 II") == "Kβ5 II" and nx.siegbahn_name("Leta") == "Lη"


def test_form_options():
    html = ('<select name="element"><option value="All">All Elements\n<option value="Cu">29 Copper (Cu)\n</select>'
            '<select name="trans" size="10" multiple>\n<option value="All">All Transitions\n'
            '<option value="KL3">KL3 (Kalpha1)\n<option value="Kedge">K edge\n</select>')
    els, tr = nx.form_options(html)
    assert els == [("Cu", 29, "Copper")] and tr == {"KL3": "Kalpha1"}
