"""Pins the NIST Handbook (Sansonetti & Martin 2005) parser on literal text copied
from `pdftotext -layout jpcrd690.pdf`.  Each snippet is a quirk that bit the first
pass (which parsed 9,795 of 12,008 strong lines)."""

from __future__ import annotations

import nist_handbook as H

CA_FIRST = """\
Ca I Ground state: 1s 2 2s 2 2p 6 3s 2 3p 6 4s 2 1S0
Ionization energy: 49 305.95 cm⫺1 共6.113 16 eV兲

Ca II Ground state: 1s 2 2s 2 2p 6 3s 2 3p 6 4s 2S1/2
Ionization energy: 95 751.87 cm⫺1 共11.871 72 eV兲
                                                  Strong Lines of Calcium 共Ca兲

                   Intensity                 Wavelength 共Å兲                    Spectrum                      Ref
                                                 Vacuum
                    250                         1649.858                        Ca II                       ER56
                    250                         1840.061                        Ca II                       ER56
                                                   Air
                                                2197.787                        Ca II                       ER56
                    120                         2275.462                        Ca I                        R68
                    140 P                       2721.645                        Ca I                        R68
                   1000 P                       3933.6614                       Ca II                       L99
"""

CA_CONT = """\
                                            Strong Lines of Calcium 共Ca兲—Continued

                   Intensity                     Wavelength 共Å兲           Spectrum   Ref
                    500 P                           6102.722               Ca I      R68
                    400                             8912.07                Ca II     ER56
                   1000                            19309.20                Ca I      R68
"""


def lines(*pages):
    return H.parse_strong(list(pages))


def test_vacuum_air_subheading_switch():
    rows = lines(CA_FIRST)
    assert [r["medium"] for r in rows] == ["vac", "vac", "air", "air", "air", "air"]
    assert rows[0]["wl_A"] == "1649.858" and rows[2]["wl_A"] == "2197.787"
    # the first Air row has NO intensity printed
    assert rows[2]["intensity"] == "" and rows[2]["sp_num"] == 2


def test_persistent_flag_lifted_out_of_intensity():
    rows = lines(CA_FIRST)
    by_wl = {r["wl_A"]: r for r in rows}
    assert by_wl["2721.645"]["persistent"] == 1 and by_wl["2721.645"]["intensity"] == "140"
    assert by_wl["2275.462"]["persistent"] == 0
    assert by_wl["3933.6614"]["persistent"] == 1 and by_wl["3933.6614"]["intensity"] == "1000"
    assert by_wl["3933.6614"]["spectrum"] == "Ca II" and by_wl["3933.6614"]["ref"] == "L99"


def test_continued_table_keeps_element_and_medium():
    """The continuation page has no Vacuum/Air sub-heading: element and medium
    carry over from the first page of the table."""
    rows = lines(CA_FIRST, CA_CONT)
    cont = [r for r in rows if r["page"] == 2]
    assert [r["wl_A"] for r in cont] == ["6102.722", "8912.07", "19309.20"]
    assert {r["element"] for r in cont} == {"Ca"} and {r["medium"] for r in cont} == {"air"}
    assert cont[0]["persistent"] == 1 and cont[2]["sp_num"] == 1


def test_letter_codes_and_star_kept():
    page = """\
                                                  Strong Lines of Actinium 共Ac兲
                    Intensity                     Wavelength 共Å兲          Spectrum    Ref
                                                         Air
                       700 P,s                          3565.59                             Ac II                  MFT57
                       300* P,l                         4384.53                             Ac I                   MFT57
                       100 h                            2847.16                             Ac II                  MFT57
"""
    a, b, c = lines(page)
    assert (a["intensity"], a["persistent"]) == ("700 s", 1)
    assert (b["intensity"], b["persistent"]) == ("300* l", 1)
    assert (c["intensity"], c["persistent"]) == ("100 h", 0)


def test_element_symbol_p_is_not_confused_with_persistent_flag():
    page = """\
                                                  Strong Lines of Phosphorus 共P兲
                    Intensity                     Wavelength 共Å兲          Spectrum    Ref
                                                         Air
                       100 P                       2553.28                   P I                 AB1
"""
    (r,) = lines(page)
    assert (r["element"], r["wl_A"], r["persistent"], r["sp_num"]) == ("P", "2553.28", 1, 1)


def test_merged_spectrum_tokens():
    """The text layer prints 'H I' as 'HI'; iodine's neutral 'I I' as 'II'; Es has bare symbols."""
    h = """\
                                                  Strong Lines of Hydrogen 共H兲
                                                         Air
                       500 P                       6562.7                       HI                      MK00a
"""
    i = """\
                                                  Strong Lines of Iodine 共I兲
                                                        Vacuum
                       500 P                         1139.80                         I II                      MC60
                        40                              1361.11                         II                        KC59
"""
    e = """\
                                                  Strong Lines of Einsteinium 共Es兲
                                                         Air
                      1000                              3413.17                           Es                          WLGC74
"""
    (hr,) = lines(h)
    assert (hr["element"], hr["sp_num"], hr["spectrum"]) == ("H", 1, "H I")
    a, b = lines(i)
    assert (a["sp_num"], b["sp_num"]) == (2, 1) and b["spectrum"] == "I I"
    (er,) = lines(e)
    assert er["sp_num"] is None


def test_angstrom_to_nm_is_a_decimal_shift():
    assert H.a_to_nm("3933.6614") == "393.36614"
    assert H.a_to_nm("1649.858") == "164.9858"
    assert H.a_to_nm("8532.") == "853.2"


def test_air_to_vacuum_sodium_d():
    # Na D1 air 589.592 nm -> vacuum 589.756 nm (Edlen)
    assert abs(H.air_to_vac_nm(589.592424) - 589.7558) < 2e-4


def test_ion_header_and_ionization_energy():
    ions = H.parse_ions([CA_FIRST])
    assert [(i["element"], i["sp_num"]) for i in ions] == [("Ca", 1), ("Ca", 2)]
    assert ions[0]["ground_config"] == "1s2 2s2 2p6 3s2 3p6 4s2"
    assert ions[0]["ground_term"] == "1S0"
    assert (ions[0]["ionization_cm1"], ions[0]["ionization_ev"]) == ("49305.95", "6.11316")
    # one-electron remainder: the exponent '2' belongs to the term 2S1/2, not the config
    assert ions[1]["ground_config"] == "1s2 2s2 2p6 3s2 3p6 4s"
    assert ions[1]["ground_term"] == "2S1/2"


def test_ground_state_superscript_glue():
    cfg, term = H.split_ground("1s 2 2s 2 2p 6 3s 2 3p 6 3d 104s 2 4p 6 4d 104 f 145s 2 5 p 6 5d 106s 2 6 p 6 6d7s 2 2D3/2")
    assert cfg.endswith("6p6 6d 7s2") and "3d10 4s2" in cfg and "4f14 5s2" in cfg
    assert term == "2D3/2"
    assert H.split_ground("1s 2 2s 2 2p 6 3s 2 3p 2P1/2") == ("1s2 2s2 2p6 3s2 3p", "2P1/2")


def test_ionization_not_available_and_bracketed():
    assert H.parse_ionization("Ionization energy: not available") == ("", "", "not available")
    assert H.parse_ionization("Ionization energy: 关 97 000兴 cm⫺1 共12.0 eV兲") == ("97000", "12.0", "bracketed")
