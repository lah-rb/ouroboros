"""Parsers for the ASD re-export (nist_asd_full.py), pinned on literal snippets of raw ASD responses.

The Lines CGI prints a fresh header at every medium change inside ONE response (vac / air / vac). The old
nist_asd/ files were mislabelled by reading only the first header; these tests pin per-segment handling.
"""

import pytest

import nist_asd_full as N

HDR_VAC = ("element\tsp_num\tobs_wl_vac(nm)\tunc_obs_wl\tritz_wl_vac(nm)\tunc_ritz_wl\tobs-ritz\twn(cm-1)\tintens\t"
           "Aki(s^-1)\tfik\tS(a.u.)\tlog_gf\tAcc\tEi(cm-1)\tEk(cm-1)\tconf_i\tterm_i\tJ_i\tconf_k\tterm_k\tJ_k\tg_i\t"
           "g_k\tType\ttp_ref\tline_ref\t")
HDR_AIR = HDR_VAC.replace("_vac(nm)", "_air(nm)")
ROW_VAC_LO = ('Na\t2\t"15.688"\t"0.005"\t"15.689"\t"0.005"\t"-0.001"\t"637430"\t""\t""\t""\t""\t""\t\t"0.00"\t'
              '"637400"\t"2s2.2p6"\t"1S"\t"0"\t"2s.2p6.8p"\t"1P*"\t"1"\t1\t3\t\t""\t"L4668"\t')
ROW_D2 = ('Na\t1\t"588.995095"\t"0.000003"\t"588.995094"\t"0.000003"\t"0.000001"\t"16973.36616"\t"80000"\t'
          '"6.16e+07"\t"6.41e-01"\t"2.49e+01"\t"0.108"\tAA\t"0.00000"\t"16973.36619"\t"2p6.3s"\t"2S"\t"1/2"\t'
          '"2p6.3p"\t"2P*"\t"3/2"\t2\t4\t\t"T6617,T6568,T6567"\t"L5918"\t')
ROW_IR = ('Na\t1\t""\t""\t"2023.108"\t"0.012"\t""\t"4942.89"\t""\t"7.43e+04"\t"4.56e-03"\t"6.07e-01"\t"-2.040"\tB\t'
          '"35040.38"\t"39983.27"\t"2p6.5p"\t"2P*"\t"1/2"\t"2p6.10s"\t"2S"\t"1/2"\t2\t2\t\t"c30"\t""\t')
RESPONSE = "\n".join([HDR_VAC, ROW_VAC_LO, HDR_AIR, ROW_D2, HDR_VAC, ROW_IR]) + "\n"

H_HDR = ("obs_wl_vac(nm)\tunc_obs_wl\tritz_wl_vac(nm)\tunc_ritz_wl\tobs-ritz\twn(cm-1)\tintens\tAki(s^-1)\tfik\t"
         "S(a.u.)\tlog_gf\tAcc\tEi(cm-1)\tEk(cm-1)\tconf_i\tterm_i\tJ_i\tconf_k\tterm_k\tJ_k\tg_i\tg_k\tType\t"
         "tp_ref\tline_ref\t")
H_ROW = ('""\t""\t"91.2323660"\t"0.0000008"\t""\t"109610.2232"\t""\t"1.2258e+02"\t"2.4474e-05"\t"1.4701e-04"\t'
         '"-4.31027"\tAAA\t"0.0000000000"\t"[109610.2232]"\t"1s"\t"2S"\t"1/2"\t"40"\t""\t""\t2\t3200\t\t"T8637"\t""\t')

LEVELS_FE = ('Configuration\tTerm\tJ\tg\tPrefix\tLevel (cm-1)\tSuffix\tUncertainty (cm-1)\tLande\tLeading percentages\t'
             'Reference\n'
             '"3d6.4s2"\t"a 5D"\t"4"\t9\t""\t"0.000"\t""\t"0.000"\t"1.50020"\t" 100                    "\t"L11631"\n'
             '"3d6.4s2"\t"a 5D"\t"3"\t7\t""\t"415.933"\t""\t"0.001"\t"1.50034"\t" 100                    "\t""\n')
LEVELS_U3 = ('Configuration\tTerm\tJ\tg\tPrefix\tLevel (cm-1)\tSuffix\tUncertainty (cm-1)\tReference\n'
             '"5f4"\t"5I"\t"4"\t9\t""\t"0"\t""\t"0"\t"L14620"\n'
             '"U IV (5f3.6p6 4I*<9/2>)"\t"Limit"\t"---"\t\t""\t"159700"\t""\t"2500"\t"L14620"\n')

IE_HDR = ("At. num\tSp. Name\tIon Charge\tEl. Name\tIsoel. Seq.\tGround Shells (a)\tGround Config.\tGround Level\t"
          "Ionized Level\tPrefix\tIonization Energy (b) (1/cm)\tSuffix\tUncertainty (c) (1/cm)\tReferences\t")
IE_CM = (IE_HDR + '\n"1"\t"H I"\t"0"\t"Hydrogen"\t"H"\t"1s"\t"1s"\t"2S<1/2>"\t""\t"("\t"109678.77174307"\t")"\t'
         '"0.00000010"\t"HDEL"\t\n"11"\t"Na I"\t"0"\t"Sodium"\t"Na"\t"[Ne].3s"\t"2p6.3s"\t"2S<1/2>"\t"2p6 1S<0>"\t""\t'
         '"41449.451"\t""\t"0.002"\t"L10921,L9648"\t\nNotes:\n(a) Designations used in the ground shell lists:\n')
IE_EV = IE_CM.replace("(1/cm)", "(eV)").replace("109678.77174307", "13.598434599702").replace(
    "0.00000010", "0.000000000012").replace("41449.451", "5.13907696").replace('"0.002"', '"0.00000025"')

NODATA_LINES = ('<!DOCTYPE html>\n<title>NIST ASD : Input Error</title>\n<h2>Error Message:</h2><hr>\n'
                '<FONT COLOR=red>No lines are available in ASD with the parameters selected</FONT>\n')
NODATA_LEVELS = ('<html><title>NIST ASD : Input Error</title>\n'
                 '<FONT COLOR=red>No data are available in ASD for parameters entered</FONT>\n')
NODATA_BARE = ('<h2>Error Message:</h2><hr>\n<FONT COLOR=red>No data are available in ASD for parameters '
               'entered</FONT>\n<hr><br>')
BADPARAM = '<title>NIST ASD : Input Error</title>\n<FONT COLOR=red>Unknown parameter</FONT>\n'


def test_each_segment_header_sets_the_medium_of_its_own_rows():
    rows, info = N.parse_lines(RESPONSE)
    assert info["segments"] == ["vac", "air", "vac"] and info["skipped"] == 0
    assert [r["medium_nist"] for r in rows] == ["vac", "air", "vac"]
    lo, d2, ir = rows
    assert lo["element"] == "Na" and lo["sp_num"] == "2" and lo["obs_wl_nist(nm)"] == "15.688"
    assert d2["obs_wl_nist(nm)"] == "588.995095" and d2["ritz_wl_nist(nm)"] == "588.995094"
    assert d2["Acc"] == "AA" and d2["g_i"] == "2" and d2["g_k"] == "4" and d2["Type"] == ""
    assert d2["conf_k"] == "2p6.3p" and d2["term_k"] == "2P*" and d2["J_k"] == "3/2"
    assert d2["tp_ref"] == "T6617,T6568,T6567" and d2["line_ref"] == "L5918"
    assert ir["obs_wl_nist(nm)"] == "" and ir["ritz_wl_nist(nm)"] == "2023.108" and ir["medium_nist"] == "vac"


def test_all_vacuum_columns_as_printed_in_vac_and_converted_in_air():
    lo, d2, ir = N.parse_lines(RESPONSE)[0]
    assert lo["obs_wl_allvac(nm)"] == "15.688" and ir["ritz_wl_allvac(nm)"] == "2023.108"
    # ASD's own show_av=3 output for the same line: 589.1583264 (obs) and 589.1583253 (ritz), 6 decimals here
    assert d2["obs_wl_allvac(nm)"] == "589.158326" and d2["ritz_wl_allvac(nm)"] == "589.158325"
    assert ir["obs_wl_allvac(nm)"] == ""


def test_peck_reeder_conversion():
    assert N.peck_reeder_air_to_vac(588.995095) == pytest.approx(589.1583264, abs=1e-6)
    assert N.peck_reeder_air_to_vac(589.592424) == pytest.approx(589.7558147, abs=2e-6)
    assert N.decimals("588.995095") == 6 and N.decimals("15") == 0
    assert N.peck_reeder_air_to_vac(200.0) == pytest.approx(200.0648, abs=2e-5)  # ASD help: 200.0648 vac = 200.0000 air


def test_ritz_flag_is_split_off_and_converted():
    assert N.split_wl("362.37724+") == ("362.37724", "+") and N.split_wl("34.444*") == ("34.444", "*")
    assert N.split_wl("") == ("", "") and N.split_wl("4786+") == ("4786", "+")
    with pytest.raises(ValueError):
        N.split_wl("[362.3]")
    row = ROW_D2.replace('"588.995094"', '"588.995094+"')
    r = N.parse_lines(HDR_AIR + "\n" + row + "\n")[0][0]
    assert r["ritz_wl_nist(nm)"] == "588.995094" and r["ritz_wl_flag"] == "+" and r["ritz_wl_allvac(nm)"] == "589.158325"
    assert N.fnum("362.37724+") == pytest.approx(362.37724) and N.fnum("") is None
    with pytest.raises(ValueError):  # an observed value with a flag would be new to us: refuse, do not guess
        N.parse_lines(HDR_AIR + "\n" + ROW_D2.replace('"588.995095"', '"588.995095*"') + "\n")


def test_single_spectrum_response_has_no_identity_columns():
    text = H_HDR + "\n" + H_ROW + "\n"
    rows, info = N.parse_lines(text, element="H", sp_num="1")
    assert len(rows) == 1 and rows[0]["element"] == "H" and rows[0]["sp_num"] == "1"
    assert rows[0]["obs_wl_nist(nm)"] == "" and rows[0]["ritz_wl_nist(nm)"] == "91.2323660"
    assert rows[0]["Ek(cm-1)"] == "[109610.2232]"  # ASD's bracket qualifier kept verbatim
    assert rows[0]["wn(cm-1)"] == "109610.2232"
    with pytest.raises(ValueError):
        N.parse_lines(text)  # no identity supplied


def test_ragged_or_headerless_rows_are_counted_not_guessed():
    rows, info = N.parse_lines(ROW_D2 + "\n" + HDR_AIR + "\n" + ROW_D2.rsplit("\t", 3)[0] + "\n" + ROW_D2 + "\n")
    assert len(rows) == 1 and info["skipped"] == 2


def test_header_with_mixed_media_is_refused():
    bad = HDR_VAC.replace("ritz_wl_vac", "ritz_wl_air")
    with pytest.raises(ValueError):
        N.parse_lines(bad + "\n" + ROW_D2 + "\n")


def test_levels_with_and_without_lande():
    fe = N.parse_levels(LEVELS_FE, "Fe", 1)
    assert [r["level(cm-1)"] for r in fe] == ["0.000", "415.933"]
    assert fe[1]["lande_g"] == "1.50034" and fe[1]["leading_pct"] == "100" and fe[1]["reference"] == ""
    assert fe[0]["configuration"] == "3d6.4s2" and fe[0]["term"] == "a 5D" and fe[0]["J"] == "4" and fe[0]["g"] == "9"
    assert fe[0]["element"] == "Fe" and fe[0]["sp_num"] == "1" and fe[0]["unc(cm-1)"] == "0.000"
    u = N.parse_levels(LEVELS_U3, "U", 3)
    assert u[1]["term"] == "Limit" and u[1]["g"] == "" and u[1]["lande_g"] == "" and u[1]["unc(cm-1)"] == "2500"
    assert list(u[0]) == N.LEVEL_FIELDS


def test_levels_unknown_column_is_an_error():
    with pytest.raises(ValueError):
        N.parse_levels("Configuration\tTerm\tSurprise\n\"a\"\t\"b\"\t\"c\"\n", "Fe", 1)


def test_ionization_energies_join_cm_and_ev():
    cm, ev = N.parse_ie(IE_CM), N.parse_ie(IE_EV)
    assert [r["sp_name"] for r in cm] == ["H I", "Na I"]  # footnotes after the table ignored
    assert cm[0]["ie_prefix"] == "(" and cm[0]["ie_suffix"] == ")"  # ASD's parentheses = theoretical value
    out, lonely = N.join_ie(cm, ev)
    na = out[1]
    assert lonely == 0 and na["element"] == "Na" and na["ie_cm-1"] == "41449.451" and na["ie_eV"] == "5.13907696"
    assert float(na["ie_eV"]) == pytest.approx(5.139, abs=1e-3) and na["references"] == "L10921,L9648"
    assert na["ground_level"] == "2S<1/2>" and na["ionized_level"] == "2p6 1S<0>"


def test_classify_separates_tables_nodata_and_errors():
    assert N.classify("lines", RESPONSE) == "ok" and N.classify("lines", H_HDR + "\n" + H_ROW) == "ok"
    assert N.classify("levels", LEVELS_FE) == "ok" and N.classify("ie", IE_CM) == "ok"
    assert N.classify("lines", NODATA_LINES) == "nodata" and N.classify("levels", NODATA_LEVELS) == "nodata"
    assert N.classify("levels", NODATA_BARE) == "nodata"  # some no-data pages have no <title>
    assert N.classify("lines", BADPARAM) == "bad"          # an input mistake must never look like "no data"
    assert N.classify("lines", "") == "bad" and N.classify("levels", RESPONSE) == "bad"


def test_query_parameters():
    p = dict(N.lines_params("Na I-III"))
    assert p["spectra"] == "Na I-III" and p["show_av"] == "2" and p["format"] == "3" and p["low_w"] == ""
    assert p["unit"] == "1" and p["show_wn"] == "1" and "include_Ritz_E1" not in p
    assert dict(N.lines_params("Na I-III", show_av=3))["show_av"] == "3"
    assert "output" not in dict(N.ie_params("H-Ds", 0))  # ie.pl rejects it
    assert dict(N.levels_params("Fe I"))["multiplet_ordered"] == "1"
    assert N.MIN_DELAY >= 1.5 and "ouroboros-research-refs" in N.UA


def test_element_table_is_Z_1_to_110():
    assert len(N.SYMBOLS) == 110 and N.ATOMIC_NUMBER["Fe"] == 26 and N.ATOMIC_NUMBER["Ds"] == 110


def test_write_tsv_has_one_header(tmp_path):
    rows, _ = N.parse_lines(RESPONSE)
    p = tmp_path / "x.tsv"
    N.write_tsv(p, N.LINE_FIELDS, rows)
    text = p.read_text().split("\n")
    assert text[0].split("\t") == N.LINE_FIELDS and sum(1 for ln in text if ln.startswith("element\t")) == 1
    assert len(text[1].split("\t")) == len(N.LINE_FIELDS) and "\"" not in p.read_text()
    assert [r["medium_nist"] for r in N.read_tsv(p)] == ["vac", "air", "vac"]
