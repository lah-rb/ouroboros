"""Tests for nbs_mono145 on literal snippets of real tesseract output (NBS Monograph 145)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import nbs_mono145 as m  # noqa: E402


# ---- row parsing (strings copied from ocr/p1 and ocr/p2) -------------------
def test_part1_row_with_char_and_levels():
    p = m.parse_part1_row("75 h 3505.30 II 1669 — 30189")
    assert (p["int"], p["ch"], p["wl"], p["spec_raw"], p["lo"], p["hi"]) == ("75", "h", "3505.30", "II", "1669", "30189")


def test_part1_row_ocr_junk_between_int_and_wavelength():
    p = m.parse_part1_row("1400 ] 3891.78 Il 20262 - 45949")
    assert p["int"] == "1400" and p["wl"] == "3891.78" and p["lo"] == "20262"
    assert m.norm_spectrum(p["spec_raw"]) == "II"


def test_part1_second_component_has_no_intensity():
    p = m.parse_part1_row("2269.22 I 112 -— 44166")
    assert p["int"] is None and p["wl"] == "2269.22" and (p["lo"], p["hi"]) == ("112", "44166")


def test_part1_levels_only_row_is_second_pair():
    assert m.parse_part1_row("112 — 38929") == {"levels_only": (112, 38929)}


def test_part1_unclassified_line_has_no_levels():
    p = m.parse_part1_row("85 3543.85 II")
    assert p["lo"] is None and p["rest_ok"]


def test_part1_garbage_row_is_none():
    assert m.parse_part1_row("aio ae oa I OSES == BUS") is None


def test_part1_five_digit_intensity_with_cw():
    p = m.parse_part1_row("30000 cw 3971.96 II 1669 — 26838")
    assert p["int"] == "30000" and p["ch"] == "cw"
    assert m.norm_chars(p["ch"]) == ("cw", True)
    assert m.norm_chars("x")[1] is False


def test_part2_rows():
    p = m.parse_part2_row("280 3396.58 Eu II")
    assert (p["int"], p["wl"], p["el"], p["spec_raw"]) == ("280", "3396.58", "Eu", "II")
    p = m.parse_part2_row("550 c 3397.21 Bi I")
    assert p["ch"] == "c" and p["el"] == "Bi"
    p = m.parse_part2_row("3397.32 Gd I")  # second component of a 'd' double
    assert p["int"] is None and p["el"] == "Gd"
    p = m.parse_part2_row("5600 3396.82 Rh")      # no spectrum printed: kept, spec_raw None
    assert p["spec_raw"] is None and p["el"] == "Rh" and p["int"] == "5600"
    assert m.parse_part2_row("5600 3396.82 Qq") is None


def test_spectrum_and_element_normalisation():
    assert [m.norm_spectrum(t) for t in ("I", "II", "III", "Il", "I]", "1]", "ll", "H", "XX", None)] == \
        ["I", "II", "III", "II", "II", "II", "II", "II", None, None]
    assert m.element_from_name("Tridium") == ("Iridium", "Ir")
    assert m.element_from_name("Tron") == ("Iron", "Fe")
    assert m.element_symbol("U'") == "U" and m.element_symbol("Eu") == "Eu" and m.element_symbol("Qq") is None


# ---- physics ---------------------------------------------------------------
def test_air_to_vacuum_edlen():
    assert abs(m.air_to_vac(5889.95) - 5891.58) < 0.01   # Na D2: air 5889.95 -> vac 5891.58
    assert abs(m.air_to_vac(3933.66) - 3934.77) < 0.01   # Ca II K


def test_level_consistency_ca_ii_k():
    # Ca II K: 4s 2S1/2 (0) -> 4p 2P3/2 (25414.4 cm-1); printed 0 - 25414
    assert abs(m.level_residual(3933.66, 0, 25414)) < 0.6
    assert m.level_ok(3933.66, 0, 25414)
    assert not m.level_ok(3933.66, 0, 25420)


def test_lnds_isolates_one_misread():
    v = [3000.1, 3001.2, 1002.3, 3003.4, 3004.5]  # '3' -> '1' misread
    assert m.lnds_members(v) == {0, 1, 3, 4}
    assert m.lnds_members([]) == set()


# ---- end-to-end on a synthetic OCR tree -------------------------------------
def _tsv(words):
    hdr = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
    out = [hdr]
    for (line, left, top, text) in words:
        out.append(f"5\t1\t1\t1\t{line}\t1\t{left}\t{top}\t90\t30\t90.0\t{text}\n")
    return "".join(out)


def _row(line, top, left_cells):
    return [(line, x, top, t) for x, t in left_cells]


def test_build_all_validates_matching_row_and_flags_bad_ones(tmp_path):
    root = tmp_path
    (root / "ocr" / "p1").mkdir(parents=True)
    (root / "ocr" / "p2").mkdir(parents=True)
    (root / "source").mkdir()
    title = [(1, 200, 100, "Calcium"), (2, 200, 200, "Ca,"), (2, 400, 200, "Z"), (2, 480, 200, "="),
             (3, 200, 300, "Normal"), (3, 400, 300, "state"), (4, 200, 400, "Calcium—all"),
             (4, 600, 400, "observed"), (4, 900, 400, "lines"), (9, 2400, 3000, "x")]
    (root / "ocr" / "p1" / "0001.tsv").write_text(_tsv(title))
    page = [(1, 300, 100, "Calcium—all"), (1, 700, 100, "observed"), (1, 1000, 100, "lines"),
            (9, 2400, 3000, "x")]
    page += _row(2, 300, [(200, "9000"), (450, "3933.66"), (700, "II"), (900, "0"), (1000, "—"), (1100, "25414")])
    page += _row(3, 360, [(200, "300"), (450, "3968.47"), (700, "II"), (900, "0"), (1000, "—"), (1100, "25192")])
    page += _row(4, 420, [(200, "50"), (450, "3009.99"), (700, "I")])        # out of order -> c fail
    page += _row(5, 480, [(200, "20"), (450, "4226.73"), (700, "I"), (900, "0"), (1000, "—"), (1100, "23652")])
    page += _row(6, 540, [(200, "7"), (450, "4302.53"), (700, "I")])          # absent from Part II -> a fail
    (root / "ocr" / "p1" / "0002.tsv").write_text(_tsv(page))
    (root / "ocr" / "p2" / "0001.tsv").write_text(_tsv([(1, 300, 100, "Table"), (1, 450, 100, "2."),
                                                         (9, 2400, 3000, "x")]))
    p2 = [(9, 2400, 3000, "x")]
    p2 += _row(2, 400, [(100, "9000"), (300, "3933.66"), (500, "Ca"), (650, "II")])
    p2 += _row(3, 460, [(100, "300"), (300, "3968.47"), (500, "Ca"), (650, "II")])
    p2 += _row(4, 520, [(100, "20"), (300, "4226.73"), (500, "Ca"), (650, "I")])
    (root / "ocr" / "p2" / "0002.tsv").write_text(_tsv(p2))

    recs, unparsed, _fur, p2_rows, _p2u, p2_ok, _nrep, _st, _pad, _padrev = m.build_all(str(root))
    by = {r["wavelength_A_air_printed"]: r for r in recs}
    assert len(recs) == 5 and p2_ok == 3
    k = by["3933.66"]
    assert k["symbol"] == "Ca" and k["ion_stage"] == "II" and k["validated"] == "yes"
    assert k["check_a_part2_join"] == "pass" and k["check_b_levels"] == "pass"
    assert by["4226.73"]["validated"] == "yes"
    assert by["3009.99"]["check_c_parse"] == "fail" and "wl_out_of_order" in by["3009.99"]["reasons"]
    assert by["4302.53"]["check_a_part2_join"] == "fail" and by["4302.53"]["check_b_levels"] == "NA"
    assert by["4302.53"]["validated"] == "no"


def test_digit_slips_are_undone_before_parsing():
    assert m.clean_row_text("80 4799.9] I 19648 — 40476") == "80 4799.91 I 19648 — 40476"
    assert m.clean_row_text("180 $157.43 II") == "180 5157.43 II"
    assert m.clean_row_text("410 2358. 16 Ir I") == "410 2358.16 Ir I"
    p = m.parse_part1_row("42000 3933.66 II 0 7 25414")  # the dash read as a lone '7'
    assert (p["lo"], p["hi"]) == ("0", "25414")


def test_head_parsing_letters_and_lone_l():
    assert m.parse_head("130~—s hl ") == ("130", "hl")
    assert m.parse_head("10 1 ") == ("10", "l")       # lone '1' = the letter l
    assert m.parse_head("1400 ] ") == ("1400", "l")
    assert m.parse_head("ll ") == ("11", None)        # the intensity 11 read as 'll'
    assert m.parse_head("Ys) h ") == (None, None)


def test_band_head_spectrum():
    assert m.norm_spectrum("LuO") == "LuO" and m.norm_spectrum("XyO") is None
    assert m.parse_part2_row("65 b 4654.03 Lu LuO")["spec_raw"] == "LuO"
    assert m.element_symbol("Vv") == "V" and m.element_symbol("WwW") == "W" and m.element_symbol("Tbh") == "Tb"


def test_repair_changes_one_digit_only_when_levels_confirm_it():
    # Ca II K misread 3933.66 -> 8933.66 ; levels 0 - 25414 pin it back
    rec = m._resolve_row({"int": "9000", "ch": None, "wl": "8933.66", "rest_ok": True, "spec_raw": "II",
                          "lo": "0", "hi": "25414", "element": "Calcium", "symbol": "Ca", "page": 1,
                          "panel": 0, "y": 1, "raw": "x"})
    assert m.try_repair(rec) and rec["wavelength_A_air_printed"] == "3933.66" and "wl 8933.66->3933.66" in rec["ocr_repair"]
    # a row whose levels are right is untouched
    ok = m._resolve_row({"int": "9", "ch": None, "wl": "3933.66", "rest_ok": True, "spec_raw": "II", "lo": "0",
                         "hi": "25414", "element": "Calcium", "symbol": "Ca", "page": 1, "panel": 0, "y": 1,
                         "raw": "x"})
    assert not m.try_repair(ok)


def test_merge_passes_aligns_by_panel_and_y():
    a = [(0, 100.0, "75 3505.30 II"), (1, 100.0, "9 4000.00 I")]
    b = [(0, 108.0, "75 3505.30 II"), (0, 400.0, "20 5000.00 I")]
    out = m.merge_passes(a, b)
    assert [len(c["texts"]) for c in out] == [2, 1, 1] and out[1]["texts"] == ["20 5000.00 I"]


def test_scandium_is_indexed_under_se_alias():
    idx, n = m.build_part2_index([{"int": "4000", "ch": None, "wl": "3590.48", "el": "Se", "spec_raw": "I]"}])
    # spectrum 'I]' is the Roman numeral II
    assert m.part2_join(idx, "Sc", "II", 3590.48, 4000) and m.part2_join(idx, "Se", "II", 3590.49, 4000)
    assert not m.part2_join(idx, "Sc", "II", 3590.48, 4001)


PADDLE_SNIPPET = (
    "<fcel>Intensity and Character<fcel>Wavelength in \\(\\mathring{A}\\}<fcel>Spectrum<fcel>Energy levels in \\(cm^{-1}\\)<nl>"
    "<fcel>35<fcel>5475.90<fcel>I<ecel><nl>"
    "<fcel>7800<fcel>5506.49<fcel>I<fcel>10768 - 28924<nl>"
    "<fcel>26<fcel>h<fcel>5503.54<fcel>II<lcel><nl>"
    "<fcel>21 bl<fcel>5814.96<fcel>Ti O<ecel><nl>"
    "<fcel>Molybdenum — all observed lines<nl>"
)


def test_paddle_markup_rows():
    rows = m.paddle_rows(PADDLE_SNIPPET)
    assert rows == ["35 5475.90 I", "7800 5506.49 I 10768 - 28924", "26 h 5503.54 II", "21 bl 5814.96 TiO"]
    p = m.parse_part1_row(rows[1])
    assert (p["int"], p["wl"], p["spec_raw"], p["lo"], p["hi"]) == ("7800", "5506.49", "I", "10768", "28924")
    assert m.parse_part1_row(rows[3])["spec_raw"] == "TiO"
    assert m.parse_part1_row(rows[2])["ch"] == "h"


def _rec(wl, iv, spec, lo, hi, sym="Mo", page=1, panel=0, y=0):
    return m._resolve_row({"int": iv, "ch": None, "wl": wl, "rest_ok": True, "spec_raw": spec, "lo": lo, "hi": hi,
                           "element": "Molybdenum", "symbol": sym, "page": page, "panel": panel, "y": y, "raw": "x"})


def test_align_panel_pairs_by_wavelength_then_position():
    olds = [_rec("5000.00", "10", "I", None, None), _rec("1547.85", "24", "I", "9043", "31026"),
            _rec("5100.00", "30", "I", None, None)]
    pads = [(0, _rec("5000.00", "10", "I", None, None), None), (0, _rec("4547.85", "24", "I", "9043", "31026"), None),
            (0, _rec("5100.01", "30", "I", None, None), None)]
    got = m.align_panel(olds, pads)
    assert got[id(pads[0][1])] is olds[0]
    assert got[id(pads[1][1])] is olds[1]      # tesseract misread the wavelength: matched by the level pair
    assert got[id(pads[2][1])] is olds[2]


def test_paddle_never_overwrites_a_validated_row_and_adopts_a_failing_one(tmp_path):
    pd = tmp_path / "p1_paddle"
    pd.mkdir()
    # page 1: two rows. Row A validated (Part II has it); row B misread by tesseract (9500 instead of 5500 Ca II K-like)
    good = _rec("3933.66", "9000", "II", "0", "25414", sym="Ca")
    bad = _rec("8968.47", "5000", "II", "0", "25192", sym="Ca")   # real line is 3968.47
    for r in (good, bad):
        r["element"] = "Calcium"
    idx, _ = m.build_part2_index([{"int": "9000", "ch": None, "wl": "3933.66", "el": "Ca", "spec_raw": "II"},
                                  {"int": "5000", "ch": None, "wl": "3968.47", "el": "Ca", "spec_raw": "II"}])
    prelim = [good, bad]
    for r in prelim:
        r["pdf_page"] = 1
        r["ocr_row"] = "tess"
    m.finalize(prelim, idx)
    assert good["validated"] == "yes" and bad["validated"] == "no"
    (pd / "0001_p0_h0.txt").write_text("<fcel>9000<fcel>3933.66<fcel>II<fcel>0 - 25414<nl>"
                                        "<fcel>5000<fcel>3968.47<fcel>II<fcel>0 - 25192<nl>")
    new, info, review = m.merge_paddle(prelim, idx, str(pd))
    by = {r["wavelength_A_air_printed"]: r for r in new}
    assert info["adopted"] == 1 and info["matched_validated_agree"] == 1 and not review
    assert by["3968.47"]["ocr_pass"] == "paddle" and by["3968.47"]["validated"] == "yes"
    assert by["3968.47"]["ocr_row_alt"] == "tess" and by["3933.66"].get("ocr_pass") != "paddle"


def _two_row_tree(tmp_path, rulings):
    (tmp_path / "ocr" / "p1").mkdir(parents=True)
    (tmp_path / "ocr" / "p2").mkdir(parents=True)
    (tmp_path / "source").mkdir()
    title = [(1, 200, 100, "Calcium"), (2, 200, 200, "Ca,"), (2, 400, 200, "Z"), (2, 480, 200, "="),
             (3, 200, 300, "Normal"), (3, 400, 300, "state"), (4, 200, 400, "Calcium—all"),
             (4, 600, 400, "observed"), (4, 900, 400, "lines"), (9, 2400, 3000, "x")]
    (tmp_path / "ocr" / "p1" / "0001.tsv").write_text(_tsv(title))
    page = [(1, 300, 100, "Calcium—all"), (1, 700, 100, "observed"), (1, 1000, 100, "lines"), (9, 2400, 3000, "x")]
    page += _row(2, 300, [(200, "9000"), (300, "hh"), (450, "3933.66"), (700, "II"), (900, "0"), (1000, "—"),
                          (1100, "25414")])
    page += _row(3, 360, [(200, "300"), (450, "3968.47"), (700, "II"), (900, "0"), (1000, "—"), (1100, "25192")])
    (tmp_path / "ocr" / "p1" / "0002.tsv").write_text(_tsv(page))
    (tmp_path / "ocr" / "p2" / "0001.tsv").write_text(_tsv([(1, 300, 100, "Table"), (1, 450, 100, "2."),
                                                             (9, 2400, 3000, "x")]))
    p2 = [(9, 2400, 3000, "x")]
    p2 += _row(2, 400, [(100, "9000"), (300, "3933.66"), (500, "Ca"), (650, "II")])
    p2 += _row(3, 460, [(100, "300"), (300, "3968.47"), (500, "Ca"), (650, "II")])
    (tmp_path / "ocr" / "p2" / "0002.tsv").write_text(_tsv(p2))
    (tmp_path / "rulings.tsv").write_text(rulings)


RULING_HDR = "line_id\tpdf_page\twavelength_A\tfields_changed\told_value\tnew_value\tdecision\tgroup\tsource\tevidence_note\n"


def test_rulings_apply_last_and_keep_validation_honest(tmp_path):
    rulings = (RULING_HDR
               + "M145-000001\t2\t3933.66\tchar_codes\thh\th\tpaddle\tg\tpage image\tprints one h\n"     # still passes
               + "M145-000002\t2\t3968.47\tintensity\t300\t350\tpaddle\tg\tpage image\tprints 350\n"      # Part II says 300
               + "M145-000009\t2\t3968.47\t-\t\t\ttesseract\tg\tpage image\tdecision only\n")
    _two_row_tree(tmp_path, rulings)
    out = m.build_all(str(tmp_path))
    recs, stats = out[0], out[7]
    by = {r["wavelength_A_air_printed"]: r for r in recs}
    st = stats["rulings"]
    assert st["applied"] == 2 and st["decisions_only"] == 1 and st["unmatched"] == []
    a, b = by["3933.66"], by["3968.47"]
    assert a["char_codes"] == "h" and a["validated"] == "yes" and "char_codes: hh -> h" in a["ruling"]
    # corrected intensity no longer joins Part II (which still says 300): the ruling is kept, but not 'validated'
    assert b["intensity_printed"] == "350" and b["validated"] == "ruled" and b["check_a_part2_join"] == "fail"


def test_ruling_with_wrong_old_value_is_reported_not_applied(tmp_path):
    _two_row_tree(tmp_path, RULING_HDR + "M145-000001\t2\t3933.66\tchar_codes\tXX\th\tpaddle\tg\ts\tn\n")
    st = m.build_all(str(tmp_path))[7]["rulings"]
    assert st["applied"] == 0 and st["unmatched"] == ["M145-000001"]


def test_paddle_pages_without_tesseract_rows_are_ignored(tmp_path):
    pd = tmp_path / "p1_paddle"
    pd.mkdir()
    (pd / "0200_p0_h0.txt").write_text("<fcel>9<fcel>3933.66<fcel>II<fcel>0 - 25414<nl>")  # page 200 is not merged yet
    prelim = []
    new, info, review = m.merge_paddle(prelim, {}, str(pd))
    assert info["pages"] == [] and info["rows_parsed"] == 0 and new == []


def test_paddle_dashless_level_pair_gets_its_dash():
    rows = m.paddle_rows("<fcel>19<fcel>7748.89<fcel>I<fcel>29888 42790<nl><fcel>7<fcel>8000.10<fcel>II<fcel>0 - 5<nl>")
    assert rows[0] == "19 7748.89 I 29888 - 42790"
    p = m.parse_part1_row(rows[0])
    assert (p["lo"], p["hi"]) == ("29888", "42790")
    assert m.paddle_rows("<fcel>5<fcel>3000.00<fcel>I<fcel>10 - 20 10 - 20<nl>") == ["5 3000.00 I 10 - 20"]


def test_truncated_paddle_piece_loses_its_last_row_and_loops():
    text = "".join(f"<fcel>{10 + i}<fcel>{3000 + i}.00<fcel>I<ecel><nl>" for i in range(4))
    assert len(m.paddle_rows(text)) == 4
    capped = m.paddle_rows(text, capped=True)
    assert [r.split()[1] for r in capped] == ["3000.00", "3001.00", "3002.00"]      # last row dropped
    looped = text + "<fcel>7<fcel>2100.00<fcel>I<ecel><nl>" + text
    assert [r.split()[1] for r in m.paddle_rows(looped, capped=True)][-1] == "3002.00"  # cut at the wavelength restart
    # a wavelength copied down a whole column is a hallucination: rows sharing it are dropped
    same = "".join(f"<fcel>{i}<fcel>2133.63<fcel>I<fcel>{i} - 99<nl>" for i in range(1, 5))
    assert m.paddle_rows(same) == []


def _ca_page(tmp_path, tess_rows, paddle_text, part2):
    """One calcium page: tesseract rows (int, wl, spec, lo, hi, char) + a paddle piece + Part II rows."""
    prelim = []
    for iv, wl, spec, lo, hi, ch in tess_rows:
        r = m._resolve_row({"int": iv, "ch": ch, "wl": wl, "rest_ok": True, "spec_raw": spec, "lo": lo, "hi": hi,
                            "element": "Calcium", "symbol": "Ca", "page": 1, "panel": 0, "y": 1, "raw": "t"})
        r["ocr_row"] = f"{iv} {wl} {spec}"
        prelim.append(r)
    idx, _ = m.build_part2_index([{"int": i, "ch": None, "wl": w, "el": "Ca", "spec_raw": s} for i, w, s in part2])
    pd = tmp_path / "p1_paddle"
    pd.mkdir()
    (pd / "0001_p0_h0.txt").write_text(paddle_text)
    m.finalize(prelim, idx)
    return prelim, idx, str(pd)


def test_check_d_validates_without_part2_when_two_engines_agree(tmp_path):
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25414", None)],
                               "<fcel>9000<fcel>h<fcel>3933.66<fcel>II<fcel>0 25414<nl>", part2=[])
    assert prelim[0]["validated"] == "no" and prelim[0]["check_a_part2_join"] == "fail"   # Part II lacks the line
    new, info, _ = m.merge_paddle(prelim, idx, pd)
    r = new[0]
    assert r["check_d_two_engine"] == "pass" and r["check_a_part2_join"] == "fail" and r["validated"] == "yes"
    assert r["char_codes"] == "" and info["d_agree"] == 1        # the invented 'h' was not applied, and is not compared


def test_check_d_does_not_rescue_a_row_whose_levels_fail(tmp_path):
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25999", None)],
                               "<fcel>9000<fcel>3933.66<fcel>II<fcel>0 - 25999<nl>", part2=[])
    new, _, _ = m.merge_paddle(prelim, idx, pd)
    assert new[0]["check_d_two_engine"] == "pass" and new[0]["check_b_levels"] == "fail" and new[0]["validated"] == "no"


def test_contested_when_paddle_disagrees_on_intensity_and_passes_b_and_c(tmp_path):
    p2 = [("9000", "3933.66", "II")]
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25414", None)],
                               "<fcel>5500<fcel>3933.66<fcel>II<fcel>0 - 25414<nl>", part2=p2)
    assert prelim[0]["validated"] == "yes"
    new, info, _ = m.merge_paddle(prelim, idx, pd)
    r = new[0]
    assert r["validated"] == "contested" and "contested" in r["reasons"] and info["contested"] == 1
    assert r["intensity_printed"] == "9000" and r["paddle_row"] == "5500 3933.66 II 0 - 25414"   # nothing overwritten


def test_character_only_disagreement_keeps_tesseracts_read(tmp_path):
    p2 = [("9000", "3933.66", "II")]
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25414", "h")],
                               "<fcel>9000<fcel>3933.66<fcel>II<fcel>0 - 25414<nl>", part2=p2)
    new, info, _ = m.merge_paddle(prelim, idx, pd)
    assert new[0]["validated"] == "yes" and new[0]["char_codes"] == "h" and info["contested"] == 0


def test_blank_tesseract_intensity_is_not_contested_by_a_shifted_paddle_number(tmp_path):
    p2 = [("9000", "3933.66", "II"), (None, "3933.70", "II")]
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25414", "d"),
                                           (None, "3933.70", "II", "0", "25414", None)],
                               "<fcel>9000<fcel>d<fcel>3933.66<fcel>II<fcel>0 - 25414<nl>"
                               "<fcel>9000<fcel>3933.70<fcel>II<fcel>0 - 25414<nl>", part2=p2)
    new, info, _ = m.merge_paddle(prelim, idx, pd)
    assert info["contested"] == 0 and new[1]["validated"] == "yes"


def test_level_tolerance_is_the_rounding_budget_plus_the_measured_allowance():
    # 1.0 (two integer levels) + 1e8*0.005/lambda^2 (wavelength printed to 0.01 A) + 0.5 (book slop)
    assert abs(m.level_tolerance(5000.0) - (1.0 + 0.02 + 0.5)) < 1e-9
    assert abs(m.level_tolerance(2500.0) - (1.0 + 0.08 + 0.5)) < 1e-9
    assert m.level_tolerance(2500.0) > m.level_tolerance(9000.0) > 1.5


def test_level_check_uses_it(monkeypatch):
    for res, ok in ((1.3, True), (-1.45, True), (1.7, False), (2.5, False), (0.2, True)):
        monkeypatch.setattr(m, "level_residual", lambda wl, lo, hi, r=res: r)
        assert m.level_ok(4000.0, 0, 25000) is ok
    monkeypatch.undo()
    # a last-digit misread of 3 or more cm-1 is still caught: Ca II K 0 - 25414 vs 25418
    assert m.level_ok(3933.66, 0, 25414) and not m.level_ok(3933.66, 0, 25418)


def test_ruling_tesseract_settles_a_contest_and_paddle_ruling_corrects_and_validates(tmp_path):
    p2 = [("9000", "3933.66", "II"), ("300", "3968.47", "II")]
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25414", None),
                                           ("300", "3968.47", "II", "0", "25192", None)],
                               "<fcel>5500<fcel>3933.66<fcel>II<fcel>0 - 25414<nl>"
                               "<fcel>350<fcel>3968.47<fcel>II<fcel>0 - 25192<nl>", part2=p2)
    new, info, _ = m.merge_paddle(prelim, idx, pd)
    assert info["contested"] == 2 and all(r["validated"] == "contested" for r in new)
    path = tmp_path / "rulings.tsv"
    path.write_text(RULING_HDR
                    + "M145-000001\t1\t3933.66\t-\t\t\ttesseract\tc\tpage image\tprints 9000\n"
                    + "M145-000002\t1\t3968.47\tintensity\t300\t350\tpaddle\tc\tpage image\tprints 350\n")
    st = m.apply_rulings(new, idx, str(path))
    by = {r["wavelength_A_air_printed"]: r for r in new}
    assert st["contests_settled_tesseract"] == 1 and st["applied"] == 1
    assert by["3933.66"]["validated"] == "yes" and by["3933.66"]["intensity_printed"] == "9000"
    # the corrected row now agrees with paddle (check d) and passes b, though Part II still says 300
    r = by["3968.47"]
    assert r["intensity_printed"] == "350" and r["check_d_two_engine"] == "pass" and r["check_a_part2_join"] == "fail"
    assert r["validated"] == "yes" and "intensity: 300 -> 350" in r["ruling"]


def _settle(tmp_path, tess_rows, paddle_text, part2):
    prelim, idx, pd = _ca_page(tmp_path, tess_rows, paddle_text, part2)
    new, _info, _ = m.merge_paddle(prelim, idx, pd)
    m.settle_blanks(new, idx)
    m.finalize(new, idx)
    return new


def test_rule1_blank_ion_stage_needs_every_independent_read_blank(tmp_path):
    row = [("50", "4000.00", None, None, None, None)]
    pad = "<fcel>50<fcel>4000.00<nl>"
    new = _settle(tmp_path / "a", row, pad, part2=[("50", "4000.00", None)]) if (tmp_path / "a").mkdir() is None else None
    r = new[0]
    assert r["ion_stage"] == "unclassified" and r["validated"] == "yes" and "ion_stage_unclassified" in r["flags"]
    assert r["check_d_two_engine"] == "pass" and r["check_a_part2_join"] == "pass"    # blank == blank joins
    # Part II twin prints a spectrum: the blank was a dropped glyph, not a legitimate blank
    (tmp_path / "b").mkdir()
    r = _settle(tmp_path / "b", row, pad, part2=[("50", "4000.00", "II")])[0]
    assert r["validated"] == "no" and r["ion_stage"] == "" and "bad_spectrum" in r["reasons"]
    # paddle read a spectrum
    (tmp_path / "c").mkdir()
    r = _settle(tmp_path / "c", row, "<fcel>50<fcel>4000.00<fcel>I<nl>", part2=[("50", "4000.00", None)])[0]
    assert r["validated"] == "no"
    # levels printed: never a blank-spectrum line
    (tmp_path / "d").mkdir()
    r = _settle(tmp_path / "d", [("50", "4000.00", None, "0", "24990", None)],
                "<fcel>50<fcel>4000.00<fcel>0 - 24990<nl>", part2=[("50", "4000.00", None)])[0]
    assert r["ion_stage"] != "unclassified"


def test_rule2_blank_intensity_needs_tesseract_paddle_and_part2_blank(tmp_path):
    rows = [("100", "4000.00", "II", None, None, None), (None, "4100.00", "II", None, None, None)]
    pad = "<fcel>100<fcel>4000.00<fcel>II<nl><fcel>4100.00<fcel>II<nl>"
    p2 = [("100", "4000.00", "II"), (None, "4100.00", "II")]
    (tmp_path / "a").mkdir()
    new = _settle(tmp_path / "a", rows, pad, p2)
    r = new[1]
    assert r["validated"] == "yes" and r["intensity_value"] == "" and r["intensity_note"] == "intensity_shared_with_previous"
    assert r["prev_row_has_d"] == "no" and "intensity_blank_three_reads" in r["flags"]
    # Part II prints a number for the line: the blank is OCR's
    (tmp_path / "b").mkdir()
    new = _settle(tmp_path / "b", rows, pad, [("100", "4000.00", "II"), ("40", "4100.00", "II")])
    assert new[1]["validated"] == "no" and "no_intensity" in new[1]["reasons"]
    # the row above carries 'd': recorded in the column (and accepted without the three-read rule too)
    (tmp_path / "c").mkdir()
    new = _settle(tmp_path / "c", [("100", "4000.00", "II", None, None, "d"), (None, "4000.50", "II", None, None, None)],
                  "<fcel>100<fcel>d<fcel>4000.00<fcel>II<nl><fcel>4000.50<fcel>II<nl>",
                  [("100", "4000.00", "II"), (None, "4000.50", "II")])
    assert new[1]["prev_row_has_d"] == "yes" and new[1]["validated"] == "yes"


def test_rule3_unknown_character_code_is_mapped_by_a_ruling(tmp_path):
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25414", "ew")],
                               "<fcel>9000<fcel>cw<fcel>3933.66<fcel>II<fcel>0 - 25414<nl>",
                               part2=[("9000", "3933.66", "II")])
    assert "bad_char_code" in prelim[0]["reasons"] and prelim[0]["validated"] == "no"
    path = tmp_path / "rulings.tsv"
    path.write_text(RULING_HDR + "M145-000001\t1\t3933.66\tchar_codes\tew\tcw\tneither\tg\tpage image\tprints cw\n")
    st = m.apply_rulings(prelim, idx, str(path))
    assert st["applied"] == 1 and prelim[0]["char_codes"] == "cw" and prelim[0]["validated"] == "yes"


def test_rule4_inconsistent_source_levels_validate_only_when_a_and_d_confirm(tmp_path):
    p2 = [("9000", "3933.66", "II")]
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25999", None)],
                               "<fcel>9000<fcel>3933.66<fcel>II<fcel>0 - 25999<nl>", part2=p2)
    new, _, _ = m.merge_paddle(prelim, idx, pd)
    r = new[0]
    assert r["check_b_levels"] == "fail" and r["validated"] == "yes" and "source_levels_inconsistent" in r["flags"]
    assert "levels_inconsistent" not in r["reasons"]
    # without the paddle agreement (d) the same row stays unvalidated
    (tmp_path / "x").mkdir()
    prelim, idx, pd = _ca_page(tmp_path / "x", [("9000", "3933.66", "II", "0", "25999", None)],
                               "<fcel>5500<fcel>3933.66<fcel>II<fcel>0 - 25999<nl>", part2=p2)
    new, _, _ = m.merge_paddle(prelim, idx, pd)
    assert new[0]["validated"] != "yes"


def test_a_lone_level_fragment_is_not_attached_to_a_row_without_levels(tmp_path):
    (tmp_path / "ocr" / "p1").mkdir(parents=True)
    (tmp_path / "ocr" / "p2").mkdir(parents=True)
    (tmp_path / "source").mkdir()
    title = [(1, 200, 100, "Calcium"), (2, 200, 200, "Ca,"), (2, 400, 200, "Z"), (2, 480, 200, "="),
             (3, 200, 300, "Normal"), (3, 400, 300, "state"), (4, 200, 400, "Calcium—all"),
             (4, 600, 400, "observed"), (4, 900, 400, "lines"), (9, 2400, 3000, "x")]
    (tmp_path / "ocr" / "p1" / "0001.tsv").write_text(_tsv(title))
    page = [(1, 300, 100, "Calcium—all"), (1, 700, 100, "observed"), (1, 1000, 100, "lines"), (9, 2400, 3000, "x")]
    page += _row(2, 300, [(200, "140"), (450, "4176.60"), (700, "I")])                       # no levels printed
    page += _row(3, 360, [(900, "0"), (1000, "—"), (1100, "25999")])                         # stray fragment
    (tmp_path / "ocr" / "p1" / "0002.tsv").write_text(_tsv(page))
    out = m.build_all(str(tmp_path))
    recs, unparsed = out[0], out[1]
    assert recs[0]["e2_lower_cm1"] == "" and recs[0]["check_b_levels"] == "NA"
    assert any("25999" in u["raw"] for u in unparsed)


def test_repair_candidates_restore_order_and_level_fit():
    rec = _rec("9547.85", "24", "I", None, None)
    rec["wavelength_A_air_printed"] = "9547.85"
    assert m.repair_candidates(rec, 4540.0, 4550.0) == ["4547.85"]          # only the first digit can fix it
    k = _rec("8933.66", "9000", "II", "0", "25414", sym="Ca")
    k["wavelength_A_air_printed"] = "8933.66"
    assert m.repair_candidates(k, 3900.0, 4000.0) == ["3933.66"]            # order AND the level fit
    assert m.repair_candidates(k, 5000.0, 6000.0) == []                      # no single digit does it
    free = m.repair_candidates(_rec("4540.00", "5", "I", None, None) | {"wavelength_A_air_printed": "4540.00"}, 4500.0, 4600.0)
    assert len(free) > 1 and "4541.00" in free                               # without levels every in-order digit is listed


def _unconfirmed_recs(pages_per_row):
    recs = []
    for n, pg in enumerate(pages_per_row, 1):
        r = m._resolve_row({"int": "10", "ch": None, "wl": f"{4000 + n}.00", "rest_ok": True, "spec_raw": "I", "lo": None,
                            "hi": None, "element": "Calcium", "symbol": "Ca", "page": pg, "panel": 0, "y": 100 + n, "raw": "t"})
        r["ocr_row"], r["line_id"], r["ocr_pass"] = f"10 {4000 + n}.00 I", f"M145-{n:06d}", "psm6"
        recs.append(r)
    idx, _ = m.build_part2_index([])
    m.finalize(recs, idx)
    return recs


def test_worklists_and_three_page_slices(tmp_path):
    recs = _unconfirmed_recs([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6])
    recs[3]["_wl"] = 4904.0                         # out of order -> goes to the order list
    recs[3]["wavelength_A_air_printed"] = "4904.00"
    idx, _ = m.build_part2_index([])
    m.finalize(recs, idx)
    info = m.write_worklists(str(tmp_path), recs, [])
    assert info["unconfirmed"] == 11 and info["order"] == 1
    sl = [list(csv_rows(tmp_path / f"adjudicate_slice_{k}.tsv")) for k in (1, 2, 3)]
    assert sum(len(x) for x in sl) == 12 and all(len(x) >= 3 for x in sl)
    pages = [{r["pdf_page"] for r in x} for x in sl]
    assert not (pages[0] & pages[1]) and not (pages[1] & pages[2])           # cut only at page boundaries
    assert {r["source_list"] for x in sl for r in x} == {"unconfirmed", "order"}
    order = list(csv_rows(tmp_path / "adjudicate_order.tsv"))
    assert order[0]["candidate_repairs"] == "4004.00" and "line_id" in order[0] and "fields_uncertain" in order[0]


def csv_rows(path):
    import csv
    with open(path, newline="") as fh:
        yield from csv.DictReader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)


def test_batch_rulings_confirm_correct_and_mark_unreadable(tmp_path):
    recs = _unconfirmed_recs([1, 1, 2])
    idx, _ = m.build_part2_index([])
    assert all(r["validated"] == "no" for r in recs)                         # nothing confirms them
    (tmp_path / "rulings.tsv").write_text(RULING_HDR)
    (tmp_path / "rulings_batch_1.tsv").write_text(
        RULING_HDR
        + "M145-000001\t1\t4001.00\t-\t\t\tconfirmed\tb\tpage image\tprints it\n"
        + "M145-000002\t1\t4002.00\tintensity\t10\t12\tneither\tb\tpage image\tprints 12\n"
        + "M145-000003\t2\t4003.00\t-\t\t\tunreadable\tb\tpage image\tsmudge\n")
    st = m.apply_rulings(recs, idx, str(tmp_path / "rulings.tsv"))
    assert st["batch_files"] == 1 and st["image_confirmed"] == 1 and st["image_unreadable"] == 1
    assert recs[0]["validated"] == "yes" and "image_confirmed" in recs[0]["flags"]
    assert recs[1]["intensity_printed"] == "12" and recs[1]["validated"] == "yes"
    assert recs[2]["validated"] == "no" and "image_unreadable" in recs[2]["flags"]


def test_batch_wavelength_repair_restores_order_and_validates(tmp_path):
    recs = _unconfirmed_recs([1, 1, 1])
    recs[1]["_wl"] = 9002.0                          # table order broken by one misread digit
    recs[1]["wavelength_A_air_printed"] = "9002.00"
    idx, _ = m.build_part2_index([])
    m.finalize(recs, idx)
    assert recs[1]["validated"] == "no" and "wl_out_of_order" in recs[1]["reasons"]
    (tmp_path / "rulings.tsv").write_text(RULING_HDR)
    (tmp_path / "rulings_batch_2.tsv").write_text(
        RULING_HDR + "M145-000002\t1\t9002.00\twavelength_A\t9002.00\t4002.00\tneither\tb\tpage image\t4002.00 printed\n")
    st = m.apply_rulings(recs, idx, str(tmp_path / "rulings.tsv"))
    assert st["applied"] == 1 and recs[1]["wavelength_A_air_printed"] == "4002.00" and recs[1]["validated"] == "yes"


def _ca_rows(wls, tmp_path, part2=True):
    recs = []
    for n, wl in enumerate(wls, 1):
        r = m._resolve_row({"int": "10", "ch": None, "wl": wl, "rest_ok": True, "spec_raw": "I", "lo": None, "hi": None,
                            "element": "Calcium", "symbol": "Ca", "page": 1, "panel": 0, "y": 100 + n, "raw": "t"})
        r["ocr_row"], r["line_id"], r["ocr_pass"] = f"10 {wl} I", f"M145-{n:06d}", "psm6"
        recs.append(r)
    idx, _ = m.build_part2_index([{"int": "10", "ch": None, "wl": w, "el": "Ca", "spec_raw": "I"} for w in wls] if part2 else [])
    m.finalize(recs, idx)
    return recs, idx


def test_empty_old_value_is_accepted_only_when_the_field_is_blank(tmp_path):
    recs, idx = _ca_rows(["4001.00", "4002.00"], tmp_path)
    recs[0]["_int"], recs[0]["intensity_printed"] = None, ""             # blank intensity
    path = tmp_path / "rulings.tsv"
    path.write_text(RULING_HDR
                    + "M145-000001\t1\t4001.00\tintensity\t\t12\tpaddle\tg\ts\tn\n"       # blank -> 12: accepted
                    + "M145-000002\t1\t4002.00\tintensity\t\t33\tpaddle\tg\ts\tn\n")      # field holds 10: refused
    st = m.apply_rulings(recs, idx, str(path))
    assert recs[0]["intensity_printed"] == "12" and recs[1]["intensity_printed"] == "10"
    assert st["applied"] == 1 and st["unmatched"] == ["M145-000002"]


def test_printed_out_of_order_ruling_exempts_the_row_from_the_order_check(tmp_path):
    recs, idx = _ca_rows(["4001.00", "4000.50", "4003.00", "4004.00"], tmp_path)
    # the second row is printed out of order by the book itself; with weights equal one of the pair is reported
    assert sum("wl_out_of_order" in r["reasons"] for r in recs) == 1
    bad = next(r for r in recs if "wl_out_of_order" in r["reasons"])
    path = tmp_path / "rulings.tsv"
    path.write_text(RULING_HDR + f"{bad['line_id']}\t1\t{bad['wavelength_A_air_printed']}\tflag\t\tprinted_out_of_order\tconfirmed\tg\ts\tn\n"
                    + f"{bad['line_id']}\t1\t{bad['wavelength_A_air_printed']}\tflag\t\tdamaged_glyph\tconfirmed\tg\ts\tn\n")
    st = m.apply_rulings(recs, idx, str(path))
    assert st["flags_added"] == 2
    assert all("wl_out_of_order" not in r["reasons"] for r in recs)
    assert bad["validated"] == "yes" and "printed_out_of_order" in bad["flags"] and "damaged_glyph" in bad["flags"]


def test_duplicate_records_of_one_printed_line_collapse_but_distinct_transitions_do_not(tmp_path):
    recs, idx = _ca_rows(["4001.00", "4001.00", "4005.00"], tmp_path)
    recs[1]["ocr_pass"], recs[1]["ocr_row_alt"] = "paddle", ""             # a paddle-only twin of the first row
    m.finalize(recs, idx)
    kept, removed = m.dedupe_lines(recs, idx)
    assert len(kept) == 2 and len(removed) == 1 and removed[0]["dropped_line_id"] == "M145-000002"
    # same wavelength but different levels = two transitions: both stay
    recs, idx = _ca_rows(["4001.00", "4001.00"], tmp_path)
    recs[0]["e_lower_cm1"], recs[0]["e_upper_cm1"] = 0, 24990
    recs[1]["e_lower_cm1"], recs[1]["e_upper_cm1"] = 100, 25090
    recs[1]["ocr_pass"], recs[1]["ocr_row_alt"] = "paddle", ""
    assert len(m.dedupe_lines(recs, idx)[0]) == 2


def test_weighted_order_check_reports_the_garbled_neighbour(tmp_path):
    vals = [4001.0, 4003.0, 4002.0, 4004.0]
    assert m.lnds_weighted(vals, [3, 1, 3, 3]) == {0, 2, 3}                  # the weak row is the one dropped
    assert m.lnds_weighted(vals, [3, 3, 1, 3]) == {0, 1, 3}


def test_image_confirmed_row_accepts_the_blank_the_page_prints(tmp_path):
    rec = m._resolve_row({"int": "10", "ch": None, "wl": "4001.00", "rest_ok": False, "spec_raw": None, "lo": None,
                          "hi": None, "element": "Calcium", "symbol": "Ca", "page": 1, "panel": 0, "y": 1, "raw": "t"})
    rec["line_id"], rec["ocr_row"], rec["ocr_pass"] = "M145-000001", "10 4001.00", "psm6"
    idx, _ = m.build_part2_index([])
    m.finalize([rec], idx)
    assert rec["validated"] == "no"
    path = tmp_path / "rulings.tsv"
    (tmp_path / "rulings_batch_1.tsv").write_text(RULING_HDR + "M145-000001\t1\t4001.00\t-\t\t\tconfirmed\tg\ts\tn\n")
    path.write_text(RULING_HDR)
    m.apply_rulings([rec], idx, str(path))
    m._accept_page_blanks(rec)
    m.finalize([rec], idx)
    assert rec["validated"] == "yes" and rec["ion_stage"] == "unclassified" and "image_confirmed" in rec["flags"]


def test_main_writes_outputs(tmp_path):
    (tmp_path / "ocr" / "p1").mkdir(parents=True)
    (tmp_path / "ocr" / "p2").mkdir(parents=True)
    (tmp_path / "source").mkdir()
    m.main(["--root", str(tmp_path)])
    for f in ("intensity_lines.tsv", "needs_review.tsv", "part2_lines.tsv", "build_summary.json"):
        assert (tmp_path / f).exists()


# ---- tail round (2026-10-07): not_a_line, paddle-only rulings, image-read levels, blank values ----------------
PO_HDR = "\t".join(m.PO_COLS) + "\n"


def _po_row(**kw):
    return "\t".join(str(kw.get(c, "")) for c in m.PO_COLS) + "\n"


def test_not_a_line_ruling_removes_the_record_and_lists_it(tmp_path):
    _two_row_tree(tmp_path, RULING_HDR)
    (tmp_path / "rulings_batch_4.tsv").write_text(
        RULING_HDR + "M145-000002\t2\t3968.47\t-\t-\t-\tnot_a_line\ttail\ts\ta level fragment read as a row\n")
    out = m.build_all(str(tmp_path))
    recs, stats = out[0], out[7]
    assert [r["wavelength_A_air_printed"] for r in recs] == ["3933.66"]
    assert stats["not_a_line_removed"] == 1 and stats["rulings"]["not_a_line"] == 1
    assert stats["_not_a_line"][0]["line_id"] == "M145-000002"


def test_a_paddle_only_new_line_is_inserted_in_order_with_its_own_id(tmp_path):
    recs = _unconfirmed_recs([1, 1, 1])                     # 4001.00, 4002.00, 4003.00
    rev = []
    for wl in ("4002.51", "4002.80"):
        r = m._resolve_row({"int": "10", "ch": None, "wl": wl, "rest_ok": True, "spec_raw": "I", "lo": "0",
                            "hi": "99999", "element": "Calcium", "symbol": "Ca", "page": 1, "panel": 0, "y": 0, "raw": "p"})
        r["paddle_row"] = f"10 {wl} I"
        rev.append(r)
    (tmp_path / "paddle_only_rulings_1.tsv").write_text(
        PO_HDR
        + _po_row(item="paddle_only", pdf_page=1, panel=0, paddle_wavelength_A="4002.51", outcome="new_line",
                  row_y_px300=150, intensity=12, wavelength_A="4002.50", spectrum="II", evidence_note="printed row")
        + _po_row(item="paddle_only", pdf_page=1, panel=0, paddle_wavelength_A="4002.80", outcome="not_printed",
                  evidence_note="nothing there"))
    st, review, unparsed, resolved = m.apply_paddle_only_rulings(recs, rev, [], str(tmp_path))
    assert st["lines_added"] == 1 and st["new_line"] == 1 and st["not_printed"] == 1
    assert review == [] and len(resolved) == 2
    new = recs[2]
    assert [r["wavelength_A_air_printed"] for r in recs] == ["4001.00", "4002.00", "4002.50", "4003.00"]
    assert new["line_id"] == "M145-I00001" and new["intensity_printed"] == "12" and new["ion_stage"] == "II"
    assert new["e_lower_cm1"] == "" and new["paddle_row"] == "10 4002.51 I"   # paddle's wrong levels are not carried
    idx, _ = m.build_part2_index([])
    m.finalize(recs, idx)
    assert new["validated"] == "yes" and "image_added" in new["flags"] and "image_confirmed" in new["flags"]


def test_a_fragment_matched_to_an_existing_line_is_closed(tmp_path):
    recs = _unconfirmed_recs([1])
    frag = {"element": "Calcium", "symbol": "Ca", "page": 1, "panel": 0, "y": 5, "raw": "10 4001.00 I || junk"}
    (tmp_path / "paddle_only_rulings_1.tsv").write_text(
        PO_HDR + _po_row(item="fragment", pdf_page=1, panel=0, paddle_wavelength_A="4001.00", outcome="existing_line",
                         line_id="M145-000001", evidence_note="same row"))
    st, _, unparsed, _ = m.apply_paddle_only_rulings(recs, [], [frag], str(tmp_path))
    assert unparsed == [] and st["existing_line"] == 1 and "existing_line_id_unknown" not in st


def test_levels_an_adjudicator_read_on_the_page_validate_as_printed(tmp_path):
    rec = m._resolve_row({"int": "9000", "ch": None, "wl": "3933.66", "rest_ok": True, "spec_raw": "II", "lo": "0",
                          "hi": "25999", "element": "Calcium", "symbol": "Ca", "page": 1, "panel": 0, "y": 1, "raw": "t"})
    rec["line_id"], rec["ocr_pass"] = "M145-000001", "psm6"
    idx, _ = m.build_part2_index([])
    m.finalize([rec], idx)
    assert rec["validated"] == "no" and rec["check_b_levels"] == "fail"
    (tmp_path / "rulings.tsv").write_text(RULING_HDR)
    (tmp_path / "rulings_batch_4.tsv").write_text(
        RULING_HDR + "M145-000001\t1\t3933.66\t-\t-\t-\tconfirmed\ttail\ts\tlevels printed as 0-25999\n")
    m.apply_rulings([rec], idx, str(tmp_path / "rulings.tsv"))
    assert rec["validated"] == "yes" and "source_levels_inconsistent" in rec["flags"]


def test_a_ruling_may_blank_a_field_the_page_prints_empty(tmp_path):
    recs = _unconfirmed_recs([1, 1])
    recs[0]["char_codes"] = "d"                       # a 'd' double prints its intensity once, on the first row
    recs[1]["e_lower_cm1"] = 5
    (tmp_path / "rulings.tsv").write_text(RULING_HDR)
    (tmp_path / "rulings_batch_4.tsv").write_text(
        RULING_HDR
        + "M145-000002\t1\t4002.00\tintensity\t10\t\tneither\ttail\ts\tno intensity printed\n"
        + "M145-000002\t1\t4002.00\te_lower_cm1\t5\t\tneither\ttail\ts\tno levels printed\n")
    idx, _ = m.build_part2_index([])
    st = m.apply_rulings(recs, idx, str(tmp_path / "rulings.tsv"))
    assert st["applied"] == 2 and recs[1]["intensity_printed"] == "" and recs[1]["e_lower_cm1"] == ""
    m._accept_page_blanks(recs[1])
    m.finalize(recs, idx)
    assert recs[1]["validated"] == "yes" and recs[1]["intensity_note"] == "intensity_shared_with_previous"
    assert recs[1]["prev_row_has_d"] == "yes"


def test_a_new_line_found_off_the_worklist_takes_its_neighbours_element(tmp_path):
    recs = _unconfirmed_recs([1, 1])
    (tmp_path / "paddle_only_rulings_1.tsv").write_text(
        PO_HDR + _po_row(item="paddle_only", pdf_page=1, panel=0, paddle_wavelength_A="4001.55", outcome="new_line",
                         row_y_px300=101, wavelength_A="4001.55", spectrum="I", evidence_note="blank intensity, beside"))
    st, _, _, resolved = m.apply_paddle_only_rulings(recs, [], [], str(tmp_path))
    assert st["new_line_off_list"] == 1 and st["lines_added"] == 1 and len(resolved) == 1
    assert recs[1]["wavelength_A_air_printed"] == "4001.55" and recs[1]["element"] == "Calcium"


def test_a_blank_intensity_paddle_row_no_line_covers_goes_to_review(tmp_path):
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25414", None)],
                               "<fcel>9000<fcel>3933.66<fcel>II<fcel>0 - 25414<nl>"
                               "<fcel><fcel>3933.90<fcel>II<fcel><nl>"            # printed, tesseract lost it
                               "<fcel><fcel>3933.66<fcel>II<fcel><nl>", part2=[])  # a re-read of a recorded line
    new, info, review = m.merge_paddle(prelim, idx, pd)
    assert info["paddle_only_no_intensity_to_review"] == 1
    assert [r["wavelength_A_air_printed"] for r in review] == ["3933.90"]
    assert "paddle_no_intensity" in review[0]["reasons"]


def test_header_text_in_the_intensity_cell_is_not_a_missing_line(tmp_path):
    prelim, idx, pd = _ca_page(tmp_path, [("9000", "3933.66", "II", "0", "25414", None)],
                               "<fcel>9000<fcel>3933.66<fcel>II<fcel>0 - 25414<nl>"
                               "<fcel>Character<fcel>3934.20<fcel>II<fcel>0 - 25414<nl>", part2=[])
    _, info, review = m.merge_paddle(prelim, idx, pd)
    assert info["paddle_only_no_intensity_to_review"] == 0 and review == []


def test_a_new_line_with_a_blank_spectrum_takes_the_page_blank(tmp_path):
    """Slice 3 (2026-10-07): new lines are built after finalize, so _accept_page_blanks found no _base_reasons."""
    recs = _unconfirmed_recs([1, 1])
    (tmp_path / "paddle_only_rulings_1.tsv").write_text(
        PO_HDR + _po_row(item="paddle_only", pdf_page=1, panel=0, paddle_wavelength_A="4001.50", outcome="new_line",
                         row_y_px300=101, intensity=5, wavelength_A="4001.50", evidence_note="no spectrum printed"))
    m.apply_paddle_only_rulings(recs, [], [], str(tmp_path))
    new = recs[1]
    m._accept_page_blanks(new)
    idx, _ = m.build_part2_index([])
    m.finalize(recs, idx)
    assert new["ion_stage"] == "unclassified" and new["validated"] == "yes"


def test_a_ruling_adds_the_second_classification(tmp_path):
    recs = _unconfirmed_recs([1])
    (tmp_path / "rulings.tsv").write_text(RULING_HDR)
    (tmp_path / "rulings_batch_4.tsv").write_text(
        RULING_HDR
        + "M145-000001\t1\t4001.00\te2_lower_cm1\t\t695\tneither\ttail\ts\tsecond pair printed\n"
        + "M145-000001\t1\t4001.00\te2_upper_cm1\t\t25683\tneither\ttail\ts\tsecond pair printed\n"
        + "M145-000001\t1\t4001.00\tion_stage_2\t\tII\tneither\ttail\ts\tsecond pair is spectrum II\n")
    idx, _ = m.build_part2_index([])
    st = m.apply_rulings(recs, idx, str(tmp_path / "rulings.tsv"))
    assert st["applied"] == 3 and (recs[0]["e2_lower_cm1"], recs[0]["e2_upper_cm1"]) == (695, 25683)
    assert recs[0]["ion_stage_2"] == "II" and recs[0]["ion_stage"] == "I"


def test_a_level_pair_fragment_is_matched_by_position_and_closed(tmp_path):
    recs = _unconfirmed_recs([1])
    frag = {"element": "Calcium", "symbol": "Ca", "page": 1, "panel": 0, "y": 140, "raw": "II 4787 — 51408"}
    hdr = PO_HDR.rstrip("\n") + "\tfragment_y\n"
    row = _po_row(item="fragment", pdf_page=1, panel=0, outcome="part_of_line", line_id="M145-000001",
                  evidence_note="second classification of 4001.00").rstrip("\n") + "\t140\n"
    (tmp_path / "paddle_only_rulings_7.tsv").write_text(hdr + row)
    st, _, unparsed, resolved = m.apply_paddle_only_rulings(recs, [], [frag], str(tmp_path))
    assert unparsed == [] and st["part_of_line"] == 1 and resolved[0]["outcome"] == "part_of_line"


def test_a_c_code_read_as_a_cent_or_copyright_sign_is_kept():
    assert m.parse_head("45 ¢ ") == ("45", "c")
    assert m.parse_head("500. © ") == ("500", "c")


def test_spectrum_junk_on_an_image_confirmed_row():
    blank = m._resolve_row({"int": "10", "ch": None, "wl": "3762.74", "rest_ok": True, "spec_raw": "A", "lo": None,
                            "hi": None, "element": "Terbium", "symbol": "Tb", "page": 1, "panel": 0, "y": 1, "raw": "t"})
    blank["_base_reasons"] = list(blank["_reasons"])
    m._accept_page_blanks(blank)
    assert blank["ion_stage"] == "unclassified" and blank["spectrum_printed"] == ""
    assert "bad_spectrum" not in blank["_base_reasons"]
    staged = m._resolve_row({"int": "10", "ch": None, "wl": "1994.18", "rest_ok": True, "spec_raw": "I", "lo": None,
                             "hi": None, "element": "Thorium", "symbol": "Th", "page": 1, "panel": 0, "y": 1, "raw": "t"})
    staged["spectrum_printed"], staged["_base_reasons"] = "A", []   # a raw read that is no spectrum ('{' maps to I)
    m._accept_page_blanks(staged)
    assert staged["spectrum_printed"] == "I" and staged["ion_stage"] == "I"


def test_an_existing_line_ruling_fills_a_missing_row_position(tmp_path):
    recs = _unconfirmed_recs([1, 1])
    recs[0]["row_y_px300"], recs[1]["row_y_px300"] = 0, 777
    (tmp_path / "paddle_only_rulings_1.tsv").write_text(
        PO_HDR
        + _po_row(item="paddle_only", pdf_page=1, panel=0, paddle_wavelength_A="4001.00", outcome="existing_line",
                  line_id="M145-000001", row_y_px300=1234, evidence_note="same row")
        + _po_row(item="paddle_only", pdf_page=1, panel=0, paddle_wavelength_A="4002.00", outcome="existing_line",
                  line_id="M145-000002", row_y_px300=999, evidence_note="same row"))
    rev = [dict(recs[0]), dict(recs[1])]          # stand-in review rows at those wavelengths
    st, _, _, _ = m.apply_paddle_only_rulings(recs, rev, [], str(tmp_path))
    assert recs[0]["row_y_px300"] == 1234 and recs[1]["row_y_px300"] == 777 and st["row_y_filled"] == 1


def test_two_new_line_rulings_for_one_printed_row_collapse_to_one(tmp_path):
    recs = _unconfirmed_recs([1, 1])
    frag = {"element": "Calcium", "symbol": "Ca", "page": 1, "panel": 0, "y": 140, "raw": "4001.40 II"}
    hdr = PO_HDR.rstrip("\n") + "\tfragment_y\n"
    rows = (_po_row(item="fragment", pdf_page=1, panel=0, outcome="new_line", row_y_px300=140, wavelength_A="4001.40",
                    spectrum="II", evidence_note="2nd component").rstrip("\n") + "\t140\n"
            + _po_row(item="paddle_only", pdf_page=1, panel=0, paddle_wavelength_A="4001.40", outcome="new_line",
                      row_y_px300=140, wavelength_A="4001.40", spectrum="II", evidence_note="same row").rstrip("\n") + "\t\n")
    (tmp_path / "paddle_only_rulings_7.tsv").write_text(hdr + rows)
    st, _, _, _ = m.apply_paddle_only_rulings(recs, [], [frag], str(tmp_path))
    assert st["lines_added"] == 2
    idx, _ = m.build_part2_index([])
    new, removed = m.dedupe_lines(recs, idx)
    assert [r["wavelength_A_air_printed"] for r in new].count("4001.40") == 1 and len(removed) == 1


def test_added_line_ids_are_permanent_across_rounds(tmp_path):
    def run(rows):
        recs = _unconfirmed_recs([1, 1, 2])
        (tmp_path / "paddle_only_rulings_1.tsv").write_text(PO_HDR + "".join(rows))
        m.apply_paddle_only_rulings(recs, [], [], str(tmp_path))
        return {r["wavelength_A_air_printed"]: r["line_id"] for r in recs if r["line_id"].startswith("M145-I")}
    late = _po_row(item="paddle_only", pdf_page=2, panel=0, paddle_wavelength_A="4003.50", outcome="new_line",
                   row_y_px300=150, intensity=3, wavelength_A="4003.50", spectrum="I", evidence_note="x")
    early = _po_row(item="paddle_only", pdf_page=1, panel=0, paddle_wavelength_A="4001.50", outcome="new_line",
                    row_y_px300=101, intensity=2, wavelength_A="4001.50", spectrum="I", evidence_note="x")
    assert run([late]) == {"4003.50": "M145-I00001"}
    # a later round adds a line on an EARLIER page: the published id does not move
    assert run([late, early]) == {"4003.50": "M145-I00001", "4001.50": "M145-I00002"}
    assert (tmp_path / "added_line_ids.tsv").read_text().count("M145-I") == 2


def test_a_ruling_keyed_by_a_wavelength_an_earlier_ruling_corrected_still_lands(tmp_path):
    recs = _unconfirmed_recs([1, 1])
    recs[1]["wavelength_A_air_printed"], recs[1]["_wl"] = "9002.00", 9002.0      # the OCR'd (wrong) value
    (tmp_path / "rulings.tsv").write_text(RULING_HDR)
    (tmp_path / "rulings_batch_1.tsv").write_text(
        RULING_HDR + "M145-000002\t1\t9002.00\twavelength_A\t9002.00\t4002.00\tpaddle\tg\ts\tprints 4002.00\n")
    (tmp_path / "rulings_batch_10.tsv").write_text(        # a later round keyed by the corrected value
        RULING_HDR + "M145-000002\t1\t4002.00\te2_lower_cm1\t\t695\tneither\tphase2\ts\tsecond pair\n"
        + "M145-000002\t1\t4002.00\te2_upper_cm1\t\t25683\tneither\tphase2\ts\tsecond pair\n")
    idx, _ = m.build_part2_index([])
    st = m.apply_rulings(recs, idx, str(tmp_path / "rulings.tsv"))
    assert st["unmatched"] == [] and recs[1]["e2_lower_cm1"] == 695 and recs[1]["wavelength_A_air_printed"] == "4002.00"


def test_a_later_reading_clears_an_earlier_unreadable(tmp_path):
    recs = _unconfirmed_recs([1])
    (tmp_path / "rulings.tsv").write_text(RULING_HDR)
    (tmp_path / "rulings_batch_3.tsv").write_text(RULING_HDR + "M145-000001\t1\t4001.00\t-\t\t\tunreadable\tb\ts\tsmudge\n")
    (tmp_path / "rulings_batch_9.tsv").write_text(
        RULING_HDR + "M145-000001\t1\t4001.00\twavelength_A\t4001.00\t4001.30\tneither\ttail\ts\tread at 600 dpi\n")
    idx, _ = m.build_part2_index([])
    m.apply_rulings(recs, idx, str(tmp_path / "rulings.tsv"))
    assert "image_unreadable" not in recs[0]["flags"] and recs[0]["validated"] == "yes"


def test_a_ruling_moves_a_misplaced_row_position(tmp_path):
    recs = _unconfirmed_recs([1])
    (tmp_path / "rulings.tsv").write_text(RULING_HDR)
    (tmp_path / "rulings_batch_4.tsv").write_text(
        RULING_HDR + "M145-000001\t1\t4001.00\trow_y_px300\t101\t168\tneither\tf\ts\tprints at y~168\n")
    idx, _ = m.build_part2_index([])
    st = m.apply_rulings(recs, idx, str(tmp_path / "rulings.tsv"))
    assert st["applied"] == 1 and recs[0]["row_y_px300"] == 168


def test_line_ids_are_permanent_when_the_parser_reads_one_more_row(tmp_path):
    _two_row_tree(tmp_path, RULING_HDR)
    first = {r["wavelength_A_air_printed"]: r["line_id"] for r in m.build_all(str(tmp_path))[0]}
    assert first == {"3933.66": "M145-000001", "3968.47": "M145-000002"}       # the old position numbering
    # the next build reads one more row ABOVE them: their ids must not move
    page = (tmp_path / "ocr" / "p1" / "0002.tsv").read_text().splitlines()
    page.insert(5, "5\t1\t1\t1\t9\t1\t200\t250\t90\t30\t90.0\t50")
    page.insert(6, "5\t1\t1\t1\t9\t2\t450\t250\t90\t30\t90.0\t3900.00")
    page.insert(7, "5\t1\t1\t1\t9\t3\t700\t250\t90\t30\t90.0\tI")
    (tmp_path / "ocr" / "p1" / "0002.tsv").write_text("\n".join(page) + "\n")
    second = {r["wavelength_A_air_printed"]: r["line_id"] for r in m.build_all(str(tmp_path))[0]}
    assert second["3933.66"] == "M145-000001" and second["3968.47"] == "M145-000002"
    assert second.get("3900.00") == "M145-000003"


def test_a_ruling_reaches_a_line_added_in_the_same_build(tmp_path):
    recs = _unconfirmed_recs([1])
    (tmp_path / "paddle_only_rulings_1.tsv").write_text(
        PO_HDR + _po_row(item="paddle_only", pdf_page=1, panel=0, paddle_wavelength_A="4001.50", outcome="new_line",
                         row_y_px300=101, intensity=11, wavelength_A="4001.50", spectrum="I", evidence_note="x"))
    (tmp_path / "rulings.tsv").write_text(RULING_HDR)
    (tmp_path / "rulings_batch_20.tsv").write_text(
        RULING_HDR + "M145-I00001\t1\t4001.50\tflag\t\tdamaged_glyph\tconfirmed\tfinal\ts\tbroken type\n")
    idx, _ = m.build_part2_index([])
    st = m.apply_rulings(recs, idx, str(tmp_path / "rulings.tsv"))
    assert st["unmatched"] == [] and st["deferred_to_added_lines"] == 1
    m.apply_paddle_only_rulings(recs, [], [], str(tmp_path))
    st2 = m.apply_rulings(recs, idx, str(tmp_path / "rulings.tsv"), only_added=True)
    assert st2["unmatched"] == [] and st2["flags_added"] == 1
    m.finalize(recs, idx)
    assert "damaged_glyph" in next(r for r in recs if r["line_id"] == "M145-I00001")["flags"]


def test_spectrum_printed_is_the_page_label_and_the_ocr_text_is_kept():
    recs = []
    for raw, stage in (("Il", "II"), ("I]", "II"), ("II", "II"), ("", m.UNCLASSIFIED), ("HoO", "HoO")):
        recs.append({"spectrum_printed": raw, "ion_stage": stage})
    assert m.canonical_spectrum_labels(recs) == 2
    assert [r["spectrum_printed"] for r in recs] == ["II", "II", "II", "", "HoO"]
    assert [r["spectrum_ocr"] for r in recs] == ["Il", "I]", "II", "", "HoO"]


def test_a_code_restored_from_tesseract_is_held_to_the_legend(tmp_path):
    prelim, idx, pd = _ca_page(tmp_path, [("15", "3933.66", "II", "0", "25414", "S")],
                               "<fcel>15<fcel>3933.66<fcel>II<fcel>0 - 25415<nl>", part2=[])
    assert prelim[0]["validated"] == "no"                     # tesseract's own row fails on the 'S'
    new, _, _ = m.merge_paddle(prelim, idx, pd)
    r = new[0]
    assert r["char_codes"] == "S" and r["intensity_printed"] == "15"   # adopted paddle read, tesseract's letter restored
    m.finalize(new, idx, weighted=True)                       # the final validation holds it to the legend
    assert r["check_c_parse"] == "fail" and r["validated"] != "yes"
