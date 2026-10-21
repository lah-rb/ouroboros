"""§23f: the labeled full LIBS form in records, the measured form in task rows, lines -> elements."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import corpus_xml as cx  # noqa: E402

GROUPS = [
    {"element": "Ca", "stage": 1, "basis": "boltzmann_lte", "lines": [[422.67, 100.0, False], [430.25, 12.0, False]]},
    {"element": "O", "stage": 1, "basis": "boltzmann_lte", "lines": [[777.19, 100.0, False], [777.42, 71.2, False]]},
    {"element": "U", "stage": 1, "basis": "nist_listed", "lines": [[385.96, 100.0, True], [424.17, 0.6, False]]},
]


def _rec(groups=GROUPS):
    return cx.XmlRecord("Testite", "CaUO4", "", [1000, 500, 400, 300], "532", [422.67, 777.19, 385.96, 777.42], groups)


def test_record_renders_the_labeled_form_and_old_records_do_not_change():
    text = cx.render_record(_rec(), 0, "full")
    assert '<libs temperature_k="10000">' in text
    assert '<element symbol="Ca" stage="I"><line rel="100">422.67</line><line rel="12">430.25</line></element>' in text
    assert '<element symbol="U" stage="I" basis="nist_listed"><line rel="100" ritz="1">385.96</line><line rel="0.6">424.17</line>' in text
    old = cx.render_record(_rec([]), 0, "full")
    assert "<libs><line>422.67</line><line>777.19</line><line>385.96</line><line>777.42</line></libs>" in old


def test_libs_blank_still_cuts_the_inner_block():
    pre, mid, suf = cx.blank(cx.render_record(_rec(), 0, "full"), "libs")
    assert pre.endswith('<libs temperature_k="10000">') and mid.startswith("\n<element") and suf.startswith("</libs>")


def test_measured_form_is_unlabeled_in_wavelength_order():
    block = cx.libs_peaks_block([(777.2, 100.0), (422.7, 100.0), (430.3, 11.6)], 9300)
    assert block == ('<libs temperature_k="9300"><peak rel="100">422.70</peak><peak rel="12">430.30</peak>'
                     '<peak rel="100">777.20</peak></libs>')
    assert "symbol" not in block


def test_lines_to_elements_and_bands_plus_elements_rows():
    rec = _rec()
    t = cx.stripped_record(rec, {"lines"}, "elements", libs_peaks=[(422.67, 100.0)], libs_temperature=8800)
    assert t.startswith(f'<mineral elements="{cx.BLANK}">') and '<libs temperature_k="8800"><peak rel="100">' in t
    assert cx.stripped_answer(rec, "elements") == "Ca O U"
    t2 = cx.stripped_record(rec, {"bands", "elements"}, "name")
    assert t2.startswith(f'<mineral species="{cx.BLANK}" elements="Ca O U">') and "<libs" not in t2


def test_old_facts_name_groups_by_stage_label():
    assert cx.compact_libs([{"stage_label": "Fe II", "lines": [{"nm": 259.94, "rel": 100.0}]}]) == [
        {"element": "Fe", "stage": 2, "basis": "boltzmann_lte", "lines": [[259.94, 100.0, False]]}]
    assert cx.compact_libs([{"lines": [{"nm": 1.0, "rel": 1.0}]}]) == []
