"""probe_whitespace (2026-11-01): the beautified prompt is the same xml4 document with whitespace between elements, the
blank where it was; stripping that whitespace gives the terse document back."""

from __future__ import annotations

import probe_whitespace as pw
import schema_check as sc

PRE = '<sample num="2">\n<raman raw="true" resolution_cm1="1"><band rel="16">1 5 5</band><band rel="100">1 0 8 6</band></raman>\n<phase>'
SUF = "</phase>\n</sample>"
MID = '<raman><band rel="16">1 5 5</band></raman>'


def test_nested_indents_each_level_and_keeps_the_blank_in_place():
    p, q = pw.beautify(PRE, SUF, "  ")
    assert p == '<sample num="2">\n  <raman raw="true" resolution_cm1="1">\n    <band rel="16">1 5 5</band>\n    <band rel="100">1 0 8 6</band>\n  </raman>\n  <phase>'
    assert q == "\n  </phase>\n</sample>"
    assert sc.check(p + MID + q, "xml4")[0] == "valid"
    assert pw.terse(p + MID + q) == pw.terse(PRE + MID + SUF)


def test_lines_is_one_element_a_line_without_indentation():
    p, q = pw.beautify(PRE, SUF, "")
    assert p.count("\n") == 5 and "  " not in p and q == "\n</phase>\n</sample>"
    assert sc.check(p + MID + q, "xml4")[0] == "valid"
