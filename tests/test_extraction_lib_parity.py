"""The OCR tool's verdict measures (tools/pdf_extract/extraction_lib.py, stdlib only,
loaded by the tools' own venvs) equal the agent's gate, value for value."""

from __future__ import annotations

import importlib.util
import os
import sys

_LIB = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tools",
    "pdf_extract",
    "extraction_lib.py",
)
_spec = importlib.util.spec_from_file_location("_extraction_lib_parity", _LIB)
X = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = X
_spec.loader.exec_module(X)

_TEXT = (
    "Raman 1085 cm-1 at 532.5 nm, 3 bands; Кварц 12; 石英 464; 석영; κ 2.1e-3 "
    + " ".join(["loop unit here"] * 120)
)


def test_the_gate_thresholds_are_the_agents():
    from agent.actions import extraction_actions as ea

    assert X.MIN_NUMERIC_RATE == ea.MIN_NUMERIC_RATE
    assert X.MIN_SPAN_RATE == ea.MIN_SPAN_RATE
    assert X.MAX_REPEAT_WORDS == ea.MAX_REPEAT_WORDS
    assert X.TRUNCATED_FRACTION == ea._TRUNCATED_FRACTION
    for first, last in (("1", "12"), ("e015", "e020"), ("10", "5"), ("", "3")):
        rec = {"first_page": first, "last_page": last}
        assert X.expected_page_extent(rec) == ea.expected_page_extent(rec)


def test_the_measures_are_the_agents():
    from agent.actions import curation_actions as ca
    from agent.actions import extraction_actions as ea
    from agent.actions import translation_actions as ta

    assert X.NUM_RE.pattern == ca._NUM_RE.pattern == ta._NUM_RE.pattern
    assert X.norm(_TEXT) == ca._norm(_TEXT)
    assert X.script_profile(_TEXT) == ea.markdown_script_profile(_TEXT)
    assert X.collapse_degenerate_runs(_TEXT, limit=40) == ea.collapse_degenerate_runs(
        _TEXT, limit=40
    )
