"""Host-tool commands that call a paid model do so only with --spend (tools/spend.py).

Without it each prints what it would call and how many calls, and stops; --apply
still means only "book the results".
"""

from __future__ import annotations

import tools.ocr_loop_fallback as F
import tools.translation_rebank as TR

# Each command's own no-spend test sits with its tool's tests:
# test_ocr_loop_quarantine.py (denial-check), test_translation_gap_fill.py
# (fill-gaps), test_cjk_injection.py (vision).


def test_the_flag_parses_before_or_after_the_command_and_defaults_off():
    assert F.parse_args(["restore", "--keys", "a"]).spend is False
    assert F.parse_args(["restore", "--keys", "a", "--spend"]).spend is True
    assert F.parse_args(["--spend", "repair"]).spend is True
    assert F.parse_args(["denial-check"]).spend is False
    assert TR.fill_gaps_parser().parse_args([]).spend is False
