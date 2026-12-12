"""llm_json.decode_braced: strict decoding of a reply's {...} span."""

from __future__ import annotations

from agent.llm_json import decode_braced


def test_the_span_decodes_or_none():
    assert decode_braced('verdict: {"a": [1, 2]} done') == {"a": [1, 2]}
    assert decode_braced("no braces") is None
    assert decode_braced("{not json}") is None
    assert decode_braced(None) is None  # type: ignore[arg-type]


def test_strict_false_admits_raw_control_characters():
    text = '{"old": "a\tb"}'
    assert decode_braced(text) is None
    assert decode_braced(text, strict=False) == {"old": "a\tb"}


def test_a_named_repair_is_tried_after_the_raw_span():
    broken = '{"places": [{"edits": [1]}], "fixable": true}'.replace("[1]}]", "[1]}]}]")
    repair = (r'\]\s*\}\s*\]\s*,\s*"fixable"', '], "fixable"')
    assert decode_braced(broken) is None
    assert decode_braced(broken, repairs=(repair,)) is not None
