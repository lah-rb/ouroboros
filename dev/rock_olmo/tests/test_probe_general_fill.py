"""probe_general_fill: blank extraction, windows, the 1-shot prompt shape and the bounded score (no model)."""

from __future__ import annotations

import probe_general_fill as G

MD = "# Title\n\nSome text with `code` here.\n\n| a | b |\n|---|---|\n| x1 | y1 |\n| x2 | y2 |\n\n- first item here\n- [Link](https://example.org)\n"
XML = '<root>\n  <key name="alpha" type="as">\n    <summary>Short text</summary>\n  </key>\n</root>\n'


def _texts(text, kind):
    return [text[s:e] for s, e in G.candidates(text, kind)]


def test_candidates_find_each_blank_kind():
    assert _texts(XML, "x_attr") == ["alpha", "as"]
    assert _texts(XML, "x_text") == ["Short text"]
    assert _texts(XML, "x_close") == ["</key>", "</root>"]
    assert _texts(XML, "x_line") == ["<summary>Short text</summary>"]
    assert _texts(MD, "m_cell") == ["x1", "y1", "x2", "y2"]  # body cells only, never the header
    assert _texts(MD, "m_head") == ["Title"]
    assert _texts(MD, "m_code") == ["code"]
    assert _texts(MD, "m_link") == ["https://example.org"]
    assert "first item here" in _texts(MD, "m_item")


def test_window_cuts_back_to_whole_lines():
    text = "line one\nline two\nTARGET rest\nline four\nline five"
    s = text.index("TARGET")
    pre, suf = G.window(text, s, s + 6, 12, 14)
    assert pre == "line two\n" and suf == " rest"


def test_one_shot_prompt_is_a_whole_fim_document_then_the_target():
    it = {"prefix": "P", "suffix": "S", "answer": "M", "example": {"prefix": "p", "answer": "m", "suffix": "s"}}
    assert G.prompt(it, "psm", 0) == "<|fim_prefix|>P<|fim_suffix|>S<|fim_middle|>"
    assert G.prompt(it, "psm", 1) == "<|fim_prefix|>p<|fim_suffix|>s<|fim_middle|>m<|endoftext|><|fim_prefix|>P<|fim_suffix|>S<|fim_middle|>"


def test_bounded_means_the_answer_then_the_suffix_boundary():
    it = {"kind": "x_attr", "answer": "as", "suffix": '">\n  <default>'}
    assert G.judge(it, 'as">\n  <default', False)["bounded"]
    assert not G.judge(it, "ass", False)["bounded"]  # a longer token is not the answer
    assert G.judge(it, "as", True)["exact"] and G.judge(it, "as", True)["bounded"]
    line = {"kind": "x_line", "answer": "<a>b</a>", "suffix": "\n<c/>"}
    j = G.judge(line, "<a>b</a>\n<c/>", False)
    assert j["bounded"] and j["valid"]
