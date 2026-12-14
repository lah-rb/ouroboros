"""The intake fetch list has one writer of an item and one parser (tools/fetch_list.py), shared by the intake
(manual_intake) and the browser fetcher (browser_fetch, its own venv: the module is stdlib only).

The browser fetcher had its own parser that took any "N. " line as an item. The one parser's cases, each
pinned here: operator mark-up and indentation around an item line are tolerated; a numbered line without the
title link's "[" is prose, not an item.
"""

from __future__ import annotations

from tools import fetch_list


def _parse(tmp_path, text: str):
    p = tmp_path / "fetch.md"
    p.write_text(text, encoding="utf-8")
    return fetch_list.parse_list(p)


def test_the_writer_and_the_parser_agree(tmp_path):
    lines = ["# Fetch list", ""]
    for pos, key in ((1, "doi_10.1_a"), (2, "s2_abc")):
        lines += fetch_list.item_lines(
            pos, f"Title {pos}", "https://scholar.example", "A · 2020 · J", key
        )
        lines.append("")
    assert _parse(tmp_path, "\n".join(lines)) == [(1, "doi_10.1_a"), (2, "s2_abc")]


def test_marked_up_and_indented_items_are_read(tmp_path):
    text = (
        "**25. [Done one](u)**\n   meta · `k25`\n"
        "~~26. [Struck](u)~~\n   meta · `k26`\n"
        "  27. [Indented](u)\n   meta · `k27`\n"
    )
    assert _parse(tmp_path, text) == [(25, "k25"), (26, "k26"), (27, "k27")]


def test_a_numbered_prose_line_is_not_an_item(tmp_path):
    text = (
        "3. Fetch these before Friday\n   see `notes`\n4. [Real](u)\n   meta · `k4`\n"
        "| 1 | PDF | host |\n"  # a table row of the list's own legend
    )
    assert _parse(tmp_path, text) == [(4, "k4")]


def test_the_browser_fetcher_reads_lists_with_the_same_function():
    import tools.browser_fetch as bf
    import tools.manual_intake as mi

    assert bf.parse_list is mi.parse_list is fetch_list.parse_list
