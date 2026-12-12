"""The intake fetch list's format: the one writer of an item and the one parser.

A fetch list (tools/manual_intake.py export; <corpus>/manual_intake/lists/) is
markdown the operator works through and may mark up. Each item is two lines:

    12. [Title of the paper](https://scholar.google.com/...)
       authors · year · venue · doi · scores · `paper_key`

parse_list reads (position, paper_key) back in list order, for the intake
(manual_intake ingest) and the browser fetcher (browser_fetch.py, which runs
in its own venv: this module is standard library only).
"""

from __future__ import annotations

import re
from pathlib import Path

#: An item line: "N. [" at the start, tolerant of leading spaces and of the
#: operator marking the item up (**25. [..**, ~~25. [..~~, _25. [.._). A
#: numbered line without the "[" of the title link is prose, not an item.
ITEM_RE = re.compile(r"^\s*[*_~]*\s*(\d+)\.\s+[*_~]*\[")
#: The item's key: the backquoted word that ends a line after the item line.
KEY_RE = re.compile(r"`([^`]+)`\s*$")


def item_lines(pos: int, title: str, url: str, detail: str, key: str) -> list[str]:
    """The two lines of item `pos`: what parse_list reads back as (pos, key)."""
    return [f"{pos}. [{title}]({url})", f"   {detail} · `{key}`"]


def parse_list(path: Path) -> list[tuple[int, str]]:
    """[(position, paper_key)] in list order: each item line's position with
    the first key that ends a line after it (lines before any item, and an
    item whose key never comes, are skipped)."""
    items, pos = [], None
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = ITEM_RE.match(line)
            if m:
                pos = int(m.group(1))
                continue
            if pos is not None:
                k = KEY_RE.search(line.rstrip())
                if k:
                    items.append((pos, k.group(1)))
                    pos = None
    return items
