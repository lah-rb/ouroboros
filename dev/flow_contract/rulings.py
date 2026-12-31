"""The writers of every mission field that more than one function writes, with
the lines that write it: the raw material of FIELD_RULINGS.md."""

from __future__ import annotations

import csv
import functools
import textwrap
from dataclasses import dataclass
from pathlib import Path

from dev.flow_contract.fields import REPO
from dev.flow_contract.table import Step, distinct_writes, outside_writes, rewrites


@dataclass(frozen=True)
class Writer:
    file: str
    line: int
    function: str
    kind: str
    snippet: str
    when: str = ""  # "while building", "outside any step", or "" for a step


@functools.cache
def _lines(file: str) -> list[str]:
    return (REPO / file).read_text(encoding="utf-8").splitlines()


def _snippet(file: str, line: int, extra: int = 2) -> str:
    """The write, with the nearest lines above it that are code."""
    lines = _lines(file)
    kept = [lines[line - 1]]
    at = line - 2
    while at >= 0 and len(kept) <= extra:
        text = lines[at].strip()
        if text.startswith(("def ", "async def ")) or '"""' in text:
            break
        if text and not text.startswith("#"):
            kept.insert(0, lines[at])
        at -= 1
    open_brackets = sum(kept[-1].count(c) for c in "([{")
    for more in lines[line : line + 2]:
        if open_brackets <= sum(kept[-1].count(c) for c in ")]}"):
            break
        kept.append(more)
    indent = min(len(k) - len(k.lstrip()) for k in kept)
    return "\n".join(k[indent:] for k in kept)


def shared_fields(steps: dict[tuple[str, str], Step]) -> dict[str, list[Writer]]:
    """Field -> its writers, one entry a function (its first write): the
    steps', then what a step sets again while building, then what no step
    writes."""
    found: dict[str, dict[str, Writer]] = {}
    for when, writes in (
        ("", distinct_writes(steps)),
        ("while building", rewrites(steps)),
        ("outside any step", outside_writes(steps)),
    ):
        for write in sorted(writes, key=lambda w: (w.path, w.where)):
            file, _, line = write.where.rpartition(":")
            by_function = found.setdefault(write.path, {})
            if write.function not in by_function:
                snippet = _snippet(file, int(line))
                by_function[write.function] = Writer(
                    file, int(line), write.function, write.kind, snippet, when
                )
    return {p: list(w.values()) for p, w in found.items() if len(w) > 1}


HEAD = """# Fields with more than one writer: proposed rulings

For the operator's approval (Q11). Each entry has a proposed ruling, why, and every function that writes the field with
the lines that do it. Fields whose writers disagree come first; the rest is agreement written down. The rulings are in
`rulings.tsv`; the snippets are read from the source by `python -m dev.flow_contract rulings`, at the commit this file
was made on.

Kinds of ruling: `owner` (one function writes it, others ask it to), `append`, `count` (only up), `widen` (never goes
back), `transition` (a named set of changes), `latest` (the last write stands).

"Writers" are functions; a function that writes a field at several places is shown at the first. A write through
`archive_overflow` is the archive moving old entries to a file. "While building" means that a step sets the field again on
a record it has made and not saved yet. "Outside any step" is the loop, the archive, the store and the command line.
"""


def verdicts() -> list[dict[str, str]]:
    """rulings.tsv, disagreements first, in the file's order."""
    with Path(__file__).with_name("rulings.tsv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def render(steps: dict[tuple[str, str], Step]) -> str:
    """FIELD_RULINGS.md. A field without a ruling, or a ruling without its
    field, fails: the code it was about has changed."""
    found = shared_fields(steps)
    rows = verdicts()
    named = {r["field"] for r in rows}
    if named != set(found):
        raise SystemExit(f"rulings.tsv and the scan differ on {named ^ set(found)}")
    out = [
        HEAD,
        "## Overview\n",
        "| field | writers | proposed ruling |",
        "|---|---|---|",
    ]
    for row in rows:
        mark = " **(disagree)**" if row["disagree"] == "yes" else ""
        writers = len(found[row["field"]])
        out.append(f"| `{row['field']}`{mark} | {writers} | {row['ruling']} |")
    for title, kind in (("Writers disagree", "yes"), ("Writers agree", "no")):
        out.append(f"\n## {title}")
        for row in rows:
            if row["disagree"] != kind:
                continue
            note = textwrap.fill(row["note"], 120)
            out.append(f"\n### `{row['field']}`\n\n**{row['ruling']}**\n\n{note}\n")
            for w in found[row["field"]]:
                when = f" ({w.when})" if w.when else ""
                out.append(f"- `{w.function}`, `{w.file}:{w.line}`{when}\n")
                body = w.snippet.replace("\n", "\n  ")
                out.append(f"  ```python\n  {body}\n  ```\n")
    return "\n".join(line.rstrip() for line in "\n".join(out).split("\n")) + "\n"
