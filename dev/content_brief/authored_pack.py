"""The blind reading pack of the authored files, and the count of its verdicts.

Two questions. An AUDIT sets a file against its own design and counts where they
disagree. A PAIR sets the data of two arrangements of one cell side by side. The designs
of a cell do not have the same data files (one file in one, four in another), so a pair
is of all the data files of an arrangement, never of single files.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from statistics import mean

from dev.content_brief.authored import (
    Arrangement,
    AuthoredReading,
    AuthoredStore,
    read_files,
)
from dev.content_brief.judge_pack import (
    Kind,
    Verdict,
    checked_paths,
    mean_interval,
    read_pack,
    sign_test,
    wilson,
    write_items,
)
from dev.content_brief.routes import Cell, NotAskable, RouteError, Store, design_text
from dev.content_brief.texts import JUDGE_FILE_AUDIT, JUDGE_FILE_RICHNESS


class FilePlace(str, Enum):
    IDENTIFIER = "identifier"
    MECHANIC = "mechanic"
    NUMBER = "number"
    NAME = "name"


#: Each read as the first arrangement against the second.
PAIRS = (
    *((a, Arrangement.TODAY) for a in Arrangement if a is not Arrangement.TODAY),
    (Arrangement.ROUTE_B_FRAMED, Arrangement.ROUTE_B),
    (Arrangement.ROUTE_B_FRAMED, Arrangement.ROUTE_A),
)


def _shown(files: dict[str, str]) -> str:
    """Files as a judge reads them. The fence is longer than any the content has."""
    return "\n\n".join(
        f"File: {name}\n``````\n{content.strip()}\n``````"
        for name, content in files.items()
    )


def _cell_items(
    cell: Cell,
    objective: str,
    readings: dict[Arrangement, AuthoredReading],
    audit_cells: bool,
    rng: random.Random,
) -> list[tuple[dict, str, dict]]:
    items = []
    where = {"label": cell.label, "objective": cell.objective, "sample": cell.sample}
    for arrangement, reading in readings.items():
        single = [{name: content} for name, content in reading.files.items()]
        for files in [reading.files] if audit_cells else single:
            entry = {
                "kind": Kind.AUDIT.value,
                **where,
                "arm": arrangement.value,
                "files": list(files),
            }
            texts = {
                "OBJECTIVE": objective,
                "DESIGN": design_text(reading.arranged.mission.architecture),
                "FILES": _shown(files),
            }
            items.append((entry, JUDGE_FILE_AUDIT, texts))
    for pair in PAIRS:
        if any(a not in readings or readings[a].missing for a in pair):
            continue
        first, second = rng.sample(pair, 2)
        entry = {
            "kind": Kind.RICHNESS.value,
            **where,
            "sides": {"1": first.value, "2": second.value},
        }
        texts = {
            "OBJECTIVE": objective,
            "FIRST": _shown(readings[first].files),
            "SECOND": _shown(readings[second].files),
        }
        items.append((entry, JUDGE_FILE_RICHNESS, texts))
    return items


async def write_pack(
    source: Store,
    store: AuthoredStore,
    pack: Path,
    key: Path,
    seed: int,
    audit_cells: bool = False,
    arrangements: Sequence[Arrangement] = tuple(Arrangement),
) -> str:
    """Write every audit and every pair of the ``arrangements``. An arrangement with no file, and a file that
    was not written, are listed in the key and in the text returned. An arrangement that
    lacks one of its files is still audited on the others, and is not paired: the reader
    of a pair could not know that a file is missing."""
    pack, key = checked_paths(pack, key)
    rng = random.Random(seed)
    items, left_out = [], []
    for cell in store.cells():
        readings = {}
        for arrangement in arrangements:

            def leave_out(why: str) -> None:
                left_out.append(
                    {
                        "label": cell.label,
                        "cell": str(cell),
                        "arm": arrangement.value,
                        "why": why,
                    }
                )

            try:
                reading = await read_files(source, store, cell, arrangement)
            except NotAskable as e:
                leave_out(str(e))
                continue
            for file, why in reading.missing.items():
                leave_out(f"{file}: {why}")
            if reading.files:
                readings[arrangement] = reading
        items += _cell_items(
            cell, source.objective(cell.objective), readings, audit_cells, rng
        )
    if not items:
        raise RouteError("no file can be judged")
    return write_items(pack, key, seed, rng, items, left_out)


# ── tally ─────────────────────────────────────────────────────────────


def _audit_table(audits: dict[tuple, dict[tuple, Counter]], files: Counter) -> str:
    lines = [
        "INCONSISTENCIES of the written files with their own design, a sample's files "
        "added up: lower is better"
    ]
    for (label, arrangement), cells in audits.items():
        m, low, high = mean_interval([c.total() for c in cells.values()])
        kinds = ", ".join(
            f"{k.value} {mean(c[k] for c in cells.values()):.2f}" for k in FilePlace
        )
        lines.append(
            f"{label}  {arrangement.value:14} {m:5.2f} ({low:.2f} to {high:.2f};"
            f" {len(cells)} samples, {files[label, arrangement]} files): {kinds}"
        )
        today = audits.get((label, Arrangement.TODAY), {})
        shared = sorted(set(cells) & set(today))
        if arrangement is not Arrangement.TODAY and shared:
            m, low, high = mean_interval(
                [cells[c].total() - today[c].total() for c in shared]
            )
            lines.append(
                f"{'':{len(label)}}  {'':14} minus today, same samples: {m:+.2f}"
                f" ({low:+.2f} to {high:+.2f}, n = {len(shared)})"
            )
    return "\n".join(lines)


def _richness_table(won: dict[tuple, Counter]) -> str:
    lines = [
        "RICHER AND MORE ENGAGING content, share of the decided pairs that the first one "
        "won: higher is better for the first"
    ]
    for (label, first, second), c in won.items():
        wins, decided = c["win"], c["win"] + c["loss"]
        head = f"{label}  {first.value} over {second.value}: "
        counts = f"{wins} of {decided} decided, {c.total()} judged, {c['level']} level"
        if not decided:
            lines.append(f"{head}no pair decided ({counts})")
            continue
        low, high = wilson(wins, decided)
        lines.append(
            f"{head}{wins / decided:.0%} ({counts}; 95 % Wilson {low:.0%} to"
            f" {high:.0%}, sign test p = {sign_test(wins, c['loss']):.3f})"
        )
    return "\n".join(lines)


def tally(key_path: Path, directory: Path) -> str:
    key, verdicts = read_pack(key_path, directory, FilePlace)
    order = {frozenset(a.value for a in pair): pair for pair in PAIRS}
    audits: dict[tuple, dict[tuple, Counter]] = defaultdict(dict)
    files: Counter = Counter()
    won: dict[tuple, Counter] = defaultdict(Counter)
    for e in key["items"]:
        verdict = verdicts[e["id"]]
        if e["kind"] == Kind.AUDIT.value:
            of = (e["label"], Arrangement(e["arm"]))
            cell = (e["objective"], e["sample"])
            audits[of][cell] = audits[of].get(cell, Counter()) + verdict
            files[of] += len(e["files"])
            continue
        first, second = order[frozenset(e["sides"].values())]
        if verdict is Verdict.LEVEL:
            result = "level"
        else:
            result = "win" if e["sides"][verdict.value] == first.value else "loss"
        won[e["label"], first, second][result] += 1

    rank = {a: n for n, a in enumerate(Arrangement)}
    audits = dict(sorted(audits.items(), key=lambda i: (i[0][0], rank[i[0][1]])))
    pair_rank = {pair: n for n, pair in enumerate(PAIRS)}
    won = dict(sorted(won.items(), key=lambda i: (i[0][0], pair_rank[i[0][1:]])))
    parts = [_audit_table(audits, files), _richness_table(won)]
    left_out = [
        f"left out: {x['cell']} {x['arm']}: {x['why']}" for x in key["left_out"]
    ]
    return "\n\n".join([*parts, *(["\n".join(left_out)] if left_out else [])])
