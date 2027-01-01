"""The cost table of a tally: what a re-test spent, and how much of it on the way."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from statistics import median

from dev.guidance_replay.replay import Arm
from dev.guidance_replay.routes import Kind
from dev.guidance_replay.walk import commands

#: A measure of one answered run; None when the run has no such figure.
Measure = Callable[[dict], float | None]
LABEL, CELL, GAP = 44, 18, 30

#: The arms set side by side, the first against the second.
PAIRS = (
    (Arm.GUIDED, Arm.UNGUIDED),
    (Arm.REUSED, Arm.UNGUIDED),
    (Arm.REUSED, Arm.GUIDED),
    (Arm.LOW_EFFORT, Arm.UNGUIDED),
)


def _arrived(a: dict) -> bool:
    return a["arrived_at"] is not None


def _way(a: dict) -> list[dict]:
    """The turns up to the one the session arrived at, which is the last of them."""
    return a["turns"][: a["arrived_at"] + 1]


def _written(turns: Sequence[dict]) -> int:
    return sum(t["written"] for t in turns)


def _seconds(turns: Sequence[dict]) -> float:
    return (turns[-1]["ended"] - turns[0]["started"]) / 1000


def _session_written(a: dict) -> int:
    return _written(a["turns"]) + a["walk"]["closing"]["written"]


def _session_seconds(a: dict) -> float:
    return _seconds(a["turns"]) + a["walk"]["closing"]["seconds"]


TO_ARRIVAL: list[tuple[str, Measure]] = [
    ("turns", lambda a: len(_way(a))),
    ("commands typed into the program", lambda a: commands(_way(a))),
    ("tokens written", lambda a: _written(_way(a))),
    ("seconds", lambda a: _seconds(_way(a))),
]
WHOLE_SESSION: list[tuple[str, Measure]] = [
    ("turns", lambda a: len(a["turns"])),
    ("commands typed into the program", lambda a: commands(a["turns"])),
    ("tokens written", _session_written),
    ("seconds", _session_seconds),
]
SHARES: list[tuple[str, Measure]] = [
    (
        "per cent of its tokens",
        lambda a: 100 * _written(_way(a)) / max(1, _session_written(a)),
    ),
    (
        "per cent of its seconds",
        lambda a: 100 * _seconds(_way(a)) / max(0.001, _session_seconds(a)),
    ),
]


def _phase(name: str) -> list[tuple[str, Measure]]:
    return [
        ("tokens written", lambda a: a["walk"][name]["written"]),
        ("seconds", lambda a: a["walk"][name]["seconds"]),
    ]


def _shown(value: float) -> str:
    """One decimal for a broken number under ten, none otherwise."""
    return f"{value:,.1f}" if value % 1 and abs(value) < 10 else f"{value:,.0f}"


def _cell(values: Sequence[float]) -> str:
    return f"{_shown(median(values))} (n {len(values)})" if values else "none"


def _gap(first: dict[str, float], second: dict[str, float]) -> str:
    """The median of first less second over the cases that have both."""
    gaps = [first[case] - second[case] for case in first if case in second]
    if not gaps:
        return "no pair"
    gap = median(gaps)
    return (
        f"{'-' if gap < 0 else '+'}{_shown(abs(gap))} (n {len(gaps)}, "
        f"less in {sum(g < 0 for g in gaps)})"
    )


def _rows(answers: Sequence[dict], measures: list[tuple[str, Measure]]) -> list[str]:
    """Each measure's median by arm, and the arms of ``answers`` against each other."""
    lines = []
    for name, measure in measures:
        of = {
            arm: {a["case"]: measure(a) for a in answers if a["arm"] == arm.value}
            for arm in Arm
        }
        cells = "".join(f"{_cell(list(got.values())):{CELL}}" for got in of.values())
        gaps = "".join(f"{_gap(of[a], of[b]):{GAP}}" for a, b in PAIRS)
        lines.append(f"  {name:{LABEL - 2}}{cells}{gaps}".rstrip())
    return lines


def _by_charter(arrived: Sequence[dict]) -> list[str]:
    """The reused arm's way to the behaviour, split by what its charter was written
    from."""
    reused = [a for a in arrived if a["arm"] == Arm.REUSED.value]
    split = [[a for a in reused if a["previous"]["guided"] is g] for g in (True, False)]
    if not reused:
        return []
    return [
        "",
        "REUSED SESSIONS THAT ARRIVED, to the turn of arrival, by their charter",
        f"  {'':{LABEL - 2}}{'had guidance':{CELL}}had none",
        *(
            f"  {name:{LABEL - 2}}"
            + "".join(f"{_cell([measure(a) for a in got]):{CELL}}" for got in split)
            for name, measure in TO_ARRIVAL
        ),
    ]


def _routes(arrived: Sequence[dict]) -> list[str]:
    """The commands a harness would type beside the turns the testers took."""
    lines = [
        "THE ROUTE THE GUIDANCE NAMES beside the turns to get there (complete: a harness "
        "could type it as it stands; loops: has a repeat without a number; gaps: names a "
        "place or a state, and not how)",
        f"  {'':{LABEL - 2}}{'commands named':{CELL}}"
        + "".join(f"{arm.value + ' turns':{CELL}}" for arm in Arm),
    ]
    for kind in Kind:
        got = [a for a in arrived if a["route"] and a["route"]["kind"] == kind.value]
        named = {a["case"]: a["route"]["commands"] for a in got}
        if not named:
            continue
        cells = [
            _cell([len(_way(a)) for a in got if a["arm"] == arm.value]) for arm in Arm
        ]
        lines.append(
            f"  {kind.value:{LABEL - 2}}{_shown(median(named.values())):{CELL}}"
            + "".join(f"{cell:{CELL}}" for cell in cells)
        )
    return lines


def _at_speeds(
    what: str, answers: Sequence[dict], measure: Measure, tps: Sequence[int]
) -> str:
    middles = {
        arm: [measure(a) for a in answers if a["arm"] == arm.value] for arm in Arm
    }
    speeds = [
        f"at {speed} tokens a second: "
        + ", ".join(
            f"{median(values) / speed / 60:,.1f} min {arm.value}"
            for arm, values in middles.items()
            if values
        )
        for speed in tps
    ]
    return f"{what}, writing only: " + "; ".join(speeds)


def table(answers: Sequence[dict], tps: Sequence[int]) -> str:
    """The cost of every session whose records could be read, all cases together."""
    read = [a for a in answers if a["turns"]]
    arrived = [a for a in read if _arrived(a)]
    missed = [a for a in read if not _arrived(a)]
    lines = [
        "WHAT A RE-TEST COST: medians, lower is better in every row; n counts sessions. The "
        "last columns are of the cases that have both arms: the first less the "
        "second (- means the first was cheaper), and in how many it was",
        f"{'':{LABEL}}"
        + "".join(f"{arm.value:{CELL}}" for arm in Arm)
        + "".join(f"{f'{a.value} - {b.value}':{GAP}}" for a, b in PAIRS),
        "to plan the test, before the tester's first turn (the charter); all sessions",
        *_rows(read, _phase("planning")),
        "SESSIONS THAT ARRIVED, from the first turn to the turn of arrival",
        *_rows(arrived, TO_ARRIVAL),
        "SESSIONS THAT ARRIVED, the whole session",
        *_rows(arrived, WHOLE_SESSION),
        "SESSIONS THAT ARRIVED, the share of the session spent getting there",
        *_rows(arrived, SHARES),
        "SESSIONS THAT DID NOT ARRIVE, the whole session",
        *_rows(missed, WHOLE_SESSION),
        "to judge the session, after it; all sessions",
        *_rows(read, _phase("judging")),
        *_by_charter(arrived),
        "",
        *_routes(arrived),
    ]
    if tps:
        walk = _at_speeds(
            "the walk to the behaviour", arrived, lambda a: _written(_way(a)), tps
        )
        plan = _at_speeds(
            "the planning before it",
            read,
            lambda a: a["walk"]["planning"]["written"],
            tps,
        )
        lines += ["", walk, plan]
    if len(read) < len(answers):
        lines.append(
            f"{len(answers) - len(read)} sessions are not priced: no turn, or records "
            "that do not fit the transcript"
        )
    return "\n".join(lines)
