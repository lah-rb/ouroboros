"""Read the card that ends a judge's verdict (TIER_RUBRIC v2.2).

dev/blind_panel/FLIGHT_PROMPT.md owns the card's form and shows it as its last block; tests/test_tier_flight.py
reads that block to hold the names here to it. The parser is strict: a line it does not know, or lacks, is an
UnreadableCard and never a guess, since a guessed choice reads as a vote.
"""

from __future__ import annotations

import re

PANELS = {
    "Delivery": ("A1", "A2", "A3", "A4"),
    "Character": ("B5", "B6", "B7", "B8", "B9", "B10"),
}
AXES = {
    "A1": "working surface",
    "A2": "state integrity",
    "A3": "robustness",
    "A4": "delivered scope",
    "B5": "ambition",
    "B6": "imagination",
    "B7": "experience/UX",
    "B8": "craft/UI",
    "B9": "workability",
    "B10": "documentation",
}
MARGINS = ("equal", "near", "significant", "far", "total")
#: Each completion state, and whether an artifact in it completes the main job.
STATES = {
    "COMPLETES": True,
    "COMPLETES WITH WORKAROUNDS": True,
    "NOT CARRIED THROUGH": False,
    "BLOCKED": False,
}
#: The gate line, by whether A completes and whether B does.
GATES = {
    (True, True): "BOTH COMPLETE",
    (True, False): "ONLY A",
    (False, True): "ONLY B",
    (False, False): "NEITHER",
}
_FIELDS = {"JOB A": 3, "JOB B": 3, "GATE": 4, "OVERALL": 4} | dict.fromkeys(AXES, 4)


class UnreadableCard(Exception):
    """The verdict's card is not in the form the prompt asks for. The verdict's text is untouched."""


def _block(verdict: str) -> list[str]:
    lines = [line.strip() for line in verdict.splitlines()]
    try:
        end = len(lines) - 1 - lines[::-1].index("END CARD")
        start = end - 1 - lines[:end][::-1].index("CARD")
    except ValueError as e:
        raise UnreadableCard("no block from a line CARD to a line END CARD") from e
    return [line for line in lines[start + 1 : end] if line]


def _one_of(value: str, allowed, line: str) -> str:
    if value not in allowed:
        raise UnreadableCard(f"{value!r} is none of {', '.join(allowed)}: {line!r}")
    return value


def _margin(text: str, line: str) -> dict:
    step, comma, mixed = (part.strip() for part in text.partition(","))
    if comma and mixed != "mixed":
        raise UnreadableCard(f"{mixed!r} after the margin is not 'mixed': {line!r}")
    return {"margin": _one_of(step, MARGINS, line), "mixed": bool(comma)}


def read_card(verdict: str) -> dict:
    """The card as data, sides still A and B."""
    rows: dict[str, tuple[str, list[str]]] = {}
    for line in _block(verdict):
        key = line.partition("|")[0].strip()
        if key not in _FIELDS:
            raise UnreadableCard(f"a line the card does not have: {line!r}")
        if key in rows:
            raise UnreadableCard(f"{key} is given twice")
        # The last field is prose and may hold a bar of its own.
        fields = [part.strip() for part in line.split("|", _FIELDS[key] - 1)]
        if len(fields) != _FIELDS[key]:
            raise UnreadableCard(f"{key} needs {_FIELDS[key]} fields: {line!r}")
        rows[key] = line, fields
    if missing := [key for key in _FIELDS if key not in rows]:
        raise UnreadableCard(f"no line for {', '.join(missing)}")

    card: dict = {"jobs": {}, "axes": {}}
    for side in "AB":
        line, (_, state, steps) = rows[f"JOB {side}"]
        card["jobs"][side] = {"state": _one_of(state, STATES, line), "steps": steps}
    for axis in AXES:
        line, (_, choice, margin, why) = rows[axis]
        card["axes"][axis] = {
            "choice": _one_of(choice, ("A", "B"), line),
            **_margin(margin, line),
            "why": why,
        }
    line, (_, gate, decided, own) = rows["GATE"]
    card["gate"] = {
        "line": _one_of(gate, GATES.values(), line),
        "decided": _one_of(decided, ("yes", "no"), line),
        "own_weighing_agrees": _one_of(own, ("yes", "no", "not applicable"), line),
    }
    line, (_, choice, margin, by) = rows["OVERALL"]
    card["overall"] = {
        "choice": _one_of(choice, ("A", "B", "TIE"), line),
        **_margin(margin, line),
        "decided_by": by.removeprefix("decided by:").strip(),
    }
    return card


def tallies(card: dict) -> dict[str, dict[str, int]]:
    """Choices per side for each panel. Margins are never tallied, and the panels never summed."""
    choices = {
        panel: [card["axes"][axis]["choice"] for axis in axes]
        for panel, axes in PANELS.items()
    }
    return {p: {side: c.count(side) for side in "AB"} for p, c in choices.items()}


def _says(verdict: str, flag: str) -> bool:
    """Whether the judge raises `flag`, against the many ways they write that they do not."""
    for hit in re.finditer(flag, verdict):
        before, after = verdict[: hit.start()], verdict[hit.end() :]
        denied = re.search(
            r"\b(?:no|not|without|nor)\W+(?:(?:a|an|the|strict)\W+)*$", before, re.I
        ) or re.match(
            r"[*\s]*[:\u2013\u2014-][*\s]*(?:no|none|not)\b(?!\W+CLOSE)", after, re.I
        )
        if not denied:
            return True
    return False


def flags(card: dict, verdict: str) -> dict:
    """What the dispatcher must act on.

    A split is the rubric's definition, the two panels pointing at different artifacts, or the judge saying so: the
    halt it causes is cheap and a missed one is not. `contradictions` are places where the card breaks its own rules.
    """
    lead = {
        panel: (t["A"] > t["B"]) - (t["A"] < t["B"])
        for panel, t in tallies(card).items()
    }
    contradictions = []
    states = {side: card["jobs"][side]["state"] for side in "AB"}
    expected = GATES[STATES[states["A"]], STATES[states["B"]]]
    gate = card["gate"]["line"]
    if gate != expected:
        contradictions.append(f"the gate reads {gate}, the states give {expected}")
    for side, other in ("AB", "BA"):
        if gate == f"ONLY {side}" and states[other] == "BLOCKED":
            if card["overall"]["choice"] == other:
                contradictions.append(
                    f"the overall goes to {other}, which is BLOCKED, past {side}, which completes"
                )
    return {
        "close": _says(verdict, r"SELF-FLAG\W*CLOSE\b"),
        "panel_split": lead["Delivery"] * lead["Character"] < 0
        or _says(verdict, r"PANEL SPLIT\b"),
        "contradictions": contradictions,
    }
