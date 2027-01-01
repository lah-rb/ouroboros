"""How long the route is that a stored test's guidance names (routes.json)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

ROUTES = Path(__file__).with_name("routes.json")


class Kind(str, Enum):
    """Whether a harness could type the route as it stands."""

    #: A fixed list of commands from the start of the program.
    COMPLETE = "complete"
    #: It has a repeat with no number in it.
    LOOPS = "loops"
    #: It names a place to reach or a state to have, and not how.
    GAPS = "gaps"


@dataclass(frozen=True)
class Route:
    commands: int
    kind: Kind


def read(path: Path = ROUTES) -> dict[tuple[str, int], Route]:
    """The routes by the (run_id, cycle) of their stored test."""
    rows = json.loads(path.read_text())["routes"]
    return {(run, cycle): Route(n, Kind(kind)) for run, cycle, n, kind in rows}
