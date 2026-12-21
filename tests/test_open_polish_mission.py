"""The open polish mission (missions/game_challenge_tier_polish_open.yaml, 2026-12-20).

It exists for one run the operator asked for: the tier brief with the polish
entry bound out of reach (the run gives `--top-phase polish`), to see how many
consumer sessions the polish persona turns into useful work. The artifact is read against the
tier brief, so the brief must stay the tier mission's, byte for byte.
"""

from __future__ import annotations

import re
from pathlib import Path

from agent.flow_sets import TOP_PHASES
from agent.mission_config import load_mission_config

ROOT = Path(__file__).resolve().parents[1]


def _objective(text: str) -> str:
    m = re.search(r"^objective: >\n(.*?)\n\w", text, re.S | re.M)
    assert m, "objective block not found"
    return m.group(1)


def _settings(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        if re.match(r"^[a-z_]+:\s", line) and not line.startswith("objective:"):
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip()
    return out


def test_open_polish_mission_differs_only_in_its_polish_bound():
    base = (ROOT / "missions" / "game_challenge_tier.yaml").read_text()
    open_ = (ROOT / "missions" / "game_challenge_tier_polish_open.yaml").read_text()

    assert _objective(base) == _objective(open_), "the brief has drifted"
    b, o = _settings(base), _settings(open_)
    diff = {k for k in set(b) | set(o) if b.get(k) != o.get(k)}
    assert diff == {"polish_max_entries"}, diff


def test_open_polish_mission_loads_with_its_bound_out_of_reach():
    config = load_mission_config("game_challenge_tier_polish_open")

    assert "polish" in TOP_PHASES
    assert config.polish_max_entries == 1000
    assert config.run_until == "completed"
