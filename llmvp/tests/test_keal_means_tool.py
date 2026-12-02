"""keal_means_check with several KEAL means on a side.

Kippa, 2026-12-02: "Brox or mihela maybe?" (which of two cards stands best
against 404 Glitch's attack) spent a call on each defender KEAL means, three
of its five, after the two card lookups. The tool now takes a side's several
KEAL means at once, as card_lookup gives them, and answers with a total for
each matchup. One KEAL means against one is answered as it always was.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.archetypal_interactions import (  # noqa: E402
    _exec_check,
    calculate_keal_means_total,
)

BROX = [
    {"name": "Crushing Hope", "adaptations": ["Brutal", "Angelic"], "hearts": 1},
    {"name": "Chain Raid", "adaptations": ["Brutal", "Mechanical"], "hearts": 2},
]
MIHELA = [
    {"name": "Thwarting Dagger", "adaptations": ["Cenozoic", "Brutal"], "hearts": 1},
    {"name": "Grotesk Wings", "adaptations": ["Decrepit", "Avian"], "hearts": 1},
]


def _check(**params):
    return json.loads(_exec_check(params))


def test_one_keal_means_against_one_is_answered_as_before():
    got = _check(attacker_types=["Glitch"], defender_types=["Brutal", "Angelic"])
    assert got == calculate_keal_means_total(["Glitch"], ["Brutal", "Angelic"])
    assert set(got) == {"pairs", "total_bonus"}


def test_several_defender_keal_means_in_one_call_as_card_lookup_gives_them():
    defenders = [dict(m, card="Brox The Defiant") for m in BROX] + [
        dict(m, card="Mihela: Cleanser of Fields") for m in MIHELA
    ]
    got = _check(attacker_types=["Glitch"], defender_keal_means=defenders)
    matchups = got["matchups"]
    assert [m["defender"] for m in matchups] == [
        "Brox The Defiant: Crushing Hope",
        "Brox The Defiant: Chain Raid",
        "Mihela: Cleanser of Fields: Thwarting Dagger",
        "Mihela: Cleanser of Fields: Grotesk Wings",
    ]
    assert {m["attacker"] for m in matchups} == {"Glitch"}
    for m, means in zip(matchups, BROX + MIHELA):
        want = calculate_keal_means_total(["Glitch"], means["adaptations"])
        assert m["total_bonus"] == want["total_bonus"]
        assert m["pairs"] == want["pairs"]


def test_every_attacker_keal_means_meets_every_defender_keal_means():
    got = _check(attacker_keal_means=BROX, defender_keal_means=MIHELA)
    assert [(m["attacker"], m["defender"]) for m in got["matchups"]] == [
        ("Crushing Hope", "Thwarting Dagger"),
        ("Crushing Hope", "Grotesk Wings"),
        ("Chain Raid", "Thwarting Dagger"),
        ("Chain Raid", "Grotesk Wings"),
    ]


def test_a_keal_means_without_a_name_is_called_by_its_adaptations():
    got = _check(
        attacker_types=["avian"],
        defender_keal_means=[["angelic"], ["Brutal", "glitch"]],
    )
    assert [m["defender"] for m in got["matchups"]] == ["Angelic", "Brutal-Glitch"]
    assert got["matchups"][0]["attacker"] == "Avian"


def test_what_cannot_be_read_is_refused_with_the_way_to_ask():
    assert "defender_keal_means" in _check(attacker_types=["Glitch"])["error"]
    assert (
        "must be arrays"
        in _check(attacker_types="Glitch", defender_types=["Avian"])["error"]
    )
    assert (
        "adaptations"
        in _check(
            attacker_types=["Glitch"], defender_keal_means=[{"name": "Crushing Hope"}]
        )["error"]
    )
    assert (
        "non-empty"
        in _check(attacker_types=["Glitch"], defender_keal_means=[])["error"]
    )
    # a motive among the adaptations still names the tool for motives
    assert (
        "motive_check"
        in _check(
            attacker_types=["Glitch"],
            defender_keal_means=[{"name": "X", "adaptations": ["Duty"]}],
        )["error"]
    )
