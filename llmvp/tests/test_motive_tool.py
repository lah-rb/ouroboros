"""The motive calculator: what two souls' motives do in a Final Blow.

A model given the motives as a table read the +10 from it, but put a
principal effect on the wrong side where both souls had one, and left one of
the two out. The tool is told who attacks and who defends (see
tools/archetypal_interactions.py); these tests hold it to the sides.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import tools.archetypal_interactions as typing_tools  # noqa: E402
from tools.registry import get_registry  # noqa: E402


def _call(**params) -> dict:
    return json.loads(get_registry().execute("motive_check", params))


def test_the_tool_is_registered_beside_the_adaptation_one():
    names = get_registry().tool_names()
    assert "motive_check" in names and "keal_means_check" in names


def test_nine_motives_in_two_rings_that_never_cross():
    motives = typing_tools.MOTIVES
    assert len(motives) == 9
    # Every motive beats one and is beaten by one, within its own group.
    assert sorted(beats for _, _, beats in motives.values()) == sorted(motives)
    for motive, (group, _, beats) in motives.items():
        assert motives[beats][0] == group, (motive, beats)
    groups = [group for group, _, _ in motives.values()]
    assert groups.count("Spectral") == 3 and groups.count("Practical") == 6
    # Three of each kind of preservation.
    for preserve in ("Society", "Self", "Set"):
        assert [p for _, p, _ in motives.values()].count(preserve) == 3


@pytest.mark.parametrize("attacker", sorted(typing_tools.MOTIVES))
def test_the_bonus_goes_one_way_along_the_arrow(attacker):
    beats = typing_tools.MOTIVES[attacker][2]
    for defender in typing_tools.MOTIVES:
        got = _call(attacker_motive=attacker, defender_motive=defender)
        assert got["attack_roll_bonus"] == (10 if defender == beats else 0)
    # The other way round, the beaten motive gets nothing for attacking.
    back = _call(attacker_motive=beats, defender_motive=attacker)
    assert back["attack_roll_bonus"] == 0
    assert f"{attacker} would add 10 if IT were attacking" in back["bonus_reason"]


def test_a_society_attacker_against_a_set_defender_has_both_effects():
    got = _call(attacker_motive="Duty", defender_motive="Sacrifice")
    assert got["attack_roll_bonus"] == 10
    assert got["effects_that_do_not_count"] == []
    society, set_ = got["effects_that_count"]
    assert "attacking soul's motive, Duty" in society
    assert "defender's first win is nullified" in society
    # Said from the attacker's seat too: a player asks "what if I lose the roll?"
    assert "the first roll the attacker loses does not count" in society
    assert "defending soul's motive, Sacrifice" in set_
    assert "attacker's first win is nullified" in set_
    assert "the first roll the attacker wins does not count" in set_
    assert "BOTH" in got["nullified_first_wins"]
    assert "each side must win a second time" in got["nullified_first_wins"]


def test_the_same_two_motives_the_other_way_round_have_neither_effect():
    """Set is a defender's effect and Society an attacker's: with the Set soul
    attacking the Society soul, neither counts."""
    got = _call(attacker_motive="Sacrifice", defender_motive="Duty")
    assert got["effects_that_count"] == []
    assert len(got["effects_that_do_not_count"]) == 2
    assert "nullified_first_wins" not in got
    attacker, defender = got["effects_that_do_not_count"]
    assert "a defender's" in attacker and "while Sacrifice is attacking" in attacker
    assert "an attacker's" in defender and "while Duty is defending" in defender


def test_one_nullified_first_win_leaves_a_single_win_enough_for_the_other_side():
    # Society attacking a Self soul: only the defender's first win is nullified.
    got = _call(attacker_motive="Service", defender_motive="Survival")
    assert "Here that is the defender" in got["nullified_first_wins"]
    assert "still enough for the attacker" in got["nullified_first_wins"]
    assert any("retreat before the Final Blow" in e for e in got["effects_that_count"])
    # A Self soul attacking a Set soul: only the attacker's.
    got = _call(attacker_motive="Possessor", defender_motive="Conscience")
    assert got["attack_roll_bonus"] == 10
    assert "Here that is the attacker" in got["nullified_first_wins"]
    assert "still enough for the defender" in got["nullified_first_wins"]


def test_a_self_defender_may_retreat_and_nobody_loses_a_first_win():
    got = _call(attacker_motive="Passion", defender_motive="Survival")
    assert got["attack_roll_bonus"] == 0
    assert (
        got["bonus_reason"] == "No bonus: Passion adds 10 only when it attacks Service."
    )
    (retreat,) = got["effects_that_count"]
    assert "defending soul's motive, Survival" in retreat
    assert "retreat before the Final Blow" in retreat
    (nothing,) = got["effects_that_do_not_count"]
    assert "attacking soul's motive, Passion" in nothing and "does nothing" in nothing
    assert "nullified_first_wins" not in got


def test_practical_and_spectral_motives_are_said_not_to_interact():
    got = _call(attacker_motive="Service", defender_motive="Conscience")
    assert got["attack_roll_bonus"] == 0
    assert "Practical and Spectral motives do not interact" in got["bonus_reason"]
    # The principal effects are not the arrows: they still count across groups.
    assert len(got["effects_that_count"]) == 2


def test_one_motive_alone_tells_everything_it_does():
    for params in ({"attacker_motive": "duty"}, {"defender_motive": " Duty "}):
        got = _call(**params)
        assert got["motive"] == {
            "motive": "Duty",
            "motive_group": "Practical",
            "fights_to_preserve": "Society",
            "principal_effect": "When attacking, nullifies the defender's first win",
            "adds_10_when_it_attacks": "Sacrifice",
            "attacker_that_adds_10_against_it": "Survival",
        }
        assert "attacker_motive and defender_motive" in got["next"]


def test_no_motive_lists_all_nine():
    got = _call()
    assert [row["motive"] for row in got["motives"]] == list(typing_tools.MOTIVES)
    by = {row["motive"]: row for row in got["motives"]}
    for row in got["motives"]:
        # "beats" and "beaten by" are one relation read both ways.
        assert (
            by[row["adds_10_when_it_attacks"]]["attacker_that_adds_10_against_it"]
            == row["motive"]
        )


def test_each_tool_names_the_other_for_what_it_does_not_know():
    got = _call(attacker_motive="Avian", defender_motive="Duty")
    assert "Avian is an adaptation, not a motive" in got["error"]
    assert "keal_means_check" in got["error"]
    back = json.loads(
        get_registry().execute(
            "keal_means_check",
            {"attacker_types": ["spirit"], "defender_types": ["avian"]},
        )
    )
    assert "Spirit is a motive, not an adaptation" in back["error"]
    assert "motive_check" in back["error"]
    unknown = _call(attacker_motive="Greed", defender_motive="Duty")
    assert "Unknown motive" in unknown["error"] and "Survival" in unknown["error"]


def test_with_both_core_adaptations_the_whole_final_blow_modifier_is_given():
    """A Final Blow compares the core adaptations as a KEAL means bout
    compares materials: with them, one call gives the modifier in all."""
    got = _call(
        attacker_motive="Spirit",
        defender_motive="Possessor",
        attacker_core_adaptation="arboreal",
        defender_core_adaptation="Entropic",
    )
    core = typing_tools.lookup_keal_damage_bonus("Arboreal", "Entropic")
    assert got["core_adaptation_modifier"] == core == -1
    assert got["attack_roll_bonus"] == 10
    assert got["attack_roll_modifier"] == 9
    assert "Arboreal attacking Entropic is -1" in got["attack_roll_modifier_reason"]
    assert "+9 to the attacker's roll" in got["attack_roll_modifier_reason"]
    assert "before any affinity bonus" in got["attack_roll_modifier_reason"]
    # The effects are what they are without the adaptations.
    plain = _call(attacker_motive="Spirit", defender_motive="Possessor")
    assert got["effects_that_count"] == plain["effects_that_count"]
    assert "attack_roll_modifier" not in plain


def test_one_core_adaptation_alone_or_a_motive_in_its_place_is_refused():
    one = _call(
        attacker_motive="Spirit",
        defender_motive="Possessor",
        attacker_core_adaptation="Arboreal",
    )
    assert "both souls' core adaptations, or neither" in one["error"]
    mixed = _call(
        attacker_motive="Spirit",
        defender_motive="Possessor",
        attacker_core_adaptation="Duty",
        defender_core_adaptation="Avian",
    )
    assert "Duty is a motive, not an adaptation" in mixed["error"]


def test_a_matchup_says_it_does_not_know_whose_soul_is_whose():
    """The result names roles. A model filled in an owner ("your Survival
    soul" for the opponent's), so the result says where the owner is found."""
    got = _call(attacker_motive="Passion", defender_motive="Survival")
    assert "does not know whose soul is whose" in got["whose_souls"]
    assert "the user's own words" in got["whose_souls"]
    for line in got["effects_that_count"] + got["effects_that_do_not_count"]:
        assert "your" not in line.lower()
    # One motive alone is nobody's soul: nothing to say.
    assert "whose_souls" not in _call(attacker_motive="Passion")
