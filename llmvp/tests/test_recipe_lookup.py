"""The recipe lookup: what items craft together, by the items or by the name
of what they make.

These tests run on a few recipes of their own, so they hold wherever the
binder's recipes are not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import tools.recipe_lookup as recipes  # noqa: E402
from tools.registry import get_registry  # noqa: E402

_PAGE = "https://example.test/recipes"
_RECIPES = {
    "page": _PAGE,
    "recipes": [
        {"items": ["Bark"], "makes": "Scratchy", "does": "Add 1 to a climb roll."},
        {"items": ["Reeds"], "makes": "Whistle?", "does": "Call one soul one stand."},
        {"items": ["Stones"], "makes": "Throw it!", "does": "Add 1 to attack roll."},
        {"items": ["Bark", "Reeds"], "makes": "Raft", "does": "Cross one water stand."},
        {"items": ["Bark", "Stones"], "makes": "Sling", "does": "Attack 1 stand away."},
        {
            "items": ["Reeds", "Stones"],
            "makes": "Reed trap!",
            "does": "Immobilize target.",
        },
        {
            "items": ["Bark", "Reeds", "Stones"],
            "makes": '"Heavy" reed trap?',
            "does": "Immobilize target for 2 turns.",
        },
    ],
}


@pytest.fixture(autouse=True)
def _own_recipes():
    kept = recipes._LOADED
    recipes._LOADED = _RECIPES
    yield
    recipes._LOADED = kept


def _call(**params):
    return json.loads(get_registry().execute("recipe_lookup", params))


def test_two_items_give_their_recipe_and_the_larger_one_taking_both():
    out = _call(items=["Bark", "Reeds"])
    assert out["recipe"] == {
        "crafted_from": ["Bark", "Reeds"],
        "name": "Raft",
        "does": "Cross one water stand.",
    }
    assert [r["name"] for r in out["also_taking_them"]] == ['"Heavy" reed trap?']
    assert out["page"] == _PAGE


def test_one_item_is_what_it_does_alone_and_every_recipe_it_goes_into():
    out = _call(items=["stones"])
    assert out["recipe"] == {
        "item_alone": "Stones",
        "name": "Throw it!",
        "does": "Add 1 to attack roll.",
    }
    assert [r["name"] for r in out["also_taking_them"]] == [
        "Sling",
        "Reed trap!",
        '"Heavy" reed trap?',
    ]


@pytest.mark.parametrize(
    "asked",
    [
        ["reed", "stone"],
        ["Stones", "Reeds"],
        "reeds and stones",
        "a stone, some reeds",
        ["Reeds", "Stnoes"],
    ],
)
def test_items_are_known_as_a_player_writes_them(asked):
    assert _call(items=asked)["recipe"]["name"] == "Reed trap!"


def test_the_largest_recipe_has_nothing_larger():
    out = _call(items=["Bark", "Reeds", "Stones"])
    assert out["recipe"]["name"] == '"Heavy" reed trap?'
    assert "also_taking_them" not in out


def test_an_item_named_twice_counts_once_and_what_is_no_item_is_said():
    out = _call(items=["Bark", "Reeds", "Stones", "Bark", "Moss"])
    # Bark twice is Bark once; Moss is no item.
    assert out["not_items"] == ["Moss"]
    assert "Bark, Reeds, Stones" in out["message"]
    assert out["recipe"]["name"] == '"Heavy" reed trap?'
    out = _call(items=["Bark", "Reeds", "Stones", "Stones"])
    assert out["recipe"]["name"] == '"Heavy" reed trap?'


def test_four_items_are_more_than_a_recipe_takes():
    recipes._LOADED = {
        "page": _PAGE,
        "recipes": _RECIPES["recipes"]
        + [{"items": ["Moss"], "makes": "Soft", "does": "Rest."}],
    }
    out = _call(items=["Bark", "Reeds", "Stones", "Moss"])
    assert out["recipe"] is None
    assert "more than 3" in out["message"]


def test_what_is_not_an_item_is_named_with_the_items_there_are():
    out = _call(items=["dragon"])
    assert out["not_items"] == ["dragon"]
    assert "Bark, Reeds, Stones" in out["message"]
    assert "recipe" not in out


def test_a_recipe_is_found_by_the_name_of_what_it_makes():
    assert [r["name"] for r in _call(makes="sling")["recipes"]] == ["Sling"]
    # Every name holding the words, the name itself first.
    assert [r["name"] for r in _call(makes="reed trap")["recipes"]] == [
        "Reed trap!",
        '"Heavy" reed trap?',
    ]
    assert [r["name"] for r in _call(makes="trap")["recipes"]] == [
        "Reed trap!",
        '"Heavy" reed trap?',
    ]
    # Misspelled.
    assert [r["name"] for r in _call(makes="slnig")["recipes"]] == ["Sling"]
    # A crafted item's name given as an item.
    assert [r["name"] for r in _call(items=["Raft"])["recipes"]] == ["Raft"]


def test_a_name_no_recipe_has_lists_every_name():
    out = _call(makes="boat")
    assert out["recipes"] == []
    assert "Raft; Sling; Reed trap!" in out["message"]
    # What an item does alone is not something crafted.
    assert "Scratchy" not in out["message"]


def test_with_nothing_asked_every_recipe_is_listed():
    out = _call()
    assert len(out["recipes"]) == 7
    assert out["recipes"][0] == {
        "item_alone": "Bark",
        "name": "Scratchy",
        "does": "Add 1 to a climb roll.",
    }


def test_the_notice_says_what_is_looked_up():
    registry = get_registry()
    assert (
        registry.notice_for("recipe_lookup", {"items": ["Bark", "Reeds"]})
        == "Looking up the recipes for Bark and Reeds..."
    )
    assert (
        registry.notice_for("recipe_lookup", {"makes": "Sling"})
        == "Looking up the recipe for Sling..."
    )
    assert registry.notice_for("recipe_lookup", {}) == "Looking up the recipes..."


def test_without_the_file_the_tool_says_so(monkeypatch, tmp_path):
    recipes._LOADED = None
    monkeypatch.setattr(recipes, "_RECIPES_PATH", tmp_path / "none.json")
    assert _call(items=["Bark"]) == {"error": "Recipes not loaded"}


def test_three_items_also_give_the_recipes_made_from_some_of_them():
    # Asked what three items make, a model looked up the three and then each
    # pair, one call after another.
    out = _call(items=["Stones", "Bark", "Reeds"])
    assert out["recipe"]["name"] == '"Heavy" reed trap?'
    assert [r["name"] for r in out["from_some_of_them"]] == [
        "Raft",
        "Sling",
        "Reed trap!",
    ]
    # ... and it told a player with one card of each that two pairs could be
    # crafted from them.
    assert "one craft" in out["crafting_note"]
    # Two items have no smaller recipe: what one item does alone is not one.
    assert "from_some_of_them" not in _call(items=["Bark", "Reeds"])


def test_recipes_called_gives_the_card_tools_a_crafted_items_recipe():
    assert [r["name"] for r in recipes.recipes_called("sling")] == ["Sling"]
    assert [r["name"] for r in recipes.recipes_called("trap")] == [
        "Reed trap!",
        '"Heavy" reed trap?',
    ]
    assert [r["name"] for r in recipes.recipes_called("trap", whole=True)] == []
    assert [r["name"] for r in recipes.recipes_called("Reed trap", whole=True)] == [
        "Reed trap!"
    ]
    # What an item does alone is not a crafted item.
    assert recipes.recipes_called("scratchy") == []
