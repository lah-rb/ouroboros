"""The card tools: a search that gives titles, a lookup that gives the fields
asked for.

One tool used to answer any query with up to five whole cards, their history
included (see tools/card_lookup.py). These tests run on a small catalog of
their own, so they hold wherever the binder's catalog is not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import tools.card_lookup as cards  # noqa: E402
import tools.recipe_lookup as recipes  # noqa: E402
from tools.registry import get_registry  # noqa: E402

_STORY = "A long story of where it came from and what it wants. " * 12


def _card(slug, title, kind, **more):
    base = {
        "slug": slug,
        "title": title,
        "type": kind,
        "core_adaptation": None,
        "motivation": None,
        "movement_range": 0,
        "tameability": None,
        "keal_means": [],
        "tags": "",
        "history": _STORY,
        "game_effects": None,
        "url": f"https://example.test/{slug}/",
    }
    base.update(more)
    return base


_CATALOG = [
    _card(
        "alder_wolf",
        "Alder Wolf: Night Singer",
        "Species",
        core_adaptation="Astral",
        motivation="Spirit",
        movement_range=1,
        tameability=4,
        keal_means=[{"name": "Howl", "adaptations": ["Astral"], "hearts": 2}],
        tags="wolf forest night",
        game_effects="May turn a day roll into night every other turn.",
    ),
    _card(
        "ash_wolf",
        "Ash Wolf",
        "Species",
        core_adaptation="Brutal",
        movement_range=2,
        tameability=6,
        tags="wolf ember",
        game_effects="Takes no damage from a first storm roll.",
    ),
    _card(
        "tin_lantern",
        "Tin Lantern",
        "Item",
        tags="light tool",
        game_effects="Reveals traps in the territory it is carried into.",
    ),
    _card(
        "mira_field_medic",
        "Mira: Field Medic",
        "Character",
        core_adaptation="Angelic",
        motivation="Duty",
        movement_range=1,
        tags="healer woman",
        game_effects="Treats 1 keal means damage every other diel cycle.",
        history="Mira once sheltered a wolf through a storm. " + _STORY,
    ),
    _card("pit_snare", "Pit Snare", "Trap", tags="hole rope"),
]


# Recipes of their own too: a crafted item's name is no card's (see "A
# crafted item named as a card").
_RECIPES = {
    "page": "https://example.test/recipes",
    "recipes": [
        {"items": ["Bark"], "makes": "Scratchy", "does": "Add 1 to a climb roll."},
        {"items": ["Bark", "Reeds"], "makes": "Raft", "does": "Cross one water stand."},
        {"items": ["Bark", "Stones"], "makes": "Ember", "does": "Light a fire."},
    ],
}


@pytest.fixture(autouse=True)
def _small_catalog(monkeypatch):
    monkeypatch.setattr(cards, "_CATALOG", list(_CATALOG))
    monkeypatch.setattr(cards, "_PLAN", None)
    monkeypatch.setattr(cards, "_NAMES", None)
    monkeypatch.setattr(cards, "_SPELLING", None)
    monkeypatch.setattr(recipes, "_LOADED", _RECIPES)


def _call(tool, **params):
    return json.loads(get_registry().execute(tool, params))


# ── A name misspelled (2026-12-02) ──────────────────────────────────────
# "milela" found nothing, though the card is Mihela. A name no card has as
# written is matched by its spelling: taken when the lookup is very sure,
# offered otherwise, and never made up from a word of the rules.


def test_a_misspelled_name_is_looked_up_as_the_card_and_says_so():
    out = _call("card_lookup", cards=["Alder Wulf"], fields=["tameability"])
    (card,) = out["cards"]
    assert card["title"] == "Alder Wolf: Night Singer"
    assert card["tameability"] == 4
    assert card["asked_as"] == "Alder Wulf"
    assert card["matched_by"].startswith("spelling")
    (card,) = _call("card_lookup", cards=["Tin Lanturn"])["cards"]
    assert (card["title"], card["asked_as"]) == ("Tin Lantern", "Tin Lanturn")


def test_a_short_name_is_only_offered_and_a_name_of_nothing_finds_nothing():
    # Four letters, one off "snare": close, but too short to be taken.
    (card,) = _call("card_lookup", cards=["Snre"])["cards"]
    assert card["found"] is False and "asked_as" not in card
    assert [m["title"] for m in card["matches"]] == ["Pit Snare"]
    assert [m["found_in"] for m in card["matches"]] == ["name (by spelling)"]
    assert "closest names by spelling" in card["message"]
    (card,) = _call("card_lookup", cards=["Glimmer Toad"])["cards"]
    assert card["found"] is False and card["matches"] == []


def test_a_search_with_no_match_offers_the_names_closest_by_spelling():
    out = _call("card_search", query="lanturn")
    assert [m["title"] for m in out["matches"]] == ["Tin Lantern"]
    assert out["matches"][0]["found_in"] == "name (by spelling)"
    assert "closest names by spelling" in out["message"]
    # A word found as written is found as before, and a word of nothing finds
    # nothing.
    assert [m["found_in"] for m in _call("card_search", query="lantern")["matches"]][
        0
    ] == "title"
    assert _call("card_search", query="initiative")["matches"] == []


def test_how_sure_is_the_entropy_of_the_leading_names():
    ranked, bits = cards.spelled_like("Alder Wulf", cards._load_catalog())
    assert ranked[0][1]["title"] == "Alder Wolf: Night Singer"
    assert ranked[0][0] >= cards._SPELLING_SURE and bits < cards._SPELLING_SURE_BITS
    _, flat = cards.spelled_like("qqqq", cards._load_catalog())
    assert flat > 1.0  # nothing stands out


# ── The search gives titles, and nothing of the cards themselves ─────────


def test_a_search_gives_titles_only():
    out = _call("card_search", query="wolf")
    assert [m["title"] for m in out["matches"]] == [
        "Alder Wolf: Night Singer",
        "Ash Wolf",
        # Found in a card's story, after the cards named or tagged so.
        "Mira: Field Medic",
    ]
    assert [m["found_in"] for m in out["matches"]] == ["title", "title", "history"]
    assert out["total_matches"] == 3
    assert set(out["matches"][0]) == {"title", "type", "found_in"}
    # It says what a lookup can be asked for.
    assert "game_effects" in out["fields"] and "history" in out["fields"]
    assert "A long story" not in json.dumps(out)


@pytest.mark.parametrize(
    "query, titles",
    [
        ("healer", ["Mira: Field Medic"]),  # a tag
        ("Species", ["Alder Wolf: Night Singer", "Ash Wolf"]),  # a type
        ("species cards", ["Alder Wolf: Night Singer", "Ash Wolf"]),
        # A type, in the plural; then a card whose effects use the word.
        ("traps", ["Pit Snare", "Tin Lantern"]),
        ("storm roll", ["Ash Wolf"]),  # a word of its effects
        ("the tin lantern card", ["Tin Lantern"]),
    ],
)
def test_what_a_search_finds(query, titles):
    assert [m["title"] for m in _call("card_search", query=query)["matches"]] == titles


def test_a_search_for_a_rules_word_says_the_cards_are_not_the_rules():
    out = _call("card_search", query="final blow")
    assert out["matches"] == []
    assert "not the rules" in out["message"]
    # A word in no card's name or tags does not bring back cards whose story
    # happens to use one of the phrase's other words.
    assert _call("card_search", query="zzzz storm")["matches"] == []


# ── The lookup gives what was asked for ──────────────────────────────────


def test_a_named_card_is_looked_up_without_a_search_first():
    out = _call("card_lookup", cards=["Mira"])
    (card,) = out["cards"]
    assert card["title"] == "Mira: Field Medic"
    assert card["url"] == "https://example.test/mira_field_medic/"
    assert card["game_effects"].startswith("Treats 1 keal means")
    # The play data: what the card has, and not its story.
    assert "history" not in card
    assert "tameability" not in card and "keal_means" not in card  # it has none
    # ... but the model is told the story can be asked for.
    assert out["other_fields"] == ["history"]


def test_only_the_fields_asked_for_come_back():
    out = _call("card_lookup", cards=["Ash Wolf"], fields=["tameability"])
    assert out["cards"] == [
        {
            "title": "Ash Wolf",
            "type": "Species",
            "url": "https://example.test/ash_wolf/",
            # What it is and what it does: always there.
            "core_adaptation": "Brutal",
            "game_effects": "Takes no damage from a first storm roll.",
            "tameability": 6,
        }
    ]
    assert "other_fields" not in out


def test_what_a_card_is_and_does_comes_with_every_lookup():
    """One card's effect is stated in terms of another's adaptation or
    motive, and a card's own effect can overrule the rule a question is
    about: whichever field is asked for, both are there."""
    out = _call("card_lookup", cards=["Mira", "Ash Wolf"], fields=["tags"])
    mira, wolf = out["cards"]
    assert (mira["core_adaptation"], mira["motivation"]) == ("Angelic", "Duty")
    assert mira["game_effects"].startswith("Treats 1 keal means")
    assert wolf["core_adaptation"] == "Brutal" and "motivation" not in wolf
    assert wolf["game_effects"] == "Takes no damage from a first storm roll."
    # A card that has none of the first three (an item) gets none of them.
    lantern = _call("card_lookup", cards=["Tin Lantern"], fields=["tags"])
    assert set(lantern["cards"][0]) == {"title", "type", "url", "game_effects", "tags"}


# ── A trap and a sabotage card say what they do ──────────────────────────

_TRAP = _card(
    "bell_wire",
    "Bell Wire",
    "Trap",
    tags="bell rope",
    criteria=(
        "<b>Activation:</b> D20: 1, 2, 3 <br> "
        "<b>Detection:</b> Std. D20: 17, 18, 19, 20"
    ),
    activation="The soul that sprang it cannot move until the next day.",
    detection="The bell is cut down and the wire is removed from play.",
)
_SABOTAGE = _card(
    "salted_well",
    "Salted Well",
    "Sabotage",
    tags="well salt",
    criteria="Roll a D20 against two D6 and win.",
    success="The souls in the base camp spend the next day fetching water.",
    failure="The soul that carried the salt is wasted.",
)
_DOES = {"criteria", "activation", "detection", "success", "failure"}


@pytest.fixture
def _with_a_trap_and_a_sabotage(monkeypatch):
    monkeypatch.setattr(cards, "_CATALOG", list(_CATALOG) + [_TRAP, _SABOTAGE])
    monkeypatch.setattr(cards, "_PLAN", None)
    monkeypatch.setattr(cards, "_NAMES", None)


def test_a_trap_and_a_sabotage_card_say_what_they_do(_with_a_trap_and_a_sabotage):
    """Their pages show criteria and what follows from them, and no game
    effects: a lookup that gave game effects alone gave a title and a story
    (the catalog left these fields out until 2026-11-27)."""
    trap = _call("card_lookup", cards=["Bell Wire"])["cards"][0]
    assert trap["criteria"].startswith("<b>Activation:</b> D20: 1, 2, 3")
    assert trap["activation"] == _TRAP["activation"]
    assert trap["detection"] == _TRAP["detection"]
    assert "success" not in trap and "failure" not in trap
    assert "game_effects" not in trap  # it has none
    sabotage = _call("card_lookup", cards=["Salted Well"])["cards"][0]
    assert sabotage["criteria"] == _SABOTAGE["criteria"]
    assert sabotage["success"] == _SABOTAGE["success"]
    assert sabotage["failure"] == _SABOTAGE["failure"]
    assert "activation" not in sabotage and "detection" not in sabotage


def test_what_a_trap_does_comes_whatever_field_is_asked_for(
    _with_a_trap_and_a_sabotage,
):
    """As a soul's game effects do: a model cannot know which field the
    answer turns on before it has read the card."""
    trap, sabotage = _call(
        "card_lookup", cards=["Bell Wire", "Salted Well"], fields=["tags"]
    )["cards"]
    assert _DOES & set(trap) == {"criteria", "activation", "detection"}
    assert _DOES & set(sabotage) == {"criteria", "success", "failure"}
    # A card of another type has none of them, and is not sent them as nulls.
    wolf = _call("card_lookup", cards=["Ash Wolf"], fields=["tags"])["cards"][0]
    assert not _DOES & set(wolf)
    assert not _DOES & set(_call("card_lookup", cards=["Ash Wolf"])["cards"][0])


def test_a_trap_s_fields_by_the_names_its_page_gives_them(
    _with_a_trap_and_a_sabotage,
):
    out = _call(
        "card_lookup",
        cards=["Salted Well"],
        fields=["Success Criteria", "Failure Consequence"],
    )
    assert "unknown_fields" not in out
    assert out["cards"][0]["failure"] == _SABOTAGE["failure"]
    out = _call(
        "card_lookup",
        cards=["Bell Wire"],
        fields=["Activation-detection Criteria", "On Activation", "on detection"],
    )
    assert "unknown_fields" not in out
    assert out["cards"][0]["detection"] == _TRAP["detection"]


def test_a_search_reads_what_a_trap_or_a_sabotage_card_does(
    _with_a_trap_and_a_sabotage,
):
    out = _call("card_search", query="fetching water")
    assert [(m["title"], m["found_in"]) for m in out["matches"]] == [
        ("Salted Well", "success")
    ]
    out = _call("card_search", query="bell is cut down")
    assert [(m["title"], m["found_in"]) for m in out["matches"]] == [
        ("Bell Wire", "detection")
    ]
    assert "activation" in out["fields"] and "failure" in out["fields"]


# ── Whose "you" a trap's or a sabotage card's text is ────────────────────

_TOLL = _card(
    "toll_gate",
    "Toll Gate",
    "Trap",
    criteria=(
        "<b>Activation:</b> You lose the territory this trap is laid in <br> "
        "<b>Detection:</b> Std. D20: 17, 18, 19, 20"
    ),
    activation=(
        "If it does not increase your hand size beyond 3, steal a card from "
        "your opponent's revealed hand or deck."
    ),
    detection=(
        "If it does not increase their hand size beyond 3, your opponent "
        "steals an item from your revealed hand or deck."
    ),
)
_SOUR = _card(
    "sour_milk",
    "Sour Milk",
    "Sabotage",
    criteria="Roll any set of doubles.",
    success="The lands side with you. Choose a territory that can't be taken.",
    failure="The lands side with your opponent. Your opponent chooses 2 territories.",
)
_CHARM = _card(
    "brass_charm",
    "Brass Charm",
    "Item",
    game_effects="Your opponent cannot look at your hand while you hold this.",
)


@pytest.fixture
def _with_cards_that_say_you(monkeypatch):
    monkeypatch.setattr(cards, "_CATALOG", list(_CATALOG) + [_TOLL, _SOUR, _CHARM])
    monkeypatch.setattr(cards, "_PLAN", None)
    monkeypatch.setattr(cards, "_NAMES", None)


def test_a_trap_s_text_names_its_two_players(_with_cards_that_say_you):
    """A card speaks to the player who plays it, and a model quotes it to
    whoever asks: read out to the player who walked into the trap, "your
    opponent steals an item from your revealed hand" told them the opposite
    of what the card does (three configurations of two models, 2026-11-28).
    The result names the two players where the card says "your" and "your
    opponent", and says who is who ahead of the text. The player whose card
    it is, is its CONTROLLER: a trap can change hands."""
    trap = _call("card_lookup", cards=["Toll Gate"])["cards"][0]
    assert "who laid it" in trap["who_is_who"]
    assert "controller" in trap["who_is_who"] and "owner" not in trap["who_is_who"]
    assert list(trap).index("who_is_who") < list(trap).index("criteria")
    assert trap["activation"] == (
        "If it does not increase the controller's hand size beyond 3, steal a "
        "card from the other player's revealed hand or deck."
    )
    assert trap["detection"] == (
        "If it does not increase their hand size beyond 3, the other player "
        "steals an item from the controller's revealed hand or deck."
    )
    # A "you" stays, with its player beside it: "The card's controller lose"
    # would not be a sentence.
    assert "You [the card's controller] lose the territory" in trap["criteria"]


def test_a_sabotage_card_s_text_names_its_two_players(_with_cards_that_say_you):
    sour = _call("card_lookup", cards=["Sour Milk"])["cards"][0]
    assert "played this card" in sour["who_is_who"]
    assert sour["success"].startswith(
        "The lands side with you [the card's controller]."
    )
    assert sour["failure"] == (
        "The lands side with the other player. The other player chooses 2 "
        "territories."
    )


@pytest.mark.parametrize("fields", [None, ["detection"], ["tags"], ["all"]])
def test_the_players_are_named_however_the_fields_are_asked_for(
    _with_cards_that_say_you, fields
):
    params = {"cards": ["Toll Gate"]}
    if fields:
        params["fields"] = fields
    trap = _call("card_lookup", **params)["cards"][0]
    assert "who_is_who" in trap
    for field in ("criteria", "activation", "detection"):
        assert "your" not in trap[field].lower(), (fields, field)


def test_a_card_that_names_its_players_itself_is_given_as_written(
    monkeypatch,
):
    """A card written with the two players named has no "you" to turn: its
    text comes through untouched, and the note still says who is who."""
    named = _card(
        "named_gate",
        "Named Gate",
        "Trap",
        criteria="<b>Activation:</b> Std. <br> <b>Detection:</b> Std.",
        activation=(
            "The card's controller steals a card from the other player's "
            "revealed hand."
        ),
        detection="The other player steals an item from the controller's hand.",
    )
    monkeypatch.setattr(cards, "_CATALOG", list(_CATALOG) + [named])
    monkeypatch.setattr(cards, "_PLAN", None)
    monkeypatch.setattr(cards, "_NAMES", None)
    trap = _call("card_lookup", cards=["Named Gate"])["cards"][0]
    assert "who_is_who" in trap
    for field in ("criteria", "activation", "detection"):
        assert trap[field] == named[field]


def test_a_card_of_another_type_keeps_its_own_words(_with_cards_that_say_you):
    """A soul's or an item's effects are asked about by the player who holds
    the card, far more often than not: they are given as written."""
    charm = _call("card_lookup", cards=["Brass Charm"])["cards"][0]
    assert charm["game_effects"] == _CHARM["game_effects"]
    assert "who_is_who" not in charm


def test_a_search_still_reads_the_card_s_own_words(_with_cards_that_say_you):
    out = _call("card_search", query="lands side with you")
    assert [(m["title"], m["found_in"]) for m in out["matches"]] == [
        ("Sour Milk", "success")
    ]


# ── How much a soul takes is the hearts of its keal means ────────────────


def test_keal_means_come_with_their_hearts():
    card = _call("card_lookup", cards=["Alder Wolf"])["cards"][0]
    assert card["keal_means"] == [
        {"name": "Howl", "adaptations": ["Astral"], "hearts": 2}
    ]


@pytest.mark.parametrize("field", ["injury_tolerance", "injury", "hearts"])
def test_the_retired_injury_tolerance_is_answered_with_the_keal_means(field):
    """The cards carried a number of their own for it until 2026-11-27. A
    model that asks by the old name gets what replaced it, not an unknown
    field."""
    out = _call("card_lookup", cards=["Alder Wolf"], fields=[field])
    assert "unknown_fields" not in out
    assert out["cards"][0]["keal_means"][0]["hearts"] == 2
    assert "injury_tolerance" not in out["cards"][0]


def test_a_field_the_card_does_not_have_is_said_to_be_null():
    out = _call("card_lookup", cards=["Mira"], fields=["tameability"])
    assert out["cards"][0]["tameability"] is None


def test_the_history_comes_when_it_is_asked_for():
    out = _call("card_lookup", cards=["Mira"], fields=["history"])
    assert out["cards"][0]["history"].startswith("Mira once sheltered")
    assert "tags" not in out["cards"][0] and "movement_range" not in out["cards"][0]
    assert out["cards"][0]["core_adaptation"] == "Angelic"
    everything = _call("card_lookup", cards=["Mira"], fields=["all"])["cards"][0]
    assert "history" in everything and "game_effects" in everything


def test_several_cards_in_one_call():
    out = _call(
        "card_lookup",
        cards=["Mira", "Ash Wolf"],
        fields=["core_adaptation", "game_effects"],
    )
    assert [c["title"] for c in out["cards"]] == ["Mira: Field Medic", "Ash Wolf"]
    assert [c["core_adaptation"] for c in out["cards"]] == ["Angelic", "Brutal"]


@pytest.mark.parametrize(
    "fields",
    [
        ["game effects", "Core Adaptation"],  # as a person writes them
        ["effects", "adaptation"],  # what a model calls them
        "game_effects, core_adaptation",  # one string
    ],
)
def test_fields_by_any_reasonable_name(fields):
    card = _call("card_lookup", cards=["Ash Wolf"], fields=fields)["cards"][0]
    assert card["core_adaptation"] == "Brutal"
    assert card["game_effects"].startswith("Takes no damage")


def test_an_unknown_field_still_gets_an_answer_and_the_list_of_fields():
    out = _call("card_lookup", cards=["Ash Wolf"], fields=["powers"])
    assert out["unknown_fields"] == ["powers"]
    assert "game_effects" in out["fields"]
    # The play data comes all the same: no round is lost to a wrong name.
    assert out["cards"][0]["game_effects"].startswith("Takes no damage")


def test_a_name_that_fits_several_cards_gets_their_titles():
    out = _call("card_lookup", cards=["wolf"])
    (entry,) = out["cards"]
    assert entry["found"] is False
    assert [m["title"] for m in entry["matches"]] == [
        "Alder Wolf: Night Singer",
        "Ash Wolf",
    ]
    assert "full title" in entry["message"]
    # The full title of one whose name another's begins with resolves.
    assert _call("card_lookup", cards=["Ash Wolf"])["cards"][0]["title"] == "Ash Wolf"


def test_a_rules_word_is_not_a_card():
    (entry,) = _call("card_lookup", cards=["final blow"])["cards"]
    assert entry["found"] is False and entry["matches"] == []
    assert "not the rules" in entry["message"]


def test_the_old_call_still_works():
    """{"query": "..."} was the one parameter before the tool was split."""
    out = _call("card_lookup", query="tin lantern")
    assert out["cards"][0]["title"] == "Tin Lantern"
    assert _call("card_lookup")["error"]


def test_which_fields_are_long_is_read_from_the_catalog(monkeypatch):
    """Cards will get richer: a new long field is left out of the play data
    without being listed anywhere, and a new short one is in it."""
    richer = [
        dict(c, field_notes="How to play it well. " * 40, artist="R. Example")
        for c in _CATALOG
    ]
    monkeypatch.setattr(cards, "_CATALOG", richer)
    monkeypatch.setattr(cards, "_PLAN", None)
    monkeypatch.setattr(cards, "_NAMES", None)
    out = _call("card_lookup", cards=["Tin Lantern"])
    card = out["cards"][0]
    assert card["artist"] == "R. Example"
    assert "field_notes" not in card and "history" not in card
    assert out["other_fields"] == ["history", "field_notes"]
    asked = _call("card_lookup", cards=["Tin Lantern"], fields=["field_notes"])
    assert asked["cards"][0]["field_notes"].startswith("How to play it well.")


def test_a_lookup_is_small():
    """What the split is for: a named card's play data is a fraction of the
    whole card, and a search's answer does not grow with the cards' text."""
    whole = len(json.dumps(_CATALOG[3]))
    assert len(get_registry().execute("card_lookup", {"cards": ["Mira"]})) < whole / 2
    asked = get_registry().execute(
        "card_lookup", {"cards": ["Mira"], "fields": ["movement_range"]}
    )
    assert len(asked) < 320
    assert len(get_registry().execute("card_search", {"query": "wolf"})) < 600


# ── The cards a question names (the card_match note) ─────────────────────


@pytest.mark.parametrize(
    "question, titles",
    [
        # A title written out, whatever its capitals.
        ("How far does the ash wolf move?", ["Ash Wolf"]),
        ("My soul starts in my Tin Lantern territory.", ["Tin Lantern"]),
        # The name ahead of a colon, and the whole title.
        ("Can Mira heal herself?", ["Mira: Field Medic"]),
        ("Is Mira: Field Medic a healer?", ["Mira: Field Medic"]),
        ("What does the Alder Wolf do at night?", ["Alder Wolf: Night Singer"]),
        # A possessive, straight or curly, still ends the name.
        ("What are Ash Wolf's KEAL means?", ["Ash Wolf"]),
        ("What are Ash Wolf\u2019s KEAL means?", ["Ash Wolf"]),
        # In the order the question names them, each once.
        (
            "Pit Snare against the Ash Wolf, then the pit snare again",
            ["Pit Snare", "Ash Wolf"],
        ),
        # A word out of a title is not the card: "wolf", "night", "field".
        ("Does a wolf get a bonus at night in the field?", []),
        ("What is a storm roll?", []),
        ("", []),
    ],
)
def test_the_cards_a_question_names(question, titles):
    assert cards.names_in(question) == titles


def test_a_title_with_an_apostrophe_or_a_leading_the(monkeypatch):
    more = [
        _card("shards_desert", "Shard's Desert", "TerrainFeature"),
        _card("the_causal_sophist", "The Causal Sophist", "Character"),
        _card("mira_night_nurse", "Mira: Night Nurse", "Character"),
    ]
    monkeypatch.setattr(cards, "_CATALOG", list(_CATALOG) + more)
    monkeypatch.setattr(cards, "_NAMES", None)
    assert cards.names_in("into my opponent's Shard's Desert") == ["Shard's Desert"]
    assert cards.names_in("is shards desert a trap?") == ["Shard's Desert"]
    assert cards.names_in("What does Causal Sophist roll?") == ["The Causal Sophist"]
    assert cards.names_in("The Causal Sophist's dice") == ["The Causal Sophist"]
    # A name two cards share gives both; a whole title gives its own card.
    assert cards.names_in("Who is Mira?") == ["Mira: Field Medic", "Mira: Night Nurse"]
    assert cards.names_in("Mira: Night Nurse") == ["Mira: Night Nurse"]


def test_the_note_is_the_parameters_a_lookup_takes():
    """What the model is shown under the question: the titles as card_lookup's
    parameters, {"cards": [...]}, so that a model that copies the line writes
    a whole call (until 2026-12-02 it was the bare list, and a model copied
    it as the whole of the parameters). Nothing when no card is named."""
    (line,) = get_registry().question_notes("Can Mira heal the Ash Wolf?")
    assert line == 'card_match: {"cards": ["Mira: Field Medic", "Ash Wolf"]}'
    out = _call("card_lookup", **json.loads(line.split(": ", 1)[1]))
    assert [c["title"] for c in out["cards"]] == ["Mira: Field Medic", "Ash Wolf"]
    assert get_registry().question_notes("What is a storm roll?") == []


# ── what a tool says the asker while it runs ──────────────────────────


@pytest.mark.parametrize(
    "params, notice",
    [
        ({"cards": ["Hilbert"]}, "Looking up Hilbert..."),
        (
            {"cards": ["Tejas", "Brox the Defiant"]},
            "Looking up Tejas and Brox the Defiant...",
        ),
        ({"cards": "Tejas, Brox, Hilbert"}, "Looking up Tejas, Brox and Hilbert..."),
        ({"cards": ["A", "B", "C", "D"]}, "Looking up 4 cards..."),
        ({"card": "Ash Wolf"}, "Looking up Ash Wolf..."),
        ({}, "Looking up a card..."),
    ],
)
def test_a_lookup_names_the_cards_it_looks_up(params, notice):
    assert get_registry().notice_for("card_lookup", params) == notice


def test_a_search_says_what_it_searches_for():
    registry = get_registry()
    assert registry.notice_for("card_search", {"query": "wolf"}) == (
        'Searching the cards for "wolf"...'
    )
    assert registry.notice_for("card_search", {}) == "Searching the cards..."


def test_a_tool_with_nothing_to_say_or_none_at_all_says_nothing():
    from tools.registry import Tool, ToolRegistry

    registry = ToolRegistry()
    registry.register(Tool("quiet", "", {}, execute=lambda p: "{}"))
    registry.register(
        Tool("broken", "", {}, execute=lambda p: "{}", notice=lambda p: p["x"])
    )
    assert registry.notice_for("quiet", {}) == ""
    assert registry.notice_for("broken", {}) == ""  # a notice never holds a call up
    assert registry.notice_for("missing", {}) == ""
    assert registry.notice_for("broken", "not a dict") == ""


# ── A crafted item named as a card (2026-12-02) ─────────────────────────
# "Is a Jacket or a Tunic better in a storm?": the model searched the cards
# for both, found neither and told the player they were from another game.
# Both are crafted items. A name no card has that a recipe has comes back
# with the recipe.


def test_a_search_for_a_crafted_item_gives_its_recipe():
    out = _call("card_search", query="raft")
    assert out["matches"] == []
    assert out["recipes"] == [
        {
            "crafted_from": ["Bark", "Reeds"],
            "name": "Raft",
            "does": "Cross one water stand.",
        }
    ]
    assert "recipe_lookup" in out["message"]


def test_a_lookup_of_a_crafted_item_gives_its_recipe():
    out = _call("card_lookup", cards=["Raft", "Ash Wolf"])
    raft, wolf = out["cards"]
    assert raft["found"] is False and raft["recipes"][0]["name"] == "Raft"
    assert wolf["title"] == "Ash Wolf"


def test_a_word_that_finds_cards_and_names_a_recipe_gives_both():
    out = _call("card_search", query="ember")
    assert "Ash Wolf" in [m["title"] for m in out["matches"]]
    assert [r["name"] for r in out["recipes"]] == ["Ember"]


def test_what_an_item_does_alone_is_not_taken_for_a_crafted_item():
    out = _call("card_search", query="scratchy")
    assert "recipes" not in out
