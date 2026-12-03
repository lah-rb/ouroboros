"""
Recipe lookup — what item cards make when they are crafted together.

Loads ``knowledge/recipes_catalog.json`` (written by the site's build beside
the card catalog) and offers one tool:

    recipe_lookup(items, makes)  -> the recipes that fit

A model knew how crafting works from the rules but not one recipe: asked
what honey and string make, or what a torch does, it could only guess. The
recipes are few (every combination of one to three of the five founder's
items), but they are looked up as cards are, so that what Kippa says of one
is what the binder's recipe lookup shows.

Ask with ``items`` for what they craft together, for every larger recipe
that takes them too (one item gives what it does alone and every recipe it
goes into) and for every recipe made from some of them (three items give
their three pairs); ask with ``makes`` for a recipe by the name of what it makes, or
a word of it ("bow", "trap"). With neither, every recipe is listed.

The file is ``{"page": <the lookup's address>, "recipes": [{"items": [...],
"makes": ..., "does": ...}]}``; an entry with one item is what that item does
alone, under the name the lookup gives it.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tools.registry import Tool, get_registry

_RECIPES_PATH = (
    Path(__file__).resolve().parent.parent / "knowledge" / "recipes_catalog.json"
)
_LOADED: Optional[Dict[str, Any]] = None

#: How many items a recipe combines at most.
_MOST = 3
#: Said with the recipes made from some of the items asked for.
_TAKEN = (
    "A craft takes its item cards: from one card of each item, one craft can "
    "be made, and the items it does not take are left over."
)
#: Words that name no item ("a stick and some string").
_FILLER = {"a", "an", "the", "some", "and", "or", "with", "plus", "of", "item", "items"}


def _load() -> Dict[str, Any]:
    """The recipes file, read once. Empty when it is not there."""
    global _LOADED
    if _LOADED is None:
        if not _RECIPES_PATH.exists():
            return {}
        with open(_RECIPES_PATH, "r", encoding="utf-8") as f:
            _LOADED = json.load(f)
    return _LOADED


def _plain(text: str) -> str:
    """Lowercase letters and digits only, words split by single spaces:
    'Stick-y feather pit trap?' -> 'sticky feather pit trap'."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = re.sub(r"[-'’]", "", text.lower())
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _stem(word: str) -> str:
    """A word without a plural s: 'feathers', 'feather' -> 'feather'."""
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _edits(a: str, b: str) -> int:
    """Edit distance, two letters swapped counting as one edit."""
    rows = [list(range(len(b) + 1))]
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            row[j] = min(
                rows[-1][j] + 1,
                row[j - 1] + 1,
                rows[-1][j - 1] + (a[i - 1] != b[j - 1]),
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                row[j] = min(row[j], rows[-2][j - 2] + 1)
        rows.append(row)
    return rows[-1][-1]


def _close(asked: str, word: str) -> bool:
    """One word written for another: the same but for a plural, or (in a
    word of four letters or more) one letter wrong, missing, added or two
    swapped."""
    a, b = _stem(asked), _stem(word)
    return a == b or (min(len(a), len(b)) >= 4 and _edits(a, b) <= 1)


def _as_list(value: Any) -> List[str]:
    """Items sent as a list, one string, or a string of several ('honey and
    string', 'cloth, sticks', 'feathers + honey')."""
    if value is None:
        return []
    if isinstance(value, str):
        value = re.split(r",|\+|&|\band\b|\bwith\b|\bplus\b", value)
    if not isinstance(value, (list, tuple)):
        value = [value]
    return [str(v).strip() for v in value if str(v).strip()]


def _item_names(recipes: List[Dict[str, Any]]) -> List[str]:
    """The items, in the order the recipes first name them."""
    names: List[str] = []
    for recipe in recipes:
        for item in recipe.get("items", []):
            if item not in names:
                names.append(item)
    return names


def _item(asked: str, names: List[str]) -> Optional[str]:
    """The item a name asks for: its title, or the title as a player writes
    it ('stick', 'feathers', 'strng')."""
    words = [w for w in _plain(asked).split() if w not in _FILLER]
    if not words:
        return None
    for name in names:
        if _plain(name) == " ".join(words):
            return name
    if len(words) == 1:
        found = [name for name in names if _close(words[0], _plain(name))]
        if len(found) == 1:
            return found[0]
    return None


def _named(asked: str, recipes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The recipes whose name fits ``asked``: the name itself first, then the
    other names holding every word asked ('fire starter' is also the
    '"Advanced" fire starter?'); failing those, names a word is misspelled
    in."""
    words = [w for w in _plain(asked).split() if w not in _FILLER]
    if not words:
        return []
    whole = " ".join(words)

    def every_word(match) -> List[Dict[str, Any]]:
        return [
            r
            for r in recipes
            if all(any(match(w, n) for n in _plain(r["makes"]).split()) for w in words)
        ]

    found = every_word(lambda w, n: _stem(w) == _stem(n)) or every_word(_close)
    return sorted(found, key=lambda r: _plain(r["makes"]) != whole)


def _shown(recipe: Dict[str, Any]) -> Dict[str, Any]:
    """A recipe as the model is given it: what is crafted from what, or what
    one item does alone."""
    items = list(recipe.get("items", []))
    if len(items) == 1:
        return {"item_alone": items[0], "name": recipe["makes"], "does": recipe["does"]}
    return {"crafted_from": items, "name": recipe["makes"], "does": recipe["does"]}


def _by_items(
    asked: List[str], recipes: List[Dict[str, Any]], page: str
) -> Dict[str, Any]:
    names = _item_names(recipes)
    found: List[str] = []
    unknown: List[str] = []
    for name in asked:
        item = _item(name, names)
        if item is None:
            unknown.append(name)
        elif item not in found:
            found.append(item)
    out: Dict[str, Any] = {}
    if unknown:
        # A crafted item's name given among the items: looked up by name.
        named = [r for name in unknown for r in _named(name, recipes)]
        if named and not found:
            return _by_name(" ".join(unknown), recipes, page)
        out["not_items"] = unknown
        out["message"] = (
            f"{', '.join(repr(u) for u in unknown)} is not one of the items. "
            f"The items are {', '.join(names)}."
        )
    if not found:
        out["page"] = page
        return out
    wanted = set(found)
    if len(found) > _MOST:
        note = f"No recipe combines more than {_MOST} items."
        out["recipe"] = None
        out["message"] = f"{out['message']} {note}" if "message" in out else note
        out["page"] = page
        return out
    exact = [r for r in recipes if set(r["items"]) == wanted]
    larger = [
        r for r in recipes if len(r["items"]) > len(found) and wanted <= set(r["items"])
    ]
    smaller = [
        r
        for r in recipes
        if 1 < len(r["items"]) < len(found) and set(r["items"]) < wanted
    ]
    out["recipe"] = _shown(exact[0]) if exact else None
    if larger:
        out["also_taking_them"] = [_shown(r) for r in larger]
    if smaller:
        # Asked what three items make, a model looked up the three, then
        # each pair, one call after another; and it told a player with one
        # card of each that two pairs could be crafted from them.
        out["from_some_of_them"] = [_shown(r) for r in smaller]
        out["crafting_note"] = _TAKEN
    out["page"] = page
    return out


def recipes_called(name: str, whole: bool = False) -> List[Dict[str, Any]]:
    """The recipes a name fits, as the model is given them: for the card
    tools, since a player names a crafted item as they would a card ("my
    Jacket"). ``whole``: only a recipe of that very name. Nothing when the
    recipes are not there."""
    recipes = _load().get("recipes") or []
    if whole:
        found = [r for r in recipes if _plain(r["makes"]) == _plain(name)]
    else:
        words = [w for w in _plain(name).split() if w not in _FILLER]
        found = [
            r
            for r in recipes
            if words
            and all(
                any(_stem(w) == _stem(n) for n in _plain(r["makes"]).split())
                for w in words
            )
        ]
    return [_shown(r) for r in found if len(r["items"]) > 1]


def _by_name(asked: str, recipes: List[Dict[str, Any]], page: str) -> Dict[str, Any]:
    found = _named(asked, recipes)
    if not found:
        return {
            "recipes": [],
            "message": (
                f"No recipe makes '{asked}'. These are the names of every "
                "recipe the binder has: "
                + "; ".join(r["makes"] for r in recipes if len(r["items"]) > 1)
                + "."
            ),
            "page": page,
        }
    return {"recipes": [_shown(r) for r in found], "page": page}


def _exec_recipe_lookup(params: dict) -> str:
    data = _load()
    recipes = data.get("recipes") or []
    if not recipes:
        return json.dumps({"error": "Recipes not loaded"})
    page = data.get("page", "")
    params = params if isinstance(params, dict) else {}
    items = _as_list(params.get("items") or params.get("item"))
    makes = str(
        params.get("makes") or params.get("name") or params.get("query") or ""
    ).strip()
    if items:
        out = _by_items(items, recipes, page)
        if makes:
            out["named"] = _by_name(makes, recipes, page).get("recipes", [])
    elif makes:
        out = _by_name(makes, recipes, page)
    else:
        out = {"recipes": [_shown(r) for r in recipes], "page": page}
    return json.dumps(out, ensure_ascii=False)


def _notice(params: dict) -> str:
    """recipe_lookup's word for the asker while it runs (Tool.notice)."""
    params = params if isinstance(params, dict) else {}
    items = [i[:30] for i in _as_list(params.get("items") or params.get("item"))]
    makes = str(params.get("makes") or params.get("name") or "").strip()[:40]
    if items and len(items) <= 3:
        said = (
            items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]
        )
        return f"Looking up the recipes for {said}..."
    if makes:
        return f"Looking up the recipe for {makes}..."
    return "Looking up the recipes..."


get_registry().register(
    Tool(
        name="recipe_lookup",
        description=(
            "Look up the item recipes: what item cards make when they are "
            "crafted together, and what one item does alone. Name the items "
            "for the recipe they make together, every larger recipe that "
            "takes them too and every recipe made from some of them, or name "
            "what a recipe makes (or a word of it, "
            "e.g. 'bow') for its recipe. With neither, every recipe is "
            "listed. Each result has the page where players look recipes up."
        ),
        parameters={
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Item cards to combine (e.g. ['Honey', 'String'])",
                },
                "makes": {
                    "type": "string",
                    "description": "What a recipe makes, or a word of it (e.g. 'Torch')",
                },
            },
            "required": [],
        },
        execute=_exec_recipe_lookup,
        notice=_notice,
    )
)
