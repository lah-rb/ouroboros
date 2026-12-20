"""Turns a line of player input into a Command, and matches typed names to game objects."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

DIRECTION_WORDS = {
    "n": "north", "north": "north",
    "s": "south", "south": "south",
    "e": "east", "east": "east",
    "w": "west", "west": "west",
}

VERBS = {
    "go": "go", "walk": "go", "move": "go", "head": "go",
    "look": "look", "l": "look",
    "examine": "examine", "x": "examine", "inspect": "examine", "check": "examine",
    "take": "take", "get": "take", "grab": "take", "pick": "take",
    "drop": "drop", "discard": "drop",
    "inventory": "inventory", "inv": "inventory", "i": "inventory",
    "use": "use", "drink": "use", "eat": "use", "apply": "use",
    "equip": "equip", "wield": "equip", "wear": "equip",
    "unequip": "unequip", "unwield": "unequip", "remove": "unequip",
    "talk": "talk", "speak": "talk", "chat": "talk",
    "attack": "attack", "hit": "attack", "fight": "attack", "kill": "attack", "strike": "attack",
    "flee": "flee", "escape": "flee", "retreat": "flee",
    "status": "status", "stats": "status", "health": "status", "hp": "status",
    "help": "help", "commands": "help", "?": "help",
    "save": "save", "load": "load",
    "quit": "quit", "exit": "quit", "q": "quit",
}

# Words that carry no meaning for the parser ("take the sword", "talk to Dorrin").
FILLER = {"the", "a", "an", "to", "at", "around", "up", "my", "some"}
# Words that end the object part of a command ("use key on door").
SEPARATORS = {"on", "with"}

WORD = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class Command:
    verb: str  # canonical verb, e.g. "take"; "" for blank input; "unknown" if unrecognised
    target: str = ""  # the object of the command, lower-cased, e.g. "iron sword"
    raw: str = ""  # the line exactly as typed (minus surrounding spaces)


def parse(line: str) -> Command:
    raw = line.strip()
    words = [w for w in raw.lower().split() if w not in FILLER]
    if not words:
        return Command("", raw=raw)

    head, rest = words[0], words[1:]
    if head in DIRECTION_WORDS:
        return Command("go", DIRECTION_WORDS[head], raw=raw)

    verb = VERBS.get(head)
    if verb is None:
        return Command("unknown", raw, raw=raw)

    if verb == "go" and rest and rest[0] in DIRECTION_WORDS:
        return Command("go", DIRECTION_WORDS[rest[0]], raw=raw)

    for index, word in enumerate(rest):
        if word in SEPARATORS:
            rest = rest[:index]
            break
    return Command(verb, " ".join(rest), raw=raw)


def name_words(*phrases: str) -> set[str]:
    """Every word a player could use to refer to something, lower-cased."""
    words: set[str] = set()
    for phrase in phrases:
        words.update(WORD.findall(phrase.lower().replace("_", " ")))
    return words


def find(query: str, objects: Iterable[Any]) -> Any | None:
    """Return the first object (with name, id and keywords) whose words cover every word typed."""
    wanted = set(WORD.findall(query.lower()))
    if not wanted:
        return None
    for obj in objects:
        if wanted <= name_words(obj.name, obj.id, *obj.keywords):
            return obj
    return None
