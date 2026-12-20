"""Turns a line of player input into a Command.

The parser is deliberately forgiving: it accepts shortcuts (n, x, i), common
synonyms (grab, wield, drink, hit), two-word verbs (pick up, talk to, look at)
and ignores filler words, so "pick up the rusty sword" and "get sword" mean
the same thing.
"""

import difflib
import re
from dataclasses import dataclass

DIRECTION_WORDS = {
    "n": "north", "north": "north",
    "s": "south", "south": "south",
    "e": "east", "east": "east",
    "w": "west", "west": "west",
}

VERBS = {
    # movement
    "go": "go", "walk": "go", "move": "go", "head": "go", "travel": "go", "enter": "go",
    # looking
    "look": "look", "l": "look",
    "examine": "examine", "x": "examine", "inspect": "examine", "check": "examine",
    "read": "examine", "search": "examine", "study": "examine",
    "map": "map", "m": "map",
    # items
    "take": "take", "get": "take", "grab": "take", "pick": "take", "collect": "take",
    "drop": "drop", "discard": "drop",
    "use": "use", "drink": "use", "eat": "use", "quaff": "use", "apply": "use",
    "raise": "use", "hold": "use", "lift": "use",
    "equip": "equip", "wield": "equip", "wear": "equip", "don": "equip",
    "unequip": "unequip", "remove": "unequip", "unwield": "unequip", "doff": "unequip",
    "inventory": "inventory", "i": "inventory", "inv": "inventory", "items": "inventory",
    "bag": "inventory",
    # people
    "talk": "talk", "speak": "talk", "chat": "talk", "ask": "talk", "greet": "talk",
    # combat
    "attack": "attack", "a": "attack", "hit": "attack", "fight": "attack", "kill": "attack",
    "strike": "attack", "stab": "attack", "slash": "attack", "swing": "attack",
    "punch": "attack",
    "defend": "defend", "d": "defend", "block": "defend", "guard": "defend",
    "parry": "defend", "brace": "defend",
    "flee": "flee", "escape": "flee", "retreat": "flee", "run": "flee",
    # utilities
    "status": "status", "st": "status", "stats": "status", "hp": "status",
    "health": "status", "me": "status",
    "help": "help", "h": "help", "?": "help", "commands": "help",
    "save": "save", "load": "load", "restore": "load",
    "rest": "rest", "sleep": "rest", "camp": "rest", "r": "rest",
    "quit": "quit", "q": "quit", "exit": "quit",
    "again": "again", "g": "again",
}

# Two-word verbs, checked before single words.
PHRASES = {
    ("pick", "up"): "take",
    ("look", "at"): "examine",
    ("look", "in"): "examine",
    ("look", "inside"): "examine",
    ("talk", "to"): "talk",
    ("talk", "with"): "talk",
    ("speak", "to"): "talk",
    ("speak", "with"): "talk",
    ("put", "down"): "drop",
    ("put", "on"): "equip",
    ("take", "off"): "unequip",
    ("run", "away"): "flee",
    ("go", "back"): "flee_or_back",
}

FILLER = {"the", "a", "an", "to", "at", "some", "my", "your", "that", "this", "up", "please"}
TARGET_SPLIT = {"on", "with", "against", "into", "in", "about", "at"}

# Verbs that need nothing after them; extra words are tolerated.
_NO_OBJECT = {"look", "inventory", "status", "help", "quit", "map", "defend", "again"}


@dataclass
class Command:
    verb: str | None
    noun: str | None = None
    target: str | None = None
    raw: str = ""
    unknown: str | None = None  # the word we couldn't understand

    def suggestion(self):
        if not self.unknown:
            return None
        close = difflib.get_close_matches(self.unknown, [v for v in VERBS if len(v) > 2], n=1,
                                          cutoff=0.75)
        return close[0] if close else None


def _words(text):
    return re.findall(r"[a-z0-9'?]+", text.lower().replace("’", "'"))


def parse(text):
    raw = text.strip()
    words = _words(raw)
    if not words:
        return Command(None, raw=raw)

    # A bare direction ("n", "north") is movement.
    if len(words) == 1 and words[0] in DIRECTION_WORDS:
        return Command("go", DIRECTION_WORDS[words[0]], raw=raw)

    verb = None
    rest = words[1:]
    if len(words) >= 2 and (words[0], words[1]) in PHRASES:
        verb = PHRASES[(words[0], words[1])]
        rest = words[2:]
    elif words[0] in VERBS:
        verb = VERBS[words[0]]
    else:
        return Command(None, raw=raw, unknown=words[0])

    if verb == "flee_or_back":
        return Command("go", "back", raw=raw)

    # "run north" is movement (or fleeing in that direction); "run" alone is fleeing.
    if verb == "flee" and rest and rest[0] in DIRECTION_WORDS:
        return Command("go", DIRECTION_WORDS[rest[0]], raw=raw)

    if verb == "go":
        for w in rest:
            if w in DIRECTION_WORDS:
                return Command("go", DIRECTION_WORDS[w], raw=raw)
        noun = " ".join(w for w in rest if w not in FILLER) or None
        return Command("go", noun, raw=raw)

    # "look sword" / "look at sword" means examine; "look around" is just look.
    if verb == "look" and rest and rest[0] not in ("around", "about", "room", "here"):
        verb = "examine"

    if verb in _NO_OBJECT:
        return Command(verb, raw=raw)

    noun_words, target_words, splitting = [], [], False
    for w in rest:
        if w in TARGET_SPLIT and noun_words:
            splitting = True
            continue
        if w in FILLER:
            continue
        (target_words if splitting else noun_words).append(w)

    noun = " ".join(noun_words) or None
    target = " ".join(target_words) or None
    return Command(verb, noun, target, raw=raw)


def normalise(name):
    """Lower-case and strip apostrophes so "knight's" matches "knights"."""
    return re.sub(r"\s+", " ", name.lower().replace("'", "").replace("’", "")).strip()
