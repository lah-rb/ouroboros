"""Mutable game state, and saving/loading it as JSON."""

import copy
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .data import ITEMS, MONSTERS, NPCS, PLAYER_BASE_ATTACK, PLAYER_MAX_HP, ROOMS, START_ROOM

SAVE_VERSION = 1


class SaveError(Exception):
    """A save file is missing, unreadable, or not a Hollowmere save."""


def _initial_room_items():
    return {rid: list(room.get("items", [])) for rid, room in ROOMS.items()}


def _initial_monsters():
    return {mid: {"hp": m["hp"], "alive": True, "met": False} for mid, m in MONSTERS.items()}


def _initial_npcs():
    return {nid: {"seen": [], "talks": 0} for nid in NPCS}


def _initial_stats():
    return {"turns": 0, "kills": 0, "damage_dealt": 0, "damage_taken": 0,
            "healed": 0, "items_used": 0}


@dataclass
class GameState:
    room: str = START_ROOM
    prev_room: str | None = None
    hp: int = PLAYER_MAX_HP
    max_hp: int = PLAYER_MAX_HP
    base_attack: int = PLAYER_BASE_ATTACK
    weapon: str | None = None
    armour: str | None = None
    inventory: list = field(default_factory=list)
    room_items: dict = field(default_factory=_initial_room_items)
    unlocked: list = field(default_factory=list)   # "room:direction"
    revealed: list = field(default_factory=list)   # "room:feature"
    visited: list = field(default_factory=list)
    monsters: dict = field(default_factory=_initial_monsters)
    npcs: dict = field(default_factory=_initial_npcs)
    flags: list = field(default_factory=list)
    stats: dict = field(default_factory=_initial_stats)

    def to_dict(self):
        return copy.deepcopy(asdict(self))

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise SaveError("save data is not an object")
        fresh = cls()
        known = {f.name for f in fields(cls)}
        values = {}
        for name in known:
            default = getattr(fresh, name)
            value = data.get(name, default)
            if default is not None and value is not None and type(value) is not type(default):
                raise SaveError(f"field '{name}' has the wrong type")
            values[name] = copy.deepcopy(value)
        state = cls(**values)
        # Fill in anything a future world update added that the save predates.
        for rid, items in fresh.room_items.items():
            state.room_items.setdefault(rid, items)
        for mid, m in fresh.monsters.items():
            state.monsters.setdefault(mid, m)
        for nid, n in fresh.npcs.items():
            state.npcs.setdefault(nid, n)
        for key, val in fresh.stats.items():
            state.stats.setdefault(key, val)
        state.validate()
        return state

    def validate(self):
        if self.room not in ROOMS:
            raise SaveError(f"unknown room '{self.room}'")
        if self.prev_room is not None and self.prev_room not in ROOMS:
            raise SaveError(f"unknown room '{self.prev_room}'")
        carried = list(self.inventory) + [i for i in (self.weapon, self.armour) if i]
        for rid, items in self.room_items.items():
            if rid not in ROOMS:
                raise SaveError(f"unknown room '{rid}'")
            carried.extend(items)
        for item in carried:
            if item not in ITEMS:
                raise SaveError(f"unknown item '{item}'")
        if self.weapon and ITEMS[self.weapon]["kind"] != "weapon":
            raise SaveError("equipped weapon is not a weapon")
        if self.armour and ITEMS[self.armour]["kind"] != "armour":
            raise SaveError("equipped armour is not armour")
        for mid, m in self.monsters.items():
            if mid not in MONSTERS or not isinstance(m, dict) or "hp" not in m or "alive" not in m:
                raise SaveError(f"bad monster entry '{mid}'")
        if not (0 < self.hp <= self.max_hp):
            raise SaveError("player health out of range")


class SaveManager:
    """Named save slots stored as JSON files in one directory."""

    def __init__(self, directory):
        self.directory = Path(directory)

    @staticmethod
    def slot_name(name):
        slug = re.sub(r"[^a-z0-9_-]+", "-", (name or "").lower()).strip("-")
        return slug or "quicksave"

    def path(self, name):
        return self.directory / f"{self.slot_name(name)}.json"

    def save(self, state, name=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.path(name)
        payload = {
            "game": "hollowmere",
            "version": SAVE_VERSION,
            "saved_at": time.strftime("%Y-%m-%d %H:%M"),
            "summary": {
                "room": ROOMS[state.room]["name"],
                "hp": state.hp,
                "max_hp": state.max_hp,
                "turns": state.stats.get("turns", 0),
            },
            "state": state.to_dict(),
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, path)  # atomic: a crash mid-save never corrupts the old file
        return path

    def load(self, name=None):
        path = self.path(name)
        if not path.exists():
            raise SaveError(f"there is no save called '{self.slot_name(name)}'")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SaveError(f"could not read '{path.name}': {exc}") from exc
        if not isinstance(payload, dict) or payload.get("game") != "hollowmere":
            raise SaveError(f"'{path.name}' is not a Hollowmere save")
        if payload.get("version") != SAVE_VERSION:
            raise SaveError(f"'{path.name}' was made by an incompatible version")
        return GameState.from_dict(payload.get("state"))

    def slots(self):
        """[(slot, summary dict)] newest first, skipping unreadable files."""
        if not self.directory.is_dir():
            return []
        found = []
        for path in self.directory.glob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                if payload.get("game") != "hollowmere":
                    continue
                summary = dict(payload.get("summary") or {})
                summary["saved_at"] = payload.get("saved_at", "?")
            except (OSError, ValueError, AttributeError):
                continue
            found.append((path.stat().st_mtime, path.stem, summary))
        found.sort(reverse=True)
        return [(slot, summary) for _, slot, summary in found]
