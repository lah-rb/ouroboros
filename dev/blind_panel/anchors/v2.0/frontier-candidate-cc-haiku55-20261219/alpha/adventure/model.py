"""Plain data types for the adventure, and the mutable game state that gets saved to disk."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

SAVE_VERSION = 1
COMPASS = ("north", "south", "east", "west")


class PlayerDied(Exception):
    """The player's health reached zero. `cause` is shown on the defeat screen."""

    def __init__(self, cause: str):
        super().__init__(cause)
        self.cause = cause


class Victory(Exception):
    """The final boss has fallen."""


class QuitGame(Exception):
    """The player asked to leave the program."""


class SaveError(Exception):
    """A save file could not be read, or does not match this version of the world."""


@dataclass(frozen=True)
class Item:
    id: str
    name: str
    description: str
    kind: str  # "weapon", "armour", "heal", "key" or "special"
    keywords: tuple[str, ...] = ()
    attack: int = 0
    defense: int = 0
    heal: int = 0


@dataclass(frozen=True)
class DialogueChoice:
    label: str
    next: str | None  # id of the node it leads to, or None to end the conversation
    requires: str | None = None  # flag that must be set for this choice to appear
    hidden_if: str | None = None  # flag that hides this choice once it is set


@dataclass(frozen=True)
class DialogueNode:
    text: str
    choices: tuple[DialogueChoice, ...]
    sets: tuple[str, ...] = ()  # flags raised when this node is reached
    gives: str | None = None  # item id handed to the player when this node is reached


@dataclass(frozen=True)
class NPC:
    id: str
    name: str
    description: str
    keywords: tuple[str, ...]
    first_node: str  # node used the first time the player talks to this person
    return_node: str  # node used on every later visit
    nodes: dict[str, DialogueNode]


@dataclass(frozen=True)
class Room:
    id: str
    name: str
    description: str
    exits: dict[str, str]  # direction -> room id
    items: tuple[str, ...] = ()  # items lying here at the start of the game
    npcs: tuple[str, ...] = ()
    monsters: tuple[str, ...] = ()
    locks: dict[str, str] = field(default_factory=dict)  # direction -> item id that unlocks it


@dataclass
class PlayerState:
    hp: int
    max_hp: int
    base_attack: int
    base_defense: int
    weapon: str | None = None
    armour: str | None = None

    def attack_power(self, items: dict[str, Item]) -> int:
        bonus = items[self.weapon].attack if self.weapon else 0
        return self.base_attack + bonus

    def defense_value(self, items: dict[str, Item]) -> int:
        bonus = items[self.armour].defense if self.armour else 0
        return self.base_defense + bonus


@dataclass
class GameState:
    """Everything that changes during play. This is exactly what gets saved."""

    room: str
    previous_room: str | None
    player: PlayerState
    inventory: list[str]
    room_items: dict[str, list[str]]
    monster_hp: dict[str, int]  # wounds on monsters that are still alive
    defeated: set[str]
    unlocked: set[str]  # "room:direction" for every locked door that has been opened
    flags: set[str]  # facts learned, and dialogue milestones
    npcs_met: set[str]
    visited: set[str]
    turns: int = 0

    @classmethod
    def new(cls, start_room: str, room_items: dict[str, list[str]], player: PlayerState) -> GameState:
        return cls(
            room=start_room,
            previous_room=None,
            player=player,
            inventory=[],
            room_items=room_items,
            monster_hp={},
            defeated=set(),
            unlocked=set(),
            flags=set(),
            npcs_met=set(),
            visited={start_room},
        )

    def to_dict(self) -> dict:
        return {
            "room": self.room,
            "previous_room": self.previous_room,
            "player": asdict(self.player),
            "inventory": list(self.inventory),
            "room_items": {room: list(ids) for room, ids in self.room_items.items()},
            "monster_hp": dict(self.monster_hp),
            "defeated": sorted(self.defeated),
            "unlocked": sorted(self.unlocked),
            "flags": sorted(self.flags),
            "npcs_met": sorted(self.npcs_met),
            "visited": sorted(self.visited),
            "turns": self.turns,
        }

    @classmethod
    def from_dict(cls, data: object) -> GameState:
        try:
            player = data["player"]
            return cls(
                room=str(data["room"]),
                previous_room=data["previous_room"],
                player=PlayerState(
                    hp=int(player["hp"]),
                    max_hp=int(player["max_hp"]),
                    base_attack=int(player["base_attack"]),
                    base_defense=int(player["base_defense"]),
                    weapon=player["weapon"],
                    armour=player["armour"],
                ),
                inventory=[str(i) for i in data["inventory"]],
                room_items={str(room): [str(i) for i in ids] for room, ids in data["room_items"].items()},
                monster_hp={str(m): int(hp) for m, hp in data["monster_hp"].items()},
                defeated={str(m) for m in data["defeated"]},
                unlocked={str(d) for d in data["unlocked"]},
                flags={str(f) for f in data["flags"]},
                npcs_met={str(n) for n in data["npcs_met"]},
                visited={str(r) for r in data["visited"]},
                turns=int(data["turns"]),
            )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise SaveError(f"the save data is incomplete or malformed ({exc})") from exc
