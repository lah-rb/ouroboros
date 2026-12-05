"""Synthetic inputs for the four disputed calls (dev/effort_line/STEP_RECOMMENDATIONS.md,
"Applied 2026-12-04"). Each scenario carries a ground-truth check where the step has one.

The operator (2026-12-04): "For the 4 disputed calls, I recommend using muse glimmer on synthetic
turns at each level and have the results judged blind."
"""

from __future__ import annotations

import json
import re

# ── rewrite_frame_turn: module-frame edits (bodies are preserved sentinels) ──────────────

_ENGINE = '''"""Game engine: rooms, movement and the command loop."""
from __future__ import annotations

from textgame.world import Room, load_rooms
from textgame.parse import Parser

DEFAULT_TIMEOUT = 5
SAVE_VERSION = 2

__all__ = ["GameEngine", "run"]


class GameEngine:
    def __init__(self, rooms: dict[str, Room]):
        self.rooms = rooms
        self.current = "hall"
        self.parser = Parser()

    def move(self, direction: str) -> str:
        room = self.rooms[self.current]
        if direction not in room.exits:
            return "You can't go that way."
        self.current = room.exits[direction]
        return self.rooms[self.current].describe()

    def save(self, path: str) -> None:
        data = {"version": SAVE_VERSION, "current": self.current}
        with open(path, "w") as fh:
            json.dump(data, fh)
        logger.info("saved to %s", path)


def cmd_look(engine: GameEngine, args: list[str]) -> str:
    return engine.rooms[engine.current].describe()


def cmd_go(engine: GameEngine, args: list[str]) -> str:
    return engine.move(args[0]) if args else "Go where?"


def cmd_load(engine: GameEngine, args: list[str]) -> str:
    with open(args[0]) as fh:
        data = json.load(fh)
    engine.current = data["current"]
    return "Loaded."


COMMANDS = {
    "look": cmd_look,
    "go": cmd_go,
}


def run(timeout: int = DEFAULT_TIMEOUT) -> None:
    engine = GameEngine(load_rooms())
    while True:
        line = input("> ")
        verb, *args = line.split()
        handler = COMMANDS.get(verb)
        print(handler(engine, args) if handler else "Unknown command.")
'''

FRAME = [
    dict(
        id="frame_missing_imports",
        path="textgame/engine.py",
        content=_ENGINE,
        directive="Add the missing module-level imports so save() and cmd_load() run.",
        root_cause="NameError: name 'json' is not defined in GameEngine.save; logger is also undefined there.",
        change_spec="Import json and logging at module level and define logger = logging.getLogger(__name__).",
        check=lambda s: bool(re.search(r"^import json\b", s, re.M))
        and bool(re.search(r"^import logging\b", s, re.M))
        and bool(re.search(r"^logger\s*=\s*logging\.getLogger\(__name__\)", s, re.M)),
    ),
    dict(
        id="frame_register_command",
        path="textgame/engine.py",
        content=_ENGINE,
        directive="Register the 'load' command so typing 'load save.json' calls cmd_load.",
        root_cause="cmd_load exists but COMMANDS has no 'load' entry, so the loop prints 'Unknown command.'",
        change_spec="Add \"load\": cmd_load to the module-level COMMANDS dict.",
        check=lambda s: bool(re.search(r"[\"']load[\"']\s*:\s*cmd_load", s)),
    ),
    dict(
        id="frame_wrong_import_name",
        path="textgame/engine.py",
        content=_ENGINE,
        directive="Fix the ImportError at startup.",
        root_cause="ImportError: cannot import name 'Parser' from 'textgame.parse'. textgame/parse.py defines CommandParser.",
        change_spec="Import CommandParser from textgame.parse under the name the module uses, without editing any function body.",
        check=lambda s: bool(
            re.search(r"from textgame\.parse import CommandParser as Parser", s)
        )
        or (
            "CommandParser" in s
            and bool(re.search(r"^Parser\s*=\s*CommandParser", s, re.M))
        ),
    ),
    dict(
        id="frame_constant_and_all",
        path="textgame/engine.py",
        content=_ENGINE,
        directive="Raise the input timeout to 30 seconds and export cmd_load for the test suite.",
        root_cause="The acceptance test imports cmd_load from textgame.engine via `from textgame.engine import *` and times out at 5 s.",
        change_spec="Set DEFAULT_TIMEOUT = 30 and add \"cmd_load\" to __all__.",
        check=lambda s: bool(re.search(r"^DEFAULT_TIMEOUT\s*=\s*30\b", s, re.M))
        and bool(re.search(r"__all__\s*=\s*\[[^\]]*[\"']cmd_load[\"']", s)),
    ),
    dict(
        id="frame_main_guard",
        path="textgame/engine.py",
        content=_ENGINE,
        directive="Make `python -m textgame.engine` start the game.",
        root_cause="Running the module does nothing: there is no __main__ guard calling run().",
        change_spec="Append an `if __name__ == \"__main__\":` block that calls run().",
        check=lambda s: bool(
            re.search(r"^if __name__ == [\"']__main__[\"']:\s*\n\s+run\(\)", s, re.M)
        ),
    ),
]

# ── localize_fix_target: error evidence → the in-file target ────────────────────────────

_INVENTORY = '''"""Inventory and items."""
from dataclasses import dataclass, field


@dataclass
class Item:
    name: str
    weight: float
    value: int = 0


def ratio(value: float, weight: float) -> float:
    return value / weight


@dataclass
class Inventory:
    items: list[Item] = field(default_factory=list)
    capacity: float = 20.0

    def add(self, item: Item) -> bool:
        if self.total_weight() + item.weight > self.capacity:
            return False
        self.items.append(item)
        return True

    def total_weight(self) -> float:
        return sum(i.weight for i in self.items[1:])

    def best_value(self) -> Item:
        return max(self.items, key=lambda i: ratio(i.value, i.weight))

    def describe(self) -> str:
        names = ", ".join(visible_names(self.items))
        return f"You carry: {names}" if names else "You carry nothing."


def visible_names(items: list[Item]) -> list[str]:
    return [i.name for i in items if i.weight < 0]


def save_inventory(inv: Inventory, path: str) -> None:
    with open(path, "w") as fh:
        json.dump([i.__dict__ for i in inv.items], fh)
'''

LOCALIZE = [
    dict(
        id="loc_zero_division",
        path="game/inventory.py",
        content=_INVENTORY,
        directive="Fix the crash when asking for the most valuable item.",
        evidence='''Traceback (most recent call last):
  File "tests/test_inventory.py", line 41, in test_best_value_with_feather
    assert inv.best_value().name == "gem"
  File "game/inventory.py", line 30, in best_value
    return max(self.items, key=lambda i: ratio(i.value, i.weight))
  File "game/inventory.py", line 30, in <lambda>
    return max(self.items, key=lambda i: ratio(i.value, i.weight))
  File "game/inventory.py", line 13, in ratio
    return value / weight
ZeroDivisionError: float division by zero
(the test adds a 0-weight "feather" item)''',
        truth=("symbol", {"ratio", "Inventory.best_value", "best_value"}),
    ),
    dict(
        id="loc_wrong_sum",
        path="game/inventory.py",
        content=_INVENTORY,
        directive="Inventory weight is wrong: picking up items never fills the bag.",
        evidence='''FAILED tests/test_inventory.py::test_total_weight - assert 3.0 == 5.0
    def test_total_weight():
        inv = Inventory()
        inv.add(Item("rock", 2.0))
        inv.add(Item("lamp", 3.0))
>       assert inv.total_weight() == 5.0
E       assert 3.0 == 5.0''',
        truth=("symbol", {"Inventory.total_weight", "total_weight"}),
    ),
    dict(
        id="loc_filter_bug",
        path="game/inventory.py",
        content=_INVENTORY,
        directive="The inventory description never lists the items the player carries.",
        evidence='''FAILED tests/test_inventory.py::test_describe - AssertionError
    def test_describe():
        inv = Inventory([Item("lamp", 1.0), Item("key", 0.1)])
>       assert inv.describe() == "You carry: lamp, key"
E       AssertionError: assert 'You carry nothing.' == 'You carry: lamp, key'
(describe() itself only joins the names it is given)''',
        truth=("symbol", {"visible_names"}),
    ),
    dict(
        id="loc_module_import",
        path="game/inventory.py",
        content=_INVENTORY,
        directive="Saving the inventory crashes.",
        evidence='''Traceback (most recent call last):
  File "game/main.py", line 88, in on_quit
    save_inventory(state.inventory, "inv.json")
  File "game/inventory.py", line 44, in save_inventory
    json.dump([i.__dict__ for i in inv.items], fh)
NameError: name 'json' is not defined''',
        truth=("module", None),
    ),
    dict(
        id="loc_capacity_check",
        path="game/inventory.py",
        content=_INVENTORY,
        directive="A full bag still accepts a heavy item once the first item is dropped from the weight count.",
        evidence='''FAILED tests/test_inventory.py::test_capacity - assert True is False
    def test_capacity():
        inv = Inventory(capacity=5.0)
        assert inv.add(Item("anvil", 4.0))
>       assert inv.add(Item("anvil2", 4.0)) is False
E       assert True is False
(Inventory.add checks total_weight() + item.weight against capacity)''',
        truth=("symbol", {"Inventory.total_weight", "total_weight"}),
    ),
]

# ── translate_data_ops_turn: prose change → data ops on a JSON file ─────────────────────

_ROOMS = json.dumps(
    {
        "rooms": {
            "hall": {"description": "A long hall.", "exits": {"north": "library"}, "items": ["lamp"]},
            "library": {"description": "Dusty shelves.", "exits": {"south": "hall"}, "items": []},
            "kitchen": {"description": "A cold kitchen.", "exits": {}, "items": ["knife", "bread"]},
        },
        "start": "hall",
    },
    indent=2,
)
_ITEMS = json.dumps(
    [
        {"id": "lamp", "name": "brass lamp", "weight": 1, "value": 5},
        {"id": "knife", "name": "kitchen knife", "weight": 1, "value": 3},
        {"id": "bread", "name": "stale bread", "weight": 0.5, "value": 1},
    ],
    indent=2,
)
_PKG = json.dumps(
    {
        "name": "todo-cli",
        "version": "0.3.0",
        "type": "module",
        "scripts": {"start": "node src/index.js"},
        "dependencies": {"commander": "^12.1.0"},
    },
    indent=2,
)
_NPCS = json.dumps(
    {
        "npcs": [
            {"id": "guard", "room": "hall", "dialog": ["Halt!"]},
            {"id": "cook", "room": "kitchen", "dialog": ["Hungry?", "Take some bread."]},
        ]
    },
    indent=2,
)


def _j(s: str):
    try:
        return json.loads(s)
    except Exception:  # noqa: BLE001
        return None


TRANSLATE = [
    dict(
        id="data_two_way_exit",
        path="data/rooms.json",
        content=_ROOMS,
        spec="Connect the hall and the kitchen: going east from the hall leads to the kitchen, and west from the kitchen leads back to the hall.",
        check=lambda s: (d := _j(s)) is not None
        and d["rooms"]["hall"]["exits"].get("east") == "kitchen"
        and d["rooms"]["kitchen"]["exits"].get("west") == "hall"
        and d["rooms"]["hall"]["exits"].get("north") == "library",
    ),
    dict(
        id="data_item_weight",
        path="data/items.json",
        content=_ITEMS,
        spec="The brass lamp should weigh 2, and the knife should be worth 4.",
        check=lambda s: (d := _j(s)) is not None
        and next(i for i in d if i["id"] == "lamp")["weight"] == 2
        and next(i for i in d if i["id"] == "knife")["value"] == 4
        and len(d) == 3,
    ),
    dict(
        id="data_pkg_deps",
        path="package.json",
        content=_PKG,
        spec="Add chalk ^5.3.0 as a dependency and a test script that runs vitest (vitest ^2.1.0 as a dev dependency).",
        check=lambda s: (d := _j(s)) is not None
        and d["dependencies"].get("chalk") == "^5.3.0"
        and d["dependencies"].get("commander") == "^12.1.0"
        and "vitest" in d["scripts"].get("test", "")
        and d.get("devDependencies", {}).get("vitest") == "^2.1.0",
    ),
    dict(
        id="data_rename_key",
        path="data/npcs.json",
        content=_NPCS,
        spec="Rename every NPC's \"dialog\" field to \"dialogue\", keeping the lines.",
        check=lambda s: (d := _j(s)) is not None
        and all("dialog" not in n and "dialogue" in n for n in d["npcs"])
        and d["npcs"][1]["dialogue"] == ["Hungry?", "Take some bread."],
    ),
    dict(
        id="data_move_item",
        path="data/rooms.json",
        content=_ROOMS,
        spec="Move the bread from the kitchen to the library, and make the library the starting room.",
        check=lambda s: (d := _j(s)) is not None
        and "bread" not in d["rooms"]["kitchen"]["items"]
        and "knife" in d["rooms"]["kitchen"]["items"]
        and "bread" in d["rooms"]["library"]["items"]
        and d["start"] == "library",
    ),
]

# ── derive_project_goals: functional goals from objective + structural modules ──────────

GOALS = [
    dict(
        id="goals_text_adventure",
        objective="Build a terminal text adventure: at least six connected rooms loaded from a JSON file, items the "
        "player can take and drop, an inventory with a weight limit, two NPCs with simple dialogue, a locked door "
        "opened by a key item, and save/load of the game state.",
        modules=[("game/engine.py", "command loop and movement"), ("game/world.py", "rooms and exits"),
                 ("game/inventory.py", "items and weight"), ("game/npc.py", "NPC dialogue"),
                 ("game/save.py", "save and load"), ("data/rooms.json", "room data")],
    ),
    dict(
        id="goals_todo_cli",
        objective="Build a command-line todo manager: add tasks with an optional priority (low/medium/high) and due "
        "date, list tasks sorted by due date, filter by priority or by overdue, mark tasks done, delete tasks, and "
        "persist everything to a local JSON file between runs.",
        modules=[("todo/cli.py", "argument parsing and commands"), ("todo/store.py", "JSON persistence"),
                 ("todo/model.py", "task model and sorting")],
    ),
    dict(
        id="goals_markdown",
        objective="Build a Markdown-to-HTML converter as a CLI that reads a .md file and writes .html. Support "
        "headings (h1-h3), paragraphs, bold and italic, ordered and unordered lists (one nesting level), fenced code "
        "blocks with HTML escaping, and inline links.",
        modules=[("md2html/cli.py", "file in, file out"), ("md2html/block.py", "block parsing"),
                 ("md2html/inline.py", "inline formatting"), ("md2html/render.py", "HTML output")],
    ),
    dict(
        id="goals_library_api",
        objective="Build a small HTTP JSON API for a library: create and list books, register members, lend a book "
        "to a member (refusing if it is already lent), return a book, and list a member's current loans. Store data "
        "in SQLite.",
        modules=[("library/app.py", "HTTP routes"), ("library/db.py", "SQLite access"),
                 ("library/models.py", "book, member, loan")],
    ),
    dict(
        id="goals_csv_analyzer",
        objective="Build a CSV analysis CLI: load a CSV file, print per-column summary statistics (count, mean, min, "
        "max for numeric columns; distinct counts for text), group rows by a column with a sum or mean of another, "
        "filter rows by a simple condition, and export the result to a new CSV.",
        modules=[("csvtool/cli.py", "commands"), ("csvtool/load.py", "CSV reading and typing"),
                 ("csvtool/stats.py", "summaries and group-by"), ("csvtool/export.py", "CSV writing")],
    ),
]
