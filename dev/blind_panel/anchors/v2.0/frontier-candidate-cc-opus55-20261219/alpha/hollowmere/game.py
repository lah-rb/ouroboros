"""The game engine: screens, the command loop, and every player command."""

import random

from .combat import Combat
from .data import (DIRECTIONS, GAME_TITLE, ITEMS, MONSTERS, NPCS, OPPOSITE, ROOMS)
from .dialogue import Conversation
from .parser import normalise, parse
from .state import GameState, SaveError, SaveManager
from .ui import Console, bar

# Commands that are allowed mid-fight. Everything else is refused.
COMBAT_VERBS = {"attack", "defend", "flee", "use", "equip", "unequip", "examine", "look",
                "inventory", "status", "help", "map", "quit", "load", "again"}
# Commands that don't advance the turn counter.
FREE_VERBS = {"help", "status", "inventory", "look", "examine", "map", "save", "load", "quit"}

BANNER = r"""
  _   _       _ _
 | | | | ___ | | | _____      ___ __ ___   ___ _ __ ___
 | |_| |/ _ \| | |/ _ \ \ /\ / / '_ ` _ \ / _ \ '__/ _ \
 |  _  | (_) | | | (_) \ V  V /| | | | | |  __/ | |  __/
 |_| |_|\___/|_|_|\___/ \_/\_/ |_| |_| |_|\___|_|  \___|
"""

PROLOGUE = (
    "For a hundred years, the fog has not lifted from Hollowmere.\n\n"
    "They say Lord Varric made a bargain to rule forever, and that the bargain was kept. "
    "They say the villagers went hollow one by one and wandered up the hill to serve him. "
    "They say nobody who climbs to the castle comes back down.\n\n"
    "You came anyway.\n\n"
    "Your boots are soaked, your hands are empty, and the last cart driver willing to bring "
    "you this far is already a lantern disappearing down the road behind you. Ahead, a "
    "signpost leans out of the mist."
)

HELP_TEXT = [
    ("Moving", ["north, south, east, west   (or just n, s, e, w)",
                "go back                     return the way you came"]),
    ("Looking", ["look (l)                    describe where you are",
                 "examine <thing> (x)         study an item, person, or feature",
                 "map (m)                     show the places you've been"]),
    ("Items", ["take <item> / take all      pick things up",
               "drop <item>                 put something down",
               "use <item>                  drink a potion, use a key...",
               "equip <item>                wield a weapon or wear armour",
               "unequip <item>              take it off again",
               "inventory (i)               see what you're carrying"]),
    ("People", ["talk to <name>              start a conversation"]),
    ("Fighting", ["attack (a)                  strike your opponent",
                  "defend (d)                  brace: take far less damage this turn",
                  "use <item>                  heal mid-fight (costs your turn)",
                  "flee                        run back the way you came"]),
    ("Resting", ["rest                        recover fully in a safe place (the inn, the chapel)"]),
    ("Game", ["status (st)                 health, gear, and location",
              "save [name] / load [name]   save or restore your progress",
              "again (g)                   repeat your last command",
              "help (?)  /  quit"]),
]


class Game:
    def __init__(self, console=None, rng=None, save_dir="saves"):
        self.con = console or Console()
        self.rng = rng or random.Random()
        self.saves = SaveManager(save_dir)
        self.state = GameState()
        self.combat = None
        self.outcome = None
        self.last_command = None
        self.death_cause = None
        self.encounter_hp = None  # health when the current fight began

    # ======================================================================
    # Top-level flow: title -> play -> victory/defeat -> ...
    # ======================================================================

    def run(self):
        try:
            action = self.title_screen()
            while action != "quit":
                if action == "new":
                    self.new_game()
                elif action == "load":
                    if not self.load_menu():
                        action = self.title_screen()
                        continue
                outcome = self.play()
                if outcome == "won":
                    action = self.victory_screen()
                elif outcome == "dead":
                    action = self.defeat_screen()
                else:
                    action = "quit"
        except (EOFError, KeyboardInterrupt):
            self.con.raw()
        self.con.raw()
        self.con.say("The fog closes behind you. Farewell, traveller.", "dim")

    def title_screen(self):
        con = self.con
        while True:
            con.raw()
            for line in BANNER.strip("\n").splitlines():
                con.raw(line, "yellow", "bold")
            con.raw()
            con.raw("            ~  THE HOLLOW KING  ~", "bold")
            con.raw("   A tale of fog, iron, and the light that waits", "dim")
            con.raw()
            has_saves = bool(self.saves.slots())
            con.raw("   [1] New game")
            con.raw("   [2] Continue" if has_saves else "   [2] Continue (no saves yet)",
                    "" if has_saves else "dim")
            con.raw("   [3] How to play")
            con.raw("   [4] Quit")
            con.raw()
            choice = con.ask("Choose > ").strip().lower()
            if choice in ("1", "n", "new", "new game", "start", "play"):
                return "new"
            if choice in ("2", "c", "continue", "load"):
                if has_saves:
                    return "load"
                con.say("There are no saved games yet.", "dim")
            elif choice in ("3", "h", "help", "how", "how to play"):
                self.how_to_play()
            elif choice in ("4", "q", "quit", "exit"):
                return "quit"
            else:
                con.say("Type a number from 1 to 4.", "dim")

    def how_to_play(self):
        con = self.con
        con.raw()
        con.rule("HOW TO PLAY", "yellow")
        con.say("Hollowmere is a text adventure. You explore by typing short commands, and "
                "the game describes what happens. Explore, collect gear, talk to the people "
                "you meet, and defeat the Hollow King.")
        con.raw()
        con.say("Listen carefully to the people of Hollowmere. The King cannot be beaten "
                "with steel alone, and they know what he fears.", "yellow")
        con.raw()
        self.print_command_list()
        con.pause()

    def load_menu(self):
        con = self.con
        slots = self.saves.slots()
        if not slots:
            con.say("There are no saved games.", "dim")
            return False
        con.raw()
        con.rule("SAVED GAMES", "yellow")
        for i, (slot, s) in enumerate(slots, 1):
            con.raw(f"  [{i}] {slot:<14} {s.get('room', '?'):<28} "
                    f"HP {s.get('hp', '?')}/{s.get('max_hp', '?')}  "
                    f"turn {s.get('turns', '?')}  ({s.get('saved_at', '?')})")
        con.raw("  [0] Back")
        while True:
            answer = con.ask("Load which? > ").strip().lower()
            if answer in ("0", "", "b", "back"):
                return False
            if answer.isdigit() and 1 <= int(answer) <= len(slots):
                slot = slots[int(answer) - 1][0]
            elif any(answer == s for s, _ in slots):
                slot = answer
            else:
                con.say(f"Choose 1-{len(slots)}, or 0 to go back.", "dim")
                continue
            try:
                self.restore(self.saves.load(slot))
            except SaveError as exc:
                con.say(f"Couldn't load that save: {exc}.", "red")
                return False
            con.say(f"Loaded '{slot}'.", "green")
            return True

    def new_game(self):
        self.restore(GameState())
        con = self.con
        con.raw()
        con.rule("PROLOGUE", "dim")
        con.say(PROLOGUE, "italic")
        con.raw()
        con.pause()
        con.say("(New to text adventures? Type HELP at any time to see what you can do.)", "dim")

    def restore(self, state):
        self.state = state
        self.combat = None
        self.outcome = None
        self.last_command = None
        self.death_cause = None

    def play(self):
        self.outcome = None
        self.arrive(first_look=True)
        while self.outcome is None:
            self.execute(self.con.ask(self.prompt()))
        return self.outcome

    def prompt(self):
        if self.combat:
            return f"[HP {self.state.hp}/{self.state.max_hp}] ⚔ > "
        return f"[HP {self.state.hp}/{self.state.max_hp}] > "

    def victory_screen(self):
        con = self.con
        con.raw()
        con.raw("═" * con.width, "yellow")
        con.raw("VICTORY".center(con.width), "yellow", "bold")
        con.raw("═" * con.width, "yellow")
        con.raw()
        con.say(
            "The shade comes apart like smoke in a gale. For a moment you hear a voice that "
            "is only a man's, old and frightened, and then nothing at all. The crown of cold "
            "fire drops to the floor and goes out.\n\n"
            "Light is coming in through the high windows. Real light, thin and grey and then "
            "gold. Down in the valley the fog is lifting off the drowned fields for the first "
            "time in a hundred years.\n\n"
            "At the chapel, Brother Aldric stands in the doorway with his face turned to the "
            "sun. At the Drowned Lantern, Wren climbs onto the roof to watch it rise, and "
            "lets the old lantern over the door go out.\n\n"
            "Hollowmere is free.", "yellow")
        con.raw()
        self.print_run_stats()
        con.raw()
        con.say("Thank you for playing.", "bold")
        return self.end_menu(allow_load=False)

    def defeat_screen(self):
        con = self.con
        room = ROOMS[self.state.room]["name"]
        con.raw()
        con.raw("═" * con.width, "red")
        con.raw("YOU HAVE FALLEN".center(con.width), "red", "bold")
        con.raw("═" * con.width, "red")
        con.raw()
        con.say(f"You were slain by {self.death_cause or 'your wounds'} in {room}.", "red")
        con.say("The fog closes over Hollowmere. Somewhere above it, in a hall of iron, the "
                "Hollow King settles back onto his throne to wait for the next one.")
        hint = self.defeat_hint()
        if hint:
            con.raw()
            con.say(hint, "dim")
        con.raw()
        self.print_run_stats()
        return self.end_menu(allow_load=True)

    def defeat_hint(self):
        king = self.state.monsters["king"]
        if self.encounter_hp is not None and self.encounter_hp < self.state.max_hp * 0.6:
            return ("You went into that fight already wounded. Resting at the inn or the "
                    "chapel restores you completely.")
        if self.state.room == "throne" and king.get("phase", 1) == 2 and not king.get("pinned"):
            return ("Steel could not hold the shadow. Someone in Hollowmere knew what could.")
        if self.state.room == "mine":
            return "The troll telegraphs its biggest swing. Bracing (DEFEND) at the right moment matters."
        if self.state.room == "crypt":
            return "The Warden fights to a rhythm. Strike when its shield is down; heal when it's up."
        if self.state.room == "throne":
            return "When the King raises his greatsword, brace yourself."
        if self.state.room == "woods" and not self.state.weapon:
            return "Fighting bare-handed is brave. A weapon would be braver."
        return None

    def print_run_stats(self):
        s = self.state.stats
        slain = sum(1 for m in self.state.monsters.values() if not m["alive"])
        self.con.raw(f"  Turns taken      {s['turns']}")
        self.con.raw(f"  Foes defeated    {slain} of {len(MONSTERS)}")
        self.con.raw(f"  Damage dealt     {s['damage_dealt']}")
        self.con.raw(f"  Damage taken     {s['damage_taken']}")
        self.con.raw(f"  Health restored  {s['healed']}")

    def end_menu(self, allow_load):
        con = self.con
        has_saves = allow_load and bool(self.saves.slots())
        con.raw()
        con.raw("   [R] Restart from the beginning")
        if has_saves:
            con.raw("   [L] Load a saved game")
        con.raw("   [T] Title screen")
        con.raw("   [Q] Quit")
        while True:
            choice = con.ask("> ").strip().lower()
            if choice in ("r", "restart", "new", "again", "play again", "y", "yes"):
                return "new"
            if has_saves and choice in ("l", "load"):
                return "load"
            if choice in ("t", "title", "menu"):
                return self.title_screen()
            if choice in ("q", "quit", "exit", "n", "no"):
                return "quit"
            con.say("Type R to restart" + (", L to load" if has_saves else "")
                    + ", T for the title screen, or Q to quit.", "dim")

    # ======================================================================
    # Command dispatch
    # ======================================================================

    def execute(self, line):
        cmd = parse(line or "")
        if cmd.verb is None and not cmd.unknown:
            return
        if cmd.verb == "again":
            if not self.last_command:
                self.con.say("There's nothing to repeat yet.", "dim")
                return
            cmd = self.last_command
        if cmd.verb is None:
            hint = cmd.suggestion()
            msg = f"I don't know how to \"{cmd.unknown}\"."
            if hint:
                msg += f" Did you mean \"{hint}\"?"
            self.con.say(msg + " Type HELP to see what you can do.", "dim")
            return
        if cmd.verb not in ("quit", "save", "load"):
            self.last_command = cmd

        if self.combat and cmd.verb not in COMBAT_VERBS:
            self.refuse_in_combat(cmd)
            return

        handler = getattr(self, "cmd_" + cmd.verb)
        took_turn = handler(cmd)
        if cmd.verb not in FREE_VERBS:
            self.state.stats["turns"] += 1
        if self.combat and took_turn and self.outcome is None:
            self.combat.enemy_turn()
            self.check_death()

    def refuse_in_combat(self, cmd):
        foe = self.combat.name(cap=True)
        if cmd.verb == "go":
            if cmd.noun in ("back", self.direction_to(self.state.prev_room)):
                took_turn = self.cmd_flee(cmd)
                if took_turn and self.combat:
                    self.state.stats["turns"] += 1
                    self.combat.enemy_turn()
                    self.check_death()
                return
            self.con.say(f"{foe} blocks your way! Fight it, or FLEE back the way you came.",
                         "yellow")
        elif cmd.verb == "talk":
            self.con.say(f"{foe} is not in a talking mood.", "yellow")
        elif cmd.verb == "save":
            self.con.say("You can't save in the middle of a fight.", "yellow")
        else:
            self.con.say(f"Not now! {foe} is right in front of you. (ATTACK, DEFEND, USE an "
                         "item, or FLEE.)", "yellow")

    def check_death(self):
        if self.state.hp <= 0 and self.outcome is None:
            self.state.hp = 0
            self.death_cause = self.combat.name() if self.combat else None
            self.combat = None
            self.outcome = "dead"

    def win(self):
        self.outcome = "won"

    # ======================================================================
    # World helpers
    # ======================================================================

    @property
    def room(self):
        return ROOMS[self.state.room]

    def flagset(self):
        s = self.state
        flags = set(s.flags)
        flags.update(f"defeated:{m}" for m, st in s.monsters.items() if not st["alive"])
        flags.update(f"has:{i}" for i in s.inventory)
        flags.update(f"has:{i}" for i in (s.weapon, s.armour) if i)
        flags.update(f"unlocked:{u}" for u in s.unlocked)
        flags.update(f"revealed:{r}" for r in s.revealed)
        for npc, mem in s.npcs.items():
            flags.update(f"seen:{npc}:{node}" for node in mem["seen"])
        return flags

    def set_flag(self, flag):
        if flag not in self.state.flags:
            self.state.flags.append(flag)

    def has(self, item):
        return item in self.state.inventory or item in (self.state.weapon, self.state.armour)

    def remove_from_inventory(self, item):
        if item in self.state.inventory:
            self.state.inventory.remove(item)

    def attack_power(self):
        bonus = ITEMS[self.state.weapon]["attack"] if self.state.weapon else 0
        return self.state.base_attack + bonus

    def defence(self):
        return ITEMS[self.state.armour]["defence"] if self.state.armour else 0

    def roll_attack(self):
        """(damage, was_critical). Damage 0 means a miss."""
        if self.rng.random() < 0.08:
            return 0, False
        dmg = max(1, self.attack_power() + self.rng.randint(-1, 2))
        if self.rng.random() < 0.10:
            return dmg * 2, True
        return dmg, False

    def monster_here(self):
        mid = self.room.get("monster")
        if mid and self.state.monsters[mid]["alive"]:
            return mid
        return None

    def npcs_here(self):
        return [nid for nid, npc in NPCS.items() if npc["room"] == self.state.room]

    def direction_to(self, room_id):
        for direction, dest in self.room["exits"].items():
            if dest == room_id:
                return direction
        return None

    def is_locked(self, room_id, direction):
        room = ROOMS[room_id]
        return (direction in room.get("locked", {})
                and f"{room_id}:{direction}" not in self.state.unlocked)

    def item_list(self, ids):
        counts = {}
        for i in ids:
            counts[i] = counts.get(i, 0) + 1
        parts = []
        for i, n in counts.items():
            parts.append(ITEMS[i]["name"] + (f" ×{n}" if n > 1 else ""))
        return parts

    # ---- name resolution ------------------------------------------------

    def resolve(self, noun, candidates):
        """Match a typed noun against {id: [names]}. Returns a list of matching ids."""
        n = normalise(noun)
        words = n.split()
        exact, partial = [], []
        for cid, names in candidates.items():
            norm_names = [normalise(x) for x in names]
            if n in norm_names:
                exact.append(cid)
            elif any(all(w in name.split() for w in words) for name in norm_names) or \
                    any(name.startswith(n) for name in norm_names if len(n) >= 3):
                partial.append(cid)
        return exact or partial

    def unique_alias(self, item_id):
        """The shortest-to-type name that refers to this item and no other."""
        others = {normalise(a) for i, it in ITEMS.items() if i != item_id
                  for a in [it["name"]] + it["aliases"]}
        for alias in ITEMS[item_id]["aliases"]:
            if normalise(alias) not in others:
                return alias
        return ITEMS[item_id]["name"].lower()

    def item_names(self, item_id):
        return [ITEMS[item_id]["name"]] + ITEMS[item_id]["aliases"]

    def pick_one(self, noun, ids, where):
        """Resolve noun among item ids; print a helpful message and return None on failure."""
        matches = self.resolve(noun, {i: self.item_names(i) for i in dict.fromkeys(ids)})
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = " or ".join(ITEMS[m]["name"] for m in matches)
            self.con.say(f"Which do you mean: {names}?", "dim")
            return None
        self.con.say(f"You don't see any \"{noun}\" {where}.", "dim")
        return None

    # ======================================================================
    # Moving and describing
    # ======================================================================

    def arrive(self, first_look=False):
        """Describe the current room and trigger any encounter in it."""
        first_visit = self.state.room not in self.state.visited
        if first_visit:
            self.state.visited.append(self.state.room)
        self.describe_room(full=first_visit or first_look)
        mid = self.monster_here()
        if mid and not self.combat:
            self.combat = Combat(self, mid)
            self.combat.begin()

    def move_to(self, room_id, fleeing=False):
        self.state.prev_room = self.state.room
        self.state.room = room_id
        if fleeing:
            self.con.say(f"You stumble back to {ROOMS[room_id]['name']}, breathing hard.",
                         "dim")
        self.arrive()

    def describe_room(self, full=True):
        con = self.con
        room = self.room
        con.raw()
        con.raw(f"== {room['name']} ==", "bold", "yellow")
        flags = self.flagset()
        extras = [v["text"] for v in room.get("variants", [])
                  if ("when" not in v or v["when"] in flags)
                  and ("unless" not in v or v["unless"] not in flags)]
        if full:
            con.say(" ".join([room["desc"]] + extras))
        elif extras:
            con.say(" ".join(extras))
        if self.combat:
            con.say(self.combat.data["present"], "red")
        for nid in self.npcs_here():
            con.say(NPCS[nid]["present"], NPCS[nid].get("colour", "cyan"))
        items = self.state.room_items[self.state.room]
        if items:
            con.say("You see: " + ", ".join(self.item_list(items)) + ".", "cyan")
        exits = []
        for d in DIRECTIONS:
            if d in room["exits"]:
                dest = room["exits"][d]
                label = d
                if self.is_locked(self.state.room, d):
                    label += " (locked)"
                elif dest in self.state.visited:
                    label += f" ({ROOMS[dest]['short']})"
                exits.append(label)
        con.say("Exits: " + ", ".join(exits), "green")

    def cmd_go(self, cmd):
        direction = cmd.noun
        if direction is None:
            self.con.say("Go where? " + self.exits_hint(), "dim")
            return False
        if direction == "back":
            direction = self.direction_to(self.state.prev_room)
            if direction is None:
                self.con.say("There's no obvious way back from here. " + self.exits_hint(),
                             "dim")
                return False
        if direction not in DIRECTIONS:
            # "go chapel" / "go to the inn" - match against neighbouring rooms.
            for d, dest in self.room["exits"].items():
                names = [ROOMS[dest]["name"], ROOMS[dest]["short"]]
                if dest in self.state.visited and self.resolve(direction, {dest: names}):
                    direction = d
                    break
            else:
                self.con.say(f"I don't know the way to \"{cmd.noun}\". " + self.exits_hint(),
                             "dim")
                return False
        if direction not in self.room["exits"]:
            self.con.say(f"You can't go {direction} from here. " + self.exits_hint(), "dim")
            return False
        if self.is_locked(self.state.room, direction):
            lock = self.room["locked"][direction]
            if self.has(lock["key"]):
                self.unlock(self.state.room, direction, lock["key"])
            else:
                self.con.say(lock["text"], "yellow")
                return False
        dest = self.room["exits"][direction]
        if MONSTERS.get(ROOMS[dest].get("monster", ""), {}).get("boss") \
                and self.state.monsters[ROOMS[dest]["monster"]]["alive"] \
                and not self.state.monsters[ROOMS[dest]["monster"]].get("met"):
            if not self.confirm_boss():
                return False
        self.move_to(dest)
        return False

    def exits_hint(self):
        return "Exits: " + ", ".join(d for d in DIRECTIONS if d in self.room["exits"]) + "."

    def confirm_boss(self):
        con = self.con
        con.raw()
        con.say("Beyond the portcullis, the dark hall waits. You can feel something in there, "
                "listening. Once you step inside and the doors close, it will be a fight to "
                "the end.", "magenta")
        con.say("(Now would be a good moment to SAVE.)", "dim")
        answer = con.ask("Enter the Throne Hall? (y/n) > ").strip().lower()
        if answer in ("y", "yes"):
            return True
        con.say("You step back from the threshold. Not yet.", "dim")
        return False

    def unlock(self, room_id, direction, key):
        self.state.unlocked.append(f"{room_id}:{direction}")
        self.con.say(f"You fit the {ITEMS[key]['name']} into the crown-shaped lock. It turns "
                     "with a shriek of rust, and the portcullis grinds upward into the "
                     "arch. The way north is open.", "green")

    def cmd_look(self, cmd):
        self.describe_room(full=True)
        return False

    def cmd_map(self, cmd):
        con = self.con
        grid = {room["pos"]: rid for rid, room in ROOMS.items()}
        cols = max(x for x, _ in grid) + 1
        rows = max(y for _, y in grid) + 1
        visited = set(self.state.visited)
        known = set(visited)
        for rid in visited:
            known.update(ROOMS[rid]["exits"].values())
        width = 15

        def linked(a, b, direction):
            return (a and b and ROOMS[a]["exits"].get(direction) == b
                    and (a in visited or b in visited))

        con.raw()
        con.rule("MAP", "yellow")
        for y in range(rows):
            line, below = "", ""
            for x in range(cols):
                rid = grid.get((x, y))
                label = ""
                if rid in known:
                    name = ROOMS[rid]["short"] if rid in visited else "?"
                    label = f"[*{name}*]" if rid == self.state.room else f"[{name}]"
                cell = label.center(width)
                # Draw corridors right up to the room labels on either side.
                if x > 0 and linked(grid.get((x - 1, y)), rid, "east"):
                    stripped = cell.lstrip()
                    cell = "─" * (width - len(stripped)) + stripped
                if x < cols - 1 and linked(rid, grid.get((x + 1, y)), "east"):
                    stripped = cell.rstrip()
                    cell = stripped + "─" * (width - len(stripped))
                    cell += "─"
                else:
                    cell += " "
                line += cell
                below += ("│" if linked(rid, grid.get((x, y + 1)), "south") else " ").center(width) + " "
            if line.strip():
                con.raw(line.rstrip())
            if y < rows - 1 and below.strip():
                con.raw(below.rstrip())
        con.raw()
        con.raw("  *Name* = you are here    ? = not yet explored", "dim")
        return False

    # ======================================================================
    # Examining
    # ======================================================================

    def cmd_examine(self, cmd):
        noun = cmd.noun
        if not noun:
            self.con.say("Examine what? Try \"examine <thing>\", or LOOK to see the room.", "dim")
            return False
        if normalise(noun) in ("me", "self", "myself", "yourself"):
            return self.cmd_status(cmd)
        if normalise(noun) in ("room", "around", "here", "area"):
            return self.cmd_look(cmd)

        # Items: carried first, then on the floor.
        carried = self.state.inventory + [i for i in (self.state.weapon, self.state.armour) if i]
        floor = self.state.room_items[self.state.room]
        candidates = {i: self.item_names(i) for i in dict.fromkeys(carried + floor)}
        # Characters and monsters.
        for nid in self.npcs_here():
            candidates[f"npc:{nid}"] = [NPCS[nid]["name"]] + NPCS[nid]["aliases"]
        if self.combat:
            candidates[f"mon:{self.combat.mid}"] = [MONSTERS[self.combat.mid]["name"]] + \
                MONSTERS[self.combat.mid]["aliases"]
        # Scenery.
        for fid, feat in self.room.get("features", {}).items():
            candidates[f"feat:{fid}"] = [fid] + feat["aliases"]

        matches = self.resolve(noun, candidates)
        # Prefer whatever you're holding over an identical thing on the floor.
        if len(matches) > 1:
            held = [m for m in matches if m in carried]
            matches = held if len(held) == 1 else matches
        if not matches:
            self.con.say(f"You don't see any \"{noun}\" here.", "dim")
            return False
        if len(matches) > 1:
            self.con.say("Which do you mean: " + " or ".join(self.describe_ref(m) for m in matches)
                         + "?", "dim")
            return False

        ref = matches[0]
        if ref.startswith("npc:"):
            self.con.say(NPCS[ref[4:]]["desc"])
        elif ref.startswith("mon:"):
            st = self.combat.state
            data = self.combat.data
            text = data["desc_phase2"] if st.get("phase", 1) == 2 else data["desc"]
            self.con.say(text)
            self.combat.show_bars()
        elif ref.startswith("feat:"):
            self.examine_feature(ref[5:])
        else:
            self.examine_item(ref)
        return False

    def describe_ref(self, ref):
        if ref.startswith("npc:"):
            return NPCS[ref[4:]]["name"]
        if ref.startswith("mon:"):
            return MONSTERS[ref[4:]]["name"]
        if ref.startswith("feat:"):
            return "the " + ref[5:]
        return ITEMS[ref]["name"]

    def item_stats(self, item_id):
        item = ITEMS[item_id]
        if item["kind"] == "weapon":
            return f"Weapon: +{item['attack']} attack"
        if item["kind"] == "armour":
            return f"Armour: +{item['defence']} defence"
        if item["kind"] == "healing":
            return f"Restores {item['heal']} health"
        if item["kind"] == "key":
            return "Key"
        return "Relic"

    def examine_item(self, item_id):
        item = ITEMS[item_id]
        self.con.say(item["desc"])
        note = self.item_stats(item_id)
        if item_id in (self.state.weapon, self.state.armour):
            note += " (equipped)"
        elif item_id in self.state.room_items[self.state.room] and item_id not in self.state.inventory:
            note += " (on the ground)"
        self.con.say(f"[{note}]", "dim")

    def examine_feature(self, fid):
        feat = self.room["features"][fid]
        key = f"{self.state.room}:{fid}"
        if feat.get("requires") and feat["requires"] not in self.flagset():
            self.con.say(feat.get("blocked_text", feat["desc"]))
            return
        if self.combat and feat.get("reveals"):
            self.con.say(f"You can't search anything with {self.combat.name()} at your back!",
                         "yellow")
            return
        if feat.get("reveals") and key not in self.state.revealed:
            self.state.revealed.append(key)
            self.con.say(feat["desc"])
            self.con.say(feat["reveal_text"], "green")
            self.state.room_items[self.state.room].extend(feat["reveals"])
            names = ", ".join(ITEMS[i]["name"] for i in feat["reveals"])
            self.con.say(f"(Found: {names}. Type TAKE to pick it up.)", "dim")
            return
        if feat.get("reveals"):
            self.con.say(feat.get("after_text", feat["desc"]))
            return
        self.con.say(feat["desc"])

    # ======================================================================
    # Items
    # ======================================================================

    def cmd_take(self, cmd):
        floor = self.state.room_items[self.state.room]
        if not cmd.noun:
            if len(set(floor)) == 1:
                cmd.noun = ITEMS[floor[0]]["name"]
            else:
                self.con.say("Take what?" + (" You see: " + ", ".join(self.item_list(floor)) + "."
                                             if floor else " There's nothing here to take."), "dim")
                return False
        if normalise(cmd.noun) in ("all", "everything", "items"):
            if not floor:
                self.con.say("There's nothing here to take.", "dim")
                return False
            for item in list(floor):
                self.take_item(item)
            return False
        if not floor:
            if not self.not_takeable(cmd.noun):
                self.con.say("There's nothing here to take.", "dim")
            return False
        matches = self.resolve(cmd.noun, {i: self.item_names(i) for i in dict.fromkeys(floor)})
        if not matches:
            if not self.not_takeable(cmd.noun):
                self.con.say(f"You don't see any \"{cmd.noun}\" here.", "dim")
            return False
        if len(matches) > 1:
            self.con.say("Which do you mean: " + " or ".join(ITEMS[m]["name"] for m in matches)
                         + "?", "dim")
            return False
        self.take_item(matches[0])
        return False

    def not_takeable(self, noun):
        """Explain why scenery or people can't be picked up. True if handled."""
        for nid in self.npcs_here():
            if self.resolve(noun, {nid: [NPCS[nid]["name"]] + NPCS[nid]["aliases"]}):
                self.con.say(f"{NPCS[nid]['name']} would have something to say about that.", "dim")
                return True
        for fid, feat in self.room.get("features", {}).items():
            if self.resolve(noun, {fid: [fid] + feat["aliases"]}):
                self.con.say(f"You can't carry the {fid}. Try examining it instead.", "dim")
                return True
        return False

    def take_item(self, item_id):
        self.state.room_items[self.state.room].remove(item_id)
        self.state.inventory.append(item_id)
        item = ITEMS[item_id]
        self.con.say(f"Taken: {item['name']}.", "green")
        if item_id == "sunstone" and "took:sunstone" not in self.state.flags:
            self.set_flag("took:sunstone")
            self.con.say("As your fingers close around the shard, warmth floods up your arm "
                         "and for a moment you smell summer grass. In the gloom of the crypt, "
                         "the shadows lean away from you.", "yellow")
        slot = {"weapon": "weapon", "armour": "armour"}.get(item["kind"])
        if slot:
            current = getattr(self.state, slot)
            stat = "attack" if slot == "weapon" else "defence"
            if current is None or ITEMS[current][stat] < item[stat]:
                first = self.unique_alias(item_id)
                self.con.say(f"(Type \"equip {first}\" to {'wield' if slot == 'weapon' else 'wear'}"
                             f" it: +{item[stat]} {stat}.)", "dim")

    def cmd_drop(self, cmd):
        if not cmd.noun:
            self.con.say("Drop what?", "dim")
            return False
        carried = self.state.inventory + [i for i in (self.state.weapon, self.state.armour) if i]
        item_id = self.pick_one(cmd.noun, carried, "in your pack")
        if not item_id:
            return False
        if item_id == self.state.weapon:
            self.state.weapon = None
        elif item_id == self.state.armour:
            self.state.armour = None
        else:
            self.state.inventory.remove(item_id)
        self.state.room_items[self.state.room].append(item_id)
        self.con.say(f"Dropped: {ITEMS[item_id]['name']}.")
        return False

    def cmd_use(self, cmd):
        if not cmd.noun:
            self.con.say("Use what? (For example: \"use draught\".)", "dim")
            return False
        equipped = [i for i in (self.state.weapon, self.state.armour) if i]
        item_id = self.pick_one(cmd.noun, self.state.inventory + equipped, "in your pack")
        if not item_id:
            return False
        item = ITEMS[item_id]
        kind = item["kind"]

        if kind == "healing":
            if self.state.hp >= self.state.max_hp:
                self.con.say("You're already at full health. Better save it.", "dim")
                return False
            before = self.state.hp
            self.state.hp = min(self.state.max_hp, before + item["heal"])
            gained = self.state.hp - before
            self.state.inventory.remove(item_id)
            self.state.stats["healed"] += gained
            self.state.stats["items_used"] += 1
            self.con.say(item["use_text"], "green")
            self.con.raw(f"  → You recover {gained} health ({self.state.hp}/{self.state.max_hp}).",
                         "green")
            return True

        if kind in ("weapon", "armour"):
            if item_id in equipped:
                verb = "wielding" if kind == "weapon" else "wearing"
                self.con.say(f"You're already {verb} the {item['name']}.", "dim")
                return False
            return self.equip(item_id)

        if kind == "key":
            room_id, direction = item["unlocks"]
            if self.state.room == room_id and self.is_locked(room_id, direction):
                self.unlock(room_id, direction, item_id)
            elif self.state.room == room_id:
                self.con.say("The lock is already open.", "dim")
            else:
                self.con.say("There's nothing here for the key to open. It looks like it was "
                             "made for a castle lock.", "dim")
            return False

        if item_id == "sunstone":
            if self.combat:
                return self.combat.use_sunstone()
            self.con.say("You hold up the Sunstone Shard. Golden light spills out across the "
                         "ground, and every shadow nearby shrinks away from it. It's warm, "
                         "eager. It wants something darker than this.", "yellow")
            return False

        self.con.say(f"You can't think of a way to use the {item['name']} here.", "dim")
        return False

    def cmd_equip(self, cmd):
        if not cmd.noun:
            self.con.say("Equip what?", "dim")
            return False
        equipped = [i for i in (self.state.weapon, self.state.armour) if i]
        item_id = self.pick_one(cmd.noun, self.state.inventory + equipped, "in your pack")
        if not item_id:
            return False
        if item_id in equipped:
            self.con.say(f"You already have the {ITEMS[item_id]['name']} equipped.", "dim")
            return False
        if ITEMS[item_id]["kind"] not in ("weapon", "armour"):
            self.con.say(f"The {ITEMS[item_id]['name']} isn't something you can wield or wear.",
                         "dim")
            return False
        return self.equip(item_id)

    def equip(self, item_id):
        item = ITEMS[item_id]
        slot = "weapon" if item["kind"] == "weapon" else "armour"
        stat_name = "Attack" if slot == "weapon" else "Defence"
        before = self.attack_power() if slot == "weapon" else self.defence()
        old = getattr(self.state, slot)
        if old:
            self.state.inventory.append(old)
        self.state.inventory.remove(item_id)
        setattr(self.state, slot, item_id)
        after = self.attack_power() if slot == "weapon" else self.defence()
        verb = "You grip the" if slot == "weapon" else "You pull on the"
        swap = f" (putting away the {ITEMS[old]['name']})" if old else ""
        self.con.say(f"{verb} {item['name']}{swap}. {stat_name} {before} → {after}.", "green")
        return True

    def cmd_unequip(self, cmd):
        if not cmd.noun:
            self.con.say("Unequip what?", "dim")
            return False
        equipped = [i for i in (self.state.weapon, self.state.armour) if i]
        if not equipped:
            self.con.say("You don't have anything equipped.", "dim")
            return False
        item_id = self.pick_one(cmd.noun, equipped, "equipped")
        if not item_id:
            return False
        if item_id == self.state.weapon:
            self.state.weapon = None
        else:
            self.state.armour = None
        self.state.inventory.append(item_id)
        self.con.say(f"You put away the {ITEMS[item_id]['name']}.")
        return bool(self.combat)

    def cmd_inventory(self, cmd):
        con = self.con
        con.raw()
        con.rule("INVENTORY", "cyan")
        w, a = self.state.weapon, self.state.armour
        con.raw(f"  Weapon   {ITEMS[w]['name'] + ' (+' + str(ITEMS[w]['attack']) + ' attack)' if w else 'bare fists'}")
        con.raw(f"  Armour   {ITEMS[a]['name'] + ' (+' + str(ITEMS[a]['defence']) + ' defence)' if a else 'none'}")
        con.raw()
        if not self.state.inventory:
            con.raw("  Your pack is empty.", "dim")
        else:
            counts = {}
            for i in self.state.inventory:
                counts[i] = counts.get(i, 0) + 1
            for i, n in counts.items():
                name = ITEMS[i]["name"] + (f" ×{n}" if n > 1 else "")
                con.raw(f"  {name:<24} {self.item_stats(i)}")
        return False

    # ======================================================================
    # People
    # ======================================================================

    def cmd_talk(self, cmd):
        here = self.npcs_here()
        if not cmd.noun:
            if len(here) == 1:
                Conversation(self, here[0]).run()
            elif not here:
                self.con.say("There's nobody here to talk to.", "dim")
            return False
        candidates = {nid: [NPCS[nid]["name"]] + NPCS[nid]["aliases"] for nid in here}
        matches = self.resolve(cmd.noun, candidates)
        if matches:
            Conversation(self, matches[0]).run()
            return False
        everyone = {nid: [n["name"]] + n["aliases"] for nid, n in NPCS.items()}
        elsewhere = self.resolve(cmd.noun, everyone)
        if elsewhere:
            self.con.say(f"{NPCS[elsewhere[0]]['name']} isn't here.", "dim")
        elif self.resolve(cmd.noun, {m: [d["name"]] + d["aliases"] for m, d in MONSTERS.items()}):
            self.con.say("It's dead, or it isn't here. Either way, it isn't listening.", "dim")
        else:
            self.con.say(f"There's nobody called \"{cmd.noun}\" here.", "dim")
        return False

    # ======================================================================
    # Combat commands
    # ======================================================================

    def cmd_attack(self, cmd):
        if self.combat:
            return self.combat.player_attack()
        if cmd.noun:
            for nid in self.npcs_here():
                if self.resolve(cmd.noun, {nid: [NPCS[nid]["name"]] + NPCS[nid]["aliases"]}):
                    self.con.say(f"You'd never forgive yourself. {NPCS[nid]['name']} is the only "
                                 "friend you have in Hollowmere.", "dim")
                    return False
        mid = self.room.get("monster")
        if mid and not self.state.monsters[mid]["alive"]:
            self.con.say(f"{MONSTERS[mid]['name']} is already dead.", "dim")
        else:
            self.con.say("There's nothing here to fight.", "dim")
        return False

    def cmd_defend(self, cmd):
        if self.combat:
            return self.combat.player_defend()
        self.con.say("You raise your guard against... nothing. The fog is unimpressed.", "dim")
        return False

    def cmd_flee(self, cmd):
        if self.combat:
            return self.combat.try_flee()
        self.con.say("There's nothing to run from. Yet.", "dim")
        return False

    # ======================================================================
    # Utilities
    # ======================================================================

    def cmd_status(self, cmd):
        con = self.con
        s = self.state
        w, a = s.weapon, s.armour
        hp_bar, style = bar(s.hp, s.max_hp, 20)
        slain = sum(1 for m in s.monsters.values() if not m["alive"])
        con.raw()
        con.rule("STATUS", "cyan")
        con.raw(f"  Location   {self.room['name']}")
        hp_line = f"  Health     [{hp_bar}] {s.hp}/{s.max_hp}"
        if con.color:
            hp_line = hp_line.replace(hp_bar, con.paint(hp_bar, style))
        con.raw(hp_line)
        con.raw(f"  Attack     {self.attack_power():<3}"
                + (f"{ITEMS[w]['name']} (+{ITEMS[w]['attack']})" if w else "bare fists"))
        con.raw(f"  Defence    {self.defence():<3}"
                + (f"{ITEMS[a]['name']} (+{ITEMS[a]['defence']})" if a else "no armour"))
        heals = [i for i in s.inventory if ITEMS[i]["kind"] == "healing"]
        con.raw(f"  Healing    " + (", ".join(self.item_list(heals)) if heals else "none"))
        con.raw(f"  Progress   {slain} of {len(MONSTERS)} foes defeated · {s.stats['turns']} turns")
        if self.combat:
            con.raw()
            self.combat.show_bars()
        return False

    def print_command_list(self):
        con = self.con
        for title, lines in HELP_TEXT:
            con.raw(f"  {title}", "bold")
            for line in lines:
                con.raw(f"    {line}")
        con.raw()
        con.raw("  Examples: take sword · equip sword · x signpost · talk to wren · use potion",
                "dim")

    def cmd_help(self, cmd):
        con = self.con
        con.raw()
        con.rule("HELP", "cyan")
        if self.combat:
            con.say(f"You're fighting {self.combat.name()}. Each command below uses your turn, "
                    "and then your enemy acts:", "yellow")
            con.raw("    attack (a)       strike with your weapon")
            con.raw("    defend (d)       brace yourself: most of the next blow is absorbed")
            con.raw("    use <item>       drink a potion, or use something special")
            con.raw("    equip <item>     change weapon or armour")
            con.raw("    flee             try to run back the way you came")
            con.raw()
            con.say("Free actions (no turn used): status, inventory, examine, look, help.", "dim")
            con.say("Watch how your enemy behaves. Every foe here has a pattern, and some warn "
                    "you before a big attack.", "dim")
            return False
        self.print_command_list()
        return False

    def cmd_rest(self, cmd):
        text = self.room.get("rest")
        if not text:
            self.con.say("This is no place to rest; you'd never close your eyes out here. "
                         "Somewhere sheltered would be safer: the inn, perhaps, or the chapel.",
                         "dim")
            return False
        if self.state.hp >= self.state.max_hp:
            self.con.say("You're not hurt. Hollowmere won't save itself.", "dim")
            return False
        self.con.say(text)
        self.state.stats["healed"] += self.state.max_hp - self.state.hp
        self.state.stats["turns"] += 9
        self.state.hp = self.state.max_hp
        self.con.raw(f"  → You are fully restored ({self.state.hp}/{self.state.max_hp}).", "green")
        return False

    def cmd_save(self, cmd):
        try:
            path = self.saves.save(self.state, cmd.noun)
        except OSError as exc:
            self.con.say(f"Couldn't save: {exc}", "red")
            return False
        self.con.say(f"Game saved to slot '{path.stem}'. (Load it with \"load {path.stem}\".)",
                     "green")
        return False

    def cmd_load(self, cmd):
        slot = cmd.noun
        if slot is None:
            slots = self.saves.slots()
            if not slots:
                self.con.say("There are no saved games yet. Type SAVE to make one.", "dim")
                return False
            slot = slots[0][0]
        try:
            state = self.saves.load(slot)
        except SaveError as exc:
            self.con.say(f"Couldn't load: {exc}.", "red")
            names = ", ".join(s for s, _ in self.saves.slots())
            if names:
                self.con.say(f"Saved games: {names}.", "dim")
            return False
        self.restore(state)
        self.con.say(f"Loaded '{self.saves.slot_name(slot)}'.", "green")
        self.arrive(first_look=True)
        return False

    def cmd_quit(self, cmd):
        answer = self.con.ask("Quit the game? Unsaved progress will be lost. (y/n) > ")
        if answer.strip().lower() in ("y", "yes"):
            self.outcome = "quit"
        else:
            self.con.say("Onward, then.", "dim")
        return False
