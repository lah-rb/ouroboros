"""The Game: title screen, command handling, conversations, saving, and the main loop."""

from __future__ import annotations

import json
import os
import random

from .battle import FLED, WON, Battle
from .model import COMPASS, SAVE_VERSION, DialogueChoice, GameState, Item, PlayerDied, QuitGame, Room, SaveError, Victory
from .parser import Command, find, parse
from .text import TITLE_BANNER, boxed, health_bar, wrap
from .world import INTRO, World, build_world, new_game_state

DEFAULT_SAVE = "savegame.json"

HELP_TEXT = """\
HOW TO PLAY
Type a command and press Enter. Upper or lower case makes no difference.

MOVING
  north, south, east, west     also n, s, e, w, or: go north
  Doors can be locked. Carry the right key and you will open them as you walk through.

LOOKING
  look                         describe where you are
  examine <thing>              look closer at an item, a person, or a way out (also: x <thing>)
  status                       health, attack, defence, gear, location, and effects
  inventory                    what you are carrying (also: i)

THINGS
  take <item>  or  take all    pick things up
  drop <item>                  leave something here
  equip <item>                 wield a weapon, or wear armour
  unequip <item>               put a weapon or armour back in your pack
  use <item>                   drink a healing item, or use a key on a locked door

PEOPLE
  talk to <person>             start a conversation. Type a number to answer, or 'bye' to leave

FIGHTING
  Walking into a room with a monster in it starts a fight. Fights go in turns:
  attack                       strike with your weapon
  use <item>                   drink a healing item, or use a special item (costs a turn)
  equip / unequip <item>       change your gear (costs a turn)
  flee                         try to break away. It can fail, and costs a turn
  look, status, inventory      information only, no turn passes

GAME
  save [file]                  save your game (default: savegame.json)
  load [file]                  load a saved game
  help                         show this list again
  quit                         leave the game

TIP: The people you meet know things that will help you. Listen to what they say,
and ask the right questions."""

VICTORY_TEXT = (
    "The Veil is gone. The Ashen Sovereign is no more, and the castle is quiet for the first time "
    "in a hundred years. You walk out through the great doors into a clear, dawn-coloured sky."
)
DEFEAT_TEXT = (
    "The dark closes over you, cold and grey. Every choice you made led you here. Listen closer "
    "to the people you meet, and look for the one thing that can cut the Veil."
)


class Game:
    """Owns the world and the game state, and turns typed lines into actions.

    `input_fn` and `output_fn` default to the terminal, but can be replaced (tests do this).
    """

    def __init__(self, input_fn=input, output_fn=print, save_path: str = DEFAULT_SAVE, seed: int | None = None):
        self.world: World = build_world()
        self.read = input_fn
        self.print = output_fn
        self.save_path = save_path
        self.rng = random.Random(seed)
        self.state: GameState | None = None
        self.battle: Battle | None = None

    # ----- input and output -------------------------------------------------

    def say(self, text: str = "", wrap_lines: bool = True) -> None:
        self.print(wrap(text) if wrap_lines else text)

    def ask(self, prompt: str = "> ") -> str:
        try:
            return self.read(prompt).strip()
        except EOFError:
            raise QuitGame from None

    def ask_yes_no(self, prompt: str) -> bool:
        while True:
            answer = self.ask(prompt).lower()
            if answer in ("y", "yes"):
                return True
            if answer in ("n", "no"):
                return False
            self.say("Please answer y or n.")

    @property
    def room(self) -> Room:
        return self.world.rooms[self.state.room]

    # ----- main loop --------------------------------------------------------

    def run(self) -> None:
        try:
            while True:
                self.title_screen()
                self.play()
        except QuitGame:
            self.say("\nFarewell, traveller.")

    def title_screen(self) -> None:
        """Show the title menu until the player starts or loads a game."""
        while True:
            self.say("\n" + TITLE_BANNER, wrap_lines=False)
            self.say("\n   [1] New game\n   [2] Continue from saved game\n   [3] How to play\n   [4] Quit",
                     wrap_lines=False)
            choice = self.ask("\n   Choose: ").lower()
            if choice in ("1", "new", "n"):
                self.state = new_game_state(self.world)
                self.say(INTRO)
                return
            if choice in ("2", "continue", "load", "c"):
                try:
                    self.state = self.read_save(self.save_path)
                except SaveError as exc:
                    self.say(f"Could not load a saved game: {exc}.")
                    continue
                self.say("Game loaded.")
                return
            if choice in ("3", "help", "h"):
                self.say(HELP_TEXT, wrap_lines=False)
                continue
            if choice in ("4", "quit", "q", "exit"):
                raise QuitGame
            self.say("Please choose one of the numbers shown.")

    def play(self) -> None:
        """Play until the player dies, wins, or chooses to return to the title screen."""
        self.look()
        while True:
            try:
                self.run_command(self.ask("\n> "))
            except PlayerDied as death:
                if not self.defeat_screen(death):
                    return
                self.restart()
            except Victory:
                if not self.victory_screen():
                    return
                self.restart()

    def restart(self) -> None:
        self.state = new_game_state(self.world)
        self.say(INTRO)
        self.look()

    def run_command(self, line: str) -> None:
        cmd = parse(line)
        if not cmd.verb:
            return
        if cmd.verb == "unknown":
            self.say(f"I don't know how to '{cmd.raw}'. Type 'help' to see what you can do.")
            return
        getattr(self, f"cmd_{cmd.verb}")(cmd)

    # ----- end-of-game screens ----------------------------------------------

    def defeat_screen(self, death: PlayerDied) -> bool:
        """Show the defeat screen. Returns True if the player wants to restart."""
        self.say("\n" + boxed(["Y O U   D I E D"]), wrap_lines=False)
        self.say(f"\nYou were {death.cause}.")
        self.say(DEFEAT_TEXT)
        return self.ask_yes_no("\nTry again from the beginning? (y/n) ")

    def victory_screen(self) -> bool:
        """Show the victory screen. Returns True if the player wants to play again."""
        self.say("\n" + boxed(["T H E   V E I L   I S   B R O K E N"]), wrap_lines=False)
        self.say("\n" + VICTORY_TEXT)
        self.say(f"\nYou won in {self.state.turns} turns, with {len(self.state.defeated)} of "
                 f"{len(self.world.monsters)} foes defeated.")
        return self.ask_yes_no("\nPlay again from the beginning? (y/n) ")

    # ----- looking around ---------------------------------------------------

    def monsters_in(self, room_id: str) -> list[str]:
        return [m for m in self.world.rooms[room_id].monsters if m not in self.state.defeated]

    def look(self, show_monsters: bool = True) -> None:
        room = self.room
        self.say(f"\n=== {room.name} ===", wrap_lines=False)
        self.say(room.description)
        items = self.state.room_items.get(room.id, [])
        if items:
            self.say("You can see: " + ", ".join(self.world.items[i].name for i in items) + ".")
        for npc_id in room.npcs:
            npc = self.world.npcs[npc_id]
            self.say(f"{npc.name} is here. (Try: talk to {npc.keywords[0]})")
        if show_monsters:
            for monster_id in self.monsters_in(room.id):
                self.say(f"{self.world.monsters[monster_id].title} is here.")
        exits = []
        for direction in COMPASS:
            if direction in room.exits:
                locked = direction in room.locks and f"{room.id}:{direction}" not in self.state.unlocked
                exits.append(direction + (" (locked)" if locked else ""))
        self.say("Exits: " + ", ".join(exits) + ".")

    def move(self, direction: str) -> None:
        room = self.room
        target = room.exits.get(direction)
        if target is None:
            self.say(f"There is no way {direction} from here.")
            return
        door = f"{room.id}:{direction}"
        if direction in room.locks and door not in self.state.unlocked:
            key_id = room.locks[direction]
            if key_id not in self.state.inventory:
                self.say(f"A heavy door bars the way {direction}. It is locked, and you have nothing "
                         f"that fits.")
                return
            self.state.unlocked.add(door)
            self.say(f"You fit the {self.world.items[key_id].name} to the lock and turn it. "
                     f"The door grinds open.")

        self.state.previous_room = room.id
        self.state.room = target
        self.state.turns += 1
        self.state.visited.add(target)
        self.look(show_monsters=False)  # monsters in the room announce themselves in the fight

        for monster_id in self.monsters_in(target):
            outcome = Battle(self, self.world.monsters[monster_id], target).run()
            if outcome == FLED:
                self.look()
                return
            if outcome == WON:
                return

    # ----- commands ---------------------------------------------------------

    def cmd_go(self, cmd: Command) -> None:
        if cmd.target not in COMPASS:
            self.say("Go where? Try 'go north', or just type 'north'.")
            return
        self.move(cmd.target)

    def cmd_look(self, cmd: Command) -> None:
        if cmd.target:
            self.cmd_examine(cmd)
        else:
            self.look()

    def cmd_examine(self, cmd: Command) -> None:
        query = cmd.target
        room = self.room
        if not query:
            self.look()
            return
        if query in COMPASS:
            self.examine_exit(query)
            return
        item = find(query, self.items_nearby())
        if item is not None:
            effect = self.item_effect(item)
            note = " (equipped)" if item.id in self.equipped_ids() else ""
            self.say(item.description + note + ("\n" + effect if effect else ""))
            return
        npc = find(query, [self.world.npcs[n] for n in room.npcs])
        if npc is not None:
            self.say(f"{npc.name}. {npc.description}")
            return
        monster = find(query, [self.world.monsters[m] for m in self.monsters_in(room.id)])
        if monster is not None:
            self.say(monster.description)
            return
        self.say("You don't see that here.")

    def examine_exit(self, direction: str) -> None:
        room = self.room
        if direction not in room.exits:
            self.say(f"There is no way {direction} from here.")
            return
        key_id = room.locks.get(direction)
        if key_id and f"{room.id}:{direction}" not in self.state.unlocked:
            self.say(f"A heavy door bars the way {direction}. Its lock wants the "
                     f"{self.world.items[key_id].name}.")
        else:
            self.say(f"A passage leads {direction}.")

    def cmd_take(self, cmd: Command) -> None:
        if not cmd.target:
            self.say("Take what?")
            return
        here = self.state.room_items.setdefault(self.room.id, [])
        if cmd.target in ("all", "everything"):
            if not here:
                self.say("There is nothing here to take.")
                return
            names = [self.world.items[i].name for i in here]
            self.state.inventory.extend(here)
            here.clear()
            self.say("You take: " + ", ".join(names) + ".")
            return
        item = find(cmd.target, [self.world.items[i] for i in here])
        if item is None:
            self.say("You don't see that here.")
            return
        here.remove(item.id)
        self.state.inventory.append(item.id)
        self.say(f"Taken: {item.name}.")

    def cmd_drop(self, cmd: Command) -> None:
        if not cmd.target:
            self.say("Drop what?")
            return
        item = self.find_carried(cmd.target)
        if item is None:
            if find(cmd.target, self.equipped_items()) is not None:
                self.say("You'll need to unequip that first.")
            else:
                self.say("You aren't carrying that.")
            return
        self.state.inventory.remove(item.id)
        self.state.room_items.setdefault(self.room.id, []).append(item.id)
        self.say(f"Dropped: {item.name}.")

    def cmd_inventory(self, cmd: Command | None = None) -> None:
        player = self.state.player
        items = self.world.items
        lines = ["=== Inventory ==="]
        lines.append(f"Weapon:  {self.gear_text(player.weapon, 'attack')}")
        lines.append(f"Armour:  {self.gear_text(player.armour, 'defense')}")
        lines.append("Pack:")
        if not self.state.inventory:
            lines.append("  (empty)")
        for item_id in self.state.inventory:
            item = items[item_id]
            lines.append(f"  {item.name}" + (f" - {self.item_effect(item)}" if self.item_effect(item) else ""))
        self.say("\n".join(lines), wrap_lines=False)

    def cmd_use(self, cmd: Command) -> None:
        if not cmd.target:
            self.say("Use what?")
            return
        item = self.find_carried(cmd.target)
        if item is None:
            self.say("You aren't carrying that.")
            return
        player = self.state.player
        if item.kind == "heal":
            if player.hp >= player.max_hp:
                self.say("You're already at full health. Save it for later.")
                return
            healed = self.apply_healing(item)
            self.say(f"You use the {item.name} and recover {healed} health ({player.hp}/{player.max_hp}).")
        elif item.kind == "key":
            self.unlock_with(item)
        elif item.kind == "special":
            self.say(f"The {item.name} glows steadily in your palm. Nothing here needs it, yet.")
        else:
            self.say(f"You can't see a way to use the {item.name} here.")

    def unlock_with(self, key: Item) -> None:
        room = self.room
        for direction, key_id in room.locks.items():
            door = f"{room.id}:{direction}"
            if key_id == key.id and door not in self.state.unlocked:
                self.state.unlocked.add(door)
                self.say(f"You turn the {key.name} in the {direction} door. It clicks open.")
                return
        self.say(f"There is nothing here that the {key.name} can open.")

    def apply_healing(self, item: Item) -> int:
        """Use up a healing item. Returns how much health was restored."""
        player = self.state.player
        healed = min(item.heal, player.max_hp - player.hp)
        player.hp += healed
        self.state.inventory.remove(item.id)
        return healed

    def cmd_equip(self, cmd: Command) -> None:
        self.equip(cmd.target)

    def equip(self, query: str) -> bool:
        """Equip an item from the pack. Returns True if it worked (which costs a turn in a fight)."""
        if not query:
            self.say("Equip what?")
            return False
        item = self.find_carried(query)
        if item is None:
            self.say("You aren't carrying that.")
            return False
        if item.kind not in ("weapon", "armour"):
            self.say(f"You can't equip the {item.name}.")
            return False
        player = self.state.player
        slot = "weapon" if item.kind == "weapon" else "armour"
        previous = getattr(player, slot)
        self.state.inventory.remove(item.id)
        setattr(player, slot, item.id)
        if slot == "weapon":
            message = f"You grip the {item.name}. Attack is now {player.attack_power(self.world.items)}."
        else:
            message = f"You put on the {item.name}. Defence is now {player.defense_value(self.world.items)}."
        if previous:
            self.state.inventory.append(previous)
            message += f" The {self.world.items[previous].name} goes back in your pack."
        self.say(message)
        return True

    def cmd_unequip(self, cmd: Command) -> None:
        self.unequip(cmd.target)

    def unequip(self, query: str) -> bool:
        if not query:
            self.say("Unequip what?")
            return False
        item = find(query, self.equipped_items())
        if item is None:
            self.say("You aren't wielding or wearing that.")
            return False
        player = self.state.player
        setattr(player, "weapon" if player.weapon == item.id else "armour", None)
        self.state.inventory.append(item.id)
        self.say(f"You put away the {item.name}.")
        return True

    def cmd_talk(self, cmd: Command) -> None:
        npcs = [self.world.npcs[n] for n in self.room.npcs]
        if cmd.target:
            npc = find(cmd.target, npcs)
            if npc is None:
                self.say("There's nobody here by that name.")
                return
        elif len(npcs) == 1:
            npc = npcs[0]
        elif not npcs:
            self.say("There's nobody here to talk to.")
            return
        else:
            self.say("Talk to whom?")
            return
        self.converse(npc)

    def converse(self, npc) -> None:
        state = self.state
        first_visit = npc.id not in state.npcs_met
        state.npcs_met.add(npc.id)
        self.say(f"\n-- You speak with {npc.name}. --", wrap_lines=False)
        node_id = npc.first_node if first_visit else npc.return_node
        while node_id is not None:
            node = npc.nodes[node_id]
            state.flags.update(node.sets)
            self.say(f'{npc.name} says: "{node.text}"')
            if node.gives:
                state.inventory.append(node.gives)
                self.say(f"(Received: {self.world.items[node.gives].name})", wrap_lines=False)
            choices = [c for c in node.choices if self.choice_visible(c)]
            for number, choice in enumerate(choices, 1):
                self.say(f"  {number}. {choice.label}", wrap_lines=False)
            node_id = self.choose(choices)
        self.say("-- The conversation ends. --", wrap_lines=False)

    def choice_visible(self, choice: DialogueChoice) -> bool:
        if choice.requires is not None and choice.requires not in self.state.flags:
            return False
        return choice.hidden_if is None or choice.hidden_if not in self.state.flags

    def choose(self, choices: list[DialogueChoice]) -> str | None:
        """Ask for a reply. Returns the next node id, or None to end the conversation."""
        if not choices:
            return None
        while True:
            answer = self.ask("  > ").lower()
            if answer in ("bye", "leave", "goodbye", "exit"):
                return None
            if answer.isdigit() and 1 <= int(answer) <= len(choices):
                return choices[int(answer) - 1].next
            self.say(f"Pick a number from 1 to {len(choices)}, or type 'bye' to leave.")

    def cmd_attack(self, cmd: Command) -> None:
        npc = find(cmd.target, [self.world.npcs[n] for n in self.room.npcs]) if cmd.target else None
        if npc is not None:
            self.say(f"{npc.name} is no enemy of yours. Attacking them would be a poor choice.")
        else:
            self.say("There is nothing here to attack.")

    def cmd_flee(self, cmd: Command) -> None:
        self.say("You aren't in a fight.")

    def cmd_status(self, cmd: Command | None = None) -> None:
        player = self.state.player
        items = self.world.items
        weapon = items[player.weapon] if player.weapon else None
        armour = items[player.armour] if player.armour else None
        effects = []
        if self.battle is not None:
            if "hexed" in self.battle.effects:
                effects.append("hexed (defence -3)")
            if "bleeding" in self.battle.effects:
                effects.append("bleeding (-2 a round)")
        lines = [
            "=== Status ===",
            f"Location:  {self.room.name}",
            f"Health:    {player.hp}/{player.max_hp}  {health_bar(player.hp, player.max_hp)}",
            f"Attack:    {player.attack_power(items)}  (base {player.base_attack}"
            + (f", {weapon.name} +{weapon.attack}" if weapon else "") + ")",
            f"Defence:   {player.defense_value(items)}  (base {player.base_defense}"
            + (f", {armour.name} +{armour.defense}" if armour else "") + ")",
            f"Weapon:    {weapon.name if weapon else 'nothing'}",
            f"Armour:    {armour.name if armour else 'nothing'}",
            f"Effects:   {', '.join(effects) if effects else 'none'}",
            f"Carrying:  {len(self.state.inventory)} item(s)  (type 'inventory')",
            f"Turns:     {self.state.turns}",
        ]
        self.say("\n".join(lines), wrap_lines=False)

    def cmd_help(self, cmd: Command | None = None) -> None:
        self.say(HELP_TEXT, wrap_lines=False)

    def cmd_save(self, cmd: Command) -> None:
        path = self.argument(cmd) or self.save_path
        data = {"version": SAVE_VERSION, "state": self.state.to_dict()}
        temp = path + ".tmp"
        try:
            with open(temp, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
            os.replace(temp, path)
        except OSError as exc:
            self.say(f"Could not save to {path}: {exc.strerror or exc}.")
            return
        self.say(f"Game saved to {path}.")

    def cmd_load(self, cmd: Command) -> None:
        path = self.argument(cmd) or self.save_path
        try:
            self.state = self.read_save(path)
        except SaveError as exc:
            self.say(f"Could not load that game: {exc}.")
            return
        self.say(f"Loaded {path}.")
        self.look()

    def cmd_quit(self, cmd: Command | None = None) -> None:
        if self.ask_yes_no("Quit the game? Progress since your last save will be lost. (y/n) "):
            raise QuitGame

    @staticmethod
    def argument(cmd: Command) -> str:
        """The text after the verb, keeping its original capitalisation (for file names)."""
        parts = cmd.raw.split(maxsplit=1)
        return parts[1].strip() if len(parts) > 1 else ""

    # ----- conversation, saving and helpers --------------------------------

    def read_save(self, path: str) -> GameState:
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            raise SaveError(f"there is no save file at {path}") from None
        except (OSError, ValueError) as exc:
            raise SaveError(f"{path} could not be read ({exc})") from exc
        if not isinstance(data, dict) or data.get("version") != SAVE_VERSION:
            raise SaveError(f"{path} is not a save file this version understands")
        state = GameState.from_dict(data.get("state"))
        self.check_state(state)
        return state

    def check_state(self, state: GameState) -> None:
        if state.room not in self.world.rooms:
            raise SaveError("it refers to a room that does not exist")
        carried = list(state.inventory) + [state.player.weapon, state.player.armour]
        for ids in state.room_items.values():
            carried.extend(ids)
        if any(item_id is not None and item_id not in self.world.items for item_id in carried):
            raise SaveError("it mentions items that do not exist")
        if not state.defeated <= set(self.world.monsters):
            raise SaveError("it mentions monsters that do not exist")

    def find_carried(self, query: str) -> Item | None:
        return find(query, [self.world.items[i] for i in self.state.inventory])

    def equipped_ids(self) -> list[str]:
        return [i for i in (self.state.player.weapon, self.state.player.armour) if i]

    def equipped_items(self) -> list[Item]:
        return [self.world.items[i] for i in self.equipped_ids()]

    def items_nearby(self) -> list[Item]:
        ids = list(self.state.inventory) + self.state.room_items.get(self.room.id, []) + self.equipped_ids()
        return [self.world.items[i] for i in ids]

    def item_effect(self, item: Item) -> str:
        if item.kind == "weapon":
            return f"Attack +{item.attack} when wielded."
        if item.kind == "armour":
            return f"Defence +{item.defense} when worn."
        if item.kind == "heal":
            return f"Restores {item.heal} health when used."
        return ""

    def gear_text(self, item_id: str | None, stat: str) -> str:
        if item_id is None:
            return "nothing"
        item = self.world.items[item_id]
        return f"{item.name} (+{getattr(item, stat)})"
