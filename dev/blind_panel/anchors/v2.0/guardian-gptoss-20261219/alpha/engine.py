import random
from typing import Dict, List, Optional

from world import Room, Item, NPC, Monster, create_world
from player import Player
from parser import Command
from state import save_game, GameState
from state import load_game

class GameEngine:
    def __init__(self, state: Optional['GameState'] = None):
        # Load static world data
        world_data = create_world()
        self.rooms: Dict[str, Room] = world_data["rooms"]
        self.items: Dict[str, Item] = world_data["items"]
        self.npcs: Dict[str, NPC] = world_data["npcs"]
        self.monsters: Dict[str, Monster] = world_data["monsters"]

        # Runtime state
        self.player = Player()
        self.location: str = "entrance"
        self.visited: set = set()
        self.defeated_monsters: set = set()
        self.npc_dialogue_progress: Dict[str, int] = {nid: 0 for nid in self.npcs}
        self.monster_current_health: Dict[str, int] = {}
        self.boss_phase: int = 1
        self.secret_unlocked: bool = False
        self.game_over: bool = False
        self.victory: bool = False

        if state:
            # Restore player attributes
            pstate = state.player
            self.player.health = pstate["health"]
            self.player.base_attack = pstate["base_attack"]
            # Equipped items
            ew = pstate.get("equipped_weapon")
            if ew and ew in self.items:
                self.player.equipped_weapon = self.items[ew]
            ea = pstate.get("equipped_armor")
            if ea and ea in self.items:
                self.player.equipped_armor = self.items[ea]
            # Inventory
            for iid in pstate.get("inventory", []):
                if iid in self.items:
                    self.player.inventory.append(self.items[iid])

            # Location and visited rooms
            self.location = state.location
            self.visited = set(state.rooms_visited)
            self.defeated_monsters = set(state.monsters_defeated)
            self.npc_dialogue_progress = dict(state.npc_dialogue)

            # Mutable world aspects (items in rooms, monster presence)
            for rid, rstate in state.world["rooms"].items():
                if rid in self.rooms:
                    self.rooms[rid].items = list(rstate.get("items", []))
                    self.rooms[rid].monster = rstate.get("monster")

            # Initialise monster health for any monsters still present
            for room in self.rooms.values():
                if room.monster and room.monster not in self.defeated_monsters:
                    monster = self.monsters[room.monster]
                    self.monster_current_health[room.monster] = monster.max_health

            # Determine boss phase if boss is already damaged
            if "boss" in self.monster_current_health:
                health = self.monster_current_health["boss"]
                max_hp = self.monsters["boss"].max_health
                if health <= max_hp // 2:
                    self.boss_phase = 2

    def run_command(self, command: Command) -> str:
        if self.game_over:
            return "The game has ended. Restart to play again."
        handler_name = f"_handle_{command.type}"
        handler = getattr(self, handler_name, None)
        if not handler:
            return "I don't understand that command."
        return handler(command.args)

    # ------------------------------
    # Command handlers
    # ------------------------------

    def _handle_move(self, args: List[str]) -> str:
        direction = args[0]
        current_room = self.rooms[self.location]
        if direction not in current_room.exits:
            return "You can't go that way."
        target = current_room.exits[direction]
        if target == "secret_chamber" and not self.secret_unlocked:
            return "A hidden wall blocks your path. Perhaps a key would open it."
        self.location = target
        self.visited.add(target)
        return self._describe_current_room()

    def _handle_look(self, args: List[str]) -> str:
        return self._describe_current_room()

    def _handle_status(self, args: List[str]) -> str:
        lines = [
            f"Health: {self.player.health}",
            f"Attack Power: {self.player.attack_power()}",
            f"Defense: {self.player.defense()}",
            f"Equipped Weapon: {self.player.equipped_weapon.name if self.player.equipped_weapon else 'None'}",
            f"Equipped Armor: {self.player.equipped_armor.name if self.player.equipped_armor else 'None'}",
            f"Location: {self.rooms[self.location].name}"
        ]
        return "\n".join(lines)

    def _handle_help(self, args: List[str]) -> str:
        commands = [
            "go <direction> or north/south/east/west",
            "take <item>",
            "drop <item>",
            "use <item>",
            "examine <item>",
            "equip <item>",
            "talk to <npc>",
            "attack",
            "flee",
            "look",
            "status",
            "help",
            "quit"
        ]
        return "Available commands:\n" + "\n".join(commands)

    def _handle_quit(self, args: List[str]) -> str:
        self.game_over = True
        return "Thanks for playing!"

    def _handle_take(self, args: List[str]) -> str:
        name = args[0].lower()
        room = self.rooms[self.location]
        for iid in room.items:
            item = self.items[iid]
            if item.name.lower() == name:
                room.items.remove(iid)
                self.player.add_item(item)
                return f"You take the {item.name}."
        return "There's no such item here."

    def _handle_drop(self, args: List[str]) -> str:
        name = args[0].lower()
        for item in self.player.inventory:
            if item.name.lower() == name:
                self.player.inventory.remove(item)
                self.rooms[self.location].items.append(item.id)
                return f"You drop the {item.name}."
        return "You don't have that item."

    def _handle_examine(self, args: List[str]) -> str:
        name = args[0].lower()
        # Check inventory first
        for item in self.player.inventory:
            if item.name.lower() == name:
                return f"{item.name}: {item.description}"
        # Then room items
        room = self.rooms[self.location]
        for iid in room.items:
            item = self.items[iid]
            if item.name.lower() == name:
                return f"{item.name}: {item.description}"
        return "You see no such item to examine."

    def _handle_equip(self, args: List[str]) -> str:
        name = args[0].lower()
        for item in self.player.inventory:
            if item.name.lower() == name:
                return self.player.equip(item.id)
        return "You don't have that item to equip."

    def _handle_use(self, args: List[str]) -> str:
        name = args[0].lower()
        for item in self.player.inventory:
            if item.name.lower() == name:
                if item.type == "consumable":
                    self.player.heal(item.heal_amount)
                    self.player.inventory.remove(item)
                    return f"You use the {item.name} and recover {item.heal_amount} health."
                elif item.type == "key":
                    self.secret_unlocked = True
                    return "You feel the key vibrate. A hidden passage seems now accessible."
                elif item.type == "special" and item.id == "amulet":
                    return "The Amulet of Light glows brightly, its power ready."
                else:
                    return f"The {item.name} cannot be used right now."
        return "You don't have that item."

    def _handle_talk(self, args: List[str]) -> str:
        name = args[0].lower()
        room = self.rooms[self.location]
        for nid in room.npcs:
            npc = self.npcs[nid]
            if npc.name.lower() == name:
                idx = self.npc_dialogue_progress.get(nid, 0)
                if idx < len(npc.dialogues):
                    line = npc.dialogues[idx]
                    self.npc_dialogue_progress[nid] = idx + 1
                    return f"{npc.name} says: \"{line}\""
                else:
                    return f"{npc.name} has nothing more to say."
        return "There's no one here by that name."

    def _handle_attack(self, args: List[str]) -> str:
        room = self.rooms[self.location]
        if not room.monster:
            return "There's nothing to attack here."
        monster_id = room.monster
        monster = self.monsters[monster_id]
        # Initialise health if first encounter
        if monster_id not in self.monster_current_health:
            self.monster_current_health[monster_id] = monster.max_health
        current_hp = self.monster_current_health[monster_id]

        # Determine player damage
        if monster.type == "boss":
            has_amulet = any(it.id == "amulet" for it in self.player.inventory)
            if not has_amulet:
                dmg = 0
                dmg_msg = "Your attack has no effect on the Dark Overlord."
            else:
                dmg = self.player.attack_power() * 2
                dmg_msg = f"You strike the Dark Overlord with the power of the Amulet for {dmg} damage!"
        else:
            dmg = self.player.attack_power()
            dmg_msg = f"You attack the {monster.name} for {dmg} damage."

        current_hp -= dmg
        self.monster_current_health[monster_id] = current_hp

        output = dmg_msg

        if current_hp <= 0:
            # Monster defeated
            room.monster = None
            self.defeated_monsters.add(monster_id)
            output += f" The {monster.name} is defeated!"
            if monster.type == "boss":
                self.victory = True
                self.game_over = True
                output += "\nYou have vanquished the Dark Overlord! Victory is yours."
            return output

        # Monster retaliates
        monster_damage = monster.attack
        if monster.type == "specter" and self.player.health < 30:
            monster_damage += 2  # extra damage to low‑health players
        elif monster.type == "cultist":
            monster_damage = random.randint(0, monster.attack)

        self.player.take_damage(monster_damage)
        output += f" The {monster.name} strikes back for {monster_damage} damage."

        if not self.player.is_alive():
            self.game_over = True
            output += "\nYou have been slain. Game over."
            return output

        # Boss phase transition
        if monster.type == "boss" and current_hp <= monster.max_health // 2 and self.boss_phase == 1:
            self.boss_phase = 2
            monster.attack += 3
            output += "\nThe Dark Overlord roars and enters its second, more ferocious phase!"

        return output

    def _handle_flee(self, args: List[str]) -> str:
        room = self.rooms[self.location]
        if not room.monster:
            return "There's nothing to flee from."
        # Choose the first available exit
        for direction, target in room.exits.items():
            self.location = target
            self.visited.add(target)
            return f"You flee to the {self.rooms[target].name}."
        return "You cannot escape!"

    # ------------------------------
    # Helper methods
    # ------------------------------

    def _describe_current_room(self) -> str:
        room = self.rooms[self.location]
        lines = [f"{room.name}", f"{room.description}"]
        if room.items:
            item_names = [self.items[iid].name for iid in room.items]
            lines.append("You see: " + ", ".join(item_names))
        if room.npcs:
            npc_names = [self.npcs[nid].name for nid in room.npcs]
            lines.append("People here: " + ", ".join(npc_names))
        if room.monster:
            monster = self.monsters[room.monster]
            lines.append(f"A {monster.name} stands before you.")
        exits = ", ".join(room.exits.keys())
        lines.append("Exits: " + exits)
        return "\n".join(lines)

    # ------------------------------
    # State extraction for saving
    # ------------------------------

    def get_state(self) -> 'GameState':
        """Construct and return a snapshot of the current game state adhering to the GameState data contract."""
        # Serialize world rooms
        rooms_state = {}
        for room_id, room in self.rooms.items():
            rooms_state[room_id] = {
                "items": list(room.items),
                "monster": room.monster if room.monster is not None else None,
            }

        # Serialize player information
        player_state = {
            "health": self.player.health,
            "base_attack": self.player.base_attack,
            "equipped_weapon": getattr(self.player.equipped_weapon, "id", None),
            "equipped_armor": getattr(self.player.equipped_armor, "id", None),
            "inventory": [item.id for item in self.player.inventory],
        }

        # Other game state components
        location = self.location
        rooms_visited = list(self.visited) if hasattr(self, "visited") else []
        monsters_defeated = list(self.defeated_monsters) if hasattr(self, "defeated_monsters") else []
        npc_dialogue = self.npc_dialogue_progress.copy() if hasattr(self, "npc_dialogue_progress") else {}

        # Return a GameState instance
        return GameState(
            player=player_state,
            location=location,
            rooms_visited=rooms_visited,
            monsters_defeated=monsters_defeated,
            npc_dialogue=npc_dialogue,
            world={"rooms": rooms_state},
        )

    SAVE_PATH = "savegame.json"

    def _handle_save(self, args: List[str]) -> str:
        """Serialise the current game state to disk.
        Returns a confirmation message or an error description.
        """
        try:
            state = self.get_state()
            save_game(state, self.SAVE_PATH)
            return "Game saved successfully."
        except Exception as e:
            return f"Failed to save game: {e}"

    def _handle_load(self, args: List[str]) -> str:
        """Load a previously saved game state from disk and restore it.
        Returns a confirmation message or an error description.
        """
        try:
            state = load_game(self.SAVE_PATH)
            # Re‑initialise the engine with the loaded state (this rebuilds world data and applies saved mutable state)
            self.__init__(state)
            return "Game loaded successfully."
        except Exception as e:
            return f"Failed to load game: {e}"

