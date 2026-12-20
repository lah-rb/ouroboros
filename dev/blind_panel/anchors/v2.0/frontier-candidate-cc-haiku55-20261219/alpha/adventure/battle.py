"""Turn-based combat between the player and one monster."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .model import PlayerDied, Victory
from .parser import Command, parse
from .text import health_bar

if TYPE_CHECKING:
    from .game import Game
    from .monsters import Monster

WON = "won"
FLED = "fled"

FIGHT_OPTIONS = "attack, use <item>, flee, equip <item>, unequip <item>, look, status, inventory, examine <thing>, help"
EFFECT_ENDINGS = {
    "hexed": "The hex lifts from your armour.",
    "bleeding": "The bleeding finally stops.",
}


class Battle:
    """Runs one fight. Created when the player walks into a room with a monster in it.

    `run()` returns WON or FLED. A player death raises PlayerDied, and a final boss
    raises Victory; the game loop catches both.
    """

    def __init__(self, game: Game, monster: Monster, room_id: str):
        self.game = game
        self.state = game.state
        self.monster = monster
        self.room_id = room_id
        self.rng = game.rng
        self.hp = self.state.monster_hp.get(monster.id, monster.max_hp)
        self.round = 0  # number of monster turns taken so far in this fight
        self.effects: dict[str, int] = {}  # effect name -> rounds remaining
        self.memo: dict = {}  # scratch space for monster behaviour within this fight
        self.bled_to_death = False

    @property
    def player(self):
        return self.state.player

    def say(self, text: str = "") -> None:
        self.game.say(text)

    def roll(self, spread: int) -> int:
        return self.rng.randint(-spread, spread)

    def player_defense(self) -> int:
        defense = self.player.defense_value(self.game.world.items)
        if "hexed" in self.effects:
            defense -= 3
        return max(0, defense)

    def monster_attack(self, power: int, action: str) -> int:
        """The monster hits the player. Returns the damage dealt."""
        damage = max(1, power + self.roll(1) - self.player_defense())
        self.player.hp = max(0, self.player.hp - damage)
        self.say(f"{self.monster.title} {action} for {damage} damage.")
        return damage

    def heal_monster(self, amount: int) -> int:
        healed = min(amount, self.monster.max_hp - self.hp)
        self.hp += healed
        return healed

    def inflict(self, effect: str, rounds: int) -> None:
        self.effects[effect] = max(rounds, self.effects.get(effect, 0))

    def run(self) -> str:
        self.game.battle = self
        try:
            return self._fight()
        finally:
            self.game.battle = None
            if self.hp > 0:
                self.state.monster_hp[self.monster.id] = self.hp

    def _fight(self) -> str:
        self.monster.begin_fight(self)
        self.show_bars()
        while True:
            cmd = parse(self.game.ask("[fight] > "))
            if not cmd.verb:
                continue
            acted, outcome = self.dispatch(cmd)
            if outcome is not None:
                return outcome
            if not acted:
                continue

            self.state.turns += 1
            if self.hp <= 0:
                self.monster_falls()
                return WON
            self.round += 1
            self.monster.take_turn(self)
            self.tick_effects()
            if self.player.hp <= 0:
                raise PlayerDied(self.death_cause())
            self.show_bars()

    def dispatch(self, cmd: Command) -> tuple[bool, str | None]:
        """Handle one command. Returns (did this use up a turn, outcome if the fight ended)."""
        verb = cmd.verb
        if verb == "attack":
            self.attack()
            return True, None
        if verb == "use":
            return self.use(cmd.target), None
        if verb == "flee":
            return self.flee()
        if verb == "equip":
            return self.game.equip(cmd.target), None
        if verb == "unequip":
            return self.game.unequip(cmd.target), None
        if verb == "look":
            self.say(self.monster.description)
            self.show_bars()
            return False, None
        if verb in ("status", "inventory", "examine", "help", "quit"):
            getattr(self.game, f"cmd_{verb}")(cmd)
            return False, None
        if verb in ("save", "load"):
            self.say("You can't save or load in the middle of a fight.")
        else:
            self.say(f"In a fight you can: {FIGHT_OPTIONS}.")
        return False, None

    def attack(self) -> None:
        power = self.player.attack_power(self.game.world.items)
        damage = self.monster.struck_by_player(self, power)
        if damage > 0:
            self.hp = max(0, self.hp - damage)
            self.say(f"You strike {self.monster.ref} for {damage} damage.")

    def use(self, target: str) -> bool:
        """Use an item mid-fight. Returns True if it cost a turn."""
        if not target:
            self.say("Use what?")
            return False
        item = self.game.find_carried(target)
        if item is None:
            self.say("You aren't carrying that.")
            return False
        if item.kind == "heal":
            if self.player.hp >= self.player.max_hp:
                self.say("You're already at full health. Save it for later.")
                return False
            healed = self.game.apply_healing(item)
            self.say(f"You use the {item.name} and recover {healed} health ({self.player.hp}/{self.player.max_hp}).")
            return True
        if item.kind == "special":
            damage = self.monster.struck_by_light(self)
            self.hp = max(0, self.hp - damage)
            self.say(f"The light deals {damage} damage to {self.monster.ref}.")
            return True
        self.say(f"The {item.name} won't help you in a fight.")
        return False

    def flee(self) -> tuple[bool, str | None]:
        previous = self.state.previous_room
        if previous is None:
            self.say("There is nowhere to run to.")
            return False, None
        chance = 0.5 if self.monster.final else 0.6
        if self.rng.random() < chance:
            self.say(f"You break away from {self.monster.ref} and stumble back to the "
                     f"{self.game.world.rooms[previous].name}.")
            self.state.room = previous
            return False, FLED
        self.say("You try to break away, but you cannot get clear!")
        return True, None

    def tick_effects(self) -> None:
        if "bleeding" in self.effects:
            self.player.hp = max(0, self.player.hp - 2)
            self.say("Blood seeps from your wound. (-2 health)")
            if self.player.hp <= 0:
                self.bled_to_death = True
        for effect in list(self.effects):
            self.effects[effect] -= 1
            if self.effects[effect] <= 0:
                del self.effects[effect]
                self.say(EFFECT_ENDINGS[effect])

    def monster_falls(self) -> None:
        monster = self.monster
        self.state.defeated.add(monster.id)
        self.state.monster_hp.pop(monster.id, None)
        monster.on_defeat(self)
        if monster.loot:
            self.state.room_items.setdefault(self.room_id, []).extend(monster.loot)
            names = ", ".join(self.game.world.items[item_id].name for item_id in monster.loot)
            self.say(f"{monster.title} dropped: {names}.")
        if monster.final:
            raise Victory()

    def death_cause(self) -> str:
        if self.bled_to_death:
            return f"bled to death after a fight with {self.monster.ref}"
        return f"slain by {self.monster.ref}"

    def show_bars(self) -> None:
        p = self.player
        m = self.monster
        self.game.say(f"  You{'':<13}{health_bar(p.hp, p.max_hp)} {p.hp}/{p.max_hp}", wrap_lines=False)
        self.game.say(f"  {m.name:<16}{health_bar(self.hp, m.max_hp)} {self.hp}/{m.max_hp}", wrap_lines=False)
