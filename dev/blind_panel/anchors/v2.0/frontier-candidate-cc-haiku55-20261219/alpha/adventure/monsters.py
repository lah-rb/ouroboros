"""Hostile creatures. Each one overrides the battle hooks to fight in its own way."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .battle import Battle

ENRAGE_AT = 0.4  # the Ogre Warden turns furious below this fraction of its health


class Monster:
    """A hostile creature. The base class is a plain brawler; subclasses add their own tricks.

    Battle hooks receive the Battle, which offers say(), roll(), monster_attack(),
    inflict(), heal_monster(), and a `memo` dict for anything the fight needs to remember.
    """

    final = False  # defeating a final monster wins the game
    dodge = 0.0  # chance that a blow from the player misses entirely

    def __init__(
        self,
        *,
        id: str,
        name: str,
        max_hp: int,
        attack: int,
        defense: int,
        description: str,
        intro: str,
        victory: str,
        loot: tuple[str, ...] = (),
        keywords: tuple[str, ...] = (),
    ):
        self.id = id
        self.name = name
        self.max_hp = max_hp
        self.attack = attack
        self.defense = defense
        self.description = description
        self.intro = intro
        self.victory = victory
        self.loot = loot
        self.keywords = keywords

    @property
    def title(self) -> str:
        """The name at the start of a sentence, e.g. 'The Bog Hag'."""
        return f"The {self.name}"

    @property
    def ref(self) -> str:
        """The name in the middle of a sentence, e.g. 'the Bog Hag'."""
        return f"the {self.name}"

    def begin_fight(self, battle: Battle) -> None:
        battle.say(self.intro)

    def struck_by_player(self, battle: Battle, power: int) -> int:
        """Return the damage a blow from the player does. Zero means it missed."""
        return max(1, power + battle.roll(1) - self.defense)

    def struck_by_light(self, battle: Battle) -> int:
        """Return the damage done by the Sunstone. Most monsters only feel a little warmth."""
        battle.say(f"The Sunstone flares against {self.ref}, scorching it.")
        return 3

    def take_turn(self, battle: Battle) -> None:
        battle.monster_attack(self.attack, "hits you")

    def on_defeat(self, battle: Battle) -> None:
        battle.say(self.victory)


class GutterSkulk(Monster):
    """Quick and hard to pin down. Often slips aside from blows, and its bites leave bleeding gashes."""

    dodge = 0.35

    def struck_by_player(self, battle: Battle, power: int) -> int:
        if battle.rng.random() < self.dodge:
            battle.say("The Skulk twists aside, and your blade rings off the drain grate.")
            return 0
        return super().struck_by_player(battle, power)

    def take_turn(self, battle: Battle) -> None:
        damage = battle.monster_attack(self.attack, "bites you")
        if damage and battle.rng.random() < 0.35:
            battle.inflict("bleeding", 2)
            battle.say("The bite opens a gash that will not stop bleeding.")


class OgreWarden(Monster):
    """Telegraphs a crushing blow every third round. Attacking while it winds up staggers it.

    Enrages once badly wounded, hitting harder for the rest of the fight.
    """

    def struck_by_player(self, battle: Battle, power: int) -> int:
        if battle.memo.pop("winding_up", False):
            battle.say("Your strike lands as it draws back, and its blow goes wide.")
        return super().struck_by_player(battle, power)

    def take_turn(self, battle: Battle) -> None:
        memo = battle.memo
        if memo.pop("winding_up", False):
            battle.say(f"{self.title} brings its club down with a crash that shakes dust from the rafters!")
            battle.monster_attack(self.attack * 2, "crushes you")
            return
        if battle.round % 3 == 0:
            memo["winding_up"] = True
            battle.say(f"{self.title} heaves its club high overhead. Attack now to stagger it, or brace yourself!")
            return
        enraged = battle.hp <= self.max_hp * ENRAGE_AT
        if enraged and not memo.get("enraged"):
            memo["enraged"] = True
            battle.say(f"{self.title} roars, its eyes blazing red. It is badly hurt, and furious!")
        battle.monster_attack(self.attack + (3 if enraged else 0), "clubs you")


class BogHag(Monster):
    """Alternates between hexing your armour and draining your blood. Heals herself once, when hurt."""

    def take_turn(self, battle: Battle) -> None:
        if battle.hp <= self.max_hp // 2 and "hag_shrieked" not in battle.state.flags:
            battle.state.flags.add("hag_shrieked")
            battle.say(f"{self.title} shrieks and gulps a bitter brew from her cauldron. Her wounds knit a little.")
            battle.heal_monster(10)
            return
        if battle.round % 2 == 1:
            battle.inflict("hexed", 2)
            battle.say("She cackles and flings a hex. Your armour grows leaden. (Defence -3 for two rounds.)")
            return
        damage = battle.monster_attack(self.attack, "rakes you with long nails")
        if battle.heal_monster(damage // 2):
            battle.say(f"{self.title} laps up the blood she drew.")


class AshenSovereign(Monster):
    """The final boss. Above half health it fights with claw and ember. Below half, its Veil rises:
    steel barely scratches it, and only the Sunstone's light can cut through.
    """

    final = True

    def in_veil(self, battle: Battle) -> bool:
        return battle.hp <= self.max_hp // 2

    def begin_fight(self, battle: Battle) -> None:
        if self.in_veil(battle):
            battle.say("The Veil still clings to the Sovereign like wet ash. Only light will cut it now.")
        else:
            battle.say(self.intro)

    def struck_by_player(self, battle: Battle, power: int) -> int:
        if self.in_veil(battle):
            battle.say("Your blade passes through the Veil like smoke. The Sovereign barely notices.")
            return 1
        return super().struck_by_player(battle, power)

    def struck_by_light(self, battle: Battle) -> int:
        battle.say("The Sunstone's light tears through the Veil. The Sovereign recoils with a shriek, "
                   "and ash falls from it in sheets.")
        return 18

    def take_turn(self, battle: Battle) -> None:
        if self.in_veil(battle):
            if not battle.memo.get("veiled"):
                battle.memo["veiled"] = True
                battle.say("The Sovereign raises its hands, and the Veil closes over it like a shroud. "
                           "Steel will barely scratch it now!")
                return
            battle.monster_attack(self.attack, "lashes you with cinders")
            return
        if battle.round % 3 == 0:
            battle.monster_attack(self.attack * 2, "lashes you with a column of ember")
        else:
            battle.monster_attack(self.attack, "rakes you with ash-black claws")
