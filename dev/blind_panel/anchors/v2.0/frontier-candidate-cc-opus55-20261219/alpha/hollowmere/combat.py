"""Turn-based combat.

A Combat object lives for one encounter. The player acts (attack, defend,
use an item, flee), then the monster's Behaviour takes its turn. Each
monster has its own Behaviour class, so they fight very differently:

  Gloomfang     fast and erratic; double-bites, frenzies when badly hurt
  Bone Warden   disciplined; alternates striking with raising its shield
  Mire Troll    regenerates, and telegraphs a crushing two-handed smash
  Hollow King   two phases: armoured knight, then an intangible shade that
                only the Sunstone can pin down
"""

from .data import ITEMS, MONSTERS, ROOMS
from .ui import bar

DEFEND_FACTOR = 0.3  # fraction of damage that gets through a raised guard


class Combat:
    def __init__(self, game, monster_id):
        self.game = game
        self.mid = monster_id
        self.data = MONSTERS[monster_id]
        self.state = game.state.monsters[monster_id]
        self.ai = BEHAVIOURS[self.data["ai"]]()
        self.defending = False
        self.opening = False  # set when the player blocks a heavy blow; next attack hits double

    # -- helpers ------------------------------------------------------------

    @property
    def rng(self):
        return self.game.rng

    @property
    def con(self):
        return self.game.con

    def say(self, text, *styles):
        self.con.say(text, *styles)

    def name(self, cap=False):
        base = self.ai.display_name(self)
        if self.data.get("the"):
            base = ("The " if cap else "the ") + base
        return base

    @property
    def max_hp(self):
        return self.ai.max_hp(self)

    @property
    def alive(self):
        return self.state["alive"]

    def show_bars(self):
        g = self.game
        you, you_style = bar(g.state.hp, g.state.max_hp, 14)
        them, them_style = bar(self.state["hp"], self.max_hp, 14)
        left = f"  You [{you}] {g.state.hp:>2}/{g.state.max_hp:<2}"
        right = f"   {self.ai.display_name(self)} [{them}] {self.state['hp']}/{self.max_hp}"
        if self.con.color:
            left = left.replace(f"[{you}]", "[" + self.con.paint(you, you_style) + "]")
            right = right.replace(f"[{them}]", "[" + self.con.paint(them, them_style) + "]")
        self.con.raw(left + right)

    # -- flow ---------------------------------------------------------------

    def begin(self):
        first = not self.state.get("met")
        self.state["met"] = True
        self.game.encounter_hp = self.game.state.hp
        self.con.raw()
        self.con.rule("COMBAT", "red")
        self.ai.on_begin(self, first)
        self.say(self.data["intro"] if first else self.data["return"], "red")
        self.con.raw()
        self.show_bars()
        if "tip:combat" not in self.game.state.flags:
            self.game.state.flags.append("tip:combat")
            self.say("(You're in a fight. Type ATTACK to strike, DEFEND to brace for a heavy "
                     "blow, USE <item> to drink a potion, or FLEE to run back the way you "
                     "came. Type HELP for more.)", "dim")

    def player_attack(self):
        """Returns True if the monster gets a turn afterwards."""
        g = self.game
        dmg, crit = g.roll_attack()
        weapon_verb = ITEMS[g.state.weapon]["verb"] if g.state.weapon else "punch"
        if dmg == 0:
            self.say(f"You {weapon_verb} {self.name()}, but your blow goes wide.")
            return True
        prefix = "A critical blow! " if crit else ""
        if self.opening:
            dmg *= 2
            prefix = "You seize the opening! " + prefix
        dmg, notes = self.ai.mitigate(self, dmg)
        self.damage_monster(dmg)
        self.say(f"{prefix}You {weapon_verb} {self.name()} for {dmg} damage.",
                 "bold" if crit or self.opening else "")
        for note in notes:
            self.say(note, "dim")
        # Phase changes come first, so no single blow can skip a boss phase.
        self.ai.after_damage(self)
        if self.state["hp"] <= 0:
            self.victory()
            return False
        return True

    def player_defend(self):
        self.defending = True
        self.say("You plant your feet and raise your guard.")
        return True

    def try_flee(self):
        """Returns True if the attempt failed (so the monster acts)."""
        g = self.game
        dest = g.state.prev_room
        if dest is None or dest == g.state.room:
            dest = next(iter(ROOMS[g.state.room]["exits"].values()))
        chance = self.data["flee_chance"]
        if self.rng.random() < chance:
            self.say(f"You break away from {self.name()} and run!", "yellow")
            self.ai.on_flee(self)
            g.combat = None
            g.move_to(dest, fleeing=True)
            return False
        self.say(f"You try to break away, but {self.name()} cuts off your escape!", "yellow")
        return True

    def enemy_turn(self):
        if not self.alive or self.game.state.hp <= 0:
            return
        self.opening = False
        self.ai.act(self)
        self.defending = False
        if self.game.state.hp > 0 and self.alive:
            self.show_bars()

    def damage_monster(self, amount):
        amount = max(0, amount)
        self.state["hp"] = max(0, self.state["hp"] - amount)
        self.game.state.stats["damage_dealt"] += amount

    def heal_monster(self, amount):
        before = self.state["hp"]
        self.state["hp"] = min(self.max_hp, before + amount)
        return self.state["hp"] - before

    def roll(self, attack):
        return self.rng.randint(attack - 2, attack + 1)

    def hit_player(self, raw, text, ignore_armour=False):
        """Apply a monster's blow to the player and narrate it. Returns damage dealt."""
        g = self.game
        defence = 0 if ignore_armour else g.defence()
        dmg = max(1, raw - defence)
        guarded = ""
        if self.defending:
            dmg = int(dmg * DEFEND_FACTOR)
            guarded = " You take most of it on your guard."
        g.state.hp = max(0, g.state.hp - dmg)
        g.state.stats["damage_taken"] += dmg
        self.say(f"{text}!{guarded} ", "")
        self.con.raw(f"  → You take {dmg} damage.", "red" if dmg else "dim")
        return dmg

    def victory(self):
        g = self.game
        self.state["alive"] = False
        self.state["hp"] = 0
        g.state.stats["kills"] += 1
        g.combat = None
        self.con.raw()
        if self.data["death"]:
            self.say(self.data["death"], "green")
        room_items = g.state.room_items[g.state.room]
        for item in self.data["drops"]:
            room_items.append(item)
        if self.data["drops"]:
            names = ", ".join(ITEMS[i]["name"] for i in self.data["drops"])
            self.say(f"Left behind: {names}.", "cyan")
        self.ai.on_death(self)

    def use_sunstone(self):
        """Returns True if using the stone cost the player their turn."""
        return self.ai.on_sunstone(self)


# --------------------------------------------------------------------------
# Behaviours
# --------------------------------------------------------------------------

class Behaviour:
    def display_name(self, c):
        return c.data["name"]

    def max_hp(self, c):
        return c.data["hp"]

    def on_begin(self, c, first):
        pass

    def on_flee(self, c):
        pass

    def on_death(self, c):
        pass

    def mitigate(self, c, dmg):
        return dmg, []

    def after_damage(self, c):
        pass

    def act(self, c):
        raise NotImplementedError

    def on_sunstone(self, c):
        c.say("You hold up the Sunstone Shard. It glows warmly, but "
              f"{c.name()} has no shadow for it to burn. This isn't what it's for.", "dim")
        return False


class WolfBehaviour(Behaviour):
    BITES = [
        "Gloomfang lunges and its jaws snap shut on your arm",
        "Gloomfang rakes its claws across your chest",
        "Gloomfang slams into you shoulder-first, teeth bared",
        "Gloomfang darts in low and tears at your leg",
    ]

    def act(self, c):
        st = c.state
        if not st.get("frenzy") and st["hp"] <= c.max_hp // 2:
            st["frenzy"] = True
            c.say("Blood mats Gloomfang's fur. Its eyes roll white and it begins to snap and "
                  "snarl in a frenzy: faster, wilder, more dangerous!", "yellow")
        attack = c.data["attack"] + (2 if st.get("frenzy") else 0)
        if not st.get("frenzy") and c.rng.random() < 0.2:
            c.say("Gloomfang circles you, low and silent, hunting for an opening.")
            return
        c.hit_player(c.roll(attack), c.rng.choice(self.BITES))
        if c.game.state.hp > 0 and c.rng.random() < (0.45 if st.get("frenzy") else 0.25):
            c.hit_player(c.roll(attack - 1), "Before you can recover, it twists and bites again")


class WardenBehaviour(Behaviour):
    STRIKES = [
        "The Bone Warden lowers its shield and brings its longsword down in a precise, practised arc",
        "The Bone Warden thrusts past your guard with mechanical precision",
        "The Bone Warden slams the rim of its shield into you, then follows with a cut",
    ]

    def mitigate(self, c, dmg):
        if c.state.get("guard"):
            return max(1, dmg // 2), ["Your blow crashes into the raised tower shield. Only "
                                      "part of the force gets through."]
        return dmg, []

    def act(self, c):
        st = c.state
        turn = st.get("turn", 0)
        st["turn"] = turn + 1
        st["guard"] = False
        if turn % 2 == 1:
            st["guard"] = True
            c.say("The Bone Warden sets its tower shield and stands immovable, watching you "
                  "through the slit. Its guard is up.", "yellow")
            return
        attack = c.data["attack"] + (1 if st["hp"] <= c.max_hp // 3 else 0)
        c.hit_player(c.roll(attack), c.rng.choice(self.STRIKES))


class TrollBehaviour(Behaviour):
    REGEN = 2
    BLOWS = [
        "The Mire Troll swings its axle-club in a wide, lazy arc that catches your side",
        "The Mire Troll backhands you with a fist like a boulder",
        "The Mire Troll stamps forward and jabs the club into your ribs",
    ]

    def on_begin(self, c, first):
        # It heals completely while you're away, and forgets its rhythm.
        c.state["hp"] = c.max_hp
        c.state["turn"] = 0
        c.state["windup"] = False

    def act(self, c):
        st = c.state
        healed = c.heal_monster(self.REGEN)
        if healed:
            c.say(f"The troll's wounds bubble and knit closed. (+{healed})", "dim")
        if st.get("windup"):
            st["windup"] = False
            hit = c.hit_player(int(c.roll(c.data["attack"]) * 2.5),
                               "The axle-club comes down like a falling tree")
            if c.defending:
                c.opening = True
                c.say("You brace just in time. The blow drives you to one knee, but you hold, "
                      "and the club sinks deep into the mud. The troll is wide open!", "yellow")
            elif hit >= 8:
                c.say("Your ears ring. You should have braced for that.", "dim")
            return
        turn = st.get("turn", 0)
        st["turn"] = turn + 1
        if turn % 3 == 2:
            st["windup"] = True
            c.say("The Mire Troll heaves its club high over its head with both hands, muscles "
                  "bunching. It's going to bring its whole weight down next turn. "
                  "Brace yourself! (DEFEND)", "yellow")
            return
        c.hit_player(c.roll(c.data["attack"]), c.rng.choice(self.BLOWS))


class KingBehaviour(Behaviour):
    PHASE2_HP = 30

    def on_flee(self, c):
        # The hall's darkness restores him while you're gone (but a pinned shade stays pinned).
        c.state["hp"] = self.max_hp(c)
        c.state["turn"] = 0
        c.state["windup"] = False
        c.say("Behind you, the darkness of the hall flows back into the King, mending "
              "everything you broke.", "magenta")

    ARMOUR = 2
    STRIKES = [
        "The Hollow King's greatsword sweeps toward you with terrible, unhurried grace",
        "The Hollow King drives a gauntleted fist into your shoulder",
        "The Hollow King advances, and his blade bites through your guard",
    ]
    DRAINS = [
        "The shade's claws pass into your chest and close around something warm",
        "The shadow wraps around you, cold as a grave, and drinks",
    ]

    def display_name(self, c):
        return "Hollow King" if c.state.get("phase", 1) == 1 else "Hollow Shade"

    def max_hp(self, c):
        return c.data["hp"] if c.state.get("phase", 1) == 1 else self.PHASE2_HP

    def mitigate(self, c, dmg):
        st = c.state
        if st.get("phase", 1) == 1:
            notes = [] if st.get("armour_noted") else [
                "Your blow rings off black iron. His armour soaks up part of every hit."]
            st["armour_noted"] = True
            return max(1, dmg - self.ARMOUR), notes
        if st.get("pinned"):
            return dmg, []
        notes = ["Your blade passes through him like smoke. Only a sliver of the blow finds "
                 "anything to cut."]
        if not st.get("hinted"):
            st["hinted"] = True
            if c.game.has("sunstone"):
                notes.append("At your side, the Sunstone Shard blazes hot, as if begging to be "
                             "raised.")
            else:
                notes.append("Steel will not hold this thing. You need something else. "
                             "Something bright.")
        return dmg // 4, notes

    def after_damage(self, c):
        st = c.state
        if st.get("phase", 1) == 1 and st["hp"] <= self.PHASE2_HP:
            st.update(phase=2, hp=self.PHASE2_HP, turn=0, windup=False)
            c.con.raw()
            c.say("The Hollow King staggers. With a sound like a cracking bell, his "
                  "breastplate splits from collar to belt. Black smoke boils out of every "
                  "seam, and the armour falls away in pieces, empty, clattering across the "
                  "floor.\n\n"
                  "What rises from it is a towering SHADOW with a crown of cold fire. Its "
                  "voice is everywhere at once:\n\n"
                  "\"YOU CANNOT KILL WHAT IS ALREADY HOLLOW.\"", "magenta")
            c.con.raw()

    def act(self, c):
        st = c.state
        g = c.game
        if st.get("phase", 1) == 1:
            if st.get("windup"):
                st["windup"] = False
                c.hit_player(c.roll(c.data["attack"]) * 2,
                             "The darkened greatsword falls like an executioner's axe")
                if c.defending:
                    c.opening = True
                    c.say("You turn the blow aside at the last instant. The greatsword bites "
                          "deep into the flagstones and sticks fast. An opening!", "yellow")
                return
            turn = st.get("turn", 0)
            st["turn"] = turn + 1
            if turn % 3 == 2:
                st["windup"] = True
                c.say("The Hollow King lifts his greatsword in both hands, and the air around "
                      "the blade darkens. \"KNEEL.\" A crushing blow is coming. (DEFEND)",
                      "yellow")
                return
            c.hit_player(c.roll(c.data["attack"]), c.rng.choice(self.STRIKES))
            return

        if st.get("pinned"):
            c.hit_player(c.roll(7), "The pinned shade thrashes and rakes you with burning, "
                                    "half-solid claws")
            return
        mended = c.heal_monster(3)
        if mended:
            c.say(f"Darkness seeps out of the corners of the hall and into the shade, mending "
                  f"it. (+{mended})", "magenta")
        turn = st.get("turn", 0)
        st["turn"] = turn + 1
        if turn % 3 == 2:
            c.hit_player(c.rng.randint(6, 9), "The shade WAILS, a hundred years of hunger in "
                         "one sound. It goes straight through your armour and into your bones",
                         ignore_armour=True)
            return
        dealt = c.hit_player(c.roll(8), c.rng.choice(self.DRAINS))
        healed = c.heal_monster(dealt)
        if healed and g.state.hp > 0:
            c.say(f"The shade swells as it feeds on your warmth. (+{healed})", "magenta")

    def on_sunstone(self, c):
        st = c.state
        if st.get("phase", 1) == 1:
            c.say("You raise the Sunstone Shard. Its light washes over the Hollow King's black "
                  "armour and simply... stops, like sunlight on a closed door. The stone dims "
                  "in your hand, patient. Not yet. The shadow is still hiding inside the iron.",
                  "yellow")
            return False
        if st.get("pinned"):
            c.say("The shade is already pinned by the dawn. Finish it!", "dim")
            return False
        g = c.game
        g.remove_from_inventory("sunstone")
        st["pinned"] = True
        c.con.raw()
        c.say("You raise the Sunstone Shard high, and DAWN BREAKS inside the Throne Hall.\n\n"
              "Gold light pours from the crystal, through the rotted banners, into every "
              "corner where a shadow could hide. The shade SHRIEKS. Where the light touches "
              "it, smoke hardens into something grey and solid and burning, a shape that can "
              "bleed. The crown of cold fire gutters.\n\n"
              "The shard crumbles to warm golden dust between your fingers, its work done. "
              "The shade is pinned to the world.", "yellow", )
        c.damage_monster(18)
        c.con.raw("  → The dawn sears the shade for 18 damage.", "yellow")
        if st["hp"] <= 0:
            c.victory()
            return False
        return True

    def on_death(self, c):
        c.game.win()


BEHAVIOURS = {
    "wolf": WolfBehaviour,
    "warden": WardenBehaviour,
    "troll": TrollBehaviour,
    "king": KingBehaviour,
}
