#!/usr/bin/env python3
"""THE HOLLOW CROWN - a text adventure for the command line.

Run:  python3 hollow_crown.py [--seed N] [--save-dir DIR] [--no-color]
Standard library only (Python 3.8+).
"""
import argparse
import json
import os
import random
import re
import sys
import textwrap
from pathlib import Path

SAVE_VERSION = 1
WIDTH = 78
USE_COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

CODES = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33",
         "blue": "34", "magenta": "35", "cyan": "36"}


def paint(text, *styles):
    if not USE_COLOR or not styles:
        return text
    return "\033[" + ";".join(CODES[s] for s in styles) + "m" + text + "\033[0m"


def out(text="", style=()):
    """Print text, word-wrapped, preserving leading indentation per line."""
    if isinstance(style, str):
        style = (style,)
    for line in str(text).split("\n"):
        if not line.strip():
            print()
            continue
        indent = line[:len(line) - len(line.lstrip())]
        print(paint(textwrap.fill(line.strip(), WIDTH, initial_indent=indent,
                                  subsequent_indent=indent + ("  " if line.lstrip()[:1] in "-*•" else "")),
                    *style))


def bar(cur, mx, width=20):
    cur = max(0, cur)
    filled = round(width * cur / mx) if mx else 0
    return "[" + "#" * filled + "." * (width - filled) + f"] {cur}/{mx}"


# --------------------------------------------------------------------------
# WORLD DATA
# --------------------------------------------------------------------------

ITEMS = {
    "iron_sword": dict(
        name="iron sword", aliases=["sword", "blade"], kind="weapon", power=5, verb="slash",
        desc="A plain, honest sword with a keen edge. The smith's mark is stamped near the hilt. "
             "Equipping it adds +5 attack."),
    "chain_mail": dict(
        name="chain mail", aliases=["mail", "armour", "armor", "hauberk"], kind="armor", defense=3,
        desc="A shirt of riveted rings, old but well oiled. Equipping it reduces every hit you take by 3."),
    "healing_potion": dict(
        name="healing potion", aliases=["potion", "vial"], kind="heal", heal=25,
        desc="A stoppered vial of ruby liquid that smells of mint and iron. Restores 25 health."),
    "healing_herb": dict(
        name="healing herb", aliases=["herb", "herbs", "bundle"], kind="heal", heal=12,
        desc="A bundle of silvery-green leaves tied with twine. Chewed, it knits wounds. Restores 12 health."),
    "red_elixir": dict(
        name="red elixir", aliases=["elixir", "flask"], kind="heal", heal=40,
        desc="A heavy flask of thick crimson draught, warm to the touch. Restores 40 health."),
    "sunstone": dict(
        name="sunstone", aliases=["stone", "gem", "sun stone", "relic"], kind="relic",
        desc="A palm-sized gem that holds a small, steady sunrise. Its warmth is the first real comfort "
             "you have felt since the crypt. Surely this is what the old priests hid from the dark."),
}

ROOMS = {
    "inn": dict(
        name="The Wayfarer's Rest",
        desc="A low-beamed common room smelling of woodsmoke and stale ale. A fire mutters in the hearth, "
             "and the few villagers who remain sit with their backs to the walls and their eyes on the "
             "door. Behind the bar, a broad woman named Marta polishes the same mug she has been "
             "polishing for an hour. A rack by the door holds a few supplies.",
        exits={"east": "square"},
        items=["healing_potion"],
        features={"hearth": dict(desc="The fire is the only cheerful thing in the village. Someone has "
                                      "carved a sun into the mantel, long ago.")},
        npc="marta"),
    "square": dict(
        name="Village Square",
        desc="Weeds push between the cobbles of Ashford's square. A dry fountain stands at its centre, "
             "its basin full of dead leaves. Shutters are drawn on every house. To the north, a trail "
             "disappears into the Whispering Wood; to the east, the smithy's chimney still smokes. "
             "The inn lies west. Far to the north, above the trees, a black spire blots out the stars.",
        exits={"west": "inn", "north": "forest", "east": "smithy"},
        items=[],
        features={"fountain": dict(desc="Dry as bone. Scratched into the rim: 'WHEN THE SUN FAILS, REMEMBER "
                                        "THE SUN.' Someone has underlined it twice.")}),
    "smithy": dict(
        name="Brannoch's Smithy",
        desc="The forge is banked but warm. Hammers hang in order of size above a scarred anvil. The smith "
             "left in a hurry, and in a hurry a smith leaves finished work behind: a sword lies on the "
             "workbench, wrapped in an oily cloth.",
        exits={"west": "square"},
        items=["iron_sword"],
        features={"anvil": dict(desc="A dent in the face of the anvil shows where it was struck ten "
                                     "thousand times. It rings faintly when you touch it.")}),
    "forest": dict(
        name="The Whispering Wood",
        desc="Pale trees crowd the trail and the wind makes a sound like muttering. Claw marks gouge the "
             "bark at the height of a man's head. The trail forks: east toward a smoke-smudged "
             "clearing, north into a hillside cave, south back to the village.",
        exits={"south": "square", "east": "clearing", "north": "cave"},
        items=[],
        features={"claw marks": dict(aliases=["claws", "marks", "bark", "trees"],
                                     desc="Deep and fresh. Whatever made them is large, quick, and "
                                          "hungry.")},
        monster="dire_wolf"),
    "clearing": dict(
        name="Orlen's Clearing",
        desc="A ring of standing stones surrounds a small hut with a turf roof. Herbs hang drying from "
             "the eaves. The air here feels cleaner, as though the shadows think twice before entering. "
             "A set of old mail armour hangs from a peg on the hut wall. The only way out is west.",
        exits={"west": "forest"},
        items=["chain_mail"],
        features={"stones": dict(aliases=["standing stones", "stone", "circle"],
                                 desc="Each stone is carved with a faded sun. Moss has eaten the "
                                      "rest of the lettering.")},
        npc="orlen"),
    "cave": dict(
        name="The Troll Cave",
        desc="The cave mouth yawns wide enough for a wagon. Gnawed bones litter the floor and the stench "
             "is staggering. The cave narrows to the north into worked stone: steps leading down toward "
             "an old crypt. The forest lies south.",
        exits={"south": "forest", "north": "crypt"},
        items=[],
        features={"bones": dict(aliases=["bone"], desc="Sheep, deer, and, you decide not to look "
                                                       "closely, something with boots.")},
        monster="cave_troll"),
    "crypt": dict(
        name="The Forgotten Crypt",
        desc="Rows of stone sarcophagi line a vaulted hall, their lids carved with sleeping priests. At "
             "the far end stands an altar of white marble, its surface stained by centuries. The "
             "air is cold enough to see your breath. A staircase climbs north toward a grey light. "
             "The cave lies south.",
        exits={"south": "cave", "north": "gate"},
        items=[],
        features={
            "altar": dict(aliases=["marble", "white altar"],
                          desc="The altar is carved with a sunburst whose centre has been chiselled out "
                               "and mortared over. The mortar is newer than the marble.",
                          reveal="sunstone",
                          reveal_text="You press the mortared hollow. It crumbles, and within, wrapped "
                                      "in rotted silk, lies a gem that glows like a held breath of "
                                      "sunlight. The SUNSTONE!"),
            "sarcophagi": dict(aliases=["sarcophagus", "lids", "priests", "tombs"],
                               desc="The priests sleep with hands folded over sunburst medallions. "
                                    "Every medallion has been pried away.")},
        monster="bone_warden"),
    "gate": dict(
        name="The Broken Gate",
        desc="A ruined gatehouse straddles a causeway of black stone. Ahead, the Hollow King's citadel "
             "rises, windows dark, its great doors hanging open like a jaw. Wind carries a whisper of "
             "something that is not quite words. An abandoned soldier's pack rests against the wall. "
             "The crypt stairs lead south, the throne hall lies north.",
        exits={"south": "crypt", "north": "throne"},
        items=["red_elixir"],
        features={"pack": dict(aliases=["soldier's pack", "soldiers pack"],
                               desc="Whoever owned it never left. The only thing still worth "
                                    "taking is a flask of red elixir.")}),
    "throne": dict(
        name="The Hollow Throne",
        desc="A vast hall of black glass. Along the walls, torches burn with a cold, colourless flame. "
             "Upon a throne of fused bone sits a figure in a crown of shadow, a king-shaped absence "
             "that drinks the light. The gate lies south.",
        exits={"south": "gate"},
        items=[],
        features={"throne": dict(desc="Hundreds of tiny skulls, fused into a seat. Do not look too "
                                      "long.")},
        monster="hollow_king"),
}

MONSTERS = {
    "dire_wolf": dict(
        name="Dire Wolf", hp=22, atk=6, aliases=["wolf", "dire wolf", "beast"],
        desc="A wolf the size of a pony, ribs showing, yellow eyes locked on you. It hunts in a rhythm: "
             "bite, crouch, then a pounce that can knock a grown man flat.",
        intro="A massive wolf steps out of the trees, hackles raised, lips peeled from yellow fangs.",
        death="The Dire Wolf collapses with a last rattling breath. The wood is quiet at last."),
    "cave_troll": dict(
        name="Cave Troll", hp=34, atk=10, aliases=["troll", "cave troll", "giant"],
        desc="Grey, warty and almost as wide as the cave itself. Slow and clumsy, but a single hit "
             "with that club could crack a skull. Its wounds close before your eyes; you need to out-damage it.",
        intro="The ground shakes. A Cave Troll lumbers out of the dark, dragging a club made from a "
              "whole tree.",
        death="The Cave Troll topples like a felled oak, and its wounds, at last, stay open."),
    "bone_warden": dict(
        name="Bone Warden", hp=30, atk=8, aliases=["warden", "skeleton", "bone warden", "guardian"],
        desc="A skeleton in rusted plate, bound to guard the crypt. Its armour turns aside part of every "
             "blow, and when its eye sockets flare green it drinks the life out of you.",
        intro="A sarcophagus lid grinds aside. A skeleton in rusted plate rises, green fire kindling in "
              "its eye sockets. 'NONE... MAY... DISTURB... THE PRIESTS.'",
        death="The Bone Warden clatters apart. The green fire gutters out and the bones lie still."),
    "hollow_king": dict(
        name="Hollow King", hp=70, atk=9, aliases=["king", "hollow king", "boss", "shadow"],
        desc="A tall figure of living shadow wearing a crown of blackened iron. A shifting ward of "
             "darkness wraps him, and mortal weapons barely disturb it.",
        intro="The figure on the throne lifts its head. Two points of cold light open in its hood. "
              "'Another candle come to the dark,' the Hollow King says, 'how brave. How brief.' "
              "Shadows peel from the walls and gather around him like a cloak.",
        death="The Hollow King shrieks as the last of his shadow burns away. The crown clatters to "
              "the floor and rolls in a slow circle. Beneath it there was never anything but "
              "a tired old man, and then not even that."),
}

MARTA_HUB = "What'll it be, love?"

NPCS = {
    "marta": dict(
        name="Marta", aliases=["marta", "innkeeper", "woman", "barkeep"],
        desc="A broad, weathered woman with flour on her sleeves and a bruise-coloured shadow under each eye. "
             "She watches the door even while she talks.",
        entry=lambda g: "return" if "first" in g.seen("marta") else "first",
        nodes={
            "first": dict(
                text="Marta sets the mug down. \"A stranger who walks in on their own feet. Sit, "
                     "sit. Ashford's been dying by inches since the Hollow King took the old fortress "
                     "north of here. You've come to do something about it, haven't you? You have that look.\"",
                next="hub"),
            "return": dict(text="\"Back again, love? Still breathing, I see. Good.\"", next="hub"),
            "hub": dict(
                text="\"Ask what you like. I've got time and nothing else.\"",
                choices=[
                    dict(label="Who is the Hollow King?", goto="king", once=True),
                    dict(label="How do I beat him?", goto="beat", once=True, req=["heard_king"]),
                    dict(label="Where can I find a weapon?", goto="smith", once=True),
                    dict(label="Any advice for the road?", goto="advice", once=True),
                    dict(label="What's in the crypt north of the troll's cave?", goto="crypt", once=True),
                ]),
            "king": dict(
                text="\"A lord, once. Then he made a bargain with the dark and now there's nothing of him "
                     "left but a crown and a hunger. They say no blade bites him: he wears a ward of "
                     "shadow thick as a winter coat. My husband went north with a good sword. The sword "
                     "came back. It was cut clean through.\" Her jaw tightens. "
                     "\"The hermit Orlen, in the clearing past the wood, was a priest of the old sun-order. If "
                     "anyone knows how a shadow dies, it's him.\"",
                set=["heard_king"], next="hub"),
            "beat": dict(
                text="\"If I knew, I'd have done it myself. But shadow's weakness is light, isn't it? "
                     "Every child's tale says so. Talk to Orlen. And take that carving on the "
                     "mantel as a hint if you like. The old order's sign was a sun.\"",
                next="hub"),
            "smith": dict(
                text="\"Brannoch's smithy, east of the square. He fled when the wolves came, but "
                     "his work's still on the bench. Take it; he'd rather it be used than rust.\"",
                next="hub"),
            "advice": dict(
                text="\"Three things. One: the wood is watched by a wolf who'll bite, crouch, then pounce, so "
                     "BRACE when it crouches. Two: don't fight on an empty stomach, and take this.\" She "
                     "presses a vial into your hand. \"Three: potions work in the middle of a fight, "
                     "so don't be proud.\"",
                give="healing_potion", next="hub"),
            "crypt": dict(
                text="\"The old priests' resting place. A warden guards it, they say, a skeleton that "
                     "won't take no for an answer. I wouldn't go. But the priests did bury something "
                     "there when the Order fell. Orlen can tell you more than I can.\"",
                set=["heard_crypt"], next="hub"),
        }),
    "orlen": dict(
        name="Orlen", aliases=["orlen", "hermit", "priest", "old man", "man"],
        desc="A gaunt old man with a white beard and the posture of someone who was once much "
             "straighter. A faded sunburst is stitched on his collar.",
        entry=lambda g: ("return" if g.seen("orlen") else
                         "first_warm" if "heard_king" in g.s["flags"] else "first_cold"),
        nodes={
            "first_cold": dict(
                text="The old man squints. \"Nobody comes here by accident. If you're one of the "
                     "King's, I'll know it. No? A traveller. Well. Sit. It's been a long while "
                     "since I talked to a living soul.\"",
                next="hub"),
            "first_warm": dict(
                text="The old man's face softens. \"Marta sent you. Good woman. Then you've heard of the "
                     "King. Ask. I'll tell you what I can, for what's left of the Order.\"",
                next="hub"),
            "return": dict(text="\"Still alive. Good. What else?\"", next="hub"),
            "hub": dict(
                text="Orlen folds his hands. \"Well?\"",
                choices=[
                    dict(label="Tell me about the Hollow King.", goto="king", once=True),
                    dict(label="How can I hurt him?", goto="ward", once=True),
                    dict(label="Where is the Sunstone?", goto="where", once=True, req=["heard_sunstone"]),
                    dict(label="How do I use the Sunstone?", goto="use", once=True, req=["heard_sunstone"]),
                    dict(label="Any advice about the beasts between here and the citadel?",
                         goto="beasts", once=True),
                    dict(label="Can you spare any supplies?", goto="supplies", once=True),
                    dict(label="I'll cut him down with plain steel.", goto="fool", once=True),
                ]),
            "king": dict(
                text="\"Lord Aldric. Our patron. The Order failed him, or he failed us, depending on who "
                     "tells it. He bargained for power over death and the dark gave it, with "
                     "interest. Now the dark wears him.\"",
                set=["heard_king"], next="hub"),
            "ward": dict(
                text="\"His shadow-ward. Steel scratches it, no more. Shadow cannot stand the sun, "
                     "and the Order made one such sun in a stone: the SUNSTONE. When the Order "
                     "fell, we hid it. If you have it when you face him, the ward will break and "
                     "burn. Without it, you could strike him a hundred times and not leave a mark.\"",
                set=["heard_sunstone"], next="hub"),
            "where": dict(
                text="\"The crypt north of the troll's cave. We sealed it in the altar, in the hollow where "
                     "the sunburst's heart should be. Look closely at the altar. The warden guards "
                     "the way and will not give it freely.\"",
                set=["heard_crypt"], next="hub"),
            "use": dict(
                text="\"Carry it to the throne hall. Once he looms over you, hold it up: USE it "
                     "against him. The ward breaks and the light will bite him. After that, steel "
                     "will hurt him too. But beware. When he is half-broken, the dark in him wakes "
                     "properly. He will gather shadows for a great blow. Brace when he does.\"",
                next="hub"),
            "beasts": dict(
                text="\"The wolf: bite, crouch, pounce. Brace on the crouch and the pounce "
                     "will hurt half as much. The troll heals fast, so hit it hard and don't dither. "
                     "The warden drinks your life when its eyes flare green. Wear armour: every "
                     "point counts.\"",
                next="hub"),
            "supplies": dict(
                text="\"A little. Take these herbs and the mail on the wall; I was a priest, not a "
                     "soldier, and I'm done pretending.\"",
                give="healing_herb", next="hub"),
            "fool": dict(
                text="Orlen laughs, a dry sound. \"Others tried. Their swords are still up there, "
                     "broken. Light first, then steel, my friend.\"",
                next="hub"),
        }),
}

DIRECTIONS = {"n": "north", "s": "south", "e": "east", "w": "west",
              "north": "north", "south": "south", "east": "east", "west": "west"}
STOP_WORDS = {"the", "a", "an", "to", "at", "my", "some", "up", "with", "on", "in", "into", "of"}

HELP_TEXT = """\
HOW TO PLAY
Type short commands, such as "take sword" or "go north". Capitals don't matter.
Short names work: "take sword" is enough for "iron sword".

MOVING AND LOOKING
  go <north|south|east|west>   or just  n / s / e / w
  look (l)                     describe the room again
  examine <thing> (x)          inspect an item, person, monster or feature of the room.
                               Look closely at things in the room descriptions!
  status (st)                  health, attack, defence, equipment, location
  inventory (i)                what you are carrying

ITEMS
  take <item>   drop <item>   use <item>   equip <item>   unequip <item>
  Weapons raise your attack, armour reduces damage you take, potions heal.

PEOPLE
  talk to <name>               conversations offer numbered choices. Type the number.

COMBAT (turn-based; monsters guard certain rooms and attack on sight)
  attack (a)    hit the enemy
  defend        brace: halves the next damage you take
  use <item>    healing items work mid-fight (but cost your turn)
  flee          try to run back where you came from (can fail)
  Enemies have patterns. Watch the narration for warning signs.

OTHER
  save [name]   load [name]    save/load your game to a JSON file
  help (?)      this text      quit (q)
"""

TITLE = r"""
  +--------------------------------------------------+
  |                                                  |
  |        T H E   H O L L O W   C R O W N           |
  |                                                  |
  |             .  *  .   \ | /   .  *  .             |
  |          ---==  the sun fails  ==---             |
  |                                                  |
  +--------------------------------------------------+
"""

INTRO = ("Ashford is dying. For a year the Hollow King has crept south from his black citadel, and the "
         "crops, the animals and the people have gone to ash and silence. You are a wanderer with no "
         "name worth singing and nothing to lose. Tonight you have reached the last inn in the "
         "last village.\n\nPerhaps someone here knows how a shadow can be killed.")


# --------------------------------------------------------------------------
# GAME
# --------------------------------------------------------------------------

class Game:
    def __init__(self, rng=None, save_dir=".", input_fn=input):
        self.rng = rng or random.Random()
        self.save_dir = Path(save_dir)
        self.input = input_fn
        self.s = self.new_state()
        self.over = None  # None | "dead" | "won" | "quit"

    # ----- state -----
    @staticmethod
    def new_state():
        return {
            "version": SAVE_VERSION,
            "location": "inn",
            "prev_location": None,
            "hp": 45, "max_hp": 45, "base_attack": 4,
            "equipped": {"weapon": None, "armor": None},
            "inventory": [],
            "room_items": {r: list(d["items"]) for r, d in ROOMS.items()},
            "revealed": [],
            "monsters": {m: {"hp": d["hp"], "alive": True, "turn": 0} for m, d in MONSTERS.items()},
            "in_combat": None,
            "braced": False,
            "ward_broken": False,
            "boss_phase": 1,
            "dialogue": {},
            "flags": [],
            "visited": [],
            "turns": 0,
            "killed_by": None,
        }

    def seen(self, npc):
        return self.s["dialogue"].get(npc, [])

    # ----- derived stats -----
    def attack_power(self):
        w = self.s["equipped"]["weapon"]
        return self.s["base_attack"] + (ITEMS[w]["power"] if w else 0)

    def defense(self):
        a = self.s["equipped"]["armor"]
        return ITEMS[a]["defense"] if a else 0

    def room(self):
        return ROOMS[self.s["location"]]

    def room_monster(self):
        mid = self.room().get("monster")
        if mid and self.s["monsters"][mid]["alive"]:
            return mid
        return None

    # ----- output helpers -----
    def describe_room(self, full=True):
        r = self.room()
        out("\n" + paint("== " + r["name"] + " ==", "bold", "cyan"))
        if full:
            out(r["desc"])
        items = [ITEMS[i]["name"] for i in self.s["room_items"][self.s["location"]]]
        if items:
            out("You can see: " + ", ".join(items) + ".", "yellow")
        npc = r.get("npc")
        if npc:
            out(f"{NPCS[npc]['name']} is here. (talk to {NPCS[npc]['name'].lower()})", "green")
        out("Exits: " + ", ".join(sorted(r["exits"])) + ".", "dim")

    def combat_line(self):
        mid = self.s["in_combat"]
        m = MONSTERS[mid]
        st = self.s["monsters"][mid]
        out(f"[ You {self.s['hp']}/{self.s['max_hp']}  |  {m['name']} {max(0, st['hp'])}/{m['hp']} ]",
            "bold")

    def say(self, who, text):
        if text.startswith(who):
            out(text)
        else:
            out(f"{paint(who, 'green', 'bold')}: {text}")

    # ----- entering rooms -----
    def enter_room(self):
        loc = self.s["location"]
        first = loc not in self.s["visited"]
        if first:
            self.s["visited"].append(loc)
        self.describe_room(full=True)
        mid = self.room_monster()
        if mid:
            self.s["in_combat"] = mid
            self.s["braced"] = False
            out()
            out(MONSTERS[mid]["intro"], "red")
            out("Combat! Commands: attack, defend, use <item>, flee.", "dim")
            self.combat_line()

    # ----- parsing -----
    def parse(self, line):
        tokens = re.findall(r"[a-z0-9']+", line.lower())
        if not tokens:
            return None, "", []
        verb, rest = tokens[0], tokens[1:]
        if verb in DIRECTIONS:
            return "go", DIRECTIONS[verb], []
        if verb in ("go", "walk", "move", "head", "run") and rest and rest[-1] in DIRECTIONS:
            return "go", DIRECTIONS[rest[-1]], []
        if verb == "pick" and rest[:1] == ["up"]:
            rest = rest[1:]
            verb = "take"
        if verb == "look" and rest and rest[0] in ("at", "in", "inside"):
            verb = "examine"
        if verb == "talk" or verb == "speak" or verb == "chat":
            verb = "talk"
        aliases = {
            "l": "look", "x": "examine", "inspect": "examine", "read": "examine", "search": "examine",
            "get": "take", "grab": "take", "i": "inventory", "inv": "inventory", "items": "inventory",
            "st": "status", "stats": "status", "wield": "equip", "wear": "equip", "don": "equip",
            "remove": "unequip", "fight": "attack", "hit": "attack", "kill": "attack", "a": "attack",
            "strike": "attack", "run": "flee", "escape": "flee", "retreat": "flee", "drink": "use",
            "eat": "use", "quaff": "use", "brace": "defend", "guard": "defend", "block": "defend",
            "?": "help", "h": "help", "q": "quit", "exit": "quit", "put": "drop", "throw": "drop",
        }
        verb = aliases.get(verb, verb)
        if verb == "use":  # "use stone on king" -> item part only
            for i, t in enumerate(rest):
                if t in ("on", "against", "at", "with"):
                    rest = rest[:i]
                    break
        rest = [t for t in rest if t not in STOP_WORDS]
        return verb, " ".join(rest), rest

    def match(self, query, cands):
        qt = query.split()
        best, hits = 0, []
        for key, names in cands:
            score = 0
            for n in names:
                n = n.lower()
                words = n.split()
                if query == n:
                    score = max(score, 3)
                elif qt and all(t in words for t in qt):
                    score = max(score, 2)
                elif query in n:
                    score = max(score, 1)
            if score > best:
                best, hits = score, [key]
            elif score == best and score > 0:
                hits.append(key)
        return hits

    def item_cands(self, ids):
        return [(i, [ITEMS[i]["name"]] + ITEMS[i]["aliases"]) for i in ids]

    def pick(self, query, cands, notfound):
        hits = self.match(query, cands)
        if not hits:
            out(notfound)
            return None
        if len(hits) > 1:
            out("Which do you mean? Be more specific.")
            return None
        return hits[0]

    # ----- main dispatch -----
    def handle(self, line):
        verb, arg, _ = self.parse(line)
        if verb is None:
            return
        fn = getattr(self, "cmd_" + verb, None)
        if not fn or verb.startswith("_"):
            out(f"I don't understand '{verb}'. Type 'help' to see what you can do.")
            return
        fn(arg)

    # ----- commands: info -----
    def cmd_help(self, arg):
        out(HELP_TEXT)

    def cmd_look(self, arg):
        if arg:
            return self.cmd_examine(arg)
        self.describe_room()
        if self.s["in_combat"]:
            out(MONSTERS[self.s["in_combat"]]["name"] + " is attacking you!", "red")
            self.combat_line()

    def cmd_status(self, arg):
        s = self.s
        w, a = s["equipped"]["weapon"], s["equipped"]["armor"]
        out("\n" + paint("== STATUS ==", "bold", "cyan"))
        out(f"Location : {self.room()['name']}")
        out("Health   : " + bar(s["hp"], s["max_hp"]))
        base = f" (base {s['base_attack']}" + (f" + {ITEMS[w]['name']} {ITEMS[w]['power']}" if w else "") + ")"
        out(f"Attack   : {self.attack_power()}{base}")
        out(f"Defence  : {self.defense()}")
        out("Weapon   : " + (ITEMS[w]["name"] if w else "none (fists)"))
        out("Armour   : " + (ITEMS[a]["name"] if a else "none"))
        dead = [MONSTERS[m]["name"] for m, st in s["monsters"].items() if not st["alive"]]
        out("Defeated : " + (", ".join(dead) if dead else "nothing yet"))
        if s["in_combat"]:
            out(f"You are fighting: {MONSTERS[s['in_combat']]['name']}!", "red")

    def cmd_inventory(self, arg):
        inv = self.s["inventory"]
        if not inv:
            out("You are carrying nothing.")
            return
        out("You are carrying:")
        eq = self.s["equipped"].values()
        for i in inv:
            tag = " (equipped)" if i in eq else ""
            out(f"  - {ITEMS[i]['name']}{tag}: {ITEMS[i]['desc'].split('. ')[0].rstrip('.')}.")

    def cmd_examine(self, arg):
        if not arg:
            out("Examine what?")
            return
        loc = self.s["location"]
        r = self.room()
        cands = []
        cands += [("item:" + k, n) for k, n in self.item_cands(self.s["inventory"])]
        cands += [("item:" + k, n) for k, n in self.item_cands(self.s["room_items"][loc])]
        for f, d in r["features"].items():
            cands.append(("feat:" + f, [f] + d.get("aliases", [])))
        if r.get("npc"):
            n = NPCS[r["npc"]]
            cands.append(("npc:" + r["npc"], n["aliases"] + [n["name"]]))
        if self.room_monster():
            m = MONSTERS[self.room_monster()]
            cands.append(("mon:" + self.room_monster(), m["aliases"] + [m["name"]]))
        if arg in ("room", "around", "here"):
            return self.describe_room()
        key = self.pick(arg, cands, f"You don't see any '{arg}' here.")
        if not key:
            return
        kind, ident = key.split(":", 1)
        if kind == "item":
            out(ITEMS[ident]["desc"])
        elif kind == "npc":
            out(NPCS[ident]["desc"])
        elif kind == "mon":
            out(MONSTERS[ident]["desc"])
            st = self.s["monsters"][ident]
            out(f"It has {max(0, st['hp'])}/{MONSTERS[ident]['hp']} health.", "dim")
        else:
            f = r["features"][ident]
            out(f["desc"])
            rev = f.get("reveal")
            if rev and ident not in self.s["revealed"]:
                self.s["revealed"].append(ident)
                self.s["room_items"][loc].append(rev)
                out(f["reveal_text"], "yellow")

    # ----- commands: movement -----
    def cmd_go(self, arg):
        if arg not in DIRECTIONS:
            out("Go where? Try north, south, east or west.")
            return
        if self.s["in_combat"]:
            out(f"You can't just walk away from the {MONSTERS[self.s['in_combat']]['name']}! "
                "Try 'flee'.", "red")
            return
        dest = self.room()["exits"].get(arg)
        if not dest:
            out("You can't go that way.")
            return
        self.s["prev_location"] = self.s["location"]
        self.s["location"] = dest
        self.s["turns"] += 1
        if self.s["hp"] < self.s["max_hp"]:
            self.s["hp"] += 1  # a little recovery on the road
        self.enter_room()

    # ----- commands: items -----
    def cmd_take(self, arg):
        loc = self.s["location"]
        items = self.s["room_items"][loc]
        if arg in ("all", "everything"):
            if not items:
                out("There's nothing here to take.")
            for i in list(items):
                self._take(i)
            return
        if not arg:
            out("Take what?")
            return
        key = self.pick(arg, self.item_cands(items), f"There's no '{arg}' here to take.")
        if key:
            self._take(key)

    def _take(self, i):
        self.s["room_items"][self.s["location"]].remove(i)
        self.s["inventory"].append(i)
        out(f"You take the {ITEMS[i]['name']}.", "yellow")

    def cmd_drop(self, arg):
        if not arg:
            out("Drop what?")
            return
        key = self.pick(arg, self.item_cands(self.s["inventory"]), f"You aren't carrying any '{arg}'.")
        if not key:
            return
        for slot, v in self.s["equipped"].items():
            if v == key:
                self.s["equipped"][slot] = None
        self.s["inventory"].remove(key)
        self.s["room_items"][self.s["location"]].append(key)
        out(f"You drop the {ITEMS[key]['name']}.")

    def cmd_equip(self, arg):
        if not arg:
            out("Equip what?")
            return
        key = self.pick(arg, self.item_cands(self.s["inventory"]), f"You aren't carrying any '{arg}'.")
        if not key:
            return
        kind = ITEMS[key]["kind"]
        if kind not in ("weapon", "armor"):
            out(f"You can't equip the {ITEMS[key]['name']}.")
            return
        slot = kind
        if self.s["equipped"][slot] == key:
            out(f"The {ITEMS[key]['name']} is already equipped.")
            return
        self.s["equipped"][slot] = key
        if kind == "weapon":
            out(f"You wield the {ITEMS[key]['name']}. Attack is now {self.attack_power()}.", "green")
        else:
            out(f"You don the {ITEMS[key]['name']}. Defence is now {self.defense()}.", "green")
        self.after_action()

    def cmd_unequip(self, arg):
        if not arg:
            out("Unequip what?")
            return
        key = self.pick(arg, self.item_cands(self.s["inventory"]), f"You aren't carrying any '{arg}'.")
        if not key:
            return
        for slot, v in self.s["equipped"].items():
            if v == key:
                self.s["equipped"][slot] = None
                out(f"You remove the {ITEMS[key]['name']}.")
                self.after_action()
                return
        out(f"The {ITEMS[key]['name']} isn't equipped.")

    def cmd_use(self, arg):
        if not arg:
            out("Use what?")
            return
        # "use sunstone on king": keep only the item part
        arg = re.split(r"\b(on|against|at)\b", arg)[0].strip() or arg
        key = self.pick(arg, self.item_cands(self.s["inventory"]), f"You aren't carrying any '{arg}'.")
        if not key:
            return
        it = ITEMS[key]
        if it["kind"] in ("weapon", "armor"):
            return self.cmd_equip(it["name"])
        if it["kind"] == "heal":
            if self.s["hp"] >= self.s["max_hp"]:
                out("You're already at full health. Save it.")
                return
            gain = min(it["heal"], self.s["max_hp"] - self.s["hp"])
            self.s["hp"] += gain
            self.s["inventory"].remove(key)
            out(f"You use the {it['name']} and recover {gain} health. ({self.s['hp']}/{self.s['max_hp']})",
                "green")
            return self.after_action()
        if key == "sunstone":
            return self.use_sunstone()

    def use_sunstone(self):
        mid = self.s["in_combat"]
        if mid != "hollow_king":
            if mid:
                out("The sunstone flickers, as if saving itself. This isn't the foe it was made for.")
            else:
                out("The sunstone glows warmly in your palm, but nothing happens here. "
                    "Its power is meant for the darkest thing in this land.")
            return
        st = self.s["monsters"][mid]
        self.s["ward_broken"] = True
        self.s["inventory"].remove("sunstone")
        dmg = 15
        st["hp"] -= dmg
        out("You thrust the sunstone toward the King. It FLARES, a dawn in a room that has not seen "
            "one in a hundred years. The shadow-ward shrieks, peels from the Hollow King in sheets "
            f"and burns. The light scorches him for {dmg} damage. The stone crumbles to warm dust in your "
            "hand, but its work is done: his ward is gone, and steel will bite.", "yellow", )
        self.check_boss_phase()
        if st["hp"] <= 0:
            return self.kill(mid)
        self.after_action()

    # ----- commands: talk -----
    def cmd_talk(self, arg):
        if self.s["in_combat"]:
            out("This is hardly the time for conversation!", "red")
            return
        npc = self.room().get("npc")
        if not npc:
            out("There's no one here to talk to.")
            return
        n = NPCS[npc]
        if arg and not self.match(arg, [(npc, n["aliases"] + [n["name"]])]):
            out(f"There's no '{arg}' here to talk to.")
            return
        self.s["turns"] += 1
        self.run_dialogue(npc, n["entry"](self))

    def run_dialogue(self, npc, node_id):
        n = NPCS[npc]
        out("\n" + paint(f"-- Talking with {n['name']} (enter a number to choose; 0 to leave) --", "dim"))
        while node_id:
            node = n["nodes"][node_id]
            seen = self.s["dialogue"].setdefault(npc, [])
            if node_id not in seen:
                seen.append(node_id)
            for f in node.get("set", []):
                if f not in self.s["flags"]:
                    self.s["flags"].append(f)
            g = node.get("give")
            if g and "gave_" + g not in self.s["flags"]:
                self.s["flags"].append("gave_" + g)
                self.s["inventory"].append(g)
                out()
                self.say(n["name"], node["text"])
                out(f"{n['name']} gives you a {ITEMS[g]['name']}.", "yellow")
            elif node["text"]:
                out()
                self.say(n["name"], node["text"])
            if "next" in node:
                node_id = node["next"]
                continue
            choices = [c for c in node["choices"]
                       if all(r in self.s["flags"] for r in c.get("req", []))
                       and not (c.get("once") and c["goto"] in self.s["dialogue"][npc])]
            if not choices:
                break
            out()
            for i, c in enumerate(choices, 1):
                out(f"  {i}. {c['label']}", "cyan")
            out("  0. Leave.", "cyan")
            node_id = None
            while True:
                try:
                    ans = self.input(paint("choose> ", "cyan")).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    ans = "0"
                if ans in ("0", "leave", "bye", "q", ""):
                    break
                if ans.isdigit() and 1 <= int(ans) <= len(choices):
                    node_id = choices[int(ans) - 1]["goto"]
                    break
                out(f"Please enter a number from 0 to {len(choices)}.")
        out(f"\nYou step away from {n['name']}.", "dim")

    # ----- commands: combat -----
    def cmd_attack(self, arg):
        mid = self.s["in_combat"]
        if not mid:
            npc = self.room().get("npc")
            if npc:
                out(f"{NPCS[npc]['name']} raises an eyebrow. \"I'd rather you didn't.\" "
                    "You decide she's right." if npc == "marta"
                    else f"{NPCS[npc]['name']} sighs. \"Save your strength for the shadows, young one.\"")
            else:
                out("There's nothing here to fight.")
            return
        m, st = MONSTERS[mid], self.s["monsters"][mid]
        w = self.s["equipped"]["weapon"]
        verb = ITEMS[w]["verb"] if w else "punch"
        dmg = self.attack_power() + self.rng.randint(0, 2)
        crit = self.rng.random() < 0.10
        if crit:
            dmg = int(dmg * 1.5) + 1
        note = ""
        if mid == "hollow_king" and not self.s["ward_broken"]:
            dmg = 1
            note = (" Your blow sinks into the shadow-ward like a hand into smoke. "
                    "Whatever hurts him, it isn't this.")
        elif mid == "bone_warden":
            dmg = max(1, dmg - 3)
            note = " (its plate absorbs 3)"
        st["hp"] -= dmg
        crit_txt = " CRITICAL HIT!" if crit and dmg > 1 else ""
        weapon_txt = f" with your {ITEMS[w]['name']}" if w else ""
        out(f"You {verb}{weapon_txt}: {dmg} damage to the {m["name"]}.{crit_txt}{note}", "yellow")
        if st["hp"] <= 0:
            return self.kill(mid)
        self.check_boss_phase()
        self.after_action()

    def cmd_defend(self, arg):
        if not self.s["in_combat"]:
            out("There's nothing to brace against.")
            return
        self.s["braced"] = True
        out("You plant your feet and raise your guard. The next hit will land at half strength.", "green")
        self.after_action()

    def cmd_flee(self, arg):
        mid = self.s["in_combat"]
        if not mid:
            out("There's nothing to flee from.")
            return
        chance = 0.35 if mid == "hollow_king" else 0.6
        if self.rng.random() < chance:
            dest = self.s["prev_location"]
            if not dest or dest == self.s["location"]:
                dest = sorted(self.room()["exits"].values())[0]
            self.s["location"], self.s["prev_location"] = dest, self.s["location"]
            self.s["in_combat"] = None
            self.s["braced"] = False
            out(f"You break away from the {MONSTERS[mid]['name']} and scramble to safety!", "green")
            out("(It will be waiting, wounds and all, if you return.)", "dim")
            self.enter_room()
        else:
            out(f"You try to run, but the {MONSTERS[mid]['name']} cuts you off!", "red")
            self.after_action()

    def check_boss_phase(self):
        st = self.s["monsters"]["hollow_king"]
        if self.s["boss_phase"] == 1 and st["hp"] <= 35 and st["hp"] > 0:
            self.s["boss_phase"] = 2
            st["turn"] = 0
            out("\nThe Hollow King staggers... then LAUGHS. The crown splits his hood in two and "
                "the dark inside him wakes properly, boiling out in rivers. 'ENOUGH PLAY.' "
                "He is faster and angrier now. PHASE TWO!", "magenta", )

    def kill(self, mid):
        m = MONSTERS[mid]
        st = self.s["monsters"][mid]
        st["alive"] = False
        st["hp"] = 0
        self.s["in_combat"] = None
        self.s["braced"] = False
        out("\n" + m["death"], "green")
        if mid == "hollow_king":
            self.over = "won"
            return
        self.s["max_hp"] += 5
        self.s["hp"] = min(self.s["max_hp"], self.s["hp"] + 10)
        out(f"You feel tougher from the battle: max health +5, recovered 10. ({self.s['hp']}/{self.s['max_hp']})",
            "green")

    def after_action(self):
        """A turn spent: if in combat, the enemy responds."""
        self.s["turns"] += 1
        mid = self.s["in_combat"]
        if not mid or self.over:
            return
        out()
        getattr(self, "act_" + mid)()
        self.s["braced"] = False
        self.s["monsters"][mid]["turn"] += 1
        if self.s["hp"] <= 0:
            self.s["hp"] = 0
            self.s["killed_by"] = mid
            self.over = "dead"
            return
        self.combat_line()

    def hurt(self, raw, text):
        dmg = max(1, raw - self.defense())
        note = ""
        if self.s["braced"]:
            dmg = max(1, dmg // 2)
            note = " Your guard halves the blow."
        self.s["hp"] -= dmg
        out(f"{text} You take {dmg} damage.{note}", "red")

    # ----- monster behaviours (each is different) -----
    def act_dire_wolf(self):
        st = self.s["monsters"]["dire_wolf"]
        atk = MONSTERS["dire_wolf"]["atk"] + (3 if st["hp"] <= 7 else 0)
        beat = st["turn"] % 3
        if st["hp"] <= 7 and beat == 0:
            out("The wolf howls, frenzied by its wounds. It fights harder now.", "red")
        if beat == 0:
            self.hurt(atk + self.rng.randint(0, 2), "The Dire Wolf lunges and sinks its fangs into you.")
        elif beat == 1:
            out("The Dire Wolf drops low, haunches coiled, eyes fixed on your throat. "
                "It is about to POUNCE!", "magenta")
        else:
            self.hurt(atk * 2 + self.rng.randint(0, 2), "The Dire Wolf POUNCES, bowling you over.")

    def act_cave_troll(self):
        st = self.s["monsters"]["cave_troll"]
        if self.rng.random() < 0.55:
            self.hurt(MONSTERS["cave_troll"]["atk"] + self.rng.randint(-1, 2),
                      "The Cave Troll swings its club in a brutal overhead arc.")
        else:
            out("The Cave Troll's club smashes the floor where you stood. Stone chips fly.", "yellow")
        if st["hp"] < MONSTERS["cave_troll"]["hp"]:
            gain = min(4, MONSTERS["cave_troll"]["hp"] - st["hp"])
            st["hp"] += gain
            out(f"The troll's grey flesh knits together, regenerating {gain} health.", "magenta")

    def act_bone_warden(self):
        st = self.s["monsters"]["bone_warden"]
        beat = st["turn"] % 3
        if beat == 2:
            self.hurt(5, "The Bone Warden's eyes blaze green and a skeletal hand drains your life.")
            cap = MONSTERS["bone_warden"]["hp"]
            heal = min(5, cap - st["hp"])
            if heal > 0:
                st["hp"] += heal
                out(f"The warden heals {heal} health from the stolen life.", "magenta")
        else:
            if beat == 1:
                out("Green fire gathers in the warden's sockets: it is about to drain you.", "magenta")
            self.hurt(MONSTERS["bone_warden"]["atk"] + self.rng.randint(0, 2),
                      "The Bone Warden brings down a rusted blade.")

    def act_hollow_king(self):
        st = self.s["monsters"]["hollow_king"]
        p2 = self.s["boss_phase"] == 2
        cycle = 3 if p2 else 4
        beat = st["turn"] % cycle
        atk = 12 if p2 else MONSTERS["hollow_king"]["atk"]
        if beat == cycle - 2:
            out("The Hollow King raises both arms. Every shadow in the hall streams toward him. "
                "A great blow is coming: BRACE!", "magenta")
        elif beat == cycle - 1:
            self.hurt(27 if p2 else 19, "The Hollow King unleashes a NOVA of living darkness!")
        else:
            self.hurt(atk + self.rng.randint(0, 2), "The Hollow King lashes out with a whip of shadow.")

    # ----- save / load -----
    def save_path(self, slot):
        name = re.sub(r"[^a-z0-9_-]", "", (slot or "").lower()) or "save"
        return self.save_dir / f"hollow_crown_{name}.json"

    def cmd_save(self, arg):
        path = self.save_path(arg)
        try:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.s, indent=2))
            tmp.replace(path)
        except OSError as e:
            out(f"Could not save: {e}", "red")
            return False
        out(f"Game saved to {path}.", "green")
        return True

    def cmd_load(self, arg):
        return self.load(arg)

    def load(self, slot):
        path = self.save_path(slot)
        try:
            data = json.loads(path.read_text())
            new = self.validate(data)
        except FileNotFoundError:
            out(f"No save found at {path}.", "red")
            return False
        except (OSError, ValueError) as e:
            out(f"Could not load {path}: {e}", "red")
            return False
        self.s = new
        self.over = None
        out(f"Game loaded from {path}.", "green")
        self.describe_room()
        if self.s["in_combat"]:
            out(f"You are still fighting the {MONSTERS[self.s['in_combat']]['name']}!", "red")
            self.combat_line()
        return True

    def validate(self, data):
        if not isinstance(data, dict) or data.get("version") != SAVE_VERSION:
            raise ValueError("unrecognised save version")
        new = self.new_state()
        for k in new:
            if k in data:
                new[k] = data[k]
        try:
            assert new["location"] in ROOMS
            assert new["prev_location"] is None or new["prev_location"] in ROOMS
            assert all(i in ITEMS for i in new["inventory"])
            assert set(new["room_items"]) == set(ROOMS)
            assert all(i in ITEMS for v in new["room_items"].values() for i in v)
            assert set(new["monsters"]) == set(MONSTERS)
            assert all(isinstance(v["hp"], int) and isinstance(v["alive"], bool)
                       and isinstance(v["turn"], int) for v in new["monsters"].values())
            assert new["in_combat"] is None or new["in_combat"] in MONSTERS
            assert all(v is None or v in new["inventory"] for v in new["equipped"].values())
            assert set(new["equipped"]) == {"weapon", "armor"}
            assert isinstance(new["hp"], int) and isinstance(new["max_hp"], int) and new["hp"] > 0
            assert isinstance(new["dialogue"], dict) and isinstance(new["flags"], list)
        except (AssertionError, KeyError, TypeError, AttributeError):
            raise ValueError("save file is corrupt or inconsistent")
        return new

    def cmd_quit(self, arg):
        try:
            ans = self.input("Quit the game? Unsaved progress is lost. (y/n) ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "y"
        if ans.startswith("y"):
            self.over = "quit"

    # ----- screens -----
    def defeat_screen(self):
        s = self.s
        m = MONSTERS[s["killed_by"]]["name"]
        out("\n" + paint("=" * 60, "red"))
        out(paint("                     YOU HAVE FALLEN", "red", "bold"))
        out(paint("=" * 60, "red"))
        out(f"\nThe {m} was too much for you. Your vision narrows, the cold takes you, and Ashford's last "
            "hope goes out like a candle.")
        if s["killed_by"] == "hollow_king" and not s["ward_broken"]:
            out("\nYour steel never truly touched the Hollow King; his ward turned every blow. The folk "
                "of Ashford knew something that could break it. Listen to them next time.", "yellow")
        elif s["killed_by"] == "hollow_king":
            out("\nYou broke his ward but could not outlast him. Brace against the gathered blows, and "
                "carry healing into the fight.", "yellow")
        else:
            out("\nTip: watch the warning signs in the combat text, 'brace' to halve a big hit, "
                "and wear the best gear you can find.", "yellow")
        dead = sum(1 for v in s["monsters"].values() if not v["alive"])
        out(f"\nTurns taken: {s['turns']}   Monsters slain: {dead}/4   Fell in: {self.room()['name']}")

    def victory_screen(self):
        s = self.s
        out("\n" + paint("*" * 60, "yellow"))
        out(paint("                     V I C T O R Y", "yellow", "bold"))
        out(paint("*" * 60, "yellow"))
        out("\nThe citadel's black glass cracks and lets in the dawn. In Ashford, shutters bang open, "
            "and for the first time in a year, a rooster crows. Marta will not have to watch the "
            "door anymore.")
        out("\nYou have broken the shadow of the Hollow King. The Crown is hollow no more.")
        out(f"\nTurns taken: {s['turns']}   Health left: {s['hp']}/{s['max_hp']}")

    # ----- loop -----
    def ask(self, prompt):
        try:
            return self.input(prompt)
        except (EOFError, KeyboardInterrupt):
            print()
            return None

    def play(self):
        """Run until over. Returns 'dead' | 'won' | 'quit'."""
        while not self.over:
            line = self.ask(paint("\n> ", "bold"))
            if line is None:
                self.over = "quit"
                break
            self.handle(line)
        if self.over == "dead":
            self.defeat_screen()
        elif self.over == "won":
            self.victory_screen()
        return self.over


def title_screen(game):
    """Returns 'new', 'loaded' or 'quit'."""
    out(paint(TITLE, "yellow", "bold") if USE_COLOR else TITLE)
    out("A text adventure of shadow and sunlight", "dim")
    while True:
        print()
        out("  [N] New game\n  [C] Continue (load saved game)\n  [H] How to play\n  [Q] Quit")
        ans = game.ask("\nChoose: ")
        if ans is None:
            return "quit"
        ans = ans.strip().lower()[:1]
        if ans == "n":
            out("\n" + INTRO, "dim")
            game.over = None
            game.enter_room()
            out("\nTip: type 'help' at any time. Talk to people. They know things.", "dim")
            return "new"
        if ans == "c":
            if game.load("save"):
                return "loaded"
        elif ans == "h":
            out(HELP_TEXT)
        elif ans == "q":
            return "quit"


def main(argv=None):
    global USE_COLOR
    ap = argparse.ArgumentParser(description="The Hollow Crown, a text adventure.")
    ap.add_argument("--seed", type=int, help="random seed (for reproducible combat)")
    ap.add_argument("--save-dir", default=".", help="directory for save files (default: current)")
    ap.add_argument("--no-color", action="store_true")
    args = ap.parse_args(argv)
    if args.no_color:
        USE_COLOR = False
    rng = random.Random(args.seed)
    restart = False
    while True:
        game = Game(rng=rng, save_dir=args.save_dir)
        if restart:
            out("\n" + INTRO, "dim")
            game.enter_room()
        elif title_screen(game) == "quit":
            out("\nFarewell, traveller.")
            return 0
        result = game.play()
        if result == "quit":
            out("\nFarewell, traveller.")
            return 0
        while True:
            ans = game.ask("\n[R]estart, [L]oad saved game, or [Q]uit? ")
            ans = (ans or "q").strip().lower()[:1]
            if ans == "l" and result == "dead":
                if game.load("save"):
                    result = game.play()
                    if result == "quit":
                        out("\nFarewell, traveller.")
                        return 0
                    continue
            elif ans == "r":
                restart = True
                break
            elif ans == "q":
                out("\nFarewell, traveller.")
                return 0


if __name__ == "__main__":
    sys.exit(main())
