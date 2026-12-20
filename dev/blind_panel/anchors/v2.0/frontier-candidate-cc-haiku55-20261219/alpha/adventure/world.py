"""The demo world: rooms, items, people and monsters, and how they connect."""

from __future__ import annotations

from dataclasses import dataclass

from .model import NPC, DialogueChoice as Choice, DialogueNode as Node, GameState, Item, PlayerState, Room
from .monsters import AshenSovereign, BogHag, GutterSkulk, Monster, OgreWarden

START_HP = 40

INTRO = (
    "The last bell of Castle Vael stopped ringing a hundred years ago. You come to in the "
    "ash-choked courtyard of the Ashen Throne, your head ringing and your pack light. Somewhere "
    "above, the Sovereign who once ruled this castle still sits on its throne, wrapped in a Veil of "
    "grey shadow. Nobody who has gone to the throne room has come back.\n\n"
    "Type 'help' at any time to see what you can do."
)


@dataclass
class World:
    start_room: str
    rooms: dict[str, Room]
    items: dict[str, Item]
    npcs: dict[str, NPC]
    monsters: dict[str, Monster]


def _items() -> list[Item]:
    return [
        Item("rusty_dagger", "Rusty Dagger", "A pitted blade, its edge gone to rust. It still bites.",
             "weapon", ("dagger", "blade", "rusty"), attack=2),
        Item("leather_jerkin", "Leather Jerkin", "Boiled leather, scuffed but sound.",
             "armour", ("jerkin", "leather"), defense=1),
        Item("iron_sword", "Iron Sword", "A stout, well-balanced sword with a leather-wrapped grip.",
             "weapon", ("sword", "iron", "blade"), attack=5),
        Item("chain_vest", "Chain Vest", "A shirt of interlinked iron rings. Heavy, but it turns a blow.",
             "armour", ("vest", "chain", "mail", "chainmail", "armour", "armor"), defense=3),
        Item("healing_tonic", "Healing Tonic", "A cloudy red draught with a sweet, bitter smell.",
             "heal", ("tonic", "potion", "draught", "healing"), heal=15),
        Item("bread", "Honeyed Bread", "A heel of dark bread glazed with honey.",
             "heal", ("honey", "honeyed", "loaf", "heel"), heal=8),
        Item("brass_key", "Brass Key", "A heavy brass key with a serrated bit.",
             "key", ("key", "brass")),
        Item("sunstone", "Sunstone", "A palm-sized stone holding a steady, warm light. "
             "The ash seems to shrink from it.", "special", ("stone", "sun", "sunstone")),
    ]


def _monsters() -> list[Monster]:
    return [
        GutterSkulk(
            id="gutter_skulk", name="Gutter Skulk", max_hp=10, attack=3, defense=0,
            description="A lean, grey thing with too many joints and eyes like wet pebbles. "
                        "Hard to hit, and harder to hold.",
            intro="A Gutter Skulk hisses up out of the storm drain, all teeth and wet eyes.",
            victory="The Skulk shrieks once and goes limp in the drain-mud.",
            keywords=("skulk", "gutter", "drain", "creature"),
        ),
        OgreWarden(
            id="ogre_warden", name="Ogre Warden", max_hp=34, attack=7, defense=2,
            description="Taller than a doorframe, with a bronze-banded cudgel and a brass key on a cord "
                        "around its neck.",
            intro="An Ogre Warden fills the barracks doorway, a bronze-banded cudgel in one fist. "
                  "It has been waiting for someone to come through the door.",
            victory="The Ogre Warden topples, and the floor shakes beneath it. The brass key skids "
                    "across the flags.",
            loot=("brass_key",),
            keywords=("ogre", "warden", "brute", "guard"),
        ),
        BogHag(
            id="bog_hag", name="Bog Hag", max_hp=26, attack=5, defense=1,
            description="Stooped and grey-skinned, with a mouth full of pegs and a pot that bubbles "
                        "with something foul.",
            intro="A Bog Hag turns from her bubbling cauldron, grinning with teeth like a row of pegs. "
                  "\"Ooh, a fresh one,\" she croons.",
            victory="The Bog Hag slumps over her cauldron with a wet sigh, and the bubbling stops. "
                    "A stoppered vial rolls out from under her apron.",
            loot=("healing_tonic",),
            keywords=("hag", "bog", "witch", "crone"),
        ),
        AshenSovereign(
            id="ashen_sovereign", name="Ashen Sovereign", max_hp=54, attack=6, defense=2,
            description="A tall figure in a crown of cinders. A grey Veil of shadow hangs from its "
                        "shoulders like smoke.",
            intro="On the Ashen Throne sits the Sovereign, a crown of cinders on its brow. It rises "
                  "slowly, and a grey Veil unspools from its shoulders.",
            victory="The Ashen Sovereign cries out and crumbles into grey dust. The Veil drifts away on "
                    "the wind, and for the first time in a century the sky above the castle is clear.",
            keywords=("sovereign", "king", "boss", "aldric", "veil"),
        ),
    ]


def _npcs() -> list[NPC]:
    anselm = NPC(
        id="anselm",
        name="Brother Anselm",
        description="A thin old man in a singed habit, surrounded by scorched books. He looks at you "
                    "as if weighing whether you will last the night.",
        keywords=("anselm", "brother", "hermit", "monk", "lamplighter"),
        first_node="hello",
        return_node="return",
        nodes={
            "hello": Node(
                "Ah, a living face in this ash-choked place. I am Anselm. Few come here now. "
                "What would you know?",
                (
                    Choice("Who is the Ashen Sovereign?", "lore"),
                    Choice("What can stop it?", "weakness"),
                    Choice("Nothing, thank you. Goodbye.", None),
                ),
            ),
            "return": Node(
                "Back again? Ask what you need.",
                (
                    Choice("What can stop the Sovereign?", "weakness"),
                    Choice("Goodbye.", None),
                ),
            ),
            "lore": Node(
                "It was King Aldric. He bargained with the ash for a life without end, and the ash took "
                "him at his word. Now he sits on the throne wrapped in a Veil that no smith's steel can "
                "cut.",
                (
                    Choice("What can stop him, then?", "weakness"),
                    Choice("Goodbye.", None),
                ),
            ),
            "weakness": Node(
                "Steel will only bounce off the Veil. But light that is not born of fire can burn it away. "
                "There was a Sunstone, a stone that holds the dawn, and the Sovereign fears it above all "
                "else. It was sealed in the reliquary behind the chapel, and the door is bound in brass.",
                (
                    Choice("Where is this reliquary?", "reliquary"),
                    Choice("How do I get through a brass door?", "key"),
                    Choice("Thank you. Goodbye.", None),
                ),
                sets=("knows_weakness",),
            ),
            "reliquary": Node(
                "Through the Great Hall, then east to the chapel. The reliquary lies beyond its north door.",
                (Choice("Thank you, Brother.", None),),
            ),
            "key": Node(
                "Brass locks answer only to brass keys. The brute who guards the barracks wears one on a "
                "cord around its neck. Beat it, and take the key.",
                (Choice("Thank you, Brother.", None),),
            ),
        },
    )

    dorrin = NPC(
        id="dorrin",
        name="Dorrin the Smith",
        description="A broad, soot-black man with a bandaged arm, sitting on an upturned anvil. He "
                    "keeps glancing at the empty weapon racks.",
        keywords=("dorrin", "smith", "blacksmith"),
        first_node="hello",
        return_node="return",
        nodes={
            "hello": Node(
                "You're on your feet. Good. I was the smith here, once. The Sovereign's men took my "
                "apprentices, and the Veil took the rest. What do you need?",
                (
                    Choice("How do I hurt the Sovereign?", "hurt"),
                    Choice("Have you anything for the road?", "gift", hidden_if="gave_tonic"),
                    Choice("Goodbye.", None),
                ),
            ),
            "menu": Node(
                "Anything else?",
                (
                    Choice("How do I hurt the Sovereign?", "hurt"),
                    Choice("Have you anything for the road?", "gift", hidden_if="gave_tonic"),
                    Choice("Goodbye.", None),
                ),
            ),
            "return": Node(
                "Back again. Did the Brother have anything useful to say?",
                (
                    Choice("Brother Anselm told me about the Sunstone.", "sunstone_ack",
                           requires="knows_weakness"),
                    Choice("How do I hurt the Sovereign?", "hurt"),
                    Choice("Goodbye.", None),
                ),
            ),
            "hurt": Node(
                "Steel's no good. I put three blades into that Veil and watched them ring off like bells. "
                "You'll need something that isn't steel, a light I'd guess. Brother Anselm in the library "
                "has read the old texts. Go and ask him.",
                (
                    Choice("Anything else?", "menu"),
                    Choice("Thank you. Goodbye.", None),
                ),
                sets=("heard_smith_hint",),
            ),
            "gift": Node(
                "Take this. I was saving it for the end, but I don't think I'll see the end now. Mind the "
                "hag in the kitchen. She throws hexes like other folk throw dice.",
                (Choice("Thank you.", "menu"),),
                sets=("gave_tonic",),
                gives="healing_tonic",
            ),
            "sunstone_ack": Node(
                "Then you know more than I did. Light cuts the Veil. Go and burn it out of the Sovereign.",
                (Choice("I will. Goodbye.", None),),
            ),
        },
    )
    return [anselm, dorrin]


def _rooms() -> list[Room]:
    return [
        Room(
            "courtyard", "Cracked Courtyard",
            "Flagstones split by roots, and ash drifts over a dry fountain. The great doors of the keep "
            "stand open to the north. To the east the armoury's shutters hang broken, and a gate to the "
            "west leads to the withered gardens.",
            {"north": "great_hall", "east": "armory", "west": "gardens"},
        ),
        Room(
            "gardens", "Withered Gardens",
            "Dead hedges rattle in a hot wind. Something wet slithers in the storm drain at the centre of "
            "the path.",
            {"east": "courtyard"},
            items=("rusty_dagger", "leather_jerkin"),
            monsters=("gutter_skulk",),
        ),
        Room(
            "armory", "Armoury",
            "Racks of weapons stand empty, and the armour stands are knocked over. A wounded man sits "
            "beside a cold anvil. A door in the south wall leads to the barracks.",
            {"west": "courtyard", "south": "barracks"},
            items=("chain_vest",),
            npcs=("dorrin",),
        ),
        Room(
            "barracks", "Barracks",
            "Bunks lie overturned and a fine coat of ash covers everything. A doorway to the north "
            "leads back to the armoury.",
            {"north": "armory"},
            items=("iron_sword",),
            monsters=("ogre_warden",),
        ),
        Room(
            "great_hall", "Great Hall",
            "Columns of black stone run the length of the hall. A long table is set for a feast that "
            "ended a century ago. Doorways lead west to a kitchen, east to a chapel, and north to a "
            "library. The courtyard lies to the south.",
            {"south": "courtyard", "west": "kitchen", "east": "chapel", "north": "library"},
        ),
        Room(
            "kitchen", "Scullery",
            "Cauldrons hang over cold hearths, and dried herbs crackle in bunches from the beams. "
            "A bog hag stirs a pot in the middle of the room.",
            {"east": "great_hall"},
            items=("bread",),
            monsters=("bog_hag",),
        ),
        Room(
            "chapel", "Chapel",
            "Pews lie cracked and a stained window of a sun shows only black glass. A north door is "
            "bound with iron and fitted with a brass lock.",
            {"west": "great_hall", "north": "reliquary"},
            locks={"north": "brass_key"},
        ),
        Room(
            "reliquary", "Reliquary",
            "A small vault with a plinth at its centre. The air is cold here, and very still.",
            {"south": "chapel"},
            items=("sunstone",),
        ),
        Room(
            "library", "Ruined Library",
            "Shelves of scorched books lean against each other. Brother Anselm sits among them, reading "
            "by the light of a single lamp. A stair to the north climbs toward a throne room.",
            {"south": "great_hall", "north": "throne_room"},
            npcs=("anselm",),
        ),
        Room(
            "throne_room", "Ashen Throne",
            "Ash lies in drifts across a hall of black marble. At the far end, a throne waits, and "
            "something upon it has begun to stir.",
            {"south": "library"},
            monsters=("ashen_sovereign",),
        ),
    ]


def build_world() -> World:
    return World(
        start_room="courtyard",
        rooms={room.id: room for room in _rooms()},
        items={item.id: item for item in _items()},
        npcs={npc.id: npc for npc in _npcs()},
        monsters={monster.id: monster for monster in _monsters()},
    )


def new_game_state(world: World) -> GameState:
    player = PlayerState(hp=START_HP, max_hp=START_HP, base_attack=4, base_defense=1)
    room_items = {room.id: list(room.items) for room in world.rooms.values()}
    return GameState.new(world.start_room, room_items, player)
