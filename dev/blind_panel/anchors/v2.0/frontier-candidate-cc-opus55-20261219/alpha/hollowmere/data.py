"""Static content for Hollowmere: rooms, items, monsters and NPCs.

Nothing in this module is mutated at runtime. Everything that can change
during play (items moving, doors unlocking, monsters dying, conversations
progressing) lives in ``GameState``.

Conditions used throughout ("when", "requires", "excludes") are checked
against the game's flag set, which contains:
    defeated:<monster>     a monster has been killed
    has:<item>             the item is carried or equipped
    unlocked:<room>:<dir>  a locked exit has been opened
    revealed:<room>:<feat> a hidden feature has been searched
    seen:<npc>:<node>      a dialogue node has been heard
    met:<npc>              the player has spoken to an NPC
plus any plain story flags set by dialogue (e.g. "hint:light").
"""

GAME_TITLE = "Hollowmere"
START_ROOM = "crossroads"
PLAYER_MAX_HP = 30
PLAYER_BASE_ATTACK = 2

DIRECTIONS = ("north", "south", "east", "west")
OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}


# --------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------

ITEMS = {
    "shortsword": {
        "name": "Rusty Shortsword",
        "aliases": ["sword", "shortsword", "short sword", "rusty sword", "rusty shortsword", "blade"],
        "kind": "weapon",
        "attack": 3,
        "verb": "slash at",
        "desc": "A soldier's shortsword, pitted with rust but still keen along one edge. "
                "Better than your fists.",
    },
    "longsword": {
        "name": "Knight's Longsword",
        "aliases": ["sword", "longsword", "long sword", "knights sword", "knights longsword",
                    "oswins sword", "blade"],
        "kind": "weapon",
        "attack": 6,
        "verb": "cleave into",
        "desc": "Sir Oswin's blade. A century in a tomb has not dulled it, and the steel "
                "hums faintly when you grip it.",
    },
    "jerkin": {
        "name": "Leather Jerkin",
        "aliases": ["jerkin", "leather", "leather jerkin", "leather armour", "leather armor",
                    "armour", "armor"],
        "kind": "armour",
        "defence": 2,
        "desc": "A smith's thick leather jerkin, scorched in places. It'll turn a claw or two.",
    },
    "chainmail": {
        "name": "Dwarven Chainmail",
        "aliases": ["chainmail", "chain mail", "mail", "dwarven mail", "dwarven chainmail",
                    "armour", "armor"],
        "kind": "armour",
        "defence": 4,
        "desc": "Fine interlocking rings, impossibly light. Some long-dead miner's treasure, "
                "dragged into the troll's nest.",
    },
    "draught": {
        "name": "Healing Draught",
        "aliases": ["draught", "potion", "healing potion", "healing draught", "bottle",
                    "flask", "heal"],
        "kind": "healing",
        "heal": 15,
        "use_text": "You pull the stopper with your teeth and drink. It tastes of honey and "
                    "iron, and warmth spreads out from your chest.",
        "desc": "A stoppered bottle of thick red liquid that smells of honey and iron.",
    },
    "moonberries": {
        "name": "Moonberries",
        "aliases": ["moonberries", "berries", "moonberry", "berry"],
        "kind": "healing",
        "heal": 8,
        "use_text": "You eat the moonberries. They're sweet and cold, like biting into snow, "
                    "and your aches fade a little.",
        "desc": "A handful of pale berries that glow faintly in the dark.",
    },
    "sunstone": {
        "name": "Sunstone Shard",
        "aliases": ["sunstone", "sunstone shard", "shard", "stone", "sun stone", "crystal"],
        "kind": "relic",
        "desc": "A shard of amber crystal, warm as a hearthstone. Deep inside it something "
                "like a sunrise is slowly turning, and its light seems to strain toward "
                "the shadows around you.",
    },
    "iron_key": {
        "name": "Iron Key",
        "aliases": ["key", "iron key", "crown key"],
        "kind": "key",
        "unlocks": ("gatehouse", "north"),
        "desc": "A heavy iron key on a broken chain, still slick with troll-grease. "
                "The bow is wrought in the shape of a crown.",
    },
}


# --------------------------------------------------------------------------
# Rooms
# --------------------------------------------------------------------------
# "pos" is the (column, row) cell used to draw the map.

ROOMS = {
    "crossroads": {
        "name": "Hollowmere Crossroads",
        "short": "Crossroads",
        "pos": (1, 4),
        "desc": "Four roads meet beneath a leaning signpost whose arms are carved with names "
                "nobody uses any more. Fog lies thick over the drowned fields, and to the "
                "north the black spires of Castle Varric pierce the cloud like broken teeth. "
                "Lantern light glows weakly from an inn to the east.",
        "exits": {"north": "woods", "east": "inn", "south": "smithy", "west": "well"},
        "items": [],
        "features": {
            "signpost": {
                "aliases": ["signpost", "sign", "post"],
                "desc": "NORTH: Whispering Woods, Chapel of the Dawn, Castle Varric.  "
                        "EAST: The Drowned Lantern.  SOUTH: Smithy.  WEST: Old Well.\n"
                        "Beneath it, someone has scratched two words with a knife: TURN BACK.",
            },
            "castle": {
                "aliases": ["castle", "spires", "castle varric", "fog"],
                "desc": "Castle Varric squats on its crag above the fog. No banner flies, no "
                        "window is lit. It looks less like a fortress than a tomb that "
                        "someone forgot to close.",
            },
        },
    },
    "inn": {
        "name": "The Drowned Lantern",
        "short": "Inn",
        "pos": (2, 4),
        "desc": "Overturned chairs, a cold hearth, and a long oak bar scarred with knife "
                "marks. A single lantern still burns above the door, its flame steady "
                "despite the draught. Someone has been living here: a bedroll is tucked "
                "behind the bar, and the shelves have been picked clean.",
        "exits": {"west": "crossroads"},
        "rest": "You curl up by the cold hearth. Wren throws a moth-eaten blanket over you "
                "without a word, and keeps watch from the bar with her knife across her knees. "
                "You sleep without dreaming.",
        "items": ["shortsword", "draught"],
        "features": {
            "bar": {
                "aliases": ["bar", "counter", "shelves"],
                "desc": "Generations of drinkers have carved their initials into the bar. "
                        "The newest carving is fresh and clumsy: WREN WAS HERE (STILL IS).",
            },
            "hearth": {
                "aliases": ["hearth", "fireplace", "fire"],
                "desc": "Cold ashes. Two iron hooks above the mantel mark where a sword used to hang.",
            },
            "lantern": {
                "aliases": ["lantern", "lamp", "flame", "light"],
                "desc": "The flame burns pale gold and perfectly still. Odd: the fog creeping "
                        "under the door seems to stop short of its light, as if it were afraid.",
            },
            "bedroll": {
                "aliases": ["bedroll", "bed", "blanket"],
                "desc": "A threadbare bedroll, a stub of candle and a wooden doll with one arm.",
            },
        },
    },
    "smithy": {
        "name": "Abandoned Smithy",
        "short": "Smithy",
        "pos": (1, 5),
        "desc": "The forge has been cold for months. Tools hang in neat rows above a great "
                "iron anvil, as though the smith meant to come back.",
        "exits": {"north": "crossroads"},
        "items": ["jerkin"],
        "features": {
            "anvil": {
                "aliases": ["anvil"],
                "desc": "A half-finished horseshoe still sits on the anvil, the hammer laid neatly beside it.",
            },
            "forge": {
                "aliases": ["forge", "coals", "bellows"],
                "desc": "Cold coals and a split leather bellows. Nobody has worked metal here in a long time.",
            },
            "tools": {
                "aliases": ["tools", "tongs", "hammer", "hammers"],
                "desc": "Tongs, hammers and punches, each in its place. You can't bring "
                        "yourself to disturb them.",
            },
        },
    },
    "well": {
        "name": "The Old Well",
        "short": "Old Well",
        "pos": (0, 4),
        "desc": "A mossy stone well stands in a ring of dead willows. A rope still hangs down "
                "into the dark, swaying slightly though there is no wind. A moonberry bush "
                "grows stubbornly against the wall.",
        "exits": {"east": "crossroads"},
        "items": ["moonberries"],
        "features": {
            "well": {
                "aliases": ["well", "rope", "bucket"],
                "desc": "The rope is taut, as if something is tied to the end of it.",
                "reveals": ["draught"],
                "reveal_text": "You haul up the rope hand over hand. Tied to the end, wrapped "
                               "in oilcloth, is a Healing Draught: somebody's secret stash.",
                "after_text": "Just a well, and a rope with nothing on the end of it now.",
            },
            "willows": {
                "aliases": ["willows", "trees", "willow", "bush", "moonberry bush"],
                "desc": "The willows are long dead, but the moonberry bush thrives, its "
                        "fruit glowing faintly in the gloom.",
            },
        },
    },
    "woods": {
        "name": "Whispering Woods",
        "short": "Woods",
        "pos": (1, 3),
        "desc": "Black pines crowd the path, their needles hissing in a wind you cannot feel. "
                "Claw marks score the bark at shoulder height. The path forks here: north "
                "toward a hilltop chapel, west to the mouth of an old mine.",
        "variants": [
            {"when": "defeated:gloomfang",
             "text": "Gloomfang's great grey body lies in the bracken, and the pines have fallen quiet."},
        ],
        "exits": {"south": "crossroads", "north": "chapel", "west": "mine"},
        "items": [],
        "monster": "gloomfang",
        "features": {
            "pines": {
                "aliases": ["pines", "trees", "tree", "needles"],
                "desc": "If you listen closely, the whispering almost sounds like words. You decide not to listen closely.",
            },
            "marks": {
                "aliases": ["marks", "claw marks", "claws", "bark"],
                "desc": "Four deep gouges, higher than your head. Whatever made them is big.",
            },
        },
    },
    "mine": {
        "name": "Flooded Mine",
        "short": "Mine",
        "pos": (0, 3),
        "desc": "Black water laps at the timbers of a collapsed mineshaft. The air stinks of "
                "rot and wet stone. Bones, some of them human, are piled in a heap that "
                "looks disturbingly like a nest.",
        "variants": [
            {"when": "defeated:troll",
             "text": "The water where the troll sank is still and dark."},
        ],
        "exits": {"east": "woods"},
        "items": ["chainmail"],
        "monster": "troll",
        "features": {
            "nest": {
                "aliases": ["nest", "bones", "heap", "pile"],
                "desc": "Gnawed bones, broken lanterns, a miner's helmet. The troll has been "
                        "collecting anything that glints.",
            },
            "water": {
                "aliases": ["water", "shaft", "mineshaft", "timbers"],
                "desc": "The water is black and still. You have no wish to find out how deep it goes.",
            },
        },
    },
    "chapel": {
        "name": "Chapel of the Dawn",
        "short": "Chapel",
        "pos": (1, 2),
        "desc": "A small stone chapel on a windswept hill. The roof has fallen in, but a "
                "sunburst window above the altar is miraculously whole and casts pale gold "
                "light even through the fog. A heavy door to the east leads down into the "
                "crypt; to the north, a road climbs toward the castle gate.",
        "exits": {"south": "woods", "east": "crypt", "north": "gatehouse"},
        "rest": "You sit beneath the sunburst window while Brother Aldric cleans and binds "
                "your wounds, murmuring prayers under his breath. The pale gold light is "
                "warm on your face, and the fog keeps its distance.",
        "items": ["draught"],
        "features": {
            "altar": {
                "aliases": ["altar"],
                "desc": "A plain stone altar, worn smooth by centuries of hands. Someone still "
                        "lays fresh candles here every day.",
            },
            "window": {
                "aliases": ["window", "sunburst", "glass", "sunburst window"],
                "desc": "Saint Ilsa holds a rising sun above her head, and beneath her feet a "
                        "dark, crowned figure cowers from its light.",
            },
        },
    },
    "crypt": {
        "name": "Crypt of Saint Ilsa",
        "short": "Crypt",
        "pos": (2, 2),
        "desc": "Stone steps descend into a cold vault lined with the niches of the dead. "
                "At its heart rests a marble sarcophagus carved with the likeness of a woman "
                "holding a rising sun.",
        "variants": [
            {"when": "defeated:warden",
             "text": "The Bone Warden's remains lie scattered across the flagstones, finally at rest."},
        ],
        "exits": {"west": "chapel"},
        "items": [],
        "monster": "warden",
        "features": {
            "sarcophagus": {
                "aliases": ["sarcophagus", "tomb", "coffin", "lid", "saint", "ilsa"],
                "desc": "The marble lid is heavy, but it isn't sealed.",
                "requires": "defeated:warden",
                "blocked_text": "The Bone Warden stands between you and the Saint's tomb.",
                "reveals": ["sunstone"],
                "reveal_text": "You set your shoulder to the marble lid and push. It grinds "
                               "aside. Within, cradled in the folded hands of Saint Ilsa, is "
                               "a shard of amber crystal glowing with soft, warm light: "
                               "the Sunstone Shard.",
                "after_text": "Saint Ilsa sleeps peacefully. Her hands are empty now.",
            },
            "niches": {
                "aliases": ["niches", "dead", "skulls", "vault"],
                "desc": "Row upon row of skulls, each with a name carved beneath. The monks of "
                        "the Dawn, keeping their Saint company.",
            },
        },
    },
    "gatehouse": {
        "name": "Gatehouse of Castle Varric",
        "short": "Gatehouse",
        "pos": (1, 1),
        "desc": "The road ends at a barbican of black stone. Carved into the arch are the "
                "words VARRIC REIGNS ETERNAL; someone has gouged at them with a knife.",
        "variants": [
            {"unless": "unlocked:gatehouse:north",
             "text": "A rusted portcullis bars the way north, fastened with a great iron "
                     "lock shaped like a crown."},
            {"when": "unlocked:gatehouse:north",
             "text": "The portcullis stands raised. Beyond it, a dark hall waits."},
        ],
        "exits": {"south": "chapel", "north": "throne"},
        "locked": {"north": {"key": "iron_key",
                             "text": "The portcullis is down and the great crown-shaped lock "
                                     "is fastened. You'll need a key."}},
        "items": [],
        "features": {
            "portcullis": {
                "aliases": ["portcullis", "gate", "lock", "bars"],
                "desc": "Iron bars as thick as your wrist. The lock is cast in the shape of a crown.",
            },
            "inscription": {
                "aliases": ["inscription", "arch", "words", "carving"],
                "desc": "VARRIC REIGNS ETERNAL. Beneath it, in a child's scratchy hand: NOT FOR LONG.",
            },
        },
    },
    "throne": {
        "name": "Throne Hall",
        "short": "Throne",
        "pos": (1, 0),
        "desc": "A vast hall whose pillars are draped in rotted black banners. Cold light "
                "from nowhere falls upon a throne of iron at the far end.",
        "exits": {"south": "gatehouse"},
        "items": [],
        "monster": "king",
        "features": {
            "throne": {
                "aliases": ["throne", "iron throne"],
                "desc": "Iron, cold, and far too large for any living man.",
            },
            "banners": {
                "aliases": ["banners", "banner", "pillars"],
                "desc": "Each banner once bore a golden crown. The gold has been picked away.",
            },
        },
    },
}


# --------------------------------------------------------------------------
# Monsters
# --------------------------------------------------------------------------
# "ai" selects a behaviour class in combat.py. "the" controls whether the
# name takes a definite article ("the Bone Warden" vs "Gloomfang").

MONSTERS = {
    "gloomfang": {
        "name": "Gloomfang",
        "the": False,
        "aliases": ["gloomfang", "wolf", "dire wolf", "beast"],
        "ai": "wolf",
        "hp": 16,
        "attack": 5,
        "flee_chance": 0.55,
        "drops": [],
        "desc": "A wolf the size of a pony, grey fur matted with old blood. Its yellow eyes "
                "hold an unnatural, hungry intelligence.",
        "present": "Gloomfang circles you, hackles raised.",
        "intro": "A low growl rolls out of the undergrowth. The bracken parts, and GLOOMFANG "
                 "steps onto the path: a wolf the size of a pony, eyes burning yellow. "
                 "It does not hesitate. It comes for you.",
        "return": "Gloomfang is waiting, its wounds still raw. Its lips peel back from its teeth.",
        "death": "Gloomfang gives a last, shuddering howl and collapses into the bracken. "
                 "All around you, the whispering pines fall silent.",
    },
    "warden": {
        "name": "Bone Warden",
        "the": True,
        "aliases": ["warden", "bone warden", "skeleton", "knight", "oswin", "sir oswin"],
        "ai": "warden",
        "hp": 22,
        "attack": 7,
        "flee_chance": 0.75,
        "drops": ["longsword"],
        "desc": "A skeleton in the corroded plate of a holy knight, a tower shield on one arm "
                "and a longsword in the other. Blue witch-light burns in its eye sockets. It "
                "moves with the drilled precision of a soldier who never stopped standing guard.",
        "present": "The Bone Warden stands before the sarcophagus, shield raised.",
        "intro": "As you reach the bottom step, blue fire kindles in the dark. Bones scrape on "
                 "stone, and a skeletal knight rises beside the sarcophagus, tower shield up. "
                 "Its jaw creaks open: \"NONE... SHALL... DISTURB... HER.\"",
        "return": "The Bone Warden steps back into your path. \"NONE... SHALL... PASS.\"",
        "death": "The witch-light in the Warden's eyes gutters out. \"At... last...\" it "
                 "whispers, and its bones come apart, clattering across the flagstones. "
                 "Its longsword rings as it hits the floor.",
    },
    "troll": {
        "name": "Mire Troll",
        "the": True,
        "aliases": ["troll", "mire troll", "monster"],
        "ai": "troll",
        "hp": 28,
        "attack": 8,
        "flee_chance": 0.7,
        "drops": ["iron_key"],
        "desc": "Nine feet of grey-green muscle and wet stink, dragging a club made from a "
                "mine-cart axle. An iron key on a chain swings from its neck. Its wounds "
                "close almost as fast as they open.",
        "present": "The Mire Troll looms over you, dripping.",
        "intro": "The water at your feet ripples. Something enormous rises out of the flooded "
                 "shaft, streaming mud: a MIRE TROLL, dragging a club made from a mine-cart "
                 "axle. An iron key glints on a chain around its neck. It sniffs the air, "
                 "grins, and bellows.",
        "return": "The Mire Troll heaves itself out of the water again. Every wound you gave "
                  "it has closed.",
        "death": "The troll sways, gurgles, and topples backwards into the flooded shaft with "
                 "a tremendous splash. When the water settles, the iron key on its broken "
                 "chain lies in the mud at the edge.",
    },
    "king": {
        "name": "Hollow King",
        "the": True,
        "aliases": ["king", "hollow king", "varric", "lord varric", "shade", "shadow"],
        "ai": "king",
        "boss": True,
        "hp": 70,
        "attack": 10,
        "flee_chance": 0.4,
        "drops": [],
        "desc": "A towering figure in black plate, a greatsword resting across his knees. "
                "Through the slit of his crowned helm there is no face, only a slow, "
                "drifting smoke.",
        "desc_phase2": "A towering shadow wearing a crown of cold fire. Your eyes slide off "
                       "it, as if it were not entirely there.",
        "present": "The Hollow King looms before his throne.",
        "intro": "The doors boom shut behind you. On the iron throne, the armoured figure "
                 "lifts its head. Smoke curls from the slit of its crowned helm, and a voice "
                 "like a tolling bell fills the hall:\n\n"
                 "\"ANOTHER ONE. THEY ALWAYS COME, AND THEY ALWAYS KNEEL. YOU WILL KNEEL.\"\n\n"
                 "The HOLLOW KING rises, and draws his greatsword.",
        "return": "The Hollow King has not moved from the centre of the hall. \"YOU RETURN. "
                  "GOOD. I WAS NOT FINISHED.\"",
        "death": "",
    },
}


# --------------------------------------------------------------------------
# NPCs and dialogue
# --------------------------------------------------------------------------
# "entry" picks the opening node: the first entry whose conditions pass.
# Options may "requires" (all), "requires_any", "excludes" flags, and "sets"
# flags. Nodes may run an "action" when first reached.

NPCS = {
    "wren": {
        "name": "Wren",
        "room": "inn",
        "aliases": ["wren", "girl", "scavenger", "child"],
        "colour": "yellow",
        "present": "Wren is perched on the bar, swinging her boots and watching you.",
        "desc": "A wiry girl of about twelve in a coat three sizes too big, with a kitchen "
                "knife tucked into her belt and the sharp, wary eyes of someone who has "
                "survived alone for a long time.",
        "farewell": "Wren gives you a two-fingered salute. \"Don't die. It's boring round here.\"",
        "entry": [
            {"node": "intro", "excludes": ["met:wren"]},
            {"node": "key_got", "requires": ["has:iron_key"], "excludes": ["seen:wren:key_got"]},
            {"node": "hub"},
        ],
        "nodes": {
            "intro": {
                "text": "A wiry girl vaults over the bar, a kitchen knife held out in front of "
                        "her. \"Stop right there! ...Huh. You've got colour in your cheeks. "
                        "You're not one of *his*.\" She lowers the knife, slightly. \"Name's "
                        "Wren. I scavenge. Who are you meant to be?\"",
                "sets": ["met:wren"],
                "options": [
                    {"text": "Just a traveller. I heard Hollowmere needs help.", "goto": "intro_kind"},
                    {"text": "Someone who's come to kill the Hollow King.", "goto": "intro_bold"},
                ],
            },
            "intro_kind": {
                "text": "\"Help.\" She snorts. \"Bit late. Everyone who could leave left, and "
                        "everyone who couldn't went hollow.\" She looks you over. \"Still. "
                        "Nice to talk to someone with a pulse. Ask what you like. And if you "
                        "get chewed up out there, come back and REST. I'll keep watch.\"",
                "options": [{"text": "Go on.", "goto": "hub"}],
            },
            "intro_bold": {
                "text": "Wren stares at you. Then she laughs: a real laugh, rusty from lack of "
                        "use. \"You? With what, your *fists*? There's a sword over the hearth, "
                        "if you're serious. Take it. Nobody else is using it. And when you "
                        "come back half-dead, you can REST here. I'll keep watch.\"",
                "options": [{"text": "I'm serious.", "goto": "hub"}],
            },
            "hub": {
                "text": "Wren hops back up onto the bar. \"Well? What d'you want to know?\"",
                "options": [
                    {"text": "What happened to this village?", "goto": "history"},
                    {"text": "How do I get into the castle?", "goto": "castle"},
                    {"text": "Have you ever seen the Hollow King?", "goto": "king_sighting"},
                    {"text": "What's dangerous out there?", "goto": "dangers"},
                    {"text": "You've been alone a long time. Are you alright?", "goto": "kind",
                     "excludes": ["seen:wren:kind"]},
                    {"text": "I'd better go.", "goto": None},
                ],
            },
            "history": {
                "text": "\"Lord Varric wanted to rule forever. Made some deal with whatever "
                        "lives under the lake. Then the fog came, and the folk who didn't run "
                        "just... went hollow. Walked up the hill to the castle like they'd "
                        "forgotten something. I hid in the cellar for a week. When I came up, "
                        "everyone was gone and the banners were black.\"",
                "options": [{"text": "I'm sorry.", "goto": "hub"}],
            },
            "castle": {
                "text": "\"Gate's barred with a big iron lock. The key? The troll that moved "
                        "into the old mine wears it on a chain round its neck. I've seen it "
                        "glint in the dark. West through the woods, past the wolf.\"",
                "options": [{"text": "Got it.", "goto": "hub"}],
            },
            "king_sighting": {
                "text": "\"Once. Up on the battlements, in a storm. Huge. Black armour. But it "
                        "moved wrong, like there was nothing inside but smoke. Then the "
                        "lightning cracked and, I swear on my mum, he *flinched*. Threw an arm "
                        "over his helmet like the flash had burned him.\"",
                "options": [
                    {"text": "Light hurts him?", "goto": "light"},
                    {"text": "Something else...", "goto": "hub"},
                ],
            },
            "light": {
                "text": "\"I didn't say that. I said he flinched.\" She chews her lip. "
                        "\"Brother Aldric up at the chapel would know. He was a priest of the "
                        "Sun before everything went grey. North through the woods, if the "
                        "wolf doesn't eat you first.\"",
                "sets": ["hint:light"],
                "options": [{"text": "Thanks, Wren.", "goto": "hub"}],
            },
            "dangers": {
                "text": "She counts on her fingers. \"The wolf in the woods: Gloomfang. Gets "
                        "wilder the more it bleeds, so finish it fast. The troll in the mine "
                        "heals faster than you can cut it, and when it rears back for a big "
                        "swing, *brace yourself*: get your guard up and DEFEND. And there's "
                        "something down in the crypt by the chapel, but I've never been brave "
                        "enough to look.\"",
                "options": [{"text": "Good to know.", "goto": "hub"}],
            },
            "kind": {
                "text": "Wren blinks, like nobody has asked her that in a long time. \"I'm "
                        "fine. I'm *fine*.\" A pause. Then she digs in her coat and presses a "
                        "stoppered bottle into your hand. \"Here. Healing draught. Nicked it "
                        "from the apothecary. You'll need it more than me, the way you're "
                        "headed.\"",
                "action": "give:draught",
                "options": [{"text": "Thank you, Wren.", "goto": "hub"}],
            },
            "key_got": {
                "text": "Wren's jaw drops as she sees the iron key. \"You killed the TROLL? "
                        "You're mad. You're absolutely, wonderfully mad.\" She grins. \"Go on, "
                        "then. Go and make him kneel for once.\"",
                "options": [{"text": "That's the plan.", "goto": "hub"}],
            },
        },
    },
    "aldric": {
        "name": "Brother Aldric",
        "room": "chapel",
        "aliases": ["aldric", "brother aldric", "brother", "monk", "priest", "old man"],
        "colour": "cyan",
        "present": "Brother Aldric kneels before the altar, murmuring a prayer.",
        "desc": "An old man in a sun-bleached robe, thin as a reed, with kind eyes and "
                "candle-wax on his fingers. A tarnished sunburst hangs around his neck.",
        "farewell": "Aldric inclines his head. \"The Sun sees you, child. Even here.\"",
        "entry": [
            {"node": "intro", "excludes": ["met:aldric"]},
            {"node": "warden_freed", "requires": ["defeated:warden"],
             "excludes": ["seen:aldric:warden_freed"]},
            {"node": "hub"},
        ],
        "nodes": {
            "intro": {
                "text": "The old man finishes his prayer before he turns. \"Peace, traveller. "
                        "It has been long since a living soul climbed this hill. I am Brother "
                        "Aldric, last keeper of the Dawn.\" He studies your face. \"You have "
                        "come for the King. I can see it. Sit, then, and ask.\"",
                "sets": ["met:aldric"],
                "options": [{"text": "I have questions.", "goto": "hub"}],
            },
            "hub": {
                "text": "Aldric folds his hands. \"Ask, child. I have little left but answers. "
                        "And if you are hurt, REST here a while; the Dawn still shelters this "
                        "place.\"",
                "options": [
                    {"text": "Tell me about the Hollow King.", "goto": "king"},
                    {"text": "Wren says the King flinched from lightning.", "goto": "wren_hint",
                     "requires": ["hint:light"]},
                    {"text": "How do I fight a shadow?", "goto": "shadow",
                     "requires_any": ["seen:aldric:king", "seen:aldric:wren_hint"]},
                    {"text": "Where is the Sunstone now?", "goto": "where",
                     "requires": ["seen:aldric:shadow"]},
                    {"text": "What guards the crypt?", "goto": "crypt"},
                    {"text": "Is there anything else I should know?", "goto": "timing",
                     "requires": ["seen:aldric:where"]},
                    {"text": "I found the Sunstone.", "goto": "blessing",
                     "requires": ["has:sunstone"], "excludes": ["seen:aldric:blessing"]},
                    {"text": "Farewell, Brother.", "goto": None},
                ],
            },
            "king": {
                "text": "\"Lord Varric feared death above all things. He bargained with the "
                        "thing beneath the lake for a reign without end, and he got one. His "
                        "flesh is long gone. What sits the throne now is a shade, wearing his "
                        "armour like a shell. Strike the armour and you strike only iron. "
                        "Break it, and you will face the shadow beneath.\"",
                "options": [
                    {"text": "How do I fight a shadow?", "goto": "shadow"},
                    {"text": "Let me ask something else.", "goto": "hub"},
                ],
            },
            "wren_hint": {
                "text": "\"Wren? The little scavenger is alive?\" The old man's face softens. "
                        "\"Bless her. Yes, she saw truly. Lightning is a cousin of the dawn. "
                        "The shade inside that armour cannot abide true light.\"",
                "options": [
                    {"text": "How do I fight a shadow?", "goto": "shadow"},
                    {"text": "Let me ask something else.", "goto": "hub"},
                ],
            },
            "shadow": {
                "text": "\"Steel cannot cut what has no substance. Your blade will pass through "
                        "him like smoke, and he will drink your warmth until you fall. But "
                        "light, true light, the light of dawn, pins a shadow to the world "
                        "and makes it flesh again. The Sunstone of Saint Ilsa holds such a "
                        "dawn inside it.\"",
                "options": [
                    {"text": "Where is the Sunstone?", "goto": "where"},
                    {"text": "Let me ask something else.", "goto": "hub"},
                ],
            },
            "where": {
                "text": "\"Buried with the Saint, in the crypt through the east door. But her "
                        "knight, Sir Oswin, keeps his vigil still, though his flesh is dust, "
                        "and he will not know you from a graverobber. If you can lay him to "
                        "rest, search the Saint's sarcophagus.\"",
                "sets": ["hint:sunstone"],
                "options": [{"text": "I understand.", "goto": "hub"}],
            },
            "crypt": {
                "text": "\"The Bone Warden. Sir Oswin, once. He fights as he was drilled in "
                        "life: strike, then shield; strike, then shield. Do not waste your "
                        "blows against that raised shield. Use those moments to tend your "
                        "wounds instead.\"",
                "options": [{"text": "Strike, then shield. I'll remember.", "goto": "hub"}],
            },
            "timing": {
                "text": "\"One thing more, and mark it well. The stone's light will only "
                        "glance off iron. Hold it back while he wears his armour. When the "
                        "armour breaks and his shadow shows itself, *then* raise the dawn: "
                        "USE the stone against him.\"",
                "sets": ["hint:timing"],
                "options": [{"text": "Wait for the shadow. Then the light.", "goto": "hub"}],
            },
            "warden_freed": {
                "text": "Aldric is on his feet before you reach the altar. \"I felt it. Sir "
                        "Oswin is at rest at last. You have done a kindness, though you may "
                        "not know it.\"",
                "options": [{"text": "He fought well.", "goto": "hub"}],
            },
            "blessing": {
                "text": "Aldric takes the shard in both trembling hands and holds it up to the "
                        "sunburst window. \"Ilsa's dawn, still burning, after all these "
                        "years.\" He returns it, then presses his thumb to your brow. Warmth "
                        "floods through you, chasing out every ache. \"Go with the Sun's "
                        "blessing, child. You will need it.\"",
                "action": "bless",
                "options": [{"text": "Thank you, Brother.", "goto": "hub"}],
            },
        },
    },
}
