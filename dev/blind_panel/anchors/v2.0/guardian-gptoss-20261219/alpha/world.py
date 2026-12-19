import yaml
from dataclasses import dataclass, field
from typing import Dict, List, Optional

@dataclass
class Item:
    id: str
    name: str
    description: str
    type: str  # "weapon", "armor", "consumable", "key", "special"
    attack_bonus: int = 0
    defense_bonus: int = 0
    heal_amount: int = 0

@dataclass
class NPC:
    id: str
    name: str
    description: str
    dialogues: List[str]

@dataclass
class Monster:
    id: str
    name: str
    description: str
    max_health: int
    attack: int
    type: str  # "golem", "specter", "cultist", "boss"

@dataclass
class Room:
    id: str
    name: str
    description: str
    exits: Dict[str, str] = field(default_factory=dict)
    items: List[str] = field(default_factory=list)   # list of item ids
    npcs: List[str] = field(default_factory=list)    # list of npc ids
    monster: Optional[str] = None                    # monster id or None

# Static definitions of items, NPCs, and monsters.
ITEMS: Dict[str, Item] = {
    "sword": Item(
        id="sword",
        name="Sword of Dawn",
        description="A gleaming Sword of Dawn, its blade shines with radiant light.",
        type="weapon",
        attack_bonus=5
    ),
    "breastplate": Item(
        id="breastplate",
        name="Breastplate of Resolve",
        description="A sturdy Breastplate of Resolve, offering solid protection.",
        type="armor",
        defense_bonus=3
    ),
    "elixir": Item(
        id="elixir",
        name="Healing Elixir",
        description="A vial of Healing Elixir that restores health.",
        type="consumable",
        heal_amount=20
    ),
    "amulet": Item(
        id="amulet",
        name="Amulet of Light",
        description="An ornate Amulet of Light, its glow seems to repel darkness.",
        type="special"
    ),
    "key": Item(
        id="key",
        name="Mysterious Key",
        description="A mysterious key that feels warm to the touch.",
        type="key"
    )
}

NPCS: Dict[str, NPC] = {
    "librarian": NPC(
        id="librarian",
        name="Elderly Librarian",
        description="An elderly librarian with spectacles perched on his nose.",
        dialogues=[
            "The ancient texts speak of an Amulet that can banish darkness.",
            "Seek the Amulet of Light to face the darkness within."
        ]
    ),
    "guard": NPC(
        id="guard",
        name="Weary Guard",
        description="A weary guard, his armor dented and eyes tired.",
        dialogues=[
            "Beware the boss; it has two phases.",
            "Find the hidden key to uncover a secret that may aid you."
        ]
    )
}

MONSTERS: Dict[str, Monster] = {
    "golem": Monster(
        id="golem",
        name="Stone Golem",
        description="A massive stone golem, slow but incredibly strong.",
        max_health=20,
        attack=6,
        type="golem"
    ),
    "specter": Monster(
        id="specter",
        name="Vengeful Specter",
        description="A ghostly specter that seeks out the weak.",
        max_health=20,
        attack=5,
        type="specter"
    ),
    "cultist": Monster(
        id="cultist",
        name="Crazed Cultist",
        description="A frenzied cultist wielding a rusted dagger.",
        max_health=15,
        attack=4,
        type="cultist"
    ),
    "boss": Monster(
        id="boss",
        name="Dark Overlord",
        description="The Dark Overlord, a towering figure of shadow.",
        max_health=40,
        attack=7,
        type="boss"
    )
}

def create_world() -> Dict[str, Dict]:
    """
    Load the static world layout from world.yaml and instantiate Room objects.
    Returns a dictionary containing rooms, items, npcs, and monsters.
    """
    with open('world.yaml', 'r') as f:
        data = yaml.safe_load(f)

    rooms: Dict[str, Room] = {}
    for rd in data.get('rooms', []):
        room = Room(
            id=rd['id'],
            name=rd['name'],
            description=rd['description'],
            exits=rd.get('exits', {}),
            items=rd.get('items', []),
            npcs=rd.get('npcs', []),
            monster=rd.get('monster')
        )
        rooms[room.id] = room

    return {
        "rooms": rooms,
        "items": ITEMS,
        "npcs": NPCS,
        "monsters": MONSTERS
    }
