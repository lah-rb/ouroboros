import json
from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class GameState:
    player: Dict[str, Any]
    location: str
    rooms_visited: List[str]
    monsters_defeated: List[str]
    npc_dialogue: Dict[str, int]
    world: Dict[str, Any]

def save_game(state: GameState, path: str) -> None:
    """Serialise the GameState to JSON and write it to the given file path."""
    # Construct a dictionary that matches the GameState data contract
    data = {
        "player": state.player,
        "location": state.location,
        "rooms_visited": state.rooms_visited,
        "monsters_defeated": state.monsters_defeated,
        "npc_dialogue": state.npc_dialogue,
        "world": state.world,
    }

    # Write the JSON representation to the specified file
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def load_game(path: str) -> GameState:
    """
    Load a JSON file and reconstruct the GameState.
    """
    with open(path, "r") as f:
        data = json.load(f)
    return GameState(
        player=data["player"],
        location=data["location"],
        rooms_visited=data["rooms_visited"],
        monsters_defeated=data["monsters_defeated"],
        npc_dialogue=data["npc_dialogue"],
        world=data["world"]
    )
