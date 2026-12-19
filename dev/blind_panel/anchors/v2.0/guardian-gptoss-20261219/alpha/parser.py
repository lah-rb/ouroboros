from dataclasses import dataclass
from typing import List

@dataclass
class Command:
    type: str
    args: List[str]

def parse_input(raw: str) -> Command:
    """
    Tokenise raw player input and map it to a Command.
    Returns a Command with a type identifier and a list of arguments.
    """
    raw = raw.strip()
    if not raw:
        return Command('invalid', [])

    tokens = raw.lower().split()
    verb = tokens[0]

    # Simple one‑word commands
    if verb in ('quit', 'exit'):
        return Command('quit', [])
    if verb == 'restart':
        return Command('restart', [])
    if verb == 'help':
        return Command('help', [])
    if verb == 'status':
        return Command('status', [])
    if verb == 'look':
        return Command('look', [])
    if verb == 'flee':
        return Command('flee', [])
    if verb in ('north', 'south', 'east', 'west'):
        return Command('move', [verb])

    # Save/load commands
    if verb == 'save':
        return Command('save', [])
    if verb == 'load':
        return Command('load', [])

    # Two‑word or longer commands
    if verb == 'go' and len(tokens) >= 2:
        return Command('move', [tokens[1]])
    if verb == 'take' and len(tokens) >= 2:
        return Command('take', [' '.join(tokens[1:])])
    if verb == 'drop' and len(tokens) >= 2:
        return Command('drop', [' '.join(tokens[1:])])
    if verb == 'use' and len(tokens) >= 2:
        return Command('use', [' '.join(tokens[1:])])
    if verb == 'examine' and len(tokens) >= 2:
        return Command('examine', [' '.join(tokens[1:])])
    if verb == 'equip' and len(tokens) >= 2:
        return Command('equip', [' '.join(tokens[1:])])
    if verb == 'talk' and len(tokens) >= 3 and tokens[1] == 'to':
        return Command('talk', [' '.join(tokens[2:])])
    if verb == 'attack':
        return Command('attack', [])

    # Unknown command
    return Command('invalid', [])
