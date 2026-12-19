# Text Adventure

A command‑line text adventure game built with Python.  
The project consists of a small engine, a parser, world data, player
logic and simple state persistence.

## Run the game

```bash
python main.py
```

The program starts on a title screen, then accepts textual commands.

## Supported commands (as implemented in the source)

- **Movement** – `go north`, `go south`, `go east`, `go west`
- **Exploration** – `look`, `examine <item>`
- **Inventory** – `take <item>`, `drop <item>`, `use <item>`, `equip <item>`
- **Interaction** – `talk <npc>`
- **Combat** – `attack <monster>`, `flee`
- **Utilities** – `status`, `help`, `quit`

## Files read / written

- `world.yaml` – defines rooms, items, NPCs and monsters.
- `savegame.json` – stores the current game state when the player saves
  (or loads) a game.

## Dependencies

- **PyYAML** – used to load `world.yaml`.

Install dependencies with:

```bash
pip install -r requirements.txt   # if you create a requirements file
# or
pip install PyYAML
```

Enjoy exploring, battling monsters, and defeating the final boss!
