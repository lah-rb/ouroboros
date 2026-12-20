# The Ashen Throne

A text adventure for the terminal. Explore a ruined castle, talk to the people still left in it,
fight the things that guard its rooms, and find out how to end the Sovereign who sits on the throne.

## Running

Needs Python 3.10 or later. No third-party packages.

```
python -m adventure                  # start the game
python -m adventure --seed 42        # repeatable fights (useful for testing)
python -m adventure --save my.json   # use a different save file
```

Run it from this directory so that `python -m` can find the `adventure` package.

## Playing

Type `help` in the game for the full command list. The short version:

| What you want              | What to type                          |
| -------------------------- | ------------------------------------- |
| Move                       | `north`, `s`, `go east`, ...          |
| Look around / look closer  | `look`, `examine <thing>`             |
| Pick up / drop             | `take <item>`, `take all`, `drop <item>` |
| Gear                       | `equip <item>`, `unequip <item>`      |
| Use an item                | `use <item>`                          |
| Talk to someone            | `talk to <person>`, then a number, or `bye` |
| Fight (after walking in)   | `attack`, `use <item>`, `flee`        |
| Check yourself             | `status`, `inventory`                 |
| Save / load                | `save [file]`, `load [file]`          |

Fights are turn-based. Each action that uses a turn lets the monster act afterwards. Monsters
each fight in their own way, so watch what they do before you commit.

## Saving

`save` writes the whole game state (location, health, gear, inventory, dropped items, which
doors are open, which monsters are dead, and what people have told you) to JSON. `load` reads it
back. The title screen's "Continue" option loads the default save file.

## Tests

```
python -m unittest
```

The suite includes a scripted walkthrough that plays the demo to its ending, so it also checks
that the demo can be won.

## Layout

```
adventure/
  __main__.py   command-line entry point
  game.py       title screen, command handlers, conversations, saving, main loop
  battle.py     turn-based combat engine (effects, fleeing, victory and defeat)
  monsters.py   the four monsters and their individual fighting behaviour
  world.py      the demo world: rooms, items, people, and the starting state
  model.py      data types and the saveable game state
  parser.py     command parsing and name matching
  text.py       wrapping, health bars and boxed banners
tests/
  test_adventure.py
```
