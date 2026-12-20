# Hollowmere: The Hollow King

*A tale of fog, iron, and the light that waits.*

For a hundred years the fog has not lifted from Hollowmere. Lord Varric bargained to rule
forever, and the bargain was kept. You've come to end it.

Hollowmere is a complete text adventure for the terminal. Explore ten locations, gather
weapons and armour, talk to the last two people left in the valley, fight three guardians
that each fight differently, and face a two-phase final boss who can't be beaten with
steel alone.

## Running it

Requires Python 3.10 or newer. There are no third-party dependencies.

```
python3 play.py
```

or, equivalently, `python3 -m hollowmere`.

| Option          | Effect                                                     |
|-----------------|------------------------------------------------------------|
| `--no-color`    | Plain output (colour is also off if `NO_COLOR` is set)     |
| `--save-dir D`  | Where save files go (default `./saves`, or `$HOLLOWMERE_SAVE_DIR`) |
| `--seed N`      | Fix the random seed for a reproducible run                 |

## How to play

Type short commands at the prompt. The parser accepts shortcuts, synonyms and
natural phrasing, so `n`, `go north` and `walk north` all work, and so do
`pick up the rusty sword` and `get sword`.

| Category  | Commands |
|-----------|----------|
| Moving    | `north` `south` `east` `west` (or `n` `s` `e` `w`), `go back`, `map` |
| Looking   | `look`, `examine <thing>` (`x`): items, people, and scenery. Some scenery hides things. |
| Items     | `take <item>` / `take all`, `drop`, `use`, `equip`, `unequip`, `inventory` (`i`) |
| People    | `talk to <name>`, then choose numbered replies (`0` leaves) |
| Fighting  | `attack` (`a`), `defend` (`d`), `use <item>`, `flee` |
| Resting   | `rest` at a safe place (the inn or the chapel) to recover fully |
| Game      | `status` (`st`), `save [name]`, `load [name]`, `again` (`g`), `help`, `quit` |

**Combat** is turn-based: you act, then your enemy acts. Weapons raise your attack,
armour reduces the damage you take, and drinking a potion mid-fight costs your turn.
`defend` absorbs most of an incoming blow. Some enemies wind up a big attack a turn
in advance, and bracing against it leaves them open to a double-damage counter.
`flee` takes you back the way you came, if you can get away.

**Saving.** `save` writes a JSON file to the save directory, and `save castle` uses a
named slot. `load` restores the most recent save, or a named one. You can't save in
the middle of a fight. The title screen's *Continue* option lists every save.

**Tip:** listen to the people you meet. They know what the King fears.

<details>
<summary><b>Spoilers: full walkthrough</b></summary>

1. `e` to the inn. `take all`, `equip shortsword`. Talk to Wren and ask about the King
   (he flinched from lightning) and about dangers (the troll telegraphs its big swing,
   so DEFEND). Ask if she's alright for a free potion.
2. `w`, `s` to the smithy: `take jerkin`, `equip jerkin`. `n`, `w` to the well:
   `take berries`, `examine well` for a hidden potion.
3. `e`, `n` into the woods: kill Gloomfang. It frenzies at half health, so finish it fast.
4. `n` to the chapel. Talk to Aldric: the King → how to fight a shadow → the Sunstone →
   "anything else?" (wait for the armour to break before using it). `rest`.
5. `e` to the crypt: the Bone Warden alternates striking and shielding. Attack when
   its shield is down and heal when it's up. Take and equip the longsword, then
   `examine sarcophagus` and `take sunstone`.
6. `w`, talk to Aldric again ("I found the Sunstone") for +5 max health. `rest`.
7. `s`, `w` to the mine: the Mire Troll regenerates. When it raises its club, `defend`,
   then punish the opening. Take the key and `equip chainmail`.
8. `e`, `n`, `rest`, `n`, `n`. Phase 1: defend when the King raises his greatsword.
   Phase 2: `use sunstone` the moment the shadow appears, then finish it.

</details>

## For developers

```
hollowmere/
  data.py      all content: rooms, items, monsters, NPC dialogue trees
  state.py     GameState (everything that changes) and JSON save slots
  parser.py    text -> Command(verb, noun, target)
  combat.py    turn loop plus one Behaviour class per monster
  dialogue.py  branching conversation runner
  game.py      screens, command dispatch, every player command
  ui.py        wrapping, colour, health bars
tests/
  bot.py       a scripted player that can complete the game
  test_*.py    parser, commands, combat, dialogue, save/load, and screen tests
```

Run the tests with:

```
python3 -m unittest discover -s tests -t .
```

The suite includes full playthroughs by the scripted player across many random seeds.
They check that a player who follows the NPCs' advice wins, that the boss can't be
beaten without the Sunstone, and that ignoring the combat tactics is measurably worse.

Content lives entirely in `data.py`. Conditions such as `defeated:warden`,
`has:sunstone` and `seen:aldric:king` let room descriptions and dialogue options react
to the state of the world without any code changes.
