# frontier-sonnet-20260803 — the FRONTIER anchor, "The Ashen Keep"

**Why this file sits beside the tree and not in it.** Every other anchor is `<name>/alpha/` with its PROVENANCE.md
beside `alpha/`. This anchor's directory IS the artifact (`README.md`, `main.py`, `adventure/`), and
`make_judge_packet.py` copies the whole directory into a packet: a file put inside it would reach every judge. A
test also names the directory as it stands (`tests/test_blind_stage_leak_scan.py`). So the description lives here.

## What it is
- Claude Sonnet 5 in ONE shot, 2026-08-03: the mission's objective text, one pass, each file written once, nothing
  run, nothing tested, no iteration (LADDER.md, "Anchors"). Ten files (nine Python and a README), 60,305 bytes; the
  world is Python in `adventure/world.py`, no data file.
- Nine rooms, four monsters, two people, seven items, a two-phase boss whose weakness is the Sunfire Brand.
- A game judges win: its cards (LADDER.md's FRONTIER scorecard table, 2026-08-03 to 2026-12-27) record it WON at 47
  of 47 on the checklist, and the dispatcher knows of no card that failed to win it.
- The caveats of TIER_RUBRIC_v2 section 5 go on every card: judges of its own family, and no decomposed write path.

## Known defects (charged in the flights; read before using this anchor)

Compiled on 2026-12-27 from every verdict and record of the flights it has flown (the operator: "List the known
defects in the FRONTIER artifact description."). **R** = reproduced by the dispatcher on a scratch copy that day;
**C** = read in its code that day; a number is how many of the records read reported it (twenty-four flights,
about thirty; the five August-to-October records are condensed, so their counts are floors). Nothing here
has been repaired, and nothing may be: an anchor is charged as it ships.

**Crashes (tracebacks)**
- End of input at the title menu, at the quit confirmation and at the restart prompt after a death: `EOFError`.
  Three bare `input()` calls (`game.py` 86, 416, 557); the main prompt's is guarded. (22, 20 and 11; R at the
  title and the quit confirmation, C at the restart prompt.)
- Ctrl-C at the same three prompts: `KeyboardInterrupt`. (11, 7 and 3; R at the title and the quit
  confirmation.) Clean at the main prompt, in a conversation and in a fight (R).
- Loading a save that is valid JSON of the wrong kind: a list (`[]`) raises `AttributeError` (5; R); a
  wrong-typed field (`{"player": 5}`) the same (R); a save naming an unknown room raises `KeyError` (8; R); a
  save naming an unknown item raises `KeyError` (1; R).

**State and saves**
- A boss fled in his second phase, saved and loaded, keeps the phase and loses its +4 attack (12 becomes 8): the save
  holds `monster_hp` and `monster_phase`, and nothing restores the bonus. (14; C.) Three cards reported the
  phase "restored" and saw no loss; they looked at the phase alone.
- A save that is an object with the wrong keys (`{"foo": 1}`, `{"player": {}}`) is accepted: "Game loaded. Picking
  up where you left off..." and a new game's defaults. (7; R.)
- A wrong-typed value is accepted and shown: `"hp": "abc"` gives `Health: abc/30 HP`. (2; R.)
- Unreadable JSON is refused, with a message several judges found vague ("No valid save file found"). (4.)

**Text and interface**
- "A The Ashen King blocks your way!", "The The Ashen King was too much for you.": an article printed before a name
  that has one. (19; C.)
- `status` prints keys, not names: "Defeated: ravenous_cur". (18; C.)
- At his second phase the boss's "wounds knit shut" and no health returns. (16; C.) One early card credited
  a real heal; there is none.
- The hint beside a person is that person's first word: "(try: talk to old)" for Old Archivist Rell. (9; R.)
- The title promises "Two ghosts"; one of the two says he is not one. (3; the README repeats it, 8.)
- "Your bare fists connects" (1; C); "You don't see a 'old journal' here" (1; C).
- One card each, not checked: room text unchanged after its monster dies; the crypt called "below" and reached by
  going north; using the journal suggests `equip`; combat lines never show the player's health; `examine` shows no
  item numbers; exits do not say where they lead.

**Parser and input**
- Any answer to "Would you like to restart?" that does not begin with `y` ends the program without a word,
  `restart` included. (12; C.)
- Articles are not accepted: `take the old journal` is refused. (4; R.) Nor are extra spaces (`take   Old
  Journal`; 1; R), nor `pick up` ("I don't know how to 'pick'."; 1; R).
- `attack <any name>` in a fight strikes the monster present. (2; R.)
- Bare `examine` and `look at <person>` print the room. (3 and 1; R.)
- One card each, not reproduced: `talk to` alone answers "There's no 'to' here to talk to."; one August card had
  `talk to rell` refused, two later cards had it accepted.

**Balance and design**
- A Healing Draught drunk at full health is consumed: "recovering 0 HP". In a fight it also costs the turn.
  (8; R outside a fight.)
- Winning ends the program with no offer to play again. (2.)
- Re-equipping the weapon already held costs a turn in a fight. (1 card.)
- The boss with the Brand: one judge called him trivial, two lost to him with it, one won 37 of 60 scripted runs
  and another 233 of 300; without the Brand, 0 of 60 and 0 of 300. Not a defect: the figure to hold a candidate's
  boss against.
- The premise is called conventional on seven cards (a judgment, on B6).

**Documentation (README)**
- The map is mirrored east to west: it draws the Library west of the landing and the Storeroom east, the Armory
  west of the hall and the Shrine east; play has each the other way round. (21; R.)
- The map draws a link from the Armory to the Ruined Courtyard that does not exist. (15; R.)
- It calls both people ghosts. (8.)
- "`load` ... restores all of it exactly" is false by the boss's lost attack. (5.)

**Code and workability (the modification probe)**
- Exits are not validated: a misspelled room in an exit loads silently and raises `KeyError` when walked.
  (7; R.)
- The world is Python: a room is an `add(...)` call in `world.py`, a weapon a constructor in `items.py`; the probe
  touches two code files. (8; R.)
- `game.py` is 651 lines holding dispatch, combat, saving and the screens. (5.)
- No tests. (4.)
- One or two cards each: an item's `value` field means attack, armour or healing by type; `Item.boss_weakness` is
  never read and the weakness is named in `monsters.py` and `npc.py`; output is printed directly; room prose
  hard-codes directions.

## What the cards have disagreed on, and what the copy says
- End of input at the restart prompt: two August cards called it clean, ten later cards a traceback. The call is a
  bare `input()`: it raises.
- The boss's second phase across a save: lost attack (above), by the code.
- A wrong-shaped save: both reports are right, by shape. A list or a wrong-typed field raises; an object with
  unknown keys loads defaults.
- "The tree ships `.pyc` files" (one August card): the frozen tree holds none, and the packet builder has stripped
  build residue since 2026-08-22.

## Its own flights as an anchor against the other anchor
- Flight 38 (2026-12-27): over the GUARDIAN of 2026-12-19, Delivery 4–0 · Character 6–0, one judge, not close
  (`records/flight_20261227_guardian_vs_frontier.md`). Over the retired GUARDIAN on 2026-08-03: the same score.
