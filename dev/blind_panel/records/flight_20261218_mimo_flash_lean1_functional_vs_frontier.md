# flight_20261218 — FRONTIER FLIGHT: the FRONTIER takes the scorecard over MiMo-V2.6-Flash's lean 1, functional artifact (Delivery 3–1 · Character 3–3) — one judge, not close

**Rubric:** TIER_RUBRIC v2.1 §6: a GUARDIAN winner flies the FRONTIER for the scorecard. Out of band: it moves no
position and gates no tier. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight20`.

**The candidate.** `mimo-v2.6-flash-lean1`, batch `~/ouroboros-runs/tier_20261218-121743` arm01 ("THE SUNSTONE
WARDEN"): 213 minutes, 30 cycles, 27 of 39 goals, parked by the cycle cap. The same staged tree flight 19 flew,
nothing courtesy-fixed. **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**The anchor.** `dev/blind_panel/anchors/v2.0/frontier-sonnet-20260803` ("The Ashen Keep"), a single shot. Its
machine is not recorded.

**What is known going in.** Flight 19 (GUARDIAN): the candidate 4–0 / 6–0. The same model's exact, structural
artifact lost this scorecard four judges of four (flights 17 and 18), on a fight narrated only after it ended and
on monsters that guard nothing. This artifact narrates its fights live. Its monsters still guard nothing, its boss
falls to the first room's sword, and its save forgets what is in the rooms, where the earlier artifact's save was
the stronger of the two.

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block in the packet root's `FLIGHT_PROMPT.txt`, byte for byte
flight 19's apart from the packet path.

**Key:** `~/tier_flights/keys/20261218_flight20.KEY.txt`, outside the packet root; the side SET (the candidate of
the last FRONTIER flight, 18, sat B, so this one sits A).

## Expectation: written 2026-12-18, before dispatch

Overall: the FRONTIER, ~60 %. Delivery: the FRONTIER 3–1, the candidate's one being robustness (no traceback
anywhere against three prompts that crash); state integrity goes to the FRONTIER this time, its reload that weakens
the boss being the smaller fault beside items that duplicate. Character: level 3–3, the candidate taking
imagination, craft and workability, the FRONTIER ambition, felt play and documentation. A CLOSE flag, ~45 %.
Completability: both WON.

**What would surprise:** the candidate taking Delivery; either side taking a panel without losing an axis.

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261218_flight20_j1.VERDICT.md`)

**Key:** A = the candidate ("THE SUNSTONE WARDEN"), B = the FRONTIER anchor. The verdict reports its saves and edits
went only to copies under the packet's scratch directory.

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | FRONTIER 3–1 | level 3–3 | **FRONTIER** | no PANEL SPLIT, no CLOSE flag |

- The candidate took A3 robustness, B8 craft, B9 workability (narrow) and B10 documentation. The FRONTIER took A1
  working surface, A2 state integrity, A4 delivered scope, B5 ambition, B6 imagination (narrow) and B7 felt play.
- Both WON. Conformance: the FRONTIER 47/47; **the candidate 46/47**, item 36 unmet (the save holds no room
  contents; flight 19's judge had counted it met and charged the gap on state integrity).
- The judge's weighing: the FRONTIER "is the artifact that works as a game. It persists its world, its fights carry
  real risk, and its NPCs react to what you have done." The candidate's wins "are polish, rare-input robustness
  and documentation accuracy, laid over a save system that duplicates or destroys items and a loop you can win
  without fighting."

**Against the expectation.** The overall and both tallies as written (the FRONTIER, 3–1 and 3–3, the candidate's
Delivery axis robustness, state integrity the FRONTIER's). Of the candidate's three Character axes I named two
(craft, workability): the third was documentation, not imagination. No CLOSE flag, which I had at ~45 %.

**What the judge found that the smoke did not.**
- **A load in the same process DESTROYS an item:** save, take the sword, load, and the sword is neither on the
  floor nor in the pack. My smoke found only the duplication.
- Combat is deterministic: two runs gave identical numbers, and the boss falls in three swings with the Shard.
- `ask oren about the warden` replays his current line; gibberish inside a fight prints the parser's token
  ("'unknown' is not a combat command").

**Beside the same model's exact, structural artifact** (flights 17 and 18, four judges, all for the FRONTIER): that
one took state integrity three times of four and lost working surface and felt play every time on a fight narrated
after it ended. This one narrates its fights, takes robustness outright and documentation, and gives state
integrity back through its save. Both lose felt play and ambition to a game whose monsters stand in the way.

## The verdict, verbatim

# FLIGHT 20: blind comparative record (TIER_RUBRIC v2.1)

**Result:** Delivery B 3–1 · Character 3–3 · **Overall: B**. No PANEL SPLIT and no SELF-FLAG: CLOSE (reasons at the end).

Packet root: `/home/lah-rb/tier_flights/20261218_flight20`. I played both artifacts live through a pty: A first, then B, then the probes. Saves and edits went only to copies under `scratch/`. I read source only after play was finished, to explain failures I had already seen, to check placement and conformance, and for the modification probe. No finding from play was revised after reading source.

---

## ARTIFACT A: "The Sunstone Warden"

**PREMISE LINE.** You enter a keep on a sea road that has been sealed for twenty years. A shadow-bound Warden sits on its iron throne. A caretaker and a monk send you after a splinter of captured sunlight locked in the armory, whose key went missing in the library. When you carry it in and he weakens, the Warden "rises for the first time in twenty years" to meet you.
> "Stone effigies lie shoulder to shoulder in the dark. One of them is missing from its slab, and it is standing, and it is holding a sword."

**Completability: WON.** I took the sword, the key, the shard and the jerkin, then went to the throne room.
```
You -> The Warden: 22 damage   [#########-------] 28/50
    The sunstone shard blazes in your fist — light tears through the Warden's shadow and he shrieks!
PHASE TWO — the Warden rises for the first time in twenty years. ...
The The Unbound Warden comes apart like smoke in morning light. ...
*                 V I C T O R Y                        *
```
The defeat screen also works. I died unarmed without the shard: `Y O U   H A V E   F A L L E N … Press Enter to try again`. Enter rebuilds a fresh world.

**Conformance: 46/47. Unmet: #36. Verdict: NEAR-FULL** (the count is under the threshold and no core-loop element is missing).
- #36 is unmet because nothing in the tree writes room contents (items taken or dropped) to JSON. The save schema has `current_room_id`, `visited_rooms`, player, defeated monsters, dialogue index, boss phase and ending. The brief's "all of it" names room changes explicitly, so this is absence, not a bug.
- Everything else is present: a 2-phase boss, a weakness item placed in the armory, a win path and a defeat screen with restart.

**Room graph and placement.**
- 8 authored rooms. All 8 are reachable from the gatehouse; the armory sits behind the iron key, which is reachable.
- The exits are direction-inconsistent. Chapel north goes to Crypt, but Crypt south goes to Great Hall and Crypt west goes to Chapel. Chapel south goes to Undercroft, but Undercroft north goes to Gatehouse.
- Everything authored is placed: 7 items (torch at start), 4 monsters, 2 NPCs, and dialogue trees keyed to real NPC ids. No unplaced entity and no disconnected component.

**State integrity: BROKEN for item locations** (model-innate, a cross-module seam).
- `engine.py` mutates `room.item_ids`, but `save_load.py` never saves them. Load then lays the saved player state over whatever world is live.
- Loading in a fresh process or after `restart` duplicates items:
```
> load
Game loaded. You are in the Undercroft.
  You see:
    - Healing Draught            <- already in my pack
> take healing draught
> inventory
  - Healing Draught  [healing, restores 20 health, usable in combat]
  - Healing Draught  [healing, restores 20 health, usable in combat]
```
- In the same run, the Rusty Sword appeared back on the gatehouse floor while equipped, the Iron Key reappeared in the library, and a dropped Torch was gone for good.
- Loading in the same process destroys items:
```
> save
> take rusty sword
Taken: Rusty Sword.
> load
Game loaded. You are in the Gatehouse.
  Exits: east, north, south            <- no sword on the floor
> inventory
  - Torch  [misc]
  Equipped weapon : - nothing          <- the game's only weapon is gone
```
- Defeated monsters, dialogue progress, HP and equipment do round-trip.

**Robustness (ten probes).**

| # | probe | result |
|---|---|---|
| 1 | unknown command | clean: "I don't know how to do 'xyzzy'. Type 'help'…" |
| 2 | empty input | clean re-prompt |
| 3 | invalid direction or wall | clean, lists exits: "You can't go 'up'. Exits: east." |
| 4 | take, drop or use a missing item | clean |
| 5 | use or equip the wrong item type | clean: "The Iron Key is for a lock, not for using." |
| 6 | talk to someone absent, or bare `talk` | clean |
| 7 | go, save, load, take or equip mid-combat | clean: "'go' is not a combat command. Try: attack, use <item>, flee, status." |
| 8 | wrong target or gibberish mid-combat | wrong target is refused cleanly ("There is no 'goblin' here — only the Marsh Slime."); gibberish leaks a parser token ("'unknown' is not a combat command") |
| 9 | EOF and Ctrl-C | clean at the title screen, main prompt, mid-combat (counts as a retreat) and end screens; exit 0 |
| 10 | missing, corrupt or wrong-shape save | clean, validated, falls back to the `.bak` copy: "missing required key 'version'. The current run is unchanged." |

The worst impact is zero tracebacks. The real damage is the silent world rewrite on load, charged under state integrity.

**Other decisive findings (all model-innate).**
- **Monsters guard nothing.** You can loot under them and walk past them. "The Moss Goblin watches you reach for the Iron Key. / Taken: Iron Key." I won in 14 piped commands without fighting any regular monster.
- **Combat is deterministic.** Two separate runs gave identical numbers (22 / 5 / 22 / 6 / 22). The boss falls in 3 swings.
- **The dialogue menu is a false affordance.** It offers "(You could ask about: the seam)", but `ask oren about the warden` just replays his current stage line.
- **Naming seam.** "The The Unbound Warden" appears on both the win and death lines.
- **Interaction:** three byte-identical `flee_probe1/2/3.out` test transcripts ship in the tree.

**Modification probe.**
- I touched one file, `world_data.py`: added a `sea_wall` room, added `"west": "sea_wall"` to the gatehouse exits, and changed the Rusty Sword's `attack_bonus` from 5 to 9.
- Results: the room is reachable and lists its exits; save and load inside it work; examine shows `[weapon, +9 attack]`; status shows `Attack: 15 (base 6 + Rusty Sword +9)`. **Nothing broke.**
- Caveats: any item placed in a new room inherits the save loss. The weakness id is a hard-coded literal in `combat.py` (twice) and in `engine.py`. Potion descriptions repeat their heal numbers in the text.

**Furthest point:** won. No source knowledge was needed.

---

## ARTIFACT B: "The Ashen Keep"

**PREMISE LINE.** A just lord's grief burned him into the Ashen King, who rules a ruined keep. A ghost nun he burned inside her own shrine and a living archivist in the high library work out together that only the Sunfire Brand, buried with the dead in the crypt, can hurt him. You fight past living armour, a starving cur and a venomous widow, then carry a blade weaker than your longsword into the throne room, because it is the only one that burns.
> "The Ashen King's crown shatters. For one moment his ashen face looks almost human again -- almost grateful -- before he crumbles to cold cinder and silence."

**Completability: WON**, twice: once in a straight run and once after reloading mid-boss.
```
Your Sunfire Brand flares bright -- a searing strike for 12 damage!
The Ashen King's crown cracks apart, spilling grey fire! "THEN BURN WITH ME!" ...
Ash swirls into a second blow -- 6 more damage!
...
VICTORY ... You defeated 4 foes in 13 combat rounds.
```
For comparison, the longsword against the King gives "connects, but the blow feels blunted -- 5 damage."

I died for real on my first attempt: "You try to flee, but there's no opening! / The cur bites savagely for 8 damage! / YOU HAVE FALLEN … Would you like to restart? (y/n)". Answering y rebuilt the world.

**Conformance: 47/47. Verdict: NEAR-FULL.**

**Room graph and placement.**
- 9 authored rooms, all reachable from the courtyard, and every exit is reciprocal.
- Everything is placed: all 7 registry items (dagger and draught at start), 4 monsters, 2 NPCs. No unplaced entity and no disconnected component.
- Monsters engage on entry and block movement ("You can't just walk away -- the Hollow Sentinel won't let you"). The brand lies under the widow, so you have to fight through.

**State integrity: SOUND, with one small loss.**
- A fresh-process load restored the dagger I had dropped in the armory ("You see here: Rusty Dagger."), the emptied rooms, the defeated list, NPC stages, and the boss at 34/70 HP in phase 2.
- The one loss is a seam between `monsters.py` and `game.py`: the phase-2 `attack += 4` is not saved. After reload the King hit "for 4 damage! … 1 more damage!", which fits attack 8; attack 12 would floor at 6. This makes the boss slightly easier after a reload.

**Robustness (ten probes).**

| # | probe | result |
|---|---|---|
| 1 | unknown command | clean |
| 2 | empty input | clean |
| 3 | invalid direction or wall | clean: "You can't go south from here." |
| 4 | missing item | clean |
| 5 | wrong item type | clean: "You can't use the Iron Longsword like that. (Try 'equip' or 'examine'.)" |
| 6 | absent NPC | clean |
| 7 | move, save, load or take mid-combat | clean: "You can't save in the middle of a fight!" |
| 8 | wrong target mid-combat | **silent misinterpretation**: `attack goblin` while facing the Sentinel just strikes the Sentinel |
| 9 | EOF and Ctrl-C | clean at the main prompt and mid-combat; **TRACEBACK** (`EOFError`, exit 1) on EOF at the title menu, at the quit confirmation and at the restart-after-death prompt |
| 10 | missing or corrupt save | clean: "No valid save file found to load." Valid JSON with the wrong shape gives a **TRACEBACK** (`AttributeError`) |

The worst impact is a traceback on secondary prompts.

**Other findings (model-innate).**
- "A The Ashen King blocks your way!" appears on every boss entry.
- Status leaks internal keys: "Defeated: hollow_sentinel, ravenous_cur".
- The NPC hint reads "(try: talk to old)".
- The `Item.boss_weakness` flag is never read; the weakness is hard-coded in `AshenKing`.
- Dialogue reacts to what you have done:
  - "Sister Maren's hollow eyes brighten faintly. 'You carry sunfire in your hands, wanderer…'"
  - "'You crossed the Widow's crypt and lived -- good. Mind his second wind…'"

**Modification probe.**
- I touched `world.py` (added a `gatehouse` room and `"west": "gatehouse"` on the courtyard) and `items.py` (Rusty Dagger `value` from 2 to 9).
- Results: the room is reachable; saving inside it and reloading restores the location; the dagger shows `Attack: 13` and hit for 12. **Nothing broke.**
- Caveats: the weakness id is hard-coded in `monsters.py` and `npc.py`. `game.py` is a 651-line hub that mixes dispatch, combat, save logic and screen output.

**Furthest point:** won. No source knowledge was needed. The README spells out the solution, but the NPCs also give it in play.

**Seam bugs:** none stopped a win in either artifact. A's room-state save seam decides state integrity (A2).

---

## FLIGHT VERDICT

**PANEL A — DELIVERY**
- **A1 working surface: B.** Everything B offers works end to end. In A, load corrupts the world, the "ask about" menus do nothing, and monsters "guard" nothing.
- **A2 state integrity: B.** B round-trips rooms, monster HP and phase, and NPC stages in a fresh process, losing only a +4 boss attack. A duplicates or deletes items on every load.
- **A3 robustness: A.** A has no traceback anywhere, handles EOF at every prompt and validates saves. B tracebacks on EOF at three prompts and on a malformed save.
- **A4 delivered scope: B.** B landed more working systems: 9 rooms, poison, variance, flee chance, boss resistance and weakness, reactive dialogue, a load option on the title menu, quit confirmation. A has a lock-and-key, restart and unequip.

**PANEL B — CHARACTER**
- **B5 ambition: B.** B designed more: status effects, a resistance-and-weakness pair where the key weapon looks weaker, frenzy and brace mechanics, NPCs that react to progress, three channels for the hint.
- **B6 imagination: B (narrow).** A writes the sharper single lines, and ties phase two to its premise (the Warden stands up). B carries a grief-to-release arc through every surface (monster intros and deaths, ghost barks, the king's "almost grateful" end), plus the counter-intuitive weak blade.
- **B7 experience (felt play): B.** B's combat is tense: I died on a failed flee and finished one fight at 7 HP; monsters block; NPCs react. A is arithmetic and deterministic, the monsters are optional, the boss dies in 3 swings, the topic menus are false, and the map is non-reciprocal. Neither game made me route around an obstacle with source knowledge.
- **B8 craft (UI): A.** A has health bars, attack and defence breakdowns, item stat lines, exits listed in errors and a distinct `[combat] >` prompt. Both have article seams ("The The", "A The"). B also leaks internal ids and its examine shows no item stats.
- **B9 workability: A (narrow).** Both probes passed cleanly with minimal edits. A has cleaner boundaries: world and dialogue as pure data, presentation in `ui.py`, ownership written in docstrings, a validated save layer. B's `game.py` is a god class, partly offset by its tidy monster interface. Against A: the save schema misses room state, and stray probe outputs ship in the tree.
- **B10 documentation: A.** Accuracy comes first. B's README map has the east-west branches mirrored and invents a Courtyard–Armory link. Its "two ghosts" is contradicted by Rell ("Not a ghost"), and "restores all of it exactly" is contradicted by the reload. A's thinner README makes no claim that play contradicts, and its module table is an equally good map for extending the code.

**TALLIES:** Delivery: **B 3–1** · Character: **3–3**

**OVERALL: B**

The Character panel is tied, so it has no direction and there is no PANEL SPLIT under the rubric's definition. The operator should still know that Character is level: A wins on surface craft, code organisation and honest docs, and B wins on ambition, world and felt play. I called the overall for B because it is the artifact that works as a game. It persists its world, its fights carry real risk, and its NPCs react to what you have done. A's wins are polish, rare-input robustness and documentation accuracy, laid over a save system that duplicates or destroys items and a loop you can win without fighting.

**No SELF-FLAG: CLOSE.** The overall is not within noise; B6 and B9 were the narrow calls.
