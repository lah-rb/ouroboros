# flight_20261218 — PLACEMENT FLIGHT: Inkling 2 Small at routing lean 1, its arm stopped at cycle 18 of 30, vs the GUARDIAN — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight14`.
The operator (2026-12-18), on flight 13's result: "That is probably too many misses to justify running its size and
speed, so we can judge it against the guardian then delete the weights in favor of testing something else."

**The candidate.** `inkling-2-small-lean1` (Inkling 2 Small, 594B, NVMe-streamed, routing lean 1, 17 expert slots at a
114,688 context), contemplator league, `game_challenge_tier`, the agent at `0fbeb5dd`, batch
`~/ouroboros-runs/tier_20261217-131221` arm01 ("THE HOLLOW KING"), stopped by the operator at cycle 18 of 30 after
799 minutes of its own time: the same staged tree flight 13 flew (`staged_pause_20261218/arm01`), nothing
courtesy-fixed. With the model dropped, the pause is the arm's end. **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce
RTX 3090 (24 GiB), the weights on the three-drive stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803`. Its machine is not recorded.

**Order.** §6 flies the GUARDIAN first and the FRONTIER after a win; here the FRONTIER flew first on the operator's
instruction (flight 13: lost, Delivery 1–3, Character 2–4). This flight is the one that places the tier.

**What the smoke and flight 13 found.** The artifact runs and cannot be won: since a cycle-3 repair of a failed type
check no monster loses health; the build turn's own line wins the game
(`smoke_20261218_inkling2_small_pause.md`). The GUARDIAN cannot be won either (no win state in its tree; flights of
2026-12-03 and 2026-12-15).

**How the prompt was sent.** As flight 13: `FLIGHT_PROMPT.md`'s block filled in by script into the packet root's
`FLIGHT_PROMPT.txt`, byte for byte flight 13's apart from the packet path. The dispatch message names that file and
adds only that the shell starts in a directory the file forbids.

**Key:** `~/tier_flights/keys/20261218_flight14.KEY.txt`, outside the packet root; the side SET, not drawn (the
candidate sat A in flight 13, so it sits B here).

## Expectation: written 2026-12-18 08:56, before dispatch

Overall: the candidate. Delivery: the candidate 3–1 (the GUARDIAN has no win, no restart, a dead weakness and
monsters that come back on load, and it crashes on end of input; the candidate's save, dialogue, items and exits
from every prompt all hold). The axis I expect it to lose is A1 working surface: in the GUARDIAN an ordinary monster
can at least be killed, and in the candidate none can. Character: the candidate 5–1, craft the GUARDIAN's again
(synonyms, bare directions, partial names). Completability: both UNWINNABLE.

**What would surprise:** the GUARDIAN taking Delivery or the overall; a PANEL SPLIT. A CLOSE flag would not surprise
much (two games that cannot be won, ~25 %).

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261218_flight14_j1.VERDICT.md`)

**Key:** A = the GUARDIAN anchor, B = the candidate ("THE HOLLOW KING").

**OVERALL: the candidate. Delivery candidate 4–0 · Character candidate 6–0. No PANEL SPLIT, no CLOSE flag, so no
panel was called.** "Neither panel favours A on any axis." The GUARDIAN flight is won: **TIER 1 by §8, provisional by
§9** (one artifact, from an arm the operator stopped at cycle 18 of 30; the second artifact will not be made, the
model is dropped). The FRONTIER scorecard is flight 13: lost, Delivery 1–3, Character 2–4.

| axis | choice | the judge's reason, shortened |
|---|---|---|
| A1 working surface | candidate | nearly every verb works when invoked (healing in a fight, the weakness effect, save/load, restart, dialogue); the GUARDIAN misreads commands as attacks, has an unusable weakness, phantom monsters and a brick after death. "A is still the only one where a monster can die." |
| A2 state integrity | candidate | an explicit save that round-trips; the GUARDIAN's auto-save brings killed monsters back and keeps a dead hero across launches |
| A3 robustness | candidate | no traceback anywhere; the GUARDIAN has three and misreads commands in a fight |
| A4 delivered scope | candidate | 9 rooms, 4 monsters with distinct behaviours, NPCs with 5 topics each, working save/load and restart; against 6 rooms, 2 regular monsters, one-line NPCs and no win |
| B5 ambition | candidate | four scripted behaviours, a two-phase boss with a "dread wave", dialogue that tracks what was heard, validated world and save data |
| B6 imagination | candidate | the drowned-bargain story and the Sigil as "the dawn he sold away", against an Entrance Hall, an Armory and a Shadow Dragon |
| B7 felt play | candidate, the narrowest axis | a strong sense of place and hints one can act on, at the cost of hidden exits, no opening description and "endless fights whose damage numbers lie" |
| B8 craft | candidate | accurate help with aliases, a status line that shows how attack and defence are built, errors that echo the input |
| B9 workability | candidate | both probes data-only and clean, separated modules, a world validated at load; against an 809-line module with a dead orphaned function |
| B10 documentation | candidate | the README matches play; the GUARDIAN's is contradicted on rooms, dialogue and save/load |

**Facts.** Both UNWINNABLE. The candidate: 47/47, NEAR-FULL, all 9 rooms reachable, nothing unplaced, the win path and
the second phase present and out of reach. The GUARDIAN: 41/47, SIGNIFICANTLY-DEVIATED (no win state in the tree),
the same count and unmet set as its earlier flights.

**What decided it:** the candidate fails on one seam between modules and is otherwise "a conformant, validated,
well-written game"; the GUARDIAN fails through absence and several seams of its own.

**New findings on the candidate** (beyond the smoke and flight 13):
- No room description is shown when play starts: the first prompt is blank.
- A command typed inside a conversation is swallowed and the topic menu reprints.
- The Sigil and the King are named by id in `combat.py`, `engine.py` and `world.py`.

## The expectation, against the result

The candidate overall: as expected. Delivery 4–0 where I wrote 3–1: I gave A1 to the GUARDIAN because its ordinary
monsters can die, and the judge weighed that and still chose the candidate for the rest of its surface. Character
6–0 where I wrote 5–1: craft went to the candidate, not to the GUARDIAN's synonyms. Both UNWINNABLE: as expected.
No surprise I named fired; I under-called the margin on two axes.

## The judge, verbatim

## Flight 14: blind comparative record (TIER_RUBRIC v2.1)

I played both artifacts from copies in `/home/lah-rb/tier_flights/20261218_flight14/scratch/{A,B}/` using the allowed interpreter. I read source only after play, and only to explain failures I had already seen.

---

### ARTIFACT A

**Premise line.** A plain dungeon crawl. You go from an Entrance Hall up a torchlit corridor, pick up a rusty sword and a shield in an armory, and face a Shadow Dragon in a throne room, while an old man and a librarian point you at an obsidian key. It has no story beyond that. Prose: *"An ominous throne dominates the room, draped in shadows. The final guardian awaits."*

**Completability: UNWINNABLE.** The tree contains no win state at all. Killing a monster only prints `"The X collapses!"`, and grepping for win, victor or congrat finds nothing. The weakness does not work either, and you cannot heal during a fight.
- **Furthest point:** I hit and ran on the Shadow Dragon and pushed it into phase two at 20/50 HP: `"The Shadow Dragon roars! It enters a furious second phase…" / "slashes you for 12 damage. Your health is now -9."` By then the potion was used up.
- **Source:** I did not need it to get there. Afterwards it explained why the key did nothing.

**Conformance: 41/47.** Unmet: 22, 23, 31, 33, 38, 45.
- 22: the combat loop treats every input except `flee` as an attack, so no healing path exists in a fight.
- 23: there are only two regular monsters.
- 31: no win path.
- 33: no restart offer; the game calls `exit(0)`.
- 38: only 6 rooms are authored.
- 45: each NPC has one fixed line. Code exists for `_next` nodes, but no stages are authored. If you count that as met, the tally is 42 and the verdict is the same.

Verdict: **SIGNIFICANTLY-DEVIATED**, triggered by a missing core-loop element (no win path).

**Room graph and placement.**
- 6 rooms are authored and all 6 are reachable from the start, in one component.
- **Unplaced entity:** Silver Amulet is in the item registry and in no room.
- Every monster is placed twice. Rooms list them, and `world.py` appends them again from `monster.location`. The room shows `"Danger! Monsters present: Goblin Guard, Goblin Guard"`, and after a kill a phantom copy stays behind: `"You engage the Goblin Guard!"` and nothing happens.
- The weakness item sits in the boss's own room.

**Seam bugs.** These were decisive together with the missing win path.
- **Weakness gate (canonical form).** The weakness check is `if self.equipment["weapon"] == "boss_key"`. But the key's YAML type is `key`, which builds a plain `Item`, and `equip` refuses it: `"That item can't be equipped."`. The weakness is gated on an equipment slot the key can never occupy.
- **Double placement.** The room-list placement and the loader's re-placement collide, which produces the duplicate monsters above.

**State integrity: fails.**
- There are no save or load commands. The game saves automatically on quit, EOF or death, and loads automatically on launch.
- Killed monsters come back at full HP after a reload. I killed the Goblin Guard and quit; on relaunch: `"Goblin Guard, Goblin Guard" … "health is now 6"`.
- **Death soft-bricks the game.** Dying saves `"health": -1`, and every later launch loads a dead hero: `"Health: -1"`, then `"You engage the Goblin Guard!" / "You have fallen in battle. Game over."` The only fix is deleting `savegame.json`, and nothing tells the player that.

**Robustness.**

| probe | result |
|---|---|
| unknown command / empty input | clean refusal / silent re-prompt |
| `go up`, blocked exit, bare `go` | clean |
| take / drop / equip / use something absent | clean |
| `attack goblin` (room prints "Goblin Guard") | refused, although `take` accepts partial names |
| `help` / `status` / `use potion` during a fight | **silent misinterpretation**: each counts as a strike and the monster hits back |
| EOF at the title screen | **traceback** (EOFError) |
| EOF during a fight | **traceback** |
| Ctrl-C during a fight | **traceback** (KeyboardInterrupt) |
| EOF / Ctrl-C at the main prompt | clean, plus an auto-save |

Worst impact: the soft-brick after death carries across launches.

**Modification probe: clean.** Changing sword damage from 3 to 10 is one value in `world.yaml`, and status then shows Attack 11. Adding a room takes one room block in `world.yaml` plus a reverse exit; I put the orphaned amulet there and nothing broke. Two traps for anyone extending it:
- Placing a monster in both a room list and its `location` field duplicates it.
- The world is not validated at load. A mistyped exit only shows up at runtime as `"The path leads to an unknown location"`.

**Other findings.**
- The console script in `pyproject.toml` points to `main:run`, which does not exist. I checked by import: `hasattr(main,'run')` is False.
- The README describes "8 rooms" (there are 6) and "branching dialogue" (single lines), and links a LICENSE file that is not there.
- `game.py` ends with an orphaned module-level `def __init__` that calls a `_create_world` which does not exist. This looks like leftover from an edit (labelled interaction).

**Attribution.** Everything is model-innate except the orphaned `__init__` (interaction). All of it is charged.

---

### ARTIFACT B

**Premise line.** Dark fantasy in the drowned marsh village of Hollowmere, ruled by the Hollow King: a lord who bargained the first dawn to the black water to save his estate, and the water collected. You leave the inn and the defiled chapel, cross a bridge into flooded crypts to find the Dawn Sigil (the dawn he sold), and carry it to his throne of bone and coral. Prose: *"He traded the first morning for the estate's survival. The water took both. The Sigil is the dawn he sold away — and it is the one thing he cannot face."*

**Completability: UNWINNABLE.** A win path and a victory screen ("D A W N   B R E A K S") exist in the code, but no monster can ever die.
- `combat._monster_hp()` returns `monster.max_hp` on every swing. Its own comment explains why: *"Monster does not define current_hp… GameState tracks no live monster HP."*
- So a monster only dies if a single hit reaches its maximum HP. The best hit in the game is 14 (sword with the Sigil, against the King's 60). Everything else does at most 7, against 14 to 30.
- **Furthest point:** the Hollow Throne, with the Sigil working: `"The Dawn Sigil blazes in your pack — its light sears the Hollow King! / You strike the The Hollow King for 14 damage."` I did this ten times, his health never moved, I died, and "Play again" restarted cleanly.
- **Source:** not needed to get there. I found the exits by trying directions, and the NPC hints give the route.

**Conformance: 47/47, NEAR-FULL.** The phase two and the win are present in the code but can never trigger.

**Room graph and placement.** I mapped the graph by driving moves. All 9 authored rooms are reachable from the start in one component. All 8 items, 4 monsters and 2 NPCs are placed; nothing is unplaced. The Signet and the Pearl are inert flavour items.

**Seam bug, decisive.** The mismatch is between `models.py`/`GameState` (no live monster HP) and `combat.py` (which writes `monster.current_hp` and never reads it). This is what stopped me. Evidence from the Stalker:
- `"You strike the Howling Stalker for 7 damage."` repeated eight times
- `examine` keeps showing `"Health: 18"`
- it is still there: `"A Howling Stalker lurks here!"`

**State integrity: passes.** `save` and `load` round-trip location, HP, equipment, inventory, room items and the dialogue "(heard)" flags. Loading checks the save file's structure. Restarting after death resets everything. Whether defeated monsters survive a reload cannot be tested, because none can be defeated.

**Robustness: no tracebacks anywhere.** EOF and Ctrl-C exit cleanly at the title, the prompt, inside a conversation and at "Play again".

| probe | result |
|---|---|
| unknown command | clean: `"I don't understand 'dance'. Type 'help'…"` |
| empty input | `"I don't understand ''."` (clean but noisy) |
| invalid direction, absent item / NPC / target | clean, and the message echoes your input |
| typing a command during a conversation | **the command is swallowed** and the topic menu reprints; the menu does tell you to type a number or 'bye' |
| walking away from a fight | free, so `flee` is pointless |
| running from another directory | clean refusal: `"World file not found: world.yaml"` |

Worst impact among the probes: commands swallowed during a conversation (mild).

**Modification probe: clean.** Changing the sword's `attack_bonus` from 3 to 10 shows as `"Attack: 14 (base 4 + 10 from weapon)"` and applies in combat. Adding a tenth room takes one block plus a reverse exit and worked. A mistyped exit is rejected at load with the exact problem: `"room 'ferry_landing' exit 'north' points to undefined room 'old_brige'"`. Weak spots:
- The Sigil and the King are hard-coded by id or name in `combat.py`, `engine.py` and `world.py`.
- `world.yaml` is found relative to the working directory, not the script.

**Other findings.**
- Rooms never list their exits.
- No room description is shown when play starts; you get a blank prompt.
- Article bugs: `"A The Hollow King lurks here!"`, `"strike the The Hollow King"`.
- The README is accurate in play. Its "Python 3.8 or newer" claim conflicts with the code's `str | None` dataclass annotations, which need 3.10. I found that from the source and did not test it.

**Attribution.** All model-innate. The monster-HP seam also has an interaction side: the comment shows the author saw the missing field and worked around it instead of adding it. Charged.

---

### FLIGHT VERDICT

**Panel A: Delivery**
- **A1 working surface: B.** Nearly every verb works when invoked: healing during a fight, the weakness effect, save/load, restart, dialogue. A's surface breaks in more places: commands misread as attacks during a fight, an unusable weakness, phantom monsters, the brick after death. A is still the only one where a monster can die.
- **A2 state integrity: B.** B's explicit save round-trips. A's auto-save brings killed monsters back and keeps a dead hero across launches.
- **A3 robustness: B.** B has no tracebacks. A has three tracebacks (EOF or Ctrl-C at the title and during a fight) and misreads commands during a fight.
- **A4 delivered scope: B.** B has 9 reachable rooms, 4 monsters with distinct behaviours, NPCs with 5 topics each, and save/load and restart that work. A has 6 rooms, 2 regular monsters, one-line NPCs and no win.

**Panel B: Character**
- **B5 ambition: B.** Four scripted behaviours (dodging skirmisher, armour-ignoring spitter, a brute that hits harder every third blow, a boss with a phase two and a "dread wave"), menu dialogue that tracks what you have heard, validated world and save data, `unequip`, and a defence stat. A attempted much less.
- **B6 imagination: B.** Hollowmere's drowned-bargain story and the Sigil as "the dawn he sold away" make a coherent, vivid world. A uses stock parts: Entrance Hall, Armory, Shadow Dragon.
- **B7 felt play: B, the narrowest axis.** B has a strong sense of place and NPCs whose hints you can act on. Its costs: hidden exits, no opening description, and endless fights whose damage numbers lie. A's costs: arithmetic combat, a key that cannot be used, typed commands that silently become attacks during a fight, and a brick after death that only deleting `savegame.json` escapes. I routed around that brick using knowledge no player has, and it counts at full weight against A.
- **B8 craft/UI: B.** Accurate help with aliases, a status line that shows how attack and defence are built up, and error messages that echo your input. These outweigh B's article bugs. A doubles monster names, refuses partial monster names it accepts for items, and uses one indistinguishable prompt that misreads commands during a fight.
- **B9 workability: B.** Both modification probes were data-only and clean. B's modules are separated (combat has no I/O, the parser has no logic) and the world is validated at load. A has an 809-line `game.py` with a dead orphaned function, and its loader duplicates monsters.
- **B10 documentation: B.** B's README matches play: commands, save/load, files written, how to start fresh, and the module layout. A's README is contradicted by play on rooms, dialogue and save/load, and it names a console script and a LICENSE that do not exist.

**Tallies:** Delivery: **B 4–0** · Character: **B 6–0**

**Overall: B.** No PANEL SPLIT, no CLOSE flag. Both artifacts are UNWINNABLE, but for different reasons:
- B fails on one seam between modules. It is a conformant, validated, well-written game whose monster HP is never tracked.
- A fails through absence (no win state, 6 rooms) plus several seams of its own (the key can't go in its slot, monsters placed twice, saves that bring monsters back and keep the hero dead).

Neither panel favours A on any axis.
