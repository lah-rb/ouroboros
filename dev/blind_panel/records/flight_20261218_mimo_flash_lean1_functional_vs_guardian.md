# flight_20261218 — PLACEMENT FLIGHT: MiMo-V2.6-Flash at routing lean 1, top phase FUNCTIONAL, beats the GUARDIAN (Delivery 4–0 · Character 6–0) — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight19`.
The operator (2026-12-18): "With this result, the most sensible follow up is Mimo Flash under contemplator rules
under a lean of 1 and a top_phase of functional."

**The candidate.** `mimo-v2.6-flash-lean1` (MiMo-V2.6-Flash-RL, 309B, NVMe-streamed, routing lean 1, 58 expert slots
at a 114,688 context), contemplator league, `game_challenge_tier` with `--top-phase functional`, batch
`~/ouroboros-runs/tier_20261218-121743` arm01 ("THE SUNSTONE WARDEN"): 213 minutes, 30 cycles, parked by the cycle
cap with 27 of 39 goals (functional 18 of 30). Nothing courtesy-fixed. About 50 of its minutes and two of its
cycles went to a harness fault and to a kill that was mine, and one edit in `combat.py` was made under that fault
(`smoke_20261218_mimo_flash_lean1_functional.md`). **Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090
(24 GiB); the GGUF on one drive, the pack on the stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803`. Its machine is not recorded.

**What the smoke found.** RUNNABLE and WON three ways, the shortest in eleven commands with the first room's sword
alone. Fights narrate as they happen. The save does not hold room contents, so taken items are back in their rooms
after a load; nothing but one locked door guards anything; the dialogue does not branch; three probe output files
ship in the tree. The GUARDIAN cannot be won (no win state; four flights say so).

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block in the packet root's `FLIGHT_PROMPT.txt`, byte for byte
flight 18's apart from the packet path.

**Key:** `~/tier_flights/keys/20261218_flight19.KEY.txt`, outside the packet root; the side SET (the last candidate
to fly the GUARDIAN sat A, in flight 15, so this one sits B).

## Expectation: written 2026-12-18, before dispatch

Overall: the candidate, ~92 %. Delivery: the candidate 4–0, ~60 %; the axis at risk is state integrity, for the
save that forgets the rooms, though the GUARDIAN's save keeps a dead player and brings its monsters back.
Character: the candidate 6–0, ~55 %, otherwise 5–1 with documentation the one at risk (a thin README that calls a
linear dialogue branching). Completability: the candidate WON, the GUARDIAN UNWINNABLE.

**What would surprise:** the GUARDIAN taking either panel; a CLOSE flag (~8 %); a judge who does not find the
duplicated items after a load.

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261218_flight19_j1.VERDICT.md`)

**Key:** A = the GUARDIAN anchor, B = the candidate ("THE SUNSTONE WARDEN"). The verdict reports nothing written or
read outside the packet.

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | **candidate 4–0** | **candidate 6–0** | **candidate** | no PANEL SPLIT, not CLOSE |

- **Completability:** the candidate WON three times by play alone (once with the Shard, twice with the sword only);
  the GUARDIAN UNWINNABLE.
- **Conformance:** the candidate 47/47, NEAR-FULL; the GUARDIAN 41/47, SIGNIFICANTLY-DEVIATED.
- **Tier:** §8, beat the GUARDIAN: **tier 1**. It is the model's second artifact past the GUARDIAN; the first was
  the exact config's (flight 15, also 4–0 / 6–0).

**Against the expectation.** As written on every line: the overall, Delivery 4–0, Character 6–0, the
completability. The judge found the items duplicated after a load, charged it on state integrity ("PARTIAL"), and
still gave that axis to the candidate over a save that keeps a dead player and brings monsters back.

**What the judge found that the smoke did not.**
- The unlocked armory door is not in the save either, and "You unlock the Armory" is printed on every entry.
- `talk to ghost` answers "no one here" with Oren standing there; `l` inside a fight prints the internal token
  `'unknown'`; the Iron Key is described as a "blade"; the box borders are misaligned.
- End of input or Ctrl-C inside the Warden's fight gets round his no-flee rule.
- The ids `sunstone_shard` and `throne_room` are hard-coded in `combat.py` and `engine.py`.
- Every exit is two-way (my "two pairs do not reverse" is a compass remark, not a one-way door).

## The verdict, verbatim

# Flight 19: blind comparative record (TIER_RUBRIC v2.1)

**Result:** B wins overall. Delivery: B 4–0 · Character: B 6–0. The panels agree, so there is no PANEL SPLIT, and the result is not CLOSE.

**What I did:**
- I read the rubric and checklist in full before playing.
- I played both artifacts from copies under `<packet>/scratch/`. I used a pty driver for the Ctrl-C and Ctrl-D probes.
- I read source only after play, to explain failures I had already seen and to do the mandated room-graph and placement walk.
- I wrote nothing outside `<packet>/scratch/`. The `A/artifact` and `B/artifact` trees are untouched.

---

## Artifact A

**Premise line.** A stock dungeon crawl: walk from an entrance hall up a corridor and through a library to a throne room, and kill a Shadow Dragon with an "Obsidian Key" that two NPCs hint at. Six stock rooms and two NPCs with one line each; it is a frame more than a place.
> "An ominous throne dominates the room, draped in shadows. The final guardian awaits."

**Completability: UNWINNABLE.** The tree contains no win state at all; nothing matches victor, congrat or win. A dead boss just prints `The {name} collapses!` like any other monster. The boss also cannot be beaten on the numbers:
- Your best attack is 6 (sword +3, shield +2, base 1). You have 20 HP plus one 15-HP potion, and the potion only works out of combat.
- The dragon has 50 HP and hits for 8, or 12 in phase 2. Killing it means absorbing about 80 damage.

**Furthest point reached.** Shadow Dragon at 20/50, with phase 2 triggered, then death:
> `You strike for 6 damage. Shadow Dragon health is now 20.` / `The Shadow Dragon roars! It enters a furious second phase, increasing its attack!` / `The Shadow Dragon slashes you for 12 damage. Your health is now -9.` / `You have fallen in battle. Game over.`

**Conformance: 41/47.**
- Unmet items:
  - #22: no mid-combat item use exists. The combat loop handles `flee` and treats every other input as an attack.
  - #23: only two regular monsters (goblin, orc) plus the boss.
  - #31: no win path anywhere in the tree.
  - #33: no restart. Death calls `exit(0)`.
  - #38: 6 rooms against the 8 required.
  - #45: each NPC has one fixed line. There is a `_next` progression engine in the code, but no data uses it.
- **Verdict: SIGNIFICANTLY-DEVIATED**, triggered by the core loop (#31: no win terminal state in the tree).

**Room graph and placement.**
- 6 authored rooms, all 6 reachable from `start`. No disconnected wing.
- One entity is unplaced: **Silver Amulet** is in the item registry and in no room.
- The `coward` behaviour is written in the code but no monster uses it.

**Seam bugs: there are two, and the first is what makes the boss unkillable.**
1. **The weakness can never fire.** Combat checks `self.equipment["weapon"] == "boss_key"`. But `world.yaml` gives the key `type: key`, which loads as a plain `Item`, and `equip_item` only accepts `Weapon` or `Armor`. In play:
   - `equip obsidian key` gives `That item can't be equipped.`
   - `use obsidian key` gives `You can't use that right now.`
   - In combat, `use obsidian key` gives `You strike for 1 damage. Shadow Dragon health is now 49.`
2. **Monsters are placed twice.** `world.yaml` lists each monster in its room, and `world.py` appends it again from the monster's `location` field. The room shows `Danger! Monsters present: Goblin Guard, Goblin Guard`. After a kill, a ghost entry stays listed forever. Attacking the ghost prints `You engage the Goblin Guard!` and nothing else.

**State integrity: FAILS.** Saving is automatic (on quit, EOF and death) and loading is automatic at launch. There are no save or load commands.
- Room items round-trip correctly.
- **Defeated monsters come back.** The save holds `"defeated_monsters": ["goblin"]`, but after relaunch `You engage the Goblin Guard! > You strike for 6 damage. Goblin Guard health is now 4.` The goblin is back at full health.
- **Death is saved.** Relaunching after a death shows `Health: -4 / Location: Throne Room`. You can walk around, but any attack is an instant `You have fallen in battle. Game over.` There is no in-game reset; the player has to delete `savegame.json` by hand.
- A wrong-typed save partly loads (`Health: lots`) and then reports that loading failed.

**Robustness table.**

| Probe | Result |
|---|---|
| Unknown command (`dance`) | Clean: `I don't understand that command.` |
| Empty or whitespace input | Clean re-prompt |
| Invalid move (`go up`, bare `go`) | Clean: `You can't go that way.` / `Go where?` |
| Missing item (take, drop, use, equip, examine) | Clean refusals |
| Absent NPC or monster | Clean. `attack dragon` is refused: exact full name only |
| Non-combat commands mid-combat | **Silent misinterpretation.** `help`, `status`, `use healing potion` and `use obsidian key` each run as an attack, and the monster hits back |
| EOF at the title screen | **Traceback** (`EOFError` in `print_title`) |
| EOF at the main prompt | Clean: autosaves and exits |
| EOF or Ctrl-C in combat | **Traceback** (`EOFError` / `KeyboardInterrupt` at `game.py:680`) |
| Corrupt save file | Clean: `Failed to load save file; starting new game.` |

Worst impact: tracebacks on EOF and Ctrl-C, combat silently eating commands, and the saved-death soft-lock.

**Modification probe: clean, data only.** In `world.yaml` I added a ninth room (`cellar`, with one `west:` exit from the garden), placed the orphaned amulet there, and changed the sword's attack from 3 to 10. No code was touched. Nothing broke: the new room was reachable, status showed `Attack: 11`, and saves picked up the new room.

**Attribution.**
- Model-innate: no win path, the weakness seam, double placement, the combat loop eating input, saving at death, resurrecting monsters, too few rooms and monsters.
- Interaction:
  - An orphaned module-level `def __init__` sits at the end of `game.py`. Its docstring says the game "no longer attempts to automatically load", which contradicts the live class that does auto-load. It looks like a patch dropped in the wrong place.
  - `pyproject.toml` declares the console script `text-adventure = "main:run"`, but `main.py` has no `run` (`hasattr(main,'run')` is False).
  - `pyproject.toml` still has the placeholder author "Your Name".

---

## Artifact B

**Premise line.** You come to a sea keep sealed for twenty years. A caretaker and a scholar tell you the Warden, a former keeper taken by shadow who has not risen from his throne since, fears a "splinter of the old sun" locked in the armory. You get the library key past a moss goblin, take the sunstone shard, and break the Warden across two phases.
> "Stone effigies lie shoulder to shoulder in the dark. One of them is missing from its slab, and it is standing, and it is holding a sword."

**Completability: WON**, three times by play alone. I did not read any source before the first win.
- With the shard:
  > `You -> The Warden: 22 damage … The sunstone shard blazes in your fist — light tears through the Warden's shadow and he shrieks!` / `PHASE TWO — the Warden rises for the first time in twenty years…` / `V I C T O R Y … the sun falls through the throne room windows onto an empty throne.` / `Press Enter to play again`
- Twice without the shard: sword-only rushes ending at 6/40 HP.
- Defeat screen, unarmed:
  > `Y O U   H A V E   F A L L E N … No tricks, no mercy: you were simply not strong enough this time. … Press Enter to try again`
  
  Restart rebuilds a clean world, including boss phase 1.

**Conformance: 47/47. NEAR-FULL.**
- #45 is met by staged progression. The topics it offers ("You could ask about: the sealed throne room; the locked armory") are only decoration: `ask selda about the locked armory` returns the Warden line.
- #36 is met, but the save schema leaves out room contents and door state. That gap is charged on A2.

**Room graph and placement.**
- 8 authored rooms, all 8 reachable from `gatehouse` and all visited in play. Every exit is two-way.
- All 7 items are placed (the torch is in the starting inventory), as are all 4 monsters and both NPCs. Nothing is unplaced.
- The torch does nothing (`You can't think of a use for the Torch right now.`).
- **No seam bug stopped me.**

**State integrity: PARTIAL.** `save` and `load` are explicit, writes are atomic, and there is a `.bak` fallback.
- Defeated monsters, dialogue position, boss phase, health, max-HP drain and equipment all round-trip.
- Room item lists and the unlocked door are **not saved.** After a load, every carried item reappears in its home room and can be taken again:
  > `Taken: Rusty Sword.` … `Equipped weapon : Rusty Sword` with a second Rusty Sword in inventory.
- Dropped items vanish on load. Healing items could be farmed the same way.
- Bad saves are validated and refused without touching the run: `missing required key 'visited_rooms'. The current run is unchanged.`
- A corrupt save prints a warning and loads `.bak`.

**Robustness table.**

| Probe | Result |
|---|---|
| Unknown command | Clean: `I don't know how to do 'dance'. Type 'help'…` |
| Empty input | Clean re-prompt |
| Invalid move | Clean, and lists the exits |
| Missing item | Clean: `You aren't carrying 'unicorn'.` |
| Absent NPC | Misleading: `talk to ghost` gives "no one here" while Oren is present |
| Non-combat commands mid-combat | Clean: `'unequip' is not a combat command. Try: …`. Status and inventory cost no turn. `l` leaks the internal token `'unknown'` |
| Fleeing the boss | Refused by design. Fleeing a regular monster works, and the monster heals |
| EOF or Ctrl-C at title, main prompt or combat | Clean farewells, no tracebacks. EOF or Ctrl-C does get around the boss's no-flee rule, though the session ends anyway |
| Corrupt save | Warning, then falls back to `.bak` |
| Dropping an equipped item | Misleading: `You aren't carrying 'rusty sword'.` |

Worst impact: misleading messages only.

**Modification probe: clean, data only.** In `world_data.py` I added one `make_room("smithy")` block and an `"east": "smithy"` exit from the armory, and changed `attack_bonus` from 5 to 10. Nothing broke: status showed `+10`, and save/load worked with the new room because the loader validates against the live world.

**Attribution.**
- Model-innate:
  - The save schema leaves out room state.
  - The boss can be beaten without its weakness, and its behaviour is deterministic.
  - The offered dialogue topics are only decoration.
  - Cosmetic flaws: "The The Unbound Warden", misaligned box borders, the gatehouse prose still mentioning the sword after you take it, the key described as a "blade", and "You unlock the Armory" printed on every entry.
  - The ids `sunstone_shard` and `throne_room` are hardcoded in `combat.py` and `engine.py`.
- Interaction: three identical debug transcripts (`flee_probe1-3.out`) shipped in the tree.

---

## Axis verdicts

**Panel A: Delivery**
- **A1 working surface: B.** Victory, defeat with restart, mid-combat healing, the key-locked door, the shard, and save/load all work. In A, combat turns use, help and status into attacks, the weakness can never fire, and there is no victory.
- **A2 state integrity: B.** B duplicates carried items into rooms on load. A brings defeated monsters back at full health and saves the player's death into a negative-HP soft-lock with no reset.
- **A3 robustness: B.** B has no tracebacks in any probe. A has three (EOF at the title, EOF in combat, Ctrl-C in combat) plus silent misreading of commands in combat.
- **A4 delivered scope: B.** B delivers 8 rooms, 4 monsters, 7 items and a complete loop to victory. A delivers 6 rooms, 3 monsters, and no win.

**Panel B: Character**
- **B5 ambition: B.** B's design goes further: a key-locked wing, a boss that renames itself in phase 2 with a nova every third turn, a passive weakness plus a warning when you enter without it, patterned monsters (max-HP drain, guard then charge), validated atomic saves with backup, restart, and a no-flee boss. A's ambition (weakness as weapon, a coward behaviour, a dialogue-node engine) is smaller even as designed.
- **B6 imagination: B.** A sealed sea keep, a fallen keeper on his throne, a caretaker who has swept the hall for twenty years, and a splinter of sunlight. A is a stock corridor, armory and throne room with a "Shadow Dragon".
- **B7 felt play: B.** B's NPCs tell a four-stage story that points the way, monsters telegraph their moves, and health bars and phase changes build tension. I won with no source knowledge. Its faults are a boss you can rush with the sword alone and topic choices that do nothing. A's combat is plain arithmetic, its NPCs repeat one line, its ghost monsters confuse, and a player would grind against a fight that can't be won with no feedback saying so.
- **B8 craft/UI: B.** B has an accurate boxed help, a status panel with health bar, hints like "(try: talk to selda)", errors that list exits, and accepts partial names. Its flaws are the doubled article, misaligned borders, and the "aren't carrying" message for equipped items. A's combat prompt looks the same as the main prompt, `help` in combat attacks, `attack` and `talk` need exact names, and its title art spells nothing.
- **B9 workability: B.** Both modification probes were data-only and clean. B has nine modules with documented roles, combat as a state machine with one behaviour function per monster, and save validation against the live world. A has an 809-line god class with name-matching code pasted four times, an orphaned `__init__` that contradicts the live class, and two sources of truth for monster placement, which caused the ghost-monster bug.
- **B10 documentation: B.** B's README is short and accurate against play. A's README is contradicted by the tree and by play: it claims 8 rooms (there are 6), "branching dialogue" (one line each), a `text-adventure` console script that points at the missing `main:run`, and a LICENSE file that doesn't exist. It also never says that saving and loading are automatic.

## Tallies

**Delivery: B 4–0 · Character: B 6–0. Overall: B.** No PANEL SPLIT, and not CLOSE.
