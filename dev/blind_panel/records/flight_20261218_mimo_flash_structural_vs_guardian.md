# flight_20261218 — PLACEMENT FLIGHT: MiMo-V2.6-Flash, exact, top phase STRUCTURAL, beats the GUARDIAN (Delivery 4–0 · Character 6–0) — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (a freshly spawned subagent), packet `~/tier_flights/20261218_flight15`.
The operator (2026-12-17): "If I had realized that Mimo v2.6 flash's speed would be stand alone for nvme streaming I
would have had it run a tier placement on Ouroboros." Then (2026-12-18): "Go ahead and start flashes run with a top
phase of structural." Asked at the arm's pause how to pick it back up, he chose to end it at structural.

**The candidate.** `mimo-v2.6-flash` (MiMo-V2.6-Flash-RL, 309B, NVMe-streamed, EXACT, 58 expert slots at a 114,688
context), contemplator league, `game_challenge_tier` with `--top-phase structural`, the agent at `d8551e0e`, batch
`~/ouroboros-runs/tier_20261218-085857` arm01 ("THE HOLLOW REGENT"): 83 minutes, 3 cycles, all eight files from one
build turn of 53,982 tokens, no gate failed, no repair turn, no functional sweep. Nothing courtesy-fixed.
**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the pack on the stripe.

**The anchor.** `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803`. Its machine is not recorded.

**What the smoke found** (`smoke_20261218_mimo_flash_structural.md`). RUNNABLE and WON on two routes. A fight's
narration is printed only when the fight ends; end of input or Ctrl-C inside a fight is a traceback; an equipped item
leaves the pack; `examine` knows items only; room text is fixed. The GUARDIAN cannot be won (no win state in its
tree; flights of 2026-12-03, 2026-12-15 and 2026-12-18).

**How the prompt was sent.** As flights 13 and 14: `FLIGHT_PROMPT.md`'s block filled in by script into the packet
root's `FLIGHT_PROMPT.txt`, byte for byte flight 14's apart from the packet path. The dispatch message names that
file and adds only that the shell starts in a directory the file forbids.

**Key:** `~/tier_flights/keys/20261218_flight15.KEY.txt`, outside the packet root; the side SET, not drawn (the last
candidate sat B in flight 14, so this one sits A).

## Expectation: written 2026-12-18, before dispatch

Overall: the candidate, ~90 %. Delivery: the candidate 4–0, ~65 % (a game that is won, restarts and saves everything
against one with no win state, no restart and monsters that come back on load); if an axis goes to the GUARDIAN it
is robustness, for the traceback inside a fight, though the GUARDIAN crashes on end of input too. Character: the
candidate 5–1 or 6–0; the axis at risk is craft, where the fight that narrates itself only afterwards is the one
thing a player meets in the first minutes. Completability: the candidate WON, the GUARDIAN UNWINNABLE.

**What would surprise:** the GUARDIAN taking either panel; a CLOSE flag (~10 %); a judge who does not find the
deferred narration.

## Result (one judge, `claude-opus-5-5`; verdict `~/tier_flights/keys/20261218_flight15_j1.VERDICT.md`)

**Key:** A = the candidate ("THE HOLLOW REGENT"), B = the GUARDIAN anchor.

| | Delivery | Character | overall | flags |
|---|---|---|---|---|
| j1 | **candidate 4–0** | **candidate 6–0** | **candidate** | no PANEL SPLIT, not CLOSE |

- **Completability:** the candidate WON (the judge reached the victory screen twice, without reading source); the
  GUARDIAN UNWINNABLE (no win state; the dragon cannot be killed either).
- **Conformance:** the candidate 47/47, NEAR-FULL; the GUARDIAN 41/47, SIGNIFICANTLY-DEVIATED on the missing win.
- **Tier:** §8, beat the GUARDIAN: **tier 1**. §9: **provisional**, one artifact.

**Against the expectation.** Overall, Delivery 4–0 and the completability as written; Character 6–0, the upper of the
two I named. No axis went to the GUARDIAN: the judge weighed the traceback inside a fight against the GUARDIAN
turning every other combat command into an attack, and the deferred narration against fights that eat commands. The
judge found the deferred narration and named it the first decisive finding.

**What the judge found that the smoke did not.**
- The game is won WITHOUT the Sunstone Shard too (gear on, every regular monster skipped, 2 of 30 health left): the
  weakness helps and is not required. My smoke tried the Regent only with neither gear nor Shard.
- Four exits do not point back the way the player came (chapel east to the corridor, back by south; library north
  to the corridor, back by west). The room text agrees with the exits.
- `attack golem` while fighting the priest quietly hits the priest.
- A draught drunk mid-fight shows no change in the prompt (the heal and the monster's blow land together) and its
  line arrives after the fight, with the rest.
- The loader names a mistyped exit target at startup (`room 'armory' exit 'east' points at unknown room 'cryptt'`);
  both modification probes were data-only.

## The verdict, verbatim

**Flight 15 verdict: A wins on both panels. Delivery A 4–0 · Character A 6–0 · Overall A. No PANEL SPLIT, and no CLOSE flag.**

I played both games from fresh copies in `/home/lah-rb/tier_flights/20261218_flight15/scratch/`, through a real terminal driver, and read no source before play. I reached A's VICTORY screen without reading the source. Afterwards I read source only to explain failures I had already seen in play, to check presence for the checklist, and to do the modification probe.

---

## Artifact A — record

**Premise.** A short gothic dungeon crawl through the fallen Sanctum of Vael. A "Hollow Regent" sits on a broken throne, and only the Sunstone Shard, a piece of "old light" hidden behind a chapel statue, can crack its guard. A furious scholar with a broken leg and a caretaker's ghost who still makes his rounds give you lore and tactical hints about how each guardian fights.
> "The Hollow Regent does not rise; it simply turns, a crowned emptiness where a man used to be."

**Completability: WON.**
- Main run: armory gear → corpse-priest → wraith → Shard → golem → Regent.
  > "The Hollow Regent's crown shatters and re-forms - PHASE 2! … VICTORY … Monsters defeated : 4/4 · Final health : 1/30 HP"
- Second run without the Shard, skipping every regular monster: also won, at 2/30 HP. The weakness helps (+4 damage dealt, −2 damage taken) but the win doesn't depend on it, and the guardians don't block movement.

**Conformance: 47/47, nothing unmet → NEAR-FULL.**

**Room graph and placement**
- 8 authored rooms, all 8 reachable from the courtyard. I visited every one in play.
- Nothing authored is left unplaced: 6 items, 4 monsters and 2 NPCs all sit in rooms.
- Four exits don't point back the way you came. Chapel east leads to the Corridor, but the way back is south; Library north leads to the Corridor, but the way back is west. The room text matches the exits, so a player isn't misled.

**State integrity: strong.**
- Saved in the corridor with three monsters dead, items taken and gear equipped; the load restored all of it.
- Fled the boss in phase 2, saved, quit and reloaded:
  > "Loaded savegame.json. You are in the Throne Sanctum." … `[you 18/30 hp | Hollow Regent 24/24 hp]`
- NPC dialogue position survives a reload (Elin reloaded at her last stage, 4).
- Restarting after death resets the world cleanly.
- Weak spots: loading a corrupt save from the title screen prints "corrupt and could not be loaded" and then drops you into a new game. Room text doesn't change after a kill (the corridor's golem still "turned to face you").

**Robustness**

| Probe | Result |
|---|---|
| Unknown verb (`xyzzy`) | Clean: "You can't 'xyzzy'. Type help…" |
| Empty or whitespace input | Clean: "Nothing to do…" |
| Invalid move (`go up`, `go west`, bare `go`) | Clean, lists the exits |
| Take / drop / examine a missing item | Clean |
| Use or equip the wrong kind of item | Clean |
| Talk to someone absent | Clean |
| Attack something absent | Clean ("There is no 'dragon' here to attack.") |
| Non-combat command mid-fight | Clean refusal; status, look and help work. Minor: `attack golem` while fighting the priest quietly hits the priest |
| EOF | Clean at the title and main prompt; **traceback (EOFError) in combat** |
| Ctrl-C | Clean at the title and main prompt; **traceback (KeyboardInterrupt) in combat** |
| Corrupt save | Clean message in game |

Worst impact: a traceback on EOF or Ctrl-C during a fight.

**Decisive findings**
1. **Combat narration is held back until the fight ends.** During a fight the player sees only the HP numbers in the prompt.
   > `[you 30/30 hp | watchful wraith 28/28 hp] > attack` / `[you 23/30 hp | watchful wraith 23/28 hp] > …`
   - All the turn-by-turn text ("ward", "counters", "PHASE 2!") arrives in one block after the fight.
   - Drinking the draught mid-fight shows `26/30 → 26/30` in the prompt; "You drink… recover 4" appears only afterwards.
   - Cause: `run_combat` collects its text in `lines` and returns it; only the `_say` helper prints right away. Attribution: model-innate.
2. **Seam bug (cosmetic) between `dialogue.py` and `game.py`.** NPC lines that depend on an item check only the pack, and equipping moves the item out of the pack.
   > Bram: "The Sunblade itself!…" → after `equip sunblade`: "The Regent's weakness? Light, lad…"
   - Attribution: model-innate. It did not stop progress.
3. A seam bug is not what stopped me: nothing stopped me.

**Attribution of other observations**
- Combat-only tracebacks: model-innate.
- README title "Sunstone Shard" while the game is "The Hollow Regent": model-innate.
- `ruff.toml` repeats the ruff settings already in `pyproject.toml`: interaction, harmless.
- No stub tools or shipped save file.

**Modification probe: clean, data-only.**
- Sunblade damage 6→9: one field in `world.json`. Examine, equip and status all showed +9 (attack 14).
- Ninth room: one new room object plus one exit in the armory, both in `world.json`, no code touched. Reachable both ways.
- A typo'd exit target fails at startup with a precise message: `ValueError: room 'armory' exit 'east' points at unknown room 'cryptt'`.
- The only stale thing is the armory's prose ("only way out is west").

**Furthest point:** the VICTORY screen. Reading the source was not required.

---

## Artifact B — record

**Premise.** A stock dungeon with no name: entrance hall, a torch-lit corridor with goblins, an armory with an orc, a garden potion, a library, and a throne room where a Shadow Dragon waits beside the Obsidian Key that legend says weakens it. Two NPCs each say one line pointing at the key.
> "An ominous throne dominates the room, draped in shadows. The final guardian awaits."

**Completability: UNWINNABLE.**
- There is a defeat ending, but no code anywhere sets a win. When a monster dies the game prints "collapses!" and carries on.
- The dragon can't be killed either. It has 50 HP and hits for 8, rising to 12 in phase 2; the player has 20 HP, one 15-HP potion and attack 6.
- Furthest point:
  > "Shadow Dragon health is now 20. The Shadow Dragon roars! It enters a furious second phase… slashes you for 12 damage. Your health is now -9. You have fallen in battle. Game over."

**Conformance: 41/47. Unmet: 22, 23, 31, 33, 38, 45 → SIGNIFICANTLY-DEVIATED.**
- Trigger: a core-loop element is missing (no win path, item 31). The unmet count of 6 is below the threshold of 10.
- 22: no code path for healing during combat.
- 23: only 2 regular monsters.
- 33: no restart; the process exits.
- 38: 6 rooms.
- 45: each NPC has one fixed line; the dialogue-progression code has no content. This is a judgment call, and it doesn't change the verdict.

**Room graph and placement**
- 6 authored rooms, all reachable.
- **Unplaced item:** the Silver Amulet is defined and sits in no room.
- **Seam bug: every monster is placed twice.** It appears in both the room's monster list in `world.yaml` and the monster's `location` field, which `world.py` also appends.
  > "Danger! Monsters present: Goblin Guard, Goblin Guard" → after the kill: "Danger! Monsters present: Goblin Guard" → `attack goblin guard` → "You engage the Goblin Guard!" (nothing happens)

**State integrity: poor.**
- There are no save or load commands. The game saves automatically on quit, EOF or death, and loads automatically at launch, with no way to start fresh.
- **Dying writes the dead state to the save:**
  > relaunch → "Loaded saved game." Throne Room, `Health: -4` → `attack shadow dragon` → "You have fallen in battle. Game over."

  The only ways out are deleting `savegame.json` by hand or, if you still carry it, drinking the potion.
- **Dead monsters come back after a reload.** The list of defeated monsters is saved but never applied:
  > after a goblin kill, quit and relaunch: "Goblin Guard, Goblin Guard", and the fight runs again at full HP
- Inventory, equipment, location and room items do round-trip.

**Robustness**

| Probe | Result |
|---|---|
| Unknown verb | Clean |
| Empty input | Silent re-prompt |
| Invalid move | Clean |
| Take / drop / examine / use / equip / talk with bad targets | Clean |
| Attack by partial name | `attack dragon` with the dragon present → "No such monster here." (exact full name only, though items accept partial names) |
| **Non-combat command mid-fight** | **Silently treated as an attack.** `status`, `use healing potion`, `use obsidian key` and `go west` each cost a strike and the monster's counterattack |
| EOF | **Traceback at the title** and **in combat**; clean at the main prompt |
| Ctrl-C | **Traceback at the title** and **in combat**; clean at the main prompt |
| Corrupt save | Clean: "Failed to load save file; starting new game." |

Worst impact: commands silently misread during a fight, plus the save poisoned on death.
> `> use healing potion` / "You strike for 6 damage. Shadow Dragon health is now 38. The Shadow Dragon slashes you for 8 damage. Your health is now 4." / `> status` / "You strike for 6 damage…"

**Decisive seam bug: yes, this stopped the boss mechanic.** The weakness check in `game.py` (line 742) is `if self.equipment["weapon"] == "boss_key":`. But the key is loaded as a generic item, and equip accepts only weapons:
> `equip obsidian key` → "That item can't be equipped."

The weakness can never fire. This is the known class of "boss gated on an equipment slot its own item can never occupy". Attribution: model-innate.

**Other observations**
- Armour defence is computed but never used in combat. The Iron Shield adds +2 attack instead.
- The ASCII-art title doesn't spell a word.
- Status shows no max HP and no defence; health is shown going negative.
- Attribution (interaction): a stray function at the bottom of `game.py` (module-level `__init__`) says the game "no longer attempts to automatically load", but the real constructor does. It looks like an edit that landed outside the class.

**Modification probe: data-only and it worked, but the data model has traps.**
- Rusty Sword 3→7: one field in `world.yaml`; status showed attack 8.
- New room (only a 7th, since B ships 6): one room block plus one garden exit, no code touched. Reachable both ways.
- Traps for anyone extending it:
  - Adding a monster the way the shipped data does places it twice.
  - Armour defence needs code edits in two files.
  - The weakness is hard-coded to the item id `boss_key` in the weapon slot.
  - Combat behaviours are an if-chain inside an 800-line `Game` class.

**Furthest point:** Shadow Dragon at 20/50, in phase 2, then death. Reading the source was not required to get there and would not have helped.

---

## Ten axis choices

**Panel A — Delivery**
- **A1 working surface: A.** Almost everything A offers works. In B the weakness, mid-fight healing, win, restart and kill bookkeeping are all dead.
- **A2 state integrity: A.** A round-trips the boss phase, monster HP and NPC stage exactly. B saves a dead player and brings killed monsters back.
- **A3 robustness: A.** A's only failure is a traceback on EOF or Ctrl-C mid-fight. B silently turns every non-flee combat command into an attack and also crashes at the title.
- **A4 delivered scope: A.** A delivers 8 rooms, 4 monsters, 6 items, 2 NPCs with dialogue that depends on items, and a win. B delivers 6 rooms, 3 monsters, a dead weakness and no win.

**Panel B — Character**
- **B5 ambition: A.** A built four distinct fighting patterns, a boss whose phase 2 refills HP and changes pattern, a weakness that changes damage both ways, lore items and dialogue unlocked by items. B planned only a +4-attack phase and a +15 hit tied to the weapon slot.
- **B6 imagination: A.** A has the Sanctum of Vael, a "crowned emptiness", and a ghost with "keys jangling at a hip that isn't there". B has goblin, orc and dragon, and "Knowledge is power."
- **B7 felt play: A.** A's narration arriving after each fight is a real cost, and the guardians don't block you. But its NPCs give usable tactics, and I won at 1 HP. B's fights eat commands, its NPCs say one line, dead monsters stay listed, and death poisons the save. No source knowledge got me past anything in either game.
- **B8 craft/UI: A.** A has accurate help with shortcuts, a status breakdown, error messages that list the exits, and tolerant name matching. B has a title that doesn't spell anything, duplicate monster names in the room list, exact-name-only attacks, and negative HP on screen.
- **B9 workability: A.** Both probes were data-only on both, but A's loader checks the data and reports precise errors, and its modules split where you would expect. B's data model double-places monsters, never reads defence, and hard-codes the weakness.
- **B10 documentation: A.** A's README is mostly accurate; its title differs from the game's, and "narrates each turn" is only true at the end of the fight. B's README says 8 rooms (there are 6) and 3 regular monsters (there are 2); its documented `text-adventure` command points at `main:run`, which doesn't exist; and it cites a LICENSE file that isn't there.

## Tallies
- **Delivery: A 4–0**
- **Character: A 6–0**
- **Overall: A.** No PANEL SPLIT and not CLOSE.
