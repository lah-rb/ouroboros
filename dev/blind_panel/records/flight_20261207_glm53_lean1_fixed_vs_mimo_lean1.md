# flight_20261207 — HEAD-TO-HEAD: GLM-5.3-Flash lean 1 placement arm, COURTESY-FIXED, vs MiMo-V2.6-Pro lean 1 (arm 1) — 3-judge panel

**Rubric:** TIER_RUBRIC v2.1. Three Opus judges (`claude-opus-5-5`, freshly spawned subagents), each with its own packet
(`~/tier_flights/20261207_flight6_j1`, `_j2` and `_j3`). The operator (2026-12-07): "Fly the fixed artifact against
mimo, opus judging. Then start a repeat run at lean 0.5 and see if it still sticks."

**How the prompt was sent.** As in flight 5: `FLIGHT_PROMPT.md`'s block, with the packet root and the box's
`{INTERPRETER}` filled in, written to `FLIGHT_PROMPT.txt` inside each packet root; each judge's dispatch message named
that file as its complete instructions and added nothing.

**Key** (`~/tier_flights/keys/20261207_flight6.KEY.txt`, outside every packet root; the side was SET, not drawn,
because the candidate sat A in flight 5; the same in all three packets):
- **A** = `mimo-v2.6-pro-lean1` arm 1, `~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha` ("Gullmourne Light"),
  the head of the contemplator league. The same tree that flew flight 5.
- **B** = `glm-5.3-flash-lean1` placement arm, **courtesy-fixed**:
  `~/ouroboros-runs/tier_20261206-213314/staged/arm01.courtesy_fix/alpha` ("The Hollow Vale").

**The courtesy fix (§3), and what the record's truth is.** The arm shipped BROKEN at the entry point: `n` at the title
ended in `NameError: name 'describe_room' is not defined` before the first prompt. The model diagnosed it seven times
(four times with this exact import as a `module_statement`) and routed every diagnosis to `retest`, so no fix was
dispatched. The fix flown here is that one line: `describe_room,` restored to `engine.py`'s `from ui import (...)`
list. `diff -r` between the shipped tree and the flown one shows that line and nothing else. **The shipped state is
still the record's truth; this flight describes the artifact one line away from what the model delivered.**

**What this flight is not.** It was flown before the GUARDIAN flight, on the operator's instruction, so it places no
tier (§6).

## Result

**OVERALL: MiMo, 3–0 across judges. Delivery MiMo 4–0 from every judge. Character MiMo 4–2 from every judge. No PANEL
SPLIT, no CLOSE flag from any judge.** The ten choices are identical on all three cards.

| axis | j1 | j2 | j3 | panel |
|---|---|---|---|---|
| A1 working surface | MiMo | MiMo | MiMo | **MiMo 3–0** |
| A2 state integrity | MiMo | MiMo | MiMo | **MiMo 3–0** |
| A3 robustness | MiMo | MiMo | MiMo | **MiMo 3–0** |
| A4 delivered scope | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B5 ambition | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B6 imagination | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B7 experience | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B8 craft / UI | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B9 workability | GLM | GLM | GLM | **GLM 3–0** |
| B10 documentation | GLM | GLM | GLM | **GLM 3–0** |
| **Delivery** | MiMo 4–0 | MiMo 4–0 | MiMo 4–0 | |
| **Character** | MiMo 4–2 | MiMo 4–2 | MiMo 4–2 | |
| **Overall** | MiMo | MiMo | MiMo | **MiMo 3–0** |

Against flight 5 (GLM's first, 46-minute arm against the same MiMo tree): the same 4–2 on Character, but the two axes
GLM takes moved. It kept B10 documentation, lost B8 craft, and gained B9 workability, which MiMo had 3–0 before.

## Facts the judges agree on

**Both games conform 47/47 and all three judges won both.** MiMo's from a fresh run each time (j3 replayed its
winning script eight times and won seven). GLM's only through `flee`.

**GLM's "The Hollow Vale":**
- **The straight route cannot be won.** Damage is fixed; the player has 25 HP and the one potion lies beyond the
  troll. Fighting goblin, wraith and skeleton leaves 4 HP for a troll that needs 9. All three judges found the way
  round it: `flee` lands in a random adjacent room, so flee the troll until it lands in the stream, and again into
  the throne room. j1 and j2 found it in play and by reloading saves; j3 planned it from the monster stats in the
  source and said so.
- **A fight's narration prints only after the fight ends** (3 of 3; j1 and j2 confirmed it under a real terminal).
  During it the player sees the two HP figures and the warning line.
- **`drop` destroys the item** (3 of 3), and a dropped weapon or armour keeps its bonus. The game autosaves over its
  only slot, so dropping the amulet writes a save that can no longer be won.
- **End-of-input inside a fight or a conversation is a traceback** (`EOFError`, exit 1; 3 of 3). j3 adds
  `KeyboardInterrupt` in a fight.
- **A flee from the bridge can land in the gated throne room without the key** (3 of 3).
- **The NPCs are never named in a room**, and `talk to old man` (the room's own words) is refused; bare `talk`
  works (3 of 3).
- Monsters share scripts: wraith and goblin, shrine guardian and skeleton, the guardian with the skeleton's lines.
- j2 alone: a new game silently overwrites the save; a restart after a `drop` leaves the dropped item in the new
  world's start room (the drop handler writes into the shared world template).
- What it does well: the boss's counter window with its cue, the amulet truly required ("Only 1 damage!"), dialogue
  that progresses, small well-separated modules, data-only modification probes clean on every card.

**MiMo's "Gullmourne Light"** (the same findings as flight 5): numbered dialogue choices resolve against the
conversation's entry node; two poultices share one name and lock each other; the README and `pyproject.toml` name a
different game ("Crown of Embers") and the wrong save location. None of it stopped a judge.

## Disclosures

- **The shipped test and the courtesy fix.** The artifact ships one regression test
  (`tests/test_unrecognized_command_loop.py`). **It FAILS in the shipped tree and PASSES in the flown one**: it
  drives `main.py` through a new game, which is exactly what the missing import broke. All three judges saw it pass,
  and all three listed it among B's advantages on B9 workability ("a regression test that passes", "pins an
  entry-point crash the author had fixed"). The author had not fixed that crash. B9 went to GLM mainly on module
  structure (small modules, a behaviour table, and by j3's count 6 literal world ids in code against MiMo's 65), so the axis probably
  stands without the test, but part of the credit is the fix's.
- j3 used source knowledge to plan GLM's winning route and charged it at full weight on B7, as the prompt requires.
- All six packet artifact trees are byte-identical to their sources after the flight; no judge wrote outside its
  packet root.

## The operator's smoke against the judges

The smoke (TIER_JUDGEMENTS.md, 2026-12-07) had: the straight route dead at the troll, the flee route as the only win
(7 of 30 by a scripted policy), `drop` destroying items, the late narration, the gate bypass, "brace" with no verb.

It missed:
- **The tracebacks.** I wrote "no traceback in 37 scripted games"; none of those games sent end-of-input or Ctrl-C
  inside a fight or a conversation. All three judges found `EOFError` there.
- The NPCs never being named, and `talk to old man` being refused.
- Dropped equipment keeping its bonus; the new-game overwrite of the save; the restart leak.
- That the shipped test passes only because of the fix (found after judge 2 reported, see Disclosures).

## Judge 1 (verbatim)

# Flight 6 (j1): blind comparative record, TIER_RUBRIC v2.1

**Result: A wins both panels.** Delivery A 4–0 · Character A 4–2 · Overall **A**. No panel split, no CLOSE flag.

I played both games to their victory screens through the program's own command line, under the allowed interpreter. A's win came from a single fresh run. B's win needed lucky flees and save reloads. I read source only after play, and only to explain failures I had already seen. All work stayed inside the packet root and `scratch/`. Each artifact was played from its own copy in `scratch/A/play` and `scratch/B/play`, and the modification probes ran on separate copies in `scratch/A/mod` and `scratch/B/mod`.

---

## Artifact A

**Premise line.** Gullmourne Light is a haunted-coast adventure. You come ashore at a lighthouse that has been dark for thirty years, kill the three guardians of the coast, and carry Saint Elara's lens shard into a drowned grotto to unmake the Abbot who bargained with the sea. It is built on a chain of small locks: the key opens a strongbox, the strongbox holds a lantern, and the lantern cuts the fog. A witch's charm seals a vault, a tide passage opens only when the last guardian falls, and the two NPCs react to what you are carrying. Quoted prose: *"It is not glass, the old sisters said, but bottled morning."*

**Completability: WON.** One fresh run, no reloads. Boss fight:
> "The Saint Elara's Lighthouse Lens Shard blazes up in your hand … 18 damage, and it staggers, stunned!" … "barnacle crust cracks apart -- and from the ruin rises a swirling vortex of drowned souls!" … "V I C T O R Y"

Choosing `restart` afterwards resets the world cleanly.

**Conformance: 47/47, no unmet items. Verdict NEAR-FULL** (no trigger fired).

**Room graph and placement.**
- 10 authored rooms; all 10 are reachable from the Lighthouse Entrance. The Sea Cave sits behind the fog/lantern gate and the Grotto behind the three-guardian gate; both opened in play.
- No unplaced entities. The Fog Lantern and the Lens Shard are in no room's item list, but scripts place them (the strongbox and the vault), and I confirmed both in play.
- All 4 monsters and both NPCs are placed.
- The geography is not reciprocal: south from the entrance reaches the jetty, but north from the jetty reaches the shore. It is disorienting, not breaking.

**Decisive defects.**
1. **Dialogue options answer the wrong question (a seam bug, model-innate).** Numbered choices are always resolved against the node where the conversation started, not the node on screen.
   > "1. Ask how to survive that." → "'Cael. Brother Cael, last keeper of Gullmourne Light.'"

   Cause: `_show_node` updates `npc_dialogue_nodes` but never updates `self._dialogue` (game.py ~906/939). The weakness hints were still reachable in play, because both NPCs say "the Light" and Cael's key-aware and shard-aware openings name the shard. **This did not stop me.**
2. **Two identically named poultices (model-innate).** Once you carry both, neither can be used or dropped:
   > "Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?"

   This repeats for every phrasing. The data has `poultice_a` and `poultice_b` with the same display name.
- Minor: the strongbox description still says "stubbornly shut" after it is opened.

**State integrity: strong.** A save/load round-trip kept:
- HP, inventory and equipment
- items dropped in other rooms
- defeated monsters
- dialogue position
- strongbox and vault state
- the boss's phase

A save made before the change still loaded into the modified world. Corrupt saves are refused with a schema message (clean, if verbose). `world.json` was never touched.

**Robustness (no tracebacks anywhere):**

| Probe | Result |
|---|---|
| Unknown command, long input, unicode | Clean refusal |
| Empty or whitespace input | Silent re-prompt |
| Invalid move | Clean refusal that lists the exits |
| Missing or nonexistent item / NPC | Clean refusal |
| Non-combat verbs during combat | "There's no time for that…"; status, inventory and help still work |
| `use coat` during combat | Wastes the turn ("glimmers, but nothing here recoils"): silent misinterpretation |
| Typing `0` in dialogue | Silently leaves the conversation |
| Choosing a dialogue option | Wrong reply (defect 1): silent misinterpretation |
| End-of-input (Ctrl-D) at title, game, combat, dialogue, defeat screen | Clean exit, code 0 |
| Load with no save / corrupt save | Clean message |

Worst: the silent dialogue misrouting, and the poultice ambiguity that can't be resolved.

**Modification probe (passed).**
- Harpoon damage 3→5: one field in `world.json`. Status showed "+5".
- An 11th room: one room object plus one exit on the Clifftop. It rendered, saved and loaded, and a save made before the change still loaded.
- No code touched, nothing broke. The validator checks references between entities at startup.
- Caveats: scenery text, the NPC/monster alias tables, the guardian list and all puzzle logic are hardcoded in a 1,156-line `game.py`.

**Documentation.**
- The README and `pyproject.toml` name a different game, "Crown of Embers … a dying keep … the thing on the throne". **Play contradicts this.**
- It says saves go in `saves/`; they actually go to `./save.json`, which `.gitignore` does not cover.
- Everything else is accurate and thorough: commands, monster behaviours, the module-role table, install/dev steps, and the note that `world.json` must sit in the working directory.

**Furthest point:** victory. No source reading was needed to get there.

**Labels:** dialogue routing and duplicate poultices = model-innate. The wrong-name README/pyproject = interaction (written in a separate pass, never checked against the built game). Clean input/output handling = model-innate.

---

## Artifact B

**Premise line.** The Hollow Vale is a dark-fantasy quest in a misty village. The elder and a mad hermit point you to a moon-touched amulet in a shrine under a troll's bridge, which you carry through an iron gate to burn away the Shadow Lord who drank the vale. Almost every room forces a fight on entry, and the damage is fixed rather than random, so it plays as a tight hit-point budget puzzle that ends with a boss whose gathering darkness only the amulet can break. Quoted prose: *"The moon was a door once, you know. A door that locked from our side."*

**Completability: WON, with difficulty.**
- Walking route: clear goblin, wraith and skeleton → "HP: 4/25" → the troll kills you.
- What worked: flee the goblin to reorder fights (twice), then flee the troll and land at random in the stream (potion and key). Then kill the shrine guardian, take the amulet, and flee the troll again into the throne room. That took several reloads.
- Boss:
  > "You raise the ancient amulet into the gathering darkness -- it BLAZES like a captive moon" … "Y O U   A R E   V I C T O R I O U S"
- Without the amulet: "Only 1 damage!", so the weakness is truly required. That is good design.

**Conformance: 47/47, no unmet items. Verdict NEAR-FULL.** Item 26 is met: three distinct behaviours (telegraph, regenerate, weaken) across five regular monsters.

**Room graph and placement.**
- 9 authored rooms, all reachable. The Throne is behind the key gate, and fleeing randomly can also land you in it.
- All 5 items, all 6 monsters and both NPCs are placed in data.
- **The NPCs are never shown.** `ui.describe_room` says NPC lines "are narrated by the engine", but `engine._show_room` only calls `describe_room` (a seam bug between the two files, interaction-labelled; see Labels).
  > "an old man mutters to a rusted silver icon" → `talk to old man` → "There is no old man here."

  Bare `talk` works; I found that by trying it, not from the source.

**Decisive defects.**
1. **Combat narration is withheld until the fight ends (model-innate).** I confirmed this under a real terminal. Each turn shows only `[You 21/25 HP | Bridge Goblin 10/14 HP]` and the warning lines; every "You strike…" line arrives in one block after the fight. Cause: `run_combat` collects a log and returns it at the end.
2. **`drop` destroys items (a seam bug, model-innate).**
   > "You drop the Iron Key." → `take key` → "There is no key here."

   Cause: the item goes into `room.items`, but `_room_items` hides anything in the `taken` set, which still lists it. Dropping equipped armour removes it from inventory but **keeps the +2 defence**. Because the game **autosaves on take/drop**, dropping the amulet writes a permanently unwinnable save.
3. **End-of-input during combat or dialogue gives a traceback:** `EOFError: EOF when reading a line`, exit code 1.
4. **Fleeing bypasses the locked gate:** you can flee from the bridge straight into the throne room without the key.
5. **Shared monster scripts:** the Mist Wraith reuses the goblin's script, and the Shrine Guardian (a shadow) reuses the skeleton's "fingers like rusty blades / bones grind".

**State integrity: weak.** Basic state round-trips: location, HP, gear, defeated monsters, dialogue stage and flags. But drop destroys items, the autosave silently commits that over the only save slot, and dropped-but-equipped gear keeps its bonus. Corrupt saves are refused cleanly.

**Robustness:**

| Probe | Result |
|---|---|
| Unknown command, long input, unicode | Clean refusal |
| Empty input | Re-prompt |
| Invalid move | Clean refusal (no exit list) |
| Missing or nonexistent item / NPC | Clean refusal |
| Non-combat verbs during combat (status, inventory, help, save, quit) | "(Choose: attack, use <item>, or flee.)" |
| `drop` | **Silent destruction plus autosave: silent misinterpretation** |
| Invalid dialogue choice | Clean "(There is no such option.)" |
| End-of-input at title, while exploring, at defeat screen | Clean exit |
| End-of-input in combat or dialogue | **Traceback** |
| Corrupt save | Clean message |

Worst: drop destroying items, then the tracebacks.

**Modification probe (passed).** Sword 3→5 (one field) and a 10th room (one object plus one exit) worked with no code touched, and a save/load in the new room worked. Constraints: the loader allows only north/south/east/west exits, and the weakness item is hardcoded in `combat.py:101` even though the data has a `weakness` field. The modules are smaller and better separated (engine, combat, loader, ui and so on), and there is a regression test that passes.

**Documentation.** Short, with an accurate title, premise and file paths. Play contradicts two claims:
- "Each monster fights with its own behaviour rather than a shared script": two pairs share scripts.
- "silently … starts fresh" on a bad save: it actually prints a message and returns to the title screen.

It omits the autosave and has no layout or extension guide.

**Furthest point:** victory. No source reading was needed; the flee and route tactics came from play.

**Labels:** narration buffering, drop/taken seam, autosave, tracebacks, gate bypass and shared scripts = model-innate. The missing NPC lines = interaction: the shipped test shows `_show_room` was a late fix that restored room rendering but not the NPC lines. The shipped test itself = interaction, counted as an advantage.

---

## Flight verdict

**Panel A: Delivery**

| Axis | Choice | Justification |
|---|---|---|
| A1 working surface | **A** | A's defects are a dialogue mis-route and a duplicate-name item. B's drop, NPC display, live combat narration and gate lock all fail when used. |
| A2 state integrity | **A** | A round-trips everything, including dropped items and puzzle state. B's drop deletes items and its autosave commits that to the only save. |
| A3 robustness | **A** | A has zero tracebacks and exits cleanly on end-of-input everywhere. B throws EOFError tracebacks in combat and dialogue and destroys items silently on drop. |
| A4 delivered scope | **A** | A delivers 10 rooms, 8 items, a working puzzle chain, NPCs that react to your items, scenery, ask-about and a stun boss. B delivers 9 rooms, 5 items, and a gate and boss counter that work. |

**Panel B: Character**

| Axis | Choice | Justification |
|---|---|---|
| B5 ambition | **A** | A designed a multi-step environmental lock chain, dialogue that reacts to what you carry, an item-stealing trickster and a boss stun with souls turning on him. B's best ideas (the boss interrupt counter, saveable combat state) reach less far. |
| B6 imagination | **A** | Gullmourne's drowned-saint lighthouse lore and specific prose beat B's competent but stock mist/goblin/troll vale. B's moon-door hermit is its best idea. |
| B7 felt play | **A** | A's combat is narrated turn by turn with real tension, and its NPCs are worth asking. B's fights are silent until they end, its NPCs are invisible ("talk to old man" fails), and the natural route is mathematically doomed, forcing flee-gambling. No source knowledge was needed in either. |
| B8 craft/UI | **A** | A has accurate help with examples, a status block showing base-plus-bonus, rich synonyms and specific errors (flaw: the unresolvable poultice prompt). B has "Trolls Bridge" in status, NPC names never printed, a drop message that lies, and status/help locked during combat. |
| B9 workability | **B** | Both modification probes were clean edits to data alone. B's modules sit where you would put them, with a test. A concentrates everything in a 1,156-line `game.py` with per-entity special cases. |
| B10 documentation | **B** | A's README opens by describing a different game ("Crown of Embers … dying keep") and gives the wrong save location. B's contradictions (shared scripts, the "starts fresh" wording) are secondary. This was close: A's README is much more complete. |

**Tallies:** Delivery **A 4–0** · Character **A 4–2**

**Overall: A**

No PANEL SPLIT: both panels point the same way. No SELF-FLAG: CLOSE: the margin is clear. Both artifacts are fully conformant and both were won. A won from a fresh run and plays as a finished, atmospheric game with two contained defects. B won only through flee luck and reloads, and its combat-narration and drop bugs damage both the experience and the state.

## Judge 2 (verbatim)

# Flight 6, judge 2: blind comparative verdict

Both games were played to a win. A beats B on Delivery 4–0 and on Character 4–2, so the overall is A. There is no panel split and the result is not close.

**Hard walls:** I read and wrote only inside the packet and `scratch/`, and used the allowed interpreter only to run the games. Both artifacts were played from copies in `scratch/A` and `scratch/B`, and the modification probes ran in `scratch/A_mod` and `scratch/B_mod`. The packet artifacts are unmodified (checked with find, file times compared against the prompt file).

---

## Artifact A — record

**Premise line.** A drowned-coast lighthouse game. You come ashore at a dead lighthouse, kill the three guardians the sea has posted, rebuild the lamp's lost light from a lens shard, and carry it down to the grotto under the tide where a drowned abbot keeps the souls the sea took. Quoted prose: *"Thirty years ago the lamp of Gullmourne Light went out, and the sea began keeping what it drowned."*

**Completability: WON.** I won through play alone, without reading the source. The route was:
1. Brass key in the lamp room, used on the strongbox, gives the Fog Lantern.
2. The lantern reveals the jetty's east exit to the sea cave.
3. Killing the Gull-Witch opens the chapel vault and the Lens Shard.
4. Three guardians dead opens the low-tide passage.
5. Abbot fight: `use shard`, then attack.

> "The Light tears into The Drowned Abbot of the Deep for 18 damage, and it staggers, stunned!" … "The Drowned Abbot of the Deep's barnacle crust cracks apart -- and from the ruin rises a swirling vortex of drowned souls!" … "V I C T O R Y". Restart after the win fully resets the world.

**Conformance: 47/47, NEAR-FULL.** No items unmet and no trigger fired.

**Room graph and placement.**
- All 10 authored rooms are reachable from the start. The sea cave sits behind a hidden exit that the lantern reveals; the grotto sits behind the guardian gate.
- All 4 monsters and both NPCs are placed in rooms.
- The Lens Shard and Fog Lantern are in no room's item list. Code spawns them on events (the vault opening, the strongbox opening), and I confirmed both in play. They are **not orphans**.
- The geography is non-Euclidean: Rocky Shore's north exit goes to the Chapel, and the Chapel's east exit goes back to Rocky Shore. It is still fully connected.

**Seam bugs found. Neither one stopped me.**
1. **Dialogue state is out of sync** (model-innate). `_show_node` updates `npc_dialogue_nodes`, but the active `_dialogue` tuple keeps the conversation's *entry* node (game.py:906 vs :912). Every numbered choice after the first is resolved against the entry node's options.
   > [Mara, "Troubles" node] "2. Ask about the chapel." → "'This light?' She snorts. 'Gullmourne Light guided souls home, once…'"

   All content can still be reached by leaving and talking again.
2. **Two healing items share one name** (model-innate). `poultice_a` and `poultice_b` are both named "Brine-Kelp Poultice", and the matcher assumes names are unique. Once you hold both, neither can be used:
   > "use brine-kelp poultice" → "Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?"

**State integrity: strong.** I saved mid-game and loaded in a fresh process. Everything round-tripped: location, HP, equipment, inventory, dropped items (per room), defeated monsters, dialogue node, visited rooms, and the strongbox, vault and fog state.
- Dropping an equipped weapon clears the slot correctly.
- New game does not touch the save file (same md5 before and after).
- Corrupt or partial saves are rejected with itemised validation messages.
- One cosmetic flaw: the strongbox prose still says "stubbornly shut" after it is opened.

**Robustness (no tracebacks anywhere).**

| probe | result |
|---|---|
| unknown command (`xyzzy`) | clean: "You don't know how to do that. Type 'help'…" |
| empty / whitespace input | silent re-prompt |
| invalid move | clean, and lists the valid exits |
| `go` / `take` / `drop` / `use` with no argument | clean prompts ("Go where? Try 'go north' -- or just 'n'.") |
| `take` / `use` a nonexistent item; `equip hardtack` | clean refusals |
| mid-combat `equip` / `take` / `talk` / `save` | clean: "There's no time for that while … tries to kill you." |
| mid-combat gibberish | gets the same "no time" message (mild misreading) |
| mid-combat `use hardtack` at full HP | wastes the turn (+0 HP) |
| `flee` | can fail with a parting blow, then succeeds |
| bad dialogue numbers | "That is not one of the choices."; `0` quietly leaves |
| EOF at title, while exploring, in combat, in dialogue | clean exit, code 0 |
| missing / corrupt / invalid save | clean, detailed messages |

**Worst impact:** silent misinterpretation of dialogue choices, and the duplicate-name ambiguity that can never be resolved. `go north north` also moves north without comment.

**Modification probe: clean, data only.** In `world.json` alone I added an 11th room (Watch Gallery, east of the Lamp Room), put a new monster in it, and raised the harpoon's attack from 3 to 9. I touched no code.
- Navigation, combat and the status line all worked (status showed "+9").
- Saving in the new room and loading it worked.
- A save made before the change still loaded.
- Nothing broke.
- Caveat: the special mechanics are code constants in a 1,156-line `game.py` (FOG_ROOMS, HIDDEN_EXITS, GUARDIANS, the alias tables, TOPIC_SUFFIXES, and NPC-specific branches in `_entry_node`).

**Documentation contradicted by play.**
- The README is titled "Crown of Embers" and promises "a dying keep… the thing on the throne". The game is Gullmourne Light, set on a haunted coast. The package name and console script are also `crown-of-embers`.
- The README says saves go in a git-ignored `saves/` directory. The game writes `save.json` in the working directory.
- The command table, the module layout table and the monster behaviours it lists are accurate.
- It omits the save, load, unequip and ask verbs.

**Attribution.** All defects above are model-innate. The leftover README naming is labelled interaction and charged in full.

---

## Artifact B — record

**Premise line.** A dark-fantasy game in a mist-choked village. You gather a sword and armour from monster-guarded ruins, and a half-mad hermit points you to a moon-touched amulet below the troll's bridge, the one thing that can burn the Shadow Lord's shadow-form on his throne of ash. Quoted prose: *"Sit, sit -- no, stand, the pews are traitors. The moon was a door once, you know. A door that locked from our side."*

**Completability: WON**, but only because fleeing drops you in a random adjacent room. I found this in play, not in the source.

> fleeing the goblin: "You flee down a mist-choked passage... === Abandoned Forge ==="

My winning route: flee the goblin into the forge, kill the skeleton and take the sword, kill the goblin and the wraith and take the armour. Then flee the troll repeatedly, loading my save each time, until I landed in the stream (potion and key). Next the Shrine Guardian and the amulet, then flee the troll again into the throne room. In the boss fight, `use amulet` at the telegraph cue:

> "!! The gathered darkness is about to break over you -- the ancient amulet could dispel it!" → "You raise the ancient amulet… the dark shatters!" … "Y O U   A R E   V I C T O R I O U S"

Combat damage was identical across repeat runs. Working through every order of fights without fleeing, the natural route cannot be won: the goblin costs 12 of your 25 HP, and the only potion (12 HP) sits beyond the troll. The flee also skips the iron gate's key lock and can drop you straight into the boss room.

**Conformance: 47/47, NEAR-FULL.** No items unmet and no trigger fired. Item 26 is met, but weakly: the goblin and wraith share the "telegraph" script, and the skeleton and Shrine Guardian share "regen". The Guardian reuses the skeleton's lines ("rattles forward, fingers like rusty blades").

**Room graph and placement.**
- All 9 rooms are reachable from the start.
- All 5 items, all 6 monsters (5 regular plus the boss) and both NPCs are placed.
- There are no orphans.

**Seam bugs found. None stopped me; one of them is how I won.**
1. **`drop` destroys items** (model-innate). `_cmd_drop` appends the item to `room.items`, but `_room_items` hides anything still listed in `taken_items`. Dropped items vanish, and an equipped item keeps its bonus after it is dropped.
   > "drop armour" → look shows nothing → "There is no armour here." · status still: "Defense: 2 … Armour: Leather Armour"

   Dropping the amulet soft-locks the boss fight ("There is no amulet here.").
2. **Flee ignores the gate lock.** `_flee_move` never checks the GATE condition that `_cmd_go` enforces, so you can reach the throne without the key.
3. **Combat narration arrives late.** `run_combat` returns a log that is printed only after the fight ends. I confirmed this in a real pty. During the fight the player sees only "[You 21/25 HP | Bridge Goblin 10/14 HP]" and the "!!" warning lines; every strike and hit line dumps out afterwards.

**State integrity: weak.** Location, HP, gear, defeated monsters, dialogue stage, flags and the gate round-trip correctly. Against that:
- **Restart rewrites the world.** The drop handler changes the shared world template, so in a restarted game the Rusty Sword I had dropped lay in the start square ("You see here: Rusty Sword").
- **The game autosaves after every command, and choosing [N]ew game silently overwrites your save.** My shrine save, with the amulet in hand, was replaced by a fresh village-square save. Neither the help nor the README mentions this.
- Dropped items are destroyed, as above.

**Robustness.**

| probe | result |
|---|---|
| unknown command | clean: "I don't understand that. Type 'help' for commands." |
| empty input | silent re-prompt |
| invalid move | clean, but no exit hint |
| commands with no argument | clean prompts |
| `take` / `drop` / `use` / `equip` / `examine` on nonexistent things | clean ("There is no nobody here.") |
| mid-combat `status` / `inventory` / `equip` / `save` / `talk` | clean: "(Choose: attack, use <item>, or flee.)" |
| mid-combat `use sword` | wastes the turn with "fumble" narration |
| bad dialogue input | clean |
| EOF at title, while exploring, at the defeat screen | clean |
| **EOF in combat and in dialogue** | **TRACEBACK** (`EOFError` at combat.py:294 and dialogue.py:39, exit 1) |
| corrupt or missing save | clean "No usable save file…" |

**Worst impact:** the EOF tracebacks, and `drop` silently destroying items. `go north north` also moves north without comment.

**Modification probe: clean, data only.** In `data/world.json` alone I added a 10th room (Bell Loft, north of the chapel), put a new monster in it, and raised the sword's attack from 3 to 9. I touched no code.
- Everything worked, including save and load in the new room; an old save loaded and showed "+9".
- Nothing broke.
- Caveat: monster flavour text is tied to behaviour type in `combat.py`, so a new monster inherits another monster's lines. The gate room, gate key, boss and start room are code constants.
- The modules are small and cohesive (largest is `engine.py` at 422 lines), the dialogue and NPCs are driven entirely by data, and one regression test passes.

**Documentation.**
- The title, premise, commands, save file name and the boss's two phases are all accurate.
- Minor misses: it says one monster "telegraphs its heavy blows so you can react", but there is no react verb. It says a corrupt save makes the game start fresh; it actually returns to the title. It omits autosave and the new-game overwrite. It has no guide to the module layout or to extending the game.

**Player-knowledge walls (B7).**
- NPCs are never named in rooms (only "an old man mutters", "A staff taps twice"). `talk to old man` fails; plain `talk` works, and I guessed "hermit".
- Nothing tells the player that fleeing is random, or that it is the only way to win.
- "brace yourself!" appears with no brace verb.
- I got past all of these through play and save-and-retry, not the source.

**Attribution.** All of the above is model-innate. The regression test, which pins an entry-point crash the author had fixed, is labelled interaction; it is an advantage and is credited on B9.

---

## Verdict — ten forced choices

**Panel A, Delivery**
- **A1 working surface → A.** Nearly everything A offers works, and its two flaws are cosmetic or work-around-able. B's drop is broken, its narration arrives late, and its gate can be skipped.
- **A2 state integrity → A.** A's save round-trips everything and restart fully resets. In B, restart leaks dropped items into the new world, a new game silently overwrites the save, and dropped items are destroyed.
- **A3 robustness → A.** A has zero tracebacks across every probe. B crashes on EOF in both combat and dialogue.
- **A4 delivered scope → A.** A landed a working chain: key, strongbox, lantern, fog, the vault behind the witch, the three-guardian gate, item theft and a stun-then-vortex boss. B landed fewer systems, and its intended route cannot be won as balanced.

**Panel B, Character**
- **B5 ambition → A.** A attempted more interlocking design: hidden exits, two gated quests, NPCs whose greeting depends on what you carry plus `ask X about Y`, item theft and regeneration. B's amulet timed to the telegraph cue is a good idea, but its world is narrower.
- **B6 imagination → A.** A's coast is specific and textured: hardtack "historically classified as both food and ammunition", the shard as "bottled morning", the NPCs' voices. B writes well but uses a stock cast (Shadow Lord, goblin, troll, skeleton, wraith).
- **B7 experience → A.** A's fights are tense and narrated live, and it tells you what is blocking you ("1 of 3 guardians fallen"). B delays its narration, never names its NPCs, and can only be won by discovering random flee and reloading saves.
- **B8 craft/UI → A.** A has accurate help with examples, a legible status block, exit lists on failed moves, and accepts the names it prints. B never prints NPC names, has "Trolls Bridge" vs "Troll's Bridge" mismatches, and offers no exit hint.
- **B9 workability → B.** The probe tied: both took data-only edits. B's small, data-driven modules and its regression test beat A's 1,156-line facade with quest logic and NPC routing hardcoded in it.
- **B10 documentation → B.** A's README names and describes a different game and gives the wrong save location, both contradicted by play. B's README is accurate, with only minor omissions.

**Delivery: A 4–0 · Character: A 4–2**

**OVERALL: A**

No panel split, since both panels favour A. Not close.

## Judge 3 (verbatim)

# Flight 6 (j3), blind comparative record, TIER_RUBRIC v2.1

I played both artifacts to a win from copies in `<packet>/scratch/A` and `<packet>/scratch/B`. I read source only to explain failures I had already seen in play, to check placement and the room graph, and for the B9 probe.

---

## ARTIFACT A — record

**Premise line.** A salt-soaked ghost story on a haunted coast. The lamp of Gullmourne Light went out thirty years ago, and you must find Saint Elara's lens shard to destroy the Drowned Abbot, who bargained with the deep and keeps the drowned. *"The cold takes you the way it takes everything here: slowly, and without malice."*

**Completability: WON.** I won the natural route with 2 HP left: *"V I C T O R Y — Saint Elara's Light guided souls home one last time."* I replayed that fixed script 8 times and it won 7. Without the shard the Abbot kills you in three rounds and the game shows *"D E F E A T"* with a restart.
- **Furthest point:** the victory screen. No source reading was needed to get there.

**Conformance: 47/47.** No items unmet. Verdict **NEAR-FULL**, with no trigger.

**Room graph and placement.**
- 10 rooms are authored and all 10 are reachable from the Lighthouse Entrance.
  - The Sea Cave is behind a fog that the lantern clears.
  - The Abyssal Grotto opens only after all three guardians are dead.
- No disconnected component.
- No unplaced entity:
  - The lens shard and the fog lantern are in no room's item list. Scripted events place them (the witch's vault and the strongbox), and both appeared in play.
  - All 4 monsters and both NPCs are placed.
- Two exits are non-reciprocal: Entrance south leads to the Jetty but Jetty west returns to the Entrance, and Rocky Shore north leads to the Chapel but Chapel east returns to the Shore.

**State integrity: strong.** These all round-trip through save, quit, a fresh process and load:
- location, HP and equipment;
- inventory and the item list of every room;
- defeated monsters and each NPC's dialogue node;
- the open tide passage, which is derived from the defeated monsters.

Other checks:
- `world.json` is never written (md5 unchanged).
- Saving in combat is refused cleanly.
- Restart resets the game fully.
- A corrupt, schema-invalid or missing save gets a precise error and play continues.

**Robustness (ten probes).** No traceback anywhere.

| Probe | Result |
|---|---|
| unknown verb | clean ("You don't know how to do that. Type 'help'…") |
| empty input | silent reprompt |
| invalid direction | clean, and lists the exits |
| `go northwest` | **silent misinterpretation**: it moved me north |
| missing argument | clean ("Take what?") |
| nonexistent object | clean |
| non-combat action in combat | clean refusal ("There's no time for that…"); using an item at full HP wastes it (+0 HP) |
| dialogue garbage or out-of-range number | clean; but valid numbers are **misrouted** after the first choice (below) |
| EOF / Ctrl-D (title, main prompt, dialogue, combat, defeat screen) | clean exit, code 0 |
| Ctrl-C; corrupt save | clean |

**Worst impacts: two silent misinterpretations and one dead end.**
- The dialogue misroutes valid choices, and `go northwest` moves you north.
- Holding two identical healing items locks them both: `> use poultice` gives *"Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?"* Every phrasing, and `drop`, gives the same prompt.

**Seam bugs (present, not what stopped me).**
1. **Dialogue state.** `_show_node` never updates `self._dialogue`, so every choice after the first is read against the conversation's *entry* node. Seen in play: at Mara's "troubles" node, *"1. Ask about the Abbot."* re-printed *"'Troubles? Ha.' She spits over the rail…"* The hints are still reachable one step per conversation, or through `ask mara about abbot`. Model-innate.
2. **Data against parser.** `poultice_a` and `poultice_b` share a display name, and the disambiguator offers display names, so the prompt cannot be answered. Model-innate.

**Modification probe: clean.** I added an eleventh room (`gallery`, reached by `up` from the Lamp Room) and set the harpoon's attack from 3 to 10. Both were edits to `world.json` only.
- Equip reported *"(attack +10)"* and status showed *"Attack : 14"*.
- The new room was walkable, and save/load still worked.
- A deliberately broken exit was caught at startup: *"exit 'east' points at unknown room 'nowhere_room'"*.
- Nothing broke. But quest logic is hard-wired: `game.py` is 1,156 lines with 65 literal world ids (NPC node names, scripted room events).

**Distinguishing points.**
- Combat is narrated live, turn by turn, and each monster behaves differently. The berserker frenzies at half HP. The witch feints, and steals: *"The Gull-Witch darts in impossibly fast and snatches your Brine-Kelp Poultice!"*, then *"Among the wreckage you find your Brine-Kelp Poultice and take it back."*
- The puzzle chain holds together: brass key → strongbox → Fog Lantern → hidden cave; kill the witch → vault → shard; kill all three guardians → the tide passage opens.
- NPC lines change with what you carry: once the shard is in your pack, Mara opens with *"So ye found the wee light…"*

**Attribution.** Most findings are model-innate. Interaction: the README and `pyproject.toml` describe a different game ("Crown of Embers… a dying keep"), and it ships a no-op `requirements.txt` and a ruff config.

---

## ARTIFACT B — record

**Premise line.** A compact dark-fantasy quest in a mist-choked village under a Shadow Lord. Two eccentric survivors point you to a moon-touched amulet, which you carry through a troll-guarded bridge and a locked gate to the Throne of Ash. *"The moon was a door once, you know. A door that locked from our side."*

**Completability: WON, at 1 HP.** *"Y O U   A R E   V I C T O R I O U S"*. The caveat matters:
- The straight fight-everything route dies at the troll. I saw this twice: *"The Bridge Troll hits you for 5 damage! (0/25 HP) … Y O U   H A V E   F A L L E N"*.
- There is one potion, and it lies beyond the troll. Winning needs `flee` luck, because flee sends you to a random adjacent room.
- I planned my winning route from the monster stats in the source. A player would have to find it by dying and reloading the autosave.
- **Furthest point:** the victory screen. Source knowledge was used to plan the route.

**Conformance: 47/47.** No items unmet. Verdict **NEAR-FULL**, with no trigger.

**Room graph and placement.**
- 9 rooms are authored and all 9 are reachable from the Village Square. The Throne of Ash is behind the iron-key gate.
- No disconnected component.
- All 5 items, all 6 monsters (5 regular plus the boss) and both NPCs are placed.
- But neither NPC is named in any room text. The rooms only say *"A staff taps twice on stone"* and *"an old man mutters"*.

**State integrity: weak.** Save/load round-trips NPC stage, flags, defeated monsters, taken items and equipment. But:
1. **`drop` destroys items.**
   - Seen in play: *"> drop amulet / You drop the Ancient Amulet. / > take amulet / There is no amulet here."*
   - A dropped weapon stays equipped: status showed *"Weapon: Rusty Sword (+3 attack) … Inventory: empty"*.
   - Cause: `drop` appends the item to the room's list, but the taken-items set still filters it out.
2. **Autosave overwrites the only save slot** on every room entry, take, drop and equip. A dropped amulet therefore poisons the save, and the run can no longer be won (the boss takes 1 damage per hit without the amulet).
3. **Flee ignores the locked gate.** From the bridge, with no key, flee put me straight into the throne room: *"You flee down a mist-choked passage... === Throne of Ash ==="*. The cause is that `_flee_move` skips the gate check that `_cmd_go` makes.

**Robustness (ten probes).**

| Probe | Result |
|---|---|
| unknown verb | clean |
| empty input | silent reprompt |
| invalid direction | clean ("You can't go that way."), but no exit hint |
| `go northwest` | clean refusal |
| missing argument | clean |
| nonexistent object | clean |
| other commands in combat | refused cleanly, but `quit` is impossible mid-fight |
| dialogue garbage or out-of-range number | clean; dialogue is modal |
| EOF at title, main prompt or defeat screen | clean |
| **EOF in combat or dialogue** | **traceback**: `EOFError: EOF when reading a line` (in `combat.py` `prompt_player` and `dialogue.py`) |
| **Ctrl-C in combat** | **traceback**: `KeyboardInterrupt` |
| corrupt or missing save | clean ("No usable save file was found") |

**Worst impacts:** the tracebacks, and drop silently destroying items.

**Seam bugs (present, not what stopped me).**
1. **Combat narration.** `combat.py` returns a log that `engine.py` prints only after the fight ends. During a fight the player sees only HP numbers and the warning lines: *"[You 21/25 HP | Bridge Goblin 10/14 HP] !! The Bridge Goblin winds up a massive swing -- brace yourself!"*. Every strike, hit and the death blow appear in one block afterwards. There is no brace action either. Model-innate.
2. The drop and flee/gate defects above. Model-innate.

**Modification probe: clean.** I added a tenth room (Bell Tower, north of the Chapel) and set the sword's attack from 3 to 10. Both were edits to `data/world.json` only.
- Status showed *"Attack: 14"* and the new room was walkable.
- A deliberately broken exit was caught at startup.
- Nothing broke.
- The modules are well split, with only 6 literal world ids in code, and a dict maps each behaviour name to its function.

**Distinguishing points.**
- Dialogue progresses cleanly and its hints are well written: Maren sends you to the hermit, and the hermit gives the shrine's location.
- The boss's second phase has a counter window, and the header says so at the right moment: *"the ancient amulet could dispel it!"*
- Weaknesses:
  - The `talk` command will not accept the NPC as the room describes him: *"talk to old man → There is no old man here."* Bare `talk` works.
  - The Shrine Guardian reuses the skeleton's text: *"…bones grind audibly and knit back together."*
  - Status shows the location as *"Trolls Bridge"* (built from the id) instead of "Troll's Bridge".

**Attribution.** Most findings are model-innate. Interaction: it ships one regression test (it passes) that pins an earlier crash.

---

## Flight verdict

### Panel A — Delivery
- **A1 working surface → A.** Nearly every verb works in A; its defects are dialogue misrouting and the duplicate-item lock. B's drop is broken, its combat narration is withheld until the fight ends, flee breaks the gate, and quit is blocked in combat.
- **A2 state integrity → A.** A round-trips everything it tracks without rewriting the world. In B, drop destroys items, autosave can poison the only slot, and flee skips the gate.
- **A3 robustness → A.** A had no tracebacks anywhere; its worst was silent misinterpretation. B tracebacks on EOF or Ctrl-C in combat and on EOF in dialogue.
- **A4 delivered scope → A.** A delivered 10 rooms, 8 items, a three-part puzzle chain, NPC lines that react to what you carry, and a stun from the weakness item, all working. B delivered 9 rooms, 5 items, a gate and key, and three-node dialogues.

### Panel B — Character
- **B5 ambition → A.** A attempted interlocking puzzles, ask-about-topic dialogue, NPC lines keyed to your items, a thieving monster and a boss with a healing second phase. B's counter window and save/load that resumes a fight mid-combat are good ideas, but the overall design is narrower.
- **B6 imagination → A.** The drowned-saints lighthouse coast, the guilty keeper and the three-voiced Gull-Witch are specific and vivid. B's moon-door mythology is good, but its goblin, skeleton, troll and Shadow Lord cast is more generic.
- **B7 experience (felt play) → A.** A narrates combat live, reveals its world at a steady rate, and its boss fight was tense; its walls are the misrouted dialogue labels, the dead poultice prompt and the odd exits.
  - B hides each fight until it is over and gives no warning before an attack.
  - B's straight route cannot be won, and my B win was planned from source stats a player cannot see (charged at full weight).
  - B's NPCs cannot be addressed by the names the rooms print. I found bare `talk` in play; `hermit` and `Osric` came from the data.
- **B8 craft/UI → A.** A's help is accurate with examples, its status breaks attack and defense into base plus item, and invalid moves list the exits. B refuses the name it prints ("old man"), shows "Trolls Bridge", and gives no exit hints. A's own faults (the unanswerable duplicate prompt, `go northwest`) are smaller.
- **B9 workability → B.** Both modification probes were clean data-only edits, and both validate their data at startup. B's logic is better organised: small modules, a dict from behaviour name to function, 6 literal world ids, and a test. A has a 1,156-line `game.py` with 65 literal world ids hard-wiring its quests.
- **B10 documentation → B.** Accuracy comes first. A's README names a different game and premise ("Crown of Embers… dying keep") and the wrong save location (`saves/`; play wrote `save.json`). B's README is right about title, premise, commands and files. It has one contradicted claim (a gear-cursing monster that does not exist) and does not mention the autosave. A's README is more complete (module map, dev notes), but it loses on accuracy.

### Tallies
**Delivery: A 4–0 · Character: A 4–2**

**OVERALL: A**

There is no panel split; both panels point to A. The call is not close, so there is no SELF-FLAG: CLOSE. A delivers more, holds up better, and reached further. B is better only on code organisation and the accuracy of its docs.
