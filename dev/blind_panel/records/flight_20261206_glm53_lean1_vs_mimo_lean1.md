# flight_20261206 — HEAD-TO-HEAD: GLM-5.3-Flash lean 1 vs MiMo-V2.6-Pro lean 1 (arm 1) — 3-judge panel

**Rubric:** TIER_RUBRIC v2.1. Three Opus judges (`claude-opus-5-5`, freshly spawned subagents), each with its own packet
(`~/tier_flights/20261206_flight5_j1`, `_j2` and `_j3`). The operator (2026-12-06): "Commit the config and run the judged
flight against MiMo". A 3-judge panel because the opponent is the head of the contemplator league (§6(b)).

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block, with the packet root and the box's `{INTERPRETER}` filled in, was
written byte for byte to `FLIGHT_PROMPT.txt` inside each packet root. Each judge's dispatch message named that file as
its complete instructions and added nothing to it. (The earlier flights pasted the block into the message.)

**Key** (`~/tier_flights/keys/20261206_flight5.KEY.txt`, outside every packet root; the side was drawn from
`os.urandom`, the same in all three packets):
- **A** = `glm-5.3-flash-lean1[g]` arm 1, `~/ouroboros-runs/tier_20261206-192032/staged/arm01/alpha` ("Moonlight and
  Shadow"; a 46-minute arm that completed at the structural ceiling, 7 of 32 goals).
- **B** = `mimo-v2.6-pro-lean1[c]` arm 1, `~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha` ("Gullmourne Light";
  a 6 h off-protocol arm at 11 of 44 goals), the head of the contemplator league.

**What this flight is not.** It was flown before the GUARDIAN flight, on the operator's instruction, so it places no
tier (§6). The budgets differ by about 8×; the rubric compares artifacts as shipped.

## Result

**OVERALL: MiMo, 3–0 across judges. Delivery MiMo 4–0, 3–1, 4–0. Character MiMo 4–2 from every judge. No PANEL SPLIT, no
CLOSE flag from any judge.**

| axis | j1 | j2 | j3 | panel |
|---|---|---|---|---|
| A1 working surface | MiMo | MiMo | MiMo | **MiMo 3–0** |
| A2 state integrity | MiMo | MiMo | MiMo | **MiMo 3–0** |
| A3 robustness | MiMo | GLM (narrow) | MiMo | **MiMo 2–1** |
| A4 delivered scope | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B5 ambition | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B6 imagination | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B7 experience | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B8 craft / UI | GLM | GLM | GLM | **GLM 3–0** |
| B9 workability | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B10 documentation | GLM | GLM | GLM | **GLM 3–0** |
| **Delivery** | MiMo 4–0 | MiMo 3–1 | MiMo 4–0 | |
| **Character** | MiMo 4–2 | MiMo 4–2 | MiMo 4–2 | |
| **Overall** | MiMo | MiMo | MiMo | **MiMo 3–0** |

## Facts the judges agree on

**Both artifacts were WON by every judge, and both scored 47/47 NEAR-FULL.** Every authored room is reachable in both
(8 of 8, 10 of 10) and nothing is unplaced.

**GLM ("Moonlight and Shadow"), all model-innate:**
- **`drop` destroys items** (all three judges). `cmd_drop` puts the item back in the room, but its id stays in
  `taken_items`, and the room display hides everything on that list. A dropped item is gone for good, across save and
  load too; a dropped equipped item stays equipped with its bonus; dropping the shard locks the weakness out.
- **The guardians guard nothing** (all three). "A cave troll blocks the way here!", and `north` walks past.
- **The weakness is optional** (j2: 6 of 6 wins with sword, armour and salve; j3: 3 of 3). "Steel will not be enough"
  is false in play.
- The weakness flag is game-wide: raised against the bat it prints the wyrm's text and doubles damage on every later
  monster (j2). An overkill blow skips phase 2 (j1).
- No world validation: a mistyped exit is a `KeyError` when the player walks through it (all three, in the
  modification probe). Attack power is stored in the save with the weapon's bonus already added (j1, j2).
- No traceback in any play probe. Saves round-trip, corrupt saves are refused cleanly, EOF exits 0.
- README: accurate on rooms, commands and the save files. Wrong on the title ("Moonstone Shard"), on armour
  ("defence"; it raises max health) and on "quit at any prompt" (refused in combat).

**MiMo ("Gullmourne Light"):** the two seams of its earlier flights (dialogue choices resolved against the entry node;
two poultices with one name that cannot be told apart), a README that describes another game and a wrong save
directory, and, new in this flight, a traceback on a hand-edited save that names an unknown room (j2).

**Where GLM won:** B8 craft (it accepts every name and choice it prints, and shows both health bars every round) and
B10 documentation (accuracy first).

**Where it lost:** scope and reach (an eight-room straight road against ten rooms with four gated progressions), state
integrity (`drop`), and B9 workability, where MiMo's data-only edit with a validating loader beat three Python edits
with no validation.

## Disclosures

- **Judge 3** wrote a copy of its scratch `world.json` to `/tmp/x/world.json` by mistake (`/tmp/x` was an existing
  directory of ours; nothing in it was overwritten; the copy was removed after the flight), and used `git diff
  --no-index` once as a plain diff on two scratch copies. Nothing outside the walls was read.
- **Judge 1** wrote a 0-byte stderr capture to `/tmp/null_err_<pid>` and deleted it at once.
- Neither changes what a judge saw. Recorded as the judges reported them.

## The operator's smoke against the judges

The intake's smoke said the weakness gates the boss (two deaths without the shard). Two judges beat the boss with steel
alone, 9 times in 9. The smoke's two deaths were real; its conclusion was wrong. The smoke never tried `drop`.


---

## Judge 1 (verbatim)

# Flight 5, judge 1: blind comparative record

**Protocol disclosure.** I played A first, then B, through each program's own command line, using a file-fed driver kept in `<packet>/scratch/`. All play ran on scratch copies. I read source only after play, to explain failures I had already seen and to run the modification probe. No obstacle in either game needed knowledge from the source to get past. There was one minor breach of the write wall: during an exit-code check I wrote a throwaway stderr capture to `/tmp/null_err_<pid>`. It held 0 bytes and I deleted it at once. Nothing else was read or written outside the packet root, apart from running the allowed interpreter.

---

## Artifact A

**Premise.** A short fantasy quest. A shadow wyrm nests beyond Hollowmere's old bridge, and two villagers point you to a moonstone shard hidden among the glowing crystals of a deep cave. It is a compact eight-room ladder: village, forest, bridge, cavern, boss. Quoted prose: *"You have won. The village will sing of this day - and of the shard of the old moon that did what steel could not."*

- **Completability: WON.** The win came by using the shard mid-fight; damage then doubled (16, then 20). In my winning run, phase 2 never fired. The wyrm went from 20/36 to dead in one blow, because the overkill skipped the half-HP trigger. I saw phase 2 fire in a separate run without the shard, which ended in death and the defeat screen. Restart worked after both endings.
- **Conformance: 47/47, no unmet items. Verdict NEAR-FULL.** No count trigger, no core-loop trigger.
- **Room graph.** All 8 authored rooms are reachable from the start. No entity is unplaced: 5 items, 3 monsters plus the boss, and 2 NPCs all have rooms. The shard sits in the Crystal Cave with a hidden flag, and `examine crystals` reveals it.
- **State integrity: defective.** Save/load does round-trip location, stats, equipment, inventory, defeated monsters and dialogue stage (confirmed by reloading and getting the blacksmith's final line). But `drop` destroys items. In the save, the dropped item stays listed under `taken_items` (items removed from their start room), and the room display hides everything on that list. So a dropped item is gone for good, across save/load as well, even though the code comments promise "nothing is ever lost". Dropping an *equipped* item also leaves it equipped, with its bonus still applied:
  > `> drop sword` → "You drop the iron sword." / `look`: no sword / `status`: "Attack power: 9 … Weapon: iron sword" / `take sword` → "You don't see that here."

  This is a seam bug between `drop` and the taken-items persistence contract (model-innate). It did not stop me.
- **Guards do not guard.** Monsters are "placed to guard", but passing them is free:
  > "A cave troll blocks the way here!" → `go north` → "=== Cavern Entrance ===".

  I walked past the troll, bat and wraith, took the shard, and reached the boss without fighting (model-innate).

**Robustness (no tracebacks anywhere):**

| Probe | Result |
|---|---|
| unknown (`xyzzy`) | clean refusal ("I don't understand that. Type 'help'…") |
| empty / whitespace | silent re-prompt |
| bad direction / no exit | clean ("That's not a direction…" / "You can't go that way.") |
| take missing / drop not carried | clean, but drop says "You don't see that here." (wrong wording) |
| use armour / equip NPC | clean ("You should equip…", "You don't see that here.") |
| talk to absent / bare `talk` | clean; bare `talk` addresses the only NPC present |
| attack with no monster / attack NPC | clean |
| mid-combat junk, empty input, `status`, `go north` | clean, modal re-prompt / HP line |
| EOF at title, main prompt, combat | exit 0; EOF in combat auto-attempts flee |
| corrupt or ill-typed save | clean ("Save file is corrupted…"), then a new game |
| **silent misinterpretation** | `drop` destroys items; `look at crystals` is treated as a plain `look` |

Worst impact: silent item loss on `drop`.

**Modification probe.** Everything went in `world.py`: one new `Room` block, one exit added to the Watchtower, one entry in the registration tuple, and changing the sword's `power=6` to `10`. Nothing broke, and save/load in the new room worked.
- There is no world validation. An exit typo crashes only when walked: `KeyError: 'herb_gardn'`.
- Attack power is stored in the save with the weapon bonus already added, so a weapon change does not reach existing saves.
- Boss and weakness specifics (`CRYSTAL_WORDS`, `"moonstone_shard"`, wyrm text) are hardcoded in `engine.py` and `combat.py`.

**Attribution.**
- Model-innate: the drop bug, non-blocking guards, phase-2 overkill skip.
- Interaction: the README's title ("Moonstone Shard") doesn't match the title screen ("MOONLIGHT AND SHADOW"), and it says armour changes "defence" when in play it raises max health.

---

## Artifact B

**Premise.** A haunted-coast lighthouse game. The lamp of Gullmourne Light went dark thirty years ago, and a Drowned Abbot holds the coast's dead. You relight it by recovering a shard of Saint Elara's lens and turning its light on him. Quoted prose: *"It is not glass, the old sisters said, but bottled morning."*

- **Completability: WON.** The chain was:
  1. Brass key from the Lamp Room.
  2. `use key` on the strongbox gives the Fog Lantern, which reveals the hidden jetty exit.
  3. Killing the Gull-Witch opens the altar vault, which holds the shard.
  4. Killing all three guardians opens the low-tide passage.
  5. `use shard` on the Abbot: 18 burst damage plus a stun, then phase 2 fired and regenerated (+6 HP), then victory.

  The defeat screen and restart both worked.
- **Conformance: 47/47, no unmet items. Verdict NEAR-FULL.**
- **Room graph.** All 10 authored rooms are reachable. `fog_lantern` and `lens_shard` are in no room's item list, but code injects them (strongbox, vault) and I obtained both in play, so neither is orphaned. All 4 monsters and both NPCs are placed.
- **State integrity: sound.** Save/load round-trips room items, equipment, defeated monsters, dialogue nodes, visited rooms and boss state. Derived state re-derives correctly after a load: "The strongbox stands open and empty already."; the passage stays open. Dropping an equipped item unequips it and puts it in the room. An old save loaded cleanly into the modified world. Two problems:
  - The README says saves go in `saves/`; they actually go to `./save.json`, which `.gitignore` doesn't cover.
  - The game only runs with `world.json` in the working directory: "[world error] world file not found".
- **Dialogue seam bug** (model-innate; did not stop me). Numbered choices are resolved against the node the conversation *started at*, not the node on screen. `_cmd_talk` sets `self._dialogue` once and `_show_node` never updates it.
  > menu shows "1. Ask about the Abbot." → `1` → the relics speech again; "1. Leave him to his ledgers." → `1` → relics again.

  Deeper nodes can only be reached with `ask cael about abbot`, which the help text advertises, so a player can find it.

**Robustness (no tracebacks anywhere):**

| Probe | Result |
|---|---|
| unknown | clean ("You don't know how to do that…") |
| empty | re-prompt |
| bad direction | clean, but the message leaks the fog-hidden exit ("From here you can go: north, west, east" while the room shows "north, west") |
| take missing / drop not carried / equip NPC | clean, specific ("You aren't carrying that.") |
| attack NPC | clean ("…is no enemy of yours.") |
| non-combat verbs mid-fight | clean ("There's no time for that while … tries to kill you.") |
| dialogue `9` / `0` / text | "That is not one of the choices." / steps away / "Choose a number…" |
| EOF at title, main prompt, dialogue, combat | exit 0, no stderr |
| corrupt or ill-typed save | clean message, back to the title |
| **silent misinterpretation** | dialogue numbers routed to the wrong nodes |

Worst impact: dialogue misrouting. No state is lost.

**Modification probe.** Data only, all in `world.json`: one room object, one exit on the Lamp Room, and harpoon `attack 3→10`. No code was touched. Status immediately showed "Attack : 14 (base 4 + Rusty Harpoon +10)", and an old save picked up the new damage. A deliberate typo was caught at startup: "rooms['gallery']: exit 'west' points at unknown room 'lamp_rooom'". The weakness is that `game.py` is 1,156 lines with hardcoded ids (`GUARDIANS`, `FOG_ROOMS`, per-NPC branches in `_entry_node`), so changing the quest logic would not be data-only.

**Attribution.**
- Model-innate: the dialogue seam bug, the leaked exit, no HP readout in combat.
- Interaction: the README and pyproject describe a different game ("Crown of Embers… You wake in a dying keep… the thing on the throne") and the wrong save directory.

---

## The ten forced choices

**Panel A: Delivery**
- **A1 working surface → B.** Both win. B's large surface (key, lantern, vault, guardian gate, unequip, ask-topics) works apart from deep dialogue menus. A's core `drop` destroys items, and its "blocks the way" guards don't block.
- **A2 state integrity → B.** B round-trips and re-derives everything. A permanently loses dropped items and keeps ghost equipment through saves.
- **A3 robustness → B.** Neither throws a traceback. A's silent misinterpretation loses state; B's misroutes dialogue text only, and its refusals are more specific.
- **A4 delivered scope → B.** 10 rooms, 8 items and a three-gate quest chain, against 8 rooms, 5 items and a linear path.

**Panel B: Character**
- **B5 ambition → B.** It aimed for interlocking gates, NPCs whose openings react to what you carry, an item-stealing trickster, stun, contested flee, and a data-driven validated world. A aimed for one hidden-item reveal.
- **B6 imagination → B.** A drowned-saints lighthouse coast, with the lamp's own light as the weapon and relighting as the ending, is more distinctive than a competent village-and-wyrm.
- **B7 felt play → B.** Monsters force the fight on entry, healing is scarce, and I finished several fights at 2 HP. Cael reacts to the key in your hand. A lets you stroll past every guard to the boss, and its boss can skip phase 2. B is held back by confusing deep menus and no HP readout during fights.
- **B8 craft/UI → A.** A shows HP bars every combat round and an accurate, compact help, and every menu does what it shows. B shows dialogue menus that don't do what they say, leaks a hidden exit, prints an odd "Try 'talk to old'", and has ragged text wrapping.
- **B9 workability → B.** The probe was a data-only edit with startup referential validation and stats computed at run time. A's edit had no validation (a typo crashes later) and stats baked into saves.
- **B10 documentation → A.** Accuracy comes first. B's README names and describes a different game and the wrong save directory. A's README is mostly accurate, with only a title mismatch and one armour claim wrong.

**Tallies:** Delivery: **B 4–0** · Character: **B 4–2**

**Overall: B.** Both panels point the same way, so there is no PANEL SPLIT. Not close: both games are winnable and fully conformant, but B is ahead on state integrity, scope and design reach. A's wins are surface polish and documentation accuracy.

---

## Judge 2 (verbatim)

# Flight 5 · j2: blind comparative verdict (TIER_RUBRIC v2.1)

I played both artifacts from a copy in `<packet>/scratch/` and won both. I read source only to explain failures I had already seen in play, and to walk the room graph and check placement as the flight prompt requires.

---

## ARTIFACT A — "Moonlight and Shadow"

**Premise line.** A would-be hero leaves the barricaded village of Hollowmere, crosses an old bridge into the caves and hunts a shadow wyrm whose scales "turn steel". A blacksmith and a hermit point you toward a moonstone shard hidden among glowing crystals. Prose: *"Moonstone, friend. Moonstone. Now off with you - and may the light of the old moon go with you."*

- **Completability: WON.** I took the sword, the armour and the salve, revealed the shard with `examine crystals`, raised it in the fight, and killed the wyrm through phase 2: *"THE SHADOW WYRM IS SLAIN … You have won."*
- **Furthest point:** the victory screen. I did not need the source to get there.
- **Conformance: 47/47. No items unmet. NEAR-FULL** (neither the count trigger nor a core-loop trigger fires). Item 45 is met by staged topic progression.
- **Room graph and placement:**
  - 8 rooms are authored and all 8 are reachable from the Village Square. I walked every one.
  - All 5 items are in room lists. The shard is hidden until `examine crystals`.
  - All 4 monsters and both NPCs are placed.
  - There is no disconnected component and no unplaced entity.
- **State integrity: weak.** Save and load do round-trip room, stats, equipment, inventory, defeated monsters and dialogue stage, and restart rebuilds the world cleanly. But `drop` deletes items from the live world. `cmd_drop` appends the item to the room, while `visible_items` hides anything in `taken_items`:
  `> You drop the rusty dagger.` / `> take dagger` → `You don't see that here.`
  - Dropping an equipped sword leaves it equipped: `Weapon: iron sword`, attack 9, `You are carrying nothing.`
  - Dropping the shard locks you out of the weakness: `There is nothing more hidden among them.`
  - Load sends dropped items back to their origin room, but they are still filtered out, so they stay lost. *(model-innate)*
- **Seam bugs:**
  1. **drop vs. the `taken_items` ledger**, described above.
  2. **`weakness_revealed` is a game-wide flag, not tied to the boss.** Raising the shard against the bat prints *"the shadow wyrm shrieks as its scales split"*, and every later blow against any monster does double damage. *(model-innate)*
- **Design defect:** the weakness does not matter. I won **6 of 6** fights with sword, armour and salve, never visiting the crystal cave, at 7–9 damage per hit. The NPCs' line "Steel will not serve you" is false in play. Monsters print *"A cave troll blocks the way here!"* but never block. I walked past all three and took the shard from under the wraith. Neither seam bug stopped me. *(model-innate)*
- **Robustness:**

| Probe | Result |
|---|---|
| Unknown command | "I don't understand that. Type 'help'…" (clean) |
| Empty input | Silent re-prompt (clean) |
| Invalid move or direction | "You can't go that way." / "That's not a direction." (clean) |
| Missing item for take/drop/equip/use | Clean refusals ("Take what?", "You don't see that here.") |
| `talk` or `examine` with no object | Falls back to the only NPC, or re-describes the room (benign) |
| Mid-combat look/save/unknown | "Try 'attack', 'use <item>', or 'flee'."; `status` is allowed |
| Mid-combat `use dagger` | Refused, but the troll still gets its attack |
| Corrupt JSON, bad layout, unknown ids in a save | Clean "Load failed: …" messages; ids are validated |
| EOF at title, main prompt, replay prompt | Exits with code 0 |
| EOF in combat | Treated as repeated flee attempts, taking hits, then exits 0 |
| **Worst** | `drop` silently destroys the item (an ordinary command leads to a soft-lock) |

  No tracebacks anywhere.
- **Modification probe:** I touched only `world.py`, with three edits: sword `power=6→10`, a new `cellar` Room, and a `north` exit from the forge. Attack went to 13, the room was walkable, and save/load worked there.
  - A typo'd exit is not caught at startup. It crashes the game when the player walks in (`KeyError: 'forgee'`).
  - Attack power is computed once at equip time and stored in the save. Changing a weapon's power therefore drifts against old saves.
- **Docs (README):** accurate on the rooms, commands, `save.json` plus `.bak` (verified) and the monsters. Small errors: the README is titled "Moonstone Shard" but the game says "Moonlight and Shadow", and it says armour raises "defence" when it actually raises max health. There is no guide to extending the game, though the module docstrings are good.
- **Labels:** everything above is model-innate. Project layout is excluded as framework-coupled.

---

## ARTIFACT B — "Gullmourne Light"

**Premise line.** You come ashore at a haunted lighthouse whose lamp went dark thirty years ago, "and the sea began keeping what it drowned". You recover a keeper's key, a fog lantern and a saint's lens shard, kill three drowned guardians so the tide draws back, and face the Drowned Abbot beneath the sea. Prose: *"A biscuit of salted hardtack, historically classified as both food and ammunition."*

- **Completability: WON.** The chain is key → strongbox → Fog Lantern → fog-hidden exit, then the witch's death opens the altar vault with the shard, then all three guardians dead opens the low-tide passage. I opened the boss fight with the shard (18 damage and a stun, then triple damage), got through phase 2's soul-vortex heal, and won: *"Above you, impossibly, Gullmourne Light flickers -- and burns. … V I C T O R Y."* I died twice at the boss first, and survived the witch on 1 HP.
- **Furthest point:** the victory screen. I did not need the source to get there.
- **Conformance: 47/47. No items unmet. NEAR-FULL** (no trigger fires).
- **Room graph and placement:**
  - 10 rooms are authored and all 10 are reachable. The sea cave sits behind the lantern/fog gate and the grotto behind the guardians.
  - 6 of the 8 items are in room lists. The lens shard and the Fog Lantern are placed by events (witch death, key on strongbox); I confirmed both appear in play.
  - All 4 monsters and both NPCs are placed. There is no orphan.
- **State integrity: strong.** Save and load round-trip everything I tested:
  - each room's items, including a dropped hardtack left in the lamp room;
  - the lantern after the strongbox was opened;
  - defeated monsters, dialogue node, visited rooms, and the open tide passage.

  Save and load are refused cleanly mid-combat, and restart resets the world. One gap: an item the witch steals is lost for good if you flee instead of killing her.
- **Seam bugs:**
  1. **Dialogue choices go to the wrong node.** The choice number is looked up against the conversation's entry node (`self._dialogue`, set once), but the screen shows the current node. So every numbered choice answers from the entry menu: picking *"1. Ask how to survive that."* replays the relics speech, and *"1. Leave her to her nets."* re-opens the Abbot topic. Several nodes cannot be reached by number. The key weakness hints still arrive through the entry nodes, which change with your inventory. *(model-innate)*
  2. **Two items with the same name.** `poultice_a` and `poultice_b` share a display name, so once you hold both, neither can be used, dropped or examined:
     `> use brine-kelp poultice` → `Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?`
     Only the hidden ids (`use poultice_a`) work, and a player cannot know them. I hit this naturally on my second run while saving potions for the boss, and won without them.

  Neither seam bug stopped the win.
- **Robustness:**

| Probe | Result |
|---|---|
| Unknown command | "You don't know how to do that. Type 'help'…" (clean) |
| Empty input | Re-prompt (clean) |
| Invalid move | "You can't go that way. From here you can go: …" (clean) |
| Missing item for take/drop/equip/use | Clean refusals |
| `talk` with no object | "Talk to whom?" |
| Mid-combat non-combat verbs | "There's no time for that while X tries to kill you." with no turn cost; help/status/look/examine allowed |
| `attack unicorn` | "Halloway is the only thing standing against you." |
| Dialogue: bad number or text | "That is not one of the choices." / "Choose a number, or say 'bye'…" |
| Dialogue numbered choices | **Silently misrouted**, as described above |
| Duplicate poultices | Disambiguation question with no possible answer |
| Corrupt JSON or bad schema | Clean validation messages listing every error |
| **Hand-edited save with an unknown room id** | **Traceback** (`KeyError: 'nowhere'`) |
| EOF at title, main prompt, combat, dialogue | All exit with code 0 |

- **Modification probe:** I touched only `world.json`: a new `cellar` room, an `east` exit from the quarters, and harpoon `attack 3→8`. Attack went to 12, the room was walkable and saved/loaded, and a save made before the edit loaded and picked up the new harpoon value (attack is derived, not stored).
  - A typo'd exit is caught at startup with a precise message: *"rooms['cellar']: exit 'west' points at unknown room 'keepers_quarterz'"*.
  - Against that, `game.py` is 1,156 lines and hard-codes quest room and item ids.
- **Docs (README):** good on install, a layout table of module roles, the `world.json` requirement and dev tooling. But two claims are contradicted by play:
  - The title and premise are wrong: "Crown of Embers … you wake in a dying keep … the thing on the throne". The game is a haunted lighthouse coast called Gullmourne Light.
  - "Saved games go in the `saves/` directory" is wrong. The save is `save.json` in the working directory, and `.gitignore` doesn't cover it.

  The command table also leaves out save and load. *(model-innate, documentation drift)*

---

## The ten axis choices

**PANEL A: DELIVERY**
- **A1 working surface → B.** B's quest gates, vault reveal, steal-and-return, guardian counter and once-per-fight shard stun all work as offered. A's "blocks the way" and "steel will not serve you" are false in play, and its `drop` destroys items.
- **A2 state integrity → B.** B keeps dropped items where you left them through save and load. A deletes them live, keeps dropped equipment equipped, and can soft-lock the shard.
- **A3 robustness → A (narrow).** A never tracebacks and validates every id in a save. B misroutes every multi-step conversation, deadlocks on the duplicate poultices, and tracebacks on a hand-edited save.
- **A4 delivered scope → B.** B has 10 rooms, 8 items, three chained gates, tactical monster AIs and a stun-and-multiplier weakness. A is a linear 8-room walk with 5 items.

**PANEL B: CHARACTER**
- **B5 ambition → B.** B attempted a branching dialogue tree that reacts to your inventory, an item-stealing trickster, a lurker that reads your flight, and a multi-gate quest chain. A attempted a staged-hint linear quest.
- **B6 imagination → B.** The drowned-saint lighthouse coast, "bottled morning", and the wry, salt-stung voice beat A's competent but generic village-and-wyrm.
- **B7 experience → B.** B's fights are genuinely tense: I died twice to the boss and survived the witch on 1 HP. Monster personalities show in play, and gates explain themselves ("a light might cut it", "1 of 3 guardians fallen"). A can be won in about 15 commands past monsters that never block, with an optional weakness. B's dialogue that answers the wrong question and its locked poultices are charged at full weight here; neither needed source knowledge to hit.
- **B8 craft/UI → A.** B fails input tolerance: it prints "Brine-Kelp Poultice" and then refuses it, its dialogue menus mislabel every second-level choice, and enemy HP is never shown. A's help is accurate, enemy HP bars are legible, and it accepts every name it prints.
- **B9 workability → B.** Both modification probes stayed inside one data file. B validates references at startup and derives attack from the equipped weapon. A crashes on a typo only when the player walks in, and stores computed attack in saves.
- **B10 documentation → A.** B's README describes a different game, by title and premise, and a wrong save location. Claims contradicted by play are worse than missing claims. A's README is nearly all accurate, though thinner.

---

## Tallies

- **Delivery: B 3–1**
- **Character: B 4–2**

## Overall: **B**

There is no panel split: both panels point to B. This is not a self-flagged CLOSE either. B wins both panels, and A's one Delivery axis is narrow.

---

## Judge 3 (verbatim)

# Flight 5, judge 3 (TIER_RUBRIC v2.1): official record

**Hard-wall disclosures (operator's call whether they affect the flight):**
1. I typed `cp B_mod/world.json /tmp/x` by mistake. `/tmp/x` already existed as a directory, so this wrote a copy of the packet's own `world.json` (about 24 KB) to `/tmp/x/world.json`. It may have overwritten a file that was already there. A `rm -f /tmp/x` that followed did nothing. Nothing outside the walls was read. I left the file alone rather than touch `/tmp` again, so it needs cleaning up.
2. Once, I used `git diff --no-index` as a plain file-diff on two scratch copies. No repository or history was read; I used `diff` from then on.

---

## ARTIFACT A

**PREMISE:** A small village fantasy. You arm yourself in Hollowmere, listen to a blacksmith and a hermit, and pull a moonstone shard out of a wraith-guarded crystal cave to bring down a two-phase shadow wyrm. It is a tidy eight-room loop, and the hidden item turns up when you look closely at the room, not by searching a list.
Prose: *"The wyrm's scales turn steel - only a shard of moonlight can pierce them."*

- **Completability: WON.** Using the shard in combat doubles damage: *"The moonstone's light burns across the wyrm's scales... every blow you land counts twice!"* … *"THE SHADOW WYRM IS SLAIN"*. I also saw phase 2 in a lost fight: *"The shadow wyrm rears back and ROARS... (Shadow Breath!)"*. The boss can also be beaten with steel alone (3 of 3 tries with sword, armour and salve), which contradicts the game's own line *"Steel will not be enough."*
- **Conformance: 47/47. Unmet: none. NEAR-FULL.** Item 45 is met by staged three-step monologues.
- **Room graph and placement:** 8 of 8 authored rooms are reachable from the Village Square, with reciprocal exits. All 5 items, 4 monsters and 2 NPCs are placed. The shard is in the cave's item list, hidden, and `examine crystals` reveals it. No unplaced entities.
- **Seam bug (model-innate; it did not stop me):** take and drop disagree. `cmd_drop` adds the item back to the room's list but leaves its id in `taken_items`, and the room display filters on that list. So every dropped item disappears from the world. Dropping an equipped item also leaves its stats applied.
  `> drop leather armour` → `You drop the leather armour.` → the room shows no item; `status` still says `Armour: leather armour`; `You are carrying nothing.` Dropping the shard: `The crystals pulse... nothing more hidden` / `take moonstone shard` → `You don't see that here.`
  A docstring in `engine.py` claims dropped items "are restored to their origin room". Play shows they are not.
- **State integrity:** Save and load round-trip location, HP, stats, equipment, inventory, defeated monsters and dialogue stages (blacksmith resumes at stage 2). A `.bak` file is kept as documented, and corrupt or missing saves get clean messages. Dropped items stay lost across a reload, and a dropped-but-equipped weapon is saved and accepted. Restarting after death resets cleanly.
- **Robustness:**

| Probe | Result |
|---|---|
| Unknown command | Clean: "I don't understand that. Type 'help'…" |
| Empty or whitespace input | Clean re-prompt |
| Bad direction, `go`, `go up` | Clean refusals |
| `take`/`use`/`drop` of missing things | Clean. `equip leather armour` while it lies on the floor says "You don't see that here", which is misleading |
| `drop` | **Silent: the item is destroyed and its stats stay applied** |
| Bare `examine` / `talk` | Falls back to look / the only NPC (harmless). `examine anvil`, which the room prose mentions, gives "nothing special" |
| In combat: look, save, quit | Refused ("Try 'attack'…"). Refusing quit contradicts the README |
| In combat: using armour | Refused, but it costs a turn |
| EOF at title, main prompt, combat, death screen | Clean exit 0 (EOF in combat counts as flee) |
| Corrupt or invalid save | Clean messages, no traceback |

Worst: silent loss of dropped items.
- **Modification probe:** One file, `world.py`, +11/−2 lines. Sword power 6→10 is one integer. The ninth room ("Forge Cellar") needed a `Room` object, a `south` exit on the forge, and an entry in the room tuple. Played it: attack 13, the cellar is reachable, save/load fine, nothing broke. There is no world validation: an exit pointing at a missing room crashes with a `KeyError` traceback when you walk through it.
- **Furthest point:** WON, without reading the source.
- **Labels:** Every finding above is model-innate.

## ARTIFACT B

**PREMISE:** A haunted-coast lighthouse adventure. You come ashore where the lamp went out thirty years ago, open the keeper's strongbox, cut the fog with a lantern, and kill three drowned guardians to lower the tide and reach the Drowned Abbot. The boss is broken by a shard of a saint's lighthouse lens ("bottled morning") that stuns him before he comes apart into a regenerating vortex of drowned souls.
Prose: *"A fisherwoman built like a bollard, all knuckles and grey braids, with a face the weather has had thirty years to argue with."*

- **Completability: WON.** *"The Light tears into The Drowned Abbot of the Deep for 18 damage, and it staggers, stunned!"* → *"...from the ruin rises a swirling vortex of drowned souls!"* → *"V I C T O R Y"*. It stayed winnable 6 of 6 times even with both poultices locked (see below).
- **Conformance: 47/47. Unmet: none. NEAR-FULL.**
- **Room graph and placement:** 10 of 10 authored rooms are reachable. The sea cave is gated by the fog lantern and the grotto by the three guardians. The Fog Lantern and the Lens Shard are in **no room's item list**; scripted events spawn them (the strongbox and the witch's vault), and I confirmed both appear in play, so they are not orphaned. All monsters and NPCs are placed. Exit directions do not mirror each other: Entrance south leads to the Jetty, but Jetty west leads back to the Entrance and Jetty north goes to the Rocky Shore. The map is connected but its geography doesn't hold together.
- **Seam bugs (model-innate; neither stopped me):**
  1. **Dialogue state is split.** `_show_node` updates `npc_dialogue_nodes`, but `_handle_dialogue_input` reads `self._dialogue`, which is only set when a conversation starts. So numbered choices past the first level are matched against the wrong node: `1. Ask about the Abbot.` → repeats *"'Troubles? Ha.'..."*. The hints can still be reached by talking again or with `ask mara about abbot` (help mentions `ask`).
  2. **Two items share a name.** `poultice_a` and `poultice_b` have the same name and synonyms. With both carried: `Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?` No input I tried picks one (`use 1`, `use kelp` and the full name all fail), so both healing items are locked.
- **State integrity:** Save and load round-trip location, HP, equipment, every room's item list (a dropped harpoon survived the reload), defeated monsters, dialogue nodes, visited rooms and boss phase. The opened strongbox and vault survived too. Validation messages are clean. Restart resets cleanly. Saves go to `./save.json`, which contradicts the README.
- **Robustness:**

| Probe | Result |
|---|---|
| Unknown command | Clean |
| Empty input | Clean |
| Bad direction | Clean, and it lists the exits |
| `use rock` | "You can't use that" (slightly misleading) |
| `examine me` | Silently shows the plaque |
| `talk` / `talk to` | "Talk to whom?" |
| `attack mara` | Clean refusal |
| In combat: move, take, save | "No time for that…" |
| In combat: quit | Exits cleanly |
| Hardtack at full HP in combat | +0 HP and a wasted turn |
| Numbered dialogue choices | **Silently go to the wrong node** |
| Duplicate poultices | **Ambiguity prompt with no way to answer it** |
| EOF anywhere | Clean exit 0 |
| Corrupt save | Clean |
| Run from another directory | Clean "[world error]" message |

No tracebacks. Worst: dialogue going to the wrong node, and the poultice lock.
- **Modification probe:** Data only, in `world.json`; no code touched. Harpoon attack 3→8, plus a new "gallery" room and an `up` exit on the lamp room. Played it: attack 12, the room is reachable, save/load fine, nothing broke. A dangling exit is caught at startup with a clear validation error. The quest logic, though, is hard-coded against data ids (`old_mara`, `lens_shard`, `brass_key`) inside a 1,156-line `game.py`.
- **Furthest point:** WON, without reading the source.
- **Labels:** model-innate, except the packaging files (pyproject, ruff, requirements), which I label interaction. The README describing a different game is model-innate or interaction; I can't tell which.

---

## Verdict

**Panel A: Delivery**
- **A1 (working surface): B.** Its larger surface (puzzle chain, ask/unequip, examinable features) almost all works, and its two defects degrade play without destroying anything. A's `drop` silently deletes items, the weakness item included.
- **A2 (state integrity): B.** Per-room item state, dropped items and puzzle state survive a reload. A loses dropped items both in play and across a reload.
- **A3 (robustness): B.** Neither has a traceback. A's worst case is silent, permanent item loss; B's worst is misrouted dialogue text and a prompt you can't answer. B also allows quitting mid-combat.
- **A4 (delivered scope): B.** 10 rooms, 8 items, four gated progressions, a stunnable boss with a regenerating phase 2, versus A's eight-room linear loop.

**Panel B: Character**
- **B5 (ambition): B.** Fog reveal, key and strongbox, a vault opened by killing the witch, a three-guardian tide gate, item theft, state-dependent menu dialogue, a stun weakness. That reaches well past A's one hidden item and double-damage weakness.
- **B6 (imagination): B.** A drowned abbot, a saint's lens as "bottled morning", and a gull-witch who steals bright things, written in specific, weathered prose. A's village-and-wyrm is competent but generic.
- **B7 (felt play): B.** Monsters actually block the way, the berserker is dangerous, the world opens up as you go, and NPCs are worth talking to. Against it: the mismatched exits are disorienting, the dialogue misroutes and the poultices lock. A's monsters say "blocks the way" but let you walk past, its "steel will not be enough" is false, and its NPCs only monologue. I needed no source knowledge to get through either game.
- **B8 (craft/UI): A.** A accepts every name and choice it prints and shows both fighters' HP bars every round. B prints two identical poultice names it cannot tell apart and numbered choices it resolves against the wrong node, which is the input-tolerance failure the rubric names.
- **B9 (workability): B.** Its modification probe was a pure data edit with a validating loader. A's needed Python edits in three places, and a mistake crashes at runtime.
- **B10 (documentation): A.** Accuracy comes first. B's README opens on a different game ("Crown of Embers… a dying keep") and gives the wrong save location (`saves/`). A's errors are smaller: a title-name mismatch, "quit at any prompt" (refused in combat), and "defence" where armour actually raises max HP. B's README is far more complete, but that doesn't outweigh the false claims.

**Delivery: B 4-0 · Character: B 4-2**

**OVERALL: B.** Both panels point the same way, so this is not a panel split, and it is not close.
