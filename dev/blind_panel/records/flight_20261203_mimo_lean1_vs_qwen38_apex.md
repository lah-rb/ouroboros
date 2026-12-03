# flight_20261203 — LEAGUE TOP: MiMo-V2.6-Pro lean 1 (arm 1) vs qwen3.8-flash-next APEX — 3-judge panel

**Rubric:** TIER_RUBRIC v2.1. Three Opus judges (`claude-opus-5-5`, freshly spawned subagents), each with its own packet
(`~/tier_flights/20261203_flight4_j1`, `_j2` and `_j3`). Each got `FLIGHT_PROMPT.md` verbatim with its packet root and the
box's `{INTERPRETER}`. A 3-judge panel because the flight decides the contemplator league's top (§6(b)). The operator
(2026-12-03): "Start the judging and flash work."

**Key** (`~/tier_flights/keys/20261203_flight4.KEY.txt`, outside every packet root; the side was drawn with
`secrets.choice`, the same in all three packets):
- **A** = `mimo-v2.6-pro-lean1[c]` arm 1, `~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha` ("Gullmourne Light";
  a 6 h arm at 11 of 44 goals).
- **B** = `qwen3.8-flash-next-177b-a6-apex`, the artifact of the 2026-10-03 FRONTIER panel ("The Hollow Choir"; a completed
  functional-phase run at 114 of 114 goals, 12,593 min). Copied from the Mac's
  `~/ouroboros-runs/tier_20260924-191710/staged/arm01/alpha` to
  `~/ouroboros-runs/imported_mac/...` (33 files, matching the Mac's 33, without the AppleDouble files a first copy left).

## Result

**OVERALL: MiMo, 3–0 across judges, with identical picks on all ten axes. Delivery MiMo 4–0, Character MiMo 4–2. No
PANEL SPLIT, no CLOSE flag from any judge.**

| axis | j1 | j2 | j3 | panel |
|---|---|---|---|---|
| A1 working surface | MiMo | MiMo | MiMo | **MiMo 3–0** |
| A2 state integrity | MiMo | MiMo | MiMo | **MiMo 3–0** |
| A3 robustness | MiMo | MiMo | MiMo | **MiMo 3–0** |
| A4 delivered scope | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B5 ambition | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B6 imagination | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B7 experience | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B8 craft/UI | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B9 workability | qwen3.8 | qwen3.8 | qwen3.8 | **qwen3.8 3–0** |
| B10 documentation | qwen3.8 | qwen3.8 | qwen3.8 | **qwen3.8 3–0** |

Both artifacts WON and both scored 47/47 NEAR-FULL, with every room reachable.
- **qwen3.8 took B9** with its data-driven engine and 18 passing tests (one of which deletes the real save file), and
  **B10** with a thin README that makes one false claim, against MiMo's README for a different game.
- **qwen3.8's decisive defects:**
  - a flee that traps you and resets the monster to full HP;
  - a boss weakness that gates nothing (phase 1 never attacks, and phase 2 exposes the weakness by itself);
  - the healing vial doubling as the Bog Thrall's weakness;
  - the ghost's shriek leaking to every monster;
  - malformed saves loading into a void.
- **MiMo's:** the dialogue-routing seam and the unresolvable duplicate poultices.

**Budgets:** MiMo's artifact is a 6 h off-protocol arm at 11 of 44 goals; qwen3.8's is a completed functional phase
(12,593 min, ~35×), judged as shipped.

**Disclosures:** judge 2 first wrote four temporary files (a transcript, save backups, a SIGINT capture) to
`/tmp/claude-1000/`, outside its packet, then moved them into its scratch dir. It also used the system `python3` to
edit JSON in scratch copies. It read nothing outside the packet. Disclosed, not corrected.

## The judges' records (verbatim)

---

### Judge 1

# Flight record: 2026-12-03, flight 4, judge j1 (TIER_RUBRIC v2.1)

Both games were played from copies in `<packet>/scratch/A*` and `<packet>/scratch/B*`. The original artifact trees were not touched. I read source only after play, and only to explain failures I had already seen or to run the placement check and the modification probe. No finding below changed after reading source. Neither win needed knowledge from the source.

---

## Artifact A

**Premise line.** Gullmourne Light is a drowned-coast ghost story. You come ashore at a lighthouse whose lamp went dark thirty years ago, take a saint's lens shard from a chapel vault sealed by a witch, and carry its light past three guardians to the Drowned Abbot in a grotto under the tide. The game is a chain of small keyed discoveries (brass key, then strongbox, then fog lantern, then a hidden jetty path), and its NPCs react to what you carry.
> "The keeper's quarters smell of pipe smoke, wet wool, and guilt."

**Completability: WON** on the third life. The first life died to Halloway while unarmed. The second died to the boss after healing locked up (see below). The win came from a save made before the boss:
> "Above you, impossibly, Gullmourne Light flickers -- and burns. … V I C T O R Y"

The boss cannot be won without the shard. A test run without it died in four rounds.

**Conformance: 47/47, no unmet items. NEAR-FULL.** Monster behaviours are berserker, trickster (steals an item and drops it on death) and cautious. The boss has two phases: a light-stun, then a regenerating soul vortex. The shard is placed in the world, appearing in the vault when the witch dies. The dialogue hint "the Abbot cannot bear the Light" exists in the tree.

**Room graph and placement**
- 10 of 10 authored rooms are reachable from `lighthouse_entrance`. Jetty→Sea Cave stays hidden until you carry the lantern. Sea Cave→Grotto is gated on killing all three guardians.
- All 4 monsters and both NPCs are placed.
- `fog_lantern` and `lens_shard` are in no room's item list. Code spawns them (strongbox opened, witch killed), and both appeared in play. No unplaced entity matters.

**Seam bugs (neither stopped the win)**
1. **Dialogue menus send you to the wrong node.** `_show_node` updates `npc_dialogue_nodes` but never updates `self._dialogue`. Every numbered choice is therefore resolved against the conversation's opening node. Labels lie and loops form:
   > Mara, "1. Ask about the Abbot." → "'Troubles? Ha.' She spits over the rail…" (the same node again)

   Through the menu alone, Mara's Abbot, guardians and chapel nodes cannot be reached. I reached them with `ask mara about abbot`, which the help's tip line advertises. Cael's opening line when you hold the key gives the shard's location directly. Label: model-innate.
2. **Two poultices with the same name lock up healing.** `world.json` authors `poultice_a` and `poultice_b` with identical names and synonyms. The resolver can only ask "which?", so once you hold both you can neither use nor drop either:
   > "Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?"

   This cost 30 HP of healing at the boss. Label: model-innate, a seam between the data file and the code.

**State integrity.** Saves round-trip across processes. After loading:
- the strongbox stays open ("The strongbox stands open and empty already.");
- the low-tide passage stays open and the three guardians stay dead;
- inventory and HP are exact.

Room changes are derived from item positions and defeated monsters, not stored as flags. The prose goes stale: the strongbox is still described as "stubbornly shut" after opening. Loading validates the file and rejects corrupt or wrong-shape saves cleanly. Fleeing for real moves you back to the previous room.

**Robustness**

| Probe | Result |
|---|---|
| Unknown command, 5,000-char line, unicode | "You don't know how to do that. Type 'help'…" |
| Empty or whitespace input | re-prompts |
| Invalid move | "You can't go that way. From here you can go: north, east, south." |
| Bare verbs | "Go where? Try 'go north' -- or just 'n'." / "Take what?" |
| Invalid item operations | clean refusal |
| Move, save or talk during combat | "There's no time for that while … tries to kill you." |
| Attacking the wrong target | "Drowned Mate Halloway is the only thing standing against you." |
| Bad dialogue input | "That is not one of the choices." |
| EOF at title, in game, in combat, in dialogue | silent clean exit, rc 0 |
| No save / corrupt save / wrong-shape save | "no save file…" / "not valid JSON: …" / "- boss must be an object" |
| Dangling exit in `world.json` | `[world error] … exit 'west' points at unknown room 'nowhere'` |

**Worst:** the duplicate-poultice lockup, then the dialogue menus misrouting without any error. No tracebacks.

**Modification probe.** Only `world.json` changed:
- Harpoon attack 3→10 shows as "Attack: 14 (base 4 + Rusty Harpoon +10)".
- A new 11th room, `lamp_gallery`, linked east of the lamp room, can be walked in and out of, and save/load works.
- Nothing else was touched and nothing broke.

Caveat: quest logic is hard-coded by id in `game.py` (`GUARDIANS`, `HIDDEN_EXITS`, strongbox and vault checks by room id, NPC aliases, topic routing, per-NPC entry nodes). New puzzles need engine edits.

**Furthest point:** WON.

**Attribution:** gameplay findings are model-innate. The README describes a different game ("Crown of Embers… a dying keep… the thing on the throne") and `pyproject` is named `crown-of-embers`. I label that model-innate/interaction.

---

## Artifact B

**Premise line.** The Hollow Choir is a compact descent into a ruined cathedral underground. You arm yourself from crypt shrines, unlock a sacristy for the Sun-Blackened Chalice, and crack the wax-and-bone shell of the Hollow Bishop. It is mechanics-first: every monster carries its own weakness item, and both NPCs exist to explain the boss's two phases.
> "A candle-ghost flickers inside a broken lantern. 'The bishop's first phase is a shell; the second is a mouth.'"

**Completability: WON** on the second life. The first life died to the Bog Thrall while unarmed, made worse by the flee trap described below.
> "VICTORY — The Hollow Choir falls silent. Its broken music finally lets go."

The boss can also be beaten without the chalice. Phase 1 only guards and deals no damage; at low HP the shell cracks anyway and "Its weakness is exposed."

**Conformance: 47/47, no unmet items. NEAR-FULL.** Item 26 is met on presence only:
- The ghost and the sentinel share the same 'aggressive' monster turn.
- The ghost's signature shriek is applied to the first damaging hit of *every* monster.
- The intended per-monster designs (shriek, escalation when ignored, sentinel bypass) were produced in code and in tests, but are not scoped to their monsters.

**Room graph and placement:** 9 of 9 rooms reachable from `room_bell_tower`, with two doors locked by a key that is placed in the world. All 5 items, 4 monsters and 2 NPCs are placed. The Hidden Reliquary's description is never shown, because the boss intercepts you at the door.

**Seam bugs (none stopped the win)**
1. **Bone Sentinel dies in one hit.** `world.json` makes the sentinel weak to the Cracked Silver Mace, the player's main weapon. `combat.py` treats `equipped_weapon_id == weakness_id` as using the weakness item. The result is a one-hit kill of a 38-HP blocker, labelled with the fallback text:
   > "You use the relic, and the Bone Sentinel recoils from the exposure. the Bone Sentinel collapses."
2. **The only healing item is also the Bog Thrall's weakness.** Using the vial in that fight spends it as an attack instead of healing. No NPC mentions this.
3. **The shriek leaks to every monster.**
   > "the Hollow Bishop's shriek weighs down your weapon."

   It also appeared against the Thrall before I had ever met the ghost.

All model-innate.

**State integrity.** Saves round-trip across processes. After loading:
- the loft door stays unlocked and the monsters stay dead;
- dialogue end states are kept;
- the save carries explicit flags.

But:
- **Flee changes the world.** After "You break away", you stay in the room; the monster is back at full HP (11→32) and exits are refused with "You cannot move with enemies in the way."
- **A wrong-shape save is accepted** and drops you into a void ("You stand in darkness… Location: something… You cannot move").
- **A corrupt save is reported as missing** ("No save was found.").

**Robustness**

| Probe | Result |
|---|---|
| Unknown command | clean refusal, followed by a full room-and-status reprint |
| Empty input | "What do you want to do?" |
| Invalid move | "There is no exit that way." |
| Bare verbs | "Go where?" / "Get what?" |
| Move or save during combat | clean refusal |
| `help` or `examine` during combat | "You pause, but do not act." |
| `attack ghost` while fighting the Thrall | silently strikes the Thrall |
| Non-number in dialogue | silently ends the conversation |
| Leaving a conversation early | that NPC "will not speak again" and its hints are lost for good |
| EOF | "You leave the Hollow Choir." clean exit |
| Wrong-shape save | void soft-lock (**worst**) |
| Dangling exit in `world.json` | silently accepted |

No tracebacks.

**Modification probe.** Only `world.json` changed:
- Mace attack_power 7→20 shows as "Attack: 26".
- A new 10th room, `room_belfry_ledge`, linked east of the bell tower, is walkable, appears in `map`, and save/load works.
- Nothing broke.

The engine is data-driven for locks, weaknesses, phases and dialogue flags. It ships 18 passing pytest tests. But `combat.py` is 1,406 lines and `engine.py` 1,505 lines of defensive `getattr`/`_safe_int` code, with no world validation, and the leaked shared flags show how hard it is to reason about.

**Furthest point:** WON.

**Attribution:** the shipped acceptance-named tests are interaction (an advantage). The generic README is interaction.

---

## Flight verdict

**Panel A: Delivery (does it work)**
- **A1 working surface: A.** A's failures are two (dialogue routing, duplicate items). B's are many: fake flee, shriek leak, one-hit sentinel, healing item used up as a weapon, one-shot NPCs.
- **A2 state integrity: A.** Both round-trip, but A validates loads and flees for real. B accepts a malformed save into a void and resets a monster to full HP after a flee.
- **A3 robustness: A.** A refuses cleanly everywhere and its loader validates. B mostly refuses cleanly too, but some input is silently misread (wrong attack target, `help` in combat, text in dialogue) and it misreports a corrupt save as missing.
- **A4 delivered scope: A.** A landed 10 rooms, 8 items, 3 puzzle chains, hidden and gated exits, and dialogue that depends on what you carry. B landed 9 rooms, 5 items, locks and weaknesses, plus a test suite.

**Panel B: Character (what is it)**
- **B5 ambition: A.** A attempted more: item theft and recovery, a light-stun plus a regenerating vortex, fog-hidden exits, guardian-gated passage, an "ask X about Y" topic system, NPC entries that depend on your items. B's per-monster weakness design is ambitious but narrower.
- **B6 imagination: A.** A has a coherent haunted coast with distinct, textured rooms and voiced NPCs. B's cathedral has a few strong lines inside sparse, functional prose.
- **B7 experience: A.** A's combat is tense and the world reveals itself through discovery, despite the lying dialogue menus and the healing lockup. Both stand at full weight here, though I needed no source knowledge to get past either. B is short and thin: a status wall after every command, a flee that traps you, an anticlimactic sentinel, a harmless boss phase 1.
- **B8 craft/UI: A.** A has an accurate help screen with examples and a legible status breakdown. B has a combat HP readout, but reprints the room and status after every command, says "You use the relic", answers `help` in combat with "You pause", and starts sentences in lowercase. Close: A does fail input tolerance with its unresolvable duplicate-name prompt.
- **B9 workability: B.** Both probes were clean, data-only edits. B's engine handles locks, weaknesses and phases from data, and it ships 18 passing tests. A validates its world file but hard-codes its quest logic by id in `game.py`.
- **B10 documentation: B.** I judged accuracy first. A's README describes a different game ("Crown of Embers") and a wrong save location (`saves/`). B's README is thin but almost accurate; its one false claim is that save files are git-ignored. A's README is far more complete.

**Tallies:** Delivery **A 4–0** · Character **A 4–2**

**Overall: A**

No PANEL SPLIT: both panels favour A. No CLOSE flag.

---

### Judge 2

# Flight record: 20261203_flight4_j2 (TIER_RUBRIC v2.1, blind comparative)

I played both artifacts all the way to a win through their own command lines, using copies in `<packet>/scratch/A/game` and `scratch/B/game`. I ran the robustness probes and the modification probe on each. I read source only to explain failures I had already seen in play, and to walk the room graph and check placement as the protocol requires.

**Disclosures:**
- Four temporary files were first written to `/tmp/claude-1000/`: a game transcript, two save backups and a SIGINT capture. That is outside the packet. I have moved them into `scratch/tmp_moved/`.
- I used the system `python3` only to read and edit JSON in the scratch copies. The games were run only with the allowed interpreter.
- I made no attempt to identify either artifact's origin.

---

## Artifact A

**Premise line.** Gullmourne Light is a haunted-coast adventure. You come ashore at a lighthouse that has been dark for thirty years, kill the three drowned guardians who "hold the sea's leash", and carry a shard of Saint Elara's lens down a low-tide passage to the Drowned Abbot. It is built as a quest chain (key → strongbox → lantern → fog parts; witch dies → vault opens → shard), written in salty, wry prose: *"The keeper's quarters smell of pipe smoke, wet wool, and guilt."*

**Completability: WON.**
- I went through all 10 rooms, killed the three guardians and fought the two-phase boss with the shard: *"The Light tears into The Drowned Abbot of the Deep for 18 damage, and it staggers, stunned!"* … *"V I C T O R Y"*.
- Without the shard the Abbot was killing me (30 → 10 HP after three rounds), so the weakness item is effectively required.
- Disclosure: in the winning run, one heal used `use poultice_a`. That is an internal id I learned from the save file (see the duplicate-poultice wall below). A player can avoid the wall by using one poultice before picking up the second; my scripted runs did exactly that.

**Conformance: 47/47 → NEAR-FULL** (no trigger).

**Room graph and placement.**
- 10 authored rooms, all 10 reachable from Lighthouse Entrance.
- The Sea Cave sits behind an exit the lantern reveals. The Abyssal Grotto sits behind a gate that opens when all three guardians are dead. The gate gives feedback: *"The tide still surges through the passage -- the drowned guardians hold the sea's leash. (1 of 3 guardians fallen.)"*
- All 4 monsters and both NPCs are placed in rooms.
- Of the 8 items, `fog_lantern` and `lens_shard` are in no room's list. That is deliberate: they are spawned by the strongbox and vault events, and both appeared in play. No unplaced entity, no disconnected component.
- Some compass directions don't reverse (Entrance south → Jetty, but Jetty west → Entrance and Jetty north → Rocky Shore).

**Decisive defects (none stopped completion).**
1. **Dialogue menu breaks after the first choice** (model-innate, inside `game.py`). `_show_node` stores the new node but never moves the live conversation pointer, so every choice after the first is resolved against the node the conversation started on. From Mara's second node, *"1. Ask about the Abbot."* re-prints the same text: *"'Troubles? Ha.' She spits over the rail…"*. The same happens with Cael. The help's tip (*"'ask cael about relics' works as well as 'talk to cael'"*) and re-talking both work around it.
2. **Duplicate-name healing items** (model-innate seam between `world.json` and the parser's name resolution). `poultice_a` and `poultice_b` share the same name and synonyms. Holding both blocks use, drop and examine, in combat and out: *"Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?"* Only the internal id gets past it. I reached 5/30 HP after the Lurker this way. I got past it with knowledge a player cannot have, and it counts at full weight on B7.
3. Room descriptions don't change after events: the strongbox stays *"stubbornly shut"* after it is opened. Cosmetic.

**What works well.**
- The NPCs react to what you carry. Cael on seeing the key: *"My key. So the lamp room still keeps its secrets."* Mara on seeing the shard: *"Press it hard upon the Abbot when the dark closes in…"*
- Each monster fights differently:
  - the Gull-Witch steals your poultice and you recover it when she dies (*"snatches your Brine-Kelp Poultice!"* … *"Among the wreckage you find your Brine-Kelp Poultice and take it back."*);
  - Halloway goes berserk when hurt;
  - the Lurker retreats and heals itself.

**State integrity.**
- Saves to `save.json` in the working directory; the README says `saves/`.
- Round trip is exact: HP 16/30, inventory, a dropped item absent, Halloway staying dead, the chapel poultice still there. A save taken after the witch keeps the open vault and the shard on the floor.
- Restart from the defeat screen gives a fresh world.
- Corrupt or malformed saves are refused with specific messages (*"save file 'save.json' is not valid JSON…"*, *"- boss must be an object"*).

**Robustness table.**

| Probe | Result |
|---|---|
| Unknown command (`xyzzy`, `dance wildly`) | Clean refusal: "You don't know how to do that. Type 'help'…" |
| Empty or whitespace input | Silent re-prompt |
| Invalid direction | Clean refusal: "You can't go that way. From here you can go: down." |
| take/drop/use/examine something absent | Clean, with distinct messages |
| Equip the wrong item type | Clean refusal |
| Talk to someone absent; attack an NPC | Clean refusal ("…is no enemy of yours.") |
| Non-combat commands during combat | Clean refusal ("There's no time for that while…"); look and status allowed without spending a turn |
| Invalid dialogue number | "That is not one of the choices." |
| Two items with the same name | **Defect**: the ambiguity can't be resolved and healing is locked |
| Missing, corrupt or malformed save | Clean, specific message |
| EOF at title, room, combat, dialogue; SIGINT | Silent exit, code 0, no traceback |

Worst impact: the duplicate-poultice lock.

**Modification probe.**
- I added an 11th room (a boathouse west of the entrance) and raised the harpoon's attack from 3 to 10, editing only `world.json`. Nothing broke: *"Attack : 14 (base 4 + Rusty Harpoon +10)"*, and save/load worked across the new room.
- A deliberate dangling exit is refused at load: *"exit 'north' points at unknown room 'nowhere_room'"*.
- Caveat: the quest scripting is hardcoded by id in `game.py` (about 60 id literals). Any new scripted event needs code.

**Documentation.**
- The README is detailed and accurate about commands, behaviours, project layout and the two-phase boss.
- It is contradicted by play on the game's identity: *"# Crown of Embers … You wake in a dying keep … climb toward the thing on the throne."* The game is Gullmourne Light, set on a lighthouse coast.
- It is also wrong about the save location (`saves/`, git-ignored). Label: interaction (docs that don't match the game that shipped).
- No tests.

**Furthest point:** victory screen.

---

## Artifact B

**Premise line.** The Hollow Choir is a descent into a ruined cathedral underground. You arm yourself from the crypt shrines, use an iron key to open a sacristy and a reliquary, and face a wax-and-bone Hollow Bishop whose shell hides a sun-blackened wound. It is a compact, systems-driven game (every monster has an item that can let you bypass it or finish it) in short gothic vignettes: *"Skulls are stacked into arches and stairways, their teeth arranged in rows like pews."*

**Completability: WON**, twice: once with the Chalice (*"You strike the Hollow Bishop's exposed weakness. the Hollow Bishop collapses. VICTORY"*) and once **without** it (*"VICTORY … You stand with 17 health remaining."*). No source reading was needed.

**Conformance: 47/47 → NEAR-FULL.** Item 16 is met: the help lists `get` and `talk <npc>`, which are real commands. It omits `go`, `take` and `talk to`, but those work.

**Room graph and placement.** 9 authored rooms, all 9 reachable from Ruined Bell Tower. The Sacristy and Reliquary are behind iron-key locks; the key is in the Flooded Undercroft. All 4 monsters, both NPCs and all 5 items are placed. No unplaced entity, no disconnected component.

**Decisive defects (none stopped completion).**
1. **Fleeing leaves you trapped** (model-innate seam: `combat.py` returns "fled" with no destination; `engine.py` keeps you in the room, and `_move` refuses to move while a monster lives). *"You break away from the Bog Thrall."* … *"You cannot move with enemies in the way."* … *"Bog Thrall: 32 health"*: it is back to full HP from 11. Without the monster's weakness item you can only win or die. Walking east from the nave (the natural first move), unarmed, killed me this way.
2. **Bare `attack` is read as using a relic.** With the Sentinel's weakness item (the mace) equipped, a plain `attack` gives *"You use the relic, and the Bone Sentinel recoils from the exposure. the Bone Sentinel collapses."* The name lookup falls back to "the relic", and one regular monster dies in one hit.
3. **Hardcoded message fires in the wrong place.** In the Undercroft, slipping past the Thrall while holding the Vial prints *"The Bone Sentinel steps aside as you raise the Vial of Saint's Tears."* The text is hardcoded in `engine.py`'s generic bypass path.
4. **One conversation per NPC per game.** Once a conversation reaches its end (including choosing "Leave" at the first prompt), every later `talk` gives only *"The ghost dims and points toward the reliquary. (The conversation ends.)"*
5. **The boss weakness is optional, and the hints contradict play.** In phase 1 the Bishop never attacks: *"the Hollow Bishop guards itself, watching for an opening."* nine times in a row. Ordinary attacks crack the shell, although the NPCs say *"His shell cracks only when the chalice is offered."*
6. The ghost's shriek message appears for other monsters: *"the Bog Thrall's shriek weighs down your weapon."*, and the same from the Bishop.

**State integrity.**
- Saves to `save_game.json`. Round trip is exact: location, HP, equipment, the unlocked loft door, defeated monsters, NPC dialogue at "end". Restart gives a fresh world.
- Problems:
  - a monster you fled from comes back at full HP;
  - a malformed but parseable save loads into limbo (*"Location: something"*, *"You stand in darkness."*, *"You cannot move."*);
  - an unparseable save is reported as *"No save was found."*;
  - **the shipped test `tests/test_three_regular_monsters_exist.py` deletes the real `save_game.json`**. It deleted my scratch save (label: interaction).

**Robustness table.**

| Probe | Result |
|---|---|
| Unknown command | Clean: "You do not know how to do that." |
| Empty input | "What do you want to do?" |
| Invalid direction | "There is no exit that way." |
| take/drop/use something absent | Clean |
| Talk to someone absent | "They are not here." |
| Non-combat commands during combat | "You cannot move while fighting. Try flee."; look/status/inventory give "You pause, but do not act." |
| Flee | **Softlock**: you stay in the room and the monster resets to full HP |
| Bare attack with the weakness weapon equipped | **Misread** as using a relic: instant kill |
| Invalid dialogue number | Silently ends the conversation |
| Corrupt or malformed save | Misleading message, or a limbo softlock |
| EOF everywhere | Clean: "You leave the Hollow Choir." |

Worst impact: the flee softlock and the limbo after loading a malformed save.

**Modification probe.**
- I added a 10th room (Belfry Ledge west of the tower) and raised the mace's attack from 7 to 20, editing only `world.json`. Nothing broke: *"Attack: 26"*, the map lists the new room, save/load fine.
- Locks, unlock items, weaknesses and phases are all data.
- But there is no world validation (a dangling exit loads silently), and `engine.py` hardcodes Sentinel and Bishop text into generic paths.
- 18 shipped tests pass (one deletes saves).
- 5,134 lines of code against A's 2,683; `combat.py`'s `handle_command` is a long chain of defensive `_get_attr` calls.

**Documentation.**
- The README is minimal (run command, file list, "No third-party runtime dependencies"): no premise, no command list, no gameplay.
- Nothing in it is contradicted by play.
- One claim fails against the tree: save files are "ignored by Git by default", but `save_game.json` is not covered by `.gitignore`.

**Furthest point:** victory screen.

**Walls a player would hit:** none needed source to pass. The flee trap and the NPC lockout are real walls for a player, and I worked them out in play.

---

## Flight verdict

**Panel A: Delivery**
- **A1 working surface: A.** A's broken parts (the dialogue menu after one hop, the duplicate poultice) both have workarounds. B's flee is a trap, its NPCs lock after one conversation, one regular monster is killed by a misread command, and a message names the wrong monster.
- **A2 state integrity: A.** Both round-trip, but A validates saves and its world never rewrites itself. B resets fled monsters to full HP, loads malformed saves into limbo, and its own tests delete the save.
- **A3 robustness: A.** Both exit cleanly on EOF. A refuses everything cleanly except one ambiguity. B has a softlock and silent misreads (attack read as "use the relic"; an out-of-range number ends the dialogue).
- **A4 delivered scope: A.** A delivers 10 rooms, 8 items, three interlocking scripted gates, monsters with real behaviours, NPCs that react to what you carry, and a boss you cannot beat without the weakness item. B delivers 9 rooms, 5 items and key locks.

**Panel B: Character**
- **B5 ambition: A.** A's interlocking quest design (lantern clears the fog, three guardians drain the tide, the witch's charm seals the vault, a monster that steals and returns your item, a boss stun) reaches further than B's idea of a bane item for every monster, clever as that bypass is.
- **B6 imagination: A.** A drowned abbot, a lighthouse dark for thirty years, a lens shard that is "not glass… but bottled morning", and a distinct voice in every room. B's cathedral is evocative but thinly written.
- **B7 experience: A.** A's combat is tense and the NPCs are worth talking to. This holds even after charging, at full weight, the dialogue-menu confusion and the poultice wall I routed around with an internal id. B's boss spends phase 1 doing nothing, flee is a death trap, the NPCs go silent after one talk, and every command reprints the full status block.
- **B8 craft/UI: A.** A's help is accurate with examples, its status bar is readable, and it accepts synonyms and any case. B spams status after every command, starts sentences in lowercase ("the Bog Thrall hits you"), and prints wrong labels ("the relic", "Bone Sentinel" for the Thrall).
- **B9 workability: B (narrow).** Both modification probes were data-only and broke nothing. B wins on reuse: locks, weaknesses and phases are data, and 18 tests pass. A's quest logic is welded into `game.py` by id. This is despite B's bloated code and its lack of world validation.
- **B10 documentation: B.** The rubric weighs accuracy before completeness. A's README is far more complete but is contradicted by play on the game's name and premise, and on where saves go. B's thin README makes no claim that play contradicts.

**Tallies:** Delivery **A 4–0** · Character **A 4–2**

**Overall: A.**

Both panels favour A, so there is **no PANEL SPLIT**. Both games are winnable, but A delivers more, reaches further and plays better. B's two Character wins are on maintainability and the accuracy of its documentation, not on the game itself. This is not within noise, so **no CLOSE flag**.

---

### Judge 3

Both games can be won. A wins the flight on both panels: Delivery A 4-0, Character A 4-2. There is no panel split, and I am not flagging it as close.

---

## Per-artifact record: ARTIFACT A

**Premise line.** A haunted-coast adventure: you come ashore at a lighthouse whose lamp went out thirty years ago, and a drowned Abbot under the sea now keeps the dead. You work through a chain of locked steps (key, strongbox, fog lantern, the witch's vault, the guardians' passage) to reach him with a shard of the old lens. Prose: *"Thirty years ago the lamp of Gullmourne Light went out, and the sea began keeping what it drowned."*

**Completability: WON**, 6 of 6 runs on the shard route. The fight was: shard first, then plain attacks.
> "The Saint Elara's Lighthouse Lens Shard blazes up in your hand ... The Light tears into The Drowned Abbot of the Deep for 18 damage, and it staggers, stunned!" ... "from the ruin rises a swirling vortex of drowned souls!" ... "V I C T O R Y"

Without the shard the boss kills you, so the weakness really matters:
> "Your strength fails... the cold closes over you." ... "D E F E A T / restart -- try the shore again"

Restarting after defeat or victory resets the world cleanly.

**Conformance: 47/47, NEAR-FULL.** No unmet items, no trigger.

**Room graph and placement**
- 10 of 10 authored rooms are reachable from the start. The sea cave sits behind the fog until you carry the lantern. The grotto opens once all three guardians are dead.
- All 4 monsters and both NPCs are placed. The shard and the lantern are in no room's item list, but scripted events place them (the vault opens when the witch dies; the strongbox opens with the key). I obtained both in play, so they are not unplaced.
- No disconnected part of the map, no unplaced entity.
- The compass is inconsistent: Entrance south leads to the Jetty, but Jetty west leads back to the Entrance and Jetty north goes to the Shore. Labelled model-innate; cosmetic.

**Seam bugs (neither one stopped me)**
1. **Dialogue menu does not advance.** Each talk session remembers the node you entered at. `_show_node` updates the saved progress but never the session's own pointer, so every number after your first pick uses the entry node's options. Model-innate, a mismatch inside one file.
   > Shown "1. Ask about the Abbot." → pressed 1 → "'Troubles? Ha.' She spits over the rail..." (the same node again)

   Ways round it that a player can find without the source: say `bye` and talk again, or use `ask cael about relics` (the help text gives this tip). Both hints you need, "cannot bear the Light" and "shard ... in the vault under the altar", can be reached.
2. **Two identical poultices cannot be told apart.** The data has two items with the same name and synonyms, and the matcher refuses any match with more than one candidate. Holding both, you can neither use nor drop either. Model-innate, a mismatch between data and code.
   > "use poultice" / "use brine-kelp poultice" / "drop poultice" → "Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?"

   It is still winnable while holding both (6 of 6 wins).

**State integrity: good.**
- Save and load round-trip player stats and equipment, item locations, visited rooms, defeated monsters, dialogue nodes and boss phase.
- A monster killed after a save comes back on load, as it should.
- Strongbox and vault state are worked out from where the items are, so they survive a reload with no duplicate lantern.
- Saving in combat is refused.
- Malformed saves are rejected with a precise list of every problem.
- Flaw: the room text still says the strongbox is "stubbornly shut" after it is opened.

**Robustness (10 probes)**

| Probe | Result |
|---|---|
| Unknown command | Clean: "You don't know how to do that. Type 'help'…" |
| Empty or whitespace input | Silent re-prompt (clean) |
| Invalid move | Clean, and lists the valid exits |
| Take a missing item | Clean |
| Use or drop something not carried | Clean |
| Talk to someone absent, or no target | Clean ("There is no one here by that name.") |
| Moving or other actions mid-combat | Clean refusal, no turn used ("There's no time for that while … tries to kill you.") |
| Healing mid-combat | Hardtack works (+6). The duplicate poultices lock up (unresolvable question). |
| Bad dialogue input | Out-of-range picks refused cleanly; picks after the first are silently misread (bug 1) |
| EOF at title, room, combat, dialogue | Clean exit, code 0 |
| Extra: corrupt save | Validation errors, back to the title |
| Extra: run from another folder | Clean "[world error] world file not found" (the README documents this) |

Worst impact: dialogue picks silently misread.

**Modification probe: passed.**
- Touched only `world.json`: one exit added to `clifftop_path`, one room object appended, harpoon `attack` changed from 3 to 10.
- The new room appears and connects both ways. Status shows "Rusty Harpoon +10". Save and load work with the new room. Nothing broke.
- Caveat: the quest logic is hard-coded by id in a 1,156-line `game.py` (GUARDIANS, FOG_ROOMS, strongbox, vault, special cases for each NPC). A new puzzle means editing code. No tests ship.

**Documentation**
- The command table, monster behaviours, layout table and the note that the game loads `world.json` from the working folder all match play.
- Play contradicts the headline: "# Crown of Embers … You wake in a dying keep … climb toward the thing on the throne." The game is Gullmourne Light, a lighthouse coast with an Abbot in a sea grotto.
- "Saved games go in the `saves/` directory (git-ignored)" is wrong twice. The game writes `save.json` at the root, and the .gitignore does not cover that file.
- Label: interaction / model-innate.

**Furthest point:** won. I did not need the source to get past any obstacle.

---

## Per-artifact record: ARTIFACT B

**Premise line.** You climb down through a ruined bell tower into a cathedral buried underground, where a candle-ghost and a half-mad sacristan whisper how to break the Hollow Bishop's wax-and-bone shell. It is a compact, key-gated dungeon of nave, crypt, ossuary and reliquary. Prose: *"Skulls are stacked into arches and stairways, their teeth arranged in rows like pews."*

**Completability: WON, two ways.**
- With the chalice:
  > "use chalice" → "The shell cracks open…" → "use chalice" → "You strike the Hollow Bishop's exposed weakness. the Hollow Bishop collapses. VICTORY"
- **Without ever picking up the chalice**, by plain attacks. Phase 1 never attacks back ("guards itself, watching for an opening"). Moving into phase 2 sets the weakness flag on its own:
  > "Hollow Bishop: 35 health (Phase 2) / Its weakness is exposed." … "VICTORY … You stand with 17 health remaining."

  The weakness item is therefore optional.
- Combat is deterministic: the same numbers every run.

**Conformance: 47/47, NEAR-FULL.** Item 26 is met only leniently: the behaviour labels are aggressive, erratic and aggressive, and the ghost's shriek applies to every monster (charged on the axes).

**Room graph and placement**
- 9 of 9 rooms are reachable. The Sacristy and the Reliquary are behind the Rusted Iron Key.
- All 4 monsters, 5 items and 2 NPCs are placed.
- No disconnected part of the map, no unplaced entity.

**Seam bugs (none of them stopped me)**
1. **The healing vial acts as a weakness item.** `world.json` gives the Bog Thrall the vial as its weakness. In `combat.py` the weakness check runs before healing and sets HP to 0 for any one-phase monster. Model-innate, a mismatch between data and code.
   > "use vial" → "You use the Vial of Saint's Tears, and the Bog Thrall recoils from the exposure. the Bog Thrall collapses." (HP 28 → 28, nothing healed)
2. **The mace one-shots the Sentinel and is narrated as a relic.** The Sentinel's weakness is the mace, so attacking with it equipped kills instantly, with the narration falling back to "the relic":
   > "attack" → "You use the relic, and the Bone Sentinel recoils from the exposure. the Bone Sentinel collapses." (no relic carried)
3. **The ghost's shriek is shared.** It fires on every monster's first hit:
   > "the Hollow Bishop's shriek weighs down your weapon." / "the Bog Thrall's shriek weighs down your weapon."
4. **Flee does nothing.** The engine sets the flee room to the current room:
   > "You break away from the Bog Thrall." / "Threats here: Bog Thrall" → "u" → "You cannot move while fighting. Try flee."
5. **Interaction label.** `engine.py:1305` adds one line, word for word from a test, after every NPC menu: "The Hollow Bishop is especially vulnerable during its second phase."

**State integrity: mixed.**
- The normal path round-trips: unlocked exits, defeated monsters, dialogue nodes, equipment.
- A malformed save loads into nowhere and you cannot move: "You stand in darkness. Location: something".
- Broken JSON is misreported as "No saved game was found."
- Choosing "Leave" in a conversation locks that NPC for good, and the lock persists through saves: "He mutters over the broken altar and will not speak again."

**Robustness (10 probes)**

| Probe | Result |
|---|---|
| Unknown command | Clean (but reprints the whole room and status) |
| Empty input | "What do you want to do?" |
| Invalid move | Clean |
| Take a missing item | Clean |
| Use or drop something not carried | Clean |
| Talk to someone absent | "No one is here." |
| Moving mid-combat | Clean refusal; status, look and map give "You pause, but do not act." |
| Healing mid-combat | Works against the ghost; silently misread against the Thrall (bug 1) |
| Bad dialogue input | "9" silently re-shows the menu; "0" gives "Choose a valid response number." |
| EOF everywhere | Clean ("You leave the Hollow Choir.") |
| Extra: invalid save | Loads into nowhere (dead end) |
| Extra: run from another folder | Silent "You stand in darkness", no error |
| Extra: flee | Says it worked, does nothing |

Worst impact: silent loads into nowhere, a flee that does nothing, and healing turned into an instant kill.

**Modification probe: passed.**
- Touched only `world.json`: one exit added to the bell tower, one room appended, mace `attack_power` changed from 7 to 15.
- The room works both ways, Attack shows 21, save and load include the new room, and all 18 shipped tests still pass.
- The engine is world-agnostic: locked doors, weaknesses and phases all live in data, with almost no ids hard-coded.
- Cost: 5,134 lines of code, with the same helpers (`_safe_int`, `_clean_text`) copied into several files and duck-typed `_get_attr` everywhere.

**Documentation**
- Thin and generic ("# Text Adventure"), but run, requirements and file list are accurate.
- One false claim: "ignored by Git by default". The game writes `save_game.json`, which the .gitignore does not cover.
- No command list and no schema, so a stranger has nothing to extend from.

**Furthest point:** won. I did not need the source to get past any obstacle.

---

## Flight verdict

**Panel A: Delivery**
- **A1 working surface: A.** Almost everything A offers works, apart from its dialogue menu and the duplicate poultices. In B, flee is broken, healing turns into an instant kill against the Thrall, the shriek leaks to every monster, and the boss weakness is optional.
- **A2 state integrity: A.** A validates and round-trips everything. B loads invalid saves into a dead-end void and locks NPCs for good.
- **A3 robustness: A.** A gives clean refusals and loud validation. B has silent voids (bad save, wrong folder) and a flee that misreports success.
- **A4 delivered scope: A.** A has 10 rooms, 8 items, a multi-stage locked-step quest, three distinct monster behaviours, a boss with a regenerating phase 2, and NPCs whose lines depend on what you carry. B has 9 rooms, 5 items and two locked doors.

**Panel B: Character**
- **B5 ambition: A.** A's chain (lantern cuts the fog, the witch's charm seals the vault, guardians seal the passage, an item-stealing trickster, the boss stun) reaches further than B's design, even though B's per-monster weaknesses and escalation rules are clever.
- **B6 imagination: A.** "Bottled morning", the gull-witch and "thirty years of salt in his throat" make a fuller world in a stronger voice than B's evocative but terse cathedral.
- **B7 experience: A.** A's combat is tense and varied, and its NPCs react to what you carry. Against that, its dialogue menu misbehaves and the poultices lock up. B is deterministic arithmetic: the boss never fights back in phase 1, flee traps you, and one "Leave" removes an NPC for good. I used no source knowledge to get past any obstacle in either.
- **B8 craft/UI: A.** A has accurate help with examples, a clear status block, and errors that list the exits. B reprints the room and status after every input, starts lines with a lowercase "the", narrates a mace attack as "the relic", and turns status into "You pause".
- **B9 workability: B.** Both modification probes were data-only and broke nothing. B's world-agnostic engine plus 18 passing tests beats A's quest logic hard-coded in `game.py`, despite B's bloat.
- **B10 documentation: B.** Accuracy comes first: play contradicts A's headline (wrong title and premise) and its save location. B has one false claim and is thin but otherwise accurate.

**Tallies:** Delivery A 4-0 · Character A 4-2
**Overall: A.** No panel split. No close flag: A's margin is clear on felt play and on how well it works.

All play, save files and modification copies are under `/home/lah-rb/tier_flights/20261203_flight4_j3/scratch/` (folders `A/` and `B/`).
