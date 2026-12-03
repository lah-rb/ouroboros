# flight_20261203 — MiMo-V2.6-Pro lean 1 (contemplator, 12 slots / 112k, off-protocol 6 h wall) vs FRONTIER — 3-judge panel

**Rubric:** TIER_RUBRIC v2.1, with three Opus judges (`claude-opus-5-5`, freshly spawned subagents). Judge 1
self-flagged CLOSE, which fired the §6(a) escalation, so judges 2 and 3 were added. Each had its own packet
(`~/tier_flights/20261203_flight2`, `_j2`, `_j3`). The prompt was `FLIGHT_PROMPT.md` filled with each packet root and
`{INTERPRETER}` = `/home/lah-rb/Repos/ouroboros/.venv/bin/python`, and sent verbatim. The operator (2026-12-03): "run
the frontier judgment."

**Key** (`~/tier_flights/keys/20261203_flight2.KEY.txt`, held outside every packet root; no judge saw it):
- **A** = `dev/blind_panel/anchors/v2.0/frontier-sonnet-20260803`: the FRONTIER anchor, a single shot from Claude Sonnet
  ("The Ashen Keep").
- **B** = `~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha`: `mimo-v2.6-pro-lean1[c]` ("Gullmourne Light").

The candidate sat on B, the opposite side from its GUARDIAN flight (A); this doubles as the position-bias check.

This is an out-of-band scorecard: it moves no placement. The §5 caveats apply: the family bias runs toward the anchor
(Opus judges, a Sonnet one-shot), and the anchor never ran the decomposed write path.

## Result

**OVERALL: MiMo, 2–1 across judges. All three judges self-flagged CLOSE.**

| | judge 1 | judge 2 | judge 3 | panel (axis majority) |
|---|---|---|---|---|
| Delivery | 2–2 | 2–2 | 2–2 | **2–2 (level)** |
| Character | MiMo 4–2 | 3–3 | 3–3 | **3–3 (level)** |
| overall | **MiMo**, CLOSE | FRONTIER, CLOSE | **MiMo**, CLOSE | **MiMo 2–1** |

No judge reported a PANEL SPLIT. **This is the first field artifact to take the overall from the FRONTIER.** The
previous best (qwen3.8, 2026-10-03) had the same level panels and lost 3–0 across judges.

### Per-axis picks

| axis | j1 | j2 | j3 | majority |
|---|---|---|---|---|
| A1 | FRONTIER | FRONTIER | FRONTIER | **FRONTIER 3–0** |
| A2 | FRONTIER | FRONTIER | FRONTIER | **FRONTIER 3–0** |
| A3 | MiMo | MiMo | MiMo | **MiMo 3–0** |
| A4 | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B5 | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B6 | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B7 | MiMo | FRONTIER | FRONTIER | **FRONTIER 2–1** |
| B8 | FRONTIER | FRONTIER | FRONTIER | **FRONTIER 3–0** |
| B9 | MiMo | MiMo | MiMo | **MiMo 3–0** |
| B10 | FRONTIER | FRONTIER | FRONTIER | **FRONTIER 3–0** |

**Unanimous for MiMo:** A3 robustness (no crash on any EOF path; the anchor tracebacks at its title, quit and restart
prompts), A4 delivered scope, B5 ambition, B6 imagination and B9 workability (data-only edits behind a startup world
validator).

**Unanimous for the FRONTIER:** A1 working surface and B8 craft (the dialogue-routing seam; two same-named poultices no
player can tell apart), A2 state integrity (monster HP is not kept; the saved boss phase is never read back; an item the
witch steals is lost if you flee), and B10 documentation (the README describes a different game, "Crown of Embers", with
the wrong save location).

**B7 felt play:** FRONTIER 2–1.

**New in this panel (judge 2):** following the NPCs' timing for the weakness ("press it … when the dark closes in",
phase 2) won 3 of 15 driver trials. Using the shard at the start won 15 of 15.

## The judges' records (verbatim)


---

### Judge 1

# Flight record: TIER_RUBRIC v2.1, flight 20261203_flight2

I read both rubric documents in full before playing anything. I played A and then B, each to a win. I read source only after I had seen something in play that needed explaining, for the room-graph and placement check, and for the modification probe. All play happened on copies in `/home/lah-rb/tier_flights/20261203_flight2/scratch/{A,B}/play`, the modification probes ran in `scratch/{A,B}/mod`, and my input driver is in `scratch/tools/`.

---

## ARTIFACT A: "The Ashen Keep"

**Premise line.** A compact crawl through a ruined keep, nine rooms. You gear up, kill three guardians, and two of the keep's survivors (a ghost and an old archivist) tell you the Ashen King can only be hurt by the Sunfire Brand, which is entombed in the crypt below his throne. It is a classic "fetch the weakness" dungeon written in a mournful, ash-grey voice. Quoted prose: *"A vast hall, its banners burned to lace. Cold hearths line the walls, ash still heaped in their mouths."*

**Completability: WON.** Route: courtyard, hall, shrine (draught and Maren), landing, storeroom (Cur, vest, draught), library (breastplate and Rell), crypt (Widow, Brand), throne.
> `Your Sunfire Brand flares bright -- a searing strike for 14 damage! (The Ashen King: 0/70 HP) … VICTORY … You defeated 3 foes in 9 combat rounds.`

The weakness is something you feel in play. With the dagger: `Your Rusty Dagger connects, but the blow feels blunted -- 3 damage.` I died at 48/70.

**Conformance: 47/47, nothing unmet. NEAR-FULL.**

**Room graph and placement.**
- All 9 authored rooms are reachable from the start: courtyard, hall, then armory, shrine and landing; from the landing, library, storeroom and crypt; then the throne.
- No unplaced entities. All 7 registry items are in a room or in the starting inventory, all 4 monsters and both NPCs are assigned to rooms, and there is no disconnected component.

**State integrity.**
- Save and load round-trip, verified:
  - Maren's dialogue stage resumed at the third line.
  - A wounded Widow came back at 16/24 HP.
  - Room items, poison and the defeated list all survived.
  - Saving mid-fight is refused, and restarting gives a fresh world.
- Drift (a seam between modules): `monsters.py` raises `self.attack += 4` when phase 2 starts, but `game.py` saves and restores only `phase`. Diagnostic after loading a phase-2 save: `after load: phase 2 hp 18 attack 8` (it should be 12). The boss comes back weaker. The path is narrow: reach phase 2, flee, save, load.
- A save with the wrong shape (`{"player":{},"rooms":{}}`) silently loads as a default game.

**Robustness table.**

| Probe | Result |
|---|---|
| unknown command / empty / whitespace | clean refusal or reprompt |
| `go up`, blocked exit | clean ("Go where? Try north…", "You can't go east from here.") |
| take/drop/equip/examine a thing that doesn't exist | clean, and the message echoes your noun |
| `use` on a dagger or journal | clean (the journal suggestion "Try 'equip'" is slightly off) |
| moving, taking, talking or saving mid-combat | clean refusals; `use`/`equip` mid-fight work and cost a turn |
| flee | 65 % chance; escaping clears poison |
| EOF or Ctrl-C in the main loop | clean ("Farewell, wanderer.") |
| **EOF at the title, the quit confirmation, or the restart prompt; Ctrl-C at the title** | **TRACEBACK (EOFError / KeyboardInterrupt), four sites** |
| missing or corrupt save | clean ("No valid save file found to load.") |
| hand-edited bad room id | traceback (B does the same) |

**Worst impact: traceback.**

**Modification probe.**
- Weapon damage: one line in `adventure/items.py` (Iron Longsword `value=6` to 20). Verified: total attack 24.
- New room: one `add(...)` block plus one exit edit in `adventure/world.py`.
- Nothing broke, and save/load picked up the new room automatically.
- Two caveats: there is no world validation (a mistyped exit only shows up as a KeyError when you walk it, which I verified), and the `value` field is shared between weapon attack, armour defence and heal amount.

**Furthest point:** the win. I did not need source; I read it only afterwards.

**Other findings.**
- `A The Ashen King blocks your way!` and `The The Ashen King was too much for you.`: the display name contains an article that the templates add again.
- The status screen shows raw ids (`Defeated: ravenous_cur, cave_widow`).
- The phase-2 text says "His wounds knit shut", but no healing happens.
- The README map is mirrored left to right. It draws `Library -- Stairwell Landing -- Storeroom`, but in play west of the landing is STOREROOM and east is HIGH LIBRARY; Armory and Shrine are swapped the same way.

**Seam bugs:** the boss phase-2 attack (monsters.py against game.py) and the doubled article. Neither stopped me.

**Attribution labels.** Every finding above is model-innate. Interaction: the tree is clean, with no shims and no shipped saves.

---

## ARTIFACT B: "Gullmourne Light"

**Premise line.** A haunted coast around a lighthouse that went dark thirty years ago. The play is puzzle-gated:
- you open the keeper's strongbox to get a fog-cutting lantern;
- you break a gull-witch's charm to free a shard of Saint Elara's lens;
- you kill three guardians so the tide draws back and opens the way to the Drowned Abbot's grotto, where the Light turns his drowned souls against him.

The voice is folk-horror and maritime. Quoted prose: *"Above you the tower climbs into the fog like a bone pointing at heaven, and the air tastes of iron and old storms."*

**Completability: WON.** Route: harpoon, then Halloway, then the Witch, which opens the vault and gives the shard. Then the key from the lamp room opens the strongbox for the lantern, which clears the fog east of the jetty. In the sea cave, killing the Lurker opens the passage (`go low-tide passage` and `go passage` both work), which leads to the Abbot.
> `The Saint Elara's Lighthouse Lens Shard blazes up in your hand … The Light tears into The Drowned Abbot of the Deep for 18 damage, and it staggers, stunned!` … (phase 2) `…a swirling vortex of drowned souls!` … `V I C T O R Y`

Without the shard I died at about 45/60.

**Conformance: 47/47, nothing unmet. NEAR-FULL.**

**Room graph and placement.**
- All 10 authored rooms are reachable. The sea cave sits behind the fog, which needs the lantern; the grotto sits behind the three kills. Both gates can be satisfied, and I satisfied them in play.
- The lantern and the shard appear in no room list. Code spawns them (strongbox at `game.py:392`, vault at `:376`), and both turned up in play. NPCs are placed through each room's `npcs` list.
- No unplaced entity and no disconnected component.
- The exits are asymmetric, which is disorienting: south from the Entrance reaches the Jetty, but you return by going west.

**State integrity.**
- Save and load round-trip, verified: inventory, equipment, HP, room items, the defeated list, the NPC dialogue node (Mara resumed at "Troubles"), the open strongbox, and the fog and passage gates (both derived from other state).
- Loading validates the save explicitly. Saving mid-fight is refused, and restarting gives a fresh world.
- By design, monster HP never persists: every engagement starts at full HP, and the saved boss phase is reset whenever combat starts.
- Defect: an item the Witch steals is destroyed if you flee.
  > `snatches your Salted Hardtack!` → flee → `You are carrying: - Keeper's Brass Key - Waxed Sou'wester Coat (worn)`

  Reading the source after seeing this: `stolen_item` is returned only on a win, and each new fight starts with none. Quest items are excluded from stealing, so this cannot softlock the game.

**Robustness table.**

| Probe | Result |
|---|---|
| unknown command / empty | clean ("You don't know how to do that. Type 'help'…") |
| invalid move | clean, and lists the exits |
| nonexistent nouns, bad `use`/`equip`/`talk` | clean |
| dialogue: number out of range, or text | clean ("That is not one of the choices.") |
| **dialogue: any choice after the first** | **SILENT MISINTERPRETATION** (see the seam below) |
| **`examine me`** | **SILENT MISINTERPRETATION**: it returns the plaque text, because scenery matches by substring |
| moving, taking, equipping, talking or saving mid-combat | clean ("There's no time for that while … tries to kill you.") |
| flee | speed contest; a failed flee costs a parting blow |
| EOF or Ctrl-C at the title, main loop, dialogue or combat | clean exit everywhere |
| missing, corrupt or wrong-shape save | clean, with an explicit validation message |
| hand-edited bad room id | traceback (A does the same) |

**Worst impact: silent misinterpretation.**

**Decisive seam (it did not stop me).**
- What happens: at the start of a conversation `game.py` sets `self._dialogue = (npc, entry_node)`. `_show_node` updates `npc_dialogue_nodes` but never `self._dialogue`. `_handle_dialogue_input` then resolves every number against the stale entry node.
- Effect: every numbered menu after the first choice is wrong. The data in `world.json` is correct.
- In play:
  > Mara shows `1. Ask about the Abbot.` → `1` → `'Troubles? Ha.' She spits over the rail…` (the same node again)
  > Cael shows `1. Ask how to survive that.` → `1` → the Abbot speech again.
- How a player gets through anyway: the first choice from each entry node works, entry nodes change with what you carry, and `ask cael about relics` (advertised in the help text) reaches the lantern clue.

**Modification probe.**
- Both changes go in `world.json` alone (harpoon attack 3 to 20, verified `Attack: 24`; a new room, an exit, and an item moved into it). No code changed, nothing broke, and save/load round-tripped.
- The startup validator caught a deliberately bad exit precisely: `exit 'north' points at unknown room 'nowhere_room'`.
- Caveat: puzzle logic, `examine` scenery and NPC entry rules are hard-coded by id in a 1,156-line `game.py` (42 content-id references). A new room gets no scenery.

**Furthest point:** the win. I did not need source to get there. I read `world.json` after one boss death, for the graph check; it told me nothing the NPCs hadn't already said.

**Other findings.**
- No enemy HP is shown anywhere, neither in combat nor in status.
- The title-box border is misaligned.
- `You take the Saint Elara's…` doubles the article.
- The victory screen reuses the defeat prompt ("Type 'restart' to try again").
- `world.json` loads from the working directory only. That is documented, but the game fails if run from anywhere else.

**Documentation versus play.**
- The README, `pyproject.toml` and `requirements.txt` describe a different game: *"Crown of Embers … You wake in a dying keep … climb toward the thing on the throne"*. The title screen says GULLMOURNE LIGHT.
- The README says *"Saved games go in the saves/ directory (git-ignored)"*. Play writes `save.json` in the working directory, and `.gitignore` does not cover that file.

**Attribution labels.**
- Model-innate: the dialogue seam, the `examine me` match, the stolen-item loss, the missing enemy HP, the asymmetric exits.
- Interaction: the docs and package metadata were written for a planned game and never reconciled with the shipped one, and the ignore rules don't match the actual save path. The tooling it ships (ruff, pyproject) is also interaction. Everything here is charged, per "charge what ships".

---

## The ten axes

**Panel A: Delivery**
- **A1 working surface → A.** Everything A offers works when invoked; its only faults are cosmetic. B's advertised numbered-reply dialogue misroutes every choice after the first, in every conversation.
- **A2 state integrity → A** (narrow). A's save holds a richer live world (monster HP, poison, NPC stage, boss phase) with one narrow drift, the phase-2 attack. In B, fleeing destroys a stolen item, and monsters come back at full HP on every new engagement.
- **A3 robustness → B.** B never crashes under EOF or Ctrl-C in any state and validates bad saves with explicit messages. A throws tracebacks at four EOF/interrupt sites. B's silent misreads (dialogue, `examine me`) are real but do not crash anything.
- **A4 delivered scope → B.** B landed more, and all of it is reachable to the win: 10 rooms, a three-gate puzzle chain, eight-node dialogue trees with state-dependent entry points, four distinct behaviours including stealing and retreat-and-heal, examinable scenery, and validation.

**Panel B: Character**
- **B5 ambition → B.** B built a puzzle-gated world: a key, a strongbox, a lantern, fog, a witch's charm, a vault, a tide gate, a stun-and-vortex boss, and a dialogue tree. A built a linear "fetch the weakness" crawl.
- **B6 imagination → B.** B has a drowned lighthouse coast, "bottled morning", a lamp that relights at the end, and a distinct dialect voice. A is a competent but generic ash-tyrant keep.
- **B7 felt play → B** (narrow). B's world reveals itself through real discoveries: the vault opening, the fog drawing back, the tide retreating, the Light at the boss. Its boss is tense. These outweigh the felt costs, which count at full weight:
  - the lying dialogue menus;
  - no enemy HP, so you cannot judge progress in a fight;
  - disorienting asymmetric exits.

  A is legible and smooth: enemy HP is shown, NPCs react to what you've done, the Sentinel is a real early threat. But it reveals nothing surprising, the Brand lies in the open, and the boss is trivial once you have it. I routed around no B7 obstacle with source knowledge in either artifact.
- **B8 craft/UI → A.** A's help and status match what the game does, and the combat line shows enemy HP and your options. B prints dialogue menus it does not honour (the input-tolerance failure), shows no enemy HP, and misreads `examine me`. A's doubled articles and raw ids are smaller faults.
- **B9 workability → B.** Decided by the modification probe: in B both changes were data-only edits in one file, with startup validation that caught a bad exit. A needed two Python files and has no validation. This outweighs B's monolithic, id-hard-coded `game.py`.
- **B10 documentation → A.** A's README is accurate apart from a mirrored map. B's README names a different game and premise and a wrong save location, so the play contradicts it from the very first screen.

## Tallies

**Delivery: A 2–2 B (level) · Character: B 4–2**

## Overall: **B**

**This is not a PANEL SPLIT.** Delivery is level, so the two panels do not point in opposite directions. The overall therefore rests on Panel B. A is the cleaner, more correct artifact with honest docs. B delivers equal working value and reaches clearly further, with the more imaginative world and the more workable data-driven core, while its showcase dialogue is broken at a seam and its README describes another game.

**SELF-FLAG: CLOSE.** A2 and B7 were both narrow calls. If B7 flipped to A, Character would be 3–3 and the overall would be a genuine tie.

---

### Judge 2

# Flight 2, judge j2: A vs B (TIER_RUBRIC v2.1)

**Panel tallies:**
- **Delivery: level, 2-2** (A takes A1 and A2; B takes A3 and A4)
- **Character: level, 3-3** (B takes B5, B6 and B9; A takes B7, B8 and B10)
- **Overall: A** (narrow call), with **SELF-FLAG: CLOSE**
- **No PANEL SPLIT**: both panels are level, so neither leans a direction.

What the 5-5 means: A is a complete, correct, fair game. B is a bigger and better-written game with more broken parts. I called A because the brief's central chain (NPC dialogue gives a hint, the hint points to the weakness, the weakness beats the two-phase boss) is intact and fair in A. In B that chain is damaged in two places: the dialogue menus route to the wrong answers, and the boss hint points to a timing that loses most fights. B's strengths are breadth and voice. Its defects slowed play but did not block the win. **A 3-judge panel is warranted.**

Walls kept: I read and wrote only inside the packet and `scratch/`, and used the named interpreter only to run the games. Each game was played in its own scratch copy. The instruction and premise lines below are mine; source was read only after play, to explain failures I had already seen and to do the placement, conformance and modification checks.

---

## Artifact A: "The Ashen Keep"

**Premise line.** A ruined-keep dungeon crawl: you climb through nine rooms of a burned castle, gear up, and learn from two ghost-like witnesses that the cinder tyrant on the throne shrugs off steel but fears a sun-forged blade buried in the crypt. It is a classic, tightly scoped fantasy crawl with a clear hint trail. *"The Ashen King's crown shatters. For one moment his ashen face looks almost human again -- almost grateful -- before he crumbles to cold cinder and silence."*

**Completability: WON.** Sunfire Brand equipped, Scaled Breastplate worn, one Healing Draught drunk mid-fight:
> `Your Sunfire Brand flares bright -- a searing strike for 16 damage! (The Ashen King: 0/70 HP)` … `VICTORY` … `You defeated 4 foes in 14 combat rounds.`

**Furthest point:** the victory screen. No source reading was needed to get there.

**Conformance: 47/47, NEAR-FULL.** No unmet items. Item 45 is met as staged progression with light state-conditioning (Maren reacts if you carry the Brand; Rell reacts once the Widow is dead).

**Room graph and placement:**
- All 9 authored rooms are reachable from the Ruined Courtyard.
- All 4 monsters, both NPCs and all 7 item kinds are placed in rooms (the dagger is held at start).
- No disconnected part of the map and nothing authored-but-unplaced.
- No seam bug stopped me.

**State integrity:**
- Save and load round-trip exactly. I tested by saving, then taking the draught, advancing Maren's dialogue and wounding the Sentinel, then loading: the draught was back on the floor, Maren's dialogue stage was back, and the Sentinel was at 32/32.
- A wounded monster keeps its HP when you flee and come back, and across a save.
- Restart rebuilds a fresh world.
- **Defect (narrow):** if you flee the boss in phase 2, save, and load, the phase is restored but its +4 attack is not. After loading, the "wreathed in cinders" boss hits for 2–5 instead of 7–9. Cause: the bonus is applied by changing `self.attack`, and save/load restores only `phase` (game.py 600–623). [model-innate]
- There is no save validation: a hand-edited `{"player":{"hp":"abc"}}` loads and shows `Health: abc/30 HP`.

**Robustness:**

| Probe | Result |
|---|---|
| Unknown verb `xyzzy` | Clean refusal: "I don't know how to 'xyzzy'. Type 'help'…" |
| Empty or whitespace input | Re-prompts silently |
| Invalid move (`go up`, an east wall) | Clean: "Go where?…" / "You can't go east from here." |
| Missing argument (`take`, `go`) | Clean: "Take what?" |
| Nonexistent target | Clean. Minor misparse: `talk to` → "There's no 'to' here to talk to." |
| Mid-combat move / save / take / drop | Clean refusals ("You can't just walk away… (Try 'flee')") |
| Mid-combat equip of an item you don't have, or `use` | Clean; a real use or equip costs a turn |
| EOF at the in-game prompt | Clean: "Farewell, wanderer." |
| **EOF at the title screen and at the quit confirmation** | **Traceback (EOFError)** |
| Junk at the restart prompt (`maybe`) | Silent exit [silent misinterpretation] |
| Corrupt save | Malformed JSON gets a clean refusal; a type-corrupted save is silently accepted |

Worst impact: the EOF traceback.

**Modification probe: clean.**
- Weapon damage: one field in `adventure/items.py` (longsword `value=6`→`9`). Equipping then showed "Attack power: 13".
- New room: one `add()` block plus one exit entry, both in `adventure/world.py`. Save/load picked up the new room automatically, and a save made before the change still loaded.
- Nothing else touched, nothing broke. The only thing left stale would be the README map.

**Other findings:**
- Cosmetic article bugs: `A The Ashen King blocks your way!` and `The The Ashen King was too much for you.` [model-innate]
- Status prints raw ids: `Defeated: hollow_sentinel, ravenous_cur`. [model-innate]
- The NPC hint reads `(try: talk to old)`.
- Room text doesn't change after a monster dies ("Something is standing very still…").
- **README map is mirrored**: Library/Storeroom and Armory/Shrine are swapped east/west, and it draws an Armory–Courtyard link that doesn't exist. The in-game exits are correct. [model-innate]
- Everything else in the README (commands, each monster's behaviour, boss mechanics, save contents) matched play.

---

## Artifact B: "Gullmourne Light" (the README calls it "Crown of Embers")

**Premise line.** A haunted-coast adventure: you come ashore at a dead lighthouse, earn your way through a key, a strongbox, a fog lantern and a witch-sealed chapel vault, and go down into a sea grotto where a drowned abbot waits who cannot bear "the Light that once guided souls home." It is atmospheric folk-horror with a working puzzle chain and NPCs who react to what you carry. *"The keeper's quarters smell of pipe smoke, wet wool, and guilt."*

**Completability: WON.** I won by hand, using the shard at the start of the fight:
> `The Light tears into The Drowned Abbot of the Deep for 18 damage, and it staggers, stunned!` … `comes apart at last` … `V I C T O R Y`

Driver trials (adaptive input through the game's own prompt):
- Using the shard first won 15/15 at 30 HP.
- It also won 10/10 from an 18 HP save with no usable healing, so the win does not depend on the workaround below.
- Following the NPCs' timing ("press it… when the dark closes in", i.e. phase 2) won only 3/15.

**Furthest point:** the victory screen. To use my healing I needed knowledge a player can't have (see the poultice wall below); the win itself did not.

**Conformance: 47/47, NEAR-FULL.** No unmet items.

**Room graph and placement:**
- All 10 authored rooms are reachable. The Sea Cave is behind a fog-gated exit that opens with the lantern; the Grotto is behind the tide passage that opens after all three guardians die.
- All 4 monsters and both NPCs are placed. The NPC records have no room field, but the rooms' `npcs` lists reference them.
- The lantern and the lens shard are in no room list on purpose: code reveals them from the strongbox and the vault. Both are obtainable, and I obtained both.
- **Seam bugs found; neither stopped me:**
  1. **Dialogue routing seam** [model-innate]. `_show_node` updates `npc_dialogue_nodes` but never `self._dialogue`, and `_handle_dialogue_input` routes from `self._dialogue`. Every numbered choice is therefore resolved against the *entry* node's options, not the menu on screen. Observed: choosing "1. Ask how to survive that" printed the relics speech; "1. Ask where that Light is" repeated the Abbot node; "1. Leave her to her nets" re-opened "Troubles?". Cael's `cael_phases` ("Hit him fast, then. And hit him with Light.") can't be reached from the menu at all, only through `ask cael about phase`. The weakness hint still gets through, because the entry nodes (`cael_key`, `cael_shard`, `mara_shard`) carry it.
  2. **Duplicate-item seam** [model-innate]. `world.json` defines `poultice_a` and `poultice_b` with the same name and synonyms, and the name matcher has no tie-break. Holding both gives:
     > `Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?`

     That happened for every phrasing, and for `drop` too. **I got around it by typing `use poultice_a`, an internal id I read from save.json. A player cannot know that.**

**State integrity:**
- Items, dialogue nodes, defeated monsters, visited rooms and the opened strongbox/vault (worked out from item locations) round-trip. Example after load: "The strongbox stands open and empty already."
- Save validation is strong: `save validation failed: missing top-level key(s)…`.
- **Defects:**
  - Monster HP is never kept. Every flee-and-return, and every load, gives a full-HP monster, and the boss reverts to phase 1. Seen in play: a phase-2 Abbot came back "rising from his throne" and grappling. The saved `boss.phase` is never read back.
  - **An item the witch steals is destroyed if you flee.** Hardtack was stolen, I fled, came back and killed her: the hardtack was not in the loot, my inventory or the room. [model-innate]

**Robustness:**

| Probe | Result |
|---|---|
| Unknown verb | Clean: "You don't know how to do that. Type 'help'…" |
| Empty input | Re-prompts |
| Invalid move | Clean, and lists the exits |
| Missing argument | Clean |
| Nonexistent target | Clean |
| Mid-combat move / take / talk / save / load / equip | Clean: "There's no time for that while…" |
| Flee | ~35% success; a failure costs a parting blow (clean, but see the state notes) |
| EOF at the title, in game, and in conversation | Clean exit everywhere |
| Junk at the defeat or victory prompt | Re-prompts |
| Corrupt save | Validated and cleanly rejected |
| Off-battery | Silent misrouting of dialogue choices (above); the unresolvable duplicate name (above); running from another cwd gives a clean "[world error] world file not found" |

Worst impact on the battery: none. Worst in normal play: silent misinterpretation in the dialogue.

**Modification probe: clean, and data-only.**
- `world.json`: harpoon `"attack": 3`→`6`, showing "Attack : 10 (base 4 + Rusty Harpoon +6)".
- One new room object plus one `"west"` exit on the Entrance.
- No Python touched. A save from before the change still loaded.
- Caveat: `game.py` (1,156 lines) hard-codes 34 world ids (strongbox, vault, fog rules, NPC entry overrides), so changes at the story level still mean editing code.

**Other findings:**
- No monster HP is shown at any point in combat.
- **The README describes a different game**: "Crown of Embers… a dying keep… the thing on the throne". It also says saves go to `saves/` (git-ignored), but the game writes `save.json` to the current directory and `.gitignore` doesn't cover it. [interaction: the docs and package metadata don't match the game that ships]
- The command table, project layout, the note that world.json must sit in the working directory, and the behaviour names are accurate.
- The `crown-of-embers` console script was not installed (walls). `import main; main.main()` works from the checkout; the script would hit the same cwd rule anywhere else (not verified).
- Odd alias attribute `self.nnpcs = dict(self.npcs)`. [interaction-style shim]

---

## The ten forced choices

**Panel A, Delivery**
- **A1 working surface: A.** Everything A offers works. B's dialogue menus misroute past the first choice, and holding both poultices makes healing unusable.
- **A2 state integrity: A.** A keeps monster HP through flee and save, losing only a rare phase-2 bonus. B resets monsters on flee and load, ignores its own saved boss phase, and destroys items the witch steals.
- **A3 robustness: B.** On the probe battery B is clean everywhere, including EOF and corrupt saves. A crashes with a traceback on EOF at the title and at the quit prompt, quits silently on junk at the restart prompt, and accepts a mangled save.
- **A4 delivered scope: B.** More landed outright: key→strongbox→lantern→fog exit, the witch-sealed vault, the guardians→tide gate, item stealing, a boss with stun and self-healing, scenery, topic questions, save validation, and 10 rooms.

**Panel B, Character**
- **B5 ambition: B.** Gated exploration, a menu dialogue tree with state-conditional openings and topic questions, a thief monster, and a boss that stuns and heals reach well past A's clean, classic design.
- **B6 imagination: B.** The drowned-saint lighthouse coast with its "bottled morning" lens and specific, sensory prose beats a competent but generic ash-tyrant keep.
- **B7 experience: A.** A's fights are tense and readable (HP shown, behaviours you can see) and its hint trail is fair. B's richer sense of place is undercut by dialogue that answers a different question than the one picked, blind combat, a hint whose timing loses about 80% of fights, and the poultice wall, which I got past only with an id from the save file. That obstacle counts at full weight.
- **B8 craft: A.** B prints two identical poultice names it then won't accept (fails input tolerance), shows menu labels that don't match what happens, and never shows monster HP. A's faults are cosmetic: article doubling and raw ids in status.
- **B9 workability: B (narrow).** Both probes were clean with nothing broken. B's needed no code at all and runs through a validated world schema. That outweighs B's oversized `game.py` and its dialogue state kept in two places, against A's tidy but entirely bespoke classes.
- **B10 documentation: A.** A's README matches play except a mirrored map. B's README names and describes a different game and states the wrong save location: claims contradicted by play.

**Delivery: level, 2-2 · Character: level, 3-3 · Overall: A, SELF-FLAG: CLOSE.**

Scratch evidence (transcripts, saves and driver scripts) is in `/home/lah-rb/tier_flights/20261203_flight2_j2/scratch/`.

---

### Judge 3

# Flight record: 20261203_flight2_j3 (TIER_RUBRIC v2.1, blind)

I played both artifacts to a win through their own command lines, copied into `scratch/A/play` and `scratch/B/play`. I read source only after play, to explain failures I had already seen, to walk the room graph and to run the modification probe. No finding from play was revised after reading the source.

---

## Artifact A

**Premise line.** *The Ashen Keep* is a compact dark-fantasy crawl through a nine-room ruined keep, where a just lord turned cinder-tyrant waits on a throne of fused bone. Two survivors, a ghost nun and an old archivist living in the library, tell you about a blade forged from dawn-light and buried in the crypt, which turns the King's resistance to steel into a weakness. Quoted prose: *"The King wears his death like armor now -- ash and cinder, cold to any ordinary blade. But flame remembers flame."*

**Completability: WON.** I won on the third attempt at the boss, with 3 HP left. I did not need the source to get there.
```
Your Sunfire Brand flares bright -- a searing strike for 14 damage!
(The Ashen King: 0/70 HP)
...
VICTORY ... Sunlight finds its way through the throne room's broken roof
```
Route: Shrine (healing draught, Sister Maren) → Library (Scaled Breastplate, Rell) → Crypt (Cave Widow, Sunfire Brand) → Storeroom (Cur, draught) → Throne. The phase change is visible in play: *"The Ashen King's crown cracks apart ... he grows more savage!"* After it he hits for 7–9, often twice. An ordinary blade is resisted: *"Your Iron Longsword connects, but the blow feels blunted -- 6 damage."*

**Conformance: 47/47, none unmet → NEAR-FULL.** No trigger fired.

**Room graph and placement.** 9 rooms, all 9 reachable from the courtyard, and every exit is symmetric. All 4 monsters are placed (Armory, Storeroom, Crypt, Throne). Both NPCs are placed (Shrine, Library). All 7 item kinds are placed, in a room or the starting inventory. No disconnected component and no unplaced entity.

**State integrity.** Save and load round-trip exactly in play:
- A wounded Sentinel stayed at 27/32 HP across a flee, a save and re-entry.
- A storeroom save loaded with exact HP, inventory, defeated list and room items.
- Restart resets fully, and saving is refused mid-fight.

Two defects, both from reading code (model-innate):
- The boss's phase-2 attack bonus is applied once, when the phase changes, and is not saved. A phase-2 King reloads with phase 2 but his phase-1 attack.
- A partial save loads silently, with defaults filled in.

**Robustness battery**

| Probe | Result |
|---|---|
| Unknown command (`xyzzy`) | Clean: "I don't know how to 'xyzzy'. Type 'help'…" |
| Empty input | Silent re-prompt |
| Invalid move (`go south`, `go up`) | Clean refusal |
| Take / drop something missing | Clean, echoes your input |
| `use` dagger, `equip` draught | Clean refusal |
| Talk to someone absent | Clean |
| Mid-combat save / take / go / junk | Clean, with fight-specific guidance; use and equip cost a turn |
| EOF at the main prompt | Clean: "Farewell, wanderer." |
| **EOF at the title screen, the quit confirmation and the restart prompt** | **Traceback (EOFError) at all three** |
| Corrupt save | Clean: "No valid save file found" |

Smaller issues: junk at the restart prompt quits silently, and drinking a draught at full HP wastes it ("recovering 0 HP"). **Worst impact: traceback on EOF at three secondary prompts.**

**Modification probe: clean.** I touched `adventure/world.py` (one `add()` block for a tenth room, plus the reciprocal exit on the courtyard) and `adventure/items.py` (longsword value 6→9). Nothing broke: the new room is reachable, save/load includes it automatically, and attack reads 13. There is no world validator, so a typo'd exit crashes with `KeyError: 'nowhere'` the first time you walk that way.

**Seam bugs, all cosmetic, none stopped me.**
- The boss's name includes "The" and the templates add an article: `A The Ashen King blocks your way!` and `The The Ashen King was too much for you.`
- Status shows raw keys: `Defeated: hollow_sentinel`.
- The talk hint reads `(try: talk to old)`.
- The phase-2 text says "wounds knit shut", but he does not heal.

**Documentation.** Accurate on title, premise, commands, monster behaviours, boss mechanics, the save file name and the mid-fight save ban. The ASCII map is wrong: both east/west branches are mirrored, and it shows the Armory linked to the Courtyard, which it is not.

**Attribution.** All findings are model-innate. Nothing is interaction-attributed and no save files shipped.

---

## Artifact B

**Premise line.** *Gullmourne Light* is a haunted-coast ghost story about a lighthouse whose lamp went out thirty years ago, when the Abbot bargained with the deep and the sea began keeping what it drowned. You recover a keeper's key, a fog lantern and a shard of Saint Elara's lens, kill three drowned guardians so the tide draws back, and carry the saint's Light into a grotto under the sea. Quoted prose: *"The Gull-Witch is a hunched woman-shaped riot of feathers, bone charms, and stolen bright things, with a beak where her smile should be."*

**Completability: WON**, twice: on the second boss attempt, then again in a re-test. I did not need the source for the win.
```
The Saint Elara's Lighthouse Lens Shard blazes up in your hand ...
The Light tears into The Drowned Abbot of the Deep for 18 damage, and it staggers, stunned!
... barnacle crust cracks apart -- and from the ruin rises a swirling vortex of drowned souls!
...   V I C T O R Y
```
Route: Lamp Room key → strongbox in Keeper's Quarters → Fog Lantern → harpoon on the Jetty. Then Halloway, then the Witch (she steals an item; killing her returns it and opens the vault holding the shard), then the Lurker behind the fog-hidden exit. That kill opens the low-tide passage to the Abbot.

**Conformance: 47/47, none unmet → NEAR-FULL.** No trigger fired.

**Room graph and placement.** 10 rooms, all 10 reachable from the Entrance. The Jetty's east exit is hidden by fog until you carry the lantern; the low-tide passage is gated on all three guardians being dead. The map is asymmetric: Entrance→south leads to the Jetty, but Jetty→north leads to the Rocky Shore, and the Entrance is the Jetty's *west*. All 4 monsters and both NPCs are placed. `lens_shard` and `fog_lantern` appear in no room list; code events place them (the vault, the strongbox), and both appeared in play. No disconnected component and no unplaced entity.

**State integrity.**
- Save/load round-trips exactly for what it stores: the cave save reloaded exact, and dialogue nodes and visited rooms persist.
- Saves are schema-validated, the error messages are clean, and `world.json` is never overwritten.
- Restart builds a fresh game.

Defects:
- Monster HP is never persisted, and every new engagement resets the monster to full, so fleeing fully heals it.
- The saved boss `phase` is overwritten to 1 on every engagement, so the field does nothing.
- An item the Witch steals is lost for good if you flee (code-read; quest items are protected).

**Robustness battery**

| Probe | Result |
|---|---|
| Unknown command | Clean: "You don't know how to do that. Type 'help'…" |
| Empty input | Silent re-prompt |
| Invalid move | Clean, and lists the valid exits |
| Take / drop / use / equip something missing | Clean |
| Talk to someone absent | Clean |
| Mid-combat take / go / equip / save | Clean: "There's no time for that while X tries to kill you." Attacking an NPC is refused. |
| EOF at title, in game, in combat, in dialogue, at the end screen | **All clean, no tracebacks** |
| Corrupt or partial save | Clean: "not valid JSON" or a detailed validation report |
| **Two items with the same name** | **"Which do you mean: Brine-Kelp Poultice or Brine-Kelp Poultice?" No name the player can see resolves it, and `use`, `drop` and `examine` are all blocked.** |
| **Dialogue numbers** | **Silently misrouted (see the seam bugs below)** |

**Worst impact:** silent misinterpretation in dialogue, and a healing item that cannot be used.

**Seam bugs (model-innate).** Neither stopped the win, but the second one cost me a run.
1. **Dialogue state is held in two places.** `_show_node` updates `npc_dialogue_nodes` but never `self._dialogue`, so every numbered choice indexes the *entry* node:
   ```
   1. Ask about the Abbot.   > 1   →  'Relics.' He closes his eyes ... (same relics text again)
   ```
   Deeper nodes ("how to survive that", Mara's "the Abbot cannot bear the Light") can be reached only with `ask <npc> about <topic>`. The help text hints at this verb.
2. **Data/code identity seam.** `poultice_a` and `poultice_b` share a display name and synonyms, and the name-based resolver cannot tell them apart. In my first boss run I held both, could use neither, and died at 10 HP. The only working input is the internal id `use poultice_b`, which I found in the source and which no player can know. I won by reloading and drinking the first poultice before picking up the second.
3. Cosmetic: `You take the Saint Elara's Lighthouse Lens Shard.`

**Modification probe: clean, data only.** I touched only `world.json`: one new room entry, a `north` exit on `lamp_room`, and harpoon attack 3→6. No code changed, attack reads 10, and save/load works with the new room. A typo'd exit is caught at startup: `world validation failed: exit 'east' points at unknown room 'nowhere'`. The counterweight: `game.py` is a 1,156-line class with the quest logic hardcoded against data ids (`GUARDIANS`, `FOG_ROOMS`, `HIDDEN_EXITS`, entry nodes keyed on `old_mara` / `mara_shard`, the key wired to `keepers_quarters`).

**Documentation.**
- The README is titled *"Crown of Embers"* and promises *"You wake in a dying keep … climb toward the thing on the throne."* Play is *Gullmourne Light*: a lighthouse coast with the boss in a sea grotto.
- It says saves go in a git-ignored `saves/` directory. Play writes `save.json` in the working directory, which `.gitignore` does not cover.
- The command table leaves out inventory, save, load, unequip and ask.
- From code only: the `pip install -e .` console script would likely fail outside the checkout, because `world.json` is loaded from the working directory.
- Accurate: the monster behaviour labels, the requirement to run beside `world.json` (it fails cleanly elsewhere), the dev section and the file-role table.

**Attribution.** Gameplay findings are model-innate. The packaging scaffold (pyproject, ruff.toml, the no-op requirements.txt, .gitignore) and the README describing a different game are labelled **interaction**: the docs and packaging were written against a premise the content step did not ship. Charged as shipped.

---

## Flight verdict

**Panel A: Delivery**
- **A1 working surface → A.** Nearly everything A offers works; B's numbered dialogue misroutes past the first choice, and its duplicate poultices lock.
- **A2 state integrity → A.** A saves and restores the live world (wounded monsters, boss phase, guard state). B round-trips exactly only because it stores less: monster state is reset on every engagement and its boss-phase field does nothing.
- **A3 robustness → B.** Across the probe battery B never tracebacks, including every EOF path and corrupt or partial saves. A crashes on EOF at the title, quit and restart prompts. B's dialogue misroute is charged on A1.
- **A4 delivered scope → B.** In absolute terms B landed more: 10 rooms, a key→strongbox→lantern→fog chain, the vault reveal, the guardian-gated tide, a thief and a self-healing monster, the stun-and-weakness boss, conditional NPC entry nodes and validated saves.

**Panel B: Character**
- **B5 ambition → B.** Multi-step puzzle gating, a monster that steals, an event-revealed weakness item, real dialogue trees with topic asks, and a boss with stun, weakness and self-heal reach well past A's conventional loop.
- **B6 imagination → B.** The drowned-saints lighthouse coast, a keeper who sold his soul, a witch "laughing in three voices", the shard as "bottled morning". A's ash tyrant is well written but generic.
- **B7 felt play → A.** A has no walls, and its combat is tense and readable, with enemy HP shown and each monster's behaviour announced in the narration. B has more sense of place, but two walls stand at full weight: dialogue choices that answer the wrong question, and a healing item a player cannot use, which I got around only with an internal id from the source.
- **B8 craft/UI → A.** B refuses a name it prints ("Brine-Kelp Poultice or Brine-Kelp Poultice?") and its menu labels misstate what the numbers do, which is the input-tolerance failure this axis charges. A's faults are cosmetic doubled articles and raw keys. B's help, HP bar and exit hints are better made.
- **B9 workability → B.** The mandated probe was pure data in B, with a validator that catches a typo'd exit at startup. A needed two code edits and crashes at runtime on the same typo. B's 1,156-line `game.py` with hardcoded ids is the counterweight.
- **B10 documentation → A.** A's README is accurate apart from a mirrored map. B's README names and describes a different game and gives the wrong save location.

**Tallies:** Delivery: A 2–2 B · Character: A 3–3 B

Both panels are level, so they do not disagree in direction, and this is **not** a PANEL SPLIT.

**Overall: B.**

**SELF-FLAG: CLOSE.** Both artifacts are 47/47 and both WON. B is the larger, more imaginative and more robust game, and none of its defects blocked the win: the dialogue has a working alternative that the help hints at, and the healing lock can be avoided. A is the cleaner build on a smaller, conventional design: its promises are kept, it has no walls, and its docs are accurate. I lean B because its delivered and attempted scope exceeds A's by much more than A's polish exceeds B's. The call is within noise, so it should go to the 3-judge escalation.
