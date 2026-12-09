# flight_20261209 — HEAD-TO-HEAD: GLM-5.3 (full) lean 0.5 overnight arm vs MiMo-V2.6-Pro lean 1 (arm 1) — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (`claude-opus-5-5`, a freshly spawned subagent), packet
`~/tier_flights/20261209_flight7`. The operator (2026-12-09): "Go ahead and fly GLM's artifact against Mimo's in a
tier judgement (only one judge is needed unless the first flags it as close, I think this is specified but if not it
should be)." §6 specifies it: a flight is one blind judge, and a 3-judge panel fires on a CLOSE self-flag (§6(a)).
The judge flagged neither CLOSE nor a PANEL SPLIT, so no panel was called.

**How the prompt was sent.** As in flights 5 and 6: `FLIGHT_PROMPT.md`'s block, with the packet root and the box's
`{INTERPRETER}` filled in by script, written to `FLIGHT_PROMPT.txt` in the packet root (byte for byte flight 6's apart
from the packet path). The dispatch message named that file as the judge's complete instructions.

**Key** (`~/tier_flights/keys/20261209_flight7.KEY.txt`, outside the packet root; the side DRAWN at random):
- **A** = `glm-5.3-lean05`, the overnight arm as shipped, `~/ouroboros-runs/tier_20261207-190204/staged/arm01/alpha`
  ("The Dead King's Keep"). Nothing courtesy-fixed.
- **B** = `mimo-v2.6-pro-lean1` arm 1, `~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha` ("Gullmourne
  Light"), the head of the contemplator league. The same tree that flew flights 5 and 6.

**What this flight is not.** The arm is off-protocol on time (a 16 h wall) and comes before the GUARDIAN flight, so by
§6 it places no tier.

## Result

**OVERALL: MiMo. Delivery MiMo 3–1 · Character MiMo 4–2. No PANEL SPLIT, no CLOSE flag.**

| axis | choice | the judge's reason, shortened |
|---|---|---|
| A1 working surface | MiMo | each has one broken subsystem; MiMo's dialogue misrouting loses nothing, GLM's load duplicates and destroys items |
| A2 state integrity | MiMo | MiMo round-trips items, kills, strongbox and boss state; GLM's save leaves out room state |
| A3 robustness | **GLM** | zero tracebacks and every save field validated; MiMo crashes with `KeyError` on an unknown room in a save |
| A4 delivered scope | MiMo | 10 rooms, 8 items, the lantern / strongbox / vault / tide gates, topic dialogue, against a tidy 9-room loop |
| B5 ambition | MiMo | a layered gating chain, state-dependent dialogue, three guardian behaviours, a self-healing vortex phase |
| B6 imagination | MiMo | the drowned lighthouse coast and "bottled morning" against stock dawnlight-versus-dead-king |
| B7 felt play | MiMo | tense fights (died once, won at 1 HP), healing costs a turn, monsters bar the way; GLM's combat is arithmetic |
| B8 craft | **GLM** | per-round HP lines, accurate help, tidy messages; MiMo's menus print options that do something else |
| B9 workability | **GLM** | clean module seams and no content ids in the engine; MiMo's `game.py` hard-codes 54 content ids |
| B10 documentation | MiMo | both READMEs misstate their saves; MiMo's install guide, layout table and design notes serve a stranger better |

**Both artifacts WON with the judge.** Conformance: GLM 46/47 (unmet #36, "full state saves to JSON"), MiMo 47/47.

**What decided it:** GLM's save holds no room state. A load into a fresh world duplicates carried items, a load in
the same session destroys what was picked up since the save (the sunblade shard included) and leaves later kills in
place. The smoke found the same defect before dispatch.

**What the judge found that the smoke had not:**
- In GLM's artifact: a kill made after a save stays dead after an in-session `load`; `look at cuirass` prints the
  room; `pick up the leather cuirass` answers "There is no up the leather cuirass here to take."; room descriptions
  never change (the taken cuirass is still described, the dead skeleton "has not left its post"); `flee` says "You
  slip away" and leaves the player in the room.
- In MiMo's artifact, new to the record: a save naming an unknown room ends in a traceback (`KeyError: 'moon'`), and
  an unknown item id in a save is accepted silently.

**Disclosed:**
- The judge did not open the packet's `INSTRUCTIONS.md`. My dispatch message said "Do not read any other
  instructions, memory or notes", meant for what lies outside the packet, and the judge applied it inside too. That
  file is the single-artifact framing (`make_judge_packet.py` writes it into every packet); the flight prompt does not
  name it, and the judge read `RUBRIC.md` and `CHECKLIST.md` in full as the prompt requires. Flights 5 and 6 added
  nothing to the pointer. Next flight: the pointer names the file and stops.
- The judge left two helpers of its own in the packet's `scratch/` (`drive.sh`, `cwdtest`). Nothing outside the
  walls was read or written, by its own account.

## The judge, verbatim

# FLIGHT 20261209_flight7: blind comparative verdict (TIER_RUBRIC v2.1)

I worked only inside the packet root and `<packet>/scratch/`. Each artifact was copied into its own folders there (`scratch/A/{play,mod}`, `scratch/B/{play,mod}`). Games were run only with the allowed interpreter. I read RUBRIC.md and CHECKLIST.md in full. I did not open INSTRUCTIONS.md, because the flight prompt says to read no other instructions. I read source only to explain failures I had already seen in play.

---

## ARTIFACT A: "The Dead King's Keep"

**Premise line.** A small fantasy dungeon crawl. You gear up in a ruined keep, talk a reluctant monk into handing over the crypt key, kill a slime to get a shard of captured dawnlight, and fight an undead king. When his crown ignites, he becomes immune to anything but that shard. *"Something glints beneath the seething ooze on the floor - a shard of captured dawnlight - and a clay pot of salve rests in an empty niche."*

**Completability: WON.** I reached the victory screen with 24/30 HP. *"V I C T O R Y … The Dead King's crown gutters and dies. Where his shadow sat, only dawnlight remains."* Route: armour, then talk to Aldric 3 times for the key, kill the skeleton, take the sword, kill the goblin and the slime, take the shard, open the iron door (the key opens it when you walk through), beat the king in both phases.

**Furthest point:** the victory screen. I also tested death: *"Y O U   H A V E   D I E D … r) begin a new adventure"*. Restart gives a fresh world.

**Conformance: 46/47. Unmet: #36. Verdict NEAR-FULL** (below the 10-item count trigger; core loop intact).
- #36 is a strict call. The JSON save has no room item lists and no door state; nothing in the tree writes them. So "full state saves to JSON" is absent from the tree, not just unreachable.
- Everything else is present: title screen, all 13 verbs, help, status, turn-based combat, weapon/armour/healing, 3 monsters with their own behaviours (goblin wild swing, skeleton shield block, slime regenerates), a 2-phase boss with a weakness item placed in the world, win and defeat screens with restart, 9 rooms, 7 items, 2 NPCs with staged dialogue that hints at the weakness, narrated combat.

**Room graph and placement.**
- 9 authored rooms; all 9 are reachable from the Entrance Hall, and I walked every one in play.
- No unplaced entities. All items sit in room lists except the rusty key, which Aldric gives at his 3rd stage. All 4 enemies are in rooms. Both NPCs are placed through `NPC_LOCATIONS`.
- Monsters do not block exits. The slime does guard its room's items: *"The crypt slime will not let you get close enough - deal with it first!"*

**State integrity: DEFECTIVE** (model-innate). This was the decisive Delivery finding against A. The save holds only player state, defeated enemies and NPC progress, but the README claims room changes are persisted.
- **Loading into a fresh world duplicates items.** Picked-up items stay in their rooms and are also in your inventory. After loading I picked up a second cuirass:
  ```
  You are carrying:
    - leather cuirass (worn)
    ...
    - leather cuirass (worn)
  ```
- **Loading mid-session destroys items.** The world is not rebuilt, so anything taken after the save disappears from both room and pack:
  ```
  save / take cuirass / load / look  →  "Exits: east, north."  /  "You are carrying nothing."
  ```
  The same path can destroy the sunblade shard, which would leave that session unwinnable.
- **Loading mid-session leaves later kills in place.** A goblin killed after the save stays dead after `load`.
- Dropped items go back to their original rooms on a fresh load.
- Source reading confirmed the cause: `engine._apply_state` restores only player fields and removes defeated enemies, and `saveio` has no room keys.

**Robustness**

| probe | result |
|---|---|
| unknown command (`xyzzy`, `dance with mira`) | clean refusal: *"'xyzzy' isn't something you can do."* |
| empty input | clean: *"Type 'help' to see everything you can do."* |
| invalid move (`go up`, no exit) | clean: *"You can't go 'up' - try north…"* / *"There is no way west from here."* |
| missing argument (`take`, `use`, `equip`, `go`) | clean prompts (*"Take what?"*) |
| nonexistent item or NPC | clean |
| movement or equip during combat | clean: *"Not now! You're fighting for your life!"* |
| `quit` during combat | refused: *"flee to escape"* |
| EOF at title or mid-game; Ctrl-C | clean farewell, exit 0 |
| EOF during combat | quietly turned into `flee` (the enemy gets a free hit), then quits. No crash. |
| corrupt JSON save; unknown room or item in save | clean refusal: *"save refers to unknown room 'moon'"* |
| `look at cuirass` | silent misreading: prints the room |
| `pick up the leather cuirass` | awkward: *"There is no up the leather cuirass here to take."* |

Worst impact: no tracebacks anywhere. The serious defect is the load corruption above, charged under A2.

**Modification probe: clean.** I edited `world.py` only. Changing `iron_sword attack_bonus` from 3 to 5 was one line. Adding an `armoury` room took one Room literal plus one back-exit on the storeroom. The room was reachable, the sword read *"Attack is now 9 (base 4 +5)"*, and save validation picked up the new room automatically. Nothing broke and the engine was untouched. The engine/combat/parser code contains no hard-coded content ids.

**Other observations** (all model-innate):
- Healing in combat is a free action; the enemy gets no turn. *"You smear on the healing salve and recover 15 HP. (24/30 HP)"*, then nothing from the king.
- Room descriptions don't change: the taken cuirass is still described, and the dead skeleton *"has not left its post."*
- Flee says *"You slip away"* but leaves you in the same room.
- Seam bugs: none found between modules. The load defect is a gap in what the state model covers, not a mismatched key, and it did not stop me.

---

## ARTIFACT B: "Gullmourne Light" (README and package call it "Crown of Embers")

**Premise line.** A haunted-coast adventure.
- You come ashore at a lighthouse whose lamp has been dark for 30 years.
- A keeper's key opens a strongbox holding a fog lantern, which reveals hidden paths.
- Killing three drowned guardians makes the tide draw back.
- You carry a saint's lens shard down to a Drowned Abbot, who breaks apart into a vortex of drowned souls.

The world runs on guilt and debts to the sea. *"It is not glass, the old sisters said, but bottled morning."*

**Completability: WON.** I died to the Abbot once (*"Your strength fails... the cold closes over you."*), loaded my pre-boss save, and won with 1 HP left. *"V I C T O R Y — Saint Elara's Light guided souls home one last time."*

Full chain:
1. brass key in the lamp room
2. `use key` on the strongbox, which reveals the Fog Lantern
3. kill Halloway (berserker) and the Gull-Witch (trickster); her death opens the vault, which holds the Lens Shard
4. harpoon from the jetty; the fog's hidden east exit leads to the sea cave
5. kill the Lurker (cautious); a low-tide passage opens
6. `use shard` on the Abbot (18 damage, stun, phase 2, double damage afterwards), then finish him

**Furthest point:** the victory screen. Restart after death gives a properly fresh world.

**Conformance: 47/47. Verdict NEAR-FULL.** Every item is present, including saves that cover room items and boss state, 10 rooms, 8 items, and numbered branching dialogue whose entry point depends on game state.

**Room graph and placement.**
- 10 authored rooms; all 10 are reachable, and I walked every one.
- The compass is inconsistent: Rocky Shore north leads to Chapel, but Chapel returns via east, and Clifftop south also leads to Chapel. The links still form one connected component.
- Items: 6 sit in room lists. `fog_lantern` and `lens_shard` are in no room list, but scripted events insert them (strongbox and vault). I got both in play, so they are not unplaced.
- All 4 monsters and both NPCs are placed.

**State integrity: SOUND.** Every round trip I tried worked:
- dropped item survives a fresh-process load
- item taken after a save comes back on load
- monster killed after a save is back after an in-session load
- the strongbox stays open (*"The strongbox stands open and empty already."*)
- lantern and shard persist
- an old save loads into a modified world

**Robustness**

| probe | result |
|---|---|
| unknown command | clean: *"You don't know how to do that. Type 'help'…"* |
| empty input | silent re-prompt |
| invalid move | clean, and lists the valid exits |
| missing argument or nonexistent target | clean |
| non-combat commands during combat | clean: *"There's no time for that while … tries to kill you."* |
| `quit` during combat | allowed |
| EOF at title, mid-game, in combat or in dialogue; Ctrl-C | clean exit 0, but no farewell line |
| corrupt JSON save; wrong type in save | clean refusal: *"save validation failed: player.hp must be an integer"* |
| **unknown room id in save** | **TRACEBACK** at both title load and in-game load: `KeyError: 'moon'` (game.py `_room`) |
| unknown item id in save | silently accepted: *"- dragon egg"* appears in the inventory |
| dialogue choices | silent misrouting (seam bug, below) |

Worst impact: a traceback on a damaged save, plus silent misrouting in dialogue.

**Seam bug (model-innate): dialogue routing.** It did not stop me. `_show_node` records the new node in `npc_dialogue_nodes` but never updates `self._dialogue`. As a result, every numbered choice is resolved against the options of the node the conversation *started* on, not the menu on screen. In play:
```
    1. Ask where that Light is.
> 1
  'The Drowned Abbot, aye. Sits in his grotto under the tide...'   (same node again)
```
Choosing *"1. Leave him to his ledgers."* reopened Cael's Relics speech instead. The hint content still gets through, because re-talking enters a different node depending on what you carry, and `ask <npc> about <topic>` routes correctly. Several branches can't be reached by number.

**Modification probe: clean, and data only.** I edited `world.json` only. Harpoon attack went from 3 to 6. I added a `gallery` room plus `"up": "gallery"` on the lamp room. It was reachable, showed *"(attack +6)"*, and save/load worked. No Python was touched.

The limit: `game.py` (1156 lines) hard-codes 54 content ids, including `GUARDIANS`, `FOG_ROOMS`, `HIDDEN_EXITS`, the monster/NPC alias tables, `_entry_node`'s per-NPC branches, and the strongbox and vault scripts. So the data-only path ends at rooms, items and stats. There is also a dead duplicate field, `self.nnpcs`.

**Other observations:**
- No enemy HP is ever shown in combat. Player HP is visible only through `status`.
- Every first visit prints the same line: *"New ground. The salt air bites deep here."*
- The strongbox is still described as *"stubbornly shut"* after opening.
- B fails cleanly when run from another directory (`[world error] world file not found`). The README documents this, but it means the advertised console script only works from the checkout.
- Doc/naming drift (interaction or model-innate, charged either way):
  - The title screen says "Gullmourne Light" while README and package say "Crown of Embers".
  - The README says saves go in a git-ignored `saves/` folder; the game writes `save.json` in the root, which the `.gitignore` does not cover.

---

## Axis verdicts

**PANEL A: DELIVERY**
- **A1 working surface: B.** Each has one broken subsystem. B's dialogue misrouting never blocks progress or loses anything. A's broken load duplicates items, destroys them, and can delete the quest item mid-session.
- **A2 state integrity: B.** B round-trips items, kills, strongbox and boss state. A's save leaves out room state, so loads either duplicate or destroy items and leave later kills in place.
- **A3 robustness: A.** A has zero tracebacks and validates every save field. B crashes with `KeyError` on an unknown room in a save, accepts unknown items silently, and misroutes dialogue choices silently.
- **A4 delivered scope: B.** B shipped more and it works: 10 rooms, 8 items, the fog/lantern, strongbox, vault and tide-passage gates, topic dialogue, speed-based flee, and a stunning weakness item. A delivered a tidy 9-room loop.

**PANEL B: CHARACTER**
- **B5 ambition: B.** A layered gating chain, a dialogue graph whose entry depends on state, topic routing, three guardian behaviours that change combat rules, and a boss with a self-healing vortex phase. A attempted a cleaner but simpler design.
- **B6 imagination: B.** A drowned lighthouse coast, a keeper who bargained his soul, "bottled morning", the Abbot coming apart into souls. A's dawnlight-versus-dead-king is solid but more stock fantasy.
- **B7 experience (felt play): B.** Fights are genuinely tense (I died once and won at 1 HP), healing costs a turn, monsters bar the way, and the fog reveals the world gradually.
  - B's costs, at full weight: dialogue options loop to the wrong answers, and you fight with no enemy HP shown.
  - A's combat is arithmetic: free heals and monsters that never block.
  - I needed no source knowledge to get past anything in either artifact.
- **B8 craft (surface): A.** A has legible per-round HP lines, accurate help with aliases, and tidy messages. B accepts more phrasings, but its dialogue menus print options that do something else, it shows no enemy HP, and its game title doesn't match its own docs.
- **B9 workability: A.** Both modification probes were clean single-file edits, and B's needed only data. A has clean module seams and no content ids in its engine. B's 1156-line `game.py` hard-codes 54 content ids, which undercuts its data-driven layout.
- **B10 documentation: B.** Each README misstates its save behaviour:
  - A claims "room changes" are persisted.
  - B claims a `saves/` folder and per-node dialogue progression, and carries the wrong title.
  
  With accuracy failures comparable, B's install guide, file-by-file layout table, dev tooling and design notes make it far more useful to a stranger who wants to extend it.

## Tallies

**Delivery: B 3–1 · Character: B 4–2**

**Overall: B.**

No PANEL SPLIT: both panels point to B. Not flagged CLOSE either. A's real advantages (robustness, surface polish, code organisation) are outweighed by B's working persistence, larger delivered scope, and stronger world and play.
