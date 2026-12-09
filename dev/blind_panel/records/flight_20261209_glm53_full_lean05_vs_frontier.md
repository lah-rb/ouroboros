# flight_20261209 — FRONTIER FLIGHT: GLM-5.3 (full) lean 0.5 overnight arm vs the FRONTIER ("The Ashen Keep") — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (`claude-opus-5-5`, a freshly spawned subagent), packet
`~/tier_flights/20261209_flight8`. The operator (2026-12-09): "Can you fly the GLM artifact against the frontier
artifact sonnet 5 produced as well?" One judge, a panel only on a CLOSE self-flag (§6(a)); the judge flagged neither
CLOSE nor a PANEL SPLIT, so no panel was called.

**How the prompt was sent.** `FLIGHT_PROMPT.md`'s block, with the packet root and the box's `{INTERPRETER}` filled in
by script, written to `FLIGHT_PROMPT.txt` in the packet root (byte for byte flight 7's apart from the packet path).
The dispatch message named that file and added only that the shell starts in a directory the file forbids.

**Key** (`~/tier_flights/keys/20261209_flight8.KEY.txt`, outside the packet root; the side SET, not drawn, because
the candidate sat A in flight 7):
- **A** = the FRONTIER anchor, `dev/blind_panel/anchors/v2.0/frontier-sonnet-20260803` ("The Ashen Keep", Claude
  Sonnet in one shot).
- **B** = `glm-5.3-lean05`, the overnight arm as shipped,
  `~/ouroboros-runs/tier_20261207-190204/staged/arm01/alpha` ("The Dead King's Keep"). Nothing courtesy-fixed.

**What this flight is not.** The arm is off-protocol on time (a 16 h wall) and has not flown the GUARDIAN, which §6
flies first, so it places no tier.

## Result

**OVERALL: the FRONTIER. Delivery FRONTIER 3–1 · Character FRONTIER 5–1. No PANEL SPLIT, no CLOSE flag.**

| axis | choice | the judge's reason, shortened |
|---|---|---|
| A1 working surface | FRONTIER | everything it offers works, save and load included; GLM's load is broken in both paths and `examine` draws a blank on every monster |
| A2 state integrity | FRONTIER | round-trips monster health, boss phase, dropped items and NPC stage; GLM duplicates or destroys items on load |
| A3 robustness | **GLM** | clean at end of input and Ctrl-C on every prompt, every malformed save refused by name; the FRONTIER tracebacks at its title, quit and restart prompts and on a tampered save |
| A4 delivered scope | FRONTIER | both are nine-room winnable games; the FRONTIER adds full persistence, mid-fight equip and reacting NPC lines |
| B5 ambition | FRONTIER (narrow) | state kept for every entity, NPC lines that react to inventory and kills, status effects; against one gate chain |
| B6 imagination | FRONTIER | the grief-curdled lord and its own foes, against goblin, skeleton and slime |
| B7 felt play | FRONTIER | ambushes on entry, varying damage, poison (won on 3 HP, died once); GLM's damage is fixed and its sentries can be walked past |
| B8 craft | **GLM** | a health line every round, title options that follow the save, specific errors; the FRONTIER prints "A The Ashen King" and raw keys in status |
| B9 workability | FRONTIER (narrow) | both probes clean; in GLM's a new room inherited the save defect, and widening the save means five functions in three files |
| B10 documentation | FRONTIER | complete and true to play but for a mirrored map; GLM's is thin and its save claim is contradicted by play |

**Both artifacts WON with the judge** (the FRONTIER on 3 HP, GLM on 1 HP). Conformance: the FRONTIER 47/47, GLM 46/47
(unmet #36, "full state saves to JSON"), the same count flight 7's judge gave it.

**What decided it:** the FRONTIER's exact persistence against GLM's two broken load paths (charged on A1, A2, B9 and
B10), and tenser, better-written play. The judge called B5 and B9 narrow and noted that flipping both would change
neither panel's direction.

**New findings on GLM's artifact** (neither the smoke nor flight 7's judge had them):
- `examine` answers "You see nothing special about …" for every monster, for the king, and for things that do not
  exist ("unicorn"): the judge's worst-impact entry, a silent misinterpretation.
- The "defeated!" line prints twice after a fight; the player's damage is fixed; `equip` and `examine` are refused
  mid-fight.
- The weakness is checked by carrying, so "the sunblade shard blazes" while the player swings the iron sword.
- `saveio.py` states a contract ("the world is rebuilt from world.py on load") that `engine._apply_state` does not
  keep: the judge files the save defect as a cross-module seam.
- A kill made after a save stays dead after an in-game load while health goes back (flight 7's judge found this too).

**On the FRONTIER, for the anchor's own record:** end of input or Ctrl-C tracebacks at the title, quit-confirm and
restart prompts (`EOFError`); a save with a tampered location tracebacks (`KeyError: 'nowhere'`); any answer but
'y' at the restart prompt exits silently; "A The Ashen King" / "The The Ashen King"; the README's map is mirrored;
the phase-2 line "His wounds knit shut" with no heal in the code.

**Disclosed:** the judge kept its helper scripts in the packet's `scratch/tools/`. By its own account nothing outside
the packet was read; the repo's interpreter was used only to run the games, as the prompt allows.

## The judge, verbatim

# Flight 8: blind comparative verdict (TIER_RUBRIC v2.1)

I played both artifacts to a win, ran the robustness probes and the modification probe on each, and read source only afterwards. Every run used copies in `<packet>/scratch/A/` and `<packet>/scratch/B/`. My tools are in `<packet>/scratch/tools/`. I did not read anything outside the packet. The one exception is the repo's `.venv/bin/python`, used only as an interpreter, which the prompt allows.

**Result: Delivery A 3–1 · Character A 5–1 · Overall A.** No panel split, no CLOSE flag.

---

## ARTIFACT A: "The Ashen Keep"

**Premise line.** A ruined-castle crawl. A lord whose grief burned him hollow now rules as the cinder-skinned Ashen King. A ghostly sister and a living archivist work out that only a sun-forged blade, entombed in the crypt, can hurt him. It plays as a tight nine-room run of fights that ambush you on entry (an animated suit of armour, a frenzied hound, a poisoning spider), climbing a central stair to his throne. Prose: *"A vast hall, its banners burned to lace. Cold hearths line the walls, ash still heaped in their mouths."*

**Completability: WON.** I killed the Ashen King with the Sunfire Brand on 3 HP.
```
Your Sunfire Brand flares bright -- a searing strike for 14 damage!
(The Ashen King: 0/70 HP)
The Ashen King's crown shatters. For one moment his ashen face looks almost human again -- almost grateful -- before he crumbles to cold cinder and silence.
VICTORY ... You defeated 4 foes in 12 combat rounds.
```
The weakness is real both ways. With the longsword: *"Your Iron Longsword connects, but the blow feels blunted -- 7 damage."* I died, and the defeat screen offered a restart; 'y' rebuilt the whole world.

**Furthest point:** the victory screen. No source reading was needed. Every input came from the help text or the room text, and the substring matching accepted "sword", "brand", "old" and "rell".

**Conformance: 47/47, none unmet. NEAR-FULL.**

**Room graph and placement.**
- All 9 of 9 rooms are reachable from the Courtyard: Courtyard → Hall → {Shrine, Armory, Landing}; Landing → {Storeroom, Library, Crypt}; Crypt → Throne.
- Nothing is authored but unplaced:
  - 7 item kinds: the dagger and one draught at start; the rest in rooms.
  - 4 monsters, each assigned in `build_world`.
  - 2 NPCs, both assigned.
  - The Brand lies in the Crypt, guarded by the Widow.
- No seam bug stopped me. The only seams are minor:
  - The README map is mirrored relative to the room data.
  - The boss's phase-2 line says *"His wounds knit shut with ember and smoke"*, but no heal exists in code. HP went 44 → 28 → 12 with no restore.

**State integrity: full round-trip, verified in play.**
- A save after fleeing, then a load, restored all of these: HP 23/30, bare hands, the dropped dagger still in the Courtyard, the Sentinel at 27/32, Maren resuming at stage 2.
- The boss in phase 2 at 20/70 survived both a flee and a save/load (`'monster_phase': 2`).
- Loading mid-fight is refused: *"You can't load a game mid-fight. Flee first."*
- Restart and new game rebuild the world.
- One lenient spot: a partial JSON save merges silently with defaults.

**Robustness table.**

| Probe | Result |
|---|---|
| unknown command | clean: "I don't know how to 'xyzzy'. Type 'help'…" |
| empty input | clean (re-prompts) |
| bad direction / no exit | clean: "Go where? Try north…" / "You can't go south from here." |
| take/drop missing or absent item | clean |
| equip/use wrong item type | clean: "The Healing Draught isn't something you can equip." |
| talk to nobody / wrong name | clean |
| attack/flee outside combat | clean |
| mid-combat move/save/take/talk/unknown | clean: "You can't just walk away -- the Hollow Sentinel won't let you. (Try 'flee'.)"; equip and use work mid-fight and cost a turn |
| EOF | main prompt clean ("Farewell, wanderer."); **traceback** at the title, quit-confirm and restart prompts (`EOFError: EOF when reading a line`) |
| Ctrl-C / bad saves / prompt input | Ctrl-C clean at the main prompt, **traceback** at the title; malformed JSON clean ("No valid save file found"); tampered location **traceback** (`KeyError: 'nowhere'`); restart prompt "maybe" → **silent exit**, no message |

Worst impact: traceback, at three sub-prompts and on a hand-edited save.

**Modification probe.**
- Touched `adventure/world.py`: one `add(...)` block for a new "Dry Well" room, plus one line wiring the Courtyard's west exit.
- Touched `adventure/items.py`: longsword `value=6` → `9`.
- Results: the room is reachable; its draught can be taken by key reference; the longsword now gives Attack 13; a pre-change save still loads, with the new room at its defaults.
- Nothing broke, and nothing unrelated was touched.

**Attribution (all charged).**
- Model-innate: full persistence; NPC lines that react to what you carry and what you've killed; poison, brace and frenzy mechanics; sub-prompt tracebacks; article bugs ("A The Ashen King blocks your way!", "The The Ashen King was too much for you."); raw keys in status ("Defeated: hollow_sentinel"); mirrored README map; "wounds knit shut" with no heal.
- Interaction: nothing notable; no shipped saves or shims.

---

## ARTIFACT B: "The Dead King's Keep"

**Premise line.** A candlelit dungeon crawl. A scholar and a reluctant monk lead you to a splinter of captured dawnlight, hidden in a slime-choked crypt behind an iron door only the monk's key opens. Its centrepiece is a deathless king whose crown ignites mid-fight, restoring his HP and making him immune to anything but the shard. Prose: *"The goblin has dragged a stolen pillow into the corner like a trophy."*

**Completability: WON.** I killed the Dead King on 1 HP.
```
The Dead King's crown IGNITES with cold blue fire! ... (The Dead King is restored to 24 HP and strikes harder - steel alone will not pierce him now!)
You strike the Dead King for 10 damage.
The sunblade shard blazes like dawn - the Dead King's shadow-flesh sears and shrivels!
...  V I C T O R Y ... You survived with 1/30 HP.
```
Without the shard, phase 2 is a wall: *"You strike the Dead King for 1 damage. Your blow passes through the Dead King like smoke."* That ends at a defeat screen that summarises your progress and offers a restart.

**Furthest point:** the victory screen. No source reading was needed.

**Conformance: 46/47, unmet #36. NEAR-FULL** (count trigger not reached; not a core-loop element).
- #36 ("Full state saves to JSON") fails on presence. Room changes are absent from the save by design: `models.py` says *"The world itself is never saved."* Item positions, enemy HP and the door state are not in the save.

**Room graph and placement.**
- All 9 of 9 rooms are reachable from the Entrance Hall: Entrance → {Guardroom, Library}; Guardroom → {Kitchen, Courtyard}; Courtyard → {Storeroom, Chapel}; Library → Chapel → Antechamber → Throne (locked; Aldric's key opens it).
- Nothing is unplaced:
  - Both NPCs are placed via `NPC_LOCATIONS`.
  - All 4 enemies are assigned to rooms.
  - All 7 item ids are in rooms, except the key, which Aldric gives on your third conversation.
- **There is a cross-module seam bug, but it did not stop me.**
  - `saveio.py`'s contract says *"the world is rebuilt from world.py on load."*
  - `engine._apply_state` never rebuilds the world and never removes carried items from rooms.
  - The README repeats the claim.

**State integrity: broken in both load paths.**
- **Load from the title duplicates every carried item:**
```
>>> i
You are carrying:
  - leather cuirass
  - healing salve
  - healing salve
  - leather cuirass
```
- **In-game load destroys items picked up after the save.** I saved, took the salve, then loaded:
```
>>> load
Game loaded. ... (Kitchen, no salve listed)
>>> i
You are carrying nothing.
```
- Monsters killed after a save stay dead after an in-game load, while HP goes back to the saved value. I saved, killed the skeleton, loaded: skeleton gone, HP 30/30.
- Dropped items return to their origin on a title load.
- What does round-trip: NPC progress, the defeated list, equipment.
- Bad saves are refused with precise messages: *"save file is missing fields: …"*, *"save refers to unknown room 'nowhere'"*, *"save refers to unknown item 'excalibur'"*.

**Robustness table.**

| Probe | Result |
|---|---|
| unknown command | clean: "'xyzzy' isn't something you can do. Type 'help'…" |
| empty input | clean |
| bad direction / no exit | clean |
| take/drop missing or absent item | clean; "The crypt slime will not let you get close enough - deal with it first!" |
| equip/use wrong item type | clean |
| talk to nobody / wrong name | clean |
| attack/flee outside combat | clean |
| mid-combat oddities | clean but blanket: "Not now! You're fighting for your life!"; equip and examine are refused mid-fight |
| EOF | clean at every prompt (title, main, combat, victory, defeat); mid-combat EOF is turned into a flee (with a parting hit), then a clean exit |
| Ctrl-C / bad saves / prompt input | Ctrl-C clean everywhere; all malformed saves refused with specific messages; invalid end-screen input re-prompts |

Worst impact: silent misinterpretation. *"You see nothing special about unicorn."* Examine also says "nothing special" for every monster and the king.

**Modification probe.**
- Touched `world.py` only:
  - A `Room(...)` block for a "Pantry" (seven fields; the id is repeated as both dict key and field).
  - A Kitchen exits edit.
  - Sword `attack_bonus=3` → `6`.
  - A whole new `healing_salve_4` catalog entry. Item ids are individual objects, so a copy of an existing item can't be placed by reference.
- Results: the room is reachable, Attack shows 10, and an old save still loads. Nothing broke.
- But the new room inherits the save model: I took its salve, saved, loaded from the title, and the salve was back on the shelf while also in my pack.
- Extending what gets saved would mean touching `models.GameState`, `saveio._EXPECTED_KEYS` and `_validate`, and `engine._sync_state` and `_apply_state`.

**Attribution (all charged).**
- Model-innate: the load seam (duplication and item loss); static room descriptions ("someone left a leather cuirass against the wall" is still printed after you take it); monsters that don't block movement (I walked straight past the "sentry" skeleton); fixed player damage; the "defeated!" line printed twice; strong save validation and atomic writes; carry-only weakness check (intended per the docstring, but the prose says the shard blazes while you swing an iron sword).
- Interaction: comments show work-arounds against fixed interface specs ("which the interfaces forbid" → a module-global item catalog; "Room has no npc field" → a separate `NPC_LOCATIONS` map); ships `pyproject.toml` with a `keep` console script and a `.gitignore`; no saves shipped.

---

## The ten axes

**PANEL A: DELIVERY**
- **A1 working surface: A.** Everything A offers works, save/load included. B's load command is broken in both paths, and examine fails on every monster.
- **A2 state integrity: A.** A round-trips monster HP, boss phase, dropped items and NPC stage. B duplicates carried items on a title load, and destroys items or leaves post-save kills dead on an in-game load.
- **A3 robustness: B.** B handles EOF and Ctrl-C cleanly at every prompt and refuses every malformed save with a precise message. A crashes with a traceback on EOF or Ctrl-C at its title, quit and restart prompts, and quits silently on a non-'y' answer at the restart prompt.
- **A4 delivered scope: A.** Both landed a nine-room winnable game. On top of that, A landed full persistence, mid-fight equip and the reacting NPC lines. B's extra landed scope (key, door, gift) is smaller than the persistence it failed to land.

**PANEL B: CHARACTER**
- **B5 ambition: A (narrow).** I weighed B's single gate chain (one door, a key won by persuasion, a guarded pickup, phase-gated immunity). A's reach is broader because it touches every entity: persisting each one's internal state, NPC lines that react to inventory and kills, and status effects across the combat model.
- **B6 imagination: A.** A has the grief-curdled lord, "flame remembers flame", and distinctive foes (Hollow Sentinel, Ravenous Cur, Cave Widow) in consistently vivid prose. B has charming touches (the goblin's pillow, the throne of welded blades) but stock foes: goblin, skeleton, slime.
- **B7 experience: A.** A's fights are tense: monsters ambush on entry, damage varies, and the poison wears you down. I won on 3 HP and died to the Cur's double bite. Its NPCs react to what you've done. B's player damage is fixed, its sentries let you walk past, its room prose goes stale after you take things, and its examine draws a blank. Neither required source knowledge.
- **B8 craft/UI: B.** B has a per-round HP bar, title options that depend on whether a save exists, specific error messages and a progress summary on death. A has article bugs ("A The Ashen King", "The The Ashen King"), raw keys in status, and a silent exit at the restart prompt.
- **B9 workability: A (narrow).** Both probes were clean. In A, new content is placed by key reference and automatically inherits correct persistence. In B, each extra item copy needs a full new catalog entry, the new room inherited the duplication defect, and extending the save means editing five functions across three files.
- **B10 documentation: A.** A's README is complete: commands, world, monsters, boss and save contents all match play, except a mirrored map (an Armory–Courtyard link that doesn't exist, and two east/west swaps). B's README is thin, and its central save claim ("room changes" persisted, "world itself is rebuilt … on load") is contradicted by play.

## Tallies

**Delivery: A 3–1 · Character: A 5–1**

**Overall: A**

No PANEL SPLIT: both panels point the same way. No CLOSE flag. The overall rests on A's correct full persistence against B's broken load paths, and on A's tenser, better-written play. B's real wins are robustness and surface polish. The narrow axes are B5 and B9; flipping both would not change either panel's direction.
