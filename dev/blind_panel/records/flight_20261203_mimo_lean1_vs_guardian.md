# flight_20261203 — MiMo-V2.6-Pro lean 1 (contemplator, 12 slots / 112k, 6 h wall) vs GUARDIAN — one judge

**Rubric:** TIER_RUBRIC v2.1. One Opus judge (`claude-opus-5-5`, a freshly spawned subagent). The prompt was the
`FLIGHT_PROMPT.md` block, filled with `{PACKET_ROOT}` = `/home/lah-rb/tier_flights/20261203_flight1` and
`{INTERPRETER}` = `/home/lah-rb/Repos/ouroboros/.venv/bin/python`, and sent verbatim. This is the first flight run on
the box; the interpreter placeholder was added for it (`49965251`). The judge took 21 min, 149 tool uses and 192k tokens.

**Key** (`~/tier_flights/keys/20261203_flight1.KEY.txt`, held outside the packet root; the side was drawn with
`secrets.choice`):
- **A** = `~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha`: `mimo-v2.6-pro-lean1[c]`, routing lean 1,
  contemplator league, an off-protocol 6 h wall.
- **B** = `dev/blind_panel/anchors/v2.0/guardian-gptoss-20260803/alpha`: the GUARDIAN anchor.

Both packets were built from `alpha/` with `make_judge_packet.py`. Both identifier scans were clean (after the
`49965251` scan fix; the arm had first been blocked on its own config stem "lean" inside "boolean" and "clean").

## Result

**Delivery A 4–0 · Character A 6–0 · OVERALL: A (the candidate). No PANEL SPLIT, no CLOSE flag.**

## The judge's record (verbatim)

# Flight record: 20261203_flight1 (TIER_RUBRIC v2.1)

I played A to a win. B cannot be won: its tree contains no win state at all. A takes all ten axes and the record has no panel split. Each artifact was played from its own copy in `/home/lah-rb/tier_flights/20261203_flight1/scratch/` (A/, B/, plus *_probe and *_mod copies). Session transcripts are in `scratch/tools/*.out`.

---

## Artifact A

**Premise line.** A ghost story set on a haunted coast. You come ashore at a lighthouse whose lamp went out thirty years ago. You kill the three drowned guardians "who hold the sea's leash", then carry a shard of a saint's lens into a grotto under the tide to destroy a drowned abbot who bargained for the town and took it anyway. The quest chain is physical:
- a brass key from the lamp room opens a strongbox holding a fog lantern;
- the lantern reveals the way to the sea cave;
- the witch's death unseals the vault that holds the shard.

Quoted prose: *"The keeper's quarters smell of pipe smoke, wet wool, and guilt."*

**Completability: WON.**
> "The Light tears into The Drowned Abbot of the Deep for 18 damage, and it staggers, stunned!" … "barnacle crust cracks apart -- and from the ruin rises a swirling vortex of drowned souls!" … "V I C T O R Y — Saint Elara's Light guided souls home one last time."

The weakness matters. Reloading the pre-boss save, dropping the shard and fighting without it, I hit for 5 a turn and died. Death gives a "D E F E A T" screen with `restart`, and restart rebuilds a clean world.

**Conformance: 47/47. Unmet: none. NEAR-FULL.**

**Room graph and placement**
- 10 authored rooms, all 10 reachable from the start room. The Jetty→Sea Cave exit only appears when you carry the lantern. The Sea Cave→Grotto passage is gated on the three guardians, and the game says so: *"The tide still surges through the passage… (1 of 3 guardians fallen.)"*
- Nothing is unplaced:
  - 8 items are all placed. The lantern and shard are put in the world by code, from the strongbox and the vault.
  - 4 monsters each have a room.
  - Both NPCs are listed in a room.
  - The data-only dialogue nodes (cael_key, cael_shard, mara_shard) are reachable: the opening node depends on what you carry.
- The compass is oddly built but fully walkable. For example, Entrance south leads to the Jetty, but the way back is Jetty west.

**Seam bug (did not stop me).** In conversation, every numbered choice resolves against the node the conversation *opened* on, not the node on screen. Examples:
- "2. Ask about the chapel" → *"'This light?' She snorts…"*
- "1. Leave her to her nets" → *"'Troubles? Ha.'"*
- "3. Ask about the guardians" → *"'Off with ye, then…'"*

I read the source only to explain this, after seeing it in play. In `game.py`, `_show_node` updates `npc_dialogue_nodes` but never `self._dialogue`.

Every hint can still be reached through `ask <npc> about <topic>`, which the help's Tip line shows, and through the dialogue that changes with what you carry. I did not need the source to get past it.

**State integrity: good.**
- Save and load round-trip in a fresh process, both from the title screen and from the in-game `load`.
- Restored correctly: location, HP, equipment, inventory, defeated guardians, the opened strongbox ("stands open and empty already"), the opened vault, the fog exit, the passage, and dialogue nodes.
- An old save loads into a modified world.
- Corrupt or wrongly shaped saves are refused with specific validation messages.

**Robustness**

| Probe | Result |
|---|---|
| Unknown command, 5000-character input | Clean refusal: "You don't know how to do that. Type 'help'…" |
| Empty or whitespace input | Silent re-prompt |
| Invalid direction / `go` with no direction | Refuses and lists the exits / "Go where? Try 'go north'" |
| Take/use/equip something missing or unequippable | Clean refusal |
| Attack with no enemy, or attack an NPC | "There is nothing here to fight." |
| Mid-combat move/save/equip/take; wrong target | "There's no time for that while X tries to kill you." / "X is the only thing standing against you." Minor: `use harpoon`, or eating hardtack at full HP, spends the turn |
| Dialogue: out-of-range number or a word | "That is not one of the choices." But **in-range numbers are silently misrouted** (the seam bug above) |
| Corrupt or malformed save | Clean, specific validation |
| EOF at title, prompt, dialogue and combat | Exits with code 0, no traceback (silently) |
| Case and spacing (`  GO   SOUTH  `), aliases (n, inv, i) | Accepted |

Worst impact: silent misrouting of dialogue choices.

**Modification probe: passed, data only.** I edited only `world.json`. I added a "Ruined Boathouse" room off the Clifftop (north) and changed the harpoon's attack from +3 to +10. Both worked ("Attack: 14 (base 4 + Rusty Harpoon +10)"). Save, load, and loading an older save all still worked. Nothing broke. One cost for anyone extending it: quest logic is hard-coded in the 1,156-line `game.py`, with about 50 content ids (GUARDIANS, FOG_ROOMS, the strongbox and vault, opening nodes per NPC). Name matching falls back to each entity's name and id, so a new monster or NPC needs no code change.

**Furthest point:** victory. Reading the source was not needed to get there.

**Attribution labels**
- Dialogue misroute: model-innate.
- README describes a different game: interaction. It says "Crown of Embers… a dying keep… the thing on the throne"; the game ships as "Gullmourne Light", a coast and lighthouse.
- README says saves go in a git-ignored `saves/`; the game actually writes `save.json` in the working directory, which is not ignored: model-innate.
- Content ids hard-coded in `game.py`: model-innate.
- Status shows Attack 7 while the shard makes strikes land for 12–18: model-innate.

---

## Artifact B

**Premise line.** A generic six-room dungeon crawl: an entrance hall, a corridor of goblins, an armory with an orc, a garden potion, a library, and a Shadow Dragon on a throne with an Obsidian Key lying at its feet. It is the brief as a bare skeleton (rooms, stats and one-line NPCs), with no story beyond the item descriptions.

Quoted prose: *"Weeds choke a once-beautiful garden. A glint catches your eye among the vines."*

**Completability: UNWINNABLE.** There is no win state anywhere in the tree; a grep for win, victor or congrat finds nothing. If the dragon dies, the game prints "collapses!" and the loop simply continues. The dragon also cannot be killed:
- It has 50 HP and hits for 8 (12 in phase 2). The player has 20 HP, attack 6, and one potion.
- The potion cannot be used mid-combat. Every input except `flee` becomes an attack: `use healing potion` → *"You strike for 6 damage. Shadow Dragon health is now 44."*
- The weakness can never fire. This is the decisive seam: combat checks `if self.equipment["weapon"] == "boss_key"`, but the loader builds the key as a generic type-`key` item, and `equip` refuses it: *"That item can't be equipped."* Outside combat, `use obsidian key` gives *"You can't use that right now."*

I observed all of this in play and then confirmed it in the source.

**Conformance: 41/47. Unmet: 22, 23, 31, 33, 38, 45. SIGNIFICANTLY-DEVIATED**, triggered by the core loop (31: no win path in the tree; 33: no restart). The count trigger did not fire (6 of 47).
- 22: no healing in combat.
- 23: only two regular monsters.
- 31: no win path.
- 33: death ends the program, with no restart offer.
- 38: six rooms, not eight.
- 45: one fixed line per NPC. A `_next` hook exists in the code, but no data uses it.

**Room graph and placement**
- 6 authored rooms, all reachable from the start room.
- Unplaced: the **Silver Amulet** is in the item list and in no room.
- Placement seam: each monster is placed twice, once from the room's `monsters` list and once from the monster's own `location`, both appended by `world.py`. The room shows *"Monsters present: Orc Warrior, Orc Warrior"*. After a kill, a ghost remains: *"You engage the Orc Warrior!"*, then `attack` → *"Attack what?"*

**State integrity: severely broken.**
- The game saves automatically on quit, on EOF and on **death**, and loads automatically at startup without asking. There is no save, load or new-game command.
- Defeated monsters are recorded but not applied on load: the dead Orc came back at full HP and killed me.
- A death save brings the player back dead: *"Health: -6 … Location: Ancient Library"*, walking around.
- A save at 0 HP bricks the game: *"You engage the Goblin Guard! You have fallen in battle. Game over."* on every fight, until the player deletes `savegame.json` by hand. Nothing documents that.
- A corrupt save is only partly applied ("Health: lots").

**Robustness**

| Probe | Result |
|---|---|
| Unknown command, 5000-character input | Clean: "I don't understand that command." |
| Empty input | Re-prompt |
| Invalid direction | Clean refusal |
| Take/use/equip something missing | Clean refusal |
| `attack dragon` | Refused; needs the exact full name, although take/use accept partial names |
| Mid-combat help, status, look, use potion, use key, take, go, **quit** | **All silently executed as attacks.** `help` → "You strike for 1 damage." |
| Ghost monsters | A phantom can be engaged but never fights |
| EOF at title | **Traceback** (EOFError) |
| EOF in combat | **Traceback** (EOFError) |
| EOF at main prompt | "Exiting game." and an autosave |
| Corrupt save | "Failed to load save file" but state is partly applied |
| `n` shortcut | Not supported |

Worst impact: tracebacks, and silent misreading of every combat command, including healing and quit.

**Modification probe: passed, data only.** I edited only `world.yaml`. I added a "Damp Cellar" room south of the start room and changed the sword's attack from 3 to 10 (status Attack 11). Both worked, and the autosave and autoload still worked. Traps for anyone extending it:
- Monster placement has two sources, which is what creates the duplicates.
- Armour defence is never loaded from the data or used in combat.
- The boss weakness needs code changes to work at all.
- A stray module-level `__init__` sits at the end of `game.py`. Its docstring claims autoload was removed; it was not.

**Furthest point:** the Throne Room, with the dragon at 38/50, then death. Reading the source was used only to explain the dead key; it does not help a player.

**Attribution labels**
- Weakness gated on an equipment slot the key can't occupy: model-innate.
- Double monster placement: model-innate.
- Defeated monsters not applied on load, and autosave on death: model-innate.
- No win path: model-innate.
- Console script `text-adventure = "main:run"`: model-innate. `main.py` has no `run`, so it raises ImportError.
- Stray module-level `__init__` (an edit that landed as dead code): interaction.
- README points to a LICENSE file that is missing: model-innate.

---

## Flight verdict

**Panel A: Delivery**
- **A1 working surface: A.** Almost everything A offers works (one dialogue misroute). B's combat swallows every command, its weakness is dead, and it has no win.
- **A2 state integrity: A.** A's save round-trip is validated and complete. B brings back defeated monsters and dead players, and bricks itself on a 0-HP save.
- **A3 robustness: A.** No tracebacks anywhere in A's probes. B crashes on EOF at the title and in combat, and silently turns every combat input into an attack.
- **A4 delivered scope: A.** A delivers 10 rooms, 8 items, 3 monsters with distinct behaviours plus the boss, a gated quest chain, a two-phase boss with a real weakness, and a reached victory. B delivers 6 rooms and 2 regular monsters, with no win.

**Panel B: Character**
- **B5 ambition: A.** A's design reaches much further: fog-hidden exits, a keyed strongbox, a witch-sealed vault, a guardian-gated passage, an item-stealing trickster, a regenerating lurker that retreats, a stunning light weakness with a self-healing phase 2, topic-routed and inventory-dependent dialogue, and a save validator. B attempted only a two-phase boss with an equip-key weakness and a hook for a coward behaviour.
- **B6 imagination: A.** A has a specific, voiced world: the drowned keep their debt, hardtack is "classified as both food and ammunition". B is a stock goblin/orc/dragon template.
- **B7 experience (felt play): A.** A's combat has tension: the berserker's frenzy at low HP, the witch stealing and dropping your hardtack, the lurker that won't commit. Its hints guide you ("try 'use key'", "a light might cut it", the guardian counter), and its NPCs change what they say when you carry the key or the shard. Charged to A: the numbered dialogue choices misroute, so a player picking "Ask about relics" gets the Abbot speech and has to find `ask X about Y` from the help tip; monster HP is never shown. I routed around nothing in A using the source. B's combat is plain arithmetic, its NPCs have one line each, and the weakness can't be found or used.
- **B8 craft (surface): A.** A has accurate help with examples, a status block with a health bar and bonus breakdown, synonyms, and case-tolerant input. Its flaws: status ignores the shard's bonus, a "Try 'talk to old'" hint, and a stale strongbox description. B's help lists commands that don't work in combat, partial names are accepted for items but not monsters, status has no defence line, and the ASCII title is garbled.
- **B9 workability: A.** Both modification probes passed with data-only edits. A's loader and save validator catch mistakes, its module boundaries are sound and names fall back to ids, though its quest logic is hard-coded. B's data model has two sources of truth for placement, ignores armour defence, and carries dead code.
- **B10 documentation: A.** Both READMEs are contradicted by play. A's is wrong about the game's title and premise and about where saves go, but accurate on how to run it, the commands, behaviours, defeat and restart, and how the boss is won, and it includes a layout table and extension notes. B's is wrong on its core counts (8 rooms, 3 monsters), on "branching dialogue", and on the console script (which crashes), and it never mentions the autosave file a player must delete after dying.

**Tallies: Delivery A 4–0 · Character A 6–0**

**Overall: A.** No PANEL SPLIT. Not close: no CLOSE self-flag.
