# flight_20261203 — MiMo-V2.6-Pro lean 1: arm 2 (top_phase structural) vs arm 1 (6 h wall) — the self-flight, one judge

**Rubric:** TIER_RUBRIC v2.1, one Opus judge (`claude-opus-5-5`, a fresh subagent), `FLIGHT_PROMPT.md` verbatim with
`{PACKET_ROOT}` = `/home/lah-rb/tier_flights/20261203_flight3`. The operator (2026-12-03): "We will take the best of the
two artifacts that v2.6 pro produces (judged against its self first) and run further judgements on it."

**Key** (`~/tier_flights/keys/20261203_flight3.KEY.txt`, outside the packet root; sides drawn with `secrets.choice`):
- **A** = arm 2, `~/ouroboros-runs/tier_20261203-093053/staged/arm01/alpha` ("Gallows Light", top_phase structural)
- **B** = arm 1, `~/ouroboros-runs/tier_20261202-111805/staged/arm01/alpha` ("Gullmourne Light", 6 h wall)

## Result

**Delivery B 4–0 · Character B 4–2 · OVERALL: B (arm 1). No PANEL SPLIT, no CLOSE flag.** Arm 2 took B6 imagination
and B10 documentation. Arm 1 is the artifact carried forward.

## The judge's record (verbatim)

I played both games to a win; **B is the overall winner** (Delivery B 4–0, Character B 4–2, no panel split). A loses mainly because "up" doesn't work, which hides a third of its world.

## Artifact A — "Gallows Light"

**Premise.** A drowned-lighthouse ghost story. You take a key and a cutlass from a castaway's cottage, crawl a smugglers' tunnel to a sunken shrine, and drive a whalebone harpoon bolt into the Drowned Warden: the thing the sea made of the old keeper, possibly Old Marrow's brother. Quote: *"Someone - something - has been tying knots in the bell rope: a noose, a lover's knot, a hangman's coil, all moving gently in air that doesn't."*

- **Completability: WON.** The route was key and bolt, `use key`, `down`, `use bolt`, attack, `use bolt` again to break the phase-2 wave → `— YOU HAVE WON —`. The boss can be reached and beaten without fighting any regular monster.
- **Conformance: 47/47, none unmet → NEAR-FULL.**
- **State integrity: good.** Save and load round-trip room, HP, inventory, equipment, a dropped item, defeated monsters, the unlocked door and used-up dialogue topics. Death → restart resets the world. One flaw: a save pointing at an unknown room loads a fresh beach start while printing "The night resumes where you left it."
- **Room graph and placement.** All 10 authored rooms are reachable from the start in the data. All 7 items, 4 monsters and 2 NPCs are placed in rooms; nothing is unplaced.
- **Decisive defect: "up" never works** (model-innate; a seam inside `parser.py`). "up" is in the direction table but is also in the list of filler words the parser strips, so `up`, `u`, `go up` and bare `upstairs` all return:
  > `Exits: south, up.` … `> Go where? Try GO NORTH — or just N, S, E, W, UP, DOWN.`
  - Only `go upstairs` or `climb upstairs` gets through. I found that by guessing in play, without the source.
  - Using the help's own vocabulary, 8 of 10 rooms are playable. The Staircase and Lamp Room are cut off, taking 2 of the 3 regular monsters, the only armour and the mirror's purpose with them. The cellar becomes a one-way trip.
  - It did **not** stop the win, because the win path uses only "down" and "east".
- **Minor issues:** the boss telegraph says "The Drowned Captain" while its status line says "drowned warden"; room text doesn't change after items are taken; `examine door` fails although the room describes the door; a heal used at full HP in combat is wasted.
- **Robustness:**

| Probe | Result |
|---|---|
| Unknown verb | Clean: "You can't 'xyzzy' here" |
| Empty input | Silent re-prompt |
| Move with no exit | "You can't go that way." |
| `up` | Wrongly read as an empty direction (**worst**) |
| Take or drop something absent | Clean |
| Equip a non-weapon | Clean |
| Heal at full HP | Refused outside combat; wasted inside combat |
| Non-combat commands in a fight | Refused without costing a turn; `quit` refused |
| Bad dialogue number | Clean; empty input leaves the conversation |
| EOF / Ctrl-C everywhere | Clean exit (EOF in a fight auto-flees and takes hits first) |
| Corrupt save | Clean message |
| Run from another directory | `FileNotFoundError` traceback |

- **Modification probe: passed, `world.json` only.** I added one room object plus a `north` exit on `tidal_tunnel`, and changed `rusty_cutlass` `attack_bonus` from 4 to 10. Status showed "Attack 14", the room was reachable, and saving inside it round-tripped. Nothing broke. A bad exit target makes the loader raise a traceback whose message names the problem. Any new room reached by "up" would be unreachable because of the parser bug.
- **Documentation:** `README.md` is 228 bytes and cut off at `## Running` (labelled interaction or framework-coupled; charged as shipped). Everything it does say is accurate.
- **Furthest point:** the win.

## Artifact B — "Gullmourne Light"

**Premise.** A haunted coast thirty years after its lamp went dark. You kill three drowned guardians, take Saint Elara's lens shard from a chapel vault, cut the fog with the keeper's lantern, and go down a low-tide passage to burn the Drowned Abbot with the Light. Quote: *"It is not glass, the old sisters said, but bottled morning."*

- **Completability: WON.** The chain is: Gull-Witch dies → vault opens with the shard; lamp-room key → strongbox → Fog Lantern; lantern → the jetty's hidden east exit; all three guardians dead → the passage opens; `use shard` stuns the boss → phase 2 → `V I C T O R Y`. Without the shard the boss kills you.
- **Conformance: 47/47, none unmet → NEAR-FULL.**
- **State integrity: good.** Save and load round-trip room items, defeated monsters, dialogue position, visited rooms and boss state. The vault, strongbox and fog are worked out from where items are, so they can't drift out of sync. Invalid saves are rejected with a list of what is wrong. Restart builds a fresh game.
- **Room graph and placement.** All 10 rooms are reachable from the start in the data; the jetty's east exit is hidden by fog and the grotto is gated by the guardians, as designed. The lens shard and lantern are in no room's item list; game events place them, and I confirmed both appear in play. All 4 monsters and 2 NPCs are placed.
- **Decisive defect: dialogue choices after the first are read against the wrong menu** (model-innate; a seam inside `game.py`). The node actually shown is recorded in one variable (`npc_dialogue_nodes`), but the choice is read from another (`self._dialogue`) that is set only when the conversation starts. So after the first choice, every number maps to the opening menu.
  > Shown `3. Ask about the guardians.` → `'Off with ye, then. Fair winds and a following sea…'`
  - The hints are still reachable by talking again or with `ask cael about relics`. It did **not** stop the win.
- **Other issues:**
  - Combat never shows the enemy's HP.
  - Unknown commands in a fight say "There's no time for that…".
  - The title box border is misaligned.
- **Robustness:**

| Probe | Result |
|---|---|
| Unknown verb | Clean |
| Empty input | Silent re-prompt |
| Move with no exit | Clean, and lists the exits |
| Bare `passage` | Unknown; `go passage` and `enter passage` work |
| Take or drop something absent | Clean |
| Equip a non-weapon | Clean |
| Heal at full HP | Refused outside combat; wasted inside combat |
| Commands in a fight | Refused; `save` and `equip` blocked, `quit` allowed |
| Dialogue menu | Choices after the first go to the wrong node (**worst**) |
| EOF / Ctrl-C | Clean everywhere |
| Corrupt save | Clean validation report |
| Run from another directory | Clean `[world error]` message |

- **Modification probe: passed, `world.json` only.** I added a room plus a `north` exit on `clifftop_path`, and changed the harpoon's attack from 3 to 10. Status showed "Attack 14", the room was reachable, and save and load worked. A bad exit gets a clean validation message. A monster added purely in data also worked, though the berserker's narration ("screams through ruined lungs") is fixed to the behaviour, not the creature. Monster and NPC aliases and all quest logic are hard-coded in the 1,156-line `game.py`.
- **Documentation:** a full README, but parts are contradicted by play (interaction). It is titled "Crown of Embers… You wake in a dying keep", while the game is "Gullmourne Light" on a coast. It says saves go "in the `saves/` directory (git-ignored)"; they go to `./save.json`, which `.gitignore` does not cover. The run command, command table, monster behaviours, file-by-file layout table and the run-from-this-directory requirement are all accurate.
- **Furthest point:** the win.

Neither game needed the source to win. I found A's `go upstairs` by guessing; B's passage is entered as `go low-tide passage`, exactly as the exit is printed.

## Flight verdict

**Panel A — Delivery**
- **A1 working surface: B.** All of B's movement and every quest gate work. A's help-advertised "up" fails on all 4 up-exits.
- **A2 state integrity: B.** Both round-trip. B rejects invalid saves, while A silently starts a new game and reports it as a resume.
- **A3 robustness: B.** Each has one silent misreading, but A also crashes when run from another directory, and B never crashes.
- **A4 delivered scope: B.** B's four-gate chain all lands and can be reached. A's tower wing, armour and mirror sit behind the "up" bug.

**Panel B — Character**
- **B5 ambition: B.** B's design reached further across the world: fog-hidden exits, the vault reveal, the strongbox, a guardian-gated passage, item-aware dialogue and "ask about" topics. A's combat is deeper (wind-up warnings, counter-items, theft), but its world is narrower.
- **B6 imagination: A.** Sharper, stranger prose and characters: the bell-rope poltergeist, a mirror that shows gulls older and wetter, Fen "cold as a lawyer", Marrow's drowned brother as the boss.
- **B7 felt play: B.** B reveals itself step by step with satisfying payoffs. A's "up" wall counts at full weight: the error message recommends the very command it refuses, so a player never reaches the tower. B's wrong dialogue answers and hidden enemy HP hurt, but they don't wall anything off.
- **B8 craft/UI: B.** B's help is accurate and its errors list your options. A shows `Exits: up` and refuses `up`, which is exactly the "won't accept the names it prints" failure the rubric names. A's in-fight HP display is better.
- **B9 workability: B.** Both modification probes passed with data-only edits. B reports bad data cleanly, has one input entry point, and ships packaging; A's parser would trap any new "up" room.
- **B10 documentation: A.** The rubric puts accuracy first. B's README names a different game and premise and gets the save location wrong, all contradicted by play. A's stub is cut off but contains nothing false. B would be more useful to a stranger if those claims were fixed.

**Tallies:** Delivery: B 4–0 · Character: B 4–2

**Overall: B.** No panel split and no CLOSE flag. Both games won and both scored 47/47, and each has one pervasive seam bug inside a single file. A's bug walls off content behind its advertised commands; B's garbles dialogue but leaves the whole game reachable. B10 is the axis most open to dispute.

My play copies, the modified versions and the input helper are in `/home/lah-rb/tier_flights/20261203_flight3/scratch/`; the original artifact trees are untouched.
