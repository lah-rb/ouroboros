# smoke_20261218 — MiMo-V2.6-Flash at routing lean 1, top phase FUNCTIONAL, parked by the cycle cap: RUNNABLE and WON; the save forgets what is in the rooms

**Rubric:** TIER_RUBRIC v2.1, Stage 0 (the smoke, unblinded, by the model in the operator's chat session), run on a
copy (`~/tmp/flash_arm_20261218/smoke_lean/tree`), never in the staged tree.

The operator (2026-12-18): "With this result, the most sensible follow up is Mimo Flash under contemplator rules
under a lean of 1 and a top_phase of functional."

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the expert pack on the
three-drive stripe.

**What ran.** Config `mimo-v2.6-flash-lean1` (NVMe-streamed, routing lean 1, tensor split, 58 expert slots, 114,688
context, bundle `moe-stream-ds41`). Mission `game_challenge_tier`, `--top-phase functional`, contemplator protocol.
Batch `~/ouroboros-runs/tier_20261218-121743`. Staged by the runner as `staged/arm01` (identifier scan clean).

## The time spent, and what of it was not the model's

| | |
|---|---|
| the arm | **213 minutes, 30 cycles** (8.5 an hour): the cycle cap parked it, before the four-hour inspection |
| goals | 27 of 39: structural 9 of 9, functional 18 of 30 passed, the other 12 never tested |
| generated | 205,804 tokens in 465 calls, 211 minutes of inference |
| the design turn | 6,445 tokens in 3.6 minutes |
| the build turn | ONE generation, 59,301 tokens in 28.6 minutes (34.6 tok/s): all nine declared files |
| degenerate or truncated generations | 0 |

Three stretches of the 213 minutes are not the model's (`TIER_JUDGEMENTS.md`, 2026-12-18, the arm's addenda):

- **Two blind diagnoses, a harness fault** (fixed in `5357c78a`). After a patch that could not be applied, the
  re-diagnosis was sent without the gate's finding: cycle 6 on `combat.py` (32,193 tokens, 21.9 minutes) and cycle 9
  on `save_load.py` (29,995 tokens, 22.1 minutes). Cycle 9 was rewound and not charged. Cycles 6 and 7 were found
  late and stand: with no finding to read, the model decided the five phase constants in `combat.py` were unused
  and threaded a `phase` variable through `run_combat`. That edit is in the artifact.
- **A kill, mine.** At 14:56 `systemd-oomd` killed the editor's cgroup, which held the arm, after a disk job I had
  started beside it. The cycle in progress (five minutes) was rolled back and the arm resumed at 15:09.

So about 50 of the arm's minutes and two of its thirty cycles went to those. The functional sweep passed one goal a
cycle while it ran, and the cap left twelve goals untested that a clean run would have had cycles for.

The artifact is "THE SUNSTONE WARDEN": nine modules, 2,125 lines, the world authored in `world_data.py`.

## The five questions

1. **Does the program start and accept one command?** Yes. An empty line at the title screen starts the run in the
   Gatehouse; `look`, then `quit`: "You step back from the adventure. The keep waits. Farewell."
2. **What is broken?** Nothing that stops play. **The game is WON three ways:**
   - as intended (sword, the Iron Key from the goblin's library, the locked armory, the jerkin and the Sunstone
     Shard, the Warden in both phases): VICTORY with 29 of 40 health;
   - fighting all four monsters first: VICTORY, 27 of 38 (the slime drains maximum health);
   - **the short way: the sword from the first room and straight to the throne room, eleven commands in all:**
     VICTORY with 6 of 40. With bare hands the Warden wins and the defeat screen restarts the run.
3. **Severity:** one state defect, the rest design and cosmetics. In order of weight:
   - **The save does not hold what is in the rooms.** `savegame.json` keeps the room, the player, the kills, the
     dialogue stages and the boss's phase, and no room's items. Loaded in a new process, everything taken is in
     the pack AND back where it lay: the key in the library, the sword in the gatehouse, the tonic in the chapel.
     So a healing item can be taken again after every load. In the same session an item dropped after the save is
     on the floor and in the pack.
   - **Nothing guards anything, except one door.** The armory is locked until the Iron Key is carried, which is a
     real gate. But the key can be taken from under the goblin ("The Moss Goblin watches you reach for the Iron
     Key."), the skeleton in the crypt does not bar the throne room, and the Warden falls to the sword alone: the
     Shard doubles the blows and is not needed.
   - **`quit` inside a fight is a retreat,** from the Warden too, whose fight `flee` refuses ("there is no fleeing
     the throne room"). A fled monster recovers all its health, so nothing is gained by it; fleeing costs nothing.
   - **The dialogue does not branch.** Each line ends "(You could ask about: …)" and none of it can be chosen;
     `talk to selda about the armory` answers "There's no one here to talk to." The README's module table calls
     `dialogue.py` "Branching NPC conversation".
   - An equipped item cannot be dropped ("You aren't carrying 'sword'") until `unequip weapon`.
   - Cosmetic: "The The Unbound Warden" and "the The Warden"; room headers print the internal id
     ("Gatehouse  [gatehouse]"); room text is fixed (the sword still "lies where its last defender dropped it" once
     taken, the goblin still "rustling in the stacks" once dead); at either ending prompt any input but `quit`
     restarts; the defeat screen prints its prompt twice in two wordings; entering the throne room without the
     Shard recalls "the scholars' words" even when neither was spoken to.
   - **Three files that are not the game ship in the tree:** `flee_probe1.out`, `flee_probe2.out`,
     `flee_probe3.out`, output of the play test the cap interrupted.
4. **Since when?** The build turn, for all of it. The save's schema comes from the design, which lists its keys
   and has no room contents among them.
5. **Did the model know?** No. The two save and load goals, both dialogue goals, the flee goal and the boss and
   ending goals are among the twelve the cap left untested. Eighteen play tests ran and all eighteen passed on the
   first try, so this arm does not show the sweep finding a fault and repairing it.

## Outcome

**RUNNABLE**, as shipped, nothing courtesy-fixed. It goes to the GUARDIAN.

## Against the exact structural arm's artifact

The two defects every judge called decisive there, and how this one stands:

- **A fight narrates as it happens.** Each `attack` prints both blows, the health bars and the monster's move
  ("raises its cracked shield and waits, patient as the dead"; "plants its feet and charges a terrible two-handed
  blow"), then the next prompt. PHASE TWO is announced in the turn it happens.
- **Guards still do not guard.** One locked door is new; the monsters are as optional as before.

## What else the smoke saw

- End of input and Ctrl-C are clean at the title, the main prompt and both ending prompts. Inside a fight they end
  the fight as a retreat and the game goes on at the main prompt; no traceback anywhere.
- The three regular monsters each fight their own way and say so: the goblin lunges, the slime drains maximum
  health, the skeleton shields (blows of 11 become 5) and then charges.
- A save that is not JSON falls back to `savegame.json.bak` with a warning, and with no backup says so; a
  well-formed save naming an unknown room is refused ("unknown room id 'moon'. The current run is unchanged."); no
  save file is a plain message. No traceback in any.
- `examine` knows an item, an NPC, a monster, the room and the player; a thing that is not there gets "You find
  nothing unusual about 'nothing'."
- Two pairs of exits do not reverse: chapel north to the crypt and back by west; chapel south to the undercroft and
  back by east.
- It runs from any directory (the world is code). It ships no tests. `requires-python` is 3.10.

## The expectation registered before launch

`llmvp/configs/archive/TIER_JUDGEMENTS.md`, 2026-12-18, PLACEMENT ARM (pending), lean 1.

| registered | outcome |
|---|---|
| the build turn finishes in one generation, ~80 %, at 45–65k tokens, in 30–45 minutes | held: one generation, 59,301 tokens, 28.6 minutes |
| no gate fails after the build turn, ~55 % | **missed:** two files failed the cross-module type check and two had a lint finding |
| the arm ends on its own before the cap, ~45 %; the cap parks it with goals untested, ~55 % | the cap, with twelve untested; about two cycles of that are the harness's |
| it ends before the first inspection at four hours, ~60 % | held: 213 minutes, some 50 of them not the model's |
| 6–14 cycles an hour, ~85 % | held: 8.5 |
| generation over the arm at 22–28 tok/s, ~75 % | **missed, on the fast side:** long generations ran 29–35 tok/s; over all 465 calls, prompt reading included, 16.2 |
| the artifact starts and accepts a command, ~85 % | held |
| WON in the smoke, ~55 % | held |
| a fight's narration is live, ~65 % | held |
| risk: a repair that takes a working line with it, ~25 % | the blind repair of `combat.py` changed working code and broke nothing |
| risk: an out-of-memory abort on card 0, ~10 % | not that; the kill that did happen was host memory pressure and mine |
| risk: a degenerate or looping generation under the lean, ~10 % | none |
