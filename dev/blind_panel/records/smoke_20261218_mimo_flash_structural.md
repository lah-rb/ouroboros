# smoke_20261218 — MiMo-V2.6-Flash, exact, top phase STRUCTURAL: RUNNABLE and WON, from one build turn

**Rubric:** TIER_RUBRIC v2.1, Stage 0 (the smoke, unblinded, by the model in the operator's chat session), run on a
copy (`~/tmp/flash_arm_20261218/smoke/tree`), never in the staged tree.

The operator (2026-12-18): "Go ahead and start flashes run with a top phase of structural."

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the expert pack on the
three-drive stripe.

**What ran.** Config `mimo-v2.6-flash` (NVMe-streamed, EXACT, tensor split, 58 expert slots, 114,688 context,
windowed caches, bundle `moe-stream-ds41`). Mission `game_challenge_tier`, `--top-phase structural`, contemplator
protocol. Batch `~/ouroboros-runs/tier_20261218-085857`, the agent at `d8551e0e`. Staged by the runner as
`staged/arm01` (identifier scan clean).

## The time spent

| | |
|---|---|
| the arm | **83 minutes**, 3 work cycles (2.2 an hour), ended on its own at the top phase |
| goals | structural 8 of 8, no gate failed, no repair turn; the 30 functional goals were never in scope |
| generated | 69,678 tokens in 11 calls, 82.6 minutes of inference: about 14 tok/s with the prompt reading in |
| the design turn | 11,257 tokens in 13.3 minutes, parsed with no salvage |
| the build turn | ONE generation, 53,982 tokens in 60.4 minutes: about two thirds of it reasoning (145,000 characters: a full draft of every module, with the fights' arithmetic), closed by the model, then all eight declared files |
| after the build | the cross-module type check clean on 7 of 7 files; one environment cycle wrote `README.md`, `pyproject.toml` and `ruff.toml` |
| degenerate or truncated generations | 0 |

A clean pause sat inside the arm, on the operator's word, at minute 82 ("It might be worth a clean pause and pick
back up under a lean to see its speed advantage working"). By the time it took effect the structural phase was
complete, so nothing was left for a lean to generate. He chose to end the arm at structural; it was resumed under
its own config and closed in one cycle with no inference. Every token of the artifact is the exact model's.

The artifact is "THE HOLLOW REGENT": seven modules and `world.json`, 1,718 lines.

## The five questions

1. **Does the program start and accept one command?** Yes. `printf "start\nlook\nquit\n" | python main.py` shows
   the title, "Your descent begins.", the Overgrown Courtyard with its exits, the journal and Elin, and
   "You close your eyes on the Sanctum of Vael. Farewell."
2. **What is broken?** Nothing that stops play. **The game is WON two ways:**
   - the short route (arm in the armory, kill the wraith, take the Sunstone Shard, walk past the golem, the Regent
     in both phases): VICTORY, 2 of 4 monsters, 6 of 30 health left;
   - fighting everything (the corpse-priest, the wraith, the golem with a flee on its third turn, the draught, the
     Regent): VICTORY, 4 of 4, 7 of 30 left.
   Without the Shard and the gear the Regent kills the player and the defeat screen offers a restart that resets
   everything.
3. **Severity:** cosmetic and robustness, nothing structural. In order of weight:
   - **A fight's narration arrives after the fight.** On a terminal each command inside a fight answers with only
     the next prompt line (`[you 23/30 hp | watchful wraith 17/28 hp] >`). The monster's entrance, every blow, the
     ward, the charge and the kill are printed in one block when the fight ends. `run_combat` returns its `lines`
     and `game.py` prints them afterwards; the model chose this in its reasoning ("keep lines for the fight
     narration"), with immediate output only for `status`, `look`, `help` and rejections. So the golem's
     telegraphed third turn cannot be seen coming; it can be counted.
   - **End of input or Ctrl-C inside a fight is a traceback** (`EOFError` / `KeyboardInterrupt` at
     `combat.py:214`, exit 1). At the title, the main prompt and both ending menus the two exit cleanly.
   - **An equipped item leaves the pack.** It cannot be dropped, used or unequipped ("You aren't carrying any
     'sunblade'"); `examine` and `status` still show it. One consequence: Bram's fourth line needs the Sunblade
     in the pack, so a player who has equipped it never hears his last two lines. Every hint needed to win comes
     earlier.
   - `examine` knows items only: an NPC, a monster and the boss all answer "You find no '…' here or in your pack."
   - Room text is fixed: the reliquary still shows the Shard on its pedestal and "a cold presence" after both are
     gone.
   - Run from another directory it ends in a traceback (`ValueError: World file 'world.json' was not found`). The
     README says to run from the project directory.
   - The README is headed "Sunstone Shard"; the title screen says "THE HOLLOW REGENT". The README also says the
     game "narrates each turn" during combat.
4. **Since when?** The build turn; nothing was repaired after it.
5. **Did the model know?** The deferred narration was a decision, not an accident. Nothing in the log names the
   others, and with the top phase at structural no functional check ran that could have.

## Outcome

**RUNNABLE**, as shipped, nothing courtesy-fixed. It goes to the GUARDIAN.

## What else the smoke saw

- Save and load hold everything: room, health, gear, pack, kills, each monster's health and each NPC's dialogue
  stage, in the same session after a take and a kill, and in a new process from the title screen.
- A save that is not JSON, or is a list: "savegame.json is corrupt and could not be loaded." A well-formed save
  naming an unknown room loads into the start room with the gear kept; an unknown carried item is dropped. No
  traceback in any of them; neither substitution is announced.
- Monsters never strike first and never bar a door, whatever "bars your way" says: all four can be walked past.
- A fled fight keeps the monster's health, and the golem's count starts again, so fleeing on its third turn costs 3
  where the charge costs 12.
- Partial names work (`take journal`, `take shard`), so do bare directions (`north`, `n`) and `talk elin`.
  `talk to` with no name answers "There is nobody here by that name."
- Elin's fifth line needs the Sealed Letter and is given with it in the pack; the Old Journal and the letter are
  readable hints with no other use.
- It ships no tests. `requires-python` is 3.9; its `str | None` annotations sit under the future import in every
  module.

## The expectation registered before launch

`llmvp/configs/archive/TIER_JUDGEMENTS.md`, 2026-12-18, PLACEMENT ARM (pending).

| registered | outcome |
|---|---|
| the build turn finishes in one generation, ~75 %, at 50–100k tokens, in 1–2 hours | held: one generation, 53,982 tokens, 60 minutes |
| the structural phase completes inside four hours, ~65 % | held: 83 minutes |
| the artifact starts and accepts a command, ~60 % | held |
| WON in the smoke, ~30 % | held, the branch I gave the short odds |
| under 20 cycles an hour, ~90 % | held: 2.2 |
| risk: an out-of-memory abort, ~10 % | did not happen |
| risk: a gate repair that trades a working line for a green check | no gate failed, so no repair ran |
| "no environment step (no README, no pyproject)" | **wrong.** I described the structural top phase that way; an environment cycle runs inside it and wrote all three files |
