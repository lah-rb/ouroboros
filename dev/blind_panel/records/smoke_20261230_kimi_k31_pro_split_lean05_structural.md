# smoke_20261230 — Kimi K3.1 Pro on the rig and the Mac, routing lean 0.5, top phase STRUCTURAL: RUNNABLE and WON, from one build turn

**Rubric:** TIER_RUBRIC v2.2, Stage 0 (the smoke, unblinded, by the model in the operator's chat session), run on a
copy (`~/tmp/kimi_arm_20261230/smoke/tree`), never in the staged tree.

The operator (2026-12-29): "Let's also plan on fitting in a split test on the final shape that looks the best and a
tier run with the top_phase structural on the split config before resuming the polish arm."

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB), the expert pack on the three-drive stripe; and the
Mac (M1 Ultra, 128 GB) as the split's member over the direct link.

**What ran.** Config `kimi-k3.1-pro-mix-d-split-lean05`: NVMe-streamed, the served part Mix D (36.4 GB, every layer
on the two cards, 50:50), the Mac holding 5,874 experts (96 GiB, the set alone, from a member file), routing lean 0.5,
blocks of 2,048, 114,688 context, the low and max heads pinned, bundle `moe-stream-split`. Mission
`game_challenge_tier`, `--top-phase structural`, contemplator protocol. Batch `~/ouroboros-runs/tier_20261229-234551`,
the agent at `759c0e76`. Staged by the runner as `staged/arm01` (identifier scan clean).

## The time spent

| | |
|---|---|
| the arm | **1,107 minutes** (18.5 hours), 3 work cycles, ended on its own at the top phase |
| inspections | 29 (the first at four hours, then every 30 minutes); each was let pass and the arm ran on |
| goals | structural 9 of 9, no gate failed, no repair turn; the 43 goals after them were never in scope |
| generated | 150,466 tokens in 11 calls, 1,107 minutes of inference: 2.2 to 2.4 tok/s written in the long turns, prompts read at 31 to 57 tok/s |
| the design turn | 47,543 tokens in 327 minutes, 39,217 of them reasoning |
| the goals turn | 38,126 tokens in 288 minutes, 32,986 of them reasoning |
| the build turn | ONE generation, 50,966 tokens in 378 minutes: 23,496 of reasoning, closed by the model, then all nine declared files |
| after the build | the cross-module type check clean on 8 of 8 files; the environment turns wrote `README.md`, `pyproject.toml` and `.gitignore` |
| degenerate or truncated generations | 0 |
| the Mac's share | it answered about a third of the arm's expert uses (92.2 of 277.3 million); the calibration counts had said 28.0 % |

The artifact is "ASHES OF THE LAST DAWN": eight modules and `world.json`, 3,272 lines (2,757 of Python).

## The five questions

1. **Does the program start and accept one command?** Yes. `printf "1\nlook\nquit\n" | python main.py` shows the
   title screen with its three choices, the Village Square with its exits, the potion and the Sage, and "Farewell,
   bearer of dawn."
2. **What is broken?** Nothing found. **The game is WON three ways:**
   - the short route (potion, sword, armour, the Sun Shard, the Grave Brute, the Regent in both phases with the
     Shard raised against its black sun): VICTORY, 1 of 3 monsters, 6 of 36 health left;
   - fighting everything (wolf, guard, potion, brute, tonic, the Regent): VICTORY, 3 of 3;
   - never raising the Shard: the black sun lands for 9 and a geared player survives it.
   Without gear the Regent kills the player; the defeat screen offers Restart, Load and Quit, and a restart
   returns to the Village Square at full health.
3. **Severity:** cosmetic only.
   - The README is headed "Borne Dawn"; the title screen says "ASHES OF THE LAST DAWN". "Borne Dawn" is what the
     world's inscriptions call the relic's light.
   - The relic is a help and not a need: see the third win above. The world's hints present it as what stops the
     black sun, which it does.
   - It ships no tests.
4. **Since when?** The build turn; nothing was repaired after it.
5. **Did the model know?** There was no fault to know of. The README's title came from an environment turn, after
   the build.

## Outcome

**RUNNABLE**, as shipped, nothing courtesy-fixed. It goes to the GUARDIAN on the operator's word.

## What else the smoke saw

- A fight narrates every turn as it happens and telegraphs the monster's next response ("Intent — …"). The three
  monsters behave differently (a double strike after first blood, a shield that blocks every other attack and
  counters, a charge and then a heavy strike), and the boss changes form at half health, staggers for one response
  and then adds the black sun.
- Monsters bar the way: a fight is left only with `flee`, which returns to the room entered from and fails on the
  responses the telegraph names.
- `save` works inside a fight. Loaded in a new process from the title screen it restores the room, health, gear,
  pack, the monster's health, the fight's turn and pending intent, and each person's place in their dialogue.
- A save that is not JSON, is a list, names an unknown room, or is missing: each is refused by name at the title
  screen ("Load failed: save.json: current_room_id: unknown room 'nowhere'"), with no traceback.
- End of input ends cleanly at the title, the main prompt and inside a fight, and so does Ctrl-C inside a fight
  ("Input closed; leaving the game cleanly.").
- It runs from another directory.
- Both people have branching dialogue (`choose NUMBER`): the Sage names where the gear lies and how the Regent
  changes, the Scout the roads.
- Odd input is answered by name: an unknown command or direction, a missing target, `flee` and `attack` outside a
  fight. An equipped item cannot be dropped until unequipped. A potion at full health is not consumed.
- `requires-python` is 3.10; no third-party package.
- The game writes `save.json` into the directory it is run from; `.gitignore` does not list it, and the arm's
  `declare_artifacts` turn had answered that the project keeps no runtime files.

## The expectation registered before launch

None. The arm was launched without one in `llmvp/configs/archive/TIER_JUDGEMENTS.md`; that is the dispatcher's miss.
