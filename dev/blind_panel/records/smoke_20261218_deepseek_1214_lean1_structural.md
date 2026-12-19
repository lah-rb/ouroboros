# smoke_20261218 — DeepSeek-V4.1-Flash-1214, lean 1, top phase STRUCTURAL: RUNNABLE and WON, from one build turn, with no reasoning loop

**Rubric:** TIER_RUBRIC v2.1, Stage 0 (the smoke, unblinded, by the model in the operator's chat session), run on a
copy (`~/tmp/ds41_1214_20261218/smoke/tree`), never in the staged tree.

The operator (2026-12-18), asked whether to start a contemplator arm on the lean 1 variant: "Yes". Then: "When the
arm starts, make its top_phase structural for the tentative placement."

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the expert pack on the
three-drive stripe.

**What ran.** Config `deepseek-v4.1-flash-1214-lean1` (NVMe-streamed, routing lean 1, tensor split, 29 expert slots,
114,688 context, bundle `moe-stream-ds41`; no temperature floor; every thinking turn at the cached head's effort,
75). Mission `game_challenge_tier`, `--top-phase structural`, contemplator protocol. Batch
`~/ouroboros-runs/tier_20261218-211335`, the agent at `7eeca449`. Staged by the runner as `staged/arm01`
(identifier scan clean).

## The time spent

| | |
|---|---|
| the arm | **84 minutes**, 3 work cycles (design, build, environment), ended on its own at the top phase |
| goals | structural 9 of 9, no gate failed, no repair turn; the 38 later goals were never in scope |
| generated | 75,117 tokens in 10 calls, 83.7 minutes of inference; 63 % of the tokens are reasoning |
| speed | generation 12.3 to 17.0 tok/s a call (16.6 on the build turn), prompts read at 73 to 104 tok/s |
| the design turn | 19,763 tokens in 20.2 minutes, parsed with no salvage |
| the build turn | ONE generation, 45,981 tokens in 47.9 minutes, 62 % of it reasoning (105,000 characters: a draft of every module, a third of the shipped lines verbatim), closed by the model, then all nine declared files |
| after the build | the cross-module type check clean on 9 of 9 files; one environment cycle wrote `README.md`, `pyproject.toml` and `.gitignore` |
| degenerate or truncated generations | 0 |

The driver's line reads "0 cyc (0.0 cyc/h)". The arm ran three work cycles. The runner reads the count from the
mission's `cycles_consumed`, and the agent books that only when a mission parks (a pause, the cycle cap, an empty
menu); this one completed in one process and booked nothing. MiMo-V2.6-Flash's structural arm of the same day read
3 only because it had been paused once.

The artifact is "THE HOLLOW KING": nine modules, 2,094 lines, the world in `world_data.py`.

## No reasoning loop

The question this checkpoint was brought in for. Its predecessor, 1017, lost 80 to 90 % of three arms to reasoning
loops, verbatim cycles of up to 22 KB.

- Every one of the ten turns ended by the model's own close; none was cut at its budget and the agent flagged none
  as degenerate.
- Measured on each turn's recorded text, the share of 12-word windows that occur more than once: 0.0 to 2.9 % in
  the reasoning, 0.0 to 3.0 % in the answers. The highest is the build turn, whose repeats are code idioms written
  in several command handlers (the most frequent one five times) and lines it rewrote after changing a decision.
  No passage of 250 characters occurs twice anywhere.
- Inside the build turn's reasoning the repetition does not grow toward the end: 0.1, 3.3, 0.6 and 1.0 % by
  quarter.
- This was without a temperature floor (the operator: "Remove the floor for this model until it proves it needs
  it."): the turns ran at 0.42, 0.42, 0.14, 0.07, 0.40, 0.28, 0.0, 0.0, 0.28 and 0.0. 1017 looped at these.

It is one arm of ten turns. 1017's loops came in single completions like these, so the kind of turn that failed
was exercised; the number of them was not, and neither was any phase past the structural one.

## The five questions

1. **Does the program start and accept one command?** Yes. `printf "\nlook\nquit\n" | python main.py` shows the
   title, "Press Enter to begin...", the Village Gate with Elder Mara and its exit, and "Farewell."
2. **What is broken?** Nothing that stops play. **The game is WON:** the sword and the salve from the smithy, the
   armour from the well, the goblin, the spider, the sunstone and the herb, the bone knight, both heals, then four
   blows on the King and the sunstone TWICE once his mask has split. VICTORY with 4 of 30 health left. The two
   characters describe that route up to the stone's first use; that it can be raised again is said nowhere, and
   with one use and then the sword the same line ends with the King at 5 and the player dead (corrected after the
   flight, below). Without the gear the bone knight kills the player, and with it a sunstone raised one turn too
   early costs exactly the health the fight needs.
3. **Severity:** cosmetic, nothing structural and no robustness fault found. In order of weight:
   - **The bone knight's warning cannot be acted on.** "raises its greatsword high above its head — a crushing blow
     is coming!" and the blow itself are printed in the same turn. It can be counted (every third turn), not seen.
   - **The spider guards the door, not the stone.** Elder Mara says the sunstone lies "past the spider that guards
     it"; it and the herb can be picked up with the spider alive, and a flee that succeeds (one chance in two)
     carries them out unfought.
   - **The win needs the sunstone twice and the game does not say so.** It stays in the pack after its first use,
     which is the only hint.
   - **The margin is thin.** The whole pool is 30 health and 20 of healing, and the winning line spends 46 of it.
     The spider dodges one blow in four, so the same commands can end one fight longer.
   - After a defeat the prompt takes `restart` or `quit` only. A player with a save has to restart, then `load`.
   - Wording: "You don't see a everything here."; `equip salve` with the salve on the floor answers "You don't see
     a salve here."; the signpost and the well in the room texts cannot be examined.
4. **Since when?** The build turn; nothing was repaired after it.
5. **Did the model know?** The thin margin, yes: its reasoning works the fights' arithmetic through and both
   characters tell the player the order. Nothing in the log names the others, and with the top phase at
   structural no functional check ran that could have.

## Outcome

**RUNNABLE**, as shipped, nothing courtesy-fixed. It goes to the GUARDIAN.

## What else the smoke saw

- **Monsters bar the way.** With one alive in the room every exit answers "Goblin Scout stands in your way. You
  will have to fight it or flee." The four fight differently: the goblin strikes twice every third turn, the
  spider poisons for three turns and dodges, the knight's plate takes 2 off every blow, and the King has two faces,
  the second struck for 20 and stunned by the sunstone.
- **A fight is narrated as it happens:** every command inside one answers with the blow, the monster's health and
  its reply.
- **Save and load hold nearly everything:** the room, health, gear, pack, kills, each room's contents and each
  character's dialogue stage; not a wounded monster's health (corrected after the flight, below). Checked in a new
  process (the sunstone taken before the save is in the pack and not
  on the moss) and in the same process (a salve taken and a goblin killed after the save are back where they
  were).
- **Six broken saves refused, each with its reason, no traceback:** text that is not JSON and an empty file
  ("not valid JSON"), a list ("not a game save"), a newer format number ("written by a newer version"), a save
  with no player ("player data is invalid"), a health that is not a number ("player hp is invalid"). The game
  goes on from where it stood. A save path that cannot be written: "Could not save: The game could not be saved
  (Is a directory)."
- **End of input and Ctrl-C exit cleanly, code 0, at all four prompts:** the title, the main prompt, inside a
  fight and after a defeat. On a real terminal (a pty).
- Forty lines of odd input (empty, blank, unknown verbs, a verb alone, `go up`, mixed case, padded spaces) drew
  no traceback. Partial names work (`take sword`, `talk to borin`), so do `n`, `e`, `l`, `i`, `x`, `?` and a name
  typed on its own.
- Each character has three lines, given one a visit, and they carry the plan: the blade, the armour, where the
  sunstone lies and when to raise it.
- It runs from another directory; the save lands in the directory it is run from.
- It ships no tests (none are due at this top phase). `ruff` is clean on it.
- The agent asked for six different thinking levels over the ten turns (10, 0, 100, 100, 50, 75, 50, 10, 50, 50).
  On this cache every thinking turn runs at the head's 75, so the design ran below what was asked and the small
  bookkeeping turns above it. None of the turns was a session: each started from the head alone.
- No turn checkpoint was taken, for the same reason: the put-back is a session's. This arm says nothing about them.
- Card 0 stood at 23.6 GB through a build turn that ended 55,000 tokens deep, about 530 MiB kept. No
  out-of-memory fault.
- The server's log ends with a CUDA error line ("context is destroyed") printed during shutdown, after the last
  turn. MiMo-V2.6-Flash's lean arm of the same day ends with one too.

## The expectation registered before launch

`llmvp/configs/archive/TIER_JUDGEMENTS.md`, 2026-12-18, PLACEMENT ARM (pending).

| registered | outcome |
|---|---|
| at least one turn ends in a reasoning loop, ~40 % | did not happen: none in ten turns |
| more than half the arm's time lost to loops, ~20 % | did not happen |
| the build turn finishes in one generation, ~60 %, at 40–70k tokens, in 40–70 minutes | held: one generation, 45,981 tokens, 47.9 minutes |
| the arm ends on its own before the four-hour inspection, ~70 %; inside two and a half hours, ~45 % | held, both: 84 minutes |
| two to six cycles in all, ~70 % | held: 3 |
| generation over the arm at 14–19 tok/s, ~70 % | held: 16 over the arm's tokens |
| no gate fails after the build turn, ~40 % | held: 0 failed gates |
| no turn checkpoint fails to restore, ~90 % | not tested: the arm took none |
| no out-of-memory fault, ~88 % | held |
| the artifact starts and accepts a command, ~60 %; WON in the smoke, ~35 % | held, both; WON is the branch I gave the short odds |
| against the GUARDIAN, if it is flown: wins, ~55 % | the flight is next |

## Corrected after the flight (2026-12-18, flight 21)

Two statements of mine above were wrong as first written, and the judge's record is what showed it.

- I wrote that the game is won "by the route its two characters describe". I had read `combat.py` to work out
  whether the King could be beaten before I played the winning line, and so raised the sunstone twice. The
  characters say when to raise it, not that it can be raised again. The judge, playing blind, died twice and
  needed the source for the same fact.
- I wrote "Save and load hold everything". A wounded monster's health is not in the save: the judge's bone knight
  at 17 of 24 was back at 24 after a load. I had tested kills, not wounds.

And from flight 22, the same day:

- The gap is not small. `save` is accepted inside a fight, and a load resets every living monster to full health
  and the King to his first face. That judge saved with the King at 34 of 70 and the player at 9 of 30; the load
  gave a King at 70. I had saved only between fights.
- The game opens on a bare prompt: after "Press Enter to begin..." no room is shown until the player types
  `look`. It is in my own first transcript and I did not write it down.
