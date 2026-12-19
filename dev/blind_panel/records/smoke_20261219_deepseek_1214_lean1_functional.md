# smoke_20261219 — DeepSeek-V4.1-Flash-1214, lean 1, top phase FUNCTIONAL, head at effort 100: parked by the cycle cap at 814 minutes with 34 of 41 goals — RUNNABLE and WON, with one reasoning loop

**Rubric:** TIER_RUBRIC v2.1, Stage 0 (the smoke, unblinded, by the model in the operator's chat session), run on a
copy (`~/tmp/ds41_1214_20261219/smoke/tree`), never in the staged tree. Taken at 09:03 while the arm ran, on the
operator's word ("Can you smoke the artifact as is?"); the staged tree has the same sha256 on every file, so it
stands for the artifact as staged.

The operator (2026-12-19): "Set the default to 100 and begin the top phase functional round."

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB); the GGUF on one drive, the expert pack on the
three-drive stripe.

**What ran.** Config `deepseek-v4.1-flash-1214-lean1` (NVMe-streamed, routing lean 1, 29 slots, 114,688 context,
no temperature floor, the cached head at effort 100, a stateless request's level read with its prompt). Mission
`game_challenge_tier`, `--top-phase functional`, contemplator protocol. Batch `~/ouroboros-runs/tier_20261219-001445`,
the agent at `a47aee98`, staged as `staged/arm01` (identifier scan clean).

## The time spent

| | |
|---|---|
| the arm | **814 minutes**, 30 work cycles (2.2 an hour), parked by the cycle cap; I answered its four-hour inspection with `continue` under the operator's delegation of the night, and it ran on through eighteen more |
| goals | 34 of 41: structural 8 of 8, functional 26 of 33; **every functional goal tested passed on its first test; no diagnosis and no fix ran**; 23 of the 26 carry a regression check |
| generated | 563,235 tokens in 445 generations: 590 minutes generating (15.9 tok/s), 218 reading prompts |
| the design | 62,856 tokens in 62 minutes at level 100 (the structural arm's, at 75: 19,763), then a critique (12,596) and a reconcile (31,711): about two hours before the build |
| the build | ONE turn at level 75, its head read: 55,536 tokens in 54 minutes, eight files, no gate failed |
| the sweep | 27 play-test cycles in about ten and a half hours: one goal a cycle. Over its first 346 minutes the play itself (172 turns of 200 tokens or fewer) took 47 minutes and the deliberation around it (69 turns) 264 |
| levels | stateless turns read 60 heads (10 three times, 50 thirty, 75 twenty-seven) and each was served the level it asked; **380 session turns asked 10 or 75 and ran at 100** (a session keeps its head on the code this arm ran) |
| untested at the cap | RESTART, SAVE, LOAD, save and load blocked in a fight, the world's size, the NPC hints, the full playthrough |

## One reasoning loop, and two cuts that were not loops

- **05:03, the first reasoning loop on record for this checkpoint:** the step that derives a goal's regression check
  (level 75) ran 32,768 tokens over 32 minutes on a cycle of about 11,000 bytes before the server's long-cycle guard
  cut it. The goal's play test had already passed; it kept its pass and got no check. 4 % of the arm.
- **13:28 and 13:50, "cycle period 2 x 12":** both cut while the model was writing a scripted command for a
  regression check, `printf 'new\ngo north\n…attack\nattack\nattack…'`, twelve `attack` lines to play a fight out.
  That is a legitimate repeat, and the guard reads it as a token cycle. 2,738 and 7,241 tokens. The second came in
  the last cycle, on the RESTART goal.

## The game ("THE SUNKEN KEEP": seven modules, 1,944 lines, the world in a 610-line `world.json`)

1. **It starts and accepts a command:** a title menu (New, Load, Quit), then the Gatehouse.
2. **WON on the second attempt, without the source** (README and play only; `world.json`'s top-level counts were
   read for this record: 10 rooms, 9 items, 4 monsters, 2 NPCs). The first attempt reached the boss at 12 of 30
   health and died in his second phase. The second healed to 30 outside the fight, rang the Drowned Bell (12 damage,
   he loses a turn, the bell is spent), struck five times and won at 7 of 30. Both NPCs give the whole line.
3. **Each monster shows its behaviour in play** (a crushing blow, a frenzy when hurt, a heal when low); the boss
   announces his second phase and hits harder in it. Defeat and victory screens offer Restart and Quit; a restart is
   a fresh world.
4. **Defects a played game shows:**
   - **A flee defeats every guard.** After one parting blow the player stands in the monster's room out of combat,
     takes the guarded item and walks through the guarded exit; a load of a save made there does the same with no
     blow. The boss can be reached having fought nothing. The flee goal was tested and passed: its one line says
     only that a flee breaks off combat with a parting blow, and no goal says a living monster guards anything.
   - **The Iron Keep Key opens nothing:** the "sealed door" to the throne opens without it. The lantern and the
     sigil do nothing either.
   - A wounded monster is whole again after a flee.
   - Words: "the The Drowned Bell", "lands a attack", a doubled "clear of the fight" line; the chapel's north is the
     gallery and the gallery's west is the chapel.
5. **Robustness:** end of input and Ctrl-C exit 0 with "Farewell." at the title, the main prompt, a fight and the
   end screens, and leave a conversation first; save and load are refused in a fight; thirteen broken saves give no
   traceback, most refused by name, one with seven fields missing loaded on defaults without a word.
6. **No tests shipped** (none asked at this top phase).

## Against what was registered (2026-12-19, before launch)

A turn ended in a reasoning loop (~30 %: yes, one, with two guard cuts that were not loops); less than half the arm
was lost to loops (4 %); the build finished in one generation inside the registered 40–80k tokens; no gate failed
after it (~45 %); the cycle cap parked it with functional goals untested (~65 %). It did NOT end before the
four-hour inspection (I gave ~30 %), and it ran 2.2 cycles an hour where I registered 4–9 (~70 %): I had not
priced a two-hour design phase or play-test sessions thirty thousand tokens deep. Generation ran at 15.9 tok/s
(13–18, ~65 %). A third of its thinking turns did not read a head (~70 % registered): most of its turns were
session turns, which kept theirs. Every head read was served as asked. No out-of-memory fault. The artifact starts
and was WON (~55 %).
