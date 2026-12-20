# smoke_20261219 — gpt-oss-120b-a5 on the Mac, grinder protocol, the functional survey forced on: RUNNABLE and WON, and the survey's first run against a model

**Rubric:** TIER_RUBRIC v2.1, Stage 0 (the smoke, unblinded, by the model in the operator's chat session), run on a
copy on the rig (`~/tmp/gptoss_mac_20261219/smoke/tree`), never in the staged tree.

The operator (2026-12-19), on whether the survey should be on by default: "My suggestion for the default is a test.
The mac is free right now, so you could pull Ouroboros and LLMvp's current state over there and start a mission
with the guardian gpt-oss. If it handles it fine (say tries to move into a room can't and says so), then it should
be default on, otherwise it is evidence to your hunch. Plus, we probably need to see if it can beat the current
guardian artifact." And of the plan: "a clean grinder run and it fully approved."

**Machine:** Mac.localdomain: Apple M1 Ultra, 128 GiB unified.

**What ran.** Config `gpt-oss-120b-a5` (the GUARDIAN's model), mission `game_challenge_tier`, default top phase,
`--functional-survey on`, the agent at `67c68e09` on the side branch `functional-survey`. Batch
`tier_20261219-101910` on the Mac, staged by the runner as `staged/arm01` (identifier scan clean) and copied to the
rig for this smoke.

## The time spent

| | |
|---|---|
| the arm | **122 minutes**, 58 work cycles (28.5 an hour); stopped at its two-hour inspection by my `tier judge stop`, the anchor's own protocol, registered before launch and approved by the operator |
| goals | 29 of 37: structural 7 of 7 (one build turn, 28,433 tokens, no gate failed), functional 22 of 30 |
| cycles by flow | design 1, build 1, environment 1, **survey 1**, play test 33, diagnosis 12, fix 9 |
| play-test verdicts | 21 passed, 11 failed; 9 diagnoses and 9 fixes landed |
| degenerate generations | 0 cut. At the inspection the turn in flight (a regression-check derivation) was repeating its last 200 characters |

## The survey (cycle 4)

- Dispatched over **29 goals**; one session of 50 play turns that **played the game to its victory screen**.
- Its evaluation gave every goal an entry. **12 confirmed, and all 12 confirmations kept** by the evidence check
  (each quoted lines the named turn printed). The 12 were completed in that one cycle.
- **17 left as not exercised, each with a plain reason** ("Flee command was never used", "Title screen with New
  Game and Load Game options was never shown", "Guard did not mention the hidden key; only warned about boss
  phases"). None got a report, and the one-by-one sweep took them: by the stop it had passed nine, failed and
  repaired several, and left eight open.
- **No regression check was stored for the 12.** The batch derivation returned one check a goal and every one
  failed its own first run and was dropped. The one-by-one path stored a check on eight of the nine goals it
  passed in the same run. **Corrected 2026-12-19 after the retest (last section):** I first wrote that the scripted
  input "left out the title menu's choice". The game had no title menu at that point of the run. It saves after
  every turn, the session's `savegame.json` was still in the working directory when the checks ran, and with a
  save present the game opens on "Load saved game? (y/n):", which took each check's first line.
- **Checked against the game, 11 of the 12 hold.** Equipping changes the attack and defence `status` shows (5 to
  10, 0 to 3); the three monsters do behave by type in the code (the specter hits harder under 30 health, the
  cultist's damage is random), which the one quoted retaliation line did not show; the boss's second phase raises
  his attack by 3. **One does not hold as written:** "Quit command exits the game cleanly from any state" was
  confirmed on one quit, and at the title menu `quit` is refused ("Invalid selection. Please enter 1 or 2.").

By the operator's test the survey handled it: what the session did not do it reported as not done, and booked
none of it. Its one over-reach is a goal about every state confirmed from one.

## The game ("The Ancient Temple": seven modules, 764 lines, the world in `world.py`)

1. **It starts and accepts a command:** a title menu (1 New Game, 2 Load Game), then the Entrance Hall.
2. **WON on the first attempt, without the source:** take the sword and breastplate, take the Amulet of Light,
   walk to the Boss Lair, two attacks. With the amulet in the pack a blow does 20 against the boss's 40, so the
   second phase begins and ends on the same turn. (Corrected after flight 23: I first wrote that the amulet
   "doubles the blow"; without it the boss cannot be hurt at all, which I had not tried.)
3. **Nothing guards anything.** A monster stands in its room and never attacks first; the gear beside the Stone
   Golem and the amulet beside the cultist are taken freely and every monster can be walked past.
4. **What works:** movement, look, take, equip, status, help, healing (20, and the elixir is consumed), flee
   ("You flee to the Library.": back to the room the player came from, as its goal says), save.
5. **What does not:** dialogue does not branch (corrected after flight 23: each person has two lines in turn, not
   the one I saw in a single `talk`; the two branching-dialogue goals were still open); `save`
   works and is not in `help`; the load goal failed its test; the Mysterious Key's chamber was never tested.
6. **Robustness:** end of input at the title menu and Ctrl-C at both prompts end in a traceback; end of input at
   the game prompt exits 0. `quit` asks "Play again? (y/n)".
7. **It ships `out.txt`**, a capture of its own title screen.

**Source knowledge used:** `engine.py`'s combat function, read after the play to settle the two confirmations the
session's quotes left open (behaviour by type, the second phase). Everything else is from the README and play.

## Against what was registered

The survey was dispatched; its evaluation was read; every confirmation survived (I gave ~45 % to half of them);
its session reached the ending (~20 %); it booked one goal my smoke finds short of its wording (the hunch, ~35 %:
it happened, in the mild form above); it handled what it could not do (~55 %); the arm was still running at two
hours (~85 %) with more goals complete than the anchor's 20 of 30; the artifact starts, and was WON (~30 %).

## Corrected after the flight

Flight 23's judge played further than I did (`flight_20261219_gptoss_survey_vs_guardian.md`): the amulet is a
requirement and not a bonus, each person has two lines, a restart leaves the boss stronger, a `load` in play
changes nothing because the game saves after every turn, and a dropped sword stays equipped. The twelve `._*` files
the judge saw in the candidate's tree were written by my copy from the Mac, not by the model.

## The retest of 2026-12-19 (17:01–17:28): one repair derivation, and the cause it exposed

The operator (2026-12-19): "one repair pass and retest the survey fix either by rewinding that mission to just before
the survey turn or starting a fresh mission and ending after the survey turn."

**What ran.** A copy of this arm's workspace (`~/ouroboros-runs/rewind_survey_20261219/work` on the Mac), rolled back
with `history rollback` to the tree before the survey's first turn, `survey_dispatched` cleared through the
persistence layer, one work cycle (`start --max-cycles 1`) on gpt-oss-120b-a5 at `8a2cda3b` (the survey derives once
more for the goals whose every check was dropped, shown each check's exit code and what it printed).

**What happened.** The survey played again: 29 goals, 10 confirmed and kept, three confirmations refused by the
evidence check (a quoted line its turn had not printed). The first derivation wrote one check for each of the 10
and all 10 were dropped. The repair derivation ran, wrote 10 again, and all 10 were dropped. No check stored. 27
minutes.

**Why, and it is not what I had diagnosed.** Every dropped check is a scripted run of the kind the prompt asks
for, `printf 'go north\nquit\nn\n' | timeout 30 python3 main.py | grep -qF 'Library'`, and each is right for the
program as the session met it. Run where the checks ran, the program prints "Load saved game? (y/n):" first,
because the session's own save file is still there, and that prompt eats the check's first line. With
`savegame.json` moved aside the same check passes. The repair could not see this: the pipeline's `grep -q` leaves
nothing to show, so each failed check was shown as "exit code: 1, it printed nothing", and the model's only change
was to add `2>&1`.

**What it means for the framework.** The session starts from a cold floor (files earlier sessions wrote are flushed
at its entry) and the derived checks are probed warm, with that session's files in place, in the survey and in the
one-by-one path alike. Authored tests and the sweep's regression confirmations are already probed cold
(`flush_known_transients` first); the probe at a check's creation and the screen after each later session are not.
On a program that saves by itself and asks about the save at start, no scripted check written from a session can
pass warm. Whether every run of an acceptance check gets the cold floor is a design decision for the operator; the
repair derivation stays, and its guidance and what it is shown are to be rewritten once that is decided.

## The second retest of 2026-12-19 (18:56–19:24): every check run on the cold floor

The operator (2026-12-19): "The cold floor reasoning tracks the rest of the flow well, so that is probably a good
revision to test." A fresh copy of the same workspace, rolled back to before the survey turn as before
(`~/ouroboros-runs/rewind_survey2_20261219/work` on the Mac), one cycle, the agent at `ab64be2b`.

**What happened.** 29 goals surveyed, **17 confirmed and kept** (one confirmation refused by the evidence check).
The first derivation wrote 16 checks and all 16 were dropped; the repair derivation ran and **11 goals came out of it
carrying a check**; six reached their second attempt with none. The session's `savegame.json` was set aside for
each probe and is back in the workspace. 27 minutes.

**Why the first 16 were dropped, this time for a reason of their own.** Each was
`printf "status\nquit\n" | timeout 30 python3 main.py > out.txt && grep -qF … out.txt`. After `quit` the game asks
"Play again? (y/n):"; the script ends there, the program dies on end of input with a traceback, and `&&` stops the
check. The repair was shown that traceback and wrote each check again with the answer in it
(`printf 'status\nquit\nn\n' | …`). That is the repair doing what it was built for, which it could not do while
the checks were probed warm.

**Against what was registered at launch.** Confirms at least eight goals (~80 %): held, 17. At least one check
stored (~80 %): held, 11 goals. More than half the confirmed goals carry one after the FIRST derivation (~60 %):
missed, none did. The repair runs (~40 %): it ran. The session's save file is in the workspace afterwards (~90 %):
held.

**Found on the way.** The checks' own `out.txt` was left in the workspace: the cold floor cleared only state-like
files a check wrote. This is the file the judges of flights 23 and 24 charged in this morning's artifact ("a capture
of its own title screen"): it was a regression check's output, not the model's. The floor now clears every file
that appears while a check runs.
