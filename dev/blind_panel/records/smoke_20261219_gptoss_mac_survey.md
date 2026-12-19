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
  failed its own first run and was dropped: the scripted input began at the first command and left out the title
  menu's choice. The one-by-one path stored a check on eight of the nine goals it passed in the same run.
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
