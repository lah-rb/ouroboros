# smoke_20261219 — muse-glimmer-30b-cuda on the rig with a pass description under each functional goal: stopped at its two-hour inspection with 27 of 28 goals — RUNNABLE and WON, and what the change did to the sweep

**Rubric:** TIER_RUBRIC v2.1, Stage 0 (the smoke, unblinded, by the model in the operator's chat session), run on a
copy (`~/tmp/muse_goalspec_20261219/smoke/tree`), never in the staged tree. Played from the README and the game's
own output; `data/world.yaml` was opened afterwards for its four counts only. No flight: this arm tests a change to
the framework, it does not place the model.

The operator (2026-12-19): "I think the focus should split between a headline expected behavior like 'Player can
FLEE from combat' then have a detailed description of what qualifies as a pass according to the arcitectural plan.
Since muse also showed this behavior, it should be much cheaper to test than deepseek."

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

**What ran.** Config `muse-glimmer-30b-cuda`, grinder protocol, default top phase, the survey off. The agent at
`feb1cc3a` on the side branch `goal-pass-criteria` (`2c2ef55d` is the change). Batch
`~/ouroboros-runs/tier_20261219-135111`, staged as `staged/arm01`. Read against the run of 2026-12-15
(`tier_20261215-113115`, the agent at `f6166f35`): one new arm against an older one, not a paired test.

## The arm

| | this arm | 2026-12-15 |
|---|---|---|
| ended | stopped by me at the two-hour inspection, 125 min, 81 cycles | on its own, 88 min |
| goals | 27 of 28: structural 7 of 7, functional 20 of 21; the later phases never began | 36 of 36 |
| functional goals derived | 20, each with a pass description (the 21st is the framework's own startup goal) | 27, one line each |
| failed their first play test | **7 of 20** | 5 of 27 |
| generated | 471,007 tokens in 1,193 turns, 117 minutes of model time; 3 degenerate cuts, all in diagnosis sessions | |

Fourteen goals passed first time at about a minute each. **Three goals took 71 of the 117 model minutes:**

- **Flee, 28 minutes, six tests.** The description, from the plan, asks for an attempt that narrates success or
  failure. The game always escaped with one fixed line, and the evaluator failed it; the one-line goal of
  2026-12-15 passed. Three of the four repairs were then thrown away by a framework fault and not by the model:
  the rewrite prompt asks for a needed import at column 0 above the function, the model did that above a method,
  and the code that lifts the import off could not parse the pair, so the splice refused the method as an
  "unexpected indent". The fourth reply wrote the method at column 0 as well and landed. Fixed on the branch
  `functional-survey` (`5abe588d`), not in the code this arm ran.
- **Win, 22 minutes, six tests.** The first failure was a real fault between two methods: using the conch wrote a
  health field the fight did not read, so the weakness item did nothing. Repaired. Then two tests in which the
  tester never used the conch or died first (one diagnosed as "no code change is required", one answered by
  sparing the player the Warden's blow on the turn he changes form), and two that passed in play and were vetoed
  by an authored regression test that stayed red after the fix for a new reason, until two contradictions demoted
  it.
- **Lose, 21 minutes, unfinished.** In both tests the tester never died, and both diagnoses rewrote the defeat and
  restart code all the same. The stop came in the middle of that.

**The other four first failures:** the title screen had no start command (a deviation from the plan, repaired);
`help` left itself out of its own list (the description lists it; repaired); the healing item was used at full
health, so nothing showed it heals (no code change, passed on the retest with health rising 96 to 100); status
showed nothing of a fight in progress (the evaluator's reading of "health values change with each turn";
repaired).

## The game ("GREYHARBOR - Ruined Coastal Monastery": six modules, 593 lines, the world in a 179-line `world.yaml`: 8 rooms, 5 items, 4 monsters, 2 NPCs)

1. **It starts and accepts a command.** A title, then `start`.
2. **WON on the first attempt, without the source:** the cutlass, the key, the conch and the armour gathered, five
   blows, then the conch in the Warden's second form.
3. **The five faults of the 2026-12-15 artifact, in this one:**

   | fault then | now |
   |---|---|
   | in a fight `use` refuses every item name the game prints | absent: the printed name works in a fight |
   | the boss's second phase changes nothing and he falls without the weakness item | absent: in his second form blows do nothing without the conch |
   | a chosen dialogue option answers only on the next `talk` | absent: `choose` answers at once |
   | a dropped weapon stays equipped | **present**: the cutlass lies on the floor and status still shows it and its attack |
   | a flee leaves the player free to walk past the monster | **present**, and wider: no monster attacks first, so every monster can be walked past and the conch taken beside its guard |

   This is a new design, so "absent" describes this artifact and is not a repair of the old one.
4. **Why the two remain.** The drop goal's description speaks of the room and the inventory, not of equipment. The
   flee goal's description says that after an escape the player "remains in the same room", as the plan does, and
   nothing in the plan says a living monster bars anything. A pass description holds the play test to the plan;
   it cannot ask for what the plan left out.
5. **Left by the stop, in the middle of the last repair:** `quit` prints "Goodbye." and then a DEFEAT banner; after
   a death the game offers `restart` and exits before it can be typed.
6. **Other faults:** a healing item used at full health is consumed for 0; a monster that "flees in terror" is
   still listed in its room; a wounded monster is whole again after a load; after one wrong riddle answer the
   bellringer only repeats "Wrong"; `help` is refused before `start` though the title offers it; no inventory
   command (status lists it); the README ends in stray fence lines.
7. **Robustness:** end of input exits 0 at the title, the main prompt, a fight and a dialogue. Ctrl-C gives a
   traceback at all four. Unknown and empty commands are refused cleanly.
8. **Its own tests:** three files shipped, three tests, all pass on the staged tree.

## Against what was registered (2026-12-19, before launch)

| registered | result |
|---|---|
| every functional goal comes back with a pass description, ~85 % | held: 20 of 20 derived |
| more functional goals fail their first play test than five, ~75 % | held: seven |
| the mission completes inside the two-hour wall, ~35 % | no: 27 of 28 at the wall, the later phases not begun |
| the mid-fight healing goal's description asks for the name the game shows, ~70 % | not as written: there is no mid-fight healing goal, and the healing goal says "the item name" where take and examine say "the name shown to the user" |
| a flee goal's description says what the monster still guards, ~40 % | no: it says the player remains in the same room |
| of the five faults, the new artifact is free of at least three, ~50 % | held: three |
| at least one goal is failed or repaired for something that worked, ~50 % | held: the status change on the attack goal, and the defeat code rewritten twice on sessions in which nobody died; two passes on the win goal were vetoed too, by an authored test and not by a description |
| starts and accepts a command, ~95 %; WON in the smoke, ~65 % | both held |

## What the test says

- **The description does what it was written for.** The play test is held to the plan's behaviour, not the
  headline's narrowest reading: flee, the title's start command and the conch were all caught, and the healing goal
  could not pass without health being seen to rise.
- **It costs time, most of it not the description's doing.** Of the 71 minutes on three goals about 25 went to the
  framework's import fault, and some of the win goal's to an authored test that contradicted two passes; the rest is repair the stricter
  test asked for, and tester sessions that did not reach the state the description names (a death, the conch in
  the second form).
- **It does not reach faults the plan has.** Guards that do not guard and a dropped weapon that stays equipped are
  absent from the plan and so from every description.
- **Fewer goals were written:** 20 where the one-line derivation wrote 27. Mid-fight healing, monster behaviours,
  dialogue that branches, the hidden passage and what a save holds have no goal of their own in this arm.
- **One arm.** The agent differs from the 2026-12-15 one in more than this change, and the design is a new one.
