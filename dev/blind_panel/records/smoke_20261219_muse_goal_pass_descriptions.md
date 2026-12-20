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

# The second leg (2026-12-19, 17:26–19:14): the same mission continued to a POLISH top phase, with pass descriptions from polish triage and the directive planner — completed, RUNNABLE and WON

The operator (2026-12-19): "Set an agent on extending the descriptions to the other consumers with appropriate
context provided, like the consumer session. We will pic up the machine split design after testing the polish
descriptions by resuming the new muse arm with a top_phase of polish."

**What ran.** The first leg's workspace as its stop left it, its ceiling raised with `mission set-top-phase polish`,
the server and the agent started by hand from the side branch's worktree (the tier batch is recorded as finished).
The agent at `09bb7097` on `goal-pass-criteria`: `22e8bfda` (polish triage and the directive planner write pass
descriptions) and the import fix (`880fe7a8`). Logs in `~/ouroboros-runs/tier_20261219-135111/leg2_polish/`.
Smoke on a copy of the final workspace (`~/tmp/muse_goalspec_20261219/smoke2`), played from the game's own output.

**Machine:** Theseus-Wilhelm: 2x NVIDIA GeForce RTX 3090 (24 GiB).

## The leg

| | |
|---|---|
| ended | **on its own at 108 minutes: "All goals complete and polish entries spent"** |
| goals | 34 of 34: the first leg's 28, one from the quality gate, three from polish, two from the design route |
| generated | 397,747 tokens in 1,374 turns, 98 minutes of model time; one degenerate cut; no rewrite dropped |
| the polish gate | 24 minutes in: a consumer session of 52 turns, eleven questions answered, a reflection, then triage (4,648 tokens, 54 seconds) |

**What triage returned: five findings, three to fix and two to design, every functional one with a pass
description, none filed on its headline alone.** Each description quotes the consumer's own session:

- *examining a monster shows a monster description*: "In the person's session `examine Spectral Novice` answered
  with the room description … The program must no longer answer so."
- *using the conch at the wrong time explains why*: "answered \"You can't use Ancient Conch Shell now.\" in the
  Scriptorium at turn 17 and again in the Warden's Grotto at turn 46. The program must no longer answer with that
  bare message."
- *inventory can be viewed apart from status*: "`status` at turn 30 showed \"Inventory: Salt-Stained Brigandine,
  Ancient Conch Shell, Iron Chapel Key, Rusted Cutlass\" with no separate inventory view."

**The two design findings** went through the directive planner (one reply, 5,982 tokens) and came back as two
goals, each with a placement and a pass description: the Iron Chapel Key unlocks the gate to the Warden's Grotto
("Without the key, attempting the same go is blocked with a locked message and the player remains in the previous
room"), and the loose stone in the Scriptorium reveals the conch.

**All five failed their first play test, as complaints should, and all five were repaired and passed:** the monster
description in two tests, the conch's explanation in four, the inventory view in four, the gate in four, the stone
in eight. Each now carries a regression check. The defeat goal the first leg left open passed on its fourth test.

## The game now (707 lines; eleven tests of its own, all passing)

1. **It starts, and is WON** by the first leg's route, the gate now opening with "You unlock the gate with the Iron
   Chapel Key."
2. **What the polish goals asked for is there in play:** `inventory`; a description for an examined monster; "The
   Tide Warden is not vulnerable to sound yet. Wait for its second form."; a locked gate without the key; a stone
   that can be examined and moved.
3. **One of the five holds less than its description says.** The conch is listed in the Scriptorium and can be
   taken before the stone is touched; examining the stone then "discovers" a second one. Earlier tests of that
   goal failed on exactly this ("Conch listed before stone examined"); the eighth passed.
4. **The first leg's leftovers are gone:** a death offers `restart` and it works; `quit` prints no banner.
5. **Still there, and still in no plan or description:** a dropped weapon stays equipped; no monster bars anything,
   and `go` walks out of a fight in progress. A flee can now fail, and a failed flee costs nothing.
6. **Robustness as before:** end of input exits 0 at every prompt kind; Ctrl-C is a traceback at all four.

## Against what was registered (2026-12-19, before launch)

| registered | result |
|---|---|
| the mission reaches the polish gate inside the two hours, ~65 % | held, at 24 minutes |
| every functional finding carries a pass description, ~75 %; none filed on its headline alone, ~70 % | both held |
| the descriptions name what the consumer typed or the program printed, ~70 % | held, with turn numbers |
| at least one polish goal fails its first play test and is repaired, ~70 % | held: all five |
| a finding is routed to design, ~40 %; each capability from it carries a description, ~70 % | both held: two findings, two goals |
| the mission completes at polish inside the two hours, ~30 % | **held** |
| the artifact still starts and is still WON, ~75 % | held |

## What the two legs say together

A description written where the goal is made holds its play test to what that writer knew: the plan at design, the
consumer's own session at polish. The polish descriptions are the sharper of the two, because a session quotes
itself. The cost showed in the first leg (three goals took 71 of 117 minutes) and not in the second. What neither
reaches is a fault nobody wrote down: no finding and no plan says a monster bars the way.
