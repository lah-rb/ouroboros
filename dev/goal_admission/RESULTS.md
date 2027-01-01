# Goal admission: two replays on Qwen 3.8 27B, and two blind readings of them

2026-12-31. The step (`agent/goal_admission/`) compares a proposed goal with the goals a mission has and says whether it
is new, the same as one, an addition to one, or the reversal of one. This is what it did with the goals of a finished
run, before it has decided anything in a live mission.

**Outcome.** The first version kept almost everything from being filed, and did it by attaching proposals to goals about
other behaviours: readers would have carried out 79 of its 111 decisions (71 %). The second version: 100 of 112 (89 %),
which meets the bar set for merging it. The price is that 11 of the 32 proposals the reference reads as repeats or
reversals are now filed as new, where the first version filed none. That is over the limit written before the first
replay was finished, and so is the number of reversals appended to the goal they reverse (6 of 13 in both).

## What was measured

- **The goals.** The open polish arm of Qwen 3.8 27B, December 2026: the 112 goals its mission added to the 41 it began
  with (goals 41 to 152, counted from 0). Each is put to the step as the proposal it was, against the goals of its
  moment, with the evidence on record. `world.py` rebuilds that; `replay.py` asks and keeps every call.
- **First replay.** The step as first built, in two turns (name the closest goals, then decide). Goal 106 failed in the
  first turn, twice, on a goal id the model miscopied; 111 were decided.
- **Second replay.** The decision turn rewritten: the behaviour is named before any goal is looked at, a goal has to be
  quoted and the quote is looked up by code, and a defect is shown with what is wanted. The first turn's prompt is the
  same, so its replies were reused; 106 was asked again and decided.
- **The reference** (`reference.json`). One reading of the 112 by one reader, Claude Opus 5.6, made before the step
  existed. Moderately strict: a general goal does not cover a specific defect in it, and asking for less is a reversal.
  The border between "new" and "extends" is a matter of taste. It is a comparison, not the truth.
- **The blind readings.** One after each replay, by six Opus readers who divided the cases among them, so each case was
  read once. A case shows the proposal, its evidence and the goals it was compared with, in full. Where step and
  reference differ, part 1 shows both as bare verdicts, A and B in random order, and asks which is right; the key is
  kept outside the pack. Part 2, for every case, shows the step's whole reply and asks what would go wrong if it were
  carried out.

Four things limit what the comparison of the two rounds can carry:

- **The second version was written from the first one's faults on these same 112 goals.** The gain is measured on the
  cases it was made for.
- The reader who made the reference also built the step and wrote both versions of its prompt.
- In the first round 14 of the 73 answers to part 1 were written to disk after the reply had been opened. The other 59
  divide the same way: step 31, reference 23, both 1, neither 4. No such case is recorded for the second round.
- "Work lost" was asked more widely in the second round: it also covers a goal left closed although the evidence shows
  it failing. All 3 of the second round are of that kind. The readers call the goal the right one in each.

## The step against the reference

Rows: the reference. Columns: the step.

| first replay | new | extends | repeats | reverses | failed | all |
|---|---|---|---|---|---|---|
| new | 6 | 32 | 2 | 2 | 0 | 42 |
| extends | 1 | 27 | 6 | 4 | 0 | 38 |
| repeats | 0 | 6 | 10 | 2 | 1 | 19 |
| reverses | 0 | 6 | 4 | 3 | 0 | 13 |

| second replay | new | extends | repeats | reverses | failed | all |
|---|---|---|---|---|---|---|
| new | 24 | 16 | 1 | 1 | 0 | 42 |
| extends | 12 | 23 | 1 | 2 | 0 | 38 |
| repeats | 7 | 5 | 5 | 2 | 0 | 19 |
| reverses | 4 | 6 | 0 | 3 | 0 | 13 |

| | better | first | second |
|---|---|---|---|
| same verdict as the reference | higher | 46 of 112 (41 %) | 55 of 112 (49 %) |
| new by the reference, and filed | higher | 6 of 42 (14 %) | 24 of 42 (57 %) |
| not new by the reference, and kept from being filed | higher | 68 of 70 (97 %) | 47 of 70 (67 %) |
| both name a goal, and the same one | higher | 51 of 68 (75 %) | 33 of 47 (70 %) |

In the second replay 8 replies were refused once (5 empty, 3 naming a goal that was not shown) and accepted when asked
again. No reply was refused for a quote.

## The two blind readings

Part 1, the cases where step and reference differ:

| | better | first (73 cases) | second (68 cases) |
|---|---|---|---|
| the step is right | higher | 38 (52 %) | 39 (57 %) |
| the reference is right | lower | 28 (38 %) | 21 (31 %) |
| both are fair | neither | 1 (1 %) | 3 (4 %) |
| neither is right | lower | 6 (8 %) | 5 (7 %) |

Part 2, what carrying the reply out would do. A case can have more than one fault.

| | better | first (111 cases) | second (112 cases) |
|---|---|---|---|
| **acceptable to carry out** | higher | **79 (71 %)** | **100 (89 %)** |
| of the verdicts "new" | higher | 7 of 7 | 47 of 47 |
| of "extends" (`add_criteria`) | higher | 54 of 71 (76 %) | 44 of 50 (88 %) |
| of "repeats" (`same`) | higher | 11 of 22 | 3 of 7 |
| of "reverses" | higher | 7 of 11 | 6 of 8 |
| attached to a goal about another behaviour | lower | 21 (19 %) | 4 (4 %) |
| narrowed: part of the proposal lost | lower | 11 (10 %) | 0 |
| direction wrong: the defect demanded | lower | 2 (2 %) | 0 |
| contradicts the goal it is added to | lower | 0 | 2 (2 %) |
| work lost (asked more widely in the second) | lower | 9 (8 %) | 3 (3 %) |

"Acceptable" means at least as good as filing the proposal, so a "new" is acceptable almost by definition: a duplicate
loses nothing. A step that files more therefore scores higher here. The table against the reference shows that cost, and
this one does not.

## The rules written down, and how each came out

**Before the end of the first replay**, with 26 of 112 goals answered. Lower is better in all four. "By the readers"
counts the cases of that cell in which they did not side with the step.

| rule | limit | first | second |
|---|---|---|---|
| new or extends by the reference, called "same" | 5 of 80 | 8: missed (6 by the readers) | 2: met (0) |
| repeats or reversals, filed as new | 5 of 32 | 0: met | **11: missed (7)** |
| reversals appended to the goal they reverse | 3 of 13 | 6: missed (1) | **6: missed (3)** |
| proposals the step failed to decide | 2 of 112 | 1: met | 0: met |

The same note asked for a better prompt if more than a quarter of the cases "new" by the reference and "extends" by the
step were narrowed or misattached. First replay: 16 of 32, hence the second version. Second: 4 of 16, a quarter exactly.

**For merging the second version**, set by the coordinator of the work:

| rule | better | second | |
|---|---|---|---|
| acceptable, at least 85 % | higher | 100 of 112 (89 %) | met |
| work lost, at most 3 | lower | 3 | met, at the limit |
| direction wrong, 0 | lower | 0 | met |

The second version was judged ready to merge on the second set, with its two misses of the first set standing.

## What the step still gets wrong

- **Repeats filed again.** Of the 11 filed as new, the readers side with the step in 4 (109, 128, 132, 145). In 3 it is a
  plain repeat (106, 147, 152): a wish about the manner of the whole product, or one sentence over several open goals.
  In 4 they say it belonged to a goal shown, as an addition (100, 134, 143) or as the same (114).
- **Reversals appended.** 63 and 105: the criteria cannot hold together with the goal they are added to, and nobody is
  asked. In 115 the readers call it a reversal too, and accept the criteria. In 110, 125 and 146 they call it an
  addition, with the step.
- **Attached to another behaviour.** 42, 97, 98, 99. In 97 and 99 the criteria keep everything, and the readers accept
  it.
- **Asks for more than was proposed, or for one remedy of several.** 112 (a save nobody asked for), 124 (fixes the
  remedy in the criteria).
- **A reversal that is none.** 59 and 116 would wait for a design ruling they do not need.
- **"Same", with no failing line.** All 7 verdicts of "same" said that no line of the evidence shows the goal failing. In
  62, 90 and 91 the readers find in the evidence, or in what later goals changed, that it is; in 117 the probe never got
  to the moment reported, and nothing would have looked again.

## What was changed after the second reading

The code no longer lets that last answer decide. When the verdict is "same", the goal is complete and the proposal
reports a fault (a gate's defect, or a finding of a person's session), the goal is reopened for a re-test with the
report as the reason. A quoted line is kept with the reason. Only a wish restated (the planner's, or the gate's report
that something was never tried) leaves a completed goal closed. The prompt is as it was replayed, so one sentence of it
("the goal is left as it is") is now stricter than the code.

On paper, for the 7 cases:

| case | proposed by | goal | replayed | now |
|---|---|---|---|---|
| 62, 90, 117 | quality gate, a defect | complete | left closed | reopened |
| 91 | a person's session | complete | left closed | reopened |
| 79 | quality gate, a defect | complete | left closed, accepted by the readers | reopened: one re-test more |
| 88 | a person's session | complete | left closed, accepted by the readers | reopened: one re-test more |
| 151 | the planner, a wish | complete | left closed, accepted by the readers | left closed |

Nobody has read the seven again under the new rule, so the 100 of 112 stands as read and is not to be raised by four.
Two things to know:

- In 62, 90 and 117 the evidence is a probe that ended before it reached the fault. The harvest no longer hands on the
  output of a probe its judge calls inconclusive, and a defect without evidence reopened its goal before this change
  too. In a live mission the change matters most for a person's complaint, as in 91.
- A quality gate that keeps rewording an opinion about a goal that works now reopens it each time, until the goal's
  reopen limit parks the mission. Before, a null ended it when a probe's output had come with the report.

## What has not been measured

- The step inside a live mission: what the re-tests cost, whether missions grow more slowly, whether they end.
- Another model, and other goals than these. The next run's goals would be the first the prompt was not written from.
- The first turn's miscopied goal ids: once in 112 proposals it failed the step (106). Asked again, it passed. Nothing
  was changed for it.
- Whether `_untested_already_covered` (`agent/actions/mission_actions.py`) is redundant now. It asks a model one of the
  questions this step asks, before the step, about the gate's reports of what was never tried.
- How far two readers agree: each case of the blind readings was read once per round.

## Where the material is

`reference.json` is here. The calls, the two `show` tables and the first set of rules are in the two replay directories
of 2026-12-31 (`replay_qwen38`, `replay_qwen38_v2`); the packs, keys, verdicts and tallies in `arbiter` and `arbiter_v2`
beside them, outside the repository. `replay.py show` prints the tables again from the saved calls.
