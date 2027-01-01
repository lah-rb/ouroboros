# Guidance replay: 45 stored play tests run again in four arms, read blind

2027-01-01. A diagnosis can leave a goal a `guidance`: the route a later tester should take to the behaviour. The
question put to this replay was the operator's: "is there evidence the guidance actually works situationally or does it
just go stale too fast?", with his two ways out: leave the tester to its natural path, or have the program run the route
up to a point and let the model go on from there. A second question came before the run began: what the way there
costs, since a program types a route at once and a big model is slow.

**Outcome.** Testers reach the behaviour without guidance as often as with it: 28 of 29 against 29 of 29 on the cases
drawn at random. On the cases whose stored test had not arrived, the testers without guidance arrived in 11 of 15 and
the guided ones in 5, and a wrong route kept the guided tester away in 5 of those 15 (1 without). What a re-test costs
is the charter written before the session (a median of 11,278 tokens guided, 20,025 unguided), not the walk to the
behaviour (about 850 tokens in every arm). A charter written at effort 10 costs 2,854 tokens and loses little that
this size can show; a charter reused from the goal's earlier test costs nothing and loses passes (0 against 8 in the
pairs). By the rule written before the run, guidance is not shown to be needed and the run-up form is not justified by
cost. The decision is the operator's and is not made here.

## What was measured

- **The cases** (`replay.py plan`, seed 1; the list was settled before any run). 45 stored play tests that carried
  guidance. 16 are the tests known not to have got to their behaviour (`not_arrived.json`: one reader's reading of the
  failed tests' evaluations, not blind); 9 of them are from the Qwen 3.8 27B polish run, 7 from three Muse runs. 29
  were drawn at random from the Qwen run, one test a goal: 20 first uses of a guidance, 9 later uses. Their stored
  verdicts were 23 passed, 4 refused by a check, 2 failed. Of the 166 other stored tests with guidance, 64 were of a
  goal that had a case already, 50 were not drawn, 42 were in runs taken only for their not-arrived tests, and 10 had
  no stored verdict.
- **One run.** The stored workspace is written out as it stood when the test was dispatched, the goal goes through
  production's re-test dispatch, and the flow it names is executed once, on today's code. The tester's shell and
  terminal are real.
- **The arms.** `guided`: the goal's guidance as stored. `unguided`: the guidance empty. `reused`: the guidance empty
  and the charter the same goal had at its play test before, no charter written (39 cases have one; 17 of those
  charters were themselves written with guidance). `low_effort`: the guidance empty and the charter written at effort
  10; every other call in every arm at the level its step states.
- **The model.** Qwen 3.8 27B on the rig for all 174 runs, the Muse cases included, on a measurement config that
  follows the request's effort (`qwen3.8-27b-cuda-tensor-per-request`; the harness asks the server for both levels
  before a low-effort run and refuses if they are one). Two runs at once; 20:54 to 03:38.
- **The reading.** 170 transcripts of 44 cases (one case lost a run's transcript and was left out whole), in four
  parts, no part holding two runs of a case, nothing naming an arm. Four Opus readers, one part each, each with a
  scratch directory of its own. A reader says whether the session got to the behaviour (yes, partly, no), at which
  turn, and if not, why.

What limits it:

- One model and, for the random cases, one run's goals on one program. The 15 were chosen because their stored test
  did not arrive: their shares say nothing of re-tests at large.
- One reader an item and no second reading. "Arrived" is a reader's judgment of a transcript.
- At 29 cases a fall smaller than about 15 points cannot be seen. No difference between guided and unguided below is
  outside chance; the two that are (both against the reused charter) are marked.
- The run-up form itself (a route typed by the harness) was not run. What bears on it is the cost of the walk and the
  share of stored routes a harness could type.
- Three model calls failed on the server's pool: one case's unguided run twice, on a prompt of about 250,000 tokens,
  and the low-effort run of the case that was left out.

## Arrival (higher is better)

| | guided | unguided | reused | low effort |
|---|---|---|---|---|
| the 29 drawn at random | 29 of 29 | 28 of 29 | 22 of 25 | 27 of 29 |
| the 15 whose stored test did not arrive | 5 of 15 | 11 of 15 | 5 of 13 | 8 of 15 |
| all 44 | 34 (77 %) | 39 (89 %) | 27 of 38 (71 %) | 35 (80 %) |
| first uses of a guidance | 23 of 32 | 28 of 32 | 17 of 26 | 25 of 32 |
| later uses | 11 of 12 | 11 of 12 | 10 of 12 | 10 of 12 |

Pairs over all cases, each against unguided: guided, both arrived 32, only guided 2, only unguided 7, neither 3 (sign
test p = 0.18); reused 26 / 1 / 8 / 3 (p = 0.039); low effort 33 / 2 / 6 / 3 (p = 0.29).

Why a session did not arrive, or only partly (all 44; lower is better): a wrong route, guided 5, unguided 1, reused 2,
low effort 3; stopped early 4 / 3 / 6 / 4; strayed 0 / 0 / 2 / 1; the program in the way 1 in every arm. All 5 wrong
routes of the guided arm are among the 15, where the guidance was the stored one that had already failed.

On staleness: guidance that had been used before does as well as none (11 of 12 each, a small count). All ten guided
sessions that did not arrive, or only partly, are among the 15 chosen cases, nine of them first uses: five took a wrong
route, four stopped early, one had the program in its way. The replay gives no sign that a route decays with use; it
shows routes that were wrong when they were written and a tester that follows them.

## Passed, by the flow's own verdict (higher is better)

| | guided | unguided | reused | low effort |
|---|---|---|---|---|
| the 29 drawn at random | 23 | 22 | 15 of 25 | 19 |
| the 15 whose stored test did not arrive | 4 | 8 | 2 of 13 | 6 |
| all 44 | 27 (61 %) | 30 (68 %) | 17 of 38 (45 %) | 25 (57 %) |
| a check refused a pass, all 44 (lower is better) | 4 | 2 | 4 of 38 | 4 |

Pairs against unguided: guided, both passed 25, only guided 2, only unguided 5, neither 12 (p = 0.45); reused 17 / 0 /
8 / 13 (p = 0.008); low effort 23 / 2 / 7 / 12 (p = 0.18).

## What a re-test cost (medians; lower is better)

| | guided | unguided | reused | low effort |
|---|---|---|---|---|
| the charter, tokens written | 11,278 | 20,025 | 0 | 2,854 |
| the charter, seconds | 167 | 314 | 1 | 41 |
| to the turn of arrival: turns | 15 | 21 | 9 | 17 |
| to the turn of arrival: tokens written | 868 | 848 | 831 | 691 |
| to the turn of arrival: seconds | 42 | 43 | 26 | 31 |
| the whole session that arrived, tokens | 1,884 | 1,488 | 1,746 | 1,721 |
| a session that did not arrive, tokens | 3,016 | 7,099 | 1,442 | 1,703 |
| the judging after it, tokens | 451 | 571 | 518 | 856 |

- **The walk is small.** About half of a session's tokens are spent before arrival, and a session is small beside its
  charter: by the medians the walk is about 4 to 6 % of a re-test where the charter is written at full effort, about
  13 % under the low-effort charter, and over a third where none is written (of a re-test a sixth the size). At 8
  tokens a second it is 1.8 minutes of writing; the planning before it is 23.5 minutes guided, 41.7
  unguided, 5.9 at low effort.
- **Guidance shortens the charter, not the session.** Without a route the model plans longer (the unguided charter was
  the longer one in 35 of 44 cases). The medians of turns to arrival, 15 guided and 21 unguided, are over different
  sessions: in the 32 cases where both arrived the median difference is 0 turns and the guided session was the shorter
  in 12.
- **Routes a harness could type are few.** Of the 45 stored routes 12 are a complete list of commands, 15 loop "until"
  something without a number, 18 name a place or a state and not the way. On the complete ones the guided sessions
  that arrived took a median of 4 turns (9 sessions) and the unguided ones 6 (11 sessions).

## Against what was written before the run

The expectation and the rule were written before any run (17:43 and 17:46 on 2026-12-31) and are quoted in short.

| expected | found |
|---|---|
| guidance is worth at most about ten points on the 29 | held: 3 points |
| unguided arrives in more of the not-arrived cases than guided | held: 11 against 5 |
| "only guided" and "only unguided" about equal, each under 8 | about: 2 against 7 |
| a check refusing a pass is no rarer unguided | wrong, the benign way: 2 against 4 |
| the walk is 30 to 50 % of a re-test's tokens | wrong: 4 to 6 % (the stored data already said so before the run) |
| guided arrives in about a fifth fewer turns; its charter costs somewhat more | wrong twice: no fewer turns where both arrived, and its charter costs less |
| a median walk is a few thousand tokens | wrong: about 850 |

The rule: unguided within 10 points of guided on the 29, or at 80 % and above, means guidance in any form is not shown
to be needed; 20 points below means build the run-up form; the run-up form is justified by cost alone when the walk is
a quarter of a re-test and two thirds of the routes can be typed as written. Read by it:

- **Guidance.** Not shown to be needed (97 % against 100 %), and where it was wrong it cost arrivals. The rule says
  drop it: the field, the prompt block and the sweep's special case.
- **The run-up form.** Not justified by cost: the walk is a twentieth of a re-test and 12 of 45 routes can be typed.
- **A reused charter.** Loses: it never passed where the unguided run failed and failed 8 times where that one passed.
- **A low-effort charter.** A seventh of the unguided charter's tokens; 27 against 28 arrivals on the 29 and 19
  against 22 passes, neither outside chance at this size. The lever on a re-test's cost is the effort of the charter.

## Where things are

Harness and its tests: this directory (`replay.py plan | run | show | pack | tally`; `reading.py` the pack and the
count; `costs.py`, `walk.py`, `routes.py` the cost and route readings). The run's directory, the pack, the key and the
readers' verdicts are kept outside the repository with the tally this file is written from.
