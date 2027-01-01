# Do a goal's marks hold their weight?

The operator, 2026-12-31, on the three regression marks: "The shape makes sense, but do the marks hold their weight? If
we are rethinking the schema more coheasively I think these should be audited." Audited at `a46a99f1` (r107).

**Ruled, 2026-12-31: "agreed".** The three marks become the two records `completed` and `reopened`, and the status
follows from them. Nothing is built yet. How saved missions are treated is ruled as well (below), and how a counter is
cleared. Test guidance (reader 5) is gone since 2027-01-01: "Consider deletion approved", after a replay that withheld
it (`dev/guidance_replay/`). What is said of it below is the record of why.

**Where the numbers come from.** The logs of the five runs in which the regression sweep did anything (GLM-5.3-Flash
once, muse three times, Qwen 3.8 with its open polish run), replayed goal by goal: 194 reopenings by the sweep, 169
structural goals reopened for a fix. Whether a tester was given guidance comes from the prompts of the two runs that are
still stored whole. The 30 stored missions (1,273 goals) give the marks as they stand at the end. Goals are matched in
the logs by the first 50 letters of their text; in the two runs stored whole no two goals share them. The runs are older
than r107, which changed what sets the marks nowhere.

## The three marks

| | `regression_reopened` | `regression_check_failed` | `regression_autocompleted` |
|---|---|---|---|
| meant to say | a check may close this goal again without a play test | the sweep reopened it because a check failed | a check, not a play test, closed it last |
| set | by the sweep (unless the third mark is on), and when a fix needs a structural goal's file | by the sweep, at every reopening | when a check alone closes a goal |
| cleared | by five of the ways to complete a goal; six leave it | by four of those five | by a play test that passes |
| read | in 5 places | in 3, each time after the first mark; since r108 in 2 more, alone | in 2, only to set the first mark |
| set in the runs | 126 + 169 times | 194 times | 98 times |
| changed what happened | 245 goals closed by checks alone | **never**, by the first 3 readers | 68 reopenings sent to a play test |
| **verdict** | **holds weight, but is derived** | **goes with `reopened`** | **derived: `completed.by`** |

### `regression_reopened`: the fact is needed, the mark is not

Its readers and what turns on it:

1. The phase rule (`flow_sets.py`): an edit sends the mission to the regression sweep if there is such a goal.
2. The sweep: it runs the goal's checks again and closes it if they pass. **85 times.**
3. The functional sweep: the same, before it plans a play test. **13 times.**
4. The structural sweep: it runs the file's checks again before it plans a repair. **147 passed, 17 failed,** of 169.
5. The re-test's charter: the tester is NOT given the diagnosis's guidance.

Without the fact, those 245 closings would each have been a play test or a repair.

But the mark says two things. The sweep turns it off for a goal that a check closed last time, so that a play test has
to decide. For readers 1 to 3 that is the point. For reader 5 it is a mistake: the goal was still reopened by the sweep,
and the comment there says such goals are tested without guidance, because guidance walks the tester into the very state
that keeps a stale check passing. In the stored prompts, goals the sweep had reopened got guidance in 43 of 96 play
tests when the mark was off, and in none of 116 when it was on. (The first version of this audit said 39 of 84 and 4 of
130: it had missed 13 goals closed by the functional sweep's check, which put the mark wrong afterwards.)

For a structural goal the mark is always turned on (the third mark is never set on one), so it only says "this goal was
complete before".

### `regression_check_failed`: goes, with the `reopened` record

The three readers of r107 ask it only where the first mark is on and the goal has checks. Only functional goals have checks
(none of the 292 others in the stored missions has one), and a functional goal gets the first mark from the sweep alone,
which sets this one in the same breath. So wherever they ask it, it is true. It was added to get around
`acceptance_grounded`, which the same condition also asks; since it is always true there, that condition does nothing
either: `acceptance_grounded` can leave those two conditions at once.

**Corrected the same day.** Goal admission, built beside this audit, asks the mark in two places without the first one,
and there it does change something. The model that compares a proposal with the goals reads "failed when last run" of the
goal's check instead of "not settled" (`agent/goal_admission/view.py`), and a completed goal with the mark does not count
as shown to work, so a finding reported again reopens it (`obligations.py`). `reopened.by == "regression_check"` answers
both, so the mark goes when that record is built, not before.

The 23 goals that still carry it at the end of a mission show nothing the
last reopening would not.

### `regression_autocompleted`: a true fact under a poor name

It guards against a check that flips: closed by a check, reopened by the sweep, and so on without anyone looking. It
stepped in at 68 of 194 reopenings (35 %). 49 of those goals were then closed by a play test; 19 were still open at the
end, all in the Qwen run. What it does not do is find bad checks: a check was retired 17 times in those 68 rounds and 35
times in the other 126, about the same rate. So the fact earns a place, and the place is "who completed this goal last".

It is also set where it is not true. The functional sweep runs the checks before it reads the last report. In 10 of its
13 closings the goal had just passed a play test; the check got the credit, the guard was armed, and 8 of the 10 were
later reopened with the mark off. `complete` must ask for a passed play test first.

## They collapse into one notion

How the goal was last completed, and why it was last reopened:

```python
class Completed(BaseModel):          # strict: no other field, no empty value
    by: Literal["play_test", "acceptance_checks", "file_checks", "edit_passed",
                "startup_run", "judged", "no_work_left", "file_gone",
                "superseded", "left_to_gate"]
    at: str

class Reopened(BaseModel):
    by: Literal["regression_check", "fix_needs_file", "seam_gate", "startup_run",
                "quality_gate", "consumer", "test_suite", "research_gate", "new_work"]
    evidence: str                    # the check's command and output, the finding, the directive
    trigger_goal_id: str = ""        # the work that led to it
    at: str

class GoalRecord:
    completed: Completed | None      # the last one; it stays when the goal is reopened
    reopened: Reopened | None        # complete() clears it
```

**What the readers ask becomes:**

| reader | today | then |
|---|---|---|
| 1, 2, 3 | `regression_reopened` and (`acceptance_grounded` or `regression_check_failed`) | `reopened.by == "regression_check"` and `completed.by != "acceptance_checks"` |
| goal admission (r108), 2 places | `regression_check_failed` alone | `reopened.by == "regression_check"` |
| 4 | `regression_reopened` and (`reports_archived` or `last_completed_at`) | `reopened` is set |
| 5 | `regression_reopened` | `reopened.by == "regression_check"` (changes behaviour, see below) |

**Rules a strict schema can hold:**

- `status` follows from the two: complete when `completed` is set and `reopened` is not. It can be a derived property, so
  that nothing can set it.
- `reopen` needs a completed goal; `complete` needs a `by`. An unknown `by` or empty evidence is refused.
- At the reopen limit a goal reads as open while the mission is parked on it, and a resume works it once more before the
  gate runs again. Ruled "agreed", 2026-12-31, and built (`0c01ec7b`). So the limit never closes a
  goal, and `reopen` does not look at it: the caller parks the mission after opening the goal.
- `complete` also clears `capability_absent` when `by` is a play test or a check, and `round_failures`. `reopen` moves the
  reports to the archive.
- `gate_failures` outlives a completion. So does `retest_streak`, except one by a check alone, which ends it today too
  (corrected: this said "neither touches them"). What clears each counter is the next section but one.

**What it gains beyond the three marks.** `last_completed_at` becomes `completed.at`, set every time instead of when the
archive passes. The evidence of a failed check stands on the goal: the escalation step now searches the mission's notes
for it, and notes are archived. And "complete" stops hiding three different things: a quality goal is closed with
`left_to_gate` when three dispatches fixed nothing, which today looks like a repaired one.

**What cannot be derived today**, so the two records are needed: the reports are gone after a reopening, and a check in
`acceptance_checks` keeps its command, never its last result.

**The guidance (reader 5)** is dropped (2027-01-01). Two sections below are about it.

## The goal's other marks

Fact: something true of the goal. Counter: how far a process has got. Cache: a copy of something that could be worked
out. "Stored" is how many of the 1,273 goals carry a value at the end. No rulings here.

| mark | what it is | who reads it | stored |
|---|---|---|---|
| `capability_absent` | fact, true until the feature exists; nothing that sees the evidence owned it | the functional sweep (explore and build instead of test, 4 places), the survey (leaves the goal out) | 3 |
| `retest_streak` | counter: re-tests in a row without a fix; outlives a completion on purpose | the escalation gate (suspects the harness) | 42 |
| `escalation_count` | counter, never cleared | the escalation gate (the third goes to the boss model), its brief | 13 |
| `last_escalation_attempts` | bookmark into `failed_attempts` | the escalation gate (every second attempt) | 4 |
| `diagnosis_traced` | cache: symbols earlier diagnoses read; could live on their reports | the next diagnosis's opening prompt | 7 |
| `diagnosis_unresolved` | cache: symbols they looked for and did not find | the same prompt | 1 |
| `lint_reviewed` | one-time marker of a process: lint findings had their one pass | the check policy (does it still block?) | 19 |
| `import_reviewed` | the same for imports | the check policy | 11 |
| `batch_triaged` | one-time marker: the triage burst has seen this goal | the burst's choice of goals | new |
| `creation_parked_at` | bookmark into `failed_attempts` | the creation bound (one more try after a resume) | new |
| `gate_failures` | counter: gate failures since the gate last passed | the quality harvest (gives up at the fifth) | new |
| `round_failures` | counter: failed dispatches in this round | the quality sweep (ends the round) | new |
| `shape_refutes` | counter: a shape finding raised on a goal that passed | the quality harvest (ignores it at two) | 0 |
| `acceptance_conflicts` | counter for each check: behaviour passed, the check failed | the reconcile step (retires the check) | 36 |
| `acceptance_derive_attempts` | counter: tries at deriving checks that gave none | the acceptance gate (stops asking) | 9 |
| `authored_test_attempts` | counter: tries at writing a test | the authoring gate (stops at two) | 84 |
| `acceptance_grounded` | cache: checks were derived and none retired since | the acceptance gate, the survey, and the two places above where it does nothing | 115 |
| `last_completed_at` | fact, stamped late | the structural sweep; people | 412 |
| `reports_archived` | cache: a count of the archive | the batch's "already tried", the structural sweep | 412 |
| `superseded_by` | fact: the design pass closed it for another goal | two lists of verified behaviour, two formatters | 2 |
| `docs_remedy` | fact: the change is to a document | the goal's own statement to a model | 2 |
| `search_findings_source` | fact about another field; belongs inside it | the diagnosis prompt's label | 45 |

`retest_count` (57 stored) and `attempts_archived` (78) stood here until they were deleted on 2026-12-31; he had
approved "Blocks 2 and 3 look safe as is" for the count, and then: "delete and drop" (`DEAD_FIELDS.md`).

Of these 22, 5 are facts, 13 are a process's counters, bookmarks or markers, and 4 are caches. The counters share one
question nobody had written down: what clears them. Four answers are in use (a completion, a gate pass, a fix, never),
and r107 repaired bounds that were kept where something else cleared them.

## What clears each counter

**Settled, 2026-12-31** ("I will defer to your judgement here since you are closer to the whole of the code"): each
counter declares `cleared_by`, and the operation that is the trigger does the clearing (`PLAN.md` section 2.4). The
values stand in `flows/shared/mission_fields.cue` since S3, where the linter holds the writers to them; those below are
**accepted by the coordinator** under that word (2026-12-31), the two choices and the later booking of
`escalation_count` included. "Certain" means the code does exactly this today. "A choice" means the code does something
else, does nothing, or does it in a place the design does not keep.

| counter or marker | `cleared_by` | certain, or a choice |
|---|---|---|
| `gate_failures` | `pass_quality_gate` | certain (`MissionState.pass_quality_gate`) |
| `round_failures` | `complete` | certain for quality goals, the only ones that have it (`_close_quality_goal`) |
| `retest_streak` | a fix booked; `complete` by `acceptance_checks`; the escalation it sets off | certain. "Booked" is today's rule: an edit or setup round that ran counts, landed or not; one refused before it ran does not |
| `capability_absent` | `complete` by `play_test` or `acceptance_checks` | certain, in three places that become one |
| `acceptance_conflicts`, one entry a check | `retire` of that check | certain. A choice left open: a check that passes again does not clear its entry today, so conflicts far apart add up |
| `acceptance_derive_attempts` | a criterion added to the goal; **`retire` of a check** | the first is certain; the second is a choice. Today a goal whose two tries gave nothing gets no new check when its old one is retired |
| `escalation_count` | never | certain. But the gate books it before the escalation starts and takes it back when none started; the linter would refuse that write. So it is booked once the escalation has started |
| `last_escalation_attempts` | the archive, when it takes the attempts | certain. It is a bookmark into `failed_attempts`, so it must go with them and not at `complete` |
| `creation_parked_at` | **the archive, when it takes the attempts** | a choice. Nothing clears it today. It is a bookmark into the same list, so after a completion it points at rounds that are gone; the worst it does is one round too many before the mission parks |
| `authored_test_attempts` | never | certain (ruling: only up) |
| `shape_refutes` | never | certain. Alternative: `pass_quality_gate`, as for `gate_failures`; today two refutations silence that finding for good |
| `lint_reviewed` | never | certain. A reopened file with new lint findings gets no second pass |
| `import_reviewed` | never | certain, the same for imports |
| `batch_triaged` | never | certain (ruling: set once) |

That is the 13 counters, bookmarks and markers of the table above, and `capability_absent`, the one fact that something
clears. Three things follow for the design:

- A trigger needs its `by`: two entries ask for a completion of one kind only.
- Two triggers join the four first named: `retire` of a check, and the archive. Both are one place already.
- `reopen` clears nothing. No counter names it.

Four counters of the mission itself come under the same lint rule and are never cleared: `seam_gate_tries`,
`refuted_claims`, `polish_entries`, `cycles_consumed`.

## Guidance when the sweep reopens a goal

He asked for more context (2026-12-31). The rule under question is the one of 2026-08-08: after a sweep reopening the
tester is not given the last diagnosis's steps. The reason then: the steps led the tester into the very state in which
an outdated check passes, so the check was never contradicted, never retired, and reopened the goal for ever (23
re-tests of one goal that had never broken). Today the rule holds the first time and lapses the second time, when the
mark is off.

**What happened in the two runs stored whole**: 190 reopenings, 212 play tests. The first test after a reopening is a
plain test and never carries guidance, whatever the mark says. So the marks as such do not compare guidance:

| play tests after a sweep reopening | mark off, guidance given | mark off, none given | mark on (never given) |
|---|---|---|---|
| tests (goals) | 43 (20) | 53 (35) | 116 (43) |
| passed (higher is better) | 25 (58 %) | 24 (45 %) | 34 (29 %) |
| behaviour passed, a check refused it (neither) | 12 | 15 | 49 |
| failed (lower is better) | 5 | 14 | 28 |
| no verdict (lower is better) | 1 | 0 | 5 |
| a check was retired in that round of testing | 10 | 6 | 31 |
| further tests until the goal closed: mean, median (lower is better) | 0.6, 0 | 0.85, 1 | 0.8, 0.5 |
| never closed (lower is better) | 0 | 0 | 0 |

The 19 goals never closed are all in the Qwen run, mark off; it ended before a test was run for them.

**The fair comparison** is between re-tests of goals that had guidance to give, with no code change just before:

| re-tests | guidance given (mark off) | guidance withheld (mark on) |
|---|---|---|
| tests; reopenings; goals | 24; 13; 13 | 46; 20; 20 |
| passed (higher is better) | 12 (50 %) | 19 (41 %) |
| behaviour passed, a check refused it (neither) | 10 (42 %) | 22 (48 %) |
| failed (lower is better) | 2 | 2 |
| no verdict (lower is better) | 0 | 3 |
| a check was retired | 9 (38 %) | 19 (41 %) |
| further tests until closed: mean, median (lower is better) | 0.7, 0.5 | 0.7, 1 |
| reopened by the sweep once more after closing (lower is better) | 4 of 13 | 1 of 20 |

Another 16 guided re-tests followed a code fix (12 passed, 3 failed, 1 without a verdict). There are none with the mark
on, so they have no counterpart.

**What it says.** Withholding guidance did not cost passes that can be told from chance, and it did not retire checks
any faster. The one difference, goals coming back after they closed, points towards withholding, but rests on 4 against
1. In both groups no goal came back after its check had been retired (0 of 28): what ends the loop is retiring the
check, not the guidance.

**How firm.**

- *Firm:* whether guidance was in the prompt, the verdict, the goal, and the retired check. They come from stored records by
  goal id and cycle. In the simulation the mark predicts the guidance without an exception: none of 116 with it on.
- *Less firm:* the mark itself, and that a goal had guidance to give. The mark is replayed from the logs, the guidance taken
  from the goal's last diagnosis report.
- *Weak:* the comparison. 65 of the 70 re-tests are from one model in one long run. The mark is off exactly for goals that
  had already flipped once, so the groups are not alike, and only 4 goals are in both.

## Saved missions and a change of shape

**Ruled, 2026-12-31:** "This makes the decision easy. If the artifact is of interest, archieve the mission and start the
mission brownfield. No change needed. We are not published, so this is a non-issue."

So saved missions are not carried over in any form: no command, no conversion at load, no flag. For an artifact worth
going on with, its mission is archived and a new one is started on the workspace as brownfield. The rest of this section
is the analysis behind the ruling; the five-point design in it is **not taken**.

**Ruled, 2026-12-31:** "I agree, check the save missions at load and refuse." When the two records are built, the loader
refuses a mission file of another version and names that remedy, and the invariants are checked at load. Without it the
silent case below would remain: finished goals of an old file read as open.

He asked how this affects brownfield missions generally (2026-12-31). A repository without a mission is not affected:
ingest runs inside a mission that `mission create` has just made, and `create` refuses a directory that has one. What is
affected is any mission file written before the change.

**How new code comes to read an old file:**

| way | through `load_mission`? | note |
|---|---|---|
| `start`, `mission resume` of a paused or stopped mission | yes | 22 of the 30 stored missions are active or paused |
| `mission reopen`, with or without a new directive or goal | yes | the brownfield case: new work on a workspace that has a mission |
| `mission set-top-phase`, `pause`, `message`, `status`, knobs, fleet | yes | all read the file, some save it whole |
| `tier resume` and extending an arm on its earlier workspace | partly | the runner also reads the file as plain JSON |
| an earlier artifact copied somewhere and worked on | yes | the copy carries `.agent/` |
| `history rollback` | no check at all | puts an older `mission.json` back, also after a conversion |
| reading a finished run: inspection, staging, cleaning | no | plain JSON, or its own validation (`agent/cleanup/engine.py`) |
| ingesting a repository that has no mission | does not arise | the file is written by the same code |

**What the loader does today.** Checked by running it on made-up files:

- `schema_version` is written and never read. A file that says 3, 99 or nothing loads the same way. One without the number
  loads as the current one.
- A field the code no longer has is dropped without a word, and the next save makes that permanent, under the old
  number.
- The Loro document does not help. It is used only when it matches `mission.json`, it carries the same number, and its
  contents go through the same validation.
- The number is not kept up either. It has been 7 since 2026-07-05. Since then the goal gained 27 fields, the mission 18 and
  its settings 20, all with defaults, and none was removed. All 30 stored missions say 7.

So far that was harmless, since every change added a field. This one is the first that would not be: the status would
follow from a record the old file lacks, and **398 finished goals in 25 of the 30 missions would read as open**, with no
message.

### The smallest design that rules it out (not taken)

1. **A number that means something.** `MISSION_SCHEMA` goes to 8. Every save writes the code's own number.
2. **One door.** One function reads `mission.json`. `load_mission`, the cleaner, the tier runner and the inspection use it.
   It looks at the number before it validates anything. Lower, missing or higher: it refuses, names both numbers, and says
   what to do (lower: convert; higher: use newer code). The Loro document is checked the same way.
3. **One step for each version**, from plain data to plain data: `7 -> 8`, later `8 -> 9`. They run in order, before
   anything validates. No other code knows an old shape. A step is deleted once every mission worth keeping has passed it,
   and the refusal stays.
4. **A second net.** `status` stays in the file, written from the two records, so that plain readers keep working. The
   loader refuses a file whose `status` and records disagree. That alone would stop the 398.
5. **A guard for the number.** Records refuse unknown fields, so that a removed field cannot vanish; and a test fails when a
   field is removed, renamed or changes meaning and the number stays.

The conversion writes the new file beside the old one, keeps the old one, and removes `mission.loro` with its stamp,
which are rebuilt from the new file. It needs the mission's lock. After `history rollback` the loader refuses, and the
same conversion is the remedy.

### What `completed.by` can be derived from

Of the 1,273 stored goals, 851 were never completed and need no record. 422 were:

| `by` | read from | goals |
|---|---|---|
| `edit_passed` | the last report is a successful edit or build | 219 |
| `play_test` | the last report is a play test that passed | 146 |
| `acceptance_checks` | `regression_autocompleted` | 49 |
| `startup_run` | the start-up goal, when neither of the above fits | 4 |
| `superseded` | `superseded_by` | 2 |
| `left_to_gate` | a quality goal whose last report failed | 1 |
| **`judged`, for want of better** (lower is better) | nothing fits | **1** |

- For 411 of the 422 the reports are only in the goal archive. Without `.agent/archive/` nearly all would end as `judged`.
- `file_checks` cannot be told from `edit_passed`: a structural goal closed again by its file's checks left no report. No
  reader asks for the difference.
- The 49 include the kind named above, where a play test had passed as well. The mark is kept as it stands, so behaviour
  does not change.
- `completed.at` is `last_completed_at` for 412; the other 10 take the last report's time, or the file's.
- 24 of the 422 were open again and also need `reopened`. For 23 it is `regression_check`, with the evidence from the sweep's
  note. For one nothing says why it was reopened.
- All of these missions are from the code flow sets. For drains, milestones and research goals the rule would be
  `no_work_left`, by the goal's type; no stored mission tests it.

### A command, or part of loading? (neither)

The comparison as it stood before the ruling.

| | a command a person runs | part of loading |
|---|---|---|
| who notices | the person, at the refusal | nobody, unless it is logged |
| when the derivation is wrong or falls back to `judged` | shown before anything is written | already written when seen |
| a mission resumed by a script or the tier runner | stops until someone converts it | goes on |
| reading an old finished run only to look at it | refused, or needs a reader that converts in memory | would change a record, unless it converts in memory only |
| two processes on one mission | the command takes the lock | every reader would need it |
| old shapes in the code | in the command alone | in the loader's path for as long as the step lives |
| the repository's rules | "fail loudly", "no compatibility code" | against both, though the step can be deleted |

A third form takes from both: the loader refuses, and `mission resume`, `mission reopen` and `tier resume` offer the
same conversion with a flag, so that a script says explicitly that it wants it.

## Does test guidance work, or does it go stale?

His question, 2026-12-31: "Going further, is there evidence the guidance actually works situationally or does it just go
stale too fast?"

**In short.** It does not go stale fast: of 204 guided tests with a verdict, one failed because the program had moved
under the steps. 185 (91 %) reached the behaviour. When guidance fails, it was mostly wrong on the day it was written.
Whether testers would have got there without it cannot be told: there is almost nothing to compare it with.

**The data.** All play tests of single goals in the nine runs whose prompts are stored: 607 tests, 215 with guidance, in
six runs (Qwen 3.8: 158; muse: 39, 7 and 7; GLM-5.3-Flash: 3 and 1). The other three runs had none. Everything is
matched by goal id, run and cycle. In all 215 the text in the prompt is, word for word, that of the goal's last
diagnosis.

### 1. Where it comes from and how long it stays

- **Written by one step,** the conclusion of `diagnose_issue`. 281 of 287 conclusions gave some, whether the verdict was a fix
  (236) or a re-test (45). They are about 139 goals. The triage burst (`diagnose_batch`, 7 reports) never does.
- **Replaced only by the next diagnosis** of the goal: 142 of the 281, after a median of 15 minutes and one round of edits (at
  most 210 hours and 157 rounds).
- **Never cleared otherwise.** 139 were still on their goal at the end, 127 of them on finished goals.
- **Used:** 149 once, 12 twice, 14 three times or more. 106 never: 45 were replaced first, 41
  more are on structural and quality goals, most of which no tester tries again, and 20 were simply not followed by a test
  that carries guidance.

### 2. The case it was made for

A test without guidance did not get to the behaviour, the diagnosis finds the code right and writes the way there.

| next test | tests | passed (higher is better) | behaviour passed, a check refused it | reached it, program at fault | did not reach it (lower is better) | no verdict |
|---|---|---|---|---|---|---|
| with guidance, after an unguided failure | 6 | 4 | 0 | 1 | 1 | 0 |
| with guidance, after any failure | 18 | 10 | 1 | 4 | 2 | 1 |
| guidance written but withheld (the mark was on), Qwen | 4 | 0 | 3 | 0 | 0 | 1 |

The withheld tests got there as well, 3 of 3 with a verdict. (Five more, on one GLM goal, are left out: the program
crashed at the start each time.) These numbers are too small to say that guidance made the difference.

*A diagnosis that wrote no guidance:* one single test follows one. **So the question "would it have worked without?"
cannot be answered from these runs.**

All 215, by what the test followed:

| | tests with a verdict | passed (higher is better) | behaviour passed, a check refused it | reached it, program at fault | partly reached | did not reach it (lower is better) |
|---|---|---|---|---|---|---|
| after a fix | 121 | 68 (56 %) | 7 | 34 | 3 | 9 (7 %) |
| after "the code is right, test again" | 31 | 23 (74 %) | 1 | 4 | 0 | 3 (10 %) |
| for a reported defect | 17 | 13 (76 %) | 2 | 0 | 0 | 2 (12 %) |
| after a check refused a pass | 34 | 17 (50 %) | 16 | 0 | 0 | 1 (3 %) |
| other | 1 | 0 | 0 | 0 | 0 | 1 |
| **all** | **204** | **121 (59 %)** | **26** | **38** | **3** | **16 (8 %)** |
| first guided test of each goal | 90 | 59 (66 %) | 8 | 13 | 2 | 8 (9 %) |

"Reached it, program at fault" is guidance doing its work: the tester got there and saw that the fix had not held. The
last row keeps goals with many tests from counting many times: 14 of the 23 passes after "test again" are one goal's,
caught in the loop around `capability_absent`.

### 3. Does it age?

| edits to the program since it was written | tests with a verdict | passed or only refused by a check (higher is better) | did not reach it (lower is better) |
|---|---|---|---|
| none | 37 | 29 (78 %) | 3 (8 %) |
| 1 round (after a fix: the fix itself) | 107 | 82 (77 %) | 9 (8 %) |
| 2 rounds | 29 | 10 (34 %) | 2 (7 %) |
| 3 to 5 | 14 | 11 (79 %) | 1 (7 %) |
| 6 to 74 | 17 | 15 (88 %) | 1 (6 %) |

| use of the same text | tests with a verdict | passed or only refused by a check (higher is better) | did not reach it (lower is better) |
|---|---|---|---|
| first | 166 | 113 (68 %) | 13 (8 %) |
| second | 24 | 21 (88 %) | 2 (8 %) |
| third or later | 14 | 13 (93 %) | 1 (7 %) |

Missing the behaviour does not become more frequent with edits or with use. The dip at two rounds is two goals whose
repair failed again and again, with the tester arriving every time; without them it is 9 of 13. Later uses look better
only because they mostly follow a test that had passed and was refused by a check.

*Do the steps still work as written?* Of what testers typed, 3,263 inputs stand word for word in their guidance:

| edits since | typed from the guidance | the program answered "no" (lower is better) |
|---|---|---|
| none | 786 | 18 (2.3 %) |
| 1 round | 1,766 | 59 (3.3 %) |
| 2 to 5 | 478 | 13 (2.7 %) |
| 6 or more | 233 | 9 (3.9 %) |

Most of these answers are ordinary play ("already dead", "not while in combat"), not steps that stopped existing. An
answer that is wrong without saying so is not seen here.

### 4. Harm

**The 16 tests that did not arrive**, from the evaluator's account and the next diagnosis:

| why | tests |
|---|---|
| the way was wrong when written: a fight that was to be lost is won (5), or one that was to be won is lost (2); a saved game is taken for granted that the tester never has (2) | 9 |
| the way was left open, or the tester stopped or strayed | 5 |
| the last fix had broken the program before the point | 1 |
| **stale**: 28 rounds of edits later the steps led to defeat before the point | 1 |

In at least 2 more the written way cost the tester a detour, and he arrived. A wrong way costs one test and one
diagnosis, which usually corrects it.

**The runaway of August** (the guided walk recreates the state an outdated check looks for, the goal passes, the check
stands, the goal is reopened) is not in these runs, and the run it was seen in is not stored. The pattern to look for is
a guided pass with no code change, the check left standing, and the same goal reopened. It occurs on 3 goals, once each,
and each time the check was retired in the next round. One goal does go round six times with a guided pass in each, but
another goal demands the opposite of it, and the code was changed every time: that is a quarrel between two goals.

### How firm

- *Firm:* where guidance was written, given and replaced; verdicts; edits in between (from the recorded changes to program
  files, tests and saved games left out).
- *My reading:* whether a failed test had arrived. I read the evaluator's account and the next diagnosis for all 58 failed or
  lost guided tests, alone and knowing the question. In three it was only partly so. For passes and refusals the evaluator's
  word is taken.
- *Weak:* anything beyond Qwen (158 of 215) and muse (53). Goals repeat (93 goals), and goals that need a diagnosis are the
  hard ones, so no comparison with unguided first tests is fair. For what it is worth: the diagnosis said "the test never got
  there" after 12 of 204 guided tests and after 8 of 286 unguided first ones.
- *Not answerable here:* whether guidance helps at all, for want of tests without it. An answer needs a trial: withhold it for
  every second re-test after a fix and count arrivals.

### What the evidence supports

| option | the evidence |
|---|---|
| keep it as it is | supported as far as it goes: it arrives in 91 % and hardly ages; that it is needed is not shown |
| only for its first use | not supported: later uses miss no more often (3 of 38 against 13 of 166) |
| let it age out by edits | not supported: 1 stale case, and 2 misses in 31 tests after three or more rounds |
| drop it | not supported, and not refuted: nothing shows what testers would do without it |

If anything is to be repaired, it is how guidance is written: it should not rest on a saved game, nor on losing or
winning a fight, without having checked the numbers. For the question of sweep reopenings this changes nothing: neither
giving nor withholding it shows a clear effect.