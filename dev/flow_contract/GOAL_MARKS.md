# Do a goal's marks hold their weight?

The operator, 2026-12-31, on the three regression marks: "The shape makes sense, but do the marks hold their weight? If
we are rethinking the schema more coheasively I think these should be audited." Audited at `a46a99f1` (r107).

**Ruled, 2026-12-31: "agreed".** The three marks become the two records `completed` and `reopened`, and the status
follows from them. Nothing is built yet. Two questions he asked about it are answered with what is known in the last two
sections (guidance; saved missions) and are his to rule on.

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
| read | in 5 places | in 3, each time after the first mark | in 2, only to set the first mark |
| set in the runs | 126 + 169 times | 194 times | 98 times |
| changed what happened | 245 goals closed by checks alone | **never** | 68 reopenings sent to a play test |
| **verdict** | **holds weight, but is derived** | **should go** | **derived: `completed.by`** |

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

### `regression_check_failed`: goes

All three readers ask it only where the first mark is on and the goal has checks. Only functional goals have checks
(none of the 292 others in the stored missions has one), and a functional goal gets the first mark from the sweep alone,
which sets this one in the same breath. So wherever it is asked, it is true. It was added to get around
`acceptance_grounded`, which the same condition also asks; since it is always true there, that condition does nothing
either. Both go, with no change in behaviour. The 23 goals that still carry it at the end of a mission show nothing the
last reopening would not.

### `regression_autocompleted`: a true fact under a poor name

It guards against a check that flips: closed by a check, reopened by the sweep, and so on without anyone looking. It
stepped in at 68 of 194 reopenings (35 %). 49 of those goals were then closed by a play test; 19 are still open, all in
the paused Qwen run. What it does not do is find bad checks: a check was retired 17 times in those 68 rounds and 35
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
| 4 | `regression_reopened` and (`reports_archived` or `last_completed_at`) | `reopened` is set |
| 5 | `regression_reopened` | `reopened.by == "regression_check"` (changes behaviour, see below) |

**Rules a strict schema can hold:**

- `status` follows from the two: complete when `completed` is set and `reopened` is not. It can be a derived property, so
  that nothing can set it.
- `reopen` needs a completed goal; `complete` needs a `by`. An unknown `by` or empty evidence is refused.
- At the reopen limit a goal reads as open while the mission is parked on it, and a resume works it once more before the
  gate runs again. Ruled "agreed", 2026-12-31; the defects work builds it on `r108-fixes`. So the limit never closes a
  goal, and `reopen` does not look at it: the caller parks the mission after opening the goal.
- `complete` also clears `capability_absent` when `by` is a play test or a check, and `round_failures`. `reopen` moves the
  reports to the archive.
- Neither touches `gate_failures` or `retest_streak`. Both have to outlive a completion.

**What it gains beyond the three marks.** `last_completed_at` becomes `completed.at`, set every time instead of when the
archive passes. The evidence of a failed check stands on the goal: the escalation step now searches the mission's notes
for it, and notes are archived. And "complete" stops hiding three different things: a quality goal is closed with
`left_to_gate` when three dispatches fixed nothing, which today looks like a repaired one.

**What cannot be derived today**, so the two records are needed: the reports are gone after a reopening, and a check in
`acceptance_checks` keeps its command, never its last result.

**Still his to decide:** the guidance (reader 5), and how saved missions are carried over. Both have a section below.

## The goal's other marks

Fact: something true of the goal. Counter: how far a process has got. Cache: a copy of something that could be worked
out. "Stored" is how many of the 1,273 goals carry a value at the end. No rulings here.

| mark | what it is | who reads it | stored |
|---|---|---|---|
| `capability_absent` | fact, true until the feature exists; nothing that sees the evidence owned it | the functional sweep (explore and build instead of test, 4 places), the survey (leaves the goal out) | 3 |
| `retest_streak` | counter: re-tests in a row without a fix; outlives a completion on purpose | the escalation gate (suspects the harness) | 42 |
| `retest_count` | counter, never cleared | nobody decides on it; two log lines | 57 |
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
| `attempts_archived` | cache, as above | nobody | 78 |
| `superseded_by` | fact: the design pass closed it for another goal | two lists of verified behaviour, two formatters | 2 |
| `docs_remedy` | fact: the change is to a document | the goal's own statement to a model | 2 |
| `search_findings_source` | fact about another field; belongs inside it | the diagnosis prompt's label | 45 |

Of these 24, 5 are facts, 14 are a process's counters, bookmarks or markers, and 5 are caches. The counters share one
question nobody has written down: what clears them. Four answers are in use (a completion, a gate pass, a fix, never),
and r107 repaired bounds that were kept where something else cleared them.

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

The 19 goals never closed are all in the paused Qwen run, mark off, and no test had been run for them yet.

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

### The smallest design that rules it out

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

### A command, or part of loading?

Not decided here.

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