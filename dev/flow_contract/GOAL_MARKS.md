# Do a goal's marks hold their weight?

The operator, 2026-12-31, on the three regression marks: "The shape makes sense, but do the marks hold their weight? If
we are rethinking the schema more coheasively I think these should be audited." Audited at `a46a99f1` (r107). Nothing
here is built or ruled on.

**Where the numbers come from.** The logs of the five runs in which the regression sweep did anything (GLM-5.3-Flash
once, muse three times, Qwen 3.8 with its open polish run), replayed goal by goal: 194 reopenings by the sweep, 169
structural goals reopened for a fix. Whether a tester was given guidance comes from the prompts of the two runs that are
still stored whole. The 30 stored missions (1,273 goals) give the marks as they stand at the end. Goals are matched in the
logs by the first 50 letters of their text, so single events may be off; the runs are older than r107, which changed what
sets the marks nowhere.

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

But the mark says two things. The sweep turns it off for a goal that a check closed last time, so that a play test has to
decide. For readers 1 to 3 that is the point. For reader 5 it is a mistake: the goal was still reopened by the sweep, and
the comment there says such goals are tested without guidance, because guidance walks the tester into the very state that
keeps a stale check passing. In the stored prompts, goals the sweep had reopened got guidance in 39 of 84 test plans when
the mark was off, and in 4 of 130 when it was on.

For a structural goal the mark is always turned on (the third mark is never set on one), so it only says "this goal was
complete before".

### `regression_check_failed`: goes

All three readers ask it only where the first mark is on and the goal has checks. Only functional goals have checks (none
of the 292 others in the stored missions has one), and a functional goal gets the first mark from the sweep alone, which
sets this one in the same breath. So wherever it is asked, it is true. It was added to get around
`acceptance_grounded`, which the same condition also asks; since it is always true there, that condition does nothing
either. Both go, with no change in behaviour. The 23 goals that still carry it at the end of a mission show nothing the last
reopening would not.

### `regression_autocompleted`: a true fact under a poor name

It guards against a check that flips: closed by a check, reopened by the sweep, and so on without anyone looking. It
stepped in at 68 of 194 reopenings (35 %). 49 of those goals were then closed by a play test; 19 are still open, all in the
paused Qwen run. What it does not do is find bad checks: a check was retired 17 times in those 68 rounds and 35 times in
the other 126, about the same rate. So the fact earns a place, and the place is "who completed this goal last".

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
- `complete` also clears `capability_absent` when `by` is a play test or a check, and `round_failures`. `reopen` moves the
  reports to the archive.
- Neither touches `gate_failures` or `retest_streak`. Both have to outlive a completion.

**What it gains beyond the three marks.** `last_completed_at` becomes `completed.at`, set every time instead of when the
archive passes. The evidence of a failed check stands on the goal: the escalation step now searches the mission's notes for
it, and notes are archived. And "complete" stops hiding three different things: a quality goal is closed with
`left_to_gate` when three dispatches fixed nothing, which today looks like a repaired one.

**What cannot be derived today**, so the two records are needed: the reports are gone after a reopening, and a check in
`acceptance_checks` keeps its command, never its last result.

**To decide:**

1. Reader 5: withhold the guidance at every reopening by the sweep, as the comment intends, or keep today's behaviour, where
   the second time gets it back? *I would withhold it.*
2. Saved missions have neither record. A one-time conversion (`by` from what the goal still shows, else `judged`) or only
   new missions? The paused Qwen run is the one that matters. *I would convert that one, by a tool that is then deleted.*

## The goal's other marks

Fact: something true of the goal. Counter: how far a process has got. Cache: a copy of something that could be worked out.
"Stored" is how many of the 1,273 goals carry a value at the end. No rulings here.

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
