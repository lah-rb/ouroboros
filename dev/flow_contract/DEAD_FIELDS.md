# Which fields of the mission record are dead, and what killed them

The operator, 2026-12-31: "Can you prove that retest_count and attempts_archived are dead and qualifiy whether the
death was replacement or rot? The other potential deletions should undergo the same rigor."

Audited at `3534c744` (the head of `admission-wiring`), before anything was deleted: line numbers, counts and "tests"
below are of that commit. What came of it is the next section; the rest is the evidence as it was found, with one
correction (`notes[].id`).

## What was done (2026-12-31)

His word on the deletions was "agreed, now". No compatibility code was written; a saved mission may still carry the
names, which loading ignores.

| what | done |
|---|---|
| `goals[].retest_count` | deleted, with its writers, log lines and texts: "delete and drop" |
| `goals[].attempts_archived`, `notes_archived`, `dispatch_archived` | deleted |
| `dispatch_history[]`, whole, with its cap, archive file and mission op | deleted; a line in the log instead (below) |
| `reports[].contradiction`, `reopen_pairs[].decision`, `task_definition.task_spec` | deleted; their texts stay in the summary, the note and the objective |
| `pending_warnings[].timestamp`, `failed_attempts[].timestamp`, `workspace_ledger[].cycle`, `.details`, `.timestamp` | deleted |
| `research_plan.notes` | deleted, and `prompts/scraper/plan_research.yaml` no longer asks for it |
| `director_overview`, `research_overview`, `reports[].checks_passed`, `research_plan.abstract` | deleted |
| `config.escalation_budget_usd`, `config.escalation_tokens_used`, `aspects[].last_have`, `.dry_rounds` | deleted |
| `last_edit_cycle`, `last_regression_cycle` | deleted; the two texts that told the old rule are corrected |
| `coherence_grounded`; `schema_version` of `research_plan` and `task_definition` | deleted |
| `check_findings[]`, all fields | kept: alive |
| `notes[].id` | kept: **alive, this audit was wrong about it** (section E) |
| `regression_check_failed`, `search_findings_source`, `last_completed_at` | kept until their replacements are built |
| `reports[].test_guidance` | kept, waiting for the guidance work: "note it, if it looks useful as that work is implemented keep it otherwise drop it" |
| the mission's `schema_version` | kept: a check at load will read it |
| `principles` | kept, and not yet wired to any prompt (his words below) |
| `config.effects_profile` | kept; repaired elsewhere (below) |
| `created_at`, `updated_at`, `reopen_count` | kept: shown to people |
| `added_criteria[].finding`; `proposals[].at`, `.ruling`, `.decided_by`, `.decided_at` | kept, and read since the admission prompt's rework: `finding` is shown to the admission model beside its criterion, the other four by `mission proposals --decided` |

**The dispatches in the log.** He asked: "Would this make since to display in the terminal as the cycles land? If not
then it either needs a properly scoped consumer or to be deleted." It does, and it needs no stored list. When a report
is booked, `action_attach_directive_report` writes one line: the cycle, the flow, the goal, the file, the result and
the time. The history store keeps every step with its cycle, flow and goal for looking back, and `dev/swe_taxonomy.py`
reads the reports, on the goals and in the archive. On both: "Your execution on 4 looks optimal."

**`principles`.** "I would keep principals as well. Ironically, I have been thinking about this I just did not
remember that it was implemented at the beginning. I think it will be most useful in chat configs where the active
model can attend to it at every step and report how decisions relate to the principals to the use." So the field, the
flag and the YAML key stay as they are. No prompt has it yet.

**The effects profile.** The dry run is repaired on the branch `dry-run-profile`. The operator called `git_managed` "a
candidate for deletion", on the condition that git can be turned off on `local`; that is handled there too.

**Rulings that went with their fields.** On `retest_count` ("count, only up"), `reopen_pairs[].decision` ("owner: the
contention resolution") and `dispatch_history` ("append; the archive trims it") he had answered "Blocks 2 and 3 look
safe as is." (2026-12-31). Their rows left `rulings.tsv` with them.

**What keeps new ones out.** `tests/test_stored_fields_have_readers.py`. Each stored field must be read by a flow step
for more than a log line or itself, or have its reader run on two values with two outcomes, or be listed with the
reason it is kept. Run on `3534c744`, the scan's half of it names every field deleted here except two kinds:
`retest_count`, whose number went through a variable into a step's text, and what only the two projections read. A
projection no step reads now fails `tests/test_flow_contract_states.py`; a value that ends in an observation is still
not told from one that is used.

**The answer in short.**

- `retest_count` and `attempts_archived` decide nothing. `retest_count` once did, for two and a half hours; its job is
  done by `retest_streak` now: **replacement**. It still prints a number in the log. `attempts_archived` never had a
  reader: **rot**, from the first day.
- The list of thirteen was wrong about three: `code`, `line` and `message` of a stored check finding are alive. `code`
  decides whether a goal may complete. A fourth, `member`, is alive as a field but its stored copy is not read.
- `regression_check_failed` "changed nothing" when that was written about the three old readers. Goal admission has
  since added two more, and there it does change things. It may go only together with the record that replaces it.
- `search_findings_source` and `last_completed_at` are alive as well: their rulings are merges, not deletions.
- The two unread projections are `director_overview` and `research_overview`. With them go the last readers of three
  more things: the whole of `dispatch_history`, `reports[].checks_passed` and `research_plan.abstract`.
- Two settings a person can give did nothing at this commit after `mission create`: `principles` reaches no model, and
  `effects_profile: dry_run` does not make a run dry.

## Summary

"Tests" and "docs" in the last column are places to edit; saved missions do not matter, by his ruling.

### A. The two he named

| field | verdict | kind of death | replaced by | last reader removed in | deleting touches |
|---|---|---|---|---|---|
| `goals[].retest_count` | LOGGED ONLY | replacement | `goals[].retest_streak` | `aed6d0e6`, 2026-08-06 | 3 writers, 2 log lines, 1 step text; 3 test files; `OPEN_TASKS.md` twice |
| `goals[].attempts_archived` | DEAD | rot: never had a reader | nothing | never had one | 1 writer; 1 test assertion |

### B. The thirteen of the plan

| field | verdict | kind of death | replaced by | last reader removed in | deleting touches |
|---|---|---|---|---|---|
| `dispatch_history[].cycle` | DEAD | rot: no reader was ever written | nothing (the history store has the cycle of each step) | see its section | 1 writer; 3 test files |
| `reports[].check_findings[].code` | **ALIVE**: decides whether a goal completes | | | | do not delete |
| `reports[].check_findings[].line` | **ALIVE**: shown to a model | | | | do not delete |
| `reports[].check_findings[].message` | **ALIVE**: shown to a model | | | | do not delete |
| `reports[].check_findings[].member` | field **ALIVE** (seam gate), stored copy unread | neither: the type serves two carriers | | never had one | do not delete the field |
| `reports[].contradiction` | DEAD | rot: a second copy from birth | its text is in `reports[].summary`, same commit | never had one | 1 writer; 1 test assertion |
| `reports[].test_guidance` | DEAD (kept on purpose as "the forensic copy") | rot: a second copy from birth | `goals[].test_guidance` is the live one, same commit | never had one | 1 writer; 1 comment |
| `pending_warnings[].timestamp` | DEAD | rot: never had a reader | nothing; order comes from the list | never had one | 1 line in `raise_warning` |
| `reopen_pairs[].decision` | DEAD | rot: a second copy from birth | the note written beside it | never had one | 3 writers |
| `research_plan.notes` | DEAD | rot: never had a reader | nothing | never had one | 1 writer; 1 line of a prompt; 1 test |
| `task_definition.task_spec` | DEAD | rot: a second copy from birth | `mission.objective`, same commit | never had one | 1 writer; 3 test helpers |
| `workspace_ledger[].cycle` | DEAD | rot: never had a reader | nothing | never had one | 3 writers, 1 parameter; 2 test files |
| `workspace_ledger[].details` | DEAD, and never filled either | rot: a slot nobody used | nothing | never had one | 1 parameter |

### C. The two projections

| projection | verdict | kind of death | replaced by | last reader removed in | deleting touches |
|---|---|---|---|---|---|
| `director_overview` | DEAD in flows; two test files read it | rot: born after its reader was gone | the deterministic sweeps do what the director did | none in any commit | projection, renderer, 1 CUE schema, 1 declaration for 4 flows; 3 test files |
| `research_overview` | DEAD | rot: its formatter was never put in a flow | nothing | none; the unused formatter went in `b2f79cbd`, 2026-12-12 | projection, 1 CUE schema, 1 declaration |

### D. What the rulings say goes

| field | verdict | what the ruling is | may it go now |
|---|---|---|---|
| `goals[].regression_check_failed` | **ALIVE**: goal admission decides and prompts on it | replacement, not built | no; with `reopened` |
| `goals[].search_findings_source` | **ALIVE**: heads a block in the diagnosis prompt | merge into `search_findings` | no; with the merge |
| `goals[].last_completed_at` | **ALIVE**: lets a reopened file be certified by its checks | replacement, not built | no; with `completed` |
| `acceptance_grounded` in two conditions | the claim holds: it changes nothing there | replaced by `regression_check_failed` in `755f27dd` and `91e5730c`, 2026-08-21 | yes, from those two conditions; the field stays |

### E. Found besides

| field | verdict | kind of death | last reader removed in |
|---|---|---|---|
| `config.escalation_budget_usd`, `config.escalation_tokens_used` | DEAD, never written, never read | rot: declared on 2026-03-15 and never used | never had one |
| `research_plan.aspects[].last_have`, `.dry_rounds` | DEAD, no writer left | replacement: `aspects[..]["dry"]` of the intake's own state (`agent/intake_control.py:183`) | `8f3ca0ca`, 2026-12-12 |
| `last_edit_cycle`, `last_regression_cycle` | DEAD, still written | replacement: `regression_dirty` | `5ae4197b`, 2026-07-21 |
| `architecture.coherence_grounded` | DEAD, still written twice | rot: a guard that was never asked | never had one |
| `notes_archived`, `dispatch_archived` | DEAD, still written | rot: never had a reader | never had one |
| `goals[].added_criteria[].finding` | DEAD, new on 2026-12-31 | not yet read | never had one |
| `proposals[].at`, `proposals[].ruling` | DEAD, new on 2026-12-31 | not yet read; an account kept for people | never had one |
| `proposals[].decided_by`, `.decided_at` | read by the record's own check only, new | not yet read | never had one |
| `dispatch_history[]` as a whole | read by `director_overview` and one tool, `dev/swe_taxonomy.py` | rot | goes with C |
| `goals[].reports[].checks_passed` | read by `director_overview` only | rot | goes with C |
| `research_plan.abstract` | read by `research_overview` only | rot: a copy of `objective` | goes with C |
| `notes[].id` | **ALIVE** (first called dead here) | | |
| `timestamp` of `dispatch_history[]`, `workspace_ledger[]`, `failed_attempts[]` | DEAD | rot: never had a reader | never had one |
| `schema_version` (mission, `research_plan`, `task_definition`) | DEAD at this commit | rot for the mission's; the two others never had a reader | `baa824fa`, 2026-06-10; to be read again (see E) |
| `principles`, `config.effects_profile`, `created_at`, `updated_at`, `reopen_count` | SHOWN TO PEOPLE ONLY | | alive for `mission status` and `mission reopen` |

Of the fields the candidate adds, these are alive: `mission.proposals` with `id`, `signature`, `origin`, `sentence`,
`state`, `proposal` (all of it), `absent`, `repeats`, `fault`, `verdict`, `goal_id`; `goals[].filed` with all four of
its fields; `goals[].added_criteria` with `text`, `by`, `at`, `round`; `consumer_session` with all three;
`pending_directive_round`; `goals[].retired_reports`; `reports[].terminal_failure`; and `reports[].no_turns`, which
the scan also called unread.

## How this was proved

A name search finds the readers that spell the name. Four more checks look for those that do not.

**1. Every hit of the name**, in every tracked file. For a field `F`:

    git grep -nw F                                    # every hit
    git grep -ow F | wc -l                            # the count
    git grep -nw F -- agent tools adapters mcp_servers ouroboros.py flows prompts dev ':!dev/flow_contract'

Counts by place are given with each field. Names that are ordinary words (`cycle`, `line`, `code`, `message`,
`details`, `decision`, `timestamp`, `notes`) say nothing by their count; for those the readers of the record that
holds the field were read one by one (`git grep -nE "dispatch_history|DispatchRecord"` and so on).

**2. Computed names.** `git grep -nE "getattr\([^,()]+(\([^)]*\))?, *[a-z_]+[,)]" -- agent tools ouroboros.py`,
`get_field`, `extract_field`, `format_mission_meta` and the path walkers in `agent/loader.py`. What feeds them:

- `flag` in `agent/flow_sets.py`: the names in the phase rules (`quality_verified`, `tests_verified`,
  `environment_verified`, and so on). No candidate is among them.
- `REVIEW_FLAGS` in `agent/check_policy.py`: `import_reviewed`, `lint_reviewed`.
- `format_mission_meta`: seven names occur as a `field` in the compiled flows: `config.working_directory`, `content`,
  `install_command`, `objective`, `pending_directive`, `router_findings`, `test_install_command`.
- Paths in the compiled flows: 17 below `context.mission`. None ends in a candidate.
- The escalation's undo (`agent/actions/diagnosis_session_actions.py:2960`): `escalation_count`,
  `last_escalation_attempts`, `retest_streak`.
- `_state_says_what_is_held` (`agent/persistence/models.py:1101`): `decided_by`, `decided_at`, `verdict`, `goal_id`.

**3. Whole-record routes.** `git grep -nE "model_dump|asdict\(|__dict__|model_fields|vars\(" -- '*.py'`:

- `agent/persistence/manager.py:244, 371` and `mission_doc.py:121` write the whole mission to `mission.json` and the
  journal, and read it back into the same record. That is storage, not a reader.
- `agent/persistence/archive.py:76` writes whole reports, failed attempts, notes and dispatches to `.agent/archive/`.
  Reports are read back since 2026-12-31 (`read_goal_reports`, used by goal admission and `dev/goal_admission`), which
  uses the flow, status, summary and change spec. The `failed_attempt`, note and dispatch lines are read by nothing:
  their only reader, `iter_archive`, was "the miner's entry point" of 2026-07-02, only tests ever called it, and
  `8f3ca0ca` moved it to them.
- `agent/actions/reporting_actions.py:91` dumps a report into the flow's context; `attach_directive_report` turns it
  back into the record. No formatter or template takes `directive_report`.
- `agent/actions/mission_actions.py:1671` publishes all goals as `context.goals`, which `design_and_plan` returns as
  `goals_derived`. No step or action reads either. `{context.goals}` in `prompts/goal_admission/nominate.yaml` is a
  text that step makes itself.
- No template and no `$ref` names a whole record: no `{context.mission}`, no `{context.directive_report}`, and no
  reference to a whole namespace.
- The history store keeps the names of the keys a step published, not their values, and the first 600 letters of its
  observation. It also commits `.agent/mission.json` as a file. `dev/goal_admission/world.py` reads goals back from
  there and shows them through `agent/goal_admission/view.py`, so what it reads is what that file reads.
- `ouroboros.py mission status` prints named fields (`ouroboros.py:218`). There is no `mission inspect`. The tier
  runner's inspection takes `status`, each goal's `status` and `cycles_consumed`, and its `gate_faults` a note's `id`,
  tags and content; judge staging strips `.agent/`. `adapters/swe/report.py`, `dev/swe_taxonomy.py`,
  `dev/repair_econ.py` and `dev/reverify_oracles.py` read `mission.json` by name and were read in full: of the
  candidates, only `dispatch_history[].flow` and `.target_file_path` occur.

**4. A marker in every candidate.** A mission was built with a unique text or number in each field. Every formatter
use in the compiled flows that takes mission data (66 of 141) was then run on it with its real parameters. No marker
came out of any. The control did: the text of a ledger entry came out of 4 uses and a goal's sentence out of 3. Of all
projections, only the two of section C gave markers (`checks_passed`, `dispatch_history[].flow`;
`research_plan.abstract`).

**5. Reads recorded while code runs.** A pytest plugin (at the end) notes the file and line of every read of a
candidate. Over the 57 test files that touch these records (1,227 tests, not the whole suite) it saw no reader that
the search had missed. (It cannot see tools that read `mission.json` as plain JSON; those were read by hand.) It also
shows what the scan (`python -m dev.flow_contract tables DIR`) gets wrong: it lists `code`, `line`, `message`,
`no_turns` and `terminal_failure` as never read, and all five are.

**History.** `git log --reverse -G'F' -p -U0 -- '*.py' '*.cue'`, keeping the added and removed lines that hold the
name. Commit `baa824fa` (2026-06-10, "Quality gate reached") holds ten weeks of work in one commit. What happened
between 2026-04-02 and that day cannot be recovered; what stood before and after can.

## A. The two he named

### `goals[].retest_count`: LOGGED ONLY, replacement

45 hits in 15 files: 15 in `agent/`, 1 comment in CUE, 13 in tests and a fixture, 14 in `dev/flow_contract`, 2 in
`OPEN_TASKS.md`.

**Writes:** `agent/actions/mission_actions.py:4408` (an honoured retest), `:4689` (a lost verdict), `:4720` (a check's
veto). All add one; nothing clears it.

**Reads:** the three increments themselves (`:4406`, `:4689`, `:4720`); a log line (`:4431`); a warning's log line
(`:4447`, through `retests_used`); and the step's observation (`:4439`: "guided retest #3 for ..."), which goes to the
history store as text. No code parses it. There is no comparison anywhere: `git grep -nE
"(retest_count|retests_used)[^=]*(<|>|==)" -- agent flows` finds nothing.

**Trying to break it.** No computed name reaches it (the escalation's undo lists three other counters). No formatter,
projection or prompt shows it. The one step text that holds it is a dispatch step's observation, which no model reads.
A number does stay for people: in the log, in the history, in `mission.json`. `OPEN_TASKS.md:1153` names "max
retest_count against the 5-and-51 baseline" as a thing to watch, and `:493` says a backoff could be keyed on it.

**History.**

- `93c7c9b4`, 2026-08-06 18:50, "retest verdict: diagnosis vocabulary for 'the test is the problem'": introduced, and
  it decided: `if guidance and retests_used < _RETEST_MAX`. "_RETEST_MAX=2 honored retests per goal, then the verdict
  stops being trusted".
- `aed6d0e6`, 2026-08-06 21:18, "retest uncapped": **the last decision removed**, two and a half hours later, by his
  ruling. The cap forced edits to code that every diagnosis had certified. "retest_count stays as telemetry".
- `304dcef3` (2026-08-07) and `546e46e1` (2026-10-30) added the second and third writer. Both only count.
- `3d496aca`, 2026-08-28: `retest_streak` arrives beside it, because "no bound ever fired". The field comment says it:
  "retest_count is monotonic telemetry; this is the streak the escalation gate reads".

**Kind: replacement**, 22 days after its decision was taken away. The job was to notice a goal that is tested again
and again with no result. `retest_streak` does it: at four in a row, `agent/actions/diagnosis_session_actions.py:2425`
escalates. Two differences, both intended:

- It counts retests in a row and is cleared by a fix, so it is no total. The total can be counted from the goal's
  reports and archive: those with `recommended_flow` "retest", `acceptance_vetoed` or `verdict_lost`.
- It does not count lost verdicts. Those have a bound of their own: three in a row park the mission
  (`_unjudged_play_tests`, `mission_actions.py:5146`).

**Deleting it touches** the three writers, the two log lines and the observation (all can print the streak instead);
the comments at `models.py:802, 809, 811, 833`; `tests/test_retest_verdict.py` (the sweep helper and two tests),
`tests/test_ops_ports_code_core.py:775`, `tests/test_report_takes_the_verdict.py:220`,
`tests/test_flow_contract_states.py:35` (it uses the name as its example of a counter); and the two lines of
`OPEN_TASKS.md`.

### `goals[].attempts_archived`: DEAD, rot

11 hits in 8 files: 4 in `agent/`, 3 in tests and a fixture, 4 in `dev/flow_contract`.

**Writes:** `agent/persistence/archive.py:148`, which adds the number of failed attempts it has just moved.

**Reads:** that line reads the old value to add to it. One test asserts it (`tests/test_mission_archive.py:135`). The
other two hits in `agent/` are the declaration and a docstring. There is not even a log line: the message beside the
write prints `len(attempts)`.

**Trying to break it.** The comment at `models.py:560` says "readers that mean 'was work ever attempted' must check
list OR counter (see batch_attempted)". `batch_attempted` (`mission_actions.py:2487`) checks `reports_archived` only.
Nothing takes the name from a table, the archive writes no counter into its lines, and no formatter gives the marker.

**History.** `94c699db`, 2026-07-02, "Mission-history archive primitives", brought four counters at once, to "keep
attempted-work signals readable after relocation". The next commit, `ec9ad2ac`, three minutes later, gave
`reports_archived` its reader; the other three (this one, `notes_archived`, `dispatch_archived`) never got one. In all
of git, 5 commits add or remove a line of code with the name, and none of those lines is a read, except the increment
and test assertions. A one-off script, `dev/add_foundations_goals.py`, set it to 0 (`3ab25fc8`, gone in `025fe076`).

**Kind: rot**, in the sense that it never had a reader. It was not replaced: `reports_archived` was born with it and
answers another question. What it holds can be counted from the goal's archive file (lines of kind `failed_attempt`).

**Deleting it touches** one statement in `archive.py`, the declaration, one docstring, and half of one test assertion.
`reports_archived` stays: `mission_actions.py:2488` and `:2731` decide on it.

## B. The thirteen of the plan

### `dispatch_history[].cycle`: DEAD, rot

**Write:** `agent/actions/reporting_actions.py:750`. **Reads:** none in code. Tests assert it
(`tests/test_dispatch_history.py:66, 107`). The two readers of the list take other fields: `project_director_overview`
(`agent/projections.py:422-428`) and `dev/swe_taxonomy.py:46`. The archive writes it to `dispatch.jsonl`, which
nothing reads.

**History.** Declared in `75b742af`, 2026-03-25, with a record "used for deduplication". The comparison used the flow
and the task, never the cycle, and nothing filled the cycle in until `baa824fa`. One accident: from `28236ed0`
(2026-03-28) the formatter printed `str(entry)[:60]`, so the director's prompt held "cycle=0 flow='...'", always 0.
That formatter went in `baa824fa`. No code ever asked for the cycle.

**Deleting it touches** the writer and the constructors in three test files (`test_dispatch_history`,
`test_mission_archive`, `test_mission_doc`). If the projections go, the whole list should be decided at once (section
E).

### `reports[].check_findings[]`: `code`, `line`, `message` are ALIVE; `member` only outside the report

The scan loses the record where the policy walks a list of findings, so it saw no reads.

**`code`, a decision.** `CheckPolicy.rule_for` (`agent/check_policy.py:100`) looks the code up in the table; the
verdict on a *stored* report is asked at `reporting_actions.py:565`, `mission_actions.py:2633, 2778, 2789` and
`contract_swarm_actions.py:2021`. Tried: a goal whose one lint pass is spent, saved to JSON and loaded again, then the
structural sweep. With `F401` stored, the goal completes. With `F821`, it stays open and a fix is dispatched. Only the
stored code differs. The fix directive also names the codes (`mission_actions.py:2969, 2974`).

**`line` and `message`, shown to a model.** `finding_text` (`check_policy.py:375-376`), by way of `notes_text`, builds
the note a goal proceeds with, from the stored report (`mission_actions.py:2789` to `:2801`). In the same trial the
note read "lint: a.py:771: F401 MARK-MESSAGE", and `_filter_notes_for_file` puts such a note into the file's next
prompt. This path is narrow: usually the goal completes as the report arrives (`reporting_actions.py:565`) or the
finding is fresh. It is taken when a stored report is weighed again, for example after the round that followed it
crashed. The other uses of `finding_text` work on fresh rows and need the same two fields.

**`member`.** Written by the typecheck (`contract_swarm_actions.py:1430`). Read by the seam gate
(`mission_actions.py:3266, 3306, 3309, 3432`), where it decides whether a mismatch blocks, but from the check it has
just run, not from a report. A report stores it as well (`batch_structural_actions.py:1655`) and nobody reads it
there. It came with `5ce9d33d` (2026-12-14) for the seam gate. Deleting the field would break the gate; keeping it out
of reports would need a second type to save one short string.

All four came for a purpose they still serve (`70110211`, 2026-12-12: "what the gate decides on"). No death.

### `reports[].contradiction`: DEAD, rot

77 hits of the word, nearly all plain English. **Write:** `reporting_actions.py:424`. **Reads:** none in code;
`tests/test_conclusion_refuted.py:668` asserts it. The local variable of the same name is read, and that is the live
path: `:390-394` append the text to `summary`, which the fix directive and the next diagnosis carry.

**History:** `4996d9a6`, 2026-11-16. The comment then and now: "this is the record, also appended to `summary` so the
fixer and the next seed read it". Both were born in that commit, so the field was a second copy from the start.

**Kind: rot** (never read). Nothing is lost: the summary holds the text word for word, and the summary is archived
too. **Deleting it touches** the keyword at `:424`, the declaration and one assertion. The context key
`diagnosis_contradiction` stays.

### `reports[].test_guidance`: DEAD, rot, and kept on purpose

93 hits, nearly all of the goal's field or of the context key. **Write:** `reporting_actions.py:416`. **Reads:** none.
Readers of guidance take `goal.test_guidance` (`mission_actions.py:4405, 5555`). The comment at `:320` says what the
copy is for: "Kept on the report (append-only) as the forensic copy; the live copy the sweep dispatches from is
goal.test_guidance."

**History:** `93c7c9b4`, 2026-08-06, brought both. The report's was never read.

**Kind: rot** in the sense of no reader ever; by intent, a record for people. The goal's field does not cover that:
each diagnosis overwrites it, so the report in the archive is the only field that says what guidance each round gave.
What to do with test guidance is still open (`GOAL_MARKS.md`); this field should wait for that. **Deleting it
touches** the writer, the declaration and the comment.

### `pending_warnings[].timestamp`: DEAD, rot

**Writes:** the default, and `agent/persistence/models.py:1992`, which stamps a warning that came back. **Reads:**
none. `next_pending_warning` says "Oldest pending warning — FIFO", but takes the first in the list; the sweep that
dispatches it (`mission_actions.py:7129-7180`) uses id, kind, subject, evidence, fix, source and attempts.
**History:** `0fdde040`, 2026-08-06, with the record; never read. **Deleting it touches** that one line and the
declaration.

### `reopen_pairs[].decision`: DEAD, rot

**Writes:** `agent/actions/contention_actions.py:149, 292, 308`. **Reads:** none. `contention_brief`
(`agent/reopen_pairs.py`) shows a pair to the design pass without it, and is only called for a pair not yet decided.
**History:** `cb87dea4`, 2026-12-22. The same commit writes the same text into a note (`:168` and `:320`), which is
what the operator and the models see. **Kind: rot**, a second copy from birth. The note covers it, but notes past the
hundredth move to the archive, while the pair stays. **Deleting it touches** the three writers. `governing` stays: it
is read at `:337`, for the step's result.

### `research_plan.notes`: DEAD, rot

**Write:** `agent/actions/research_plan_actions.py:83`, from the model's reply. **Reads:** none;
`tests/test_mission_doc.py:114` only stores one. The readers of the plan take `aspects`. **History:** declared in
`5e6d4727` and written since `b9950e04`, both 2026-06-10; never read. **Deleting it touches** the writer, the
docstring at `:33`, that test, and `prompts/scraper/plan_research.yaml:49`, which asks the model for "one line on the
decomposition rationale" that nobody reads.

### `task_definition.task_spec`: DEAD, rot

87 hits, nearly all of a context key with the same name: the ops prompts read `{context.task_spec}`, which
`format_mission_meta` fills from **`mission.objective`** (`flows/ops/ops_task.cue:141` and seven more). **Write:**
`agent/actions/operations_actions.py:236`, a copy of the objective. **Reads:** none; the marker in the field came out
of no formatter. **History:** `8395b09f`, 2026-06-14. The prompts read the objective from that first commit on.
**Kind: rot**, a second copy from birth, wholly covered. **Deleting it touches** the writer and three test helpers.
The context key stays.

### `workspace_ledger[].cycle` and `.details`: DEAD, rot

**Writes of `cycle`:** `operations_actions.py:49, 56`, `reporting_actions.py:895`. **Writes of `details`:** none with
a value: `add_ledger_entry` takes the parameter (`models.py:1882, 1912`) and no caller has ever given it. **Reads:**
none. `format_workspace_ledger` (`agent/formatters.py:226`), the only way the ledger reaches a model, takes kind,
description and status; the check for duplicates takes the same three. `tests/test_workspace_ledger.py:128, 130`
asserts the cycle. **History:** `583bb598`, 2026-06-18, "one record per cycle". The ops flows stamped 0 on every entry
until `420f2cec` (2026-12-12: "the ops workspace ledger ... stamped cycle 0"), and nobody had missed it in six months.
**Deleting them touches** the three calls and the two parameters; for `cycle` also the calls in
`tests/test_ops_ports_code_core.py` and the test that checks the stamp.

## C. The two projections

### `director_overview`

Built at every start of the four controllers (`flows/shared/mission_control_body.cue:57`). The compiled flows name it
only in the four declarations. No `$ref`, no template and no action takes it. `render_director_overview`
(`agent/renderers.py:177`) is registered and used by no flow; only `tests/test_dispatch_history.py:145` calls it, and
`tests/test_dispatch_history.py`, `tests/test_memory_hardening.py` and `tests/test_flow_contract_states.py` use the
projection.

**History.** The projection and its renderer arrived in `baa824fa`, 2026-06-10, to feed the director's `reason` step
("Replaces the 8-formatter pre_compute chain in mission_control's reason step"). The same commit's controller says
"LLM reasoning loop removed (reason, decide_flow, select_goal, assemble_directive)". So in every commit there is, its
consumer was already gone. Whether it ran in between cannot be recovered.

**Kind: rot.** The *step* was replaced, by the deterministic sweeps. The projection was left behind and was then
copied into three more controllers (`a863e68a`, `5ae4197b`, both July). `flows/shared/state.cue:127` still names the
consumer that does not exist.

One side effect: it is declared `required: true`, so a controller started without a mission fails there with a
ProjectionError. `fix_target_menu` is the other projection of these flows; whoever deletes this one should see that a
missing mission is still refused.

**Deleting it touches** `agent/projections.py:346-452`, the renderer and its registration, `state.cue:92-136`, the
declaration, a docstring at `reporting_actions.py:549`, the comment on `DispatchRecord`, and the three test files.

### `research_overview`

Built at every start of `research_control_v3` (`flows/scraper_v3/research_control_v3.cue:34`); named nowhere else in
the compiled flows; no test uses it. It is not free: it reads the whole paper databank from disk each time
(`agent/projections.py:1889`) and counts through it for every aspect.

**History.** `b9950e04`, 2026-06-10, with a formatter `format_research_overview` "as a prompt block". No version of
any flow ever used that formatter; `b2f79cbd` (2026-12-12) deleted it as unused and left the projection. Scraper v2
and v3 copied the declaration. **Kind: rot.** **Deleting it touches** the projection (`:1875` to the end of the
function), `state.cue:167-186` and the declaration.

## D. What the rulings say goes

### `goals[].regression_check_failed`: ALIVE

43 hits: 12 in `agent/`, 15 in tests and a fixture, 16 in `dev/flow_contract`.

**Writes:** true at `mission_actions.py:6641` (the sweep reopens on a failed check); false at `:4897, :4921, :6676`
and `contention_actions.py:221`.

**The three old readers** (`mission_actions.py:5206, 6384`, `flow_sets.py:400`) each ask `regression_reopened` and for
checks first. The audit's claim about them holds at this commit:

- `regression_reopened` is set in two places. `mission_actions.py:107` sets it on structural goals only. `:6635` sets
  this mark in the same breath.
- Checks get onto a goal by four ways (a play test's or a survey's, an authored test, a repository's failing test, a
  retirement that keeps some), and all are for functional goals; authoring refuses every other type
  (`diagnosis_session_actions.py`, "not functional").
- Every place that clears this mark clears the other as well.

So there it is always true, and changes nothing.

**Two readers came after.** Goal admission (`3ca41e73` and `82391a9c`, 2026-12-31) asks it **without** the first mark:

- `agent/goal_admission/view.py:79`: the model that compares a proposal with the goals reads, of an open goal's check,
  "failed when last run" with the mark and "the goal is open, so its result is not settled" without it. **Shown to a
  model.**
- `agent/goal_admission/obligations.py:134`: a completed goal with the mark does not count as shown to be working, so
  a finding reported again reopens it instead of leaving it. **A decision.** It is rarely reached: a goal with checks
  is nearly always completed on a path that clears the mark. It is a guard. **Gone since the admission prompt's
  rework:** a finding reported again reopens a goal on the evidence line the model quotes, not on the goal's results,
  so the first reader is the only one left in goal admission.

The mark also says something the first does not: on the second reopening in a row `regression_reopened` is turned off
by the flip-flop guard while this one is on (68 of 194 reopenings in the audit's runs).

**Kind:** a replacement that is ruled and not built. `reopened.by == "regression_check"` covers both new readers: it
is set by the same sweep, and `complete()` clears it. Until then, "it changed nothing" is no longer true, and
`FIELD_RULINGS.md` ("Three readers") and `GOAL_MARKS.md` ("goes, with no change in behaviour") need the two added.
**Deleting it touches** five writers, five readers and tests in five files.

### `goals[].search_findings_source`: ALIVE

23 hits. **Writes:** `diagnosis_session_actions.py:2979`, `mission_actions.py:6840`. **Read:**
`diagnosis_session_actions.py:626`, which heads the findings in the diagnosis prompt "## Earlier escalation
(stuck-goal escalation)" with "It is that agent's conclusion, not an observation", or, without a source, "## Earlier
findings". Shown to a model.

**History:** `2d335829`, 2026-10-23: a wrong conclusion had reached the next diagnosis as "External findings (web
search)". The ruling moves the source into each entry of `search_findings`. That is a merge, and the label must
survive it. **Touches** two writers, one reader and tests in five files.

### `goals[].last_completed_at`: ALIVE

27 hits. **Writes:** `archive.py:158`, `models.py:858` (`reopen`), `milestones.py:154`. **Read, a decision:**
`mission_actions.py:2732`: a reopened structural goal with no report on it is certified again by its checks alone if
`reports_archived` or this stamp says it was complete once. Without either it goes to a repair by a model. `reopen`
also asks whether it is empty (`:857`). Between a reopen and the next archive sweep the reports wait in
`retired_reports`, so for a goal never archived before the stamp alone answers.

**History:** `355d0a4d`, 2026-07-23, as a "Forensics field"; the reader came the same day (`8529897e`). **Kind:** a
replacement that is ruled and not built. `completed.at`, or just `reopened` being set, covers the reader and more: a
goal completed without any report (7 of 289 in the stored missions) has neither proof today, and would then be checked
first too. That is a small change in behaviour, for the better. **Touches** three writers, two readers, two test
files.

### `acceptance_grounded` in two conditions: the claim holds

The conditions are `flow_sets.py:399` and `mission_actions.py:6378`: `acceptance_grounded or regression_check_failed`,
after `regression_reopened` and beside a check. By the argument above the second half is always true there, so the
first cannot change the result. It was the whole condition from `b0a11b3b` (2026-07-20); `755f27dd` and `91e5730c`
(2026-08-21) added the second half because a goal with a good check and a cleared mark could never close again.
**Replacement**, and complete.

Only a state nobody can make tells them apart: a functional goal with the first mark and without the second.
`tests/test_regression_sweep.py` builds it by hand (`test_ungrounded_check_that_never_failed_still_cannot_reclose`),
so that test goes with the condition. Everywhere else the field is alive: `pipeline_actions.py:2194` (derive a check
or not) and `survey_actions.py:257-258`, written at `pipeline_actions.py:2356, 2788` and `obligations.py:79`.

## E. Found besides

The search went over all fields of all records in `agent/persistence/models.py` that a mission holds: those the scan
gives no reader (9) or does not list at all (47), and those whose name is read in four places or fewer.

**`config.escalation_budget_usd`, `config.escalation_tokens_used`.** One hit each: the declaration
(`models.py:112-113`), since the second commit of the project (`13f94e1f`, 2026-03-15). Never written, never read.
Rot. The cloud calls have caps of their own (`agent/actions/cloud_escalation.py`).

**`research_plan.aspects[].last_have`, `.dry_rounds`.** Declared (`models.py:1626-1627`), no writer, no reader. They
decided when to stop searching an aspect (`486fcd0c`, 2026-08-11). The intake lanes of 2026-10-10 (`e61350df`) keep
their own count of dry rounds, and `8f3ca0ca` (2026-12-12) removed the old sweep with their last use. Replacement,
complete.

**`last_edit_cycle`, `last_regression_cycle`.** Written at `reporting_actions.py:776` and `mission_actions.py:6349`.
They were compared to decide whether the regression sweep is due (`b3d5894a`, 2026-07-19). The count of cycles starts
again with each process, so a resume put the sweep to sleep; `5ae4197b` (2026-07-21) reads `regression_dirty` instead.
Replacement, complete. Two texts still describe the old rule as the present one: `agent/flow_sets.py:50` and
`flows/shared/mission_control_body.cue:847`. Tests in three files set or assert them.

**`architecture.coherence_grounded`.** Written at `mission_actions.py:960, 977`. The comment calls it a "One-shot
guard: criteria grounded once ... so re-critique iterations don't re-ground from scratch". No code ever asked it
(declared in `5aa966e0`, written since `ec9ad2ac`, both 2026-07-02). Each critique grounds again and merges the
results. Rot. `coherence_attempts` beside it is alive. Two test assertions.

**`notes_archived`, `dispatch_archived`.** Written at `archive.py:171, 184`; `mission_doc.py:43` lists them as
counters for the journal, which is storage. Same commit and same fate as `attempts_archived`. Rot. Tests in two files.
The third counter in that list, `cycles_consumed`, is alive.

**`goals[].added_criteria[].finding`.** Written at `obligations.py:152`; `requirements()` shows text, who, round and
time, and not this. The other half of the pair, `filed.finding`, is shown to the admission model as "The finding it
came from" (`view.py:101`). Perhaps an omission rather than a dead field: to be decided, not deleted unseen.

**`proposals[]`.** `at` is never read (the proposal inside has its own, which is); `ruling` is written at
`ledger.py:123` and `:143` and read by tests only. `mission proposals --why` promises "Your reason, kept with the
decision", and it is kept there. `decided_by` and `decided_at` are read by the record's own check, which refuses an
entry that contradicts itself; no step or command reads them. All are hours old at this commit (`16848bf5`,
2026-12-31): an account for people, which no command shows yet. Of `verdict`, stored whole, only `["why"]` is read
(`contention_actions.py:379`).

**`dispatch_history[]` as a whole, `reports[].checks_passed`, `research_plan.abstract`.** Their only reader in
`agent/` is one of the two projections of section C, so they die with it. `dev/swe_taxonomy.py:46` reads two fields of
`dispatch_history` from preserved benchmark missions, to list the scaffold files a run wrote. Before `baa824fa` the
list was read for good reasons: a warning on repeated dispatches, the director's prompt, and unblocking the quality
gate. With it would go `DispatchRecord`, `DispatchAppendOp` (which only tests use), the cap of 50, `dispatch.jsonl`
and `dispatch_archived`.

**`notes[].id`: alive, a mistake of this audit.** The first version called it dead. `gate_faults`
(`agent/tier/runner.py:553`, `551aeb0a`, 2026-12-30) reads `mission.json` as plain JSON and takes `n.get("id")` to
tell one park of a mission from the next; without it a second park of an arm looks like the first and goes unreported.
The search had looked for `.id` on a note and for named keys in the tools it had listed, and the tier runner was on
that list for its inspection only. None of the tests of that path failed when the field was gone. It was put back, the
guard has a witness for it, and all quoted keys of the deleted fields were then searched over the whole tree (`git
grep -nE "[\[(][\"'](F1|F2|...)[\"']" -- '*.py' '*.sh' '*.js' '*.html'`): no other reader.

**Three timestamps** (`dispatch_history[]`, `workspace_ledger[]`, `failed_attempts[]`). No reader in any commit. They
are the ordinary stamps of a log, and the only thing that dates an entry for a person. The other timestamps are read:
notes (sorting, the status command), reports (what became of a proposal; the archive's replay) and reopen events (the
design pass's brief).

**`schema_version`.** Three declarations, no reader. The mission's was read by `agent/persistence/migrations.py`,
which `baa824fa` removed without a successor; rot since then. The other two never had a reader. He has ruled on
2026-12-31 that a file of another version is refused at load, so the mission's is about to be read again: **keep it.**
The two inner ones have no such prospect.

**Shown to people only.** `created_at` and `updated_at` (`ouroboros.py:227-228`) and `reopen_count` (`:447, :455`) do
what they should, though the comment on `reopen_count` promises a stamp on later goals that does not exist. Two others
promise more than they do:

- `principles` ("Guiding principles", `--principles`, a list in the mission YAML) is printed by `mission create` and
  `mission status` (`ouroboros.py:162, 225`). No prompt has ever contained it, in any commit since `13f94e1f`.
- `config.effects_profile` offers `local`, `git_managed` and `dry_run`; the comment (`models.py:28`) says it is "Where
  a mission's effects land: ... or nowhere (dry run)". The stored field is printed (`:160, :229`) and nothing else, in
  every commit since `13f94e1f`. At creation the setting keeps the YAML's shell commands from running. A mission made
  with `dry_run` and then started writes its files like any other. He should know of it before anyone relies on it.

## To run the recorded reads again

Save as `readlog.py` in an empty directory outside the repository. Leave out the `test_flow_contract_*` files: they
put their own hook in the same place and take it away again.

```python
import collections, json, os, sys
import agent.persistence.models as M

WATCH = {
    "GoalRecord": "retest_count attempts_archived regression_check_failed last_completed_at",
    "CheckFinding": "code line message member",
    "DirectiveReport": "contradiction test_guidance checks_passed no_turns terminal_failure",
    # ... one line for each record
}
SEEN = collections.Counter()


def watch(cls, names):
    plain = cls.__getattribute__

    def read(self, name):
        if name in names:
            f = sys._getframe(1)
            while f and ("pydantic" in f.f_code.co_filename or f.f_code.co_filename == __file__):
                f = f.f_back
            SEEN[cls.__name__, name, os.path.relpath(f.f_code.co_filename), f.f_lineno] += 1
        return plain(self, name)

    cls.__getattribute__ = read


for record, names in WATCH.items():
    watch(getattr(M, record), frozenset(names.split()))


def pytest_sessionfinish(session):
    with open(os.environ["READLOG"], "w") as out:
        json.dump([[*k, n] for k, n in sorted(SEEN.items())], out, indent=0)
```

    READLOG=OUT.json PYTHONPATH=.:DIR python -m pytest -q -p readlog tests/test_retest_verdict.py ...

An increment reads a field before it writes it, so a writer's own line shows up as a read. A trial like the one on
`code` in section B needs a `MissionState` with one structural goal, a stored report, `lint_reviewed=True`, a crashed
report after it, a round trip through `model_dump_json`, and `action_structural_sweep_next` with `MockEffects`.
