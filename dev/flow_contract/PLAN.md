# Declared outputs and field-level mission access: price and plan

Written 2026-12-30 against `759c0e76`. Covers two scheduled changes: enforce a step's outputs (item 2) and declare
which mission fields a step reads and writes (item 3). Decisions are in `QUESTIONS.md` (Q1 to Q14). Numbers come from
`python -m dev.flow_contract` unless another source is named; the README says how to run it again.

## 1. What was measured

**Fields.** The mission's records have 244 fields; steps read or write 216 of them.

| | |
|---|---|
| steps that read or write a mission field | 342 of 732, plus 15 flow projections |
| of those, declaring neither `mission` nor `architecture` | 77: the action loads the mission itself, or a renderer gets it by another name |
| steps that write | 152 |
| actions, formatters and projections ("units") that touch a field | 134 of 273; 64 write |
| paths a unit would read-declare | median 4, 90th percentile 19, most 61 (`functional_sweep_next`); 890 in all |
| paths a unit would write-declare | median 3, 90th percentile 8, most 14; 222 in all |
| paths read per step | median 5, 90th percentile 19 |
| fields with two or more writing functions | 35; most: `notes` 34, `goals[].status` 24, `goals` 12 |
| places that save the whole mission | 94 |
| field reads through `getattr` with a default | 447 places |

**How far to trust the scan.** A recorder on the record classes, under `smoke` and 84 test files, saw 1,185 accesses
in 104 units. The scan had named all but 7 (0.6 %). Six are in the phase selector, which takes field names from a rule
table (`agent/flow_sets.py`); one is a record dumped whole. The scanner was corrected on the smoke and the first 46
files; on the 38 files kept back it missed 3 of 466. The scan errs the other way too: it follows branches that never run, and a name
used for two things in one function (it has `derive_goals` read the content brief, through a loop variable that holds a
plain dict there). So its output is a draft to review. 30 of the 134 units were not seen running.

**Writes.** 255 places change a record in place, 233 of them in `agent/actions/` (117 in `mission_actions.py`). 13 more
already go through an op, all of them appended notes.

| what the write does | on the mission or its plan | on a record found by search |
|---|---|---|
| set a field | 40 | 107 |
| append to a list | 51 | 13 |
| replace a list or dict | 13 | 18 |
| remove | 7 | 1 |
| change inside a dict | 0 | 5 |

**Outputs.** From the dry run on `output-dry-run`: 127 results returned and not declared (55 action and key pairs),
417 declared and absent on some return that reports no failure, 23 never returned. In 12 finished missions (16,355
step ends) undeclared results occurred 1,995 times, on 47 step keys, and 108 declared step keys were absent at least
once. The second count includes returns that failed, and the runs are up to 19 days older than the flows.

**Inputs.** The linter reports no undeclared context read. The smoke makes 33, in 9 of the 307 steps it runs: shared
actions such as `compile_directive_report` ask for keys their step does not declare and get the default. It also makes
77 reads of params the step does not state.

**Endings.** 51 steps run a sub-flow, 22 different ones. 25 of them route on no status at all. In 30 the child also
ends `failed` by itself, so its own verdict and a crash look the same. 132 of 136 returns are optional.

**A failure nobody sees.** `smoke` reports 64 of 64 flows passed while `prepare_context` raises four times inside it
(`scan_project`, on the mock's missing value). Each parent has only a catch-all rule, and carries on.

**Other carriers.**

| carrier | what crosses | under the contract? |
|---|---|---|
| goal text | `goals[].description` written in 40 steps, read in 82 | yes, as a field; what the prose says, no |
| reports | 32 fields, 23 written by one step and read by another | yes, they are mission fields |
| notes | 37 places write them; 36 steps read the list | the list yes; "who is this for" needs a field (S7) |
| workspace files | 60 reads and 11 writes in actions | no: the workspace is the product |
| files under `.agent/` | 7 paths named in code | yes, small: one owner each |
| databank | 57 places book rows | yes, by field ownership (S7) |
| model request | 38 calls inside actions, in 20 files; 8 state `max_tokens` where they call | yes (S4) |

The survey counted 23 model calls in 12 files. This count adds vision calls, session turns and the curator's.

**Two corrections to the sketch the change was approved on.**

1. *"Each read has a writer on every path that reaches it" cannot be proved for mission fields.* A field outlives its
   flow, and the controller picks the next flow from state the linter cannot see. Counting every possible write as
   made, 465 of 2,020 reads pass in the `mission_control` graph (23 %). The proof does hold for context keys, inside a
   flow. Section 2.4 says what replaces it for fields.
2. *The sketch of `derive_goals` was three fields short.* It also reads `run_command`, `smoke_command` and
   `transient_files`. Declarations should be generated and then reviewed, not written from memory.

**Against the 159 surveyed faults** (`survey.tsv` has a reason for each):

| caught first by | cases | outright | partly |
|---|---|---|---|
| the linter as it is today | 8 | | |
| S0 absences declared (`fail-on-absence`) | 2 | 1 | 1 |
| S1a undeclared reads and outputs refused | 5 | 4 | 1 |
| S1b declared outputs arrive, or say why not | 2 | 1 | 1 |
| S2 typed endings | 3 | 1 | 2 |
| S3 mission table, linted | 7 | 0 | 7 |
| S4 model calls declared | 9 | 3 | 6 |
| S5 read views | 1 | 0 | 1 |
| S6 writes as operations | 2 | 1 | 1 |
| S7 databank and notes | 14 | 4 | 10 |
| no stage | 106 | | |

Each case was matched by reading its commit message and asking which check would first have failed on the code before
the repair. The 74 cases the survey calls "not a contract fault" and "inside a declared channel" were not read again.
So items 2 and 3 as scheduled (S1, S3, S5, S6) would have caught 17 cases, 6 of them outright. The larger return of
item 3 is in what it makes visible, not in repeats of old faults.

## 2. The target contract

### 2.1 Two steps in full

`design_and_plan.derive_goals`, with what its action reads and writes today:

```cue
derive_goals: #StepDefinition & {
	action:      "derive_project_goals"
	description: "Derive structural and functional goals from architecture and objective"
	mission: {
		reads: [
			"objective",
			"architecture.{run_command,smoke_command,transient_files}",
			"architecture.modules[].{file,responsibility}",
			"architecture.data_shapes[].{file,consumed_by,structure}",
		]
		writes: {
			"goals":                                       "replace"
			"architecture.data_shapes[].content_brief":    "set"
		}
	}
	calls: {
		content_brief:    {template: "design_and_plan/content_brief", output: "parsed", effort: 10, max_tokens: _window}
		functional_goals: {template: "design_and_plan/functional_goals", output: "parsed", effort: 50, max_tokens: _window}
	}
	resolver: {type: "rule", rules: [{condition: "true", transition: "complete"}]}
}
```

`context` and `publishes` are gone: the step took `mission` and `architecture` and published `mission` and `goals`,
all of them the mission. Today it reads the design from the context key `architecture` and writes the brief to
`mission.architecture`, found again by file name; with one path there is one design. The flow's return `goals_derived`
reads `context.goals` today and would read `mission.goals`. A log line that prints the whole design goes. `calls` arrives
with S4; `_window` stands for the serving window, the rule for output limits.

`build_structure.generate_all_files`:

```cue
generate_all_files: #StepDefinition & {
	action:      "inference"
	description: "Generate every architecture file in one completion"
	mission: reads: [
		"objective",
		"architecture.{import_scheme,run_command,smoke_command,creation_order,notes}",
		"architecture.modules[].{file,responsibility,defines,imports_from}",
		"architecture.interfaces[].{caller,callee,symbol,signature}",
		"architecture.data_shapes[].{file,consumed_by,structure,example,content_brief}",
		"architecture.state_shapes[].{name,owner,structure}",
	]
	pre_compute: [
		{formatter: "render_batch_blueprint", output_key: "batch_blueprint"
			params: source: {$ref: "mission.architecture"}},
	]
	turn: #Turn & {
		config: {effort: 75, temperature: "t*0.4"}
		response_shape: "code"
		response: language: ""
		sections: [
			{type: "role", template: "personas/code_author", required: true},
			{type: "problem", template: "build_structure/task", required: true},
			{type: "context_files", ref: {$ref: "context.batch_blueprint"}, required: true},
			{type: "instruction", template: "build_structure/generate_all_instruction", required: true},
			{type: "envelope", required: true},
		]
		transitions: {default: "slice_and_write", no_answer: "slice_and_write"}
		retries: 2
	}
	publishes: ["inference_response"]
}
```

`mission.` becomes a fourth `$ref` namespace beside `input`, `context` and `meta`. A path that names a record without
its fields (`architecture.data_shapes`) is refused: that is today's opaque key again.

The same action in several flows has one declaration, a CUE definition its steps unify with, as `_templates` works now
(Q4). 134 units need one, not 342 steps.

### 2.2 Reads: a view that raises

The runtime hands the step `step_input.mission`, a read-only view over the live records. Asking for an undeclared path
raises `UndeclaredReadError(flow, step, path)`.

- It must not be an `AttributeError`. 447 reads are `getattr(record, "field", default)`, and Python turns an
  `AttributeError` there into the default: the fault would be silent, as now.
- `str()`, `json.dumps` and `model_dump()` on a view give the declared fields only.
- No code in `agent/` tests a record with `isinstance`, so a view can stand in for one. Three branches still accept the
  mission as a dict; they go.
- `load_mission` returns one shared object from a cache today. A forgotten save therefore looks as if it worked, until
  another process touches the file.

A pruned copy instead of a view was considered. It is simpler, but a missing field on it is an `AttributeError`.

### 2.3 Writes: assignments on a draft, recorded as operations

Three ways to make a write declared:

| | what changes in the actions | what it gives |
|---|---|---|
| guard the live record: `__setattr__` checks the declaration | little | an undeclared write raises; a stale save still erases newer data |
| the action returns patches by hand | all 255 places, and every place that reads back what it wrote | a pure function; two spellings of each value |
| **a draft that records** (recommended, Q5) | the 94 saves go; about 30 places change shape | the same patches, and the step reads its own writes |

The step gets a draft: a private copy behind the view. `goal.status = "complete"` or `mission.goals.append(goal)` checks
the declared write, changes the draft, and records an operation. When the step returns, the runtime applies the
operations to the mission as it stands then, and saves once. A step that raises applies nothing. A long drain calls
`await step_input.mission.commit()`.

- The storage half exists: `mission_doc.py` applies typed ops, and stores each goal field on its own. It lacks ops on
  goals, on records inside logs, and on plan sections by field (about seven). An op it refuses is skipped with a warning
  today; it would raise.
- One op with view and save costs under 2 ms on a finished mission of 190 KB, against 0.5 ms for a plain save
  (`op_cost.txt`), so storage time is no argument either way.
- Dicts inside records are handed out frozen: a nested change cannot be recorded. That is 5 places in the scan, and
  the recorder cannot see others of the kind, so the count is a floor.

### 2.4 What the linter proves

| rule | kind of statement |
|---|---|
| every declared path exists in the records | proof |
| the scan of the action is inside the declaration, and the declaration inside the scan | proof, up to the 0.6 % the scan misses; a field name computed at run time, and a read the review finds false, need a listed exception |
| every field read has a writer in the flow set, or is set at creation | proof of existence, not of order |
| every field written has a reader | finding; 13 candidates today, listed in section 4, S3 |
| a field with two or more writing functions names its ruling | proof that a ruling is stated, not that it is right |
| an op matches the field's ruling (`append` on an append-only log) | proof |

It cannot prove that *this* goal's field was written, because a path names the field of every goal. What stands in for
order is section 2.6's rule: a prompt section says what an empty value means, or the step fails.

Rulings live in one table by field, `flows/shared/mission_fields.cue`: `owner` (one function), `latest`, `append`,
`widen` (never narrows), or `transition` (a named set of allowed changes, for `goals[].status`).

### 2.5 Outputs, and "may be absent"

```cue
publishes:   ["files_changed"]
may_publish: {needed_imports: "every name the new code uses is imported already"}
```

- A returned key in neither list raises `UndeclaredOutputError`.
- A key in `publishes` missing from a return raises `MissingOutputError`, unless the step reports a failure.
- An action reports one with `StepOutput(failure=Failure(...))`. Only 14 actions have such a return now, spelled four
  ways. The resolver routes on `result.failed`; without a rule for it, the flow ends as failed.
- "Absent" is a key not returned, or `None`. An empty list or string is a value.

**`may_publish` is about one step; `context.optional` is about the paths to one.** The first says: this step ran, did
not fail, and still had nothing to give, for this reason. Only its author knows that. The second says: a path reaches me
on which nobody provided this. That follows from the graph, once outputs are honest, so the linter can check it:

| the key is there on | `required` | `optional` |
|---|---|---|
| every path, from outputs that are always present | right | error: say `required` |
| some paths, or a producer that may omit it | error, naming the path | right |
| no path | error | error: nothing provides it |

Taking today's `publishes` at their word, 533 of the 772 non-ambient optional keys are there on every path, 188 on some
and 51 on none. With the dry run's absences counted, it is 305, 416 and 51, and 227 of 517 `required` keys lose their
proof. 97 of the 227 are `mission`, because `load_mission_state` returns normally when there is none; as a failure,
that one repair leaves 124. A guard in a rule (`context.get('key')`) counts on its own edge, as it does now.

Eight of the 51 keys on no path are a `mission` or an objective the step can never receive, for example in
`quality_gate.evaluate_results` and `file_ops.log_and_report_success`. They are worth reading before S1 starts.

What the linter does not prove: that two conditions belong together. If the same fact decides both the omission and the
route, it still sees a gap; the author routes on the key itself.

### 2.6 Prompts

`fail-on-absence` settles whole sections. A placeholder inside a template is still silent: 150 context placeholders are
in use, 95 of them filled by the step's own `pre_compute`. Under S1 one whose key is not proved present must name what
its absence means, on the section, in the same words (`absent_means`); otherwise it fails like the section.

### 2.7 Typed flow endings

```cue
ends: {
	passed:   ["quality_results"]
	rejected: ["quality_results", "gate_failure_reason"]
}
```

- Every flow can also end `failed`, without declaring it. It means the flow could not do its job, never that it judged
  something bad. It carries `Failure {flow, step, kind, key, message, via}`; `kind` is one of `contract`,
  `no_answer`, `action`, `limit`, `refused`.
- A gate that finds faults ends `rejected`. Today `quality_gate` ends `failed` for that and when it crashes, and
  `mission_control` sends both to `harvest_quality_findings`.
- Returns are listed per ending, so `optional` on a return goes. Of the 131 returns of flows with a good ending, 92
  are there on all of them at today's word (66 by the dry run), and 35 of 81 on every failed one. That is why
  `fail-on-absence` had to make three returns optional.
- The child owns its state. A parent sees the ending and that ending's returns, not the child's context, which is where
  `publishes` on a sub-flow step reads from today (3 of 51 steps take a key the child does not return).
- A parent routes every ending. If it has no rule for `failed`, it ends `failed` itself with the same cause, its own
  name added to `via`. A catch-all rule no longer matches `failed`; carrying on needs `on_failed: {to: ..., because: ...}`.
- `last_status`, written by hand in 37 tail calls, comes from the ending.

This is the operator's idea with one limit added: the *cause* passes through, the child's *state* does not.

### 2.8 Model calls inside actions

38 calls: 19 in a loop or a worker function, 19 made once.

| | cost | result |
|---|---|---|
| leave them | nothing | 9 surveyed cases stay possible; effort and limits are set out of the flow's sight |
| **declare them** (recommended, Q8) | about 3 agent-hours | `calls` on the step: template, sections, effort, output limit. The action says `step_input.call("content_brief", values)`; the runtime renders, checks and sends. An action's effects no longer offer `run_inference` |
| lift them into steps | the 19 single ones 10 to 15 agent-hours; the 19 repeated ones need a fan-out step first | routing, retries and traces by the runtime |

Declare all of them, then lift only where a failed call should change the route. The first candidate is the content
brief: today its failure is a warning, and the design goes on without one.

## 3. How a served mission stays safe

- Contract errors are `FlowRuntimeError`s. The loop already turns one into a failed cycle, so a wrong declaration costs
  a cycle and not the mission. The same error at the same step twice in a row pauses the mission (Q10): otherwise it
  would repeat until the budget is gone.
- Every stage merges into a paused mission, with both suites run in a quiet window, `lint-flows`, `smoke` and
  `cli-smoke`.
- `python -m dev.flow_contract runs` replays finished missions' published keys against the new declarations. It is the
  only check on real missions that needs no model, so S1 and S2 use it as an exit check.
- S1b, S5 and S6 also need one served arm (Q9). Before it, the same arm's flows run with the check *recording* on the
  branch; the recording is never merged.
- Each stage deletes what it replaces, listed below. None leaves a switch or a second way in.

## 4. Stages

Sizes are agent-hours of one agent's work. The only calibration is `fail-on-absence`: 56 files and 2,132 changed lines,
15 minutes from its worktree to its last commit. The hours below allow several times that rate, because these stages
change behaviour and that one mostly added declarations. In all about 26 agent-hours, or 3 agent-days of 8 hours; the
estimate could be off by a factor of two either way. Suites, served arms and decisions will take longer than the work.

| stage | hours | size | risk to a served mission |
|---|---|---|---|
| S0 | 0.5 | two merges | low |
| S1a | 1.5 | runtime, 55 action keys, 33 context reads, 77 param reads | low |
| S1b | 3 | 269 action keys to decide, 533 inputs to correct | medium |
| S2 | 2.5 | 64 flows, 199 endings, 51 callers | medium |
| S3 | 2.5 | 134 generated declarations, 35 rulings | none (lint only) |
| S4 | 3 | 38 calls, 20 files | medium: prompts must not change |
| S5 | 4 | 134 units, 447 soft reads | medium |
| S6 | 6 | 64 units, 255 writes, 94 saves, about 7 ops | highest |
| S7 | 3 | 57 databank bookings, 37 notes | medium, corpus missions only |

**S0. Merge `fail-on-absence`, then `output-dry-run`.** They merge without a conflict.
Entry: its three UNDECIDED sections are ruled (Q13). Exit: the common checks.

**S1a. Nothing undeclared passes. Start here.** Reject a result no list names. A read of an undeclared context key
raises, and so does a param the step does not state and the action does not default. A shared action asks
`step_input.declares("diagnosis")` before a key only some flows have. *Why first:* the work list exists, almost every
row is "declare it" or "stop returning it", and it closes the fault the survey found most often outright.
Entry: Q1. Exit: the smoke's 33 undeclared reads and the replay's 47 undeclared keys are 0.
Removes: the filter that hides undeclared keys, the merge observer, the lint warning the raise replaces.

**S1b. What is declared arrives.** `may_publish`, `failure`, the three presence rules, placeholders. `returns.py` of the
dry run moves into the linter, and `dev/output_contract` is deleted. Start with `load_mission_state` and the other rows
the dry run calls likely defects.
Entry: Q2, Q3. Exit: no `required` key without a proof, no `optional` one on every path or none; one served arm without
a `MissingOutputError`. Removes: the ad hoc failure spellings.

**S2. Typed endings.** `ends`, `Failure`, per-ending returns. First every catch-all caller gets an `on_failed` to the
target it has now, so the merge changes no route; then each is reviewed. Smoke fails when a sub-flow fails unannounced.
Entry: Q6, Q7. Exit: no ending without a status, no caller without a rule for `failed`, the replay's endings all
declared. Removes: `optional` on returns, hand-written `last_status`, reading the child's context.

**S3. The mission table.** `mission: {reads, writes}` generated by the scan, reviewed, and checked by the linter
(`fields.py` and `table.py` move into it). Nothing changes at run time. The 35 rulings are written; five shared fields
the dry run calls broken get repaired or a written exception.
The 13 fields written and never read are kept with a reason or deleted: `dispatch_history[].cycle`, four fields of
`check_findings[]` (`code`, `line`, `member`, `message`), `reports[].contradiction`, `reports[].test_guidance`,
`pending_warnings[].timestamp`, `reopen_pairs[].decision`, `research_plan.notes`, `task_definition.task_spec`, and
`workspace_ledger[].cycle` and `.details`. Tools and people reading `mission.json` are outside the scan.
Entry: Q4, Q11. Exit: scan and declarations agree both ways; the 77 steps that hid their access declare it.
Removes: nothing yet. `mission` stays in `context` until S5, which is the one overlap between stages.

**S4. Model calls declared.** Prompts move from Python strings to templates byte for byte, each with a test that the
text sent is unchanged; efforts and limits move to the step.
Entry: Q8. Exit: no inference call in `agent/actions/`. Removes: `run_inference` and its kin from an action's effects.

**S5. Read views.** Two merges: first the 21 formatters, renderers and projections, which write nothing; then the
actions. The `mission.` namespace, and `mission` out of every `context` and `publishes` (82 steps publish it now).
Entry: S3 merged; Q9. Exit: recorder and declarations agree; one served arm without an `UndeclaredReadError`.
Removes: the context keys `mission`, `architecture`, `goals`; `load_mission` in 31 action places; dict-shaped missions.

**S6. Writes as operations.** The draft, the ops, then one flow set at a time, `code_core` last. While it runs, a unit
is either on the draft or on the old object, never both, and the linter lists which.
Entry: Q5, Q12. Exit: no `save_mission` in an action; a mission replayed from its operations equals the saved one; one
served arm. Removes: `save_mission` from an action's effects, the whole-mission write into the document, and the
fallback that interprets ops without it.

**S7. Databank and notes (separate, Q14).** Rows are changed by field, never appended whole; a field written by the
wrong stage raises instead of being dropped; a note names who it is for and what it replaces. It depends on nothing
above and catches 14 cases, so it can go any time after S1.

**The order.** By cases caught per hour the ranking is S7 (14 in 3 hours), S1a (5 in 1.5), S4 (9 in 3), S3 (7 in 2.5),
then S2, S1b, S6 and S5. By cases caught outright S1a leads (4 in 1.5 hours). S1a goes first for that and because all
the rest builds on it; S1b follows because no later proof holds while outputs are unreliable. S2 needs `failure`. S3 is cheap because it is generated, and shows the operator the whole table before
anything depends on it. S4 comes before S5 because it removes the calls the views would have to allow for. S6 is last:
most work, most risk, and it needs S3's rulings. Stopping after S3 leaves a complete and useful state; stopping
between S5 and S6 leaves reads enforced and writes only linted.

## 5. What this plan changes in the three branches

- `fail-on-absence`: S2 replaces its `optional: true` on `run_commands` and `chat_control` returns by per-ending
  lists, and its return check then looks at the ending. A section whose key S1b proves present changes from
  `absent_means` to `required`.
- `output-dry-run`: S1a removes the merge observer it added to `agent/runtime.py`, S1b its directory. Its rule for "a
  return that reports a failure" is a guess from result keys; `failure` replaces it.
- `content-brief-routes`: no conflict in text with the other two. Its change to what the brief is shown changes
  `derive_goals`' reads, so whichever lands second regenerates that declaration; S4 uses its split-out prompt.

## 6. Not measured

- Which of the 417 absent outputs happen after a failure in served missions: the traces hold keys, not failures.
- The whole suite under the recorder. The README has the command; it needs a quiet window.
- Changes to dicts inside lists, writes in other tasks of a gather, and tools that edit `mission.json` directly.
- Whether the 35 shared fields are wrongly shared. The dry run read 26 fields and called 5 broken.
