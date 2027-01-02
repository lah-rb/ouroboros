# Declared outputs and field-level mission access: price and plan

Written 2026-12-30 against `759c0e76`, revised the same day after the operator answered `QUESTIONS.md` (Q1 to Q14).
It covers two scheduled changes: enforce a step's outputs (item 2) and declare which mission fields a step reads and
writes (item 3). Numbers come from `python -m dev.flow_contract` unless another source is named; the README says how to
run it again.

**Where things stand (2026-12-31, evening, `4ddeeedd`).** The stack this plan builds on holds r107, the defect repairs of
`r108-fixes`, the goal admission step, the deletion of the dead fields (`DEAD_FIELDS.md`) and the repaired dry run. S0 is
done. S1a is done on `1cb921e4` (branch `s1a-undeclared`, 2026-12-31) and S1b on top of it (branch `s1b-arrives`), S1c on top of that (branch `s1c-smoke`), S2 on top of that (branch `s2-endings`), all four in `a0fee522`, and S3 on that (branch `s3-mission-table`); the operator's rulings of 2027-01-01 on what these stages left open are built on top (branch `rulings-20260101`, then `rulings2-20260101`, section 5); S3b is next. Section 1 keeps the numbers measured before S0, which the plan was priced
on; sections 2.10, 5 and 6 say what r107 changed. The same tools since:

| | `759c0e76` | r107, `a46a99f1` | `4ddeeedd` |
|---|---|---|---|
| fields of the mission's records; touched | 244; 216 | 256; 228 | 271; 251 |
| steps; touching a field | 732; 343 | 754; 351 | 777; 373 |
| units to declare; read paths; written paths | 135; 895; 222 | 137; 940; 255 | 137; 1,061; 287 |
| writes in place inside steps, ops included | 268 | 277 | 279 |
| places that save the whole mission | 94 | 98 | 105 |
| undeclared results; declared and absent | 127; 417 | 106; 420 | not measured |
| reads of a real `code_core` mission that can be proved | 767 of 993 (77 %) | 798 of 1,031 (77 %) | not measured |

The shared fields and their rulings are in `FIELD_RULINGS.md`; all of them are answered. The hours in section 5 were set
before goal admission and have not been raised for it: it adds about an eighth to the paths S3, S5 and S6 declare.

**Why enforcement is the point.** Ouroboros is meant to edit itself with local models. A model that edits a flow must be
stopped by the contract, not trusted to keep to it: a declaration that is only read by a linter can be forgotten in the
same edit that breaks it. S5 and S6 make the runtime hold a step to what it declared, on every read and every write.
They catch few of the old faults, and are the stages that let a change made by a model be believed. All stages are
approved in principle; none is optional.

**What the operator wants next (2026-12-31).** "I would focus on the check we need to merge the seam work to mainline.
That being said, if we can economize by running multiple checks over swarm configs or checking for reduction
possibilities it would be appreciated." Section 4 is planned anew for that, and ruled on the same evening: the six
checks of its table stand, at 25.5 hours ("Lets go with the 25.5h version for confidence").

## 1. What was measured

**Fields.** The mission's records have 244 fields; steps read or write 216 of them.

| | |
|---|---|
| steps that read or write a mission field | 343 of 732, plus 15 flow projections |
| of those, declaring neither `mission` nor `architecture` | 78: the action loads the mission itself, or a renderer gets it by another name |
| steps that write | 152 |
| actions, formatters and projections ("units") that touch a field | 135 of 273; 64 write |
| paths a unit would read-declare | median 4, 90th percentile 19, most 61 (`functional_sweep_next`); 895 in all |
| paths a unit would write-declare | median 3, 90th percentile 8, most 14; 222 in all |
| paths read per step | median 5, 90th percentile 19 |
| fields with two or more writing functions | 39, writers outside steps included; most: `notes` 38, `goals[].status` 24, `goals` 13 |
| places that save the whole mission | 94 |
| field reads through `getattr` with a default | 447 places |

**How far to trust the scan.** A recorder on the record classes, under `smoke` and 84 test files, saw 1,185 accesses in
104 units. The scan had named all but 7 (0.6 %). Six are in the phase selector, which takes field names from a rule
table (`agent/flow_sets.py`); one is a record dumped whole. The scanner was corrected on the smoke and the first 46
files; on the 38 files kept back it missed 3 of 466. The scan errs the other way too: it follows branches that never
run, and a name used for two things in one function (it has `derive_goals` read the content brief, through a loop
variable that holds a plain dict there). So its output is a draft to review. 31 of the 135 units were not seen running.

*What the 0.6 % does not say.* It is the share of accesses that RAN and that the scan did not name. It says nothing of
the 31 units, nor of what the first draft left out by its own choice. A reader found one such write:
`derive_project_goals` replaces a module goal's text with the content brief. The scan had seen it and put it aside,
because the goal is still being built in that step. Three further checks followed:

- The scan now follows a record through dicts, lists of tuples, groups and class constructors. Inside steps that adds no
  write to a saved record: 268 places before and after. Counted now as well: 2 places that set a field again on a record
  before it is first saved (the brief; the research plan's coverage targets).
- A second watch compares the whole mission before and after a unit runs, however the code reached it, dicts in lists
  included. Under smoke and the 84 test files 181 pairs of unit and field changed, and the scan names 169. The other 12
  are the archive and the save, one layer below the step.
- The scan was run over everything outside the steps too: 37 more writes, to 20 fields, in the loop, the runtime, the
  archive, the store and the command line. Tools that edit `mission.json` as a file stay outside all of this.

With both kinds, 11 fields have a writer where the first draft knew none, and the fields with several writers go from 35
to 39.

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
   made, 475 of 2,210 reads pass in the `mission_control` graph (21 %; the first version said 465 of 2,020: the analysis
   forgot a caller's facts when a sub-flow returned). Section 2.9 treats it as a problem to solve and gets to 77 %.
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
| S3b mission states and invariants | 1 | 1 | 0 |
| S4 model calls declared | 9 | 3 | 6 |
| S5 read views | 0 | | |
| S6 writes as operations | 2 | 1 | 1 |
| S7 databank and notes | 14 | 4 | 10 |
| no stage | 106 | | |

Each case was matched by reading its commit message and asking which check would first have failed on the code before
the repair. The 74 cases the survey calls "not a contract fault" and "inside a declared channel" were not read again.
So items 2 and 3 (S1, S3, S3b, S5, S6) would have caught 17 cases, 7 of them outright. The operator's ruling: "This is
fine. Any fundamental change that blocks bugs with minimal risk for creating new bugs is worth the transition."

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

`context` and `publishes` are gone: the step took `mission` and `architecture` and published `mission` and `goals`, all
of them the mission. Today it reads the design from the context key `architecture` and writes the brief to
`mission.architecture`, found again by file name; with one path there is one design. The flow's return `goals_derived`
reads `context.goals` today and would read `mission.goals`. A log line that prints the whole design goes. `calls`
arrives with S4; `_window` stands for the serving window, the rule for output limits.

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
(Q4). 135 units need one, not 343 steps.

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
| **a draft that records** (chosen, Q5) | the 94 saves go; about 30 places change shape | the same patches, and the step reads its own writes |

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
  comparing the mission before and after each unit found no other field.

### 2.4 What the linter proves

| rule | kind of statement |
|---|---|
| every declared path exists in the records | proof |
| the scan of the action is inside the declaration, and the declaration inside the scan | proof, up to what the scan misses (1 of 1,583 accesses since S3); a read the review finds false needs a listed exception |
| every field read has a writer in the flow set, or is set at creation | proof of existence, not of order |
| every field written has a reader | finding; 13 candidates then, listed in section 5, S3; kept by `tests/test_stored_fields_have_readers.py` |
| a field with two or more writing functions names its ruling | proof that a ruling is stated, not that it is right |
| an op matches the field's ruling (`append` on an append-only log) | proof |

It cannot prove that *this* goal's field was written, because a path names the field of every goal. What stands in for
order is section 2.9 (states and invariants) and, for what they leave, section 2.6's rule: a prompt section says what
an empty value means, or the step fails.

Rulings live in one table by field, `flows/shared/mission_fields.cue`: `owner` (one function), `latest`, `append`,
`widen` (never narrows), or `transition` (a named set of allowed changes, for `goals[].status`). A counter or a one-time
marker also states `cleared_by`.

**What clears a counter.** The operator had asked whether trigger spots calling something like `clear(id, trigger, why)`
would be over-abstracting. Settled on 2026-12-31, he leaving it to the one closer to the code: "I will defer to your
judgement here since you are closer to the whole of the code".

```cue
"goals[].gate_failures":  {ruling: "count", cleared_by: ["pass_quality_gate"]}
"goals[].round_failures": {ruling: "count", cleared_by: ["complete"]}
"goals[].escalation_count": {ruling: "count", cleared_by: []}   // never
```

- The field table says what clears it: a completion, a gate pass, a fix, or never.
- The operation that is the trigger does the clearing, for every counter that names it: `complete`, `reopen`,
  `pass_quality_gate`, and the step that books a fix. That is one place a trigger, which reads the table.
- The operation's own record is the "why": `completed {by, at}` says what ended the count.
- The linter refuses any other write that lowers a counter or takes a marker back.
- There is no free-standing `clear(...)`. Callable from anywhere, it would keep today's fault, a count cleared in some
  ways of finishing a goal and forgotten in others, and only write it down.

The `cleared_by` of each is in `GOAL_MARKS.md`, accepted by the coordinator under that word. Six triggers are in use:
`complete`, `reopen`, `pass_quality_gate`, the step that books a fix, the retiring of a check, and the archive. The
table and the lint rule come with S3, the clearing inside the operations with S6.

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

Built as S2 (section 5 says where it differs).

```cue
ends: {
	success:  returns: ["quality_results"]
	rejected: may_return: gate_failure_reason: "the findings say it"
	unconfirmed: returns: ["gate_failure_reason"] // nobody saw the program
}
```

- Every flow can also end `failed`, without declaring it. It means the flow could not do its job, never that it judged
  something bad. It carries `Failure {flow, step, kind, key, message, via}`; `kind` is one of `contract`, `no_answer`,
  `action`, `limit`, `refused`.
- A gate that finds faults ends `rejected`. Today `quality_gate` ends `failed` for that and when it crashes, and
  `mission_control` sends both to `harvest_quality_findings`.
- Returns are listed per ending, so `optional` on a return goes. Of the 131 returns of flows with a good ending, 92 are
  there on all of them at today's word (66 by the dry run), and 35 of 81 on every failed one. That is why
  `fail-on-absence` had to make three returns optional.
- The child owns its state. A parent sees the ending and that ending's returns, not the child's context, which is where
  `publishes` on a sub-flow step reads from today (3 of 51 steps take a key the child does not return).
- A parent routes every ending. If it has no rule for `failed`, it ends `failed` itself with the same cause, its own
  name added to `via`. A catch-all rule no longer matches `failed`; carrying on needs `on_failed: {to: ..., because:
  ...}`.
- `last_status`, written by hand in 37 tail calls, comes from the ending.

This is the operator's idea with one limit added: the *cause* passes through, the child's *state* does not.

### 2.8 Model calls inside actions

38 calls: 19 in a loop or a worker function, 19 made once.

| | cost | result |
|---|---|---|
| leave them | nothing | 9 surveyed cases stay possible; effort and limits are set out of the flow's sight |
| **declare them** (chosen, Q8) | about 3 agent-hours | `calls` on the step: template, sections, effort, output limit. The action says `step_input.call("content_brief", values)`; the runtime renders, checks and sends. An action's effects no longer offer `run_inference` |
| lift them into steps | the 19 single ones 10 to 15 agent-hours; the 19 repeated ones need a fan-out step first | routing, retries and traces by the runtime |

Declare all of them, then lift only where a failed call should change the route. One is lifted, the content brief: today
its failure is a warning, and the design goes on without one. It also moves: S4 says where.

### 2.9 Proving that a mission field is there

**Why paths alone cannot do it.** Three reasons, each of a different kind.

1. *A field outlives its flow.* `design_and_plan` writes the design; `file_ops` reads it many flows later. The path
   between them runs through the controller, over and over.
2. *The controller chooses from state the linter cannot see.* `check_phase` routes on `result.phase`, a word computed
   from the mission. To the linter every phase can follow every other, so `functional` might come before any design. The
   fix dispatches are worse: their target flow is itself a value (`dispatch_config.flow`).
3. *A path names the field of every record.* Some step wrote `goals[].search_findings` for one goal. That says nothing
   about the goal in hand.

The first two are missing declarations: the controller knows the order and does not say it. The third is a limit of
naming, and has another remedy.

**What the records and the controller already know.** I sorted every read the path proof counts by what makes the field
sure to be there. The right-hand column keeps to what a `code_core` mission can run: a computed dispatch can only name
`file_ops`, `diagnose_issue` or `project_ops`, which are the constants in the sweeps and all that 12 finished missions
dispatched.

| the read is sure because | as first counted | a real `code_core` mission |
|---|---|---|
| a write lies on every path | 475 | 235 |
| of its type: the field is required, or its default is a value (`False`, `0`, no entries, a named status) | 589 | 228 |
| of the mission state: past the planning rule, the design exists | 466 | 193 |
| of an invariant of every such record | 295 | 111 |
| **proved** | **1,825 of 2,210 (83 %)** | **767 of 993 (77 %)** |
| of an invariant of one kind of record, if the read asks for the kind first | 87 | 27 |
| left: the plan may not exist yet | 108 | 108 |
| left: absence is an answer | 190 | 91 |

*Mission states.* The states exist, undeclared. The phase rule `requires_planning` stands before nine others, so each of
those phases has goals and a design. All 28 finished missions that have goals have a design; the 29th has neither. One
hole has to be closed: the rule lets a brownfield mission with goals and no design pass (Q16, agreed: ingest always
stores a design, or the mission pauses). The completion phase (`completed_at_phase`) and the ceiling (`top_phase`) say
how far a mission may go, not what it holds, and prove nothing here.

```cue
mission_states: {
	created:  sets: ["objective", "config"]
	designed: {
		sets: ["architecture.{run_command,smoke_command,modules}", "goals"]
		each: {
			"architecture.modules[]":     ["file", "responsibility"]
			"architecture.data_shapes[]": ["file", "structure", "example", "consumed_by", "content_brief"]
		}
	}
}
file_ops:        requires: "designed"
design_and_plan: {requires: "created", establishes: "designed"}
```

A phase rule names the state it guarantees. The controller may dispatch a flow only from a phase whose state covers what
the flow requires, and a computed dispatch lists its possible flows; the linter checks both. The runtime checks the
state's invariant once, when it is established, and fails that flow if it does not hold. After that every read in a flow
that requires `designed` is proved without a check of its own.

*Record invariants.* I tried "a goal in status S has field F" on the saved missions (1,072 goals), and it does not hold:
no field is full in one status and empty in the other. The nearest, `last_completed_at`, is set on 282 of 289 complete
goals. Presence follows the *kind* of record, not its status:

| invariant | holds on |
|---|---|
| every module has a responsibility, every interface a signature | 211 of 211, 326 of 326 |
| every data shape has its five fields, every state shape its four | 15 of 15, 247 of 247 |
| every warning has a subject, evidence and a prescribed fix | 10 of 10 |
| a functional goal has an interaction mode | 846 of 846 |
| a diagnosis names its change, target file, kind and flow | 60 of 60 |
| an edit's report names its target file | 179 of 179 |
| a play test's report has a headline | **182 of 184** |

The rules for "every" become required, non-empty fields of the record, checked where it is made. The rules for a kind
are checked there too, but prove a read only inside a test of the kind; the scan can follow `report.status == ...`, and
27 reads are not worth more than that. The two reports without a headline are a small fault the invariant would have
stopped.

**What stays unprovable, and what covers it.** 108 reads are in 14 steps that run before a design is certain: `replan`,
the planning flow and the controller up to its phase step. Asking "is there a design?" is their job, so they declare
`optional: ["architecture"]` and test it. 91 reads are of about 30 fields where nothing is an answer: no guidance, no
earlier finding, no pending directive. Each such field states once, in `mission_fields.cue`, what its absence means, and
a prompt section that shows it uses those words. That a list is empty, or that *this* goal has a note about *this*
file, no linter will ever know.

This earns a stage, S3b. It uses S3's table and must come before S5, so that a view can raise on a read the state does
not cover. It would also have caught one surveyed case outright: a data shape handed on without its brief.

### 2.10 Projections

**Today.** Seven materializers serve 15 declarations in 11 flows. Each takes the whole `MissionState`. Since r107 the
runtime makes them when a flow starts, whoever starts it (`execute_flow`, `agent/projections.py` `build_projections`);
before, only the loop did, and a flow run by another flow's step got none.

| projection | flows | paths read | what happens |
|---|---|---|---|
| `file_context` | `file_ops`, `diagnose_issue` | 28 | read; also reads files on disk |
| `interaction_context` | `interact`, `survey` | 18 | read; also reads data files on disk |
| `project_setup_context` | `project_ops` | 12 | read |
| `fix_target_menu` | the four controllers | 5 | read |
| `director_overview` | the four controllers | 25 | was made every cycle, **read by nothing**; deleted |
| `research_overview` | `research_control_v3` | 5 | was made every cycle, **read by nothing**; deleted |
| `quality_overview` | `quality_gate` | 23 | read; never made before r107 |

The last row was a live fault, repaired in r107: `quality_gate` is always run by a step of the controller, so its
verdict turn was never told which behaviours had already passed a play test. The list was missing from both verdict
prompts in the 12 finished missions.

**Does a snapshot go stale?** On mission fields, no: in all 15 declarations no step can write a field behind a
projection before a later step of the same flow reads it. On files there was one case, gone since r107: `file_ops`
handed the `file_context` made before its edit to the diagnosis it runs after the edit; the diagnosis now gets its own.

**With drafts and recorded operations it works well, and gets simpler.** A projection becomes a read-only step of its
own kind:

- It declares `reads` like an action, beside its `params`, and gets the view instead of the mission.
- The runtime makes it when a step that reads it starts, and keeps it until something behind it changes. Operations name
  the field they change, so the runtime knows exactly when that is; for the two that read files, any file write or
  command in between counts too. It then makes the projection again. Raising would be wrong: the reader did nothing
  wrong. Making one costs 11 to 20 ms for `file_context` and under 1 ms for the others in the finished missions.
- It is made for any flow that declares it, whoever starts the flow, as since r107.
- Writes are applied when a step ends, and running a sub-flow is a step without a draft. So no parent has unapplied
  writes when its child starts, and the child's projections see everything done before. The one exception to state in the
  linter: an action may not run a flow. None does today. Parallel branches would see each other's applied operations; no
  shipped flow uses them.

**The whole-mission saves and the shared object.** `load_mission` hands everyone the same cached object, so today a
projection also sees changes nobody saved, until another process writes the file. And applying an operation makes a new
object, while the step's context still holds the old one: a later whole save from it erases the operation. That is the
lost-update fault of the survey. With views, no code holds the object; with operations, nothing saves it whole. Both
ends have to change: with S5 and without S6, a projection still sees unsaved writes, exactly as now.

**Shapes join the contract in the same stage.** `state.cue` describes each shape in a comment, and nothing checks it.
Four of the six dict-shaped projections differ from their comment: `director_overview` lacks four documented keys, and
`file_context`, `quality_overview` and `project_setup_context` each return one that is not documented. The shape becomes
a CUE definition, checked when the projection is made, and the renderers' `$ref`s are linted against it.

**Flows that change behaviour:** none any more. The two that would have (`quality_gate`, and `diagnose_issue` inside
`file_ops`) changed with r107. `director_overview`, `research_overview`, their code and five declarations are gone
(2026-12-31).

## 3. What catches a fault, and when

"How much of this could be caught before ever starting the mission?" Nearly all of what can be named; not the values.

| fault | CUE compile | lint | smoke and tests | replay of finished missions | only in a served mission |
|---|---|---|---|---|---|
| undeclared context read | no | 29 of the 33 smoke finds, 104 more it never reaches | 33, in the 307 steps smoke runs | no | names built at run time |
| undeclared output | no | 46 of the 47 keys missions published | yes, where run | all 47 (1,995 times) | an untried branch with a computed key |
| declared output does not arrive | no | 104 of the 108 keys missing in missions | yes, where run | all 108 | as above |
| undeclared mission read or write | a misspelled path, if paths are typed in CUE | 1,178 of 1,185 accesses (99.4 %) | 104 of 135 units reached | no | the 31 units nothing has run, unless lint names the read |
| write that breaks a ruling | no | who writes, and how: all; the new value: 22 of 24 writers of a goal's status write a constant | where run | no | a computed value |
| `failed` with no rule | yes | yes (25 of 51 calls today) | yes | not needed | nothing |
| missing section | an undeclared absence (`fail-on-absence`) | a key that no path provides | an empty value, where run | not yet: prompts are stored, so a check is possible | an empty value on an untried path |
| read in a state that lacks the field (S3b) | no | yes | the invariant, where run | the invariant, on saved missions | a design that breaks it |
| right key, wrong content | no | no | no | no | yes, and even there nothing sees it |

Lint runs as the last step of `cue-compile` from S1a on. Then "compiles" means "lints", and a mission cannot start on
flows that do not.

**What limits it is reach.** Smoke runs 307 of 732 steps; with the tests, 349; with the 12 finished missions, 451. Of
the 281 that nothing has run, 99 are in three controllers that share one body with `mission_control`.

**Raising it: S1c, about 2.5 hours.**

- A fixture for each of the 31 units nothing has run: 7 formatters, a renderer and a projection, which need only a
  sample value, and 22 actions, many of them in the scraper, curator and replan flows.
- Smoke from saved states: mission files after design, in mid-repair and before the gate, so that controllers reach their
  later phases.
- One smoke run for each way out of a step: every menu option and every rule, with a reply made to take it.
- Smoke fails when a sub-flow fails without a rule for it. Today four failures pass.

*Done (S1c, `agent/smoke/`).* Smoke runs all 282 units (156 before), 770 of 777 steps (304 before) and 1,031 of the 1,143
ways out of them, in 27 seconds (2 before). The states are made by code, not stored files, so a change of the mission
record cannot leave them behind.

## 4. How a served mission stays safe

- Contract errors are `FlowRuntimeError`s. The loop turns one into a failed cycle, so a wrong declaration costs a cycle
  and not the mission. Since `likely-defects` that cycle comes back tied to its goal, with a report that says it crashed.
  The same error at the same step twice in a row pauses the mission.
- No mission runs while a stage merges; both suites run in a quiet window, with `lint-flows`, `smoke` and `cli-smoke`. The
  Qwen polish run that was held paused through the earlier merges is finished, by the operator's word: "It is finished. If
  we want to do a follow up we will start from scratch." Nothing is converted or resumed for it.
- `python -m dev.flow_contract runs` replays finished missions' published keys against the new declarations.
- Each stage deletes what it replaces. None leaves a switch or a second way in.
- Served runs with two models, below.

### Served checks

**Ruled, 2026-12-31.** The six checks below stand as proposed: "Lets go with the 25.5h version for confidence". The
smallest set is not taken. Segments may start from copies of the finished Qwen run's stored states: "yes". And on
running several at once: "Just to clarify when I say swarm, I just mean a model serving multiple questions in parallel.
Nothing more. I have been using the term for a while as the capability gets better, so I am sure the configs marked
swarm are outdated. They are worth updating, and checks on this rig would do well to run qwen 3.8 27b with dflash
serving simultaneous requests." So the checks on the rig run several segments at once on the drafted Qwen config, with a
stated limit on each reply. That is for checks only, never for an arm that counts for the ladder. `dev/seam_checks/`
runs them.

Two models: Qwen 3.8 27B on the rig is the upper end of the acceptable range, gpt-oss-120b on the Mac the lower. They
run at the same time on different machines, so a check takes as long as the slower one, which is Qwen.

**Before anything is measured:** the branch `effort-per-request` has to land. Until now Qwen was served at its top level
whatever a step asked for. A baseline taken before that could not be compared with anything after it.

**The hours planned before were too low.** They took a mission's two-hour wall as the time to reach a ceiling. The
stored Qwen run says otherwise: first play test after 37 minutes, first quality gate after 260, first polish round after
396. (Muse: 6, 140 and 149.) The gpt-oss-120b arm of 2026-12-19 did 58 cycles in 122 minutes and never reached the gate.
With requests served at the effort they ask, Qwen should be faster; by how much is not known.

#### What only a served run can show

| stage | what lint, smoke and replay leave over |
|---|---|
| S1a | almost nothing: an untried branch with a computed key (1 of the 47 keys missions published) |
| S1b | a real reply that is empty, cut or unusable, on a branch that then omits a declared output |
| S1c | nothing; it is a test stage |
| S2 | a real failure travelling up through its parents; a gate ending both `rejected` and `passed` |
| S3 | nothing; nothing changes at run time |
| S3b | a design by a weak model that breaks an invariant |
| S4 | nothing about the prompts, which a replay of stored calls compares byte for byte; how the runtime handles the replies. The concept step is another matter: it changes behaviour and is measured by itself |
| S5 | a read no scan named, on a branch smoke does not reach |
| S6 | lost or doubled writes over a long mission, and after a stop in mid-step; state that grows by the new code |
| S7 | bookings by real lanes over more than one round |

For S1b, S2, S4 and S5 that is the same thing: **real replies in as many different steps as possible**. How the mission
got to the step does not matter. Only S6 needs a mission driven from its first step to its last.

#### Starting from a stored state instead of from nothing

A mission's history keeps its whole workspace at every step. A state can be copied into a new directory and the real
controller run from there for a fixed time; the guidance replay does this for single play tests, and restored 214 of 215
with the very directive that had been sent. A fresh start and four stored ones reach the whole ladder. Of the 404 steps
a `code_core` mission can run, the stages S1a to S6 change 309 (with S1a's, S1b's and S2's own lists in place of the earlier ones); this is how many the stored
Qwen run reached:

| what is run | minutes | of the 309 (higher is better) | S1b | S2 | S3b | S5 | S6 |
|---|---|---|---|---|---|---|---|
| from nothing, ceiling `functional`, as planned | 150 | 115 | 84 of 234 | 33 of 91 | 54 of 127 | 56 of 133 | 27 of 63 |
| from nothing to an hour past the first gate | 330 | 146 | 108 | 39 | 68 | 73 | 37 |
| from nothing to an hour past the first polish round | 456 | 180 | 136 | 46 | 80 | 85 | 40 |
| **the segments: four of 45 minutes, one of 20** | **200** | **172** | 130 | 45 | 76 | 80 | 35 |
| every arm ever stored, together | | 229 | 172 | 66 | 98 | 103 | 47 |
| smoke, without a model (S1c) | 0.5 | 307 | 232 | 90 | 127 | 132 | 62 |

*The segments:* a fresh mission (design, build, set-up, first tests); before the first diagnosis (repairs); before the
first gate (gate, harvest, quality sweep); before the first polish round (consumer, triage, replan); before the first
escalation. They miss 8 steps of the full 456 minutes, 7 of them the survey.

*How firm.* Which steps S1a, S1b and S2 changed is from the stages themselves, the rest from the flows
(`dev/seam_checks/changed.json`). The counts are of what one run did in those minutes; another run takes other branches. In that run nine windows of 45 minutes around a
gate reached 92 to 124 of the steps (305 then), and eight around a polish round 78 to 121. So I expect a check to come within a
quarter of the table. For gpt-oss-120b no step list is stored. 80 of the 309 steps have never been run by any arm;
smoke runs 78 of them since S1c. The two left are `file_ops`'s report of a patch that bailed.

*What it needs:* a small tool, 2 to 3 agent-hours, most of it there in the guidance replay: restore, replace the old
path, start with a wall clock, and compare the steps and errors with the last check's. *The states:* copies of the
finished Qwen run, thrown away afterwards. That resumes and converts nothing, and he has allowed it. They load as long
as a mission file's version stays 7. From the first stage that raises it (S6 for certain) the loader is to refuse them,
and new ones come from that stage's own full run.

*A by-product:* the same states before and after a stage make a paired comparison. Two separate missions never were one.

#### Each check, before and after

"Real" is the planned check at the pace of the stored Qwen run. The proposed hours and what they drop are accepted (see
above). They are for one segment after another.

| check | what it proves | machine and config | hours planned (real) | hours proposed | what is dropped, and the risk |
|---|---|---|---|---|---|
| 1. baseline, when S1a and the effort branch are in | S1a holds with real replies; the reference for the rest | rig `qwen3.8-27b-cuda-tensor`, Mac `gpt-oss-120b-a5` | 2.5 (2.5) | 3.3, segments | nothing; it grows, to reach gate and polish |
| 2. after S2, for S1b, S1c and S2 | outputs arrive or say why; failures route; a gate ends both ways | the same | 2.5 + 3 (7.8) | 3.3, segments | the check of S1b alone. *Risk, low:* its errors are found a stage later; each names its step and key, so it is still clear whose it is |
| 3. after S4, for S3, S3b and S4 | invariants hold on fresh designs; calls sent by the runtime come back the same | the same | 2 + 2.5 (4.5) | 4.3: segments, and six designs a model (1.0) | the prompts by eye, done by replay on the CPU; the separate mission for S3b; the replan, which the polish segment runs. *Risk, low to middle:* brownfield ingest is covered by one short start only |
| 4. after S5, both merges | no undeclared read | the same | 5.5 (12.6) | 3.3, segments | the check between the two merges, and two long runs. *Risk, middle:* a read on a branch only a long mission reaches; 8 steps fewer than the full run |
| 5. after S6 | nothing lost over a whole mission or over a stop in mid-step; `ops_demo` | the same | 6 (10) | 8.3: one mission from nothing to the first polish round and 45 minutes on, **stopped and resumed twice inside it**; `ops_demo` | the separate stop-and-resume runs. *Risk, low.* Not shortened otherwise: this is the one that needs the whole way |
| 6. after S7 | bookings keep to their owner; a second run finds nothing to do | Mac; text recognition on the 3060 | 6 (6) | 3, a guess: 35 pilot papers on both models, the 300 papers on one | 300 papers on the second model. *Risk, low:* whose field a stage writes does not depend on the model |
| **total** | | | **30 (43.4)** | **25.5** | |

**A seventh, between 2 and 3:** the rulings of 2027-01-01 (section 5) changed 81 steps, so the five segments run once more
on both machines, with check 2's directories as the baseline (`--check 7`, 3.3 h). `show` names the changed steps that did
not run. Of those, 12 are reached only when something breaks, and 2 belong to a build mode these missions do not use.

**An eighth, after it:** the second rulings (section 5) changed nine steps, which three of the five segments reach
(`--check 8`, with check 7's directories as the baseline): `fresh` plans, every segment books reports, and `gate` or
`polish` comes to a gate. Which of the two it is depends on the model: in check 7 Qwen 3.8 came to a gate in both and
harvested one in `gate`, gpt-oss in `polish` alone. Two of the nine steps are reached only when planning fails. A red
test is not to be expected either: the regression sweep runs the goals' tests just before the gate, which then finds no
older result.

Beside these, and new: measuring the concept step of S4, about 3 hours on each model at the pace of the earlier tests (a
guess, since the critic's rounds are new). It is a quality test and blocks only that step.

**How many at once.** Checks 1 to 4 have five segments that do not depend on each other, so they want **as many seats as
the config gives, up to five**; check 3's six design runs and its ingest fill free
seats in between. Check 5 is one long mission and the short `ops_demo`: **one** after the other, since a long mission
beside a short one is only slowed. Check 6 has two small runs on two machines: one on each. A segment's time is
stretched by what each stream loses to the others, so that it gets as far as it would alone.

**The smallest set for the merge to mainline (not taken).** If the stages S1b to S5 stay on one branch and come to
mainline together, checks 2 and 4 fall into check 3: baseline 3.3, one check before S6 4.3, the check of S6 8.3, in all
**15.9 hours**, and 3 more for S7. *Risk, middle:* errors of five stages come up at once. Contract errors still say
whose they are. A drop in finished goals does not, and would have to be searched for stage by stage, at 3.3 hours a
step. And mainline gets nothing until all five are done.

*A pass,* as before: no contract error at all, on either model; every step that ran in the baseline's segment and had
the chance ran again; no crashed cycle the baseline does not have; and, in the segments, goals finished from the same
state no worse by more than a third. The last is only an alarm. A contract error is repaired, and the segment it came
from runs again on both models, not the whole check.

#### Several missions at once on one server

**What a server does.** All seats of a config share one pool of cells, and a request reserves its prompt and all it may
still write. A mission's calls state no limit for most steps, so each may write up to the window.

| machine, config | pool; seats | missions at once, unlimited replies | speed, all streams together (higher is better) | the segments, run together |
|---|---|---|---|---|
| rig, `qwen3.8-27b-cuda-tensor` | 262,144; 2 | 1: an unlimited call reserves the whole pool | 83 tokens a second alone in the stored run, 103 by two | 3.3 h to 2.7, **with a limit** |
| Mac, `gpt-oss-120b-a5` | 131,072; 1 | 1 | about 50 | 3.3 h, time-boxed |
| Mac, `gpt-oss-120b-a5-swarm-524k` | 589,824; 32 | **4**: 4 windows of 131,072 fit | 94 by four, short prompts | the work of 3.3 h in about 1.8, **without a limit** |
| Mac, `qwen3.8-27b-batched` | 262,144; 16 | 1 | about 50 by eight, with a limit of 20,000 | slower than the rig alone; no use here |

- **gpt-oss-120b: yes.** Its swarm config takes four missions with nothing cut. It gains no elapsed time while Qwen is
  the slower, but it gives room for a second set of segments from other states, so more steps for the same wait. *Risk:*
  the speed was measured with short prompts; with a mission's long ones it is less. The arms so far used the one-seat
  config.
- **Qwen on the rig: a fifth faster, with a limit on each reply.** It would be one line,
  `generation.max_tokens_default`, in a serving config of its own with the reason beside it. Steps that state a smaller
  limit keep it. At 85,000 two replies and a middling prompt each fit. Of the 17,630 replies of the stored Qwen run the
  longest was 83,685 tokens, so **this limit would have cut none**; 20,000 would have cut 156, and those hold a quarter
  of all tokens written, most of them charters. Prompts are up to 257,000 tokens, so some calls would still wait for the
  other mission.
- **Comparable?** A limited reply is not what an arm has, and the rule is that limits are not lowered except as a test
  of that one thing. For contract errors it does not matter. For the alarm on finished goals it is the same on both
  sides, if the baseline has it too. No arm for the league may be run that way.

**Can missions share a server?** Yes, but not under the tier runner: it stops every LLMVP process it finds, starts its
own on the one fixed port and runs arms one after another. Missions started by hand or by the small tool can. Each has
its own workspace, history lock and shell history, and starts its own terminal server as a child, without a port. They
share
`/tmp` and the home directory, and a program under test that opens a fixed port would meet its twin. A server restart hits
all of them.

Saved this way with two at once: 0.4 hours in each of checks 1, 2 and 4, and 1.2 in check 3 (corrected: this said 0.6
each, before the seats' idle end was counted; `dev/seam_checks/checks.py plan` prints the hours). Check 3 takes 5.4
hours one after the other and not the 4.3 of the table, since a Qwen design took 18 minutes in the stored run. More
seats than two have not been measured with the drafter.

## 5. Stages

Sizes are agent-hours of one agent's work. The only calibration is `fail-on-absence`: 56 files and 2,132 changed lines,
15 minutes from its worktree to its last commit. The hours below allow several times that rate, because these stages
change behaviour. In all 37 agent-hours, S0's one done, or a little over 4.5 agent-days of 8 hours; the estimate could
be off by a factor of two either way. Lifting and moving the content brief, and the tool that starts a check from a
stored state, are not in them (2 to 3 hours each, a guess). Served checks (section 4) and suites come on top.

| stage | hours | size | catches (outright) | risk to a served mission |
|---|---|---|---|---|
| S0 merge the three branches | done | r107 | 2 (1) | |
| S1a nothing undeclared passes | 2 | 46 action keys, 139 context reads in 30 steps, 77 param reads | 5 (4) | low |
| S1b what is declared arrives | 3 | 273 action keys, 533 inputs | 2 (1) | medium |
| S1c smoke reaches further | 2.5 | 31 fixtures, saved states, every way out | none itself | none |
| S2 typed endings | 2.5 | 64 flows, 199 endings, 51 callers | 3 (1) | medium |
| S3 the mission table, linted | 2.5 | 131 generated declarations, 64 rulings, 26 counts and marks with `cleared_by` | 7 (0) | none |
| S3b mission states and invariants | 3 | 2 states a flow set, 64 flows, 12 invariants | 1 (1) | medium |
| S4 model calls declared | 3 | 38 calls, 20 files | 9 (3) | medium: prompts must not change |
| S5 read views, projections | 5.5 | 135 units, 447 soft reads, 7 materializers | 0 | medium |
| S6 writes as operations | 7 | 65 units, 264 writes, 98 saves, 38 writes outside steps, about 7 ops | 2 (1) | highest |
| S7 databank and notes | 5 | 57 bookings, 10 tools, 37 note writers | 14 (4) | medium, corpus missions |

**S0. Merge `fail-on-absence`, `likely-defects`, `output-dry-run`.** Done in r107.

**S1a. Nothing undeclared passes.** Done: a shared action also asks `step_input.publishes(key)` before returning a
key only some flows use, and a computed tail call lists its `targets` with what each takes. Reject a
result no list names. A read of an undeclared context key raises, and so does a param the step does not state and the
action does not default. A flow refuses an input it does not declare: that is how a crashed flow's goal was lost
(`goal_id` for `last_goal_id`, repaired in r107). A shared action asks `step_input.declares("diagnosis")` before a key
only some flows have; `compile_directive_report` alone makes 90 of the 139 undeclared reads. *Why first:* the work list
exists, and it closes the fault the survey found most often outright. Exit: smoke's undeclared reads and the replay's 47
undeclared keys are 0. Removes: the filter that hides undeclared keys, the merge observer, the lint warning the raise
replaces.

**S1b. What is declared arrives.** Done: `may_publish`, `StepOutput.failed`, the presence rules over outputs, context
keys, required inputs and returns (`agent/step_returns.py`, `agent/flow_presence.py`), and `may_lack` for a placeholder
that may have no value. Two readings the plan left open: `None` is no value while an empty text or list is one, and a
required key may be missing on a path where something failed earlier, where its step then refuses to start; S2 routes
those (`python -m dev.flow_contract tables` counts them). `dev/output_contract` is deleted.
Exit: no `required` key without a proof, no `optional` one on every path or none. Removes: the ad hoc failure spellings.

**S1c. Smoke reaches further.** Done (section 3): `ouroboros.py smoke` fails on a unit without a run, on an exception
that no step states, and on a failure that no rule takes. `agent/smoke/known.py` holds the 47 that pass for now: 2 such
exceptions, and the 45 steps S2 gives a rule, each with the step its failure goes to today. (S2 gave them their rules, the
rulings of 2027-01-01 settled the last exceptions, and the file is gone.)

**S2. Typed endings.** Done: `ends`, `Failure`, per-ending returns. First every catch-all caller got an `on_failed` to the
target it had, so that commit changed no route (82 steps; the plan counted 25 callers, and the steps that fail without a
sub-flow came with them); the review of those targets is a list for the operator. Where it differs from section 2.7: a
return that may be absent is listed per ending in `may_return`, with the reason; an ending may be called `success` as
before; a rule or `on_failed` may keep the cause under a context key (`cause`), which is how a report names it; and
`quality_gate`'s `blocked` ending, for a gate without a terminal, became `unconfirmed` with the rulings below. A report's `crashed` and `terminal_failure` are fields of a stored
record and stay until S6 raises the version.
Exit: no ending without a status, no caller without a rule for `failed`. Removes: `optional` on returns, hand-written
`last_status`, reading the child's context, and the three partial forms of a typed cause that `likely-defects` added.

**S3. The mission table.** Done, and nothing changes at run time. What was built, where it differs from this text:

- The declarations of all 131 units stand in one generated file, `flows/shared/mission_units.cue` (`ouroboros.py
  mission-table --write`), also those of an action one step uses; CUE shows them on each step. A write says what it does
  to the field. The scan moved to `agent/mission_scan.py` and `agent/mission_table.py`; it now follows a name taken from a
  rule table or a param, so no exception for a computed name is left, and five units have a correction with its reason.
  Held against what ran under smoke and 370 test files, it misses 1 of 1,583 accesses (24 of 1,608 before): a finding
  the step has just made itself.
- A step's own `$ref` into the mission is its declaration: the path is in the flow already. One to a field that does not
  exist is refused.
- `mission_fields.cue` has the 53 rulings, the three counters that only `GOAL_MARKS.md` named, six more counters the scan
  found (each as the code has it: never cleared), and two fields that wait for the operator. The writers that do not keep
  to a ruling yet are listed under it as `owed`, and a clearing that nothing does yet as `not_yet`; S6 works those off.
  The linter refuses an entry of either kind that is no longer true.
- `rulings.tsv` and its renderer are deleted; `FIELD_RULINGS.md` stays as the record of his answers.

The stage as it was planned: `mission: {reads, writes}` generated by the scan, reviewed, and checked by the linter
(`fields.py` and `table.py` move into it). Nothing changes at run time. The rulings of `FIELD_RULINGS.md`, as approved,
become `mission_fields.cue`, with the `cleared_by` of every counter (section 2.4); 16 of the shared fields have writers
that disagree, and their repair is part of S6, except the small ones. Of the 13 fields listed here as written and never
read, four are alive: `code`, `line`, `message` and `member` of `check_findings[]`, which the scan loses in the check
policy's loops. `reports[].test_guidance` went when guidance did (2027-01-01). The other eight are deleted, with more like
them (`DEAD_FIELDS.md`), and
`tests/test_stored_fields_have_readers.py` keeps new ones out. Tools and people reading `mission.json` are outside the
scan. Exit: scan and declarations agree both ways; the 78 steps that hid their
access declare it. Removes: nothing yet. `mission` stays in `context` until S5, which is the one overlap between stages.

**The rulings of 2027-01-01.** What S1a to S3 left for the operator, built as one branch before S3b:

- Test guidance is gone: the field, the charter's block and the sweep's case for it. A `retest` verdict tests again.
- The gate plans no checks. It runs again each test file whose last whole run did not pass, or came before the last
  change to the program or the file (`agent/actions/stale_tests.py`, read from the history store).
- An optional input that every call hands is refused by the linter (`input_always_handed`); 43 became required.
- Only a `new_file` diagnosis may name a file that does not exist. A conclude without a diagnosis is asked once.
- A pause or an abort is handled before goals are made, in every controller.
- A step that broke ends its flow as failed, with the cause, where it went on before: an edit, a set-up, a play test, a
  task, a command batch, a paper, a translation, a design, a plan without functional goals (asked three times).
- A gate that broke parks the mission with the cause; so does one that ends `unconfirmed`, because nobody saw the program.
- Where a flow does go on without a step that failed, the trace (`step_end.failure`) and the log hold the cause.

**The second rulings of 2027-01-01.** Four of the six items that branch had left for the operator:

- A report is booked before the events that met it, in every controller. An event used to leave it unbooked: the attempt
  was not counted, and an edit did not mark what was to be tested again.
- A test file that is red at the gate, twice in a row, is a finding whatever the summary says, and the gate ends
  `rejected`. Its goal is worked like any quality goal: the diagnosis is shown the test, its source and what it printed,
  and the edit goes to the file it names, the program's or the test's. The gate's next run of the file judges either one;
  a test that stays red parks the mission at the limit of reopens.
- The gate has no property probe. The task flow keeps its own.
- After three planning rounds in a row without functional goals the mission parks with the cause.

Open: the check commands, and whether the two `verified` marks are to be latches.

Left as they were: an inference error published as an empty text (S4), `absent_means` on keys now proved (S4),
`translate_drain_batch`'s `status: failed`, and a design that does not parse.

**S3b. Mission states and invariants.** Section 2.9. The invariants are checked when a design is stored and a record is
made, and when a mission is loaded: a file of another version, or one that breaks an invariant, is refused with the
remedy named (archive the mission and start one on the workspace as brownfield). The operator, 2026-12-31, after ruling
that saved missions are not carried over: "I agree, check the save missions at load and refuse." Not built: today
`load_mission` still takes any version, and `schema_version` is written and never read. Exit: every flow requires a
state; the linter proves its reads or names the field's absence. Removes: `requires_planning` as a rule that may be
passed without a plan, and the tests for a missing design in flows that require one.

**S4. Model calls declared.** Prompts move from Python strings to templates byte for byte, each with a test that the
text sent is unchanged; efforts and limits move to the step.
Exit: no inference call in `agent/actions/`. Removes: `run_inference` and its kin from an action's effects.

*The content brief becomes a step of its own, before the design.* **Not built, and not yet measured in this form.** The
operator, 2026-12-31, after the test on the written files: "Agreed, the content brief as a step of its own is the next
place to go with this". What that test showed (`dev/content_brief/`, 12 samples a model, files judged blind):

| against today | richer files, of the decided pairs (higher is better) | inconsistencies with the design, a sample (lower is better) |
|---|---|---|
| concept written before the design, Qwen 3.8 27B | 7 of 10 | 1.83 against 3.40 |
| the same, gpt-oss-120b | 9 of 11 | 3.17 against 1.75, mostly mechanics |
| brief that is shown the design, both models | 8 of 22 | Qwen 0.70, gpt-oss 2.33 |
| the same in its second wording, both models | 4 of 22 | fewest on both: Qwen 0.20, gpt-oss 0.83 |

So writing the concept first buys richness (16 of 21 pairs), and showing the brief the design gives it away. A third
variant, another frame for the author of the files, was no richer than the plain concept (8 of 23) and is withdrawn.
What is left to solve is that a design drops or contradicts parts of the concept, most on the weaker model. The plan:

1. `write_concept`, a step before `design_initial`, with a typed `failed` of its own. It publishes the concept; the
   mission stores it, and the design's prompt and each data file's author are shown it.
2. The design is asked what it does with each idea of the concept. The design critic (`design_gate_critique`) is shown
   the concept beside the design and holds it to that: an idea is covered, or declined with a reason. It sends back a
   design that is silent on one, within its present number of rounds.
3. `derive_goals` stops calling a model for briefs, and `content_brief` leaves the data shapes. So does the write that
   replaces a goal's text with the brief (ruling on `goals[].description`).

*Measured in S4's checks, on both models:* today against the concept step with the critic, by the harness of the test
above: files judged in pairs for richness, and audited against their design. To keep it: at least 60 % of the decided
pairs, and on gpt-oss no more inconsistencies than today. The critic is the new part, and nothing says yet that it
closes the gap.

**S5. Read views.** Two merges: first the formatters, renderers and projections (21 units, no writes; section 2.10),
then the actions. The `mission.` namespace, and `mission` out of every `context` and `publishes` (82 steps publish it
now). Exit: recorder and declarations agree; no projection unmade or unread. Removes: the context keys `mission`,
`architecture`, `goals`; `load_mission` in 31 action places; dict-shaped missions.

**S6. Writes as operations.** The draft, the ops, then one flow set at a time, `code_core` last. `complete(goal, by)`
and `reopen(goal, by, evidence)`, agreed on 2026-12-31 with "a fairly strict schema", replace 21 ways to change a status
(`GoalRecord.reopen()` of r107 is half of the second). `GOAL_MARKS.md` has the schema, its shape agreed: the three
regression marks become two records and the status follows from them. The trigger operations clear the counters that
name them (section 2.4), and a write that lowers one anywhere else is refused. While it runs, a unit is either on the
draft or on the old object, never both, and the linter lists which. The loop, the archive and the commands use the same
operations: otherwise a whole save from one of them can still erase a step's. Exit: no `save_mission` in an action; a
mission replayed from its operations equals the saved one. Removes: `save_mission` from an action's effects, the
whole-mission write into the document, and the fallback that interprets ops without it.

**S7. Databank and notes.** Expanded below. It depends only on S1a. Deferred to it by the operator on 2026-12-31 ("mark
it and wait"): a worker-pool lane does not pause on a contract error, it books a failed unit and goes on
(`agent/scheduler/worker_pool.py`).

**The order.** By cases caught an hour the ranking is S4 (9 in 3 hours), S7 (14 in 5), S3 (7 in 2.5) and S1a (5 in 2);
by cases caught outright S1a leads. S1a goes first for that and because the rest builds on it. S1b follows because no
later proof holds while outputs are unreliable, and S1c so that every later exit check means more. S2 needs `failure`.
S3 is generated, so it is cheap, and shows the whole table before anything depends on it. S3b must precede S5; S4 does
because it removes calls the views would have to allow for. S6 has most work, most risk, and needs S3's rulings. S7 can
run beside any of them once S1a is in.

### S7 in detail

**Today.** A paper is a row in `databank/papers.jsonl` (the scraper's file) and one in `databank/extraction.jsonl` (the
extractor's). The last row for a paper replaces all earlier ones, whole. A reader gets the two merged.

| | |
|---|---|
| rows in the spectra databank | 118,393 for 18,591 papers, and 35,890 for 7,944 |
| size of `papers.jsonl` | 539 MB; its last rows alone are 82 MB |
| fields | 106 on the papers side, 30 on the extraction side |
| places that book rows | 57: curation 10, acquisition 7, translation 7, duplicates 5, extraction, identity and the oversize cut 4 each, 9 other modules 16 |
| of those, changing single fields | 2, through the two functions made for it |
| tools outside the agent that call the writers | 10 |
| places that read | 62 |

*What "the last row replaces" costs.* Every writer must read the whole row, change it, and append the whole row again.
If it read too early, it puts old values back; if it appends only what changed, it erases the rest. 16,064 rows on the
papers side and 8,058 on the other left a field empty that the row before had set. Some of that is meant; nothing in the
file says which.

*Notes* are records in the mission: 37 places write them (13 in `mission_actions.py`), 20 of them as
`failure_analysis`. The reader for a file searches for its path in the text or tags and shows the newest five; an older
diagnosis is marked "superseded" by position alone.

**The faults it answers.** The citation lane read the databank once, worked through its papers, and appended its old
copies: 11 of 15 pack failure reasons booked that day were erased within minutes (`0835bf35`; the first repair missed
half of it, `2a4f89fc`). Bulk rows with a few fields erased the text path of 195 papers, and seven accepted theses could
never be selected for translation (`0aadf992`). A check found an undeclared save file in every session and said so in a
note tagged with the file; no goal works on such a file, so no reader ever saw it (`0fdde040`).

**The target.**

- *One owner a field.* `databank_fields.cue` lists the 136 fields, each with the stage that writes it: acquire, identify,
  extract, triage, translate, read figures, curate, review by hand. Two fields are shared today (`failure_reason`,
  `language`) and get a ruling. A stage writing another's field raises; today it is dropped in silence.
- *Changes by field.* `book(key, stage, field=value, ...)` appends only what changed. The reader folds the rows of a paper
  in order; `None` clears a field, and says so. No read before a write, so nothing stale to put back (Q17, agreed).
- *A note names its reader and what it replaces.* `for_` is one of a file, a goal, a phase, the operator, or `record`
  (kept, shown to no one); `replaces` is the id of an older note. A writer that names a reader no step serves is a lint
  error.

**The work.** (1) The field table, drafted from the 57 places as `FIELD_RULINGS.md` was. (2) `book` and the folding
reader. (3) Compact both files once to one full row a paper, so that the old rows' erasures are not undone by folding;
keep the originals. (4) Move the 57 places and the 10 tools; delete `append_records` and `append_extraction_records`.
(5) `for_` and `replaces` on the 37 note writers and the readers of notes; delete the search in note text. (6) Lint:
owner, reader, and no booking outside `book`.

**Tests.** The three faults above, as failing tests first. Two stages booking the same paper in either order give the
same row. A stop between two bookings loses neither. For all 18,591 papers the merged view before the compaction equals
the view after it: that runs on the CPU, on a copy, and is the check that matters most.

**A corpus mission to verify it.** On a copy of the pilot databank (35 papers), then on 300 papers copied from the
spectra databank: one round each of acquisition, extraction, translation and curation. Curation runs on both models; the
text recognition lane needs its own model on the 3060. It passes when no booking raises, no field changes that its stage
does not own, and a second run finds nothing to do. About 6 hours. No corpus mission is running, so nothing has to stop.

## 6. What the merged branches did, and what this plan changes in them

The first three are part of r107.

- `fail-on-absence`: its three open sections are settled. S2 replaces the three
  returns it had to make optional (it says so itself) by per-ending lists. A section whose key S1b proves present was
  to change from `absent_means` to `required`. Not done: such a key can still hold an empty text, and `required` would
  fail the step on it. Open for the operator.
- `likely-defects` does part of three stages:
  - of S1a: undeclared results fell from 127 to 106 (55 to 46 action and key pairs), and an evaluator's reply can no
    longer write any key it likes, since its step names the fields. Undeclared reads rise from 133 to 139, as new steps
    share the old report action.
  - of S1b: a flow that finds no mission stops at a `failed` ending that says so. 97 of the 227 unproved `required` keys
    came from there.
  - of S2: a typed cause in three forms, `subflow_error`, `terminal_failure` and a report marked `crashed`. S2 turned the
    first two into one `Failure`; the third is a stored field. Its `blocked` ending, for a gate that could not run, is
    to become `failed` (section 5, S2).
- `output-dry-run`: S1a removes the merge observer it added to `agent/runtime.py`, S1b its directory. Its rule for "a
  return that reports a failure" is a guess from result keys; `failure` replaces it.
- `content-brief-routes` is on the stack as a harness only (`dev/content_brief/`); no route was merged into the flow. S4
  builds the concept step from what it showed.
- The goal admission step (r108) is on the stack: a phase of its own, a ledger of proposals on the mission, and about
  120 more read paths. Its obligations already write goals in one place, which S6 can use as it is.
- The dead fields are deleted and a guard keeps new ones out (`DEAD_FIELDS.md`), so S3 declares nothing that nobody reads.
- Also in r107: projections made for every flow (section 2.10), `GoalRecord.reopen()`, and eight counts and
  markers with fields of their own, most of them read back before from notes or from a list the archive empties
  (`FIELD_RULINGS.md`).

## 7. Not measured

- Which of the 417 absent outputs happen after a failure in served missions: the traces hold keys, not failures.
- The whole suite under the recorder. The README has the command; it needs a quiet window.
- How long both models take once a request's effort is followed, and how far gpt-oss-120b gets beyond two hours.
- Tools that edit `mission.json` directly, and writes nothing has run: 59 of the 222 pairs of unit and written field
  were not seen to change.
- Whether invariants that hold on 29 saved missions, all greenfield, hold on brownfield ones: there is none on disk among
  the tier runs.
- How many of the 24,122 rows that dropped a value did so on purpose.
