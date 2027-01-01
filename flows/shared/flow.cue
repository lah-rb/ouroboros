// flow.cue — Ouroboros Flow Definition Schema v3
//
// Context Contract Architecture. Every flow declares:
//   - context_tier: what level of context it operates at
//   - returns: structured data it produces at termination
//   - projections: typed read models materialized from persistence
//   - completion_gate: how to verify output before commitment
//
// Zero-Jinja flow definitions. All structural data plumbing uses typed
// references resolved by the Python runtime. Prompt templates live in
// separate files, referenced by ID.
//
// Pipeline:
//   .cue → `cue export --out json` → Python loader (ref resolution + prompt assembly)
//
// Design principles:
//   - CUE validates everything it can see (structure, types, graph shape)
//   - Python validates what requires runtime data (context reachability, contracts)
//   - No string-embedded logic — references are typed values, not template syntax
//   - Prompt content is decoupled from flow structure
//   - Context crosses flow boundaries through declared, typed contracts
//   - No scope receives context from more than one tier above it

package ouroboros

import "list"

// ── Context Tier ────────────────────────────────────────────────────
//
// Each flow declares which tier of downward context it operates at.
// The runtime enforces tier boundaries at dispatch time:
//   - A flow at "flow_directive" tier MUST receive a flow_directive input
//   - A flow at "session_task" tier MUST NOT receive mission_objective
//   - Violations are runtime errors (required missing) or warnings (noise present)
//
// Tier hierarchy (each narrows context for the scope below it):
//
//   mission_objective  — Full mission picture. design_and_plan, quality_gate.
//   project_goal       — Which capability to advance. mission_control.
//   flow_directive     — What to do right now. file_ops, interact, diagnose_issue,
//                         project_ops.
//   session_task       — Mechanical execution. run_commands, run_session,
//                         create, rewrite, patch, set_env, research,
//                         prepare_context.

#ContextTier: "mission_objective" | "project_goal" | "flow_directive" | "session_task"

// ── Value References ────────────────────────────────────────────────
//
// Replaces all Jinja2 {{ }} expressions in structural fields (input_map,
// params, tail_call). The Python runtime resolves these at execution time
// against the live input/context/meta namespaces.
//
// Usage in flow definitions:
//
//   // Simple ref — input.mission_id
//   mission_id: {$ref: "input.mission_id"}
//
//   // Ref with default — input.mode | default("fix")
//   mode: {$ref: "input.mode", default: "fix"}
//
//   // Deep path ref — context.dispatch_config.flow
//   flow: {$ref: "context.dispatch_config.flow"}
//
//   // Fallback chain — context.X or context.Y or "literal"
//   observation: {$ref: "context.director_analysis", fallback: [
//       {$ref: "context.dispatch_warning"},
//       "Plan revision needed",
//   ]}
//
//   // Literal value — no ref needed
//   mode: "completion"

#Ref: {
	"$ref": string & =~"^(input|context|meta)\\." // Dotted path into namespace

	// Default value when the referenced key is absent or None.
	// Mutually exclusive with fallback.
	default?: _

	// Ordered fallback chain. Each element is either another #Ref or
	// a literal value. First non-null wins. If all are null, the value
	// is null (or the default of the final #Ref in the chain).
	// Mutually exclusive with default.
	fallback?: [...(#Ref | string | number | bool)]
}

// A bare path reference, without default or fallback: what a turn section's
// `ref` and `template` take (agent/models.py Ref accepts only "$ref").
#PathRef: {
	"$ref": string & =~"^(input|context|meta)\\."
}

// A value in input_map or params: either a literal or a reference.
#Value: #Ref | string | number | bool | [...#Value] | {[string]: _, "$ref"?: _}

// ── Temperature Specification ───────────────────────────────────────

#Temperature: (number & >= 0 & <= 2) | =~"^t\\*[0-9]+(\\.[0-9]+)?$"

// ── Resolver Definitions ────────────────────────────────────────────

#RuleCondition: {
	condition:  string // Python expression evaluated in restricted namespace
	transition: string // Target step name (validated by Python linter)
	// Where the rule takes a failure: the context key it is kept under (a
	// Failure, agent/models.py), for the steps it leads to. Gone again once
	// this step runs anew.
	cause?: string & =~"^[a-z][a-z0-9_]*$"
}

// The one resolver type: ordered rules, the first true condition wins
// (agent/resolvers/rule.py). A choice the model makes goes through a menu
// turn (turn.cue) and its `transitions`, not a resolver.
#Resolver: {
	type:  "rule"
	rules: [#RuleCondition, ...]
}

// Where a flow goes on after a step that could not do its job (a failure the
// action states, a sub-flow that raised or ended `failed`). A rule with a
// condition of its own is asked first; the catch-all never takes a failure.
// Without this, the flow fails too, with the same cause. `because` says what
// the flow does about it from there.
#OnFailed: {
	to:      string & =~"^[a-z][a-z0-9_]*$"
	because: string & !=""
	cause?:  string & =~"^[a-z][a-z0-9_]*$" // as on #RuleCondition
}

// ── Context Requirements ────────────────────────────────────────────

#ContextRequirements: {
	required: [...string] | *[]
	optional: [...string] | *[]
}

// ── Prompt Template Reference ───────────────────────────────────────
//
// Replaces inline prompt: | blocks. The template file lives in
// prompts/<template_id>.md (or .txt — format TBD separately).
//
// The flow definition declares WHAT context the prompt needs.
// The template file defines HOW to format it. This separation means:
//   - CUE validates that declared keys are structurally present
//   - The Python linter cross-references template files against keys
//   - Prompt templates can be versioned and iterated independently

#PromptTemplate: {
	template: string & =~"^[a-z][a-z0-9_/]*$" // Template ID / path

	// Context keys the template will reference. The linter verifies
	// these are declared in the step's context requirements.
	context_keys: [...string] | *[]

	// Input keys the template will reference. The linter verifies
	// these are declared in the flow's input.required or input.optional.
	input_keys: [...string] | *[]

	// Whether the step's output is parsed: "parsed" when the action that
	// reads it parses it (JSON, a code block, marked sections), "free_text"
	// when it is passed on or stored as prose (a charter, a consult, an
	// answer). Required, so every step states it. flow_lint asks a parsed
	// step's prompt for its ✅/❌ output examples (PROMPTING_CONVENTIONS.md
	// §2) and refuses a prompt that two steps declare differently.
	output: "parsed" | "free_text"
}

// ── Flow Returns ────────────────────────────────────────────────────
//
// What a flow hands back: to the step that ran it, which takes nothing else
// of it, and to a tail call's target as `last_result`. `returns` says what
// each value is and where it stands in the flow's context; `ends` says, for
// each status the flow ends with, which of them it brings.
//
// Usage:
//
//   returns: {
//       files_changed: {type: "list",   from: "context.files_changed"}
//       bail_reason:   {type: "string", from: "context.bail_reason"}
//   }
//   ends: {
//       success: {
//           returns: ["files_changed"]
//           may_return: bail_reason: "the edit was made"
//       }
//       bail: returns: ["bail_reason"]
//   }

#ReturnField: {
	type: "string" | "list" | "dict" | "bool" | "int"
	from: string & =~"^context\\."
}

#FlowReturns: {
	[string]: #ReturnField
}

// What one ending brings. A flow that ends there without a value it lists in
// `returns` fails (agent/loader.py assemble_returns, MissingReturnError), and
// flow_lint finds the path. `may_return` has the ones that may be absent, each
// with what its absence means, as in a step's `may_publish`.
#Ending: {
	returns: [...string] | *[]
	may_return?: {[string]: string & !=""}
}

// ── Tail Call ───────────────────────────────────────────────────────
//
// Chains to another flow without nesting. The current flow's context
// is fully released. The runtime assembles `returns` into a structured
// dict and passes it as `last_result` in the tail-call inputs.
//
// result_formatter and result_keys are REMOVED in v3 — replaced by
// the flow-level `returns` declaration.

#TailCall: {
	flow:      string | #Ref               // Static name or dynamic ref
	input_map: {[string]: _}              // Mapped values for the target flow
	// For a dynamic ref: every flow it may name, each with what that flow
	// takes beyond the input_map. A flow refuses an input it does not
	// declare, so what only one of them takes cannot stand in the
	// input_map; a name that is not listed fails the cycle.
	targets?: {[string]: {[string]: _}}
	delay?:    number & >= 0               // Seconds before dispatch
}

// ── Reasoning effort ────────────────────────────────────────────────
//
// How much reasoning an inference step asks for: one integer on a 0–100
// line (2026-12-04, dev/effort_line/DESIGN.md), replacing the named levels
// low/medium/high/xhigh. The step states its INTENT; the serving model's
// format decides what each number changes — LLMVP fits the request to the
// format's nearest native setting (ties go to the higher one), or serves it
// natively where the model takes a range (DeepSeek-V4.1: effort 1–100).
//
//   0    no thinking, wherever the model can switch it off (menu picks,
//        enumerations, observation, condense — work where CoT is waste)
//   10   the shallowest thinking the model offers
//   50   moderate deliberation (planning, charters, reflection)
//   75   deep deliberation (code generation, verdicts, critiques)
//   100  the model's most (singular, highest-consequence turns)
//
// Unset = nothing requested: the serving config's default_effort applies,
// which is NOT neutral and differs per config (0 where a config sets none;
// gemma-4-31b rests at 100). Until 2026-12-04 an unset level meant the
// family's lowest on every per_request config.
// The migration from levels used LLMVP's fixed table — low 10, medium 50,
// high 75, xhigh 100 — except where low was chosen to mean "do not think"
// (those steps ask 0). Each step's choice is listed for review in
// dev/effort_line/questions/agent.md. Policy record behind the per-step
// values: dev/REASONING_DEPTH_POLICY_2026-08-16.md.
#Effort: int & >=0 & <=100

// ── Routing lean ────────────────────────────────────────────────────
//
// For a streamed mixture-of-experts model alone (2026-12-25, agent/lean.py):
// by how many logits its router favours the experts already loaded. 0 is the
// model's own routing, a higher one is faster and further from it, "resident"
// never loads an expert. A step states one to step back from the serving
// config's for confidence, or to go beyond it for speed. Unset = the config's.
// LLMVP refuses one above the config's model.moe_stream_lean_max, so a flow
// that states one runs on streamed configs that allow it, and on any model that
// is not streamed (its routing is exact). No shipped flow states one.
#Lean: (number & >=0) | "resident"

// ── Pre-compute formatters ──────────────────────────────────────────
//
// A step's pre_compute entries run registered Python formatters before
// its prompt renders: each reads its params (literals or $refs into
// input/context), returns a string, and the runtime injects it into the
// step's context under output_key, where the prompt references it as
// {context.<output_key>}. The registry is PRE_COMPUTE_FORMATTERS in
// agent/formatters.py, plus the projection renderers (agent/renderers.py).

#PreComputeStep: {
	formatter:  string & =~"^[a-z][a-z0-9_]*$" // Registered function name
	output_key: string & =~"^[a-z][a-z0-9_]*$" // Key injected into context
	params:     {[string]: _} | *{}            // Arguments to the formatter
}

// ── Step Definition ─────────────────────────────────────────────────

// A step's action: "inference", "flow" and "parallel" are executed by the
// runtime itself; any other name is a registered action
// (agent/actions/registry.py), "noop" included.
#ActionType: string

// ── The mission ─────────────────────────────────────────────────────
//
// What a step reads and writes of the mission: every field of its records, by
// path from the mission (`goals[].{id,status}` is two fields of every goal).
// A step does not say it: its action and its formatters do, each once, in
// mission_units.cue, which is written from their source and held to it by the
// linter. A `$ref` into the mission names its path by itself.

#MissionUse: {
	reads: [...string] | *[]
	writes: {[string]: [#MissionWrite, ...#MissionWrite]} | *{}
}

mission_units: [string]: #MissionUse

// What a write does to the field (agent/mission_scan.py KINDS).
#MissionWrite: "set" | "raise" | "lower" | "append" | "remove" | "change" | "replace" | "clear"

#StepDefinition: {
	action:      #ActionType
	description: string | *""

	// Context scoping — what this step sees from the accumulator
	context: #ContextRequirements | *{required: [], optional: []}

	// Static parameters — values are literals or typed refs.
	// Accepts any JSON-compatible value; Python validates $ref resolution at runtime.
	params: {[string]: _} | *{}

	// What the step reads and writes of the mission, shown here.
	mission?: #MissionUse
	let _runs = [action, if pre_compute != _|_ for p in pre_compute {p.formatter}]
	let _uses = [for u in _runs if mission_units[u] != _|_ {mission_units[u]}]
	if len(_uses) > 0 {
		let _read = {for u in _uses for p in u.reads {(p): true}}
		mission: {
			reads: [for p, _ in _read {p}]
			writes: {for u in _uses {u.writes}}
		}
	}

	// Prompt template reference (replaces inline prompt blocks)
	// Required when action == "inference" and `turn` is not set.
	prompt_template?: #PromptTemplate

	// Size context keys a prompt_template renders against the serving
	// model's window before rendering (agent/context_fit.py). "tail":
	// whole if it fits beside the rest of the prompt, else the most recent
	// part with a marker (one-shot judges have no tool to drill with).
	// "index": whole within the per-read share, else saved under
	// .agent/outputs and shown as a line index. Unset keys render whole.
	fit?: {[string]: "tail" | "index"}

	// Turn declaration — the turn-based inference-step format (rendered
	// by agent/turn_renderer.py). When present, replaces prompt_template
	// + config + resolver for inference steps. See turn.cue for #Turn.
	//
	// An inference step without a turn needs a `prompt_template`. A step
	// with a custom action may also carry a turn: the action renders and
	// drives it (patch's rewrite_symbol, capture_bail_reason), and its
	// resolver routes.
	turn?: #Turn

	// Pre-compute steps — registered Python formatters run before the
	// prompt renders (see #PreComputeStep).
	pre_compute?: [...#PreComputeStep]

	// Generation config overrides
	config: {
		temperature?: #Temperature
		max_tokens?:  int & > 0
		// How much reasoning the step asks for — see #Effort. Read from the
		// step's config on prompt_template steps; a TURN step's effort lives
		// in turn.config (a step-level one beside a turn is refused, below).
		effort?: #Effort
		// The routing lean of a streamed model — see #Lean. Beside `effort`,
		// under the same rule: a TURN step's lives in turn.config.
		lean?: #Lean
		// The named levels are retired (2026-12-04): a leftover
		// `reasoning: "high"` fails here instead of silently serving the
		// default. Migrate it to `effort` by the #Effort table.
		reasoning?: _|_
		// LLMVP registry model for THIS step (multi-model Phase 4): a
		// remote provider entry (boss consult) or the active local
		// config. Model-routed steps run stateless — no session, no
		// reasoning head-swap (both are resident-local machinery), and the
		// runtime sends no effort on them.
		model?: string
		[string]: _
	} | *{}

	// Transition logic
	resolver?: #Resolver

	// Where a failure of this step goes on. Every step that runs a sub-flow
	// has it, or a rule that names the failure (flow_lint).
	on_failed?: #OnFailed

	// Context keys this step adds to the accumulator, every time it does not
	// fail. None is no value; an empty text or list is one.
	publishes: [...string] | *[]

	// The ones that may be absent though the step did its job, each with what
	// its absence means, in the words a section uses for absent_means
	// (turn.cue). In one list or the other, never in both.
	may_publish?: {[string]: string & !=""}

	// A flow ends at a terminal step or at a tail call, and says how: the
	// status. "failed" means only that the flow could not do its job, and the
	// runtime gives it a cause; a verdict ("rejected", "blocked") has a name
	// of its own. What takes `last_status` gets the status of the flow that
	// called it.
	terminal: bool | *false
	status?:  string & !=""

	// Tail call — chains to another flow without nesting
	tail_call?: #TailCall

	// Sub-flow invocation (action == "flow")
	flow?:      string
	input_map?: {[string]: _}

	// Parallel child flows (action == "parallel"): each branch runs as a
	// concurrent sub-flow under a bounded gather. Children are stateless
	// (session keys stripped) and run behind ChildEffects: whole-document
	// mission writes RAISE, push_note rewrites to a mission op, traces
	// carry the branch name. Merging results is the parent's job.
	branches?: [...{
		flow:       string
		input_map?: {[string]: _}
	}]
	max_parallel?: int & >0

	// ── Cross-field constraints ──────────────────────────────────

	// Every ending declares a status
	if terminal == true {
		status: string
	}
	if tail_call != _|_ {
		status: string
	}

	// Inference steps need either a legacy prompt_template OR a turn.
	// Exactly one of these carries the render spec; the other is absent.
	// The turn-based form is the migration target (see turn.cue).
	if action == "inference" {
		if turn == _|_ {
			prompt_template: #PromptTemplate
		}
	}

	// Flow steps must name their target flow
	if action == "flow" {
		flow: string
	}

	// Parallel steps must declare their branches
	if action == "parallel" {
		branches: [...{flow: string, input_map?: {[string]: _}}] & [_, ...]
	}

	// Non-terminal steps need a resolver unless:
	//   - they tail-call (noop + tail_call is the standard routing pattern)
	//   - they are runtime-owned turn steps (turn + action "inference"):
	//     turn.transitions routes them. A turn step with a custom action
	//     (the action drives the turn itself) routes through its resolver.
	if terminal == false && tail_call == _|_ && (turn == _|_ || action != "inference") {
		resolver: #Resolver
	}

	// A runtime-owned turn step never consults a resolver.
	if turn != _|_ && action == "inference" {
		resolver?: _|_
	}

	// A turn step states its effort and its lean in turn.config, where the
	// runtime reads them; a step-level one beside a turn is refused.
	if turn != _|_ {
		config: effort?: _|_
		config: lean?:   _|_
	}
}

// ── Flow Definition ─────────────────────────────────────────────────

#FlowInput: {
	required: [...string] | *[]
	optional: [...string] | *[]
}

#FlowDefaults: {
	config: {
		temperature?: #Temperature
		max_tokens?:  int & > 0
		effort?:      #Effort // the floor turn steps merge under turn.config
		lean?:        #Lean
		reasoning?:   _|_     // retired 2026-12-04: use effort
		[string]:     _
	} | *{}
}

// ── State Projections ──────────────────────────────────────────
//
// A projection is a typed, purpose-built view of persistence state.
// Flows declare which projections they need. The runtime materializes
// them from MissionState before flow execution begins.
//
// Unlike state_reads (removed — was documentation-only), projections are:
//   1. Typed — CUE validates the shape at compile time
//   2. Materialized — Python computes them from source state
//   3. Contracted — consuming flow and materializer agree on shape
//   4. Auditable — runtime logs what was projected and when

#ProjectionSchema: {
	// Python materializer function name (registered in projections.py)
	materializer: string & =~"^[a-z][a-z0-9_]*$"

	// Parameters the materializer needs — resolved from dispatch context.
	// Uses same $ref resolution as input_map.
	params: {[string]: _} | *{}

	// Whether this projection must succeed for the flow to execute.
	required: bool | *true

	// What the materializer reads of the mission, shown here (#MissionUse).
	mission?: #MissionUse
	if mission_units[materializer] != _|_ {
		mission: mission_units[materializer]
	}
}

// A drain flow's lane shape: how the worker pool runs it as a lane
// (agent/scheduler/fleet.py builds the fleet's lanes from it). Which hosts
// run how many lanes of it is the mission's fleet block, not the flow's.
#Lane: {
	// The fleet's name for the drain (config.fleet lanes.<drain>).
	drain: string & =~"^[a-z][a-z0-9_]*$"
	// The local pool its local lanes are admitted on; a network drain runs
	// on the network host only.
	pool: "text" | "vision" | "ocr" | "network"
	// Idle backoff between rounds that found no work, local and remote lanes.
	local_backoff_s:  number & >0 | *20
	remote_backoff_s: number & >0 | *60
	// A local lane's admission KV estimate and seats (0: admitted on the
	// pool alone); dynamic_kv: the lane resizes its claim to the work.
	est_kv:     int & >=0 | *0
	seats:      int & >=0 | *0
	dynamic_kv: bool | *false
	// An intake lane: it brings new papers into the databank, and
	// agent/intake_control.py opens and closes it by the milestones.
	intake: bool | *false
	// A balanced drain declares `balance`: the balancer staffs its lanes for
	// the queues it names (agent/scheduler/balancer.py reads them here,
	// through agent/flow_facts.py), and the flow returns `work_units`, the
	// int its round summary books: what the round moved, in the balancer's
	// unit for the drain. The worker pool records that return as the round's
	// work; a round that books none (a decline) records 0, and so does every
	// drain that is not balanced. `balanced` follows `balance` (it is not
	// written by hand); a balanced lane without the return, or the return
	// without a balanced lane, does not compile (agent/models.py
	// FlowDefinition).
	balance?: #LaneBalance
	balanced: bool | *false
	if balance != _|_ {balanced: true}
	if balance == _|_ {balanced: false}
}

// A balanced drain's place in the balancer.
#LaneBalance: {
	// The queues its lanes serve, in the balancer's names (balancer.UNITS);
	// the first is the drain's single-queue view (min_batch, the rate rows).
	queues: [string, ...string]
	// Its place in the balancer's drain order, 1 first, one drain per place
	// (agent/flow_facts.py drain_queues refuses a shared place). The order
	// is the options' order, and the allocator breaks a tie between options
	// of equal rate by it (max() keeps the first).
	order: int & >=1
}

#FlowDefinition: {
	flow:        string & =~"^[a-z][a-z0-9_]*$"
	version:     int & >= 1
	description: string | *""

	// What the flow does for the mission, as the readers of goal reports,
	// notes and history commits ask it (agent/flow_facts.py flow_role):
	//   edit        writes code into the workspace (file_ops and its writers)
	//   environment provisions the project's tooling and dependencies
	//   play_test   runs the product and judges the behaviour
	//   diagnose    investigates a failure and proposes the fix
	//   build       creates planned files in bulk (the structural batches)
	// A flow none of them describes has no role.
	role?: "edit" | "environment" | "play_test" | "diagnose" | "build"

	// The step ceiling when the flow runs as a sub-flow or a parallel
	// branch: a runaway backstop, set far above any real run. A flow whose
	// length the model bounds (an exploration session) raises it.
	max_steps: int & >=1 | *200

	lane?: #Lane

	// ── Context Contract ────────────────────────────────────────
	//
	// context_tier: What level of downward context this flow operates at.
	// returns, ends: What it hands back, for each way it ends.
	// projections: Typed read models materialized from MissionState.
	//
	// Together these form the flow's contract: what it receives, what
	// it loads, and what it hands back.

	context_tier: #ContextTier
	returns:      #FlowReturns

	// Every status the flow ends with. "failed" is listed only where it brings
	// something; its cause needs no return (Failure, agent/models.py).
	ends: {[string]: #Ending}

	// Projections this flow consumes from persistence state.
	// Each key becomes a flow input, built by execute_flow before the first
	// step however the flow is entered (agent/projections.py
	// build_projections); no caller passes one.
	projections: {[string]: #ProjectionSchema} | *{}

	input:    #FlowInput    | *{required: [], optional: []}
	defaults: #FlowDefaults | *{config: {}}

	steps: {[string]: #StepDefinition}
	// The entry step must be one of the declared steps: a name that is not a
	// key of `steps` fails unification ("conflicting values").
	entry: or([for k, _ in steps {k}])

	// ── Context Tier Constraints ────────────────────────────────
	//
	// CUE states one tier rule on input declarations: a flow_directive
	// tier flow must list flow_directive in input.required. At tail calls
	// the agent loop (agent/loop.py) logs a warning when a flow_directive
	// flow receives no flow_directive, or a session_task flow receives
	// mission_objective.

	if context_tier == "flow_directive" {
		input: required: list.Contains("flow_directive")
	}
}

// ── Step Templates (CUE Native Unification) ─────────────────────────
//
// Templates are CUE definitions that steps unify with directly.
// No separate registry, no runtime expansion, no `use:` indirection.
//
// Example:
//
//   steps: {
//       gather_context: #StepDefinition & _templates.gather_project_context & {
//           resolver: {type: "rule", rules: [{condition: "true", transition: "next"}]}
//       }
//   }
//
// Templates live in _templates (hidden — not exported, not checked for
// completeness). Each template is an open struct that provides action,
// description, context, flow/input_map, and publishes. The consuming
// step provides resolver and any param overrides. CUE validates the
// merged result against #StepDefinition automatically.
