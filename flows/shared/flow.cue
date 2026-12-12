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
//   last_status: "success"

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
}

#LLMMenuOption: {
	description: string
	target?:     string
	terminal:    bool | *false
	status?:     string
	if terminal == true {
		status: string
	}
}

#Resolver: #RuleResolver | #LLMMenuResolver

#RuleResolver: {
	type:  "rule"
	rules: [#RuleCondition, ...]
}

#LLMMenuResolver: {
	type:                "llm_menu"
	prompt?:             string
	options:             {[string]: #LLMMenuOption}
	options_from?:       string
	include_step_output: bool | *false
	default_transition?: string

	// Menu mode:
	//   "route"  (default) — the chosen option key determines the transition
	//                        target. Option keys are step names or have explicit
	//                        'target' fields.
	//   "select" — the choice is a data value published via publish_selection.
	//              Transition always goes to default_transition regardless of
	//              which option was chosen. Use for dynamic menus where option
	//              keys are filenames, goal IDs, or other non-step data.
	mode: *"route" | "select"

	// When set, the selected option's key is published to the context
	// accumulator under this name. Enables a single downstream step to
	// read the selection as data rather than needing N transition targets.
	publish_selection?: string & =~"^[a-z][a-z0-9_]*$"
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
}

// ── Flow Returns ────────────────────────────────────────────────────
//
// Structured data a flow produces at termination. Replaces the
// result_formatter + result_keys mechanism with typed declarations.
//
// At terminal steps, the runtime:
//   1. Reads the flow's returns declaration
//   2. Resolves each field's `from` path against the accumulator
//   3. Validates required fields are present
//   4. Packages as a structured dict
//   5. Passes to the tail-call as `last_result` (replacing formatted strings)
//
// The director's prompt template formats the structured dict for display.
// CUE checks only that `from` starts with input. or context.; a required
// field that resolves to None is logged at the terminal step
// (agent/loader.py assemble_returns).
//
// Usage:
//
//   returns: {
//       target_file:  {type: "string", from: "input.target_file_path"}
//       files_changed:{type: "list",   from: "context.files_changed", optional: true}
//   }

#ReturnField: {
	type:     "string" | "list" | "dict" | "bool" | "int"
	from:     string & =~"^(input|context)\\."  // Resolution path
	optional: bool | *false
}

#FlowReturns: {
	[string]: #ReturnField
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

#StepDefinition: {
	action:      #ActionType
	description: string | *""

	// Context scoping — what this step sees from the accumulator
	context: #ContextRequirements | *{required: [], optional: []}

	// Static parameters — values are literals or typed refs.
	// Accepts any JSON-compatible value; Python validates $ref resolution at runtime.
	params: {[string]: _} | *{}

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

	// Parameter schema — carried from templates for documentation/validation
	param_schema?: {[string]: #ParamSchemaEntry}

	// Generation config overrides
	config: {
		temperature?: #Temperature
		max_tokens?:  int & > 0
		// How much reasoning the step asks for — see #Effort. Read from the
		// step's config on prompt_template steps; a TURN step's effort lives
		// in turn.config (a step-level one beside a turn is refused, below).
		effort?: #Effort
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

	// Context keys this step adds to the accumulator
	publishes: [...string] | *[]

	// Declared side effects
	effects: [...string] | *[]

	// Terminal step config
	terminal: bool | *false
	status?:  string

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

	// Terminal steps must declare a status
	if terminal == true {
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

	// A turn step states its effort in turn.config, where the runtime reads
	// it; a step-level effort beside a turn is refused.
	if turn != _|_ {
		config: effort?: _|_
	}
}

// ── Flow Persona ───────────────────────────────────────────────────
//
// Optional persona declarations for cross-flow awareness.
//
//   flow_persona:    This flow's role description, injected as ---ACT AS---
//                    in prompts that declare it. Defined in personas.cue.
//   known_personas:  List of peer flow names whose personas are injected
//                    as ---PEERS--- so this flow can reason about them.
//
// Not every flow needs a persona. Session-task tier flows that do
// mechanical execution (create, patch, rewrite, run_commands) operate
// with the soul + step prompt alone.

#FlowPersona: string  // PList-style persona text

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
		reasoning?:   _|_     // retired 2026-12-04: use effort
		[string]:     _
	} | *{}
}

#OverflowConfig: {
	strategy: "split" | "reorganize" | "summarize" | *"split"
	fallback: "reorganize" | "summarize" | "abort" | *"reorganize"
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
}

#FlowDefinition: {
	flow:        string & =~"^[a-z][a-z0-9_]*$"
	version:     int & >= 1
	description: string | *""

	// ── Context Contract ────────────────────────────────────────
	//
	// context_tier: What level of downward context this flow operates at.
	// returns: Structured data produced at termination.
	// projections: Typed read models materialized from MissionState.
	//
	// Together these form the flow's contract: what it receives, what
	// it loads, and what it hands back.

	context_tier: #ContextTier
	returns:      #FlowReturns

	// Projections this flow consumes from persistence state.
	// Each key becomes a flow input, materialized by the runtime.
	projections: {[string]: #ProjectionSchema} | *{}

	input:    #FlowInput    | *{required: [], optional: []}
	defaults: #FlowDefaults | *{config: {}}

	// ── Persona Declarations ───────────────────────────────────
	//
	// flow_persona: This flow's role, from _personas in personas.cue.
	//   Injected into prompts as ---ACT AS--- block.
	// known_personas: Peer flows this flow needs awareness of.
	//   Injected into prompts as ---PEERS--- block.
	//   Each name must have a corresponding entry in _personas.

	flow_persona?:   #FlowPersona
	known_personas?: [...string]

	steps: {[string]: #StepDefinition}
	// The entry step must be one of the declared steps: a name that is not a
	// key of `steps` fails unification ("conflicting values").
	entry: or([for k, _ in steps {k}])

	overflow: #OverflowConfig | *{strategy: "split", fallback: "reorganize"}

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
//           params: context_budget: 10
//           resolver: {type: "rule", rules: [{condition: "true", transition: "next"}]}
//       }
//   }
//
// Templates live in _templates (hidden — not exported, not checked for
// completeness). Each template is an open struct that provides action,
// description, context, flow/input_map, and publishes. The consuming
// step provides resolver and any param overrides. CUE validates the
// merged result against #StepDefinition automatically.

#ParamSchemaEntry: {
	type: "string" | "integer" | "float" | "boolean" | "list" | "dict"
	required:    bool | *false
	default?:    _
	description: string | *""
	enum?:       [...string]
	pattern?:    string
	min?:        number
	max?:        number
	items?:      {[string]: _}
	min_items?:  int
	max_items?:  int
}
