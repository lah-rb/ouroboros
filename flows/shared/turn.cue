// turn.cue — Ouroboros Turn Schema
//
// A turn is a single inference call. This file declares the primitive
// types that describe turns: what shape of response is expected, how
// the prompt is composed, what options are available (for menu
// shapes), and where each possible outcome routes.
//
// The turn schema replaces the split between `prompt_template`,
// `config`, and a resolver on inference `#StepDefinition`s.
// Non-inference steps (noop, flow, terminal) are unaffected and
// continue using the existing `#Resolver` field on `#StepDefinition`.
//
// Design principles:
//   - One schema for every inference call in the project (menu, document,
//     code, and prose are all `#Turn`s with different response shapes)
//   - Mode banners (=== SHAPE ===) prime the model's expected environment
//     so KV-cache drift across shape transitions is loud, not silent
//   - Dynamic option sources have three distinct patterns, each with a
//     clear audit story
//   - Empty responses are routed to a mandatory `no_answer` transition,
//     distinct from `default`. The "silent empty → first matching rule"
//     failure mode is structurally impossible
//
// Related documents:
//   Design lineage: the turn-schema proposal docs (2026-06, retired with
//   the dev cleanup — the schema below is now the authority).
//     effect-sourced read views (future fourth sourcing pattern)
//
// Pipeline:
//   .cue → `cue export --out json` → Python loader → renderer
//   Renderer: agent/turn_renderer.py

package ouroboros

// ══════════════════════════════════════════════════════════════════════
// Response shapes
// ══════════════════════════════════════════════════════════════════════
//
// Every inference turn falls into exactly one shape. The shape
// determines the expected envelope, how the response is parsed, and what
// retry semantics apply.
// The #Turn disjunction at the end of this file lists the shapes, each
// paired with its response contract:
//
//   menu_single    one choice from a list; reply {"choice": "key"}
//   menu_compound  a choice plus one string argument;
//                  reply {"choice": "key", "<arg_name>": "value"}
//   json_document  structured JSON matching a registered schema
//   code           code inside a required markdown fence
//   prose          free-form text; no envelope, no parsing

// ══════════════════════════════════════════════════════════════════════
// Mode banner
// ══════════════════════════════════════════════════════════════════════
//
// The === BANNER === line at the top of every rendered prompt that
// primes the model's expected environment. Banners are derived from
// response_shape by default (per the table below). A turn may override
// mode_banner explicitly, but that override is treated as a feature for
// piloting new response shapes — not a general customization knob.
//
// Banner catalog:
//   menu_single    → "=== MENU CHOICE ==="
//   menu_compound  → "=== MENU + ARGUMENT ==="
//   json_document  → "=== JSON DOCUMENT ==="
//   code           → "=== CODE EDITOR ==="
//   prose          → "=== WRITING ==="

#StandardBanner:
	"=== MENU CHOICE ===" |
	"=== MENU + ARGUMENT ===" |
	"=== JSON DOCUMENT ===" |
	"=== CODE EDITOR ===" |
	"=== WRITING ==="

// A custom banner for pilot shapes. Must match the triple-equals
// convention so parsing and priming work consistently.
#CustomBanner: =~"^=== [A-Z][A-Z0-9 +]*[A-Z0-9] ===$"

#ModeBanner: #StandardBanner | #CustomBanner

// ══════════════════════════════════════════════════════════════════════
// Prompt sections
// ══════════════════════════════════════════════════════════════════════
//
// Sections are the building blocks of a rendered prompt. The renderer
// emits them in DECLARATION order, after the mode banner. The
// conventional order, which turns follow so the model sees the same
// structure every call, is:
//
//     role → problem → evidence → context_files → target_entity →
//     dependencies → prior_attempts → observations → raw →
//     instruction → options → envelope
//
// How sections render (blank-line separated):
//   - `options` and `envelope` are produced by the renderer from the
//     response contract (the menu's options; the shape's response
//     declaration)
//   - every other type renders its content (ref / template / literal),
//     under `## <title>` when `title` is set; a `role` template carries
//     the ---ACT AS--- / ---PEERS--- convention in its own text
//
// FAIL ON ABSENCE (operator, 2026-12). Every section declares exactly
// one of:
//   required: true      an empty or missing value fails the step before the
//                       model is asked, with an error naming the flow, the
//                       step, the section and the key (agent/errors.py
//                       MissingSectionError). For a value the turn cannot do
//                       its job without.
//   absent_means: "…"   the section is left out when empty, and the text says
//                       why the prompt is sound without it: the contract's
//                       record, never shown to the model. One that begins
//                       "UNDECIDED:" says what would settle it, and flow_lint
//                       warns until it is.
// There is no default: agent/models.py section_absence_fault refuses a
// section with neither or both, at compile, at load and in lint. An empty
// section used to be dropped with no word unless it was marked, and 1 of 263
// was.
// A template's own {placeholders} are not covered: one that resolves to
// nothing leaves a hole in a section that still renders.

#SectionType:
	"role" | // ---ACT AS--- / ---PEERS--- priming blocks
	"problem" | // What went wrong / what was asked / what the goal is
	"evidence" | // Terminal output, error traces, test results
	"context_files" | // Project file listing, architecture overview
	"target_entity" | // The specific entity under consideration — file, symbol, or similar
	"dependencies" | // Imports, dependency signatures
	"prior_attempts" | // Path A: current goal's in-flight fix chain
	"observations" | // Path B: projection-sourced mission journal notes
	"instruction" | // The actual ask — always present
	"options" | // Menu choices — menu shapes only
	"envelope" | // Response-shape declaration — always present
	"raw" // Escape hatch: an arbitrary template partial rendered inline.
	// Use sparingly.

// A section declaration. Exactly one of `ref` / `template` / `literal`
// is required for content-bearing section types (everything except
// `options` and `envelope`, which the renderer produces).
#Section: {
	type: #SectionType

	// Content source — exactly one of these for content-bearing types.
	// A section ref is a bare path: no default or fallback.
	ref?:      #PathRef
	template?: string | #PathRef
	literal?:  string

	// Optional header: the section renders as `## <title>` above its
	// content. Omitted, the content renders without a header.
	title?: string

	// What an empty value is — exactly one of the two (see above).
	required?:     true
	absent_means?: string & !=""

	// The placeholders of its text that may have no value, by their path
	// ("context.k", "input.k"), each with what that means, in the words of
	// absent_means. They render as nothing. Any other placeholder without a
	// value fails the step; an empty text is a value.
	may_lack?: {[=~"^(context|input)\\."]: string & !=""}

	// "tail": fit this section to the serving model's window at render
	// time — the runtime measures the rest of the prompt, reserves the
	// output, keeps the most recent part of this content that fits, and
	// marks what it left out. Only for a ref to a top-level key: the
	// runtime writes the fitted text back into that slot.
	fit?: "tail" | "index"

	// Renderer-produced sections must not declare content sources.
	if type == "options" || type == "envelope" {
		ref?:      _|_
		template?: _|_
		literal?:  _|_
		may_lack?: _|_
		fit?:      _|_
	}

	// A fitted section is always ref-sourced.
	if fit != _|_ {
		ref:       #PathRef
		template?: _|_
		literal?:  _|_
	}
}

// ══════════════════════════════════════════════════════════════════════
// Option definitions
// ══════════════════════════════════════════════════════════════════════
//
// Options power menu_single and menu_compound turns. Each option has a
// key (shown to the model as the value to emit in `{"choice": "..."}`)
// and a human-readable description. Where a choice leads is the turn's
// `transitions.options` (see Transitions below).
//
// Compound options declare a single named argument. At most one arg
// per option; the arg is a string at the menu level (consumer parses
// however it needs to).
//
// An argument is required unless it declares `optional: true`. A reply
// that leaves a required argument out is rejected and asked again; one
// that leaves an optional argument out reads as the empty string for
// that turn (never as an earlier turn's value).

#OptionArg: {
	name:        string & =~"^[a-z][a-z0-9_]*$"
	description: string
	optional?:   bool
}

#MenuOption: {
	// `key` is the JSON value the model emits: lowercase snake_case
	// (a leading underscore is allowed).
	key: string & =~"^[a-z_][a-z0-9_]*$"

	description: string

	// For menu_compound turns: the argument the option collects.
	// Omitted for options that don't carry data.
	arg?: #OptionArg
}

// ══════════════════════════════════════════════════════════════════════
// Option sourcing
// ══════════════════════════════════════════════════════════════════════
//
// Dynamic options come from one of three sources. The source is
// declared, not inferred.
//
//   embedded    — Options listed inline in the turn definition.
//                 Use for fixed small option sets.
//
//   context     — Options come from a context key published by an
//                 earlier step. The key holds a list of
//                 {key, description} dicts. Use for session-scoped or
//                 task-scoped dynamic options (symbols in the current
//                 edit session, etc.).
//
//   projection  — Options come from a named projection slot, which
//                 produces {key, description} dicts. Use for
//                 mission-scoped dynamic options (project files, goal
//                 IDs, etc.).
//
// Future: when the observations system lands, a fourth source value
// `observation` will extend this union. No other schema changes needed.

#OptionSource: {
	source: "embedded" | "context" | "projection"

	if source == "context" {
		context_key: string & =~"^[a-z][a-z0-9_]*$"
	}

	if source == "projection" {
		projection: string & =~"^[a-z][a-z0-9_]*$"
	}
}

// ══════════════════════════════════════════════════════════════════════
// Response contract
// ══════════════════════════════════════════════════════════════════════
//
// The declared shape of the response. Varies by response_shape:
//   menu_single / menu_compound → options (embedded and/or sourced)
//   json_document                → a schema reference (schema_id)
//   code                         → language tag for the fence
//   prose                        → empty; prose has no declared shape

#MenuResponse: close({
	// Inline options — used when source is "embedded", or to add fixed
	// options after the dynamic ones from another source.
	options?: {[string]: #MenuOption}

	// Dynamic option source (for non-embedded options).
	options_from?: #OptionSource

	// For menu turns: the key published to the context accumulator so
	// downstream steps can read the selection as data. Required when
	// the turn's transitions don't branch on every possible option
	// (i.e., when the default transition covers "any of these").
	publish_selection?: string & =~"^[a-z][a-z0-9_]*$"

	// A menu reply is a pick with at most a short argument, so it has a
	// limit (operator, 2026-12-14): every menu turn states its
	// `config: max_tokens`, set well above the longest reply seen, since
	// the reasoning's length varies; flow_lint refuses a menu turn that
	// states none. A file's text is never a menu argument: the option
	// names the file and a following `code` turn gives its text (operator,
	// 2026-12-14: "split the menu and the file"; escalate's propose_fix,
	// run_session's write_file). A reply cut at the limit is resent once
	// with a note saying so; a second cut takes no_answer
	// (agent/runtime.py _execute_turn_inference).
})

#JsonDocumentResponse: close({
	// A schema-id reference into the schema registry. Referencing by id
	// keeps shared shapes (e.g. the action envelope schema) DRY across
	// turns that produce the same structure.
	schema_id: string & =~"^[a-z][a-z0-9_]*$"
})

#CodeResponse: close({
	// The fence language tag. Rendered as ```<language> in the
	// instruction. Empty string permitted for language-agnostic
	// fences (rare).
	language: string & =~"^[a-z0-9_+-]*$"

	// What the model is expected to produce inside the fence:
	//   "file"   — a complete file with a `# === FILE: <path> ===`
	//              marker. Default; matches the create/rewrite flows
	//              where the entire file is output and written to
	//              disk.
	//   "symbol" — a single symbol body (function / class definition).
	//              Used by patch.rewrite_symbol where the splicer
	//              places the output at AST-computed byte offsets.
	//              The FILE-marker envelope is wrong for this case —
	//              the 76d trace showed 6 class-vs-function retries
	//              (~26% of symbol rewrites) traceable to the model
	//              seeing the full-file envelope and mis-inferring
	//              that surrounding scaffolding was expected.
	scope?: "file" | "symbol"
})

#ProseResponse: close({
	// Intentionally empty. Reserved for future extension (e.g. a
	// length hint or tone marker if a use case emerges).
})

// Note: there is deliberately NO `#ResponseContract` disjunction type.
// Earlier drafts declared `#ResponseContract: #MenuResponse | ...` and
// used it as `#Turn.response`'s baseline, but CUE's unification runs
// the narrower conditional constraint against the wider union, which
// re-opens the closed disjuncts and lets mismatched fields pass. The
// fix is the `response: _` baseline in `#Turn` combined with the
// shape-specific `if` branches below — each branch is a closed struct
// that actually rejects foreign fields. See the comment block on
// `#Turn.response` for details.

// ══════════════════════════════════════════════════════════════════════
// Transitions
// ══════════════════════════════════════════════════════════════════════
//
// Every turn declares three transitions:
//
//   default    — Where to go when the response parses cleanly but the
//                choice has no entry in `options` (for menus), or when
//                the response was non-empty for non-menu shapes.
//
//   no_answer  — Where to go when the response is empty (zero tokens,
//                or tokens but all FSM-stripped) OR when retries are
//                exhausted after parse failures. Always declared, so an
//                empty reply has an explicit route (the silent-empty-
//                resolves-to-first-rule failure of the 892 trace); it may
//                name the same step as default.
//
//   options    — For menu shapes: per-option-key transition targets.
//                Option keys without an entry fall back to `default`.
//
// Resolution order (at runtime):
//   1. Response is empty, or parse failed and retries are exhausted
//      → no_answer
//   2. Menu shape, choice has an entry in `options` → that step
//   3. Otherwise → default

#TurnTransitions: {
	default:   string
	no_answer: string
	options?: {[string]: string}
}

// ══════════════════════════════════════════════════════════════════════
// Turn
// ══════════════════════════════════════════════════════════════════════
//
// The top-level primitive. A `#Turn` is attached to an inference
// `#StepDefinition` via the `turn?:` field (see flow.cue).

// The Turn definition uses CUE's tagged-disjunction idiom for
// enforcing shape/contract consistency. The common fields are declared
// once; the shape-specific fields (response_shape tag + response
// contract) are a disjunction of closed structs. CUE's unification
// propagates closedness through this pattern correctly — mismatched
// shapes are rejected at vet time.
//
// See: https://github.com/cue-lang/cue/discussions/706 for the
// canonical discussion of this pattern.
//
// Attempting the alternative "response: _ + if-branches" pattern looks
// similar but does NOT reliably reject mismatched shapes when the
// surrounding definition has many other fields — the unification
// context becomes wide enough that CUE's closure propagation gets
// confused. The tagged-disjunction form is the authoritative idiom.

// Common fields across every turn shape.
#Turn: {
	// Optional mode banner override. Treat as a feature for piloting
	// new response shapes, not a general customization knob. The
	// renderer derives the banner from response_shape by default.
	mode_banner?: #ModeBanner

	// Ordered list of section declarations, rendered in this order
	// after the mode banner (see the Prompt sections comment above).
	sections: [...#Section]

	// Transition map. All three fields per #TurnTransitions.
	transitions: #TurnTransitions

	// Generation config. Keep minimal — project policy is to not pass
	// max_tokens except at bounded-output sites where the cap is the
	// intent (e.g. bail-reason capture at ~300 tokens). Every menu is
	// such a site (#MenuResponse).
	config: {
		temperature?: #Temperature
		max_tokens?:  int & >0 // Used only when the output
		// shape is inherently bounded: every menu, and a few other bounded
		// sites. Never on a turn whose reply is parsed whole (a code turn's
		// file text: AGENT.md, "Never truncate or cap LLM output"). The
		// exception is not a turn's: a swarm burst's worker_max_tokens, set
		// and specified at a flow's use site (the operator, 2026-12-20: "If
		// more agents running a smaller context is desired, that should be
		// set and specified."); a worker reply cut at it is never parsed, it
		// fails as a ramble (agent/actions/contract_swarm_actions.py).
		// How much reasoning this turn asks for, 0–100 — see #Effort in
		// flow.cue for what the numbers mean. This is where a turn step's
		// effort is read (the runtime merges flow defaults under turn.config).
		effort?: #Effort
		// The routing lean of a streamed model — see #Lean in flow.cue.
		lean?: #Lean
		// Retired 2026-12-04 — the named levels became `effort`.
		reasoning?: _|_
		[string]: _
	} | *{}

	// Retry count on parse/validation failure. Default 3 matches
	// empirical recovery behavior: models that emit a malformed
	// response typically correct by turn 3. 0 disables retries.
	retries: int & >=0 & <=5 | *3

	// SESSION turns: take the failed attempt back (rewindSessionTurn)
	// before each retry, so the retry runs on the context BEFORE the
	// failed attempt instead of on top of it. Off by default — some
	// session steps retry by design on top of the bad reply (a
	// correction that quotes it). Best-effort: an unsupported server
	// leaves the retry as it always was. A REJECTED MENU REPLY (no valid
	// choice) is taken back whatever this says, because its retry carries
	// a note naming the rejected choice and the valid keys (agent/runtime.py
	// _menu_rejection_note, 2026-12-05).
	rewind_on_retry: bool | *false
}

// Shape-specific fields, conjoined into #Turn by shared definition
// name. Each disjunct pairs a concrete response_shape value with the
// matching response contract type. Because each disjunct is a closed
// struct, an attempt to put (for example) `language` in a menu turn's
// response fails unification against every disjunct and CUE reports
// the shape mismatch.
#Turn: {
	response_shape: "menu_single"
	response:       #MenuResponse
} | {
	response_shape: "menu_compound"
	response:       #MenuResponse
} | {
	response_shape: "json_document"
	response:       #JsonDocumentResponse
} | {
	response_shape: "code"
	response:       #CodeResponse
} | {
	response_shape: "prose"
	response:       #ProseResponse
}
