// flow_set.cue — what a flow set is, the phase ladder, and the code
// pipeline's phase rules.
//
// A flow set is what a mission runs (MissionConfig.flow_set): the
// controller flow the agent loop enters, and the ordered phase rules the
// controller's check_phase action walks against mission state. Each set
// directory declares its sets in its set.cue; `auto` (the classify router,
// a shared flow) is declared here. They export under `flow_sets` in
// compiled.json, beside `phase_ladder` and `retired_flow_sets`;
// agent/flow_sets.py builds FLOW_SETS from them and holds what each rule
// KIND means (evaluate_phases). The controller's check_phase rules route on
// the phase names declared here, and `lint-flows` checks every routed name
// is a declared phase of the set.

package ouroboros

import "list"

#PhaseRule: {
	// What the rule tests; agent/flow_sets.py PhaseRule documents each kind
	// and evaluate_phases implements it.
	kind: "requires_planning" | "goal_type_incomplete" | "flag_unset" | "attr_truthy" | "regression_pending" | "warnings_pending" | "polish_pending" | "terminal"
	// The phase the rule returns when it fires.
	phase: string & =~"^[a-z][a-z0-9_]*$"
	// goal_type_incomplete: the goal type counted.
	goal_type: string | *""
	// flag_unset / attr_truthy: the mission attribute read.
	flag: string | *""
	// The observation returned with the phase; goal_type_incomplete may use
	// {incomplete}/{total}.
	observation: string | *""
	// requires_planning: the mission attribute holding the set's plan object.
	attr: string | *"architecture"
	// Position on the phase ladder (a rung's value): a ranked rule is skipped
	// when its rank exceeds the mission's top_phase. 0 = always applies.
	rank: int & >=0 | *0

	if kind == "goal_type_incomplete" {
		goal_type: !=""
	}
	if kind == "flag_unset" || kind == "attr_truthy" {
		flag: !=""
	}
}

#FlowSet: {
	name:       string & =~"^[a-z][a-z0-9_]*$"
	entry_flow: string & =~"^[a-z][a-z0-9_]*$"
	// The worker pool runs this set's drain flows as lanes for the duration
	// of a mission run (agent/scheduler/lifecycle.py).
	pooled: bool | *false
	// The classify router (the `auto` set) may pick this set.
	routable: bool | *false
	phases: [...#PhaseRule] & list.MinItems(1)
	// The walk always ends: the last rule is the terminal one.
	_terminal_last: phases[len(phases)-1] & {kind: "terminal"}
}

flow_sets: [Name=string]: #FlowSet & {name: Name}

// The stackable-phase ladder of the code pipeline. config.top_phase names a
// rung (any of them); rules ranked above it are skipped, and a mission whose
// applicable rules are all satisfied completes AT that ceiling.
phase_ladder: {
	structural:  10
	environment: 20
	// Evidenced warnings sit between the environment existing and the next
	// functional goal: a deterministic finding is cheap to fix and its cost
	// compounds if the functional phase builds on top of it. Ranked (not 0
	// like replan / regression, which are uncappable): a top_phase that
	// stops short of functional runs no behavioural sessions, so there is
	// nothing observed worth diverting for.
	warning:    25
	functional: 30
	test_suite: 40
	quality:    50
	polish:     60
}

// Flow sets this build no longer has: a persisted mission naming one fails
// with "retired on <on>; use <successor>" instead of running as another
// set's pipeline.
retired_flow_sets: [string]: {
	on:        string
	successor: string & =~"^[a-z][a-z0-9_]*$"
}
retired_flow_sets: {
	scraper: {on: "2026-12-11", successor: "scraper_v3"}
	scraper_v2: {on: "2026-12-11", successor: "scraper_v3"}
}

// The `auto` router: entry is the in-graph `classify` flow, which picks the
// real flow set (a routable one) + profile and rewrites
// mission.config.flow_set to the concrete choice BEFORE any phase
// evaluation or handoff. These phases are therefore never consulted
// (classify has no check_phase step and tail-calls into the chosen
// controller); the lone terminal rule answers `mission status`.
flow_sets: auto: {
	entry_flow: "classify"
	phases: [{kind: "terminal", phase: "complete", observation: "Routing"}]
}

// The code pipeline's phase rules: code_core and the three contract_swarm
// arms run them (one controller body, flows/shared/mission_control_body.cue).
_code_pipeline_phases: [
	// Goals proposed by the polish harvest, the directive planner or the
	// quality harvest, not yet compared with the goals there are
	// (agent/goal_admission/). First: nothing is planned, worked or gated
	// while it is unknown what they are, and a mission that parked or died
	// with some waiting comes back to them before anything else.
	{
		kind:        "attr_truthy"
		phase:       "admission"
		flag:        "proposals_waiting"
		observation: "Proposed goals wait to be compared with the goals there are"
	},
	// Brownfield re-entry: a directive added on reopen must be decomposed
	// into goals before anything else. Early so it intercepts a
	// reopened-and-complete mission (which would otherwise route straight to
	// the quality gate). Cleared by action_derive_directive_goals, after
	// which this falls through.
	{
		kind:        "attr_truthy"
		phase:       "replan"
		flag:        "pending_directive"
		observation: "Pending directive — decomposing into goals (brownfield replan)"
	},
	// Two goals that reopen each other (agent/reopen_pairs.py): the
	// regression sweep held the pair at REOPEN_PAIR_TRIGGER reopens, and the
	// two are one design question the design pass (replan) answers before
	// either is worked again. A proposal that reverses a goal is one too.
	// Unranked, like replan: a held question blocks
	// nothing else, and every reply moves the pair out of "held", so it
	// fires once per pair.
	{
		kind:        "attr_truthy"
		phase:       "contention"
		flag:        "contention_pending"
		observation: "Two goals, or a goal and a proposal, contradict each other — one design question first"
	},
	// Cross-goal regression suite (bidirectional): after an edit lands, run
	// every completed goal's acceptance checks (auto-reopen on a break) AND
	// re-run sweep-reopened goals' checks (auto-complete on a fix). Right
	// after replan so a break is caught on the next cycle; inert until a
	// grounded goal exists, so it never fires during the structural batch
	// phase. Cleared by action_regression_sweep.
	{
		kind:        "regression_pending"
		phase:       "regression"
		observation: "Edit since last sweep — running cross-goal regression suite"
	},
	{kind: "requires_planning", phase: "plan"},
	{
		kind:        "goal_type_incomplete"
		phase:       "structural"
		goal_type:   "structural"
		observation: "Structural phase: {incomplete}/{total} incomplete"
		rank:        phase_ladder.structural
	},
	{
		kind:        "flag_unset"
		phase:       "environment"
		flag:        "environment_verified"
		observation: "All structural goals complete — environment needs verification"
		rank:        phase_ladder.environment
	},
	// Evidenced warnings, the second evidence channel: a deterministic check
	// (unaccounted runtime file, unreachable room graph, cross-module type
	// mismatch) has no PTY session behind it and so no other route into the
	// repair loop. BEFORE functional so a finding is cleared before more work
	// is built on it, AFTER environment so the workspace exists first.
	// Self-limiting via WarningRecord.attempts -> abandoned.
	{
		kind:        "warnings_pending"
		phase:       "warning"
		observation: "Evidenced warning pending — diverting to diagnose before the next goal"
		rank:        phase_ladder.warning
	},
	{
		kind:        "goal_type_incomplete"
		phase:       "functional"
		goal_type:   "functional"
		observation: "Functional phase: {incomplete}/{total} incomplete"
		rank:        phase_ladder.functional
	},
	// Test-suite gate: after functional goals complete, run the repo's OWN
	// suite before the quality gate. Fires until tests_verified is set (the
	// gate sets it when the suite passes or stands down; failures harvest
	// functional fix goals, which the rule above works first, then this
	// re-fires).
	{
		kind:        "flag_unset"
		phase:       "test_suite"
		flag:        "tests_verified"
		observation: "Functional complete — running the repo's test suite"
		rank:        phase_ladder.test_suite
	},
	// Quality goals are harvested from gate findings for issues with no
	// clean interact re-test; they are worked AFTER functional so the build
	// is otherwise sound.
	{
		kind:        "goal_type_incomplete"
		phase:       "quality_fix"
		goal_type:   "quality"
		observation: "Quality-fix phase: {incomplete}/{total} incomplete"
		rank:        phase_ladder.quality
	},
	// The quality gate: a flag_unset (not the terminal) so a phase can sit
	// above it. A pass sets quality_verified; at the default ceiling
	// (quality) the two polish-ranked rules below are skipped and the
	// mission completes at the ceiling.
	{
		kind:        "flag_unset"
		phase:       "quality"
		flag:        "quality_verified"
		observation: "All goals complete — ready for quality gate"
		rank:        phase_ladder.quality
	},
	// Polish: hand the finished product to a consumer who did not build it.
	// Bounded by config.polish_max_entries because its findings land as
	// FUNCTIONAL goals and clear quality_verified: the phase reopens work
	// below itself and would otherwise re-enter forever by construction.
	{
		kind:        "polish_pending"
		phase:       "polish"
		observation: "Quality verified — handing the build to a consumer"
		rank:        phase_ladder.polish
	},
	// Terminal is "complete", not a gate name: the polish GATE is dispatched
	// by polish_pending above, and by the time control reaches here every
	// applicable rule is satisfied and the entries are spent. Returning
	// "polish" here re-dispatched the gate forever
	// (test_spent_entries_fall_through_to_complete).
	{
		kind:        "terminal"
		phase:       "complete"
		observation: "All goals complete and polish entries spent"
		rank:        phase_ladder.polish
	},
]
