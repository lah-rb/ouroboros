// replan.cue — Brownfield directive decomposition, and the design pass
//
// Also the design pass for two goals that reopen each other: when the
// regression sweep held a pair (mission.contention_pending,
// agent/reopen_pairs.py), the pair is decided first (gather_contention ->
// resolve_contention -> apply_contention), and a decision for a behaviour
// neither goal stated becomes a pending directive decomposed below in the
// same visit. A proposed goal that goal admission found to reverse a goal
// (held on mission.proposals) is ruled on the same way, in its own terms
// (rule_on_reversal -> apply_reversal_ruling).
//
// Reached from mission_control when mission.pending_directive is set (a new
// direction added via `reopen --directive`). Decomposes that directive into
// APPEND-ONLY goals against the EXISTING architecture, then returns to
// mission_control, which routes the new goals through the normal
// structural -> functional -> quality flow. A new capability is PROPOSED,
// not filed: mission_control's admission step compares it with the goals
// there are first.
//
// Distinct from design_and_plan on purpose: design_and_plan's derive_goals
// REPLACES mission.goals (greenfield); replan only ever appends, so existing
// complete goals survive. action_derive_directive_goals clears
// pending_directive, so the replan phase fires exactly once per directive.

package ouroboros

replan: #FlowDefinition & {
	flow:    "replan"
	version: 1
	description: """
		Decompose a pending directive into additions to the existing codebase.
		Append-only goal derivation against the current architecture — new files
		become structural goals, everything else becomes functional capability
		goals to build. No greenfield re-design.
		"""

	context_tier: "mission_objective"
	returns: {
		goals_derived: {type: "bool", from: "context.goals_derived", optional: true}
	}

	input: {
		required: ["mission_id"]
	}

	defaults: config: temperature: "t*0.4"

	steps: {

		load_mission: #StepDefinition & _templates.load_mission & {
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.mission.status == 'active'", transition: "scan_workspace"},
					{condition: "true", transition: "failed"},
				]
			}
			publishes: ["mission"]
		}

		scan_workspace: #StepDefinition & _templates.scan_workspace & {
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "build_repomap"}]
			}
		}

		build_repomap: #StepDefinition & {
			action:      "build_and_query_repomap"
			description: "Build AST-based dependency map of the existing code"
			params: {
				root:             "."
				include_patterns: ["*.py", "*.js", "*.ts", "*.rs", "*.yaml", "*.yml"]
				max_chars:        4000
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "choose_design"}]
			}
			publishes: ["repo_map_formatted"]
			may_publish: {
				repo_file_index: "no file matched, or none could be read"
			}
		}

		// A held pair of goals first: its decision can add a directive.
		choose_design: #StepDefinition & {
			action:      "noop"
			description: "Decide a held pair of goals before decomposing a directive"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "context.mission.contention_pending == true", transition: "gather_contention"},
					{condition: "context.mission.pending_directive != ''", transition: "choose_decompose"},
					{condition: "true", transition: "complete"},
				]
			}
		}

		// ── Two goals that reopen each other: one design question ──
		// Polish triage's own rule: two findings that disagree about the same
		// behaviour are one design question, not two fixes. The sweep held
		// the pair; here the model reads both goals (their pass descriptions,
		// checks and authored tests) and the bounce, and decides what the
		// product does. apply_contention carries the decision out: the
		// losing goal's checks retired by the quarantine/disarm convention
		// with a note naming the goal that governs, or, undecided, the pair
		// unreconciled and the operator warned. Every reply moves the pair
		// out of "held", so this cannot loop.
		gather_contention: #StepDefinition & {
			action:      "gather_contention"
			description: "Both goals of the held pair and their bounce, as a brief"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.reversal == true", transition: "rule_on_reversal"},
					{condition: "result.pending == true", transition: "resolve_contention"},
					{condition: "true", transition: "choose_design"},
				]
			}
			publishes: ["contention_brief", "contention_pair"]
		}

		resolve_contention: #StepDefinition & {
			action:      "inference"
			description: "Decide what the product does about two goals that reopen each other"
			context: required: ["mission", "contention_brief"]
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "mission_objective"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_existing_architecture", output_key: "existing_architecture"
					params: {source: {$ref: "context.mission.architecture"}}},
			]
			prompt_template: {
				template: "replan/resolve_contention"
				output:   "parsed"
				context_keys: ["mission_objective", "existing_architecture", "contention_brief"]
				input_keys: []
			}
			// HIGH: a verdict that closes a goal and retires its checks; a
			// wrong one throws away verified work or keeps a defect armed —
			// dev/REASONING_DEPTH_POLICY_2026-08-16.md §(f), consequence of error.
			config: effort:      75
			config: temperature: "t*0.2"
			resolver: {
				type: "rule"
				// Every reply, an empty one included, goes to apply, which
				// moves the pair out of "held" (an unusable reply is
				// unreconciled, loudly).
				rules: [{condition: "true", transition: "apply_contention"}]
			}
			publishes: ["inference_response"]
		}

		// ── A proposed goal that reverses a goal ──
		// Nobody has worked on it and no check has failed: the goal holds, and
		// a user or the quality gate wants its opposite. Until the ruling
		// nothing is built for the proposal. Every reply decides it, an
		// unusable one as undecided, so this cannot loop.
		rule_on_reversal: #StepDefinition & {
			action:      "inference"
			description: "Decide between a goal and a proposal that reverses it"
			context: required: ["mission", "contention_brief"]
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "mission_objective"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_existing_architecture", output_key: "existing_architecture"
					params: {source: {$ref: "context.mission.architecture"}}},
			]
			prompt_template: {
				template: "replan/rule_on_reversal"
				output:   "parsed"
				context_keys: ["mission_objective", "existing_architecture", "contention_brief"]
				input_keys: []
			}
			// As resolve_contention: a verdict that can close a goal.
			config: effort:      75
			config: temperature: "t*0.2"
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "apply_reversal_ruling"}]
			}
			publishes: ["inference_response"]
		}

		apply_reversal_ruling: #StepDefinition & {
			action:      "apply_reversal_ruling"
			description: "File the proposal, or leave the goal, as ruled"
			context: required: ["mission", "contention_pair", "inference_response"]
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "choose_design"}]
			}
			publishes: ["mission"]
		}

		apply_contention: #StepDefinition & {
			action:      "apply_contention_resolution"
			description: "Carry out the decision: retire the losing checks, or hold for the operator"
			context: required: ["mission", "contention_pair", "inference_response"]
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "choose_design"}]
			}
			publishes: ["mission"]
		}

		// Repair-profile missions get the FIX-scoped decompose (fewest goals, no
		// build/docs/test split); feature directives get the build-scoped one.
		// Two inference steps + a selector because a CUE prompt_template is a
		// literal — same pattern as interact's choose_charter.
		choose_decompose: #StepDefinition & {
			action:      "noop"
			description: "Select the repair vs feature decomposition prompt by profile"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "context.mission.config.task_profile == 'repair'", transition: "decompose_repair"},
					{condition: "true", transition: "decompose_directive"},
				]
			}
		}

		decompose_directive: #StepDefinition & {
			action:      "inference"
			description: "Decompose the pending directive into goals against the existing codebase"
			context: {
				required: ["mission", "repo_map_formatted", "project_manifest"]
				// project_manifest carries the MODALITY SIDECAR digests, not
				// just a file list: action_scan_project runs
				// _digest_modality_sidecars and mutates the manifest with the
				// VL/ASR readings "so the model sees them"
				// (refinement_actions.py:440). Before this was declared,
				// scan_workspace paid for that digestion every replan and the
				// decomposition never saw a word of it.
				optional: ["repo_file_index",
]
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "mission_objective"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_mission_meta", output_key: "pending_directive"
					params: {mission: {$ref: "context.mission"}, field: "pending_directive"}},
				{formatter: "format_existing_architecture", output_key: "existing_architecture"
					params: {source: {$ref: "context.mission.architecture"}}},
				{formatter: "format_existing_goals", output_key: "existing_goals"
					params: {source: {$ref: "context.mission.goals"}}},
				{formatter: "format_mission_meta", output_key: "router_findings"
					params: {mission: {$ref: "context.mission"}, field: "router_findings"}},
				{formatter: "format_modality_sidecars", output_key: "modality_sidecars"
					params: {source: {$ref: "context.project_manifest"}}},
				// What a capability's pass description is: the text the design
				// derivation and polish triage share
				// (prompts/goals/pass_description.yaml), drawn here from the
				// direction read against the architecture. The repair twin below
				// asks for none: its pass is the failing test.
				{formatter: "format_pass_description_rules", output_key: "pass_description_rules"
					params: {
						basis:  "the plan: the new direction below, read against the existing architecture"
						source: "the plan"
					}},
			]
			prompt_template: {
				template: "replan/decompose_directive"
				output: "parsed"
				context_keys: [
					"mission_objective", "pending_directive",
					"existing_architecture", "existing_goals",
					"repo_map_formatted", "repo_file_index", "router_findings",
					"modality_sidecars", "pass_description_rules",
				]
				input_keys: []
			}
			config: temperature: "t*0.2"
			// critical planning step: deliberate (high since 2026-07-15, a2442e96)
			// EFFORT 100 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md), was 75:
			// the brownfield twin of design_initial, once per directive, at the
			// plan end of the sandwich; every goal it appends descends from it.
			config: effort:      100
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "derive_directive_goals"},
					{condition: "true", transition: "failed"},
				]
			}
			publishes: ["inference_response"]
		}

		// Repair variant: identical wiring, FIX-scoped prompt. derive_directive_goals
		// reads task_profile and stamps these functional goals capability_absent=False
		// (diagnose-first, not explore-and-build).
		decompose_repair: #StepDefinition & {
			action:      "inference"
			description: "Decompose a bug-fix directive into the minimal fix goal(s)"
			context: {
				required: ["mission", "repo_map_formatted", "project_manifest"]
				// project_manifest carries the MODALITY SIDECAR digests, not
				// just a file list: action_scan_project runs
				// _digest_modality_sidecars and mutates the manifest with the
				// VL/ASR readings "so the model sees them"
				// (refinement_actions.py:440). Before this was declared,
				// scan_workspace paid for that digestion every replan and the
				// decomposition never saw a word of it.
				optional: ["repo_file_index",
]
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "mission_objective"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_mission_meta", output_key: "pending_directive"
					params: {mission: {$ref: "context.mission"}, field: "pending_directive"}},
				{formatter: "format_existing_architecture", output_key: "existing_architecture"
					params: {source: {$ref: "context.mission.architecture"}}},
				{formatter: "format_existing_goals", output_key: "existing_goals"
					params: {source: {$ref: "context.mission.goals"}}},
				{formatter: "format_mission_meta", output_key: "router_findings"
					params: {mission: {$ref: "context.mission"}, field: "router_findings"}},
				{formatter: "format_modality_sidecars", output_key: "modality_sidecars"
					params: {source: {$ref: "context.project_manifest"}}},
			]
			prompt_template: {
				template: "replan/decompose_directive_repair"
				output: "parsed"
				context_keys: [
					"mission_objective", "pending_directive",
					"existing_architecture", "existing_goals",
					"repo_map_formatted", "repo_file_index", "router_findings",
					"modality_sidecars",
				]
				input_keys: []
			}
			// MEDIUM: minimal-fix decomposition (directive twin stays high) — dev/REASONING_DEPTH_POLICY_2026-08-16.md
			config: effort: 50
			config: temperature: "t*0.2"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "derive_directive_goals"},
					{condition: "true", transition: "failed"},
				]
			}
			publishes: ["inference_response"]
		}

		derive_directive_goals: #StepDefinition & {
			action:      "derive_directive_goals"
			description: "Append structural goals from the directive and propose the rest; clear it"
			context: required: ["mission", "inference_response"]
			resolver: {
				type: "rule"
				// Best-effort: append whatever decomposed (the directive is
				// cleared either way, so it can't loop).
				rules: [{condition: "true", transition: "complete"}]
			}
			may_publish: {
				mission: "the directive was already turned into goals"
			}
		}

		complete: #StepDefinition & {
			action:      "noop"
			description: "Directive decomposed — return to mission_control"
			tail_call: {
				flow: "mission_control"
				input_map: {
					mission_id:  {$ref: "input.mission_id"}
					last_status: "success"
				}
			}
		}

		failed: #StepDefinition & {
			action:      "log_completion"
			description: "Directive decomposition failed"
			params: message: "Failed to decompose the pending directive"
			terminal: true
			status:   "failed"
		}
	}

	entry: "load_mission"
}
