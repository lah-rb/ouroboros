// build_structure_integrated.cue — Contract-Swarm + single INTEGRATOR (v1)
//
// The `integrated` variant of build_contracts: keep the whole contract-
// swarm front (author contracts → gate-review → fan out one worker per
// top-level symbol, concurrently → splice-assemble), then run ONE
// seam-owning INTEGRATOR pass over the assembled package before the
// gates. The integrator sees the full design blueprint + the authored
// contracts + the ENTIRE assembled artifact, and re-emits the fileset
// reconciled — resolving cross-file drift (data paths, method/function
// names, entity ids, import/signature mismatches) that no per-symbol
// worker could see. It replaces reliance on the downstream diffuse
// per-goal repair loop with a single coherent integration.
//
// Rationale (deep-research, 2026-07-20): the multi-agent coordination
// penalty is irreducible by contract quality, but a single integrator
// holding the full spec + the whole artifact restores single-agent-
// ceiling coherence, whereas conflict-report-driven repair is
// "diagnostic, not therapeutic". So the integrator is driven by the
// full spec (not conflict reports) and runs BEFORE the gates.
//
// Failure containment mirrors build_contracts: workers/splice that fail
// leave a file UNWRITTEN (serial fallback); the integrator re-emits only
// what parses (slice_batch_files overwrites parsed blocks, others keep
// their assembled version); an unanswerable integrator degrades to
// gating the assembled-as-is (no_answer → lookup_env). Data files are
// never swarm targets.
//
// Dispatched from mission_control_integrated (dispatch_batch_create).

package ouroboros

build_structure_integrated: #FlowDefinition & {
	flow:    "build_structure_integrated"
	role:    "build"
	version: 1
	description: """
		Contract-driven parallel structural creation with a single seam-owning
		integrator: author per-module symbol contracts, gate-review them, fan out
		one worker per top-level symbol concurrently, assemble files via sentinel
		splice, then reconcile the whole assembled package in one integrator
		completion, gate the reconciled result, and book the batch.
		"""

	context_tier: "flow_directive"
	returns: {
		files_changed:    {type: "list", from: "context.files_changed", optional: true}
		batch_manifest:   {type: "dict", from: "context.batch_manifest", optional: true}
		directive_report: {type: "dict", from: "context.directive_report", optional: true}
	}

	input: {
		required: ["mission_id", "goal_id", "working_directory", "flow_directive"]
		optional: []
	}

	defaults: config: temperature: "t*0.3"

	steps: {

		load_state: #StepDefinition & _contract_steps.load_state & {description: "Load mission state for architecture and goals"}

		no_mission: #StepDefinition & _templates.no_mission

		author_data_registry: #StepDefinition & _contract_steps.author_data_registry

		store_data_registry: #StepDefinition & _contract_steps.store_data_registry

		author_contracts: #StepDefinition & _contract_steps.author_contracts

		parse_contracts: #StepDefinition & _contract_steps.parse_contracts & {_next: "review_contracts"}

		review_contracts: #StepDefinition & _contract_steps.review_contracts

		apply_review: #StepDefinition & _contract_steps.apply_review

		fan_out_workers: #StepDefinition & _contract_steps.fan_out_workers

		// Per-file assembly: splice_frame(skeleton, worker bodies).
		assemble_files: #StepDefinition & {
			action:      "assemble_contract_files"
			description: "Splice worker bodies into skeletons; write complete files only"
			context: {
				required: ["contract_set", "worker_results", "mission"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.files_written > 0", transition: "reconcile_integration"},
					{condition: "true", transition: "apply_results"},
				]
			}
			publishes: ["batch_manifest", "files_changed", "primary_code_file"]
		}

		// THE INTEGRATOR. One completion holds the full design blueprint,
		// the authored contracts, and the WHOLE assembled package, and
		// re-emits the fileset reconciled — owning every cross-file seam.
		// Driven by the full spec (not conflict reports), before the gates.
		// no_answer degrades to gating the assembled-as-is.
		reconcile_integration: #StepDefinition & {
			action:      "inference"
			description: "Single integrator reconciles cross-file coherence over the assembled package"
			context: {
				required: ["contract_set", "mission", "files_changed"]
			}
			turn: #Turn & {
				// HIGH: the cross-file seam reconciler — the decisive defect class — dev/REASONING_DEPTH_POLICY_2026-08-16.md
				// XHIGH (2026-08-16): singular, low-frequency, highest-consequence turn —
				// the research sandwich puts the ceiling at plan/verify ends, never in
				// the loop body; families without xhigh serve HIGH via the server clamp.
				config: effort: 100
				response_shape: "code"
				response: language: ""
				sections: [
					{type: "role", template: "personas/code_author", required: true},
					{type: "problem", template: "build_contracts/reconcile_task", required: true},
					{type: "context_files", ref: {$ref: "context.batch_blueprint"}, required: true},
					{type: "context_files", ref: {$ref: "context.contract_digest"}, required: true},
					{type: "context_files", ref: {$ref: "context.assembled_package"}, required: true},
					{type: "instruction", template: "build_contracts/reconcile_instruction", required: true},
					{type: "envelope", required: true},
				]
				transitions: {
					default:   "slice_and_write"
					no_answer: "lookup_env"
				}
				config: {
					temperature: "t*0.2"
					max_tokens:  16384
					model:       string | *""
				}
				retries: 2
			}
			pre_compute: [
				{formatter: "render_batch_blueprint", output_key: "batch_blueprint"
					params: source: {$ref: "context.mission.architecture"}},
				{formatter: "render_contract_digest", output_key: "contract_digest"
					params: source: {$ref: "context.contract_set"}},
				{formatter: "render_assembled_package", output_key: "assembled_package"
					params: {
						source:            {$ref: "context.files_changed"}
						working_directory: {$ref: "input.working_directory"}
					}},
			]
			publishes: ["inference_response"]
		}

		// Slice the integrator's re-emitted FILE blocks, diff against the
		// blueprint, OVERWRITE the assembled files. no_answer/empty → gate
		// the assembled-as-is (files already on disk).
		slice_and_write: #StepDefinition & _templates.slice_batch & {
			description: "Slice reconciled FILE blocks, diff against the blueprint, overwrite declared files"
		}

		lookup_env: #StepDefinition & _templates.lookup_env

		run_set_env: #StepDefinition & _templates.run_set_env

		run_batch_checks: #StepDefinition & _templates.run_batch_checks & {_next: "run_doctests"}

		// The contract's doctests against the RECONCILED modules.
		run_doctests: #StepDefinition & _contract_steps.run_doctests & {description: "Run contract doctests against the reconciled modules"}

		run_type_check: #StepDefinition & _templates.run_type_check & {description: "Cross-module interface consistency over reconciled files"}

		apply_results: #StepDefinition & _templates.apply_batch_results & {params: flow_label: "build_structure_integrated"}

		report_success: #StepDefinition & _templates.return_success & {
			description: "Return to mission_control_integrated — batch written and booked"
		}

		report_failed: #StepDefinition & _templates.return_failed & {
			description: "Return to mission_control_integrated — batch produced nothing usable"
		}
	}

	entry: "load_state"
}
