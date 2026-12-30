// build_structure_contracted.cue — Batch build WITH authored contracts (v1)
//
// Ablation arm "batch + doctest & company": the swarm's contract-authoring
// FRONT (typed-stub + DbC-docstring + doctest contract_set, plus the round-5
// entity-id registry) spliced onto code_core's single-completion batch
// generation BACK — i.e. the contract rigor WITHOUT the parallel-worker
// fan-out. Isolates contract-rigor (vs plain batch) from parallelism (vs
// swarm) on an identical frozen design.
//
// Reuses existing actions only: load_mission_state, inference, parse_contracts
// + store_data_registry (contract_swarm), and slice_batch_files /
// lookup_validation_env / run_batch_file_checks / apply_batch_results
// (build_structure). Dispatched by mission_control_contracted at
// dispatch_batch_create.

package ouroboros

build_structure_contracted: #FlowDefinition & {
	flow:    "build_structure_contracted"
	role:    "build"
	version: 1
	description: """
		Author per-module contracts (typed stubs + DbC docstrings + doctests +
		entity-id registry), then generate the whole project in ONE completion
		that implements those contracts — no worker fan-out. Slices per-file,
		gates each file, completes passing structural goals, returns a batch
		summary to mission_control_contracted.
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

	defaults: config: temperature: "t*0.4"

	steps: {

		load_state: #StepDefinition & _contract_steps.load_state & {description: "Load mission state; coin the entity-id registry when >=2 data files"}

		no_mission: #StepDefinition & _templates.no_mission

		author_data_registry: #StepDefinition & _contract_steps.author_data_registry

		store_data_registry: #StepDefinition & _contract_steps.store_data_registry

		author_contracts: #StepDefinition & _contract_steps.author_contracts

		// A valid contract set goes to the SINGLE-completion generate (not
		// the worker fan-out).
		parse_contracts: #StepDefinition & _contract_steps.parse_contracts & {_next: "generate_all_files"}

		// One completion, every file — implementing the authored contracts. The
		// blueprint AND the contract digest (typed sigs + DbC + doctests) are
		// both in context; the single completion generates full implementations
		// (no per-symbol worker fan-out).
		generate_all_files: #StepDefinition & {
			action:      "inference"
			description: "Generate every file in one completion, implementing the authored contracts"
			context: {
				required: ["mission"]
				optional: ["contract_set"]
			}
			turn: #Turn & {
				// HIGH: code-gen: the one-shot that decides seam quality — dev/REASONING_DEPTH_POLICY_2026-08-16.md
				config: effort: 75
				response_shape: "code"
				response: language: ""
				sections: [
					{type: "role", template: "personas/code_author", required: true},
					{type: "problem", template: "build_structure/task", required: true},
					{type: "context_files", ref: {$ref: "context.batch_blueprint"}, required: true},
					{type: "context_files", ref: {$ref: "context.contract_digest"}, required: true},
					{type: "instruction", template: "build_structure/generate_all_instruction", required: true},
					{type: "envelope", required: true},
				]
				transitions: {
					default:   "slice_and_write"
					no_answer: "slice_and_write"
				}
				config: temperature: "t*0.4"
				retries: 2
			}
			pre_compute: [
				{formatter: "render_batch_blueprint", output_key: "batch_blueprint"
					params: source: {$ref: "context.mission.architecture"}},
				{formatter: "render_contract_digest", output_key: "contract_digest"
					params: source: {$ref: "context.contract_set"}},
			]
			publishes: ["inference_response"]
		}

		slice_and_write: #StepDefinition & _templates.slice_batch & {
			description: "Slice FILE blocks, diff against the blueprint, write declared files"
		}

		lookup_env: #StepDefinition & _templates.lookup_env

		run_set_env: #StepDefinition & _templates.run_set_env

		run_batch_checks: #StepDefinition & _templates.run_batch_checks & {_next: "run_type_check"}

		run_type_check: #StepDefinition & _templates.run_type_check & {description: "Cross-module interface consistency over batch files"}

		apply_results: #StepDefinition & _templates.apply_batch_results

		report_success: #StepDefinition & _templates.return_success & {
			description: "Return to mission_control_contracted — batch written and booked"
		}

		report_failed: #StepDefinition & _templates.return_failed & {
			description: "Return to mission_control_contracted — batch produced nothing usable"
		}
	}

	entry: "load_state"
}
