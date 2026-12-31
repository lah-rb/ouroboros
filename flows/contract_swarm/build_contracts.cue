// build_contracts.cue — Contract-Swarm Structural Creation (v1)
//
// The contract_swarm alternative to build_structure: instead of ONE
// completion writing every file, ONE completion writes a per-module
// CONTRACT (a valid Python stub file per module: final imports, typed
// signatures, Design-by-Contract docstrings with doctests, `...`
// bodies), a fresh-context reviewer checks cohesion (bounded revision
// loop), then N symbol workers implement one top-level symbol each,
// CONCURRENTLY, against just their contract slice. splice_frame
// assembles each file from its skeleton + worker bodies; the standard
// batch gates run, plus the contract's own doctests.
//
// Failure containment mirrors build_structure exactly: a file whose
// workers or splice fail is left UNWRITTEN (missing → the sweep's
// serial needs_create path builds it the proven way); gate-failed
// files keep an incomplete goal with a failed report (→ diagnose-first
// repair); the batch never re-runs wholesale (apply_batch_results'
// note is the attempted-flag). Data files are never swarm targets.
//
// The contract author and reviewer both expose config.model — a yaml
// flip routes either turn to a boss registry entry (e.g. boss-sonnet)
// via the multi-model Phase 4 plumbing. Default is the local model.
//
// Dispatched from mission_control_swarm (dispatch_batch_create) with
// last_goal_id deliberately empty: apply_batch_results books per-goal
// reports itself, so attach_directive_report skips.

package ouroboros

build_contracts: #FlowDefinition & {
	flow:    "build_contracts"
	role:    "build"
	version: 1
	description: """
		Contract-driven parallel structural creation: author per-module
		symbol contracts, gate-review them, fan out one worker per top-level
		symbol concurrently, assemble files via sentinel splice, gate the
		results, and book the batch to mission_control_swarm.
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

		// Per-file assembly: splice_frame(skeleton, worker bodies) —
		// all-or-nothing PER FILE, never per batch. Failed files are left
		// unwritten (missing → serial fallback).
		assemble_files: #StepDefinition & {
			action:      "assemble_contract_files"
			description: "Splice worker bodies into skeletons; write complete files only"
			context: {
				required: ["contract_set", "worker_results", "mission"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.files_written > 0", transition: "lookup_env"},
					{condition: "true", transition: "apply_results"},
				]
			}
			publishes: ["batch_manifest", "files_changed", "primary_code_file"]
		}

		lookup_env: #StepDefinition & _templates.lookup_env

		run_set_env: #StepDefinition & _templates.run_set_env

		run_batch_checks: #StepDefinition & _templates.run_batch_checks & {_next: "run_doctests"}

		run_doctests: #StepDefinition & _contract_steps.run_doctests & {description: "Run contract doctests against the assembled modules"}

		run_type_check: #StepDefinition & _templates.run_type_check & {description: "Cross-module interface consistency over assembled files"}

		apply_results: #StepDefinition & _templates.apply_batch_results & {params: flow_label: "build_contracts"}

		report_success: #StepDefinition & _templates.return_success & {
			description: "Return to mission_control_swarm — batch written and booked"
		}

		report_failed: #StepDefinition & _templates.return_failed & {
			description: "Return to mission_control_swarm — batch produced nothing usable"
		}
	}

	entry: "load_state"
}
