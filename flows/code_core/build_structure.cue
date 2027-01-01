// build_structure.cue — Batch Structural Creation (v1)
//
// The batch structural mode: generate EVERY architecture file in a
// single completion (shared context → cross-file coherence — the serial
// sweep's dominant failure class was file N inheriting contract drift
// from files 1..N-1), then deterministically slice on `# === FILE:`
// markers, write only blueprint-declared files, gate each file with the
// same syntax/import/lint + data parse-validity checks serial mode
// uses, and complete the structural goals that pass.
//
// Failure is a LADDER, not a cliff (operator, 2026-08-05). This flow
// used to contain failure without ever retrying — "the batch itself
// never re-runs wholesale" — and the 13-arm GUARDIAN batch showed what
// that cost: the only two arms whose batch turn collapsed produced the
// two worst artifacts in the field, because serial creation authors
// every file alone, blind to its siblings. hy3 is the clean case — the
// same config generated 6/6 files as a contemplator (judged 47/47) and
// 1/6 as a grinder, neither truncated. One bad roll, unrecoverable.
//
//   rung 1  substantially complete -> keep it, serial the remainder
//   rung 2  cheap and short        -> RESAMPLE the batch (<= 2 retries)
//   rung 3  neither                -> serial, and now it MEANS something
//
// Rung 2 discards its attempt BEFORE writing, so a resample can never
// splice two independent generations into one tree. Files that fail
// their gate keep an incomplete goal carrying a failed report — the
// sweep routes them to repair (diagnose-first in batch mode).
//
// Dispatched from mission_control (dispatch_batch_create) with
// last_goal_id deliberately empty: this flow books per-goal reports
// itself (apply_batch_results), so attach_directive_report skips.

package ouroboros

build_structure: #FlowDefinition & {
	flow:    "build_structure"
	role:    "build"
	version: 1
	description: """
		One-shot batch creation of all architecture files. Generates the
		whole project in shared context, slices per-file, gates each file
		deterministically, completes passing structural goals, and chains
		into project_ops on success (declare artifacts + verify env while
		the files are freshly written); failure returns to mission_control.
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

	defaults: config: temperature: "t*0.6"

	steps: {

		load_state: #StepDefinition & _templates.load_mission_or_stop & {
			_next:       "generate_all_files"
			description: "Load mission state for architecture and goals"
		}

		no_mission: #StepDefinition & _templates.no_mission

		// One completion, every file. The universal multi-language code
		// envelope (response.language: "") demonstrates the fenced
		// `# === FILE: <path> ===` batch format. no_answer converges on
		// the same downstream path — an empty response slices to zero
		// files, apply_batch_results records the attempt, and the sweep
		// falls back to serial creation.
		generate_all_files: #StepDefinition & {
			action:      "inference"
			description: "Generate every architecture file in one completion"
			context: {
				required: ["mission"]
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
			]
			publishes: ["inference_response"]
		}

		// Salvage keys and rung 2 (resample the batch): see the template.
		slice_and_write: #StepDefinition & _templates.slice_batch & {
			_resample:   true
			description: "Slice FILE blocks, diff against the blueprint, write declared files"
		}

		// Env bootstrap and gates: see the templates.
		lookup_env: #StepDefinition & _templates.lookup_env

		run_set_env: #StepDefinition & _templates.run_set_env

		run_batch_checks: #StepDefinition & _templates.run_batch_checks & {_next: "run_type_check"}

		run_type_check: #StepDefinition & _templates.run_type_check & {description: "Cross-module interface consistency over batch files"}

		apply_results: #StepDefinition & _templates.apply_batch_results

		// SUCCESS CHAINS INTO project_ops (W3, operator design 2026-08-06)
		// instead of returning to mission_control. The declare_artifacts step
		// runs while the batch's files are freshly written — the original
		// design intent — rather than from a lossy signature listing at
		// whatever later cycle the environment phase fires. project_ops
		// reports through attach_directive_report, which sets
		// environment_verified on ANY project_ops report, so the director's
		// one-shot environment phase is satisfied and never double-runs it
		// in greenfield. Brownfield still reaches project_ops through the
		// unchanged environment phase (this flow never runs there).
		//
		// A TAIL CALL, NEVER a sub-flow: _materialize_projections runs once
		// per cycle for the DISPATCHED flow only, and project_ops declares
		// the project_setup_context projection — invoking it via
		// `action: "flow"` would silently null that and render plan_setup's
		// brief empty.
		//
		// flow_directive is a LITERAL (copied from mission_control's
		// dispatch_environment_setup): build_structure's own directive is the
		// structural-batch text, and passing it through would feed the wrong
		// task to project_ops' prompts. goal_id "" matches the same
		// convention — project_ops books its own reports.
		report_success: #StepDefinition & {
			action:      "noop"
			description: "Batch written and booked — chain into environment setup"
			status: "success"
			tail_call: {
				flow: "project_ops"
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           ""
					working_directory: {$ref: "input.working_directory"}
					flow_directive:    "Install all required dependencies and verify the project environment is ready."
				}
			}
		}

		report_failed: #StepDefinition & _templates.return_failed & {
			description: "Return to mission_control — batch produced nothing usable"
		}
	}

	entry: "load_state"
}
