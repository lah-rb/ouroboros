// create.cue — Create a New Source File (v2)
//
// Generates a file that doesn't exist yet. Uses the file_context
// projection (passed from parent file_ops) for architecture-guided
// context — no separate project scan needed.
//
// Part of the file_ops family:
//   file_ops (orchestrator) → create | patch | rewrite
//
// No tail-calls — file_ops owns lifecycle and reporting.
//
// v2 changes:
//   - Removed gather_project_context sub-flow
//   - file_excerpts now rendered from file_context projection
//     (architecture-guided instead of heuristic scan)
//   - Data file contents included in excerpts

package ouroboros

import "list"

create: #FlowDefinition & {
	flow:    "create"
	role:    "edit"
	version: 2
	description: """
		Create a new source file. Uses file_context projection for
		architecture-guided dependency content, generates content via
		inference, writes to disk. Called by file_ops when the target
		file does not exist.
		"""

	context_tier: "session_task"
	returns: {
		files_changed: {type: "list", from: "context.files_changed"}
	}
	ends: {
		success: returns: ["files_changed"]
		failed: {
			may_return: {
				files_changed: "no write was tried"
			}
		}
	}

	// No projections — receives file_context from parent file_ops via input

	input: {
		// file_context carries the objective and the architecture, which the
		// prompt cannot go without.
		required: ["mission_id", "goal_id", "target_file_path", "flow_directive", "file_context"]
		optional: [
			"prompt_variant", // "test_generation" or empty for default
		]
	}

	defaults: config: temperature: "t*0.6"

	steps: {

		select_prompt: #StepDefinition & {
			action:      "noop"
			description: "Select prompt template based on variant"
			resolver: {
				type: "rule"
				rules: [
					{condition: "input.get('prompt_variant') == 'test_generation'", transition: "generate_tests"},
					{condition: "true", transition:                                              "generate_content"},
				]
			}
		}

		// Shared turn shape for generate_content and generate_tests.
		// They share everything except the instruction template.
		//
		// The objective and the design decisions ride in every create
		// prompt (2026-12-05). The batch blueprint always carried them; the
		// per-file prompt carried only the module's responsibility, so on
		// tier_20261204-233840 parser.py shipped without six of the verbs
		// the objective names, the note "load_game validates version and
		// types" never reached game_state.py, and combat.py, whose prompt
		// named no item, effect or monster behaviour, looped for 325
		// minutes (dev/TIER_EXAM_deepseek-v4.1-flash-flat90_2026-12-05.md
		// §1–3). The objective comes before the per-file task, so every
		// create of a mission shares it as a prompt prefix. It is required
		// for that run's sake: a create without it fails.
		let _pre_instruction_sections = [
			{type: "role", template:          "personas/code_author", required: true},
			{type: "problem", ref:            {$ref: "context.objective_brief"}, title: "Project objective", required: true},
			{type: "problem", template:       "create_file/task", required: true},
			{type: "target_entity", ref:      {$ref: "input.target_file_path"}, title: "Target file", required: true},
			{type: "dependencies", template:  "create_file/dependencies", required: true},
			{type: "context_files", ref:      {$ref: "context.architecture_spec"}, required: true},
			{type: "context_files", ref:      {$ref: "context.design_canon"}, title: "Design decisions",
				absent_means: "the design recorded no architecture notes and no content brief"},
		]

		let _generate_step = {
			action: "inference"
			turn: #Turn & {
				response_shape: "code"
				response: language: "python"
				transitions: {
					default:   "write_files"
					no_answer: "failed"
				}
				// HIGH: code-gen (serial create + test authoring; shared base) — dev/REASONING_DEPTH_POLICY_2026-08-16.md
				config: effort: 75
				config: temperature: "t*0.4"
				retries: 3
			}
			pre_compute: [
				{formatter: "render_file_context", output_key: "architecture_spec"
					params: source:                           {$ref: "input.file_context"}},
				{formatter: "render_dependency_excerpts", output_key: "file_excerpts"
					params: source:                                  {$ref: "input.file_context"}},
				{formatter: "render_data_contracts", output_key: "data_contract_block"
					params: source:                             {$ref: "input.file_context"}},
				// Each fitted to one read's share of the window inside the
				// formatter (agent/context_fit.py): whole when it fits,
				// otherwise named or outlined, never cut.
				{formatter: "render_objective_brief", output_key: "objective_brief"
					params: source:                             {$ref: "input.file_context"}},
				{formatter: "render_design_canon", output_key: "design_canon"
					params: source:                         {$ref: "input.file_context"}},
			]
			publishes: ["inference_response"]
		}

		generate_content: #StepDefinition & _generate_step & {
			description: "Generate file content"
			turn: sections: list.Concat([
				_pre_instruction_sections,
				[
					{type: "instruction", template: "create_file/generate_content_instruction", required: true},
					{type: "envelope", required: true},
				],
			])
		}

		generate_tests: #StepDefinition & _generate_step & {
			description: "Generate test file content"
			turn: sections: list.Concat([
				_pre_instruction_sections,
				[
					{type: "instruction", template: "create_file/generate_tests_instruction", required: true},
					{type: "envelope", required: true},
				],
			])
		}

		write_files: #StepDefinition & _templates.write_files & {
			// Single-file create: fall back to the target path when the
			// generated content carries no `# === FILE:` marker. JSON (and
			// other comment-less formats) CANNOT embed the marker, so the
			// model legitimately omits it — without this the block is skipped,
			// yielding files_written=0 → failed in a retry loop.
			params: {fallback_path: {$ref: "input.target_file_path"}}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.files_written > 0", transition: "done"},
					{condition: "true", transition:                     "failed"},
				]
			}
		}

		done:   #StepDefinition & _templates.terminal_success
		failed: #StepDefinition & _templates.edit_failed
	}

	entry: "select_prompt"
}
