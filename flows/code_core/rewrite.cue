// rewrite.cue — Complete File Replacement via Inference (v2)
//
// Replaces the entire content of an existing file. Used when AST-level
// patching is unavailable (tree-sitter can't parse the language or file
// is malformed) or when the patch sub-flow requests a structural change
// that requires rewriting the whole file.
//
// Part of the file_ops family:
//   file_ops (orchestrator) → create | patch | rewrite
//
// v2 changes:
//   - Target file content from file_context projection instead of read step
//   - File excerpts from projection instead of context_bundle
//   - Kept gather_context for repo_map (lightweight scan only)
//
// v3 changes:
//   - Re-introduced an effects-based read of the target file (read_target).
//     The file_context projection sources target_content via a SYNCHRONOUS
//     host-filesystem read (projections can't await effects), so when the real
//     files live in a container (the terminal-bench adapter) target_content was
//     empty and the model regenerated the file from the directive instead of
//     fixing the actual code. Reading through effects is container-routed AND
//     re-reads the CURRENT bytes each pass, so a later rewrite of the same
//     file sees what an earlier one wrote.

package ouroboros

rewrite: #FlowDefinition & {
	flow:    "rewrite"
	role:    "edit"
	version: 2
	description: """
		Replace an existing file's entire content via inference.
		Uses file_context projection for target content and dependency
		context. Generates a complete replacement and writes to disk.
		"""

	context_tier: "session_task"
	returns: {
		files_changed: {type: "list",   from: "context.files_changed", optional: true}
		edit_failure: {type: "string", from: "context.edit_failure", optional: true}
		// Size-gate headline (2026-08-07): rides the failed report into the
		// next diagnose seed so it names a symbol-scoped target.
		headline:      {type: "string", from: "context.headline",      optional: true}
		// Size-gate refusal flag (FIX_LIST tier_20260924 §11.4): nothing was
		// written. The sweep neither books an attempt nor seeds the next
		// diagnosis from the refusal.
		edit_refused:  {type: "bool",   from: "context.edit_refused",  optional: true}
	}


	input: {
		required: ["mission_id", "goal_id", "target_file_path", "flow_directive", "working_directory", "validation_errors"]
		optional: [
			"file_context",
			// The diagnosis's change for this file, when one was dispatched.
			"change_spec",
			// The module-level line this rewrite is for (file_ops: a line to
			// remove or replace, or one the frame editor could not splice).
			"module_directive",
		]
	}

	defaults: config: temperature: "t*0.6"

	steps: {

		// Read the CURRENT target bytes via effects (container-routed). This is
		// the file the model must minimally fix — not a projection-reconstructed
		// guess. Missing file falls through to generation (rewrite is normally
		// only dispatched for files that exist).
		read_target: #StepDefinition & _templates.read_target_file & {
			params: size_for_rewrite: true
			resolver: {
				type: "rule"
				rules: [
					// SIZE GATE: a whole-file rewrite reads the file AND
					// regenerates it, so it runs only when the file fits the
					// serving model's window by the whole-if-it-fits rule
					// (agent/context_fit.py), its own regeneration counted as
					// used. It replaced a fixed 24,000-char gate (2026-09-26)
					// sized for one 32k window (a 40KB engine.py built a
					// 39k-token prompt against it, 2026-08-07). Larger targets
					// need a symbol-scoped patch, which works at any size; the
					// too_large headline rides the failed report into the
					// next diagnose seed.
					{condition: "result.get('whole_rewrite_fits', True) == False", transition: "too_large"},
					{condition: "true", transition: "gather_context"},
				]
			}
		}

		too_large: #StepDefinition & {
			action:      "flag_rewrite_too_large"
			description: "Target exceeds the whole-file rewrite budget — demand a symbol-scoped fix"
			context: required: ["target_file"]
			terminal:    true
			status:      "failed"
			publishes: ["headline", "edit_refused"]
		}

		gather_context: #StepDefinition & _templates.gather_project_context & {
			input_map: target_file_path: {$ref: "input.target_file_path", default: ""}
			on_failed: {
				to:      "offer_context_menu"
				because: "the file is rewritten without a view of the project"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "offer_context_menu"}]
			}
		}

		// ── Scope-don't-truncate drill-down (OPEN_TASKS §21) ─────────
		// Before generating, the model may pull FULL symbol bodies from
		// related files (the operator's menu-one-deeper design). Options are
		// EMBEDDED, so resolve_options can never come back empty — the
		// EmptyMenuError park path is unreachable from this step — and both
		// default and no_answer fall through to generate_rewrite, so a mute
		// model costs nothing. No pick or correction count cap (2026-09-26):
		// each pulled body is sized by the whole-if-it-fits rule; the loop's
		// bound is fetch_symbol's (no repeat pull, no second refusal in a row).
		offer_context_menu: #StepDefinition & {
			// The validation errors (whole check output since 2026-09-26) are
			// sized to the window at render: whole beside the prompt, else
			// the most recent part — where a traceback's fault line sits.
			fit: {"input.validation_errors": "tail"}
			action:      "inference"
			description: "Optionally pull full symbol bodies from related files before rewriting"
			context: optional: [
				"file_context",
				"repo_map_formatted",
				"target_file",
				"drilldown_bodies",
				"drilldown_feedback",
				"drilldown_picks",
				"drilldown_corrections",
			]
			turn: #Turn & {
				response_shape: "menu_compound"
				sections: [
					{type: "role", template: "personas/code_author", required: true},
					{type: "problem", template: "rewrite/task_with_validation_errors", required: true},
					{type: "evidence",
						ref:   {$ref: "context.repo_map_formatted"},
						title: "Repository map (signatures only)",
						absent_means: "the project has no source file the repository map reads"},
					{type: "evidence",
						ref:   {$ref: "context.menu_file_excerpts"},
						title: "Dependency context you already have",
						absent_means: "the target imports no project module and no data file relates to it"},
					{type: "evidence",
						ref:   {$ref: "context.menu_drilldown_block"},
						title: "Symbols you already pulled",
						absent_means: "no symbol has been pulled yet"},
					{type: "evidence",
						ref:   {$ref: "context.drilldown_feedback"},
						title: "Previous request",
						absent_means: "no pull was refused: this is the first turn, or the last pull was served"},
					{type: "instruction", template: "rewrite/drilldown_instruction", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					options: {
						pull_symbol: #MenuOption & {
							key:         "pull_symbol"
							description: "Read a related symbol's FULL body before rewriting"
							arg: {
								name:        "symbol_ref"
								description: "file.py:Symbol — e.g. ui.py:UI.prompt"
							}
						}
						proceed: #MenuOption & {
							key:         "proceed"
							description: "I have enough context — write the rewrite now"
						}
					}
					publish_selection: "context_request"
				}
				transitions: {
					options: {
						pull_symbol: "fetch_symbol"
						proceed:     "generate_rewrite"
					}
					default:   "generate_rewrite"
					no_answer: "generate_rewrite"
				}
				// LOW: a context-selection menu — 99% thought share on the 10h arm
				// for picks whose payload is one symbol reference.
				// EFFORT 0 (2026-12-04, dev/effort_line): this low meant "do not
				// think" (a context-selection menu) — the gate families already served it as thinking
				// OFF; 0 asks that of every family that can switch it off.
				config: effort: 0
				// REPLY LIMIT (operator, 2026-12-14: a menu has a limit unless a
				// long reply is expected, well above the longest one seen): 4.6x
				// the longest of 362 recorded replies (1,771 tokens, 1,755 of them
				// reasoning, which effort 0 does not switch off on every model;
				// median 284, none cut). 4,096 until then: 2.3x.
				config: {temperature: "t*0.3", max_tokens: 8192}
				retries: 2
			}
			pre_compute: [
				{formatter: "render_dependency_excerpts", output_key: "menu_file_excerpts"
					params: source:                                  {$ref: "input.file_context"}},
				{formatter: "render_drilldown_bodies", output_key: "menu_drilldown_block"
					params: source:                               {$ref: "context.drilldown_bodies", default: []}},
			]
		}

		fetch_symbol: #StepDefinition & {
			action:      "fetch_symbol_body"
			description: "Load file.py:Symbol via effects; append its body or queue a correction"
			context: {
				required: ["context_request_arg", "working_directory"]
				optional: [
					"drilldown_bodies",
					"drilldown_picks",
					"drilldown_corrections",
					// Non-empty: the previous pull was refused.
					"drilldown_feedback",
				]
			}
			// No pick or correction count cap (2026-09-26): the model proceeds
			// when it has what it needs. The loop ends by construction: a pick
			// adds a body not already pulled (a repeat is refused), and a
			// refusal right after a refusal (refused_again) goes on to the
			// rewrite with what was pulled.
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.refused_again == true", transition: "generate_rewrite"},
					{condition: "true", transition: "offer_context_menu"},
				]
			}
			publishes: [
				"drilldown_bodies",
				"drilldown_picks",
				"drilldown_feedback",
				"drilldown_corrections",
			]
		}

		generate_rewrite: #StepDefinition & {
			// The validation errors (whole check output since 2026-09-26) are
			// sized to the window at render: whole beside the prompt, else
			// the most recent part — where a traceback's fault line sits.
			fit: {"input.validation_errors": "tail"}
			action:      "inference"
			description: "Generate complete file replacement"
			context: optional: ["project_manifest", "repo_map_formatted", "target_file", "drilldown_bodies"]
			turn: #Turn & {
				response_shape: "code"
				sections: [
					{type: "role", template: "personas/code_author", required: true},
					{type: "problem", template: "rewrite/task_with_validation_errors", required: true},
					{type: "evidence",
						ref:   {$ref: "input.change_spec"},
						title: "What must change",
						absent_means: "no diagnosis wrote a change for this file (the structural import review): the task and the validation errors say what to fix"},
					{type: "evidence",
						ref:   {$ref: "input.module_directive"},
						title: "Module-level line",
						absent_means: "the rewrite is not for one module-level line"},
					{type: "target_entity",
						ref:   {$ref:  "context.target_file_content"},
						title: "Current File: {input.target_file_path}",
						absent_means: "the file does not exist or is empty: read_target goes on, and the rewrite writes it whole"},
					{type: "dependencies", template:  "rewrite/project_and_architecture", required: true},
					{type: "instruction", template:   "rewrite/generate_rewrite_instruction", required: true},
					{type: "envelope", required: true},
				]
				response: language: "python"
				transitions: {
					default:   "write_file"
					no_answer: "failed"
				}
				// HIGH: whole-file regeneration under the anti-gut guard — the step
				// that can drop siblings' contracts wholesale if it reasons shallowly.
				// XHIGH (2026-08-16) read it as a singular, low-frequency turn.
				// EFFORT 75 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md), was 100:
				// it is not singular. It is the repair ladder's floor, firing again and
				// again (9.4 min a call on dense mistral; 160 s x 7 and a 19 KB file x 2
				// in recorded runs), which is the loop body the sandwich keeps below
				// the ceiling, and its thinking shares the output budget with the file.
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
				// Source the file body from the effects read (container-routed,
				// current bytes), NOT the projection's host-read target_content
				// (empty when the real file lives in a container).
				{formatter: "extract_field", output_key: "target_file_content"
					params: {source:                    {$ref: "context.target_file"}, field: "content"}},
				// Bodies the model pulled via the §21 drill-down menu.
				{formatter: "render_drilldown_bodies", output_key: "requested_symbols_block"
					params: source:                               {$ref: "context.drilldown_bodies", default: []}},
			]
			publishes: ["inference_response"]
		}

		write_file: #StepDefinition & _templates.write_files & {
			// Single-file rewrite: same marker-less fallback as create —
			// a JSON (comment-less) file rewrite can't carry the
			// `# === FILE:` marker, so fall back to the known target path.
			params: {fallback_path: {$ref: "input.target_file_path"}}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.files_written > 0", transition: "done"},
					{condition: "true", transition: "failed"},
				]
			}
		}

		done: #StepDefinition & _templates.terminal_success
		failed: #StepDefinition & _templates.edit_failed
	}

	entry: "read_target"
}
