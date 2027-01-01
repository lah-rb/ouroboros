// patch.cue — Surgical AST-Aware Symbol Editing
//
// Rewrites the diagnose-named target symbol plus any related symbols —
// including symbols in OTHER files (file-qualified related_symbols) —
// as one atomic batch in a single memoryful edit session. The most
// precise file operation: changes named functions/methods/classes
// without touching the rest of each file.
//
// Part of the file_ops family:
//   file_ops (orchestrator) → create | patch | add_symbol | rewrite
//
// Called by file_ops when the target file exists, tree-sitter parses
// it, AND the diagnose-named target_symbol is present in the AST.
// file_ops routes the "symbol missing from AST" case to add_symbol
// instead — patch only sees targets that exist. Phase C of the patch
// redesign: the model no longer picks the symbol (select_symbols
// step eliminated). Diagnose names the target; we rewrite it.
//
// Cross-file batches: prepare_next_rewrite partitions file-qualified
// related_symbols ("path.py:Class.method") into a cross_file_queue.
// When the current file's rewrite queue drains, write_file persists
// it and advance_file loads the next file (re-read + re-extract),
// continuing the loop in the SAME session so the model retains the
// cross-file contract. The session closes once in finalize.

package ouroboros

patch: #FlowDefinition & {
	flow:    "patch"
	role:    "edit"
	version: 3
	description: """
		Surgical AST-aware editing of the diagnose-named symbol plus
		related symbols, spanning files when related_symbols are
		file-qualified. Generates single-symbol bodies; the splicer
		places each at AST-computed line offsets; each file is written
		once as its queue drains. Relies on diagnose naming the exact
		target_symbol and file_ops routing guaranteeing AST presence.
		"""

	context_tier: "session_task"
	returns: {
		files_changed: {type: "list", from: "context.files_changed"}
		edit_summary: {type: "string", from: "context.edit_summary"}
		needed_imports: {type: "list", from: "context.needed_imports"}
		bail_reason: {type: "string", from: "context.bail_reason"}
	}
	ends: {
		success: {
			returns: ["files_changed", "edit_summary"]
			may_return: {
				needed_imports: "no symbol edit named an import"
			}
		}
		bail: returns: ["files_changed", "edit_summary", "bail_reason"]
		failed: {
			may_return: {
				files_changed: "the edit session did not start"
				edit_summary: "the edit session did not start"
			}
		}
	}

	input: {
		required: [
			"file_path",
			"file_content",
			"symbol_table",
			"target_symbol",
			"flow_directive",
			"change_spec",
			"mode",
			"file_context",
			"working_directory",
			"validation_errors",
			"related_symbols",
		]
	}

	defaults: config: temperature: "t*0.6"

	steps: {

		start_session: #StepDefinition & {
			action:      "start_edit_session"
			description: "Open memoryful inference session"
			context: {
				required: [
					"file_content",
					"file_path",
					"flow_directive",
					"symbol_table",
					"mode",
					"file_context",
					"working_directory",
					"validation_errors",
				]
			}
			params: {
				task_description: {$ref: "input.flow_directive"}
			}
			on_failed: {
				to:      "session_failed"
				because: "no session opens, so no symbol is rewritten"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.session_started == true", transition: "begin_rewrite"},
					{condition: "true", transition:                            "session_failed"},
				]
			}
			publishes: ["edit_session_id", "file_content", "file_path", "mode"]
		}

		// Find the diagnose-named target_symbol in the symbol_table
		// and publish it as current_symbol. No menu, no queue — Phase
		// C eliminates select_symbols. file_ops's routing contract
		// guarantees the symbol exists in the AST (the absent case
		// routes to add_symbol), so this lookup is a formality. The
		// defensive "not found" path bails cleanly — next diagnose
		// cycle will correct via the headline feedback loop.

		begin_rewrite: #StepDefinition & {
			action:      "prepare_next_rewrite"
			description: "Resolve target_symbol to current_symbol dict; seed rewrite_queue + cross_file_queue with related_symbols"
			context: {
				required: ["symbol_table", "target_symbol", "file_path"]
			}
			params: {
				target_symbol:   {$ref: "input.target_symbol", default: ""}
				// Same-file partitioning anchor: file-qualified
				// related_symbols whose path matches this resolve
				// locally; others go to cross_file_queue.
				file_path:       {$ref: "input.file_path", default: ""}
				// Multi-symbol patching (505 round). When non-empty,
				// prepare_next_rewrite seeds the rewrite queue with
				// the primary target first and same-file entries
				// after, so the has_next loop drains them all as one
				// atomic batch. File-qualified entries naming other
				// files are partitioned into cross_file_queue and
				// drained by advance_file. When empty, behaviour is
				// identical to the Phase C single-symbol path.
				related_symbols: {$ref: "input.related_symbols", default: []}
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.has_next == true", transition: "build_call_graph"},
					{condition: "true", transition:                    "capture_bail_reason"},
				]
			}
			publishes: ["rewrite_queue", "cross_file_queue", "unresolved_symbols", "files_changed"]
			may_publish: {
				current_symbol: "the symbol to rewrite is not in the file"
			}
		}

		// Build a structural context block for the symbol about to be
		// rewritten. Scans project .py files for callers of
		// ``current_symbol`` + extracts direct callees from the
		// symbol's body. The rewrite instruction templates interpolate
		// the result via {context.call_graph_block}. Phase B2 of the
		// patch redesign — see agent/actions/ast_actions.py for the
		// implementation rationale (prevents `.target` invention,
		// prevents import-omission regressions like 128's
		// CommandParser case).
		//
		// Failure is non-fatal: the formatter returns empty string on
		// any gap (no symbols, no project dir, no signal), and the
		// template handles empty interpolation cleanly.

		build_call_graph: #StepDefinition & {
			action:      "build_call_graph"
			description: "Scan project for callers of current_symbol; extract callees; format structural block"
			context: {
				required: ["current_symbol", "symbol_table", "file_path", "working_directory"]
			}
			params: {
				working_directory: {$ref: "input.working_directory", default: ""}
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "rewrite_symbol"}]
			}
			publishes: ["call_graph_block"]
		}

		rewrite_symbol: #StepDefinition & {
			action:      "rewrite_symbol_turn"
			description: "Model produces complete rewritten symbol body"
			context: {
				required: ["edit_session_id", "current_symbol", "rewrite_queue", "file_content", "file_path", "mode", "call_graph_block"]
				optional: ["file_content_updated", "already_rewritten", "dropped_rewrites", "needed_imports"]
			}
			turn: #Turn & {
				// HIGH: code-gen: symbol-scoped rewrite — dev/REASONING_DEPTH_POLICY_2026-08-16.md
				// Inert until 2026-12-04 (dev/effort_line/STEP_RECOMMENDATIONS.md): the
				// wrapper action rewrite_symbol_turn read only temperature from this
				// turn, so the step ran at the server default. It now forwards effort
				// too (agent/actions/ast_actions.py).
				config: effort: 75
				response_shape: "code"
				sections: [
					{type: "role", template:       "personas/code_author", required: true},
					// Diagnose's prescription — what must change. Before
					// Phase A+ this was absent and the model saw the
					// existing symbol body with no indication of what
					// to change, so it frequently paraphrased the body
					// verbatim. 2d7 regression: cycle 9 correctly
					// diagnosed the multi-word-item bug and named the
					// exact fix in change_spec, cycle 10's rewrite then
					// regurgitated the unchanged broken body because
					// the prompt never surfaced the prescription.
					// Required for that reason: a rewrite with no
					// prescription fails here, where the missing wiring
					// upstream is seen. (Until 2026-12-30 the mark only
					// kept the heading, over nothing.)
					{type: "problem", template: "patch/change_spec", title: "What must change", required: true},
					{type: "target_entity", ref:   {$ref: "context.current_symbol"}, title: "Current symbol", required: true},
					// Dynamic template selection — pre_compute emits the
					// appropriate template ID for class vs function based
					// on current_symbol.kind. Required: in the b75 run the
					// pre_compute never fired, and every rewrite went out
					// with this section dropped and no word of it.
					{type: "instruction", template: {$ref: "context.kind_instruction_template"}, required: true},
					{type: "envelope", required: true},
				]
				response: {
					language: "python"
					// This turn produces a single symbol body for the
					// splicer to place at AST-computed byte offsets —
					// NOT a complete file. scope="symbol" switches the
					// envelope off the full-file shape. See 76d-round
					// notes: mixing full-file envelope with symbol-
					// rewrite instruction was the class-vs-function
					// retry cluster's root cause.
					scope: "symbol"
				}
				transitions: {
					default:   "write_file"
					no_answer: "write_file"
				}
				config: temperature: "t*0.4"
				retries: 3
			}
			pre_compute: [
				{formatter: "select_rewrite_instruction_template", output_key: "kind_instruction_template"
					params: source:                                                              {$ref: "context.current_symbol"}},
				// Multi-symbol patching (505 round). Renders the
				// block of symbols already rewritten in this batch
				// so later rewrites see what their co-dependents
				// finalized to. Empty for single-symbol rewrites
				// (the common case) and for the first rewrite in
				// a batch. The turn template references this via
				// {context.already_rewritten_block}.
				{formatter: "format_already_rewritten", output_key: "already_rewritten_block", params: {}},
			]
			on_failed: {
				to:      "finalize"
				because: "the file is left as it was: half of a change is not written, and no other file is begun"
				cause:   "failure"
			}
			resolver: {
				type: "rule"
				rules: [
					// Multi-symbol patching (505 round): loop back
					// through build_call_graph for each remaining
					// symbol in the batch, so the call graph
					// context reflects the actual symbol being
					// rewritten rather than the first one's.
					// has_next == true means prepare_next_rewrite
					// or the queue-pop in rewrite_symbol_turn
					// advanced current_symbol to another queued
					// entry; has_next == false means we drained
					// the current file's queue — write it, then
					// advance to the next file (or finalize).
					{condition: "result.has_next == true", transition: "build_call_graph"},
					{condition: "true", transition:                    "write_file"},
				]
			}
			// dropped_rewrites: symbols that RESOLVED but produced no usable
			// body (empty response, inference error). Distinct from
			// unresolved_symbols — those never existed in the AST; these were
			// found, queued, and then silently lost. LOAD-BEARING: undeclared,
			// _build_step_input filters it out and finalize can't warn on it.
			// needed_imports: import lines replies put above their symbols,
			// per file, taken off them; file_ops hands them to the
			// module-frame editor once the batch is written.
			publishes: ["rewrite_queue", "dropped_rewrites"]
			may_publish: {
				file_content_updated: "the turn failed before it had a reply"
				current_symbol: "no symbol is left in this file"
				needed_imports: "this rewrite was refused or failed"
				already_rewritten: "this rewrite was refused or failed"
			}
		}

		// Current file's queue drained — persist its accumulated
		// splices, then either advance to the next file in the
		// cross-file batch or close the session.
		write_file: #StepDefinition & {
			action:      "write_patched_file"
			description: "Write the current file's accumulated splices to disk"
			context: {
				required: ["file_path", "files_changed"]
				optional: ["file_content_updated", "already_rewritten", "edit_summary_parts"]
			}
			resolver: {
				type: "rule"
				rules: [
					// Write failure ends the batch — finalize reports
					// it via edit_summary_parts; remaining cross-file
					// entries are not attempted against a broken base.
					{condition: "result.write_success == false", transition: "finalize"},
					{condition: "true", transition:               "advance_file"},
				]
			}
			publishes: ["files_changed", "edit_summary_parts"]
		}

		advance_file: #StepDefinition & {
			action:      "load_next_file"
			description: "Load the next file in the cross-file batch (re-read + re-extract)"
			// data_*: the hop that just ran (patch_data_file always returns
			// here). Each hop REPLACES data_files_changed / data_edit, so this
			// step folds them into data_hop_files / data_hop_edits and clears
			// them — a walk with two data files keeps both.
			context: {
				required: ["cross_file_queue", "unresolved_symbols", "working_directory"]
				optional: ["data_files_changed", "data_edit", "data_hop_files", "data_hop_edits"]
			}
			resolver: {
				type: "rule"
				rules: [
					// A data file has no symbol table — every requested name
					// used to fall into `unresolved` here and the prescription
					// evaporated (observed live: `world.json:monsters` from a
					// diagnosis, dropped while the flow reported success). The
					// data machinery already exists; route to it.
					{condition: "result.is_data_file == true", transition: "patch_data_file"},
					{condition: "result.has_next == true", transition: "build_call_graph"},
					{condition: "true", transition:                    "finalize"},
				]
			}
			publishes: [
 "rewrite_queue", "cross_file_queue",
 "unresolved_symbols",
				"data_files_changed", "data_edit", "data_hop_files", "data_hop_edits",
			]
			may_publish: {
				file_content: "no file is left"
				data_sections: "the next file is code, or there is none"
				current_symbol: "no symbol is next: the queue is empty, or the file holds data"
				file_path: "no file is left"
				file_content_updated: "no code file is next"
				symbol_table: "no code file is next"
			}
		}

		// Data hop in the cross-file walk: hand the whole file to data_patch
		// (surgical path-scoped ops, or full translate) and rejoin the walk.
		// Publishes the ALIASED returns so this sub-flow's files_changed
		// cannot replace the walk's accumulated list — finalize merges.
		patch_data_file: #StepDefinition & {
			action:      "flow"
			description: "Apply the diagnosed change to a data file via data_patch"
			flow:        "data_patch"
			context: {
				required: ["file_path", "file_content", "data_sections", "file_context"]
			}
			input_map: {
				target_file_path: {$ref: "context.file_path"}
				file_content:     {$ref: "context.file_content"}
				change_spec:      {$ref: "input.change_spec", default: ""}
				flow_directive:   {$ref: "input.flow_directive"}
				file_context:     {$ref: "context.file_context", default: ""}
			}
			on_failed: {
				to:      "finalize"
				because: "the data file is left as it was, and no other file is begun"
				cause:   "failure"
			}
			resolver: {
				type: "rule"
				// Rejoin the walk whatever the outcome: data_patch books it into
				// data_edit, and the walk may still hold code files.
				rules: [{condition: "true", transition: "advance_file"}]
			}
			may_publish: {
				data_edit:          "the edit was not tried"
				data_files_changed: "no surgical edit was made"
			}
		}

		finalize: #StepDefinition & {
			action:      "finalize_edit_session"
			description: "Close session; assemble batch edit_summary (writes happened per file)"
			context: {
				required: ["edit_session_id", "files_changed", "edit_summary_parts", "unresolved_symbols", "change_spec"]
				// data_files_changed / data_edit are LOAD-BEARING
				// declarations, not documentation: _build_step_input filters
				// context to what a step declares, so without them a data
				// hop's results silently vanish before the merge — the exact
				// silent-wire class as meta.attempt and workspace_snapshot.
				optional: [
					"data_files_changed", "data_edit",
					"data_hop_files", "data_hop_edits",
					// change_spec: quoted into the unresolved-edit-target
					// warning's evidence so the diverted diagnosis sees WHAT
					// was prescribed, not just which ref was dropped.
					// dropped_rewrites: resolved symbols whose rewrite produced
					// nothing. Same silent-wire class as the two above.
					"dropped_rewrites",
					// Why the walk stopped short, when it did.
					"failure",
				]
			}
			on_failed: {
				to:      "stopped"
				because: "the walk stopped short or wrote no file, and the ending says which"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "done"}]
			}
			publishes: ["files_changed", "edit_summary"]
		}

		done: #StepDefinition & _templates.terminal_success & {
			description: "At least one file was written"
		}

		stopped: #StepDefinition & _templates.terminal_failure & {
			description: "The walk stopped short, or ended with no file written"
		}

		// Bail path: the rare case where begin_rewrite can't locate
		// the named target (file_ops's routing guarantees this, but
		// an invariant violation shouldn't crash the flow — we
		// capture the reasoning and close the session so the next
		// diagnose cycle sees a structured failure in the headline
		// chain rather than an unhandled error.

		capture_bail_reason: #StepDefinition & {
			action:      "capture_bail_turn"
			description: "Capture reasoning for bailing from the edit"
			context: {
				required: ["edit_session_id", "file_content", "file_path", "mode"]
			}
			turn: #Turn & {
				response_shape: "prose"
				sections: [
					{type: "role", template:        "personas/code_author", required: true},
					{type: "problem", template:     "patch/bail_capture_context", required: true},
					{type: "instruction", template: "patch/bail_capture_instruction", required: true},
					{type: "envelope",
						absent_means: "a prose answer has no format to state, so the renderer adds no envelope"},
				]
				response: {}
				transitions: {
					default:   "close_bail"
					no_answer: "close_bail"
				}
				// EFFORT 0 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md): a rare
				// one- or two-sentence explanation that routes nothing. The wrapper
				// action capture_bail_turn forwards it (agent/actions/ast_actions.py).
				config: effort:      0
				config: temperature: "t*0.4"
				retries: 3
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "close_bail"}]
			}
			publishes: ["bail_reason"]
		}

		close_bail: #StepDefinition & {
			action:      "close_edit_session"
			description: "Close session after capturing bail reasoning"
			context: {
				required: ["edit_session_id", "bail_reason"]
			}
			terminal: true
			status:   "bail"
			publishes: ["edit_summary"]
		}

		session_failed: #StepDefinition & _templates.terminal_failure & {
			description: "Could not start edit session"
		}
	}

	entry: "start_session"
}
