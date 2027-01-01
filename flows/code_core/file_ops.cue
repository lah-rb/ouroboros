// file_ops.cue — File Operations Lifecycle Orchestrator
//
// Owns the complete file operation lifecycle:
//   1. Route: check exists → create | (read + extract → patch | rewrite)
//   2. Validate: deterministic syntax/import/lint checks
//   3. Diagnose: a failed check goes to one nested diagnosis
//   4. Report: tail-call to mission_control with structured returns
//
// Three sub-flows, named after git semantics:
//   create  — file doesn't exist, generate from scratch
//   patch   — file exists, AST parsed, surgical symbol editing
//   rewrite — file exists, AST unavailable or structural change needed
//
// Only this flow communicates with mission_control. Sub-flows return
// FlowResults and never tail-call directly.

package ouroboros

file_ops: #FlowDefinition & {
	flow:    "file_ops"
	role:    "edit"
	version: 3
	description: """
		File operations lifecycle. Routes to create/patch/rewrite,
		validates output, diagnoses a failed check, reports to
		mission_control via structured returns.
		"""

	context_tier: "flow_directive"
	returns: {
		target_file:       {type: "string", from: "input.target_file_path"}
		files_changed:     {type: "list",   from: "context.files_changed",       optional: true}
		edit_summary:      {type: "string", from: "context.edit_summary",        optional: true}
		validation:        {type: "dict",   from: "context.validation_results",  optional: true}
		bail_reason:       {type: "string", from: "context.bail_reason",         optional: true}
		directive_report:  {type: "dict",   from: "context.directive_report",    optional: true}
	}

	projections: {
		file_context: _projections.file_context
	}

	input: {
		required: ["mission_id", "goal_id", "target_file_path", "flow_directive", "working_directory"]
		optional: [
			// What the failed checks printed; a creation has none to show.
			"error_output",
			"file_context",     // replaces relevant_notes — materialized by loop.py
			"mode",           // "fix" or "refactor", passed to patch/rewrite
			"prompt_variant", // "test_generation" etc, passed to create
			// true when every finding behind this dispatch is of a kind this
			// flow's own checks run again (the structural sweep sets it): the
			// localize rung may then answer "no change", and the checks judge
			// that answer. Absent, the answer is not offered.
			"own_checks_decide",
			// Phase A / D — structured operation spec from diagnose's
			// flat schema. target_symbol steers internal routing
			// (patch vs add_symbol vs rewrite). change_spec is the
			// authoring directive for whichever sub-flow runs.
			"target_symbol",
			"change_spec",
			"diagnosis_kind",
			// Structured import-fix declaration: the literal statement
			// accompanying diagnosis_kind == "module_fix". Routed on by
			// check_module_fix — no heuristic extraction from prose.
			"module_statement",
			// What happens to that line: add | remove | replace
			// (persistence.models.ModuleOperation; absent = add).
			"module_operation",
			// Multi-symbol patching (505 round). List of co-dependent
			// symbols in the same file that must change alongside
			// target_symbol. Forwarded to the patch sub-flow where
			// prepare_next_rewrite seeds the rewrite queue with them.
			"related_symbols",
		]
	}

	defaults: config: temperature: "t*0.6"

	steps: {

		// ══════════════════════════════════════════════════════════
		// Phase 1: Route — does the file exist?
		// ══════════════════════════════════════════════════════════

		check_exists: #StepDefinition & {
			action:      "read_files"
			description: "Check whether target file exists on disk"
			params: {
				target: {$ref: "input.target_file_path"}
			}
			resolver: {
				type: "rule"
				rules: [
					// Empty target → always create (the create flow will
					// infer the path from the directive or fail gracefully)
					{condition: "input.get('target_file_path', '') == ''", transition: "run_create"},
					{condition: "result.file_found == true", transition: "read_target"},
					{condition: "true", transition: "run_create"},
				]
			}
			may_publish: {
				target_file: "there is no such file"
			}
		}

		// ── Create path (file doesn't exist) ─────────────────────

		run_create: #StepDefinition & {
			action:      "flow"
			description: "File does not exist — create it"
			flow:        "create"
			input_map: {
				mission_id:       {$ref: "input.mission_id"}
				goal_id:          {$ref: "input.goal_id"}
				flow_directive:   {$ref: "input.flow_directive"}
				target_file_path: {$ref: "input.target_file_path"}
				file_context:     {$ref: "input.file_context"}
				prompt_variant:   {$ref: "input.prompt_variant", default: ""}
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "nothing was written, and the report says so with the cause"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "lookup_env"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
			publishes: ["files_changed", "edit_failure", "subflow_error"]
		}

		// ── Modify path (file exists) — read, extract, route ─────

		read_target: #StepDefinition & _templates.read_target_file & {
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.file_found == true", transition: "check_module_fix"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
		}

		// Pure reader of the diagnosis's structured module_fix declaration.
		// A missing module-level line (import, shebang, source/set) can't be
		// expressed by the symbol patch (it rewrites a function body, where a
		// top-level statement can't live). When diagnose declared kind ==
		// "module_fix" with a literal module_statement, route to the
		// module-frame editor; otherwise fall through to normal symbol routing.
		check_module_fix: #StepDefinition & {
			action:      "check_module_fix"
			description: "Route a declared module-class fix to the module-frame editor"
			context: required: ["target_file"]
			params: {
				target_file_path: {$ref: "input.target_file_path", default: ""}
				file_content:     {$ref: "context.target_file.content", default: ""}
				diagnosis_kind:   {$ref: "input.diagnosis_kind", default: ""}
				module_statement: {$ref: "input.module_statement", default: ""}
				module_operation: {$ref: "input.module_operation", default: ""}
				// Multi-part detection: a diagnosis that names a symbol
				// alongside the module line needs BOTH edits — the flag
				// routes the pass onward to symbol routing after the
				// module-frame edit succeeds.
				target_symbol: {$ref: "input.target_symbol", default: ""}
			}
			resolver: {
				type: "rule"
				rules: [
					// A line to remove that is not code (tool markup a reply
					// left in the file, tier arm of 2026-12-24): taken out as
					// it stands, or, when the file does not hold it or holds it
					// in more than one place, a failed dispatch that says so.
					// No symbol edit can reach such a line.
					{condition: "result.line_removal == 'take_out'", transition: "remove_module_line"},
					{condition: "result.line_removal == 'refused'", transition: "compile_report_failure"},
					// A module-level line to remove or replace (a star import,
					// a wrong import): the frame editor only adds or moves a
					// line, the patch edits symbols, so nothing else on this
					// path can take one out. The whole-file rewrite does, with
					// the directive and the diagnosis's change (its size gate
					// refuses a file too large; its retention guard passes an
					// edit that keeps every definition). Only for a line the
					// FILE holds at the top level (module_line_top_level, read
					// from the file by the action): a reply naming a line inside
					// a function is not a module fix and takes symbol routing.
					{condition: "result.is_module_fix == true and result.module_operation != 'add' and result.module_line_top_level == true", transition: "run_rewrite"},
					{condition: "result.is_module_fix == true", transition: "run_module_frame_edit"},
					{condition: "true", transition:                          "extract_symbols"},
				]
			}
			publishes: ["module_statement", "module_directive", "module_fix_symbol_continue"]
			may_publish: {
				bail_reason: "the line is a module-level fix, or none was asked for"
				headline: "the line is a module-level fix, or none was asked for"
			}
		}

		// Then the checks, like any edit: a file that still does not parse (a
		// second stray line) is diagnosed there, and the next dispatch takes
		// that one out.
		remove_module_line: #StepDefinition & {
			action:      "remove_module_line"
			description: "Take out a top-level line that is not code"
			context: {
				required: ["module_statement", "target_file"]
			}
			params: {
				target_file_path: {$ref: "input.target_file_path"}
				file_content:     {$ref: "context.target_file.content", default: ""}
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "the line was not taken out, and the report says so"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "lookup_env"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
			publishes: ["files_changed", "edit_summary"]
			may_publish: {
				headline: "the line was taken out"
				bail_reason: "the line was taken out"
			}
		}

		run_module_frame_edit: #StepDefinition & {
			action:      "flow"
			description: "Module-class fix — edit the module frame (bodies preserved)"
			flow:        "patch_module"
			input_map: {
				target_file_path:  {$ref: "input.target_file_path"}
				file_content:      {$ref: "context.target_file.content"}
				flow_directive:    {$ref: "input.flow_directive"}
				module_directive:  {$ref: "context.module_directive", default: ""}
				module_statement:  {$ref: "context.module_statement", default: ""}
				change_spec:       {$ref: "input.change_spec", default: ""}
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "the line was not edited, and the report says so"
			}
			resolver: {
				type: "rule"
				rules: [
					// Multi-part fix: the diagnosis also named a symbol to
					// change — continue the SAME pass into symbol routing so
					// the second half of the fix lands via patch instead of
					// being dropped (module splice alone can't touch bodies).
					// Via the RE-READ: the frame edit already wrote the file,
					// and everything downstream reads context.target_file,
					// which read_target loaded BEFORE that write.
					{condition: "result.status == 'success' and context.module_fix_symbol_continue == true", transition: "reread_after_module_fix"},
					{condition: "result.status == 'success'", transition: "lookup_env"},
					// Splice mismatch / frame not applicable → safe full-rewrite fallback.
					{condition: "result.status == 'full_rewrite_requested'", transition: "run_rewrite"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
			// module_frame_edited (true once the splice wrote): the dispatch's
			// latch, read by extract_symbols.
			may_publish: {
				files_changed: "the frame could not be edited: the file goes to a whole rewrite"
				module_frame_edited: "the frame could not be edited: the file goes to a whole rewrite"
				edit_summary: "the frame could not be edited: the file goes to a whole rewrite"
			}
		}

		// Refresh the file snapshot between the two halves of a multi-part
		// fix. WITHOUT THIS THE PASS REVERTS ITS OWN WRITE.
		//
		// patch_module writes the frame-edited file to disk, but its
		// file_ops-level invocation publishes only files_changed and
		// edit_summary — the sub-flow's file_content_updated never reaches
		// this context. Continuing straight to extract_symbols therefore
		// built the symbol table from the PRE-EDIT snapshot, run_patch
		// spliced into that same stale content, and write_patched_file wrote
		// it back — erasing the module line. The lint gate then re-reported
		// the identical error and the goal looped to the backstop (2026-07-27
		// poolside run, goal 1a7564ac: `import random` declared and written
		// FIVE times, absent every time).
		//
		// It must be target_file that is refreshed, not merely run_patch's
		// file_content: action_extract_symbol_bodies derives line/byte offsets
		// from this same value, so refreshing one and not the other would
		// splice v0's offsets into v1's bytes — silent off-by-one corruption,
		// strictly worse than the clean revert it replaced.
		//
		// Disk is the source of truth: effects.read_file opens fresh with no
		// cache, and the frame edit's write is the last thing to touch it.
		reread_after_module_fix: #StepDefinition & _templates.read_target_file & {
			description: "Re-read after the module-frame edit so both halves of the fix see the same file"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.file_found == true", transition: "extract_symbols"},
					// The module half DID land and files_changed is already
					// published, so a vanished file goes to validation to be
					// reported honestly — not compile_report_failure, which
					// would discard a successful edit.
					{condition: "true", transition: "lookup_env"},
				]
			}
		}

		extract_symbols: #StepDefinition & _templates.extract_symbols & {
			// Phase D (patch redesign): pass target_symbol through to
			// the action so it can report whether the diagnose-named
			// symbol exists in the file's AST. The result flags drive
			// the routing decision below.
			context: optional: ["target_symbol", "module_frame_edited"]
			params: {
				target_symbol: {$ref: "input.target_symbol", default: ""}
			}
			resolver: {
				type: "rule"
				rules: [
					// After this dispatch's module-frame edit (the second half
					// of a multi-part fix) the pass goes on only into a plain
					// symbol edit: the named symbol patched or added. Anything
					// else symbol routing would do (the localization rung, the
					// whole-file rewrite, a data patch) goes to validation with
					// what was written. This is what bounds the dispatch: the
					// module frame is edited at most once (check_module_fix or
					// the localization rung, and the rung only runs before it),
					// so the rung runs at most once too. Without it a target
					// that is not a symbol name went round localize -> frame
					// edit -> re-read -> localize: 24 localize and 25 frame
					// turns in one dispatch (lint-policy probe, F405-typo).
					{condition: "context.module_frame_edited == true and result.target_is_plain_symbol != true", transition: "lookup_env"},
					// Diagnose named a target that is not a symbol name
					// (`<module>`, a module-level line, a sentence describing
					// a deletion): a dispatch with no usable symbol. The
					// localization rung reads it beside the evidence and
					// routes to patch, to the module-frame editor (a
					// module-level change) or to the whole-file rewrite (the
					// floor). add_symbol can only insert: it took all three
					// in December and made none of the changes (one run
					// appended a second copy of the module).
					{condition: "result.target_symbol_named == true and result.target_symbol_is_identifier == false and result.symbols_extracted > 0", transition: "run_localize"},
					// The named symbol is defined more than once in the file (a
					// stub, a placeholder or a second copy beside the real one):
					// patch rewrites one definition and cannot delete the other,
					// and both such dispatches in the lint-policy probe looped 29
					// turns (F811-stub-wins, F811-placeholder-first). The whole-
					// file rewrite, given the diagnosis's change, can remove a
					// copy (F811-second-copy was repaired there); the module-frame
					// editor cannot (it must keep every body it is given).
					{condition: "result.target_symbol_named == true and result.target_symbol_redefined == true and result.symbols_extracted > 0", transition: "run_rewrite"},
					// A name the file already binds without defining it as a
					// symbol (an import, a local variable, a parameter) is not
					// a symbol to add: add_symbol defined it a second time in
					// the lint-policy probe (an imported VERSION, F401-init-
					// reexport; a loop variable `O`, E741-loop: both F811).
					// The localization rung reads it beside the evidence.
					{condition: "result.target_symbol_named == true and result.target_name_bound == true and result.symbols_extracted > 0", transition: "run_localize"},
					// Diagnose named a symbol AND it's missing from the
					// file's AST → add_symbol (new capability; avoids
					// routing enhancement-shaped fixes through full
					// file rewrite, which introduces the duplicate-
					// definition class of regression).
					{condition: "result.target_symbol_named == true and result.target_symbol_in_ast == false and result.symbols_extracted > 0", transition: "run_add_symbol"},
					// Named symbol present in the AST → patch (modify
					// existing). Patch structurally REQUIRES a target
					// symbol — begin_rewrite bails without one, so
					// symbol-less dispatches must never land here
					// (cfe3a21a run: a symbol-less structural fix
					// looped patch-bail for 44 cycles).
					{condition: "result.target_symbol_named == true and result.symbols_extracted > 0", transition: "run_patch"},
					// Data file (no AST symbols) → surgical data_ops
					// patch instead of regenerating the whole file. Falls
					// back to run_rewrite on any miss, so this is additive.
					{condition: "result.data_patch_eligible == true", transition: "run_data_patch"},
					// No named symbol but the file HAS editable symbols →
					// the localization rung: one cheap eval of the error
					// evidence picks the most likely in-file target, so a
					// symbol-less dispatch lands as a PATCH instead of the
					// whole-file rewrite (the ladder's 5x-cost hammer —
					// 9.4 min/call on dense mistral). Deliberately an LLM
					// eval, not a deterministic line→symbol map: a wrong
					// deterministic pick would repeat forever. The action
					// falls through instantly (no inference) when there is
					// no error evidence to localize from.
					{condition: "result.symbols_extracted > 0", transition: "run_localize"},
					// AST unavailable or no editable symbols → rewrite.
					// The whole-file turn sees the flow_directive, so
					// fix-or-defer decisions (e.g. structural import
					// review) reach a flow that can act on them.
					{condition: "true", transition: "run_rewrite"},
				]
			}
		}

		run_localize: #StepDefinition & {
			action:      "localize_fix_target"
			description: "Eval error evidence → most likely in-file target (pre-rewrite rung)"
			context: {
				// target_file: to tell a top-level line from one inside a symbol.
				required: ["symbol_table", "target_file"]
			}
			params: {
				target_file_path: {$ref: "input.target_file_path"}
				error_output:     {$ref: "input.error_output", default: ""}
				flow_directive:   {$ref: "input.flow_directive", default: ""}
				// A diagnosed target that is not a symbol name, and the
				// change it asked for: evidence beside error_output.
				named_target: {$ref: "input.target_symbol", default: ""}
				change_spec:  {$ref: "input.change_spec", default: ""}
				own_checks_decide: {$ref: "input.own_checks_decide", default: false}
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.localized_symbol_in_ast == true", transition: "run_patch"},
					// Nothing in this file should change (2026-12-25): no
					// writer runs and the checks have the last word, as after
					// an edit. A finding that still blocks goes to the
					// diagnosis; one whose pass is spent is a note. data_patch's
					// no_change goes to the rewrite instead (run_data_patch):
					// there a diagnosis asked for the change and the parse
					// check cannot tell whether it was needed.
					{condition: "result.localized_no_change == true", transition: "lookup_env"},
					// A top-level line to remove or replace: the whole-file
					// rewrite (see check_module_fix); any other line the rung
					// names is a module-frame edit, as before.
					{condition: "result.localized_module_fix == true and result.module_operation != 'add' and result.module_line_top_level == true", transition: "run_rewrite"},
					{condition: "result.localized_module_fix == true", transition: "run_module_frame_edit"},
					// No evidence / no parse / invented symbol → the old
					// behavior: whole-file rewrite as the floor.
					{condition: "true", transition: "run_rewrite"},
				]
			}
			may_publish: {
				module_directive: "the fix is not a module-level line"
				module_statement: "the fix is not a module-level line"
				localized_change_spec: "no place to change was found"
				localized_symbol: "the fix is not inside one symbol"
				edit_summary: "a place to change was found, or none could be named"
			}
		}

		run_patch: #StepDefinition & {
			action:      "flow"
			description: "AST parsed — surgical symbol editing"
			flow:        "patch"
			input_map: {
				file_path:         {$ref: "input.target_file_path"}
				file_content:      {$ref: "context.target_file.content"}
				symbol_table:      {$ref: "context.symbol_table"}
				// The localization rung's pick wins when it ran (the
				// symbol-less path); diagnosis-named dispatches arrive
				// here directly with the input field populated.
				target_symbol:     {$ref: "context.localized_symbol", fallback: [{$ref: "input.target_symbol"}, ""]}
				change_spec:       {$ref: "context.localized_change_spec", fallback: [{$ref: "input.change_spec"}, ""]}
				// Multi-symbol patching (505 round). prepare_next_rewrite
				// reads this and seeds the rewrite queue with
				// target_symbol followed by these related symbols, so
				// they're rewritten together as an atomic batch.
				related_symbols:   {$ref: "input.related_symbols", default: []}
				flow_directive:    {$ref: "input.flow_directive"}
				mode:              {$ref: "input.mode", default: "fix"}
				file_context:      {$ref: "input.file_context"}
				working_directory: {$ref: "input.working_directory"}
				// Fresh dispatches (structural sweep, functional fix) have no
				// in-pass validation_results yet — fall back to the dispatch's
				// error_output so the fix prompt sees the actual gate output
				// (import traceback / lint finding) instead of an empty section.
				validation_errors: {$ref: "context.validation_results", fallback: [{$ref: "input.error_output"}, ""]}
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "nothing was written, and the report says so with the cause"
			}
			resolver: {
				type: "rule"
				rules: [
					// patch ends success, bail or failed (its terminals).
					{condition: "result.status == 'success'", transition: "next_import_fix"},
					{condition: "result.status == 'bail'", transition: "compile_report_bail"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
			publishes: ["files_changed", "edit_summary"]
			may_publish: {
				bail_reason: "the symbols were rewritten"
				needed_imports: "no symbol was rewritten"
			}
		}

		// Phase D (patch redesign): insert a new symbol into an
		// existing file. Picked when diagnose named a target_symbol
		// that isn't in the file's current AST — i.e. the "add a
		// handler for X" / "add a helper" case. Avoids routing
		// enhancement-shaped fixes through full file rewrite.

		run_add_symbol: #StepDefinition & {
			action:      "flow"
			description: "Target symbol missing from AST — insert new symbol"
			flow:        "add_symbol"
			input_map: {
				file_path:       {$ref: "input.target_file_path"}
				file_content:    {$ref: "context.target_file.content"}
				symbol_table:    {$ref: "context.symbol_table"}
				flow_directive:  {$ref: "input.flow_directive"}
				target_symbol:   {$ref: "input.target_symbol", default: ""}
				change_spec:     {$ref: "input.change_spec", default: ""}
				mode:            {$ref: "input.mode", default: "fix"}
				file_context:    {$ref: "input.file_context"}
				working_directory: {$ref: "input.working_directory"}
				// Fresh dispatches (structural sweep, functional fix) have no
				// in-pass validation_results yet — fall back to the dispatch's
				// error_output so the fix prompt sees the actual gate output
				// (import traceback / lint finding) instead of an empty section.
				validation_errors: {$ref: "context.validation_results", fallback: [{$ref: "input.error_output"}, ""]}
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "nothing was written, and the report says so with the cause"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "next_import_fix"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
			publishes: ["files_changed", "edit_summary", "needed_imports", "subflow_error"]
			may_publish: {
				edit_failure: "the symbol was inserted"
			}
		}

		// ── An import a symbol edit asked for ─────────────────────
		//
		// A symbol edit splices one symbol; an import it needs cannot live
		// there. add_symbol and patch take a reply's leading import lines
		// off the symbol and publish them as needed_imports ({file,
		// statement}); here each file's imports go through the module-frame
		// editor (the same patch_module the module_fix route uses), one file
		// per lap, on the file as the symbol edit left it. The list only
		// shrinks, so the lap ends; then validation, as after any edit.
		next_import_fix: #StepDefinition & {
			action:      "next_import_fix"
			description: "Take the next file whose symbol edit asked for an import"
			context: optional: ["needed_imports"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.has_import_fix == true", transition: "run_import_frame_edit"},
					{condition: "true", transition: "lookup_env"},
				]
			}
			publishes: ["needed_imports"]
			may_publish: {
				module_directive: "no import is left to add"
				import_fix_file: "no import is left to add"
				module_statement: "no import is left to add"
				import_fix_content: "no import is left to add"
			}
		}

		// Publishes nothing: the symbol edit's files_changed and edit_summary
		// already name the file and stand as the pass's record. An import that
		// does not land is a failed edit: the symbol now names something its
		// module does not bind.
		run_import_frame_edit: #StepDefinition & {
			action:      "flow"
			description: "Add the import a symbol edit asked for (module-frame edit)"
			flow:        "patch_module"
			context: required: ["import_fix_file", "import_fix_content", "module_directive", "module_statement"]
			input_map: {
				target_file_path: {$ref: "context.import_fix_file"}
				file_content:     {$ref: "context.import_fix_content"}
				flow_directive:   {$ref: "input.flow_directive"}
				module_directive: {$ref: "context.module_directive", default: ""}
				module_statement: {$ref: "context.module_statement", default: ""}
				change_spec:      {$ref: "input.change_spec", default: ""}
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "the import the new code needs was not added, and the report says so"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "next_import_fix"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
		}

		// Data file — surgical path-scoped patch via data_ops. On any
		// miss the sub-flow returns full_rewrite_requested and we fall back to
		// run_rewrite, so the worst case is one cheap translation turn before
		// today's behavior. The inherited lookup_env → run_data_check parse
		// gate validates the result.
		run_data_patch: #StepDefinition & {
			action:      "flow"
			description: "Data file — surgical path-scoped patch (data_ops)"
			flow:        "data_patch"
			input_map: {
				target_file_path:  {$ref: "input.target_file_path"}
				file_content:      {$ref: "context.target_file.content"}
				change_spec:       {$ref: "input.change_spec", default: ""}
				flow_directive:    {$ref: "input.flow_directive"}
				file_context:      {$ref: "input.file_context"}
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "nothing was written, and the report says so with the cause"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "lookup_env"},
					{condition: "result.status == 'full_rewrite_requested'", transition: "run_rewrite"},
					// Here the data file IS the diagnosed target, so a translator
					// that finds nothing to change does not get the last word:
					// the rewrite decides, as it did when this arrived as an
					// empty op list.
					{condition: "result.status == 'no_change'", transition: "run_rewrite"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
			may_publish: {
				files_changed: "no surgical edit was made"
				edit_summary: "no surgical edit was made"
			}
		}

		run_rewrite: #StepDefinition & {
			action:      "flow"
			description: "AST unavailable — complete file replacement"
			flow:        "rewrite"
			input_map: {
				mission_id:        {$ref: "input.mission_id"}
				goal_id:           {$ref: "input.goal_id"}
				flow_directive:    {$ref: "input.flow_directive"}
				working_directory: {$ref: "input.working_directory"}
				target_file_path:  {$ref: "input.target_file_path"}
				file_context:      {$ref: "input.file_context"}
				// Fresh dispatches (structural sweep, functional fix) have no
				// in-pass validation_results yet — fall back to the dispatch's
				// error_output so the fix prompt sees the actual gate output
				// (import traceback / lint finding) instead of an empty section.
				validation_errors: {$ref: "context.validation_results", fallback: [{$ref: "input.error_output"}, ""]}
				// The change the diagnosis (or the localization rung) asked for:
				// a dispatch the patch cannot carry (a target defined twice)
				// keeps its instruction on the way to the whole-file rewrite.
				change_spec: {$ref: "context.localized_change_spec", fallback: [{$ref: "input.change_spec"}, ""]}
				// The module-level line the rewrite is for, when one routed
				// here: a line to remove or replace, or one the frame editor
				// could not splice.
				module_directive: {$ref: "context.module_directive", default: ""}
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "nothing was written, and the report says so with the cause"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "lookup_env"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
			publishes: ["files_changed", "edit_failure", "subflow_error"]
			may_publish: {
				headline: "the file was written"
				edit_refused: "the file was written"
			}
		}

		// ══════════════════════════════════════════════════════════
		// Phase 2: Validate — deterministic checks via env config
		// ══════════════════════════════════════════════════════════

		lookup_env: #StepDefinition & {
			action:      "lookup_validation_env"
			description: "Check .agent/env.json for language-specific validation commands"
			params: {
				target: {$ref: "input.target_file_path"}
			}
			resolver: {
				type: "rule"
				rules: [
					// Structured data file (.yaml/.json/.toml) → built-in
					// parse-validity check (the data analog of the syntax gate).
					{condition: "result.is_data_file == true", transition: "run_data_check"},
					{condition: "result.env_found == true", transition: "run_checks"},
					{condition: "result.skip_validation == true", transition: "compile_report_success"},
					{condition: "true", transition: "run_set_env"},
				]
			}
			may_publish: {
				validation_commands: "the file has no commands: it is data, needs none, or none are known yet"
			}
		}

		run_data_check: #StepDefinition & {
			action:      "check_data_file"
			description: "Parse-validity check for a structured data file (yaml/json/toml)"
			params: {
				target: {$ref: "input.target_file_path"}
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.all_passing == true", transition: "compile_report_success"},
					// Malformed data file blocks like a syntax error → diagnosis.
					{condition: "result.syntax_failed == true", transition: "check_diagnose_budget"},
					{condition: "true", transition: "compile_report_success"},
				]
			}
			publishes: ["validation_results", "validation_output"]
		}

		run_set_env: #StepDefinition & {
			action:      "flow"
			description: "Unknown file type — infer validation tooling"
			flow:        "set_env"
			input_map: {
				working_directory: {$ref: "input.working_directory"}
				target_file_path:  {$ref: "input.target_file_path"}
				mission_id:        {$ref: "input.mission_id"}
			}
			on_failed: {
				to:      "compile_report_success"
				because: "no checks are known for the file, so the edit is reported as it landed, unchecked"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success' and meta.attempt <= 1", transition: "lookup_env"},
					{condition: "true", transition: "compile_report_success"},
				]
			}
		}

		run_checks: #StepDefinition & {
			action:      "run_validation_checks_from_env"
			description: "Execute deterministic syntax/import/lint checks (every changed file)"
			context: {
				required: ["validation_commands"]
				// Cross-file patches change multiple files; validate
				// each of them, not just the dispatch target.
				optional: ["files_changed"]
			}
			params: {
				target: {$ref: "input.target_file_path"}
				files:  {$ref: "context.files_changed", default: []}
				// The goal whose review record the check policy reads (and
				// whose one-pass kinds a block spends).
				goal_id: {$ref: "input.goal_id", default: ""}
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.all_passing == true", transition: "compile_report_success"},
					// Every failure that blocks goes to one nested diagnosis
					// (check_diagnose_budget → escalate_diagnose), whose report the
					// next sweep maps to the fix. A file that does not parse:
					{condition: "result.syntax_failed == true", transition: "check_diagnose_budget"},
					// The edit broke program startup (smoke command fails on a
					// previously-bootable program) — diagnosed in THIS dispatch
					// rather than letting the gate find the wreck N cycles later
					// (observed live: one bad edit cascaded into 9 reopened goals).
					{condition: "result.smoke_failed == true", transition: "check_diagnose_budget"},
					// Any other finding that blocks. `block_reason` is the check
					// policy's verdict (flows/shared/check_policy.cue,
					// agent/check_policy.py), the one the structural sweep and the
					// re-certification reach for the same findings, with the
					// dispatch goal's review record: a one-pass kind or code
					// blocks once per goal (spent by this check) and then proceeds
					// with a note; a code that blocks until fixed (F821, F811...)
					// blocks every time; a note never blocks.
					// `has_issues` is true for every non-required failure, so it
					// cannot tell a blocking finding from a note: routing on it
					// reported `F821 Undefined name 'Parser'` as a success
					// (glm-4.7-flash, 2026-07-31).
					{condition: "result.block_reason != '' and result.block_reason != 'syntax'", transition: "check_diagnose_budget"},
					// Failures that do not block now: recorded as notes.
					{condition: "result.has_issues == true", transition: "log_and_report_success"},
				]
			}
			publishes: ["validation_results"]
			may_publish: {
				validation_output: "there was nothing to run"
			}
		}

		// ══════════════════════════════════════════════════════════
		// Phase 3: Diagnose a failed check
		// ══════════════════════════════════════════════════════════
		//
		// A failed check goes straight to the diagnosis, which can act: its
		// report becomes the next dispatch's fix. There is no read-only
		// escalation before it. That hop (the shared `escalate` flow) could
		// not write, and "resolved" needed a passing command, so on a code
		// fault it always deferred: in the lint-policy probe (2026-12-12) it
		// ran in 12 of 73 cases and, with the diagnosis behind it, took 262 of
		// 561 model turns; in the December runs all 4 of its firings ended
		// deferred. Nothing after the diagnosis returns to the checks, so one
		// dispatch runs the checks once and diagnoses at most once.

		check_diagnose_budget: #StepDefinition & {
			action:      "noop"
			description: "Check if diagnosis attempts remain (max 1)"
			resolver: {
				type: "rule"
				rules: [
					{condition: "meta.attempt <= 1", transition: "escalate_diagnose"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
		}

		// A completed diagnosis ends at diagnose_issue's `done`, whose
		// declared status is "diagnosed". Its directive_report (the
		// structured diagnosis) is published here so report_diagnosed hands
		// it to mission_control, which attaches it to the goal; the next
		// sweep maps it to the fix.
		escalate_diagnose: #StepDefinition & {
			action:      "flow"
			description: "A check failed after the edit — deep diagnosis"
			flow:        "diagnose_issue"
			context: required: ["validation_results", "validation_output"]
			input_map: {
				mission_id:        {$ref: "input.mission_id"}
				goal_id:           {$ref: "input.goal_id"}
				target_file_path:  {$ref: "input.target_file_path"}
				flow_directive:    "Diagnose why the validation checks fail after this edit"
				working_directory: {$ref: "input.working_directory"}
				error_description: "The validation checks failed after the edit"
				error_output:      {$ref: "context.validation_output", default: ""}
				// Not file_context: diagnose_issue builds its own, of the file
				// as this edit left it.
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "the checks failed and no diagnosis came of it: the report says the edit failed"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'diagnosed'", transition: "note_failed_edit"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
			publishes: ["directive_report"]
		}

		// The diagnosis is what this dispatch hands back, and it does not say
		// that an edit was tried and failed: record that on it, with the
		// checks that failed, for the goal's failed attempts.
		note_failed_edit: #StepDefinition & {
			action:      "note_failed_edit"
			description: "Record the edit the diagnosis is about on its report"
			context: {
				required: ["directive_report", "validation_results"]
			}
			params: {
				target_file_path: {$ref: "input.target_file_path"}
				target_symbol:    {$ref: "input.target_symbol", default: ""}
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "report_diagnosed"}]
			}
			publishes: ["directive_report"]
		}

		// ══════════════════════════════════════════════════════════
		// Phase 4: Report to mission_control
		// ══════════════════════════════════════════════════════════

		log_and_report_success: #StepDefinition & {
			action:      "log_validation_notes"
			description: "Log non-blocking issues as notes, then compile report"
			context: {
				// target_file_path: the lint_warning note tags the target file
				// so _filter_notes_for_file surfaces it next time the file is
				// touched (the 2026-08-02 wire-up of a write-only channel).
				required: ["validation_results", "target_file_path"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "compile_report_success"}]
			}
		}

		// ── Compile directive reports before tail-call ─────────────

		compile_report_success: #StepDefinition & {
			action:      "compile_directive_report"
			description: "Summarize successful file operation for goal report"
			context: optional: ["files_changed", "edit_summary", "validation_results", "headline"]
			params: {
				flow_name: "file_ops"
				status:    "success"
				// 902 round: the report needs to carry target_file /
				// target_symbol / change_spec so the downstream
				// FailedAttempt created after a patch that didn't
				// resolve the test can surface the exact symbol we
				// just touched. The action previously only read
				// these from a ``diagnosis`` dict in context (present
				// only in diagnose_issue's reports), so file_ops
				// reports landed with empty symbol fields, which
				// collapsed the "Prior attempts" section's
				// target-repeat signal from symbol-level to
				// file-level and let the model repeat the same
				// symbol target 10+ times without the critical
				// warning firing. Passing flow inputs as params
				// routes them through step_input.params; the action
				// reads them there as a fallback.
				target_file_path: {$ref: "input.target_file_path", default: ""}
				target_symbol:    {$ref: "input.target_symbol", default: ""}
				change_spec:      {$ref: "input.change_spec", default: ""}
				diagnosis_kind:   {$ref: "input.diagnosis_kind", default: ""}
				module_statement: {$ref: "input.module_statement", default: ""}
				module_operation: {$ref: "input.module_operation", default: ""}
				related_symbols:  {$ref: "input.related_symbols", default: []}
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "report_success"}]
			}
			publishes: ["directive_report"]
		}

		compile_report_failure: #StepDefinition & {
			action:      "compile_directive_report"
			description: "Summarize failed file operation for goal report"
			// edit_failure / subflow_error: why nothing was written, or the
			// write flow's own crash. The report says it as it is.
			context: optional: ["validation_results", "bail_reason", "files_changed", "edit_summary", "headline", "edit_refused", "edit_failure", "subflow_error"]
			params: {
				flow_name: "file_ops"
				status:    "failed"
				target_file_path: {$ref: "input.target_file_path", default: ""}
				target_symbol:    {$ref: "input.target_symbol", default: ""}
				change_spec:      {$ref: "input.change_spec", default: ""}
				diagnosis_kind:   {$ref: "input.diagnosis_kind", default: ""}
				module_statement: {$ref: "input.module_statement", default: ""}
				module_operation: {$ref: "input.module_operation", default: ""}
				related_symbols:  {$ref: "input.related_symbols", default: []}
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "report_failure"}]
			}
			publishes: ["directive_report"]
		}

		// ── Tail-call terminal steps ──────────────────────────────

		report_success: #StepDefinition & _templates.return_to_director & {
			description: "File operation completed successfully"
			context: {
				required: ["directive_report"]
				optional: ["files_changed", "edit_summary"]
			}
			tail_call: input_map: last_status: "success"
		}

		report_failure: #StepDefinition & _templates.return_to_director & {
			description: "File operation failed"
			context: {
				required: ["directive_report"]
				optional: ["validation_results"]
			}
			tail_call: input_map: last_status: "failed"
		}

		report_diagnosed: #StepDefinition & _templates.return_to_director & {
			description: "Diagnosis complete — its report goes to the goal"
			context: required: ["directive_report"]
			tail_call: input_map: last_status: "diagnosed"
		}

		compile_report_bail: #StepDefinition & {
			action:      "compile_directive_report"
			description: "Summarize bailed file operation for goal report"
			context: required: ["bail_reason", "edit_summary"]
			params: {
				flow_name: "file_ops"
				status:    "failed"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "report_bail"}]
			}
			publishes: ["directive_report"]
		}

		report_bail: #StepDefinition & {
			action:      "push_note"
			description: "No applicable changes found"
			context: {
				required: ["bail_reason", "directive_report"]
			}
			params: {
				content_key: "bail_reason"
				category:    "approach_rejected"
				// target_file_path is the note's structural link back to
				// the file the editor rejected. _filter_notes_for_file in
				// projections.py looks for the file path in note.tags
				// when surfacing per-file notes; without this, bail notes
				// are effectively invisible to file-targeted consumers
				// (and only reachable via the category allowlist in the
				// project-wide projection). Empty strings are filtered
				// out by action_push_note.
				tags: [
					"bail",
					"wrong_target",
					"unchanged",
					{$ref: "input.target_file_path", default: ""},
				]
				source_flow: "file_ops"
			}
			tail_call: {
				flow: "mission_control"
				input_map: {
					mission_id:   {$ref: "input.mission_id"}
					last_goal_id: {$ref: "input.goal_id", default: ""}
					last_status:  "failed"
				}
			}
		}
	}

	entry: "check_exists"
}
