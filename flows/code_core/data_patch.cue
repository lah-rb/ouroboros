// data_patch.cue — Surgical path-scoped editing of a data file (YAML/TOML/JSON).
//
// Part of the file_ops family:
//   file_ops (orchestrator) → create | patch | add_symbol | data_patch | rewrite
//
// Called by file_ops when the target is a data file (no AST symbols, so
// patch/add_symbol don't apply). Instead of regenerating the whole file (the
// rewrite path — a 16KB world_data.yaml cost ~160s × 7 in one run), this turns
// the prose change_spec into a few path-scoped data_ops and applies them with
// comments/order preserved. STRICTLY ADDITIVE: any miss publishes
// full_rewrite_requested and file_ops falls back to the existing rewrite.
//
// TOML and JSON joined YAML on 2026-08-10, after a manifest edit routed to the
// module-frame editor for want of a data backend and spliced `pytest = "^7.4"`
// into a PEP 621 pyproject.toml.

package ouroboros

data_patch: #FlowDefinition & {
	flow:    "data_patch"
	role:    "edit"
	version: 1
	description: """
		Surgical path-scoped edit of a data file via data_ops. Translates
		the prose change_spec into structured operations (set/add/remove/move at
		RFC-6901 pointers), dry-runs them, and writes the result — preserving
		comments and key order. Falls back to full rewrite on any miss.
		"""

	context_tier: "session_task"
	returns: {
		files_changed: {type: "list",   from: "context.files_changed", optional: true}
		edit_summary:  {type: "string", from: "context.edit_summary",  optional: true}
		// The hop's own keys, for callers that must not let this sub-flow's
		// publish REPLACE their own accumulated keys — patch's cross-file
		// walk already carries files_changed for the code files it edited,
		// so its data hop publishes these and finalize_edit_session merges
		// them in: data_files_changed (the file, when written) and data_edit
		// (what the hop did to its file, typed: DataEdit in
		// agent/actions/data_ops_actions.py, changed / no_change / not_done).
		// Published by the steps under these same names (2026-11-18): as
		// aliases of the two returns above they existed only under
		// `_returns`, and a parent step only receives keys found in the
		// sub-flow's CONTEXT, so the walk never received either one.
		data_files_changed: {type: "list", from: "context.data_files_changed", optional: true}
		data_edit:          {type: "dict", from: "context.data_edit",          optional: true}
	}

	input: {
		required: ["target_file_path", "file_content", "flow_directive"]
		optional: ["change_spec", "file_context"]
	}

	defaults: config: temperature: "t*0.3"

	steps: {

		translate_ops: #StepDefinition & {
			action:      "translate_data_ops_turn"
			description: "Translate the prose change_spec into structured data ops; dry-run them"
			params: {
				target_file_path: {$ref: "input.target_file_path"}
				file_content:      {$ref: "input.file_content", default: ""}
				change_spec:       {$ref: "input.change_spec", default: ""}
				flow_directive:    {$ref: "input.flow_directive", default: ""}
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.ops_ready == true", transition: "apply_ops"},
					// The file is context for the change, not part of it.
					{condition: "result.status == 'no_change'", transition: "no_change"},
					{condition: "true", transition:                     "request_rewrite"},
				]
			}
			may_publish: {
				data_patched_text: "no surgical edit: none is needed, or the file goes to a whole rewrite"
				data_edit: "the edit is ready, and is booked when it is made"
				data_ops_summary: "no surgical edit: none is needed, or the file goes to a whole rewrite"
				data_ops_authored: "no surgical edit: none is needed, or the file goes to a whole rewrite"
			}
		}

		apply_ops: #StepDefinition & {
			action:      "apply_data_ops"
			description: "Write the dry-run-validated patched file"
			context: {
				// data_ops_summary: translate_ops's op count, the edit_summary.
				// data_ops_authored: the values the ops wrote, the text the
				// write path's elision guard reads.
				required: ["data_patched_text", "data_ops_summary", "data_ops_authored"]
			}
			params: {
				target_file_path: {$ref: "input.target_file_path"}
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "finalize"},
					{condition: "true", transition:                       "request_rewrite"},
				]
			}
			may_publish: {
				data_files_changed: "the edit was not made: the file goes to a whole rewrite"
				files_changed: "the edit was not made: the file goes to a whole rewrite"
				data_edit: "the edit was not made: the file goes to a whole rewrite"
				edit_summary: "the edit was not made: the file goes to a whole rewrite"
			}
		}

		finalize: #StepDefinition & _templates.terminal_success & {
			description: "Data patch applied"
		}

		// Defer to the full rewrite path. file_ops' run_data_patch resolver
		// routes this status to run_rewrite — so a miss costs one cheap
		// translation turn, never a worse outcome than today.
		// The translator read the file and the change and found nothing to
		// change here. Its own status: file_ops (the file is the diagnosed
		// target) still falls back to the rewrite; the patch walk books it
		// and moves on.
		no_change: #StepDefinition & {
			action:      "noop"
			description: "Nothing in this file is part of the change"
			terminal:    true
			status:      "no_change"
		}

		request_rewrite: #StepDefinition & {
			action:      "noop"
			description: "Data patch not applicable — defer to full rewrite"
			terminal:    true
			status:      "full_rewrite_requested"
		}
	}

	entry: "translate_ops"
}
