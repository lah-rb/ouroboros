// templates.cue — Ouroboros Step Templates
//
// Hidden (_templates) reusable step configurations. Each is an open struct
// that unifies cleanly with #StepDefinition. Not exported to JSON.
//
// Usage:
//   steps: {
//       my_step: #StepDefinition & _templates.some_template & {
//           resolver: {type: "rule", rules: [...]}
//           // any overrides
//       }
//   }

package ouroboros

_templates: {

	// ── Tool-loop budget gate ─────────────────────────────────
	//
	// One gate for a memoryful tool loop (escalate, classify,
	// deep_search). Every lap — a tool action (bumps _turn_key) or a
	// correction (bumps _corrections_key) — routes here, and the loop
	// concludes when either reaches its limit. The two numbers are the loop's own,
	// declared once in its flow and passed to the seed step as
	// params.tool_budget for the prompt, so the rule, the prompt and
	// the Python can no longer drift apart (the diagnose 8-vs-10 drift
	// was the cautionary tale). The actions hold no limits.
	//
	// Usage:
	//   check_budget: #StepDefinition & _templates.tool_loop_gate & {
	//       _turn_key: "x_turn", _corrections_key: "x_corrections"
	//       _budget: _x_budget, _correction_limit: _x_correction_limit
	//       _conclude: "conclude", _continue: "work"
	//   }
	tool_loop_gate: {
		_turn_key:         string
		_corrections_key:  string
		_budget:           int
		_correction_limit: int
		_conclude:         string
		_continue:         string
		action:            "noop"
		description:       "Tool-loop gate (\(_budget) actions, \(_correction_limit) corrections)"
		context: required: [_turn_key, _corrections_key]
		resolver: {
			type: "rule"
			rules: [
				{condition: "context.get('\(_turn_key)', 0) >= \(_budget) or context.get('\(_corrections_key)', 0) >= \(_correction_limit)", transition: _conclude},
				{condition: "true", transition: _continue},
			]
		}
		...
	}

	// ── Note Persistence ──────────────────────────────────────

	push_note: {
		action: "push_note"
		context: {
			required: [...string] | *[]
			optional: [...string] | *[]
			...
		}
		params: {
			category:    string
			content_key: string
			...
		}
		...
	}

	// ── File Operations ───────────────────────────────────────

	write_files: {
		action: "apply_multi_file_changes"
		context: {
			required: ["inference_response"]
			optional: [...string] | *[]
			...
		}
		params: {
			content_key: string | *"inference_response"
			...
		}
		// LOAD-BEARING: the caller's report names the files, and a report
		// that names some arms the regression sweep.
		// edit_failure: why nothing was written.
		publishes: ["files_changed", "edit_failure"]
		...
	}

	// The failed end of a flow that writes: it says why nothing was written,
	// and the caller's report says it to the goal.
	edit_failed: {
		action: "name_edit_failure"
		// What the turn said of itself. A flow that failed before its turn ran,
		// or that names the failure itself, states its own.
		_requires: [...string] | *["inference_error", "inference_truncated", "inference_tokens_generated"]
		_may_have: [...string] | *["edit_failure"] // a write that was tried says why
		context: {
			required: [for k in _requires {k}]
			optional: [for k in _may_have {k}]
		}
		terminal: true
		status:   "failed"
		...
	}

	// ── Batch slice ───────────────────────────────────────────
	//
	// The step after a batch generation (build_structure and the
	// contract_swarm builders): slice FILE blocks, diff against the
	// blueprint, write the declared files. Set `description` at the use
	// site, and `_resample: true` where the generator step is named
	// generate_all_files and may be re-run.
	//
	// degenerate + request_id are the salvage keys: a server-aborted
	// generation returns no text, but its partial work sits in the
	// runaway capture keyed by request id, and completed FILE blocks
	// slice out of it (bartowski 2026-08-02: 8/9 files discarded whole,
	// rebuilt serially for nothing).
	//
	// RUNG 2 (`_resample`). tokens_generated is LOAD-BEARING, not
	// telemetry: the action asks whether this attempt cost less than the
	// serial fallback it would trigger, and _build_step_input filters
	// context to what a step declares — undeclared, the cost reads as
	// unknown and the action never resamples. Declared WITHOUT the
	// retry rule, a cheap partial attempt would be discarded unwritten
	// with nothing routing back to regenerate it; so the key and the
	// rule come together. The action applies the budget test and its
	// own attempt cap; meta.attempt repeats the cap here as a HARD loop
	// stop, so the cycle terminates even if that check ever regresses.
	// Safe to re-enter: a resampled attempt wrote nothing.
	slice_batch: {
		_resample: bool | *false
		action:    "slice_batch_files"
		context: {
			required: [
				"inference_response", "mission",
				"inference_truncated", "inference_degenerate", "inference_request_id",
				if _resample {"inference_tokens_generated"},
			]
		}
		resolver: {
			type: "rule"
			rules: [
				if _resample {{condition: "result.retry_batch == true and meta.attempt < 3", transition: "generate_all_files"}},
				// The action stops at its own bound, so this is the loop's
				// hard stop: such an attempt wrote nothing and has no manifest.
				if _resample {{condition: "result.retry_batch == true", transition: "report_failed"}},
				{condition: "result.files_written > 0", transition: "lookup_env"},
				// Nothing written (empty/unsliceable response) — record
				// the attempt so the sweep falls back to serial.
				{condition: "true", transition: "apply_results"},
			]
		}
		may_publish: {
			primary_code_file: "the batch is asked for again, and this attempt wrote nothing"
			files_changed: "the batch is asked for again, and this attempt wrote nothing"
			batch_manifest: "the batch is asked for again, and this attempt wrote nothing"
		}
		...
	}

	// ── Batch build: env bootstrap and gates ──────────────────
	//
	// Shared by build_structure (code_core) and the three contract_swarm
	// builders, after their files are written.

	// Env bootstrap mirrors file_ops: a fresh mission has no
	// .agent/env.json yet, and without it the code-file gates would
	// pass vacuously. set_env infers the tooling once; the batch
	// checks action then reads the full env config itself.
	lookup_env: {
		action:      "lookup_validation_env"
		description: "Ensure validation tooling is configured for the project language"
		context: {
			required: ["primary_code_file"]
		}
		params: {
			target: {$ref: "context.primary_code_file"}
		}
		resolver: {
			type: "rule"
			rules: [
				{condition: "result.env_found == true", transition: "run_batch_checks"},
				{condition: "result.is_data_file == true", transition: "run_batch_checks"},
				{condition: "result.skip_validation == true", transition: "run_batch_checks"},
				{condition: "true", transition: "run_set_env"},
			]
		}
		// Not `validation_commands`: the batch checks read the whole env
		// config themselves. Only file_ops' next step takes the commands.
		publishes: []
	}

	run_set_env: {
		action:      "flow"
		description: "No validation config yet — infer tooling for the project"
		flow:        "set_env"
		context: {
			required: ["primary_code_file"]
		}
		input_map: {
			working_directory: {$ref: "input.working_directory"}
			target_file_path:  {$ref: "context.primary_code_file"}
			mission_id:        {$ref: "input.mission_id"}
		}
		on_failed: {
			to:      "run_batch_checks"
			because: "the files are checked with the commands there are"
		}
		resolver: {
			type: "rule"
			rules: [
				{condition: "result.status == 'success' and meta.attempt <= 1", transition: "lookup_env"},
				// Best effort: unknown extensions pass with a SKIP note
				// rather than blocking the whole batch.
				{condition: "true", transition: "run_batch_checks"},
			]
		}
	}

	// Per-file gates. `_next`: run_type_check, or run_doctests where
	// the contract's doctests run first.
	run_batch_checks: {
		_next:       string
		action:      "run_batch_file_checks"
		description: "Per-file gates: env checks for code, parse-validity for data"
		context: {
			required: ["files_changed", "mission"]
		}
		resolver: {
			type: "rule"
			rules: [
				{condition: "true", transition: _next},
			]
		}
		publishes: ["batch_check_results"]
	}

	// Deterministic cross-module interface check: undefined
	// method/attribute on a typed receiver, constructor/function arity,
	// unknown kwargs. The seam class is paradigm-NEUTRAL (the
	// single-author batch shipped Player(**dict) key drift), so every
	// builder runs it. Static, so it runs at structural time (no deps,
	// no program run). Set `description` at the use site.
	run_type_check: {
		action:      "run_contract_typecheck"
		context: {
			required: ["files_changed", "batch_check_results"]
		}
		resolver: {
			type: "rule"
			rules: [
				{condition: "true", transition: "apply_results"},
			]
		}
		publishes: ["batch_check_results"]
	}

	// Book per-goal reports and note the batch (the sweep's
	// attempted-flag). The contract_swarm builders set
	// params.flow_label.
	apply_batch_results: {
		action:      "apply_batch_results"
		description: "Book per-goal reports, complete passing goals, note the batch"
		context: {
			required: ["mission", "batch_manifest", "inference_tokens_generated"]
			optional: ["batch_check_results"]
		}
		resolver: {
			type: "rule"
			rules: [
				{condition: "result.wrote_any == true", transition: "report_success"},
				{condition: "true", transition: "report_failed"},
			]
		}
		publishes: ["directive_report", "mission"]
	}

	read_target_file: {
		action: "read_files"
		may_publish: {
			target_file: "there is no such file"
		}
		params: {
			target: {$ref: "input.target_file_path"}
			...
		}
		...
	}

	// ── Context Gathering ─────────────────────────────────────

	gather_project_context: {
		action: "flow"
		flow:   "prepare_context"
		publishes: ["project_manifest"]
		may_publish: {
			repo_map_formatted: "the workspace is empty"
		}
		input_map: {
			working_directory: {$ref: "input.working_directory"}
			task_description:  {$ref: "input.flow_directive", default: ""}
		}
		...
	}

	// ── Controller lifecycle ──────────────────────────────────
	//
	// The five *_control flows shared these verbatim (found by the
	// 2026-07-16 flow DRY pass — structural clustering over
	// compiled.json). `_next` / `_self` are HIDDEN parameters: set them
	// at the use site; hidden fields never export to JSON.

	process_events: {
		_next:       string
		action:      "handle_events"
		description: "Process user messages, abort/pause signals"
		context: required: ["mission", "events"]
		resolver: {
			type: "rule"
			rules: [
				{condition: "result.abort_requested == true", transition: "aborted"},
				{condition: "result.pause_requested == true", transition: "idle"},
				{condition: "true", transition: _next},
			]
		}
		publishes: ["mission"]
		...
	}

	controller_idle: {
		_self:       string
		action:      "enter_idle"
		description: "Wait for events"
		status: "idle"
		tail_call: {
			flow: _self
			input_map: {
				mission_id: {$ref: "input.mission_id"}
			}
			delay: 5
		}
		...
	}

	// The ACTIVE-loop counterpart of controller_idle: a controller that has
	// just done a round of work re-enters itself after `_delay` seconds
	// (default 1) instead of the idle template's 5-second wait. Split out so
	// a round-driven controller (synth_control; ops could adopt it) does not
	// re-declare the tail call, and so the two cadences stay named.
	controller_next: {
		_self:       string
		_delay:      number | *1
		action:      "noop"
		description: "Next round"
		status: "round_done"
		tail_call: {
			flow: _self
			input_map: {
				mission_id: {$ref: "input.mission_id"}
			}
			delay: _delay
		}
		...
	}

	mission_aborted: {
		action:      "finalize_mission"
		description: "Mission aborted"
		context: required: ["mission"]
		params: abort: true
		terminal: true
		status:   "aborted"
		...
	}

	// A completion gate that could not run, or that failed for a reason no
	// goal covers: the mission is parked (paused, resumable) with the cause,
	// never finalized and never sent back to sweeps that hold no work. The
	// step that dispatched the gate keeps its Failure (`on_failed.cause`),
	// which a gate that said no does not have.
	gate_blocked: {
		action:      "park_on_gate_fault"
		description: "The gate gave no verdict a sweep can work on: park the mission with its cause"
		// Every step that parks states which of the two causes it was reached
		// with: a sweep's reason, as here, or the gate's own failure.
		_requires: [...string] | *["mission", "gate_failure_reason"]
		context: required: [for k in _requires {k}]
		params: gate: string
		terminal: true
		status:   "blocked"
		publishes: ["mission"]
		...
	}

	// ── Session close + transient flush ───────────────────────
	// One-liner steps repeated across flows; only the onward
	// transition (and sometimes description/context) varies.

	close_session: {
		_next:  string
		action: "end_inference_session"
		resolver: {
			type: "rule"
			rules: [{condition: "true", transition: _next}]
		}
		...
	}

	// Pre-session workspace listing, so flush_transient can OBSERVE which
	// files the session created (appeared = now − snapshot) instead of only
	// trusting the architecture's declaration. OPEN_TASKS §11's universal
	// fix: the declaration missed `save.json` for an entire 8h run because
	// the filename lived in a default argument no extractor surfaced.
	snapshot_workspace: {
		_next:  string
		action: "snapshot_workspace"
		resolver: {
			type: "rule"
			rules: [{condition: "true", transition: _next}]
		}
		publishes: ["workspace_snapshot"]
		...
	}

	flush_transient: {
		_next:  string
		action: "flush_transient_files"
		// quality_gate runs no snapshot step and lists none: the flush then
		// goes by what the program declares it writes.
		_requires: [...string] | *["workspace_snapshot"]
		context: required: [for k in _requires {k}]
		resolver: {
			type: "rule"
			rules: [{condition: "true", transition: _next}]
		}
		...
	}

	// ── Return to Mission Control ─────────────────────────────

	return_success: {
		action: "noop"
		status: "success"
		tail_call: {
			flow: "mission_control"
			input_map: {
				mission_id:   {$ref: "input.mission_id"}
				last_goal_id: {$ref: "input.goal_id"}
			}
			...
		}
		...
	}

	return_failed: {
		action: "noop"
		status: "failed"
		tail_call: {
			flow: "mission_control"
			input_map: {
				mission_id:   {$ref: "input.mission_id"}
				last_goal_id: {$ref: "input.goal_id"}
			}
			...
		}
		...
	}

	// ── Workspace Scanning ────────────────────────────────────

	scan_workspace: {
		action: "scan_project"
		publishes: ["project_manifest"]
		params: {
			root: string | *"."
			...
		}
		...
	}

	// ── AST Symbol Extraction ─────────────────────────────────

	extract_symbols: {
		action: "extract_symbol_bodies"
		context: {
			required: ["target_file"]
			optional: [...string] | *[]
			...
		}
		// DECLARED 2026-07-30. The action writes both keys on EVERY return
		// path — including the three early bails (no file / no tree-sitter /
		// no symbols), which publish empty lists rather than nothing
		// (ast_actions.py:192-263). Undeclared, this left file_ops.run_localize
		// requiring a context key the linter could not see published, which is
		// two of the two errors lint-flows reported at HEAD. The rung worked
		// live the whole time — the runtime supplies what the contract did not
		// declare — so this is the contract catching up with the behaviour.
		publishes: ["symbol_table"]
		...
	}

	// ── Mission State Loading ─────────────────────────────────

	load_mission: {
		action: "load_mission_state"
		...
	}

	// The load of a flow that needs the mission and nothing else about it:
	// with none in persistence it stops at `no_mission` (below, which the
	// flow declares) instead of walking on to a step that requires one.
	load_mission_or_stop: {
		_next:  string
		action: "load_mission_state"
		resolver: {
			type: "rule"
			rules: [
				{condition: "result.mission == None", transition: "no_mission"},
				{condition: "true", transition: _next},
			]
		}
		publishes: ["mission", "events"]
		...
	}

	no_mission: {
		action:      "stop_without_mission"
		description: "No mission in persistence: stop, naming the cause"
		terminal:    true
		status:      "failed"
		...
	}

	// ── Cross-File Validation ─────────────────────────────────

	cross_file_check: {
		action: "validate_cross_file_consistency"
		publishes: ["cross_file_summary"]
		...
	}

	// ── Search Execution ──────────────────────────────────────

	execute_search: {
		action: "exa_search"
		publishes: ["raw_search_results"]
		...
	}

	// ── Terminal Steps ────────────────────────────────────────

	terminal_success: {
		action:   "noop"
		terminal: true
		status:   "success"
		...
	}

	// A gate's no: it did its job, and what it judged did not pass.
	terminal_rejected: {
		action:   "noop"
		terminal: true
		status:   "rejected"
		...
	}

	terminal_failure: {
		action:   "noop"
		terminal: true
		status:   "failed"
		...
	}

	// ── Return to Mission Director ────────────────────────────
	//
	// Tail-call back to mission_control with the standard mission_id +
	// goal_id input_map. Callers give the ending its status (and optionally
	// a description).

	return_to_director: {
		_goal_id: _ | *{$ref: "input.goal_id", default: ""} // a flow that works no one goal: ""
		action: "noop"
		tail_call: {
			flow: "mission_control"
			input_map: {
				mission_id:   {$ref: "input.mission_id"}
				last_goal_id: _goal_id
			}
		}
		...
	}

}
