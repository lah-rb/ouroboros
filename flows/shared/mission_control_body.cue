// mission_control_body.cue — the code-pipeline controller (Pipeline v9).
//
// One definition, four instances: code_core/mission_control.cue and the
// three contract_swarm arms (mission_control_swarm, _contracted,
// _integrated). Every arm's set runs _code_pipeline_phases
// (flows/shared/flow_set.cue), so the phase strings check_phase routes on
// and every step that serves a phase are shared here by construction.
//
// An instance sets:
//   _self             its flow name (the idle step re-enters it)
//   _batch_flow       the flow the virgin structural batch tail-calls
//                     (build_structure, build_contracts, ...)
//   _session_create   true only for code_core: build_structure_session lives
//                     there, and action_structural_sweep_next raises
//                     needs_session_create only for flow_set code_core.
//
// Deterministic pipeline that replaces LLM-directed routing.
// The pipeline knows what to do next; the LLM does the work, not the routing.
//
// Five phases:
//   Phase 0: Plan       — design_and_plan produces architecture + goals
//   Phase 1: Structure  — create files in dependency order, gate each
//   Phase 2: Environ    — install deps, verify run_command starts
//   Phase 3: Functional — test each capability via interact, fix on failure
//   Phase 4: Quality    — holistic quality_gate for mission completion
//
// Key changes from v8:
//   - LLM reasoning loop removed (reason, decide_flow, select_goal, assemble_directive)
//   - Director sessions removed — no memoryful inference for routing
//   - Phase computed from goal statuses, not LLM judgment
//   - Structural goals auto-complete on clean file_ops report
//   - Functional goals complete on interact goal_met
//   - Fix cycle for failed functional tests with structural regression

package ouroboros

_mission_control: {
	_self:           string
	_batch_flow:     string
	_session_create: bool | *false
	let selfName = _self

	// What a repair hands an edit, and what it hands a diagnosis, beyond the
	// keys every work flow takes (the dispatch_*_fix steps below).
	_edit_inputs: {
		target_file_path: {$ref: "context.dispatch_config.target_file_path", default: ""}
		error_output:     {$ref: "context.dispatch_config.error_output", default: ""}
		// Phase A / D — structured operation spec for file_ops routing.
		// target_symbol tells file_ops whether to patch (symbol in AST) or
		// add_symbol (symbol missing). change_spec is the authoring
		// directive consumed by whichever sub-flow runs.
		target_symbol:    {$ref: "context.dispatch_config.target_symbol", default: ""}
		// Why the defect is there: the frame editor is told it with the change.
		root_cause:       {$ref: "context.dispatch_config.root_cause", default: ""}
		change_spec:      {$ref: "context.dispatch_config.change_spec", default: ""}
		diagnosis_kind:   {$ref: "context.dispatch_config.diagnosis_kind", default: ""}
		// Structured module-fix declaration — the literal module-level line
		// accompanying kind == "module_fix".
		module_statement: {$ref: "context.dispatch_config.module_statement", default: ""}
		module_operation: {$ref: "context.dispatch_config.module_operation", default: ""}
		// Multi-symbol patching (505 round). List of co-dependent symbols in
		// the same file that must change alongside target_symbol to keep the
		// contract consistent. Default is empty list — the common case is a
		// local change.
		related_symbols:  {$ref: "context.dispatch_config.related_symbols", default: []}
	}
	_diagnosis_inputs: {
		goal_description: {$ref: "context.dispatch_config.goal_description", default: ""}
		target_file_path: {$ref: "context.dispatch_config.target_file_path", default: ""}
		error_output:     {$ref: "context.dispatch_config.error_output", default: ""}
		what_happened:    {$ref: "context.dispatch_config.what_happened", default: ""}
		error_headline:   {$ref: "context.dispatch_config.error_headline", default: ""}
	}

	flow:    _self
	version: 9
	description: """
		Deterministic pipeline. Computes the current phase from goal
		statuses and dispatches the appropriate work without LLM routing.
		Phases: plan → structural sweep → environment → functional sweep → quality gate.
		"""

	context_tier: "project_goal"
	ends: {
		aborted: {}
		blocked: {}
		completed: {}
		dispatched: {}
		idle: {}
		unresolved: {}
	}

	projections: {
		fix_target_menu: _projections.fix_target_menu
	}

	input: {
		required: ["mission_id"]
		optional: ["last_result", "last_status", "last_goal_id"]
	}

	defaults: config: temperature: "t*0.5"

	steps: {

		// ══════════════════════════════════════════════════════════
		// Phase 0: Load state and route to correct phase
		// ══════════════════════════════════════════════════════════

		load_state: #StepDefinition & _templates.load_mission & {
			description: "Load mission state and event queue"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.mission.status == 'active'", transition: "apply_last_result"},
					{condition: "result.mission.status == 'paused'", transition: "idle"},
					{condition: "result.mission.status == 'completed'", transition: "completed"},
					{condition: "true", transition: "aborted"},
				]
			}
			publishes: ["mission", "events"]
		}

		apply_last_result: #StepDefinition & {
			action:      "attach_directive_report"
			description: "Attach returning flow's directive report to goal"
			context: {
				required: ["mission", "events"]
				optional: ["last_result", "last_status", "last_goal_id"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.events_pending == true", transition: "process_events"},
					// A pending directive must be decomposed by replan BEFORE any
					// greenfield planning. Route to the phase router, whose first
					// rule maps pending_directive -> replan. Without this, a freshly
					// ingested brownfield mission (architecture present but no goals
					// yet) trips needs_plan and runs design_and_plan greenfield ahead
					// of the directive (the ingest_workspace -> replan path).
					{condition: "context.mission.pending_directive != ''", transition: "check_phase"},
					{condition: "result.needs_plan == true", transition: "dispatch_planning"},
					{condition: "true", transition: "check_phase"},
				]
			}
			publishes: ["mission"]
		}

		process_events: #StepDefinition & _templates.process_events & {_next: "check_phase"}

		// ══════════════════════════════════════════════════════════
		// Phase Router — compute phase from goal statuses
		// ══════════════════════════════════════════════════════════

		check_phase: #StepDefinition & {
			action:      "check_pipeline_phase"
			description: "Determine which pipeline phase to enter based on goal statuses"
			context: {
				required: ["mission"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.phase == 'admission'", transition: "admit_proposals"},
					{condition: "result.phase == 'replan'", transition: "dispatch_replan"},
					// The design pass answers a held pair of goals too.
					{condition: "result.phase == 'contention'", transition: "dispatch_replan"},
						// Cross-goal regression suite: an edit landed with >=1 grounded
						// completed goal — run every completed goal's acceptance checks.
						{condition: "result.phase == 'regression'", transition: "regression_sweep_next"},
						{condition: "result.phase == 'plan'", transition: "dispatch_planning"},
					{condition: "result.phase == 'structural'", transition: "structural_sweep_next"},
					{condition: "result.phase == 'environment'", transition: "dispatch_environment_setup"},
					{condition: "result.phase == 'warning'", transition: "warning_sweep_next"},
					{condition: "result.phase == 'functional'", transition: "functional_sweep_next"},
					// Quality goals (harvested from gate findings) have their own
					// sweep — diagnose -> file_ops -> complete-on-patch. Functional/
					// structural quality-origin goals are caught by the rules above
					// and ride those sweeps instead.
					{condition: "result.phase == 'quality_fix'", transition: "quality_sweep_next"},
					// Test-suite gate (Phase B.5): run the repo's own tests after
					// functional completion; failures harvest fix goals, a pass
					// sets tests_verified and falls through to the quality gate.
					{condition: "result.phase == 'test_suite'", transition: "dispatch_test_gate"},
					{condition: "result.phase == 'quality'", transition: "dispatch_quality_gate"},
					{condition: "result.phase == 'polish'", transition: "dispatch_polish_gate"},
					{condition: "result.phase == 'complete'", transition: "completed"},
					{condition: "true", transition: "dispatch_planning"},
				]
			}
		}

		// ══════════════════════════════════════════════════════════
		// Goal admission: what each proposed goal is to the goals
		// ══════════════════════════════════════════════════════════
		//
		// The harvests and the directive planner propose goals (the ledger
		// mission.proposals); this is the one step that files any. It asks
		// the model two turns a proposal (prompts/goal_admission/) and
		// carries the verdict out: filed as new, the goal it repeats left or
		// reopened, criteria added to a goal, or held for the design pass.
		admit_proposals: #StepDefinition & {
			action:      "admit_proposals"
			description: "Compare each proposed goal with the goals and carry the verdict out"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					// Not decided is not new: park, naming them. A resume asks again.
					{condition: "result.unadmitted == true", transition: "admission_blocked"},
					{condition: "result.blocked == true", transition: "reopen_limit_blocked"},
					{condition: "true", transition: "check_phase"},
				]
			}
			publishes: ["mission"]
			may_publish: {
				gate_failure_reason: "every proposal was decided, so nothing holds the mission"
			}
		}

		admission_blocked: #StepDefinition & _templates.gate_blocked & {params: gate: "goal admission"}

		// ══════════════════════════════════════════════════════════
		// Phase 0: Planning
		// ══════════════════════════════════════════════════════════

		dispatch_planning: #StepDefinition & {
			action:      "noop"
			description: "No architecture or goals — dispatch design_and_plan"
			context: required: ["mission"]
			status: "dispatched"
			tail_call: {
				flow: "design_and_plan"
				input_map: {
					mission_id: {$ref: "input.mission_id"}
				}
			}
		}

		// Brownfield re-entry: a pending directive added on reopen — decompose
		// it into goals against the existing codebase (append-only), then the
		// next check_phase falls through to the normal structural/functional flow.
		dispatch_replan: #StepDefinition & {
			action:      "noop"
			description: "Pending directive — decompose against the existing codebase"
			context: required: ["mission"]
			status: "dispatched"
			tail_call: {
				flow: "replan"
				input_map: {
					mission_id: {$ref: "input.mission_id"}
				}
			}
		}

		// ══════════════════════════════════════════════════════════
		// Phase 1: Structural Sweep
		// ══════════════════════════════════════════════════════════
		//
		// Two modes (mission.config.structural_mode):
		//   parallel (default) — ONE batch generation builds every file
		//     (build_structure flow); the sweep then repairs gate-failed
		//     files diagnose-first and serially creates anything the
		//     batch omitted.
		//   serial — the original walk: one file_ops dispatch per file.
		// When all structural goals are complete, advance to Phase 2.

		structural_sweep_next: #StepDefinition & {
			action:      "structural_sweep_next"
			description: "Find next incomplete structural goal in creation order"
			context: {
				required: ["mission"]
			}
			resolver: {
				type: "rule"
				rules: [
					// Incomplete structural goals but NO architecture: the sweep
					// cannot address them (creation_order-derived walk) — route to
					// replan instead of signalling completion, which ping-ponged
					// check_phase↔sweep to the 51x no-dispatch guard (OLMo
					// 2026-07-23, zombie no-architecture mission).
					{condition: "result.needs_replan == true", transition: "dispatch_replan"},
					{condition: "result.sweep_complete == true", transition: "check_phase"},
					// A missing file no round could write: park, naming it.
					{condition: "result.blocked == true", transition: "structural_blocked"},
					{condition: "result.needs_batch_create == true", transition: "dispatch_batch_create"},
					if _session_create {{condition: "result.needs_session_create == true", transition: "dispatch_session_create"}},
					{condition: "result.needs_content_batch == true", transition: "dispatch_content_batch"},
					{condition: "result.needs_diagnose_batch == true", transition: "dispatch_diagnose_batch"},
					{condition: "result.needs_create == true", transition: "dispatch_structural_create"},
					{condition: "result.needs_fix == true", transition: "dispatch_structural_fix"},
					{condition: "true", transition: "check_phase"},
				]
			}
			may_publish: {
				dispatch_config: "no file is sent out: the sweep is done or blocked"
				gate_failure_reason: "nothing holds the sweep up"
			}
		}

		structural_blocked: #StepDefinition & _templates.gate_blocked & {params: gate: "the structural sweep"}

		// SESSION mode, virgin structural phase: one file per turn inside
		// one session, checked between turns. Same dispatch shape as batch —
		// last_goal_id stays empty because the flow books its own per-goal
		// reports through the same apply_batch_results.
		if _session_create {dispatch_session_create: {}}
		dispatch_session_create?: #StepDefinition & {
			action:      "noop"
			description: "Create every architecture file one per turn, checked between"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: "build_structure_session"
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
			}
		}

		// Parallel mode, virgin structural phase: build the whole project
		// in one generation. last_goal_id stays empty — the batch flow
		// (_batch_flow) books per-goal reports itself (apply_batch_results).
		dispatch_batch_create: #StepDefinition & {
			action:      "noop"
			description: "Batch-create all architecture files in one generation"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: _batch_flow
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
			}
		}

		// Batch mode, post-batch: fan out ALL missing data files in one
		// burst. last_goal_id stays empty — generate_content_batch books
		// per-goal reports itself (the apply_batch_results discipline).
		dispatch_content_batch: #StepDefinition & {
			action:      "noop"
			description: "Fan out all missing data-file goals in one burst"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: "create_content_batch"
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
			}
		}

		// Batch mode: triage ALL gate-failed goals in one burst.
		// last_goal_id stays empty — swarm_diagnose_batch books per-goal
		// diagnosis reports itself (confidence-gated).
		dispatch_diagnose_batch: #StepDefinition & {
			action:      "noop"
			description: "Triage all gate-failed goals in one burst"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: "diagnose_batch"
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
			}
		}

		dispatch_structural_create: #StepDefinition & {
			action:      "noop"
			description: "Create next file in dependency order"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: "file_ops"
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					target_file_path:  {$ref: "context.dispatch_config.target_file_path", default: ""}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
			}
		}

		// Dynamic target (mirror of dispatch_quality_fix): serial mode
		// always names file_ops; batch mode's diagnose-first repair
		// names diagnose_issue for a fresh gate failure, then file_ops
		// (with the diagnosis's structured fields) once diagnosed.
		dispatch_structural_fix: #StepDefinition & {
			action:      "noop"
			description: "Repair a structural file that failed its gate"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: {$ref: "context.dispatch_config.flow"}
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
				targets: {
					file_ops: _edit_inputs & {
						own_checks_decide: {$ref: "context.dispatch_config.own_checks_decide", default: false}
					}
					diagnose_issue: _diagnosis_inputs
					project_ops: {}
				}
			}
		}

		// ══════════════════════════════════════════════════════════
		// Phase 2: Environment Setup
		// ══════════════════════════════════════════════════════════

		dispatch_environment_setup: #StepDefinition & {
			action:      "noop"
			description: "Install dependencies and verify tooling"
			context: required: ["mission"]
			status: "dispatched"
			tail_call: {
				flow: "project_ops"
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           ""
					working_directory: {$ref: "context.mission.config.working_directory"}
					flow_directive:    "Install all required dependencies and verify the project environment is ready."
				}
			}
		}

		// ══════════════════════════════════════════════════════════
		// Phase 3: Functional Sweep
		// ══════════════════════════════════════════════════════════
		//
		// Walk functional goals in derivation order.
		// For each: interact → goal_met? → complete or fix cycle.

		functional_sweep_next: #StepDefinition & {
			action:      "functional_sweep_next"
			description: "Find next incomplete functional goal"
			context: {
				required: ["mission"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.sweep_complete == true", transition: "check_phase"},
					// A play test had no terminal to run in: park, naming it.
					{condition: "result.blocked == true", transition: "functional_blocked"},
					{condition: "result.needs_survey == true", transition: "dispatch_functional_survey"},
					{condition: "result.needs_test == true", transition: "dispatch_functional_test"},
					{condition: "result.needs_fix == true", transition: "dispatch_functional_fix"},
					{condition: "result.needs_target_resolution == true", transition: "resolve_fix_target"},
					{condition: "true", transition: "check_phase"},
				]
			}
			may_publish: {
				dispatch_config: "no goal is sent out: the sweep is done, blocked or looks again"
				gate_failure_reason: "nothing holds the sweep up"
			}
		}

		functional_blocked: #StepDefinition & _templates.gate_blocked & {params: gate: "the functional sweep"}

		// ── Fix target resolution via LLM menu ──────────────────
		//
		// When diagnosis identifies a problem but can't name the file,
		// present the project file tree to the LLM and let it pick
		// the file to fix. Options are pre-composed by the
		// `fix_target_menu` projection — no helper step needed.

		resolve_fix_target: #StepDefinition & {
			action:      "inference"
			description: "Model selects which file to fix based on diagnosis"
			context: {
				required: ["mission", "dispatch_config"]
			}
			turn: #Turn & {
				response_shape: "menu_single"
				sections: [
					{type: "role", template:        "personas/fix_target_selector", required: true},
					// Required: picking a file with no diagnosis to read is
					// the blind pick of FIX_LIST tier_20260924 §11.1 (below).
					{type: "evidence", ref:         {$ref: "context.dispatch_config.diagnosis_summary"}, title: "Diagnosis", required: true},
					{type: "instruction", template: "mission_control/resolve_fix_target_instruction", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					options_from: {
						source:     "projection"
						projection: "fix_target_menu"
					}
					publish_selection: "selected_fix_target"
				}
				transitions: {
					default:   "apply_fix_target"
					no_answer: "record_unresolved_fix_target"
				}
				// Bounded-output site: the answer is one option key. Without
				// the cap, a reasoning model that fails to converge burns the
				// watchdog ceiling per attempt (live: 43 cancelled generations
				// at up to 130k tokens each, zero cycles of progress). The cap
				// turns a runaway into a fast no_answer; the record step below
				// makes the next pass a re-diagnosis, so the loop exits.
				//
				// EFFORT 0 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md): a menu
				// pick under a token cap that cannot afford thinking. Undeclared
				// it was served default_effort (100 on gemma-4-31b).
				//
				// REPLY LIMIT (operator, 2026-12-14: a menu has a limit unless a
				// long reply is expected, well above the longest one seen): one
				// key at effort 0, 4.6x the longest reply of such menus (1,771
				// tokens, rewrite offer_context_menu, 362 replies, most of it
				// reasoning that effort 0 does not switch off on every model).
				// None recorded for this turn. 4,096 until then: 2.3x.
				config: {
					effort:      0
					temperature: "t*0.3"
					max_tokens:  8192
				}
				retries: 3
			}
		}

		// NO ANSWER ENDS THE CYCLE ON A CHANGED STATE (FIX_LIST tier_20260924
		// §11.1, operator 2026-10-23). no_answer once looped to check_phase:
		// the sweep re-entered the same menu with the same diagnosis — a hot
		// loop that consumed no cycle budget. A deterministic fallback then
		// broke it by taking the menu's top-ranked file, blindly; in
		// tier_20260924 it fired only when the call was refused "busy", and
		// each time sent models.py into a whole-file rewrite nothing had
		// diagnosed. Now the goal gets a report that resolution failed and
		// why (the turn's inference_error tells "never served" from "no
		// usable answer"), and the functional sweep reads that report as
		// "re-diagnose": the next pass is a new diagnosis — real work that
		// resets the loop's livelock guard — never the same menu again.
		record_unresolved_fix_target: #StepDefinition & {
			action:      "record_unresolved_fix_target"
			description: "No fix target resolved — record it on the goal; the sweep re-diagnoses next cycle"
			context: {
				required: ["mission", "dispatch_config", "inference_error"]
			}
			status: "unresolved"
			tail_call: {
				flow: "mission_control"
				input_map: {
					mission_id: {$ref: "input.mission_id"}
				}
			}
			may_publish: {
				mission: "nothing was changed on the mission"
			}
		}

		apply_fix_target: #StepDefinition & {
			action:      "apply_fix_target"
			description: "Apply LLM-selected fix target to dispatch config"
			context: {
				required: ["mission", "dispatch_config", "selected_fix_target"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.target_applied == true", transition: "dispatch_functional_fix"},
					{condition: "true", transition: "check_phase"},
				]
			}
			publishes: ["dispatch_config"]
		}

		// ── Evidenced warnings ────────────────────────────────────
		//
		// The second evidence channel. Everything else in the repair loop is
		// driven by a PTY session; a deterministic check has none, so before
		// 2026-08-06 its findings were logged and dropped. Sits between the
		// environment phase and the functional queue: clear a cheap known
		// defect before building more work on top of it.
		//
		// Terminating by construction — the sweep marks the entry dispatched
		// and raise_warning abandons it once attempts are spent, so a warning
		// that cannot be cleared stops diverting instead of starving the
		// functional queue (the acceptance-check permanent-veto failure).
		warning_sweep_next: #StepDefinition & {
			action:      "warning_sweep_next"
			description: "Take the next evidenced warning and build its diagnosis dispatch"
			context: {
				required: ["mission"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.needs_diagnosis == true", transition: "dispatch_warning_diagnosis"},
					{condition: "true", transition: "check_phase"},
				]
			}
			may_publish: {
				mission: "nothing was changed on the mission"
				dispatch_config: "no warning is waiting"
			}
		}

		dispatch_warning_diagnosis: #StepDefinition & {
			action:      "noop"
			description: "Diagnose an evidenced warning (no session behind it)"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: "diagnose_issue"
				input_map: {
					mission_id: {$ref: "input.mission_id"}
					// Deliberately empty: a warning is not goal-shaped. Forward
					// progress is guaranteed by the warning's own lifecycle,
					// not by a goal completing.
					goal_id:           ""
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					goal_description:  {$ref: "context.dispatch_config.goal_description", default: ""}
					target_file_path:  {$ref: "context.dispatch_config.target_file_path", default: ""}
					what_happened:     {$ref: "context.dispatch_config.what_happened", default: ""}
					error_headline:    {$ref: "context.dispatch_config.error_headline", default: ""}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
			}
		}

		dispatch_functional_test: #StepDefinition & {
			action:      "noop"
			description: "Test a functional capability via interact"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: "interact"
				input_map: {
					mission_id:         {$ref: "input.mission_id"}
					goal_id:            {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:     {$ref: "context.dispatch_config.flow_directive"}
					working_directory:  {$ref: "context.mission.config.working_directory"}
					interaction_mode:   {$ref: "context.dispatch_config.interaction_mode", default: ""}
					run_command:        {$ref: "context.dispatch_config.run_command", default: ""}
					interactive_prompt: {$ref: "context.dispatch_config.interactive_prompt", default: ""}
					charter_mode:       {$ref: "context.dispatch_config.charter_mode", default: ""}
				}
			}
		}

		// The functional survey (config.functional_survey; once per mission,
		// _sweep_survey): one play session over the whole program for many
		// goals. last_goal_id goes back empty (the survey has no goal_id
		// input) — the survey books its per-goal results itself, as the
		// structural batches do.
		dispatch_functional_survey: #StepDefinition & {
			action:      "noop"
			description: "Play-test the whole program once for evidence of many goals"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: "survey"
				input_map: {
					mission_id:         {$ref: "input.mission_id"}
					flow_directive:     {$ref: "context.dispatch_config.flow_directive"}
					survey_goals:       {$ref: "context.dispatch_config.survey_goals"}
					working_directory:  {$ref: "context.mission.config.working_directory"}
					interactive_prompt: {$ref: "context.dispatch_config.interactive_prompt", default: ""}
				}
			}
		}

		dispatch_functional_fix: #StepDefinition & {
			action:      "noop"
			description: "Fix a file identified by failed functional test"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: {$ref: "context.dispatch_config.flow"}
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
				targets: {
					file_ops: _edit_inputs
					diagnose_issue: _diagnosis_inputs & {
						error_description:       {$ref: "context.dispatch_config.error_description", default: ""}
						failed_attempts_context: {$ref: "context.dispatch_config.failed_attempts_context", default: null}
					}
					project_ops: {}
				}
			}
		}

		// ══════════════════════════════════════════════════════════
		// Phase 4: Quality Gate
		// ══════════════════════════════════════════════════════════

		dispatch_quality_gate: #StepDefinition & {
			action:      "flow"
			description: "Final quality gate for mission completion"
			flow:        "quality_gate"
			context: required: ["mission"]
			input_map: {
				working_directory:        {$ref: "context.mission.config.working_directory"}
				mission_id:               {$ref: "input.mission_id"}
				mission_objective:        {$ref: "context.mission.objective"}
				architecture_run_command: {$ref: "context.mission.architecture.run_command", default: ""}
				// effective_smoke_command falls back to run_command for
				// pre-contract architectures (run_command WAS the piped
				// startup form then).
				architecture_smoke_command: {$ref: "context.mission.architecture.effective_smoke_command", default: ""}
				architecture:            {$ref: "context.mission.architecture", default: ""}
				mode:                     "completion"
				// Capability profile (the task judge): gates the profile oracle —
				// for a repair mission it runs the no-collateral regression rung.
				task_profile:             {$ref: "context.mission.config.task_profile", default: ""}
			}
			on_failed: {
				to:      "quality_blocked"
				because: "a gate that broke says nothing of the program: no goal is filed, and the mission waits with the cause"
				cause:   "failure"
			}
			resolver: {
				type: "rule"
				rules: [
					// A PASS NO LONGER FINALIZES. It sets quality_verified and returns
					// to check_phase so a phase ABOVE the gate (polish, rank 60) can
					// run. At the default ceiling the ladder exhausts on the next
					// pass and completes exactly as it did before.
					{condition: "result.status == 'success'", transition: "mark_quality_verified"},
					// Nobody saw the program: park, naming the cause.
					{condition: "result.status == 'unconfirmed'", transition: "quality_blocked"},
					{condition: "true", transition: "harvest_quality_findings"},
				]
			}
			may_publish: {
				quality_results: "the gate had nothing to judge"
				gate_failure_reason: "the gate passed, or its findings say it"
			}
		}

		quality_blocked: #StepDefinition & _templates.gate_blocked & {
			params: gate: "quality_gate"
			_requires: ["mission"]
			context: optional: ["failure", "gate_failure_reason"]
		}

		mark_quality_verified: #StepDefinition & {
			action:      "mark_quality_verified"
			description: "Record that the quality gate passed"
			context: {
				required: ["mission", "quality_results"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "check_phase"},
				]
			}
			publishes: ["mission"]
		}

		// ══════════════════════════════════════════════════════════
		// Phase 5: Polish Gate (rank 60, opt-in via top_phase: polish)
		// ══════════════════════════════════════════════════════════
		//
		// Hands the verified build to a CONSUMER — a model that did not write
		// it, cannot see the source, and is told only what shipped with the
		// product. Its findings land as functional goals and clear
		// quality_verified, so the ladder drops back down and the gate must
		// re-pass on the way up. config.polish_max_entries bounds the loop.

		dispatch_polish_gate: #StepDefinition & {
			action:      "flow"
			description: "Consumer evaluation pass over the finished product"
			flow:        "polish_gate"
			context: required: ["mission"]
			input_map: {
				working_directory: {$ref: "context.mission.config.working_directory"}
				mission_id:        {$ref: "input.mission_id"}
				// The consumer's launch point. effective_smoke_command is the
				// piped self-terminating form and is WRONG here — a consumer
				// needs the program to stay open.
				architecture_run_command: {$ref: "context.mission.architecture.run_command", default: ""}
				architecture:             {$ref: "context.mission.architecture", default: ""}
				mission_goals:            {$ref: "context.mission.goals", default: ""}
			}
			on_failed: {
				to:      "harvest_polish_findings"
				because: "the entry is booked as one that could not run, with the cause"
				cause:   "failure"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "harvest_polish_findings"},
				]
			}
			// terminal_output: the consumer's session, for the goals proposed from it.
			publishes: ["triage_failure"]
			may_publish: {
				polish_findings: "the consumer's session broke, so nobody was asked"
				experience_summary: "the consumer's session broke, so nobody was asked"
				triaged_findings: "the consumer's session broke, so nobody was asked"
				terminal_output: "no consumer used the product"
			}
		}

		// Books the entry whether or not anything was found: a consumer who
		// wanted nothing changed is a RESULT, not an unverified run. (Contrast
		// the vacuous-verification rule, which fails a gate on zero CHECKABLE
		// items — here zero findings is the observation.)
		harvest_polish_findings: #StepDefinition & {
			action:      "harvest_polish_findings"
			description: "Propose goals from the consumer's experience, or re-open theirs"
			context: {
				required: ["mission"]
				optional: ["polish_findings", "experience_summary", "triaged_findings", "triage_failure", "terminal_output", "failure"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "check_phase"},
				]
			}
			publishes: ["mission"]
		}

		// Harvest gate findings (classified by the summarize `class`): a goal
		// with the finding's signature is reopened, any other finding is
		// proposed. Reached from dispatch_quality_gate on failure. Goals
		// admitted or reopened route through check_phase to their sweeps (functional ->
		// functional_sweep_next + interact re-test; quality -> quality_sweep_next).
		harvest_quality_findings: #StepDefinition & {
			action:      "harvest_quality_findings"
			description: "Propose goals from quality-gate findings, or re-open theirs"
			context: {
				required: ["mission"]
				// gate_failure_reason: set when the gate died before the rung
				// that builds quality_results. Undeclared, the harvester can
				// only file a generic goal — see its no-findings branch.
				optional: ["quality_results", "gate_failure_reason"]
			}
			resolver: {
				type: "rule"
				rules: [
					// Only findings out of reopens are left: park, naming them.
					{condition: "result.blocked == true", transition: "reopen_limit_blocked"},
					{condition: "true", transition: "check_phase"},
				]
			}
			may_publish: {
				mission: "the findings were saved one by one, so the mission in hand is as before"
				gate_failure_reason: "nothing holds the mission: the findings became goals, or none stood"
			}
		}

		reopen_limit_blocked: #StepDefinition & _templates.gate_blocked & {params: gate: "quality_gate"}

		// Work the next incomplete `quality` goal: diagnose -> file_ops ->
		// complete-on-patch (no interact re-test for cosmetic/content fixes).
		// Mirror of the functional sweep; goal-centric.
		quality_sweep_next: #StepDefinition & {
			action:      "quality_sweep_next"
			description: "Diagnose -> file_ops -> complete the next quality goal"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.needs_fix == true", transition: "dispatch_quality_fix"},
					{condition: "true", transition: "check_phase"},
				]
			}
			may_publish: {
				dispatch_config: "no goal is sent out: the sweep is done or looks again"
			}
		}

		// Test-suite gate (Phase B.5): run the repo's own suite deterministically
		// (no inference), then re-enter phase routing. A pass sets tests_verified
		// (→ quality gate next); failures harvest functional fix goals (→ the
		// functional sweep works them, then this re-fires). Config-togglable
		// (mission.config.test_gate auto|on|off); auto stands down silently when
		// no suite is found, so suite-less projects need no config change.
		dispatch_test_gate: #StepDefinition & {
			action:      "run_test_suite_gate"
			description: "Run the repo's test suite; harvest fix goals or certify"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "check_phase"}]
			}
			publishes: ["mission"]
		}

		// Cross-goal regression suite: after an edit lands with >=1 grounded
		// completed goal, run EVERY completed goal's acceptance checks one at
		// a time, each on the cold floor (deterministic, no inference;
		// agent/actions/cold_floor.py); any that now fail means the
		// edit regressed that goal -> reopen it. Clears its own trigger
		// (regression_dirty) and re-enters phase routing. last_goal_id
		// (optional) lets it skip the just-completed goal's own checks.
		regression_sweep_next: #StepDefinition & {
			action:      "regression_sweep"
			description: "Run all completed goals' acceptance checks; reopen regressed goals"
			context: {
				required: ["mission"]
				optional: ["last_goal_id"]
			}
			resolver: {
				type: "rule"
				rules: [
					// Identical failures across >= 3 distinct goals in one
					// wave: ONE shared fault (env, or one edit breaking
					// everything the same way). Escalate the SHARED cause
					// before any per-goal dispatch — the tmp_cleaner incident
					// burned a night of per-goal diagnosis on a gutted venv.
					{condition: "result.common_cause == true", transition: "dispatch_env_escalation"},
					{condition: "true", transition: "check_phase"},
				]
			}
			publishes: ["mission"]
			may_publish: {
				env_affected_goal_ids: "the regressions do not share a cause in the environment"
				env_common_cause_signature: "the regressions do not share a cause in the environment"
				env_expected_outcome: "the regressions do not share a cause in the environment"
				env_failure_evidence: "the regressions do not share a cause in the environment"
			}
		}

		// Direct escalate dispatch for a common-cause failure (operator
		// ruling 2026-08-28, chosen over the WarningRecord route). Escalation
		// reads/runs but never writes; its summary is landed on every
		// affected goal's search_findings by store_env_escalation, so each
		// subsequent diagnose opens knowing what escalate found.
		dispatch_env_escalation: #StepDefinition & {
			action:      "flow"
			description: "Escalate a common-cause (environment-suspect) failure"
			flow:        "escalate"
			context: required: ["env_failure_evidence", "env_expected_outcome"]
			input_map: {
				failure_evidence: {$ref: "context.env_failure_evidence"}
				expected_outcome: {$ref: "context.env_expected_outcome"}
				invoking_flow:    "regression_sweep (common-cause failure)"
			}
			on_failed: {
				to:      "store_env_escalation"
				because: "the reopened goals are worked without the escalation's findings"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "store_env_escalation"}]
			}
			// escalation_started: False when no session could open — the
			// store step then re-arms the signature instead of storing.
			publishes: ["escalation_started"]
			may_publish: {
				escalation_summary: "the escalation never started"
			}
		}

		store_env_escalation: #StepDefinition & {
			action:      "store_env_escalation_findings"
			description: "Write the escalation's findings onto the affected goals"
			context: {
				required: ["mission", "env_affected_goal_ids", "env_common_cause_signature"]
				optional: ["escalation_summary", "escalation_started"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "check_phase"}]
			}
			publishes: ["mission"]
		}

		// Tail-call the diagnose_issue/file_ops sub-flow named in dispatch_config
		// (mirror of dispatch_functional_fix). These are WORK flows, so each
		// consumes a cycle — this is what bounds the quality-fix loop to the
		// mission's --max-cycles budget. goal_id binds reports back to the goal.
		dispatch_quality_fix: #StepDefinition & {
			action:      "noop"
			description: "Dispatch a diagnose_issue/file_ops fix for a quality finding"
			context: required: ["dispatch_config", "mission"]
			status: "dispatched"
			tail_call: {
				flow: {$ref: "context.dispatch_config.flow"}
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
				targets: {
					file_ops: _edit_inputs
					diagnose_issue: _diagnosis_inputs & {
						// The rounds that already failed (_quality_round_failed).
						failed_attempts_context: {$ref: "context.dispatch_config.failed_attempts_context", default: null}
					}
					project_ops: {}
				}
			}
		}

		// ══════════════════════════════════════════════════════════
		// Terminal and parking states
		// ══════════════════════════════════════════════════════════

		completed: #StepDefinition & {
			action:      "finalize_mission"
			description: "Mark mission complete"
			context: {
				required: ["mission"]
				optional: ["quality_results"]
			}
			terminal: true
			status:   "completed"
		}

		idle: #StepDefinition & _templates.controller_idle & {_self: selfName}

		aborted: #StepDefinition & _templates.mission_aborted
	}

	entry: "load_state"
}
