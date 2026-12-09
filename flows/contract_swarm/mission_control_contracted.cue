// mission_control_contracted.cue — contract_swarm controller (copy of
// mission_control.cue v9 with ONE retarget: the parallel structural
// batch dispatches build_contracts instead of build_structure).
//
// Deliberate copy, not a template: the phase-routing strings must stay
// byte-identical to CODE_CORE_PHASES (the swarm set reuses that phases
// tuple), and every other dispatch reuses code_core sub-flows by name.
// When mission_control.cue changes, re-diff this file — the intended
// delta is exactly: flow name, the dispatch_batch_create tail-call
// target, and the idle _self.

package ouroboros

mission_control_contracted: #FlowDefinition & {
	flow:    "mission_control_contracted"
	version: 9
	description: """
		Deterministic pipeline. Computes the current phase from goal
		statuses and dispatches the appropriate work without LLM routing.
		Phases: plan → structural sweep → environment → functional sweep → quality gate.
		"""

	context_tier: "project_goal"
	returns: {
		final_status: {type: "string", from: "context.mission.status", optional: true}
	}

	projections: {
		director_overview: _projections.director_overview
		fix_target_menu:   _projections.fix_target_menu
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
				required: ["mission"]
				optional: ["events", "last_result", "last_status", "last_goal_id"]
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
					{condition: "result.phase == 'replan'", transition: "dispatch_replan"},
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
		// Phase 0: Planning
		// ══════════════════════════════════════════════════════════

		dispatch_planning: #StepDefinition & {
			action:      "noop"
			description: "No architecture or goals — dispatch design_and_plan"
			context: optional: ["mission"]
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
			context: optional: ["mission"]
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
					// Mirrors code_core mission_control: unaddressable structural
					// goals (no architecture) escalate to replan instead of
					// signalling completion (the check_phase↔sweep ping-pong).
					{condition: "result.needs_replan == true", transition: "dispatch_replan"},
					{condition: "result.sweep_complete == true", transition: "check_phase"},
					{condition: "result.needs_batch_create == true", transition: "dispatch_batch_create"},
					{condition: "result.needs_content_batch == true", transition: "dispatch_content_batch"},
					{condition: "result.needs_diagnose_batch == true", transition: "dispatch_diagnose_batch"},
					{condition: "result.needs_create == true", transition: "dispatch_structural_create"},
					{condition: "result.needs_fix == true", transition: "dispatch_structural_fix"},
					{condition: "true", transition: "check_phase"},
				]
			}
			publishes: ["dispatch_config"]
		}

		// Parallel mode, virgin structural phase: build the whole project
		// in one generation. last_goal_id stays empty — build_structure
		// books per-goal reports itself (apply_batch_results).
		dispatch_batch_create: #StepDefinition & {
			action:      "noop"
			description: "Batch-create all architecture files in one generation"
			context: required: ["dispatch_config", "mission"]
			tail_call: {
				flow: "build_structure_contracted"
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					working_directory: {$ref: "context.mission.config.working_directory"}
				}
			}
		}

		// Batch mode, post-symbol-swarm: fan out ALL missing data files in
		// one burst. last_goal_id stays empty — generate_content_batch books
		// per-goal reports itself (the apply_batch_results discipline).
		dispatch_content_batch: #StepDefinition & {
			action:      "noop"
			description: "Fan out all missing data-file goals in one burst"
			context: required: ["dispatch_config", "mission"]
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
		// always names file_ops; parallel mode's diagnose-first repair
		// names diagnose_issue for a fresh gate failure, then file_ops
		// (with the diagnosis's structured fields) once diagnosed.
		dispatch_structural_fix: #StepDefinition & {
			action:      "noop"
			description: "Repair a structural file that failed its gate"
			context: required: ["dispatch_config", "mission"]
			tail_call: {
				flow: {$ref: "context.dispatch_config.flow"}
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					goal_description:  {$ref: "context.dispatch_config.goal_description", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					target_file_path:  {$ref: "context.dispatch_config.target_file_path", default: ""}
					working_directory: {$ref: "context.mission.config.working_directory"}
					error_output:      {$ref: "context.dispatch_config.error_output", default: ""}
					what_happened:     {$ref: "context.dispatch_config.what_happened", default: ""}
					error_headline:    {$ref: "context.dispatch_config.error_headline", default: ""}
					target_symbol:     {$ref: "context.dispatch_config.target_symbol", default: ""}
					change_spec:       {$ref: "context.dispatch_config.change_spec", default: ""}
					diagnosis_kind:    {$ref: "context.dispatch_config.diagnosis_kind", default: ""}
					module_statement:  {$ref: "context.dispatch_config.module_statement", default: ""}
					related_symbols:   {$ref: "context.dispatch_config.related_symbols", default: []}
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
					{condition: "result.needs_test == true", transition: "dispatch_functional_test"},
					{condition: "result.needs_fix == true", transition: "dispatch_functional_fix"},
					{condition: "result.needs_target_resolution == true", transition: "resolve_fix_target"},
					{condition: "true", transition: "check_phase"},
				]
			}
			publishes: ["dispatch_config"]
		}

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
				required: ["mission"]
				optional: ["dispatch_config"]
			}
			turn: #Turn & {
				response_shape: "menu_single"
				sections: [
					{type: "role", template:        "personas/fix_target_selector"},
					{type: "evidence", ref:         {$ref: "context.dispatch_config.diagnosis_summary"}, title: "Diagnosis"},
					{type: "instruction", template: "mission_control/resolve_fix_target_instruction"},
					{type: "options"},
					{type: "envelope"},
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
				// EFFORT 0 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md,
				// operator ruling, matching code_core's mission_control): a menu
				// pick under a cap that cannot afford thinking. Undeclared, it
				// served default_effort (100 on gemma-4-31b, 75 on deepseek-v4.1).
				config: {
					temperature: "t*0.3"
					max_tokens:  4096
					effort:      0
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
				required: ["mission"]
				optional: ["dispatch_config", "inference_error"]
			}
			tail_call: {
				flow: "mission_control"
				input_map: {
					mission_id: {$ref: "input.mission_id"}
				}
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
		// Mirrored from code_core/mission_control.cue: this set reuses
		// CODE_CORE_PHASES, so check_phase can return 'warning' here too. Without
		// these two steps that phase falls through to the catch-all and loops on
		// planning.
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
			publishes: ["dispatch_config"]
		}

		dispatch_warning_diagnosis: #StepDefinition & {
			action:      "noop"
			description: "Diagnose an evidenced warning (no session behind it)"
			context: required: ["dispatch_config", "mission"]
			tail_call: {
				flow: "diagnose_issue"
				input_map: {
					mission_id: {$ref: "input.mission_id"}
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
			tail_call: {
				flow: "interact"
				input_map: {
					mission_id:         {$ref: "input.mission_id"}
					goal_id:            {$ref: "context.dispatch_config.goal_id", default: ""}
					flow_directive:     {$ref: "context.dispatch_config.flow_directive"}
					target_file_path:   {$ref: "context.dispatch_config.target_file_path", default: ""}
					working_directory:  {$ref: "context.mission.config.working_directory"}
					interaction_mode:   {$ref: "context.dispatch_config.interaction_mode", default: ""}
					run_command:        {$ref: "context.dispatch_config.run_command", default: ""}
					interactive_prompt: {$ref: "context.dispatch_config.interactive_prompt", default: ""}
					charter_mode:       {$ref: "context.dispatch_config.charter_mode", default: ""}
				}
			}
		}

		dispatch_functional_fix: #StepDefinition & {
			action:      "noop"
			description: "Fix a file identified by failed functional test"
			context: required: ["dispatch_config", "mission"]
			tail_call: {
				flow: {$ref: "context.dispatch_config.flow"}
				input_map: {
					mission_id:               {$ref: "input.mission_id"}
					goal_id:                  {$ref: "context.dispatch_config.goal_id", default: ""}
					goal_description:         {$ref: "context.dispatch_config.goal_description", default: ""}
					flow_directive:           {$ref: "context.dispatch_config.flow_directive"}
					target_file_path:         {$ref: "context.dispatch_config.target_file_path", default: ""}
					working_directory:        {$ref: "context.mission.config.working_directory"}
					failed_attempts_context:  {$ref: "context.dispatch_config.failed_attempts_context", default: null}
					error_output:             {$ref: "context.dispatch_config.error_output", default: ""}
					error_description:        {$ref: "context.dispatch_config.error_description", default: ""}
					what_happened:            {$ref: "context.dispatch_config.what_happened", default: ""}
					error_headline:           {$ref: "context.dispatch_config.error_headline", default: ""}
					// Phase A / D — structured operation spec for file_ops
					// routing. target_symbol tells file_ops whether to
					// patch (symbol in AST) or add_symbol (symbol missing).
					// change_spec is the authoring directive consumed by
					// whichever sub-flow runs.
					target_symbol:            {$ref: "context.dispatch_config.target_symbol", default: ""}
					change_spec:              {$ref: "context.dispatch_config.change_spec", default: ""}
					diagnosis_kind:           {$ref: "context.dispatch_config.diagnosis_kind", default: ""}
					// Structured module-fix declaration — the literal
					// module-level line accompanying kind == "module_fix".
					module_statement:         {$ref: "context.dispatch_config.module_statement", default: ""}
					// Multi-symbol patching (505 round). List of
					// co-dependent symbols in the same file that must
					// change alongside target_symbol to keep the
					// contract consistent. Default is empty list —
					// the common case is a local change.
					related_symbols:          {$ref: "context.dispatch_config.related_symbols", default: []}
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
			resolver: {
				type: "rule"
				rules: [
					// A PASS NO LONGER FINALIZES — see code_core/mission_control.cue.
					{condition: "result.status == 'success'", transition: "mark_quality_verified"},
					{condition: "true", transition: "harvest_quality_findings"},
				]
			}
			publishes: ["quality_results", "gate_failure_reason"]
		}

		// Harvest gate findings into goals (one per finding, classified by the
		// summarize `class`). Reached from dispatch_quality_gate on failure. New/
		// reopened goals route through check_phase to their sweeps (functional ->
		// functional_sweep_next + interact re-test; quality -> quality_sweep_next).
		mark_quality_verified: #StepDefinition & {
			action:      "mark_quality_verified"
			description: "Record that the quality gate passed"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "check_phase"},
				]
			}
		}

		// ── Polish gate (rank 60, opt-in via top_phase: polish) ──
		// Mirrors code_core/mission_control.cue. These controllers share
		// CODE_CORE_PHASES, so evaluate_phases returns 'polish' for them too —
		// without these steps the router would fall through to its default and
		// silently re-plan instead of running the consumer pass.
		dispatch_polish_gate: #StepDefinition & {
			action:      "flow"
			description: "Consumer evaluation pass over the finished product"
			flow:        "polish_gate"
			context: required: ["mission"]
			input_map: {
				working_directory:        {$ref: "context.mission.config.working_directory"}
				mission_id:               {$ref: "input.mission_id"}
				architecture_run_command: {$ref: "context.mission.architecture.run_command", default: ""}
				architecture:             {$ref: "context.mission.architecture", default: ""}
				mission_goals:            {$ref: "context.mission.goals", default: ""}
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "harvest_polish_findings"},
				]
			}
			publishes: ["polish_findings", "consumer_report", "experience_summary", "triaged_findings"]
		}

		harvest_polish_findings: #StepDefinition & {
			action:      "harvest_polish_findings"
			description: "Create/re-open goals from the consumer's experience"
			context: {
				required: ["mission"]
				optional: ["polish_findings", "consumer_report", "experience_summary", "triaged_findings"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "check_phase"},
				]
			}
		}

		harvest_quality_findings: #StepDefinition & {
			action:      "harvest_quality_findings"
			description: "Create/re-open goals from quality-gate findings"
			context: {
				required: ["mission"]
				optional: ["quality_results", "gate_failure_reason"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.done == true", transition: "completed"},
					{condition: "true", transition: "check_phase"},
				]
			}
		}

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
			publishes: ["dispatch_config"]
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

		// Cross-goal regression suite (mirror of code_core mission_control): run
		// every completed goal's acceptance checks after an edit lands; reopen
		// any goal whose check now fails. Deterministic; clears its own trigger.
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
			publishes: ["mission", "env_failure_evidence", "env_expected_outcome", "env_affected_goal_ids", "env_common_cause_signature"]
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
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "store_env_escalation"}]
			}
			// escalation_started: False when no session could open — the
			// store step then re-arms the signature instead of storing.
			publishes: ["escalation_summary", "escalation_started"]
		}

		store_env_escalation: #StepDefinition & {
			action:      "store_env_escalation_findings"
			description: "Write the escalation's findings onto the affected goals"
			context: {
				required: ["mission"]
				optional: ["escalation_summary", "env_affected_goal_ids", "escalation_started", "env_common_cause_signature"]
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
			tail_call: {
				flow: {$ref: "context.dispatch_config.flow"}
				input_map: {
					mission_id:        {$ref: "input.mission_id"}
					goal_id:           {$ref: "context.dispatch_config.goal_id", default: ""}
					goal_description:  {$ref: "context.dispatch_config.goal_description", default: ""}
					flow_directive:    {$ref: "context.dispatch_config.flow_directive"}
					target_file_path:  {$ref: "context.dispatch_config.target_file_path", default: ""}
					working_directory: {$ref: "context.mission.config.working_directory"}
					error_output:      {$ref: "context.dispatch_config.error_output", default: ""}
					what_happened:     {$ref: "context.dispatch_config.what_happened", default: ""}
					error_headline:    {$ref: "context.dispatch_config.error_headline", default: ""}
					target_symbol:     {$ref: "context.dispatch_config.target_symbol", default: ""}
					change_spec:       {$ref: "context.dispatch_config.change_spec", default: ""}
					diagnosis_kind:    {$ref: "context.dispatch_config.diagnosis_kind", default: ""}
					module_statement:  {$ref: "context.dispatch_config.module_statement", default: ""}
					related_symbols:   {$ref: "context.dispatch_config.related_symbols", default: []}
				}
			}
		}

		// ══════════════════════════════════════════════════════════
		// Terminal and parking states
		// ══════════════════════════════════════════════════════════

		completed: #StepDefinition & {
			action:      "finalize_mission"
			description: "Mark mission complete"
			context: optional: ["mission", "quality_results"]
			terminal: true
			status:   "completed"
		}

		idle: #StepDefinition & _templates.controller_idle & {_self: "mission_control_contracted"}

		aborted: #StepDefinition & _templates.mission_aborted
	}

	entry: "load_state"
}
