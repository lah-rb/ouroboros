// design_and_plan.cue — Architecture Design and Goal Derivation
//
// Version 5: Tier Records Architecture.
//
// Key changes from v4:
//   - Plan generation removed (generate_plan, parse_plan steps deleted)
//   - Goals ARE the plan — derive_goals is the terminal productive step
//   - dispatch_revise removed — re-entry with existing goals re-derives them
//   - generate_plan_fallback removed (architecture parse failure → derive_goals)
//
// Three deterministic paths based on drift detection:
//
//   Path 1 (initial): No architecture → design from scratch → derive goals
//   Path 2 (drift): Architecture exists but files on disk don't match →
//                    reconcile architecture → derive goals
//   Path 3 (re-entry): Architecture matches disk, goals exist →
//                       re-derive goals (idempotent)

package ouroboros

import "list"

design_and_plan: #FlowDefinition & {
	flow:    "design_and_plan"
	version: 5
	description: """
		Design or reconcile project architecture, then derive project goals.
		Goals are the plan — no separate task list. Auto-detects whether
		full architecture design is needed (no architecture), reconciliation
		is needed (drift detected), or goals can be derived directly.
		"""

	context_tier: "mission_objective"
	ends: {
		success: {}
		blocked: {}
		failed: {}
	}

	input: {
		required: ["mission_id"]
	}

	defaults: config: temperature: "t*0.6"

	steps: {

		// ── Phase 1: Load mission and scan workspace ────────────────

		load_mission: #StepDefinition & _templates.load_mission & {
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.mission.status == 'active'", transition: "scan_workspace"},
					{condition: "true", transition: "failed"},
				]
			}
			publishes: ["mission"]
		}

		scan_workspace: #StepDefinition & _templates.scan_workspace & {
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "build_repomap"}]
			}
		}

		build_repomap: #StepDefinition & {
			action:      "build_and_query_repomap"
			description: "Build AST-based dependency map of existing code"
			params: {
				root:             "."
				include_patterns: ["*.py", "*.js", "*.ts", "*.rs", "*.yaml", "*.yml"]
				max_chars:        4000
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "design_gate_route"}]
			}
			publishes: ["repo_map_formatted"]
		}

		// ── Phase 1b: Deterministic drift routing (design_gate, mode:route) ──
		//
		// The unified design_gate action, PRE-design pass: it computes drift
		// facts and routes design-vs-reconcile-vs-derive. Its POST-parse sibling
		// (design_gate_facts, mode:facts) republishes the same facts for the
		// coherence critic. Routing must stay before design, so only the action
		// name is unified — not the step's position.

		design_gate_route: #StepDefinition & {
			action:      "design_gate"
			description: "design_gate (mode:route) — drift facts route design/reconcile/derive"
			params: mode: "route"
			context: {
				required: ["mission", "project_manifest"]
			}
			resolver: {
				type: "rule"
				rules: [
					// A first design researches the domain first, when the run
					// allows web access (config.web_research; the tb adapter
					// turns it off for hermetic, comparison-clean runs).
					{condition: "result.has_architecture == false and context.mission.config.web_research == true", transition: "domain_research"},
					{condition: "result.has_architecture == false", transition: "design_initial"},
					{condition: "result.drift_detected == true", transition: "design_reconcile"},
					// Goals exist, no drift — re-derive goals (idempotent)
					{condition: "result.has_tasks == true", transition: "derive_goals"},
					{condition: "true", transition: "derive_goals"},
				]
			}
		}

		// ── Phase 1c: Domain research, BEFORE the first design pass ──
		//
		// It ran after the design gate passed until 2026-09-24 — a porting
		// leftover from promoting design to a full phase. The architecture
		// (file layout, state shapes, save contract) was fixed before a single
		// search, and the summary reached nothing but a note that later
		// prompts did not carry. Research now feeds design_initial's prompt
		// directly (research_summary); the structural phase does not need it.
		//
		// Domain research is BIMODAL (opt-in via mission config
		// deep_research, Luke 2026-07-24): the deep_research sweep costs
		// ~66 completions/wave — nearly free on batched gpt-oss, punishing
		// on pooled 20 tok/s substrates — so the default stays the
		// one-shot search and missions must opt in. A/B lineage:
		// gptoss_393k_retest (one-shot) vs gptoss_deepresearch_ab (sweep).
		domain_research: #StepDefinition & {
			action:      "noop"
			description: "Route domain research: deep sweep (opt-in) or one-shot"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "context.mission.config.deep_research == true", transition: "deep_domain_research"},
					{condition: "true", transition: "quick_domain_research"},
				]
			}
		}

		quick_domain_research: #StepDefinition & {
			action:      "flow"
			description: "Search for domain knowledge to inform the project"
			flow:        "research"
			context: required: ["mission"]
			input_map: {
				research_query: {$ref: "context.mission.objective"}
				max_results:    3
			}
			on_failed: {
				to:      "design_initial"
				because: "the design is made without research"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "save_research"},
					// No results or a failed search: design proceeds without it.
					{condition: "true", transition: "design_initial"},
				]
			}
			may_publish: {
				research_summary: "the search found nothing"
			}
		}

		deep_domain_research: #StepDefinition & {
			action:      "flow"
			description: "Parallel verified research sweep (opt-in)"
			flow:        "deep_research"
			context: required: ["mission"]
			input_map: {
				brief:             {$ref: "context.mission.objective"}
				working_directory: {$ref: "context.mission.config.working_directory"}
			}
			on_failed: {
				to:      "design_initial"
				because: "the design is made without research"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "save_research"},
					{condition: "true", transition: "design_initial"},
				]
			}
			publishes: ["research_summary"]
		}

		// Kept as the mission's record of what research found.
		save_research: #StepDefinition & _templates.push_note & {
			context: required: ["mission", "research_summary"]
			params: {
				category:    "codebase_observation"
				content_key: "research_summary"
				tags: ["proactive", "domain_knowledge"]
				source_flow: "design_and_plan"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "design_initial"}]
			}
		}

		// ── Phase 2a: Initial architecture design ───────────────────
		//
		// Both design_initial and design_reconcile share most of their
		// shape. Differences: reconcile has an extra pre_compute formatter
		// (format_existing_architecture), so only its prompt names
		// existing_architecture, and it routes to a different parser step on
		// success.

		let _design_context_keys = [
			"mission_objective", "repo_map_formatted",
			"project_file_list",
			// design_reconcile adds the gate's verdict, which no step consumed
			// once, so every reconcile attempt was blind to the defect it was
			// meant to fix. See the gate_feedback section in
			// design_architecture.yaml.
			// What domain research found (Phase 1c) — "" when research
			// was off or empty, and the template section is conditional.
			"research_summary",
		]

		let _design_step = {
			action: "inference"
			context: {
				required: ["mission", "project_manifest", "repo_map_formatted"]
				optional: [...string]
			}
			prompt_template: {
				template: "design_and_plan/design_architecture"
				output: "parsed"
				input_keys: []
			}
			config: temperature: "t*0.2"
			publishes: ["inference_response"]
		}

		let _design_base_precompute = [
			{formatter: "format_mission_meta", output_key: "mission_objective"
				params: {mission: {$ref: "context.mission"}, field: "objective"}},
			{formatter: "format_project_file_list", output_key: "project_file_list"
				params: {source: {$ref: "context.project_manifest"}}},
		]

		design_initial: #StepDefinition & _design_step & {
			description: "Design project architecture from scratch"
			context: optional: ["research_summary"]
			// critical planning step: deliberate (per-request completion head-swap)
			// XHIGH (2026-08-16): singular, low-frequency, highest-consequence turn —
			// the research sandwich puts the ceiling at plan/verify ends, never in
			// the loop body; families without xhigh serve HIGH via the server clamp.
			config: effort: 100
			prompt_template: context_keys: _design_context_keys
			pre_compute: _design_base_precompute
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "parse_architecture"},
					// RETRY A BARREN GENERATION before giving up. A degenerate
					// abort (the server killing a runaway) returns 0 tokens, and
					// this step used to fall straight through to `failed` — so a
					// single bad sample on the FIRST inference of the run killed
					// the whole mission. Observed 2026-07-30: gemma-4-31b lost an
					// entire tier arm to one run-length abort, 1 minute in, with
					// zero files written.
					//
					// The asymmetry that made it wrong: design_gate_critique below
					// fails OPEN on exactly this condition, with a comment saying
					// a critic that could not run must not block. The same reasoning
					// applies here and had simply never been applied — but this step
					// cannot fail open (there is no architecture yet to carry
					// forward), so the equivalent is a bounded retry.
					//
					// glm proved the retry works: a degenerate abort at a CONTENT
					// step retried on the same prompt and completed normally, so
					// lethality here was positional, not intrinsic.
					{condition: "meta.attempt <= 2", transition: "design_initial"},
					{condition: "true", transition: "failed"},
				]
			}
		}

		// ── Phase 2b: Architecture reconciliation (drift detected) ──

		design_reconcile: #StepDefinition & _design_step & {
			description: "Reconcile architecture with drifted codebase"
			// The drift route gets here before any verdict.
			context: optional: ["design_gate_feedback", "research_summary"]
			prompt_template: context_keys: list.Concat([_design_context_keys, ["design_gate_feedback", "existing_architecture"]])
			pre_compute: list.Concat([_design_base_precompute, [
				{formatter: "format_existing_architecture", output_key: "existing_architecture"
					params: {source: {$ref: "context.mission.architecture"}}},
			]])
			// MEDIUM (2026-08-16): reconcile architecture with a drifted codebase — dev/REASONING_DEPTH_POLICY_2026-08-16.md
			// EFFORT 100 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md): it is
			// also the design gate's repair path (design_gate_ground → here, at most
			// twice, then the mission FAILS with zero files written: abcfb6c5). It
			// emits the same whole architecture as design_initial.
			config: effort: 100
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "parse_architecture_reconcile"},
					{condition: "true", transition: "failed"},
				]
			}
		}

		// ── Phase 3: Parse and persist architecture ──────────────────

		parse_architecture: #StepDefinition & {
			action:      "parse_and_store_architecture"
			description: "Parse architecture JSON and store as mission.architecture"
			context: required: ["mission", "inference_response"]
			on_failed: {
				to:      "derive_goals"
				because: "the goals are derived from the design the mission has, if any"
			}
			resolver: {
				type: "rule"
				rules: [
					// Parsed OK — send the blueprint through the coherence gate
					// (design_gate_facts → critique → ground) before goals. The
					// web_research fork now lives on design_gate_pass.
					{condition: "result.architecture_parsed == true", transition: "design_gate_facts"},
					// Parse failed — derive goals from whatever we have (unchanged
					// permissive fallthrough; a malformed blueprint is out of the
					// coherence gate's scope).
					{condition: "true", transition: "derive_goals"},
				]
			}
			publishes: ["mission", "architecture"]
		}

		parse_architecture_reconcile: #StepDefinition & {
			action:      "parse_and_store_architecture"
			description: "Parse updated architecture after drift reconciliation"
			context: required: ["mission", "inference_response"]
			on_failed: {
				to:      "derive_goals"
				because: "the goals are derived from the design the mission has"
			}
			resolver: {
				type: "rule"
				rules: [
					// Re-critique the reconciled blueprint through the coherence gate.
					{condition: "result.architecture_parsed == true", transition: "design_gate_facts"},
					{condition: "true", transition: "derive_goals"},
				]
			}
			publishes: ["mission", "architecture"]
		}

		// ── Phase 3c: design_gate — adversarial coherence critique ──────
		//
		// After a blueprint is parsed (fresh or reconciled), critique it for
		// internal coherence (import_scheme vs run_command vs module paths vs the
		// run-from-source tooling convention) BEFORE deriving goals. Loops
		// reconcile ≤2× on a concrete incoherence, then BLOCKS the mission
		// (→ failed) rather than build an unrunnable blueprint.

		design_gate_facts: #StepDefinition & {
			action:      "design_gate"
			description: "design_gate (mode:facts) — publish drift facts for the critic"
			params: mode: "facts"
			context: {
				required: ["mission", "project_manifest"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "design_gate_critique"}]
			}
			publishes: ["drift_facts"]
		}

		design_gate_critique: #StepDefinition & {
			action:      "inference"
			description: "Adversarially critique the blueprint for internal coherence"
			// FRESH CONTEXT: declare ONLY mission + drift_facts — NOT
			// inference_response or repo_map_formatted — so _build_step_input
			// strips the design step's reasoning and the critic judges the
			// blueprint independently. The pre_compute renders the evidence bundle
			// from mission.architecture (the parsed object, not the design prose).
			context: {
				required: ["mission", "drift_facts"]
			}
			prompt_template: {
				template: "design_and_plan/critique_coherence"
				output: "parsed"
				context_keys: [
					"blueprint_summary", "mission_objective",
					"tooling_convention", "drift_facts_rendered", "prior_rejection",
				]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_critic_blueprint", output_key: "blueprint_summary"
					params: {source: {$ref: "context.mission.architecture"}}},
				{formatter: "format_mission_meta", output_key: "mission_objective"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_tooling_convention", output_key: "tooling_convention"
					params: {source: {$ref: "context.mission.architecture"}}},
				{formatter: "format_drift_facts", output_key: "drift_facts_rendered"
					params: {source: {$ref: "context.drift_facts"}}},
				{formatter: "format_prior_rejection", output_key: "prior_rejection"
					params: {source: {$ref: "context.mission.architecture"}}},
			]
			// HIGH: one turn gates the whole build — unrunnable-layout veto AND
			// (2026-08-15) agenda coverage; its first coverage firing caught a
			// blueprint missing the defeat-screen owner. A shallow read passes
			// blueprints a deep one would return.
			// XHIGH (2026-08-16): singular, low-frequency, highest-consequence turn —
			// the research sandwich puts the ceiling at plan/verify ends, never in
			// the loop body; families without xhigh serve HIGH via the server clamp.
			config: effort: 100
			config: temperature: "t*0.1"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "design_gate_ground"},
					// Inference failure — fail OPEN to goals. "The critic couldn't
					// run" (transient LLM error) must not BLOCK; only a present,
					// concrete incoherent verdict blocks (see design_gate_ground).
					{condition: "true", transition: "derive_goals"},
				]
			}
			publishes: ["inference_response"]
		}

		design_gate_ground: #StepDefinition & {
			action:      "ground_design_gate_verdict"
			description: "Parse + ground the coherence verdict; decide pass / reconcile / block"
			context: required: ["mission", "inference_response"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.coherent == true", transition: "design_gate_pass"},
					{condition: "result.coherent == false and meta.attempt <= 2", transition: "design_reconcile"},
					// Budget spent, a concrete incoherence persists — BLOCK the
					// mission rather than build an unrunnable blueprint.
					{condition: "true", transition: "failed"},
				]
			}
			publishes: ["mission"]
			may_publish: {
				design_gate_feedback: "there is no design to criticise"
			}
		}

		design_gate_pass: #StepDefinition & {
			action:      "noop"
			description: "Blueprint coherent — derive goals (research already ran, before design)"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "derive_goals"}]
			}
		}

		// ── Phase 4: Derive project goals ───────────────────────────
		//
		// Two-pass goal derivation:
		//   Pass 1 (deterministic): structural goals from architecture modules
		//   Pass 2 (inference): functional goals from objective + architecture
		//
		// Goals ARE the plan. No separate task generation step.

		derive_goals: #StepDefinition & {
			action:      "derive_project_goals"
			description: "Derive structural and functional goals from architecture and objective"
			context: {
				required: ["mission"]
				optional: ["architecture"]
			}
			on_failed: {
				to:      "book_failed_plan"
				because: "the plan has no functional goals and is not saved: the controller plans again, from the design there is"
				cause:   "failure"
			}
			resolver: {
				type: "rule"
				rules: [
					// Asked again like design_initial, then given up for this cycle.
					{condition: "result.failed == true and meta.attempt <= 2", transition: "derive_goals"},
					{condition: "true", transition: "complete"},
				]
			}
			publishes: ["mission"]
		}

		book_failed_plan: #StepDefinition & {
			action:      "book_failed_plan"
			description: "Count the planning round that gave no functional goals"
			context: required: ["mission", "failure"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.spent == true", transition: "planning_blocked"},
					{condition: "true", transition: "return_failed"},
				]
			}
			publishes: ["mission"]
			may_publish: {
				gate_failure_reason: "the controller plans again"
			}
		}

		// ── Terminal paths ──────────────────────────────────────────

		planning_blocked: #StepDefinition & _templates.gate_blocked & {params: gate: "planning"}

		complete: #StepDefinition & {
			action:      "noop"
			description: "Architecture designed, goals derived"
			status: "success"
			tail_call: {
				flow: "mission_control"
				input_map: {
					mission_id:  {$ref: "input.mission_id"}
				}
			}
		}

		// Not `failed`, which ends the run.
		return_failed: #StepDefinition & {
			action:      "noop"
			description: "No functional goals — hand back to mission_control"
			status: "failed"
			tail_call: {
				flow: "mission_control"
				input_map: {
					mission_id:  {$ref: "input.mission_id"}
				}
			}
		}

		failed: #StepDefinition & {
			action:      "log_completion"
			description: "Design and planning failed"
			params: message: "Failed to design architecture and derive goals"
			terminal: true
			status:   "failed"
		}
	}

	entry: "load_mission"
}
