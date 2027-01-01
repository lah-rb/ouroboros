// ops_task.cue — Ops work cycle (v1)
//
// One pass at the task: craft an "accomplish" operator brief, drive the
// terminal via run_session, derive the definition-of-done GROUNDED in the
// explored workspace (first pass; retried while empty), run the done-checks
// + the artifact oracle, and judge completion. Marks the task goal complete
// (done) or stores feedback and loops (not done), then returns to
// ops_control. Dispatched per cycle from ops_control's task_exec phase; the
// loop is bounded by the cycle/wall-clock budget.

package ouroboros

ops_task: #FlowDefinition & {
	flow:    "ops_task"
	version: 1
	description: """
		One ops work cycle: accomplish-charter → run_session → completion
		checks → judge → complete or loop-with-feedback.
		"""

	context_tier: "project_goal"
	ends: {
		success: {}
		in_progress: {}
		failed: {}
	}

	input: {
		required: ["mission_id", "working_directory"]
	}

	defaults: config: temperature: "t*0.4"

	steps: {

		load_state: #StepDefinition & _templates.load_mission & {
			description: "Load mission state"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.mission.status == 'active'", transition: "gather_context"},
					{condition: "true", transition: "return_loop"},
				]
			}
			publishes: ["mission"]
		}

		// Ground the cycle in the actual working directory BEFORE planning, so the
		// charter plans against the real files (with content snippets for small
		// scripts/data — _extract_signature returns the first 50 lines for non-code
		// files) instead of blind. Deterministic, zero inference (a file scan).
		// Broad include_patterns cover shell/data/config, not just code (the
		// default scan_project set misses *.sh/*.csv — the grid/ingest gotcha).
		// Re-runs each cycle so the manifest reflects edits from the prior pass.
		gather_context: #StepDefinition & {
			action:      "scan_project"
			description: "Scan the working directory so the charter plans against real files"
			context: required: ["mission"]
			params: {
				root: {$ref: "input.working_directory"}
				include_patterns: [
					"*.py", "*.js", "*.ts", "*.tsx", "*.jsx", "*.rs", "*.go",
					"*.rb", "*.java", "*.kt", "*.c", "*.h", "*.cpp", "*.hpp",
					"*.cc", "*.sh", "*.bash", "*.zsh", "*.pl", "*.php", "*.lua",
					"*.sql", "*.yaml", "*.yml", "*.toml", "*.json", "*.cfg",
					"*.ini", "*.conf", "*.env", "*.txt", "*.md", "*.csv",
					"*.tsv", "Makefile", "Dockerfile",
					// modality sidecars (auto-digested image/audio text)
					"*.vltext", "*.transcript.txt",
				]
				signature_depth: "imports_and_exports"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "exa_probe_gate"}]
			}
			publishes: ["project_manifest"]
		}

		// Provision the environment FIRST (install the tools the task needs), so
		// the work session runs in a ready env and stays observe-only. terminal-
		// bench expects agents to manipulate the env (its grader runs in the same
		// container and supplies its own test deps). Reuses project_ops's
		// install-runner; run_command routes into the container via the adapter.
		// ── Stuck-task external search (anti-give-up dynamic arm) ──────
		// When the task has looped without completing (attempts >= 2), pull in NEW
		// information the agent can't derive alone: an exa web search on the problem,
		// surfaced into the charter as an Observation. The STATIC anti-give-up language
		// handles persistence; this is the one dynamic arm, fired once per stuck task.
		exa_probe_gate: #StepDefinition & {
			action:      "exa_probe_gate"
			description: "Gate the stuck-task web search (attempts >= 2, once)"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.should_search == true", transition: "exa_search"},
					{condition: "true", transition: "plan_provision"},
				]
			}
			may_publish: {
				search_queries: "no search is due"
			}
		}

		exa_search: #StepDefinition & {
			action:      "exa_search"
			description: "Web-search the stuck problem via the Exa MCP"
			context: {
				required: ["mission", "search_queries"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "store_search_findings"}]
			}
			publishes: ["raw_search_results"]
		}

		store_search_findings: #StepDefinition & {
			action:      "store_search_findings"
			description: "Store the exa hits on the mission for the charter (one-shot)"
			context: {
				required: ["mission", "raw_search_results"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "plan_provision"}]
			}
			may_publish: {
				mission: "the mission has no task definition"
			}
		}

		plan_provision: #StepDefinition & {
			action:      "inference"
			description: "Plan setup/install commands the task's environment needs"
			context: required: ["mission"]
			prompt_template: {
				template: "ops/plan_provision"
				output: "parsed"
				context_keys: ["task_spec", "workspace_ledger", "feedback_block"]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "task_spec"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_workspace_ledger", output_key: "workspace_ledger"
					params: {source: {$ref: "context.mission.workspace_ledger"}}},
				{formatter: "format_feedback_block", output_key: "feedback_block"
					params: {source: {$ref: "context.mission.task_definition"}}},
			]
			// MEDIUM: environment/setup planning — dev/REASONING_DEPTH_POLICY_2026-08-16.md
			config: effort: 50
			config: temperature: "t*0.2"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "run_provision"},
					{condition: "true", transition: "plan_charter"},
				]
			}
			publishes: ["inference_response"]
		}

		run_provision: #StepDefinition & {
			action:      "execute_project_setup"
			description: "Run the planned setup/install commands (in the container)"
			context: required: ["inference_response"]
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "plan_charter"}]
			}
			// decide books each setup action on the workspace ledger.
			publishes: ["setup_results"]
		}

		// Craft the operator brief (the run_session execution_persona). The raw
		// prose response IS the persona; the feedback block (empty on the first
		// attempt) carries the prior judge's note.
		plan_charter: #StepDefinition & {
			action:      "inference"
			description: "Write an accomplish-charter for the terminal session"
			context: {
				required: ["mission", "project_manifest"]
			}
			prompt_template: {
				template: "ops/charter_accomplish"
				// A CHARTER for a human-style terminal operator: run_terminal takes it
				// as prose and nothing parses it (PROMPTING_CONVENTIONS.md §5).
				output: "free_text"
				context_keys: ["task_spec", "workspace_context", "search_findings_block", "workspace_ledger", "feedback_block", "router_findings"]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "task_spec"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_project_listing", output_key: "workspace_context"
					params: {source: {$ref: "context.project_manifest"}}},
				{formatter: "format_workspace_ledger", output_key: "workspace_ledger"
					params: {source: {$ref: "context.mission.workspace_ledger"}}},
				{formatter: "format_feedback_block", output_key: "feedback_block"
					params: {source: {$ref: "context.mission.task_definition"}}},
				{formatter: "format_search_findings", output_key: "search_findings_block"
					params: {source: {$ref: "context.mission"}}},
				{formatter: "format_mission_meta", output_key: "router_findings"
					params: {mission: {$ref: "context.mission"}, field: "router_findings"}},
			]
			config: temperature: "t*0.4"
			// critical planning step: deliberate (per-request completion head-swap)
			config: effort:      75
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "run_terminal"},
					{condition: "true", transition: "return_loop"},
				]
			}
			publishes: ["inference_response"]
		}

		// Drive the terminal — the raw charter is the persona (reused verbatim).
		run_terminal: #StepDefinition & {
			action:      "flow"
			description: "Accomplish the task in an interactive terminal session"
			flow:        "run_session"
			input_map: {
				execution_persona: {$ref: "context.inference_response"}
				working_directory: {$ref: "input.working_directory"}
			}
			on_failed: {
				to:      "return_failed"
				because: "nobody worked on the task, so there is nothing to check"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "gate_reground_criteria"}]
			}
			publishes: ["terminal_output", "inference_session_id"]
		}

		// ── Grounded definition-of-done derivation ("reground" = historical name) ──
		// Derives the done-criteria grounded in the explored workspace so the
		// gate requires the real artifact (the blind pre-exploration derivation
		// was removed — this is the only pass). The definition-of-done is
		// MANDATORY: the store marks it grounded only when non-empty, so a
		// failed/empty derivation retries next cycle (bounded by the budget).
		// run_checks below then enforces the stored criteria.
		gate_reground_criteria: #StepDefinition & {
			action:      "gate_reground_criteria"
			description: "Gate the grounded criteria derivation (until grounded)"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.needs_reground == true", transition: "reground_criteria"},
					{condition: "true", transition: "run_checks"},
				]
			}
		}

		reground_criteria: #StepDefinition & {
			// Evidence sized to the serving window at render (agent/context_fit.py): whole beside the prompt, else the most recent part.
			fit: {session_tail: "tail"}
			action:      "inference"
			description: "Derive the definition-of-done grounded in the explored workspace"
			context: {
				required: ["mission", "project_manifest", "terminal_output"]
			}
			prompt_template: {
				template: "ops/reground_completion_criteria"
				output: "parsed"
				context_keys: ["task_spec", "working_directory", "workspace_context", "session_tail"]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "task_spec"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_mission_meta", output_key: "working_directory"
					params: {mission: {$ref: "context.mission"}, field: "config.working_directory"}},
				{formatter: "format_project_listing", output_key: "workspace_context"
					params: {source: {$ref: "context.project_manifest"}}},
				{formatter: "format_session_tail", output_key: "session_tail"
					params: {source: {$ref: "context.terminal_output"}}},
			]
			config: temperature: "t*0.1"
			// assessment/planning steps run deliberate (head-swap; session-path)
			config: effort:      75
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "store_reground_criteria"},
					{condition: "true", transition: "run_checks"},
				]
			}
			publishes: ["inference_response"]
		}

		store_reground_criteria: #StepDefinition & {
			action:      "store_reground_criteria"
			description: "Store the grounded done-criteria (union-merge; retry while empty)"
			context: required: ["mission", "inference_response"]
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "run_checks"}]
			}
			may_publish: {
				mission: "the mission has no task definition"
			}
		}

		run_checks: #StepDefinition & {
			action:      "run_validation_checks"
			description: "Run the completion checks against the final state"
			// mission is REQUIRED: the pre_compute reads the stored criteria off
			// it. The accumulator is filtered to a step's declared context, so an
			// undeclared mission would render an empty strategy → zero checks →
			// the deterministic gate silently bypassed (the judge alone deciding).
			context: {
				required: ["mission", "inference_response"]
			}
			pre_compute: [{
				formatter:  "format_completion_criteria"
				output_key: "validation_strategy"
				params: {source: {$ref: "context.mission.task_definition.completion_criteria"}}
			}]
			params: max_checks: 8
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "gate_reground"}]
			}
			publishes: ["validation_results"]
		}

		// ── Grounded output-format derivation ("reground" = historical name) ──
		// Derives the output-format spec ONCE, grounded in the workspace scan +
		// terminal exploration, so the format rung can anchor the required
		// artifact (the dominant TB2 failure: a confident answer, no file
		// written). The blind pre-exploration derivation was removed — this is
		// the only pass. One-shot even on an empty result (the format gate is
		// optional); once a spec exists this skips at zero cost.
		gate_reground: #StepDefinition & {
			action:      "gate_reground_output_format"
			description: "Gate the grounded output-format derivation (fires once)"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.needs_reground == true", transition: "reground_output_format"},
					{condition: "true", transition: "artifact_oracle"},
				]
			}
		}

		reground_output_format: #StepDefinition & {
			// Evidence sized to the serving window at render (agent/context_fit.py): whole beside the prompt, else the most recent part.
			fit: {session_tail: "tail"}
			action:      "inference"
			description: "Re-derive the output-format spec grounded in the scanned workspace"
			context: {
				required: ["mission", "project_manifest", "terminal_output"]
			}
			prompt_template: {
				template: "ops/reground_output_format"
				output: "parsed"
				context_keys: ["task_spec", "working_directory", "workspace_context", "session_tail"]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "task_spec"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_mission_meta", output_key: "working_directory"
					params: {mission: {$ref: "context.mission"}, field: "config.working_directory"}},
				{formatter: "format_project_listing", output_key: "workspace_context"
					params: {source: {$ref: "context.project_manifest"}}},
				{formatter: "format_session_tail", output_key: "session_tail"
					params: {source: {$ref: "context.terminal_output"}}},
			]
			// MEDIUM: re-derive the output contract from the scanned world — dev/REASONING_DEPTH_POLICY_2026-08-16.md
			config: effort: 50
			config: temperature: "t*0.1"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "store_reground_format"},
					{condition: "true", transition: "artifact_oracle"},
				]
			}
			publishes: ["inference_response"]
		}

		store_reground_format: #StepDefinition & {
			action:      "store_reground_output_format"
			description: "Parse + store the grounded spec; mark grounded (one-shot)"
			context: required: ["mission", "inference_response"]
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "artifact_oracle"}]
			}
			may_publish: {
				mission: "the mission has no task definition"
			}
		}

		// ── Artifact oracle: all deterministic rungs, ONE artifact read ──
		// Runs the sanity floor (degenerate answer: empty / error-trace / bare
		// 0 / placeholder — the literal-"0" gaming that passed count-dataset-
		// tokens), the output-format SHAPE check vs the derived spec (`[e2e4]`
		// vs `e2e4`, a missing key, the wrong filename), and the profile-gated
		// rung (service liveness / transform conservation / archive round-trip)
		// in one step over one cached read of the produced artifact. Each rung
		// keeps its own gate/fail-safe semantics and appends REQUIRED fails to
		// validation_results; a clean sanity floor on an answer task routes to
		// the light plausibility turn. Zero inference.
		artifact_oracle: #StepDefinition & {
			action:      "check_artifact_oracles"
			description: "Deterministic artifact rungs (sanity + format + profile), one read"
			context: {
				required: ["mission", "validation_results"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.check_plausibility == true", transition: "sanity_plausibility"},
					{condition: "true", transition: "probe_gate"},
				]
			}
			publishes: ["validation_results"]
			may_publish: {
				sanity_artifact_excerpt: "the sanity floor already decided, or there is no answer file to judge"
			}
		}

		sanity_plausibility: #StepDefinition & {
			// Evidence sized to the serving window at render (agent/context_fit.py): whole beside the prompt, else the most recent part.
			fit: {sanity_artifact_excerpt: "tail"}
			action:      "inference"
			description: "Judge whether the produced answer is plausible (type/magnitude)"
			context: required: ["mission", "sanity_artifact_excerpt"]
			prompt_template: {
				template: "ops/check_sanity_plausibility"
				output: "parsed"
				context_keys: ["task_spec", "sanity_artifact_excerpt"]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "task_spec"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
			]
			config: temperature: "t*0.1"
			// EFFORT 50 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md;
			// was 75): the light-inference rung — conservative, fails only on an
			// obvious type/format/magnitude mismatch. Magnitude estimates want
			// some thought (50 still thinks on binary families), not the verdict
			// tier; judge_step and verify_completion follow.
			config: effort:      50
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "record_sanity"}]
			}
			publishes: ["inference_response"]
		}

		record_sanity: #StepDefinition & {
			action:      "record_output_sanity"
			description: "Append a required fail on a confident implausible verdict"
			context: {
				required: ["inference_response", "validation_results", "sanity_artifact_excerpt"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "probe_gate"}]
			}
			may_publish: {
				validation_results: "the answer is plausible, so there is no row to add"
			}
		}

		// ── Tiered asym-probe (property-based differential test) ──────────
		// Only rule-inference tasks (implement a callable pinned by worked
		// examples that may under-determine the rule — grid is the archetype)
		// reach the probe; everything else skips straight to the judge at zero
		// inference cost. When it runs, the probe generates a property test
		// (invariant-first, no oracle) and appends its PASS/FAIL as a REQUIRED
		// check, so a violation loops the task with the counterexample as
		// feedback through the existing judge/decide path.
		probe_gate: #StepDefinition & {
			action:      "detect_solver_task"
			description: "Gate the asym-probe to function+examples tasks"
			context: {
				required: ["mission", "validation_results"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.run_probe == true", transition: "probe_generate"},
					{condition: "true", transition: "judge_step"},
				]
			}
		}

		probe_generate: #StepDefinition & {
			action:      "inference"
			description: "Generate a property-based differential test for the candidate"
			context: required: ["mission"]
			prompt_template: {
				template: "ops/generate_property_test"
				output: "parsed"
				context_keys: ["task_spec"]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "task_spec"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
			]
			config: temperature: "t*0.2"
			// EFFORT 75 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md):
			// code-gen whose result becomes a REQUIRED check — a bad probe loops a
			// correct task. Matches its quality_gate twin (high since a2442e96).
			// Undeclared, it served default_effort.
			config: effort:      75
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "probe_run"},
					{condition: "true", transition: "judge_step"},
				]
			}
			publishes: ["inference_response"]
		}

		probe_run: #StepDefinition & {
			action:      "run_property_probe"
			description: "Run the property test; append PASS/FAIL as a required check"
			context: {
				required: ["inference_response", "validation_results"]
			}
			params: working_directory: {$ref: "input.working_directory"}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "judge_step"}]
			}
			publishes: ["validation_results"]
		}

		// Judge: confirm genuinely done (backstop on the checks) or produce
		// feedback for the next attempt.
		judge_step: #StepDefinition & {
			// Evidence sized to the serving window at render (agent/context_fit.py): whole beside the prompt, else the most recent part.
			fit: {validation_summary: "tail", session_tail: "tail"}
			action:      "inference"
			description: "Judge whether the task is complete"
			context: {
				required: ["mission", "validation_results", "terminal_output"]
			}
			prompt_template: {
				template: "ops/judge_task_completion"
				output: "parsed"
				context_keys: ["task_spec", "validation_summary", "session_tail"]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "task_spec"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
				{formatter: "format_validation_results", output_key: "validation_summary"
					params: {source: {$ref: "context.validation_results"}}},
				{formatter: "format_session_tail", output_key: "session_tail"
					params: {source: {$ref: "context.terminal_output"}}},
			]
			config: temperature: "t*0.1"
			// assessment/planning steps run deliberate (head-swap; session-path)
			config: effort:      75
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "reprobe_completion"}]
			}
			publishes: ["inference_response"]
		}

		// ── Verify-before-harvest: re-probe the completion before harvest ──
		// The judge claimed done — don't take its word. Re-run the completion
		// criteria against the live container + re-read the produced artifact into
		// a fresh transcript, then a verify turn confirms genuine completion. The
		// verdict rides validation_results as a required check, so decide derives
		// done from the survivor. Gated: skips straight to decide when the judge
		// did not claim done (no point re-probing a not-done cycle).
		reprobe_completion: #StepDefinition & {
			action:      "reprobe_completion"
			description: "Re-probe completion criteria + artifact when the judge claims done"
			context: {
				required: ["mission", "inference_response"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.do_verify == true", transition: "verify_completion"},
					{condition: "true", transition: "decide"},
				]
			}
			may_publish: {
				vbh_transcript: "the claim is not checked again: no completion was claimed, or it cannot be"
				judge_response: "the claim is not checked again: no completion was claimed, or it cannot be"
			}
		}

		verify_completion: #StepDefinition & {
			// Evidence sized to the serving window at render (agent/context_fit.py): whole beside the prompt, else the most recent part.
			fit: {vbh_transcript: "tail"}
			action:      "inference"
			description: "Confirm genuine completion from the fresh re-probe"
			context: required: ["mission", "vbh_transcript"]
			prompt_template: {
				template: "ops/verify_completion"
				output: "parsed"
				context_keys: ["task_spec", "vbh_transcript"]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_mission_meta", output_key: "task_spec"
					params: {mission: {$ref: "context.mission"}, field: "objective"}},
			]
			config: temperature: "t*0.1"
			// assessment/planning steps run deliberate (head-swap; session-path)
			config: effort:      75
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "record_completion_verify"}]
			}
			publishes: ["inference_response"]
		}

		record_completion_verify: #StepDefinition & {
			action:      "record_completion_verify"
			description: "Append a required fail on a confident not-done verify verdict"
			context: {
				required: ["inference_response", "validation_results"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "decide"}]
			}
			publishes: ["validation_results"]
		}

		// decide reads the judge verdict from judge_response when the verify
		// turn ran (reprobe_completion published it; verify_completion then
		// overwrote inference_response), else from inference_response directly.
		decide: #StepDefinition & {
			action:      "judge_task_completion"
			description: "Complete the goal (done) or store feedback (loop)"
			context: {
				required: ["mission", "inference_response", "validation_results"]
				// setup_results: this cycle's provision run, for the ledger.
				optional: ["judge_response", "setup_results"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.task_done == true", transition: "end_session_success"},
					{condition: "true", transition: "end_session_loop"},
				]
			}
			publishes: ["mission"]
		}

		// Release the memoryful inference session run_session opened (and
		// judge_step reused) BEFORE returning — otherwise every ops cycle leaks
		// an LLMVP pool instance (the other run_session callers — quality_gate,
		// interact, diagnose_issue — all end their sessions here too).
		end_session_success: #StepDefinition & _templates.close_session & {
			_next:       "return_success"
			description: "Release the inference session (task done)"
			context: optional: ["inference_session_id"]
		}

		end_session_loop: #StepDefinition & _templates.close_session & {
			_next:       "return_loop"
			description: "Release the inference session (looping)"
			context: optional: ["inference_session_id"]
		}

		return_success: #StepDefinition & {
			action:      "noop"
			description: "Task complete — return to ops_control"
			status: "success"
			tail_call: {
				flow: "ops_control"
				input_map: {
					mission_id:  {$ref: "input.mission_id"}
				}
			}
		}

		return_failed: #StepDefinition & {
			action:      "noop"
			description: "The work session broke — return to ops_control, which tries the task again"
			status: "failed"
			tail_call: {
				flow: "ops_control"
				input_map: {
					mission_id:  {$ref: "input.mission_id"}
				}
			}
		}

		return_loop: #StepDefinition & {
			action:      "noop"
			description: "Not done — return to ops_control for another cycle"
			status: "in_progress"
			tail_call: {
				flow: "ops_control"
				input_map: {
					mission_id:  {$ref: "input.mission_id"}
				}
			}
		}
	}

	entry: "load_state"
}
