// project_ops.cue — Project Operations — Infrastructure and Tooling
//
// Responsibilities:
//   1. Scan workspace to understand current state
//   2. LLM plans what setup is needed (config files, directories, deps)
//   3. Write config files to disk
//   4. Run setup commands (mkdir, pip install, etc.)
//   5. Detect and persist validation tooling via set_env
//   6. Report to mission_control
//
// Unique capability: Only flow that runs shell setup commands.

package ouroboros

project_ops: #FlowDefinition & {
	flow:    "project_ops"
	role:    "environment"
	version: 4
	description: """
		Initialize project tooling and structure. Creates config files,
		directories, installs dependencies, and detects validation tooling.
		"""

	context_tier: "flow_directive"
	returns: {
		// `setup_complete` was declared here reading `context.setup_result`,
		// whose only publisher was the deleted `run_setup_commands` step (see
		// the removal note below). It could therefore never be present.
		// Removed 2026-07-30 rather than wired,
		// because installs are handled by collect_installs → run_installs and
		// there is nothing left for it to mean here.
		files_changed:     {type: "list", from: "context.files_changed",      optional: true}
		env_detected:      {type: "bool", from: "context.env_config",         optional: true}
		directive_report:  {type: "dict", from: "context.directive_report",   optional: true}
	}

	projections: {
		project_setup_context: _projections.project_setup_context
	}


	input: {
		// working_directory: gather_context runs prepare_context, which
		// cannot scan without it.
		required: ["mission_id", "goal_id", "flow_directive", "working_directory"]
		optional: [
			"project_setup_context", "setup_focus",
		]
	}

	defaults: config: temperature: "t*0.4"

	steps: {

		// ── Phase 1: Understand current state ───────────────────────

		gather_context: #StepDefinition & _templates.gather_project_context & {
			// Every file named, not only the types the scan reads: the two
			// turns below cannot do their job without a listing, and a retry
			// cannot change one, so only an empty workspace may lack it.
			input_map: name_every_file: true
			on_failed: {
				to:      "declare_artifacts"
				because: "the setup is planned without a view of the project"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success' and len(context.get('project_manifest') or []) == 0", transition: "skip_setup"},
					{condition: "true", transition: "declare_artifacts"},
				]
			}
		}

		// Nothing to read artifacts off and no program to write a README for:
		// both turns are skipped, the report says why, and the flow goes on
		// where write_files would have left it.
		skip_setup: #StepDefinition & {
			action:      "note_setup_skipped"
			description: "The workspace is empty: skip the setup turns, saying so"
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "check_declared_deps"}]
			}
			publishes: ["setup_skipped"]
		}

		// ── Phase 1b: Declare the files the program CREATES at runtime ──
		//
		// This used to be asked in design_architecture, BEFORE any code existed,
		// which made it a prediction. On 2026-07-29 the prediction was
		// ['save.json', '*.autosave.json'] for a program that wrote
		// `game_state.json`: the post-session flush matched nothing 22 times out
		// of 22, 91% of behavioural sessions resumed mid-run off the unflushed
		// save, and one read a CORRECT refusal as a parser bug and spent 586s
		// diagnosing working code. Asked HERE the code already exists, so the
		// answer can be read instead of guessed.
		//
		// FIRST in the flow, deliberately. Installs can fail -> escalate_env ->
		// build_report_failure, and `environment_verified` is set even on
		// failure (reporting_actions.py), so project_ops never runs again. A
		// late step would be skipped exactly when the run is already in trouble.
		//
		// Unlike interfaces/data_shapes this is NOT a contract between files —
		// nothing else in the program has to agree with it — which is why it
		// does not belong in the pre-authorship design step at all.
		declare_artifacts: #StepDefinition & {
			action:      "inference"
			description: "Name the files this program writes while running"
			context: required: ["project_manifest"]
			turn: #Turn & {
				response_shape: "json_document"
				sections: [
					{type: "role", template:        "personas/runtime_artifact_auditor", required: true},
					{type: "context_files", ref:    {$ref: "context.project_listing"}, required: true},
					{type: "instruction", template: "project_ops/declare_artifacts_rules", required: true},
					{type: "envelope", required: true},
				]
				response: {
					schema_id: "runtime_artifacts"
				}
				transitions: {
					// A missing answer must not strand the environment phase: the
					// flush degrades to its tripwire (which reports an ABSENT
					// declaration since 2026-07-29) and setup proceeds.
					default:   "persist_artifacts"
					no_answer: "plan_setup"
				}
				// LOW (2026-08-16): lists transient files as JSON.
				// EFFORT 10 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md), was 0
				// as "pure enumeration": the paths are often derived (joins,
				// f-strings), and a wrong list cost 22/22 flush misses and a 586 s
				// diagnosis of working code (see above). A glance, not a deliberation.
				config: effort:      10
				config: temperature: "t*0.0"
				retries: 3
			}
			pre_compute: [
				// format_project_listing, NOT format_project_file_list: the
				// listing carries each file's docstring, imports, def lines AND
				// module-level path constants (`SAVE_FILE = "game_state.json"`).
				// Bare names cannot answer this question — that is the whole bug.
				{formatter: "format_project_listing", output_key: "project_listing"
					params: source:                              {$ref: "context.project_manifest"}},
			]
			publishes: ["inference_response"]
		}

		persist_artifacts: #StepDefinition & {
			action:      "persist_transient_files"
			description: "Record the declaration on architecture.transient_files"
			// No earlier step of this flow makes `mission`, so it is not listed
			// and the action loads it through effects — safe because the
			// persistence manager's parse cache hands back the same shared object,
			// so the patch is visible to everything later in the cycle.
			context: required: ["inference_response"]
			// The mission it loaded: check_declared_deps notes a finding on it.
			publishes: ["mission"]
			on_failed: {
				to:      "plan_setup"
				because: "the setup goes on without the files the program writes being noted"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "plan_setup"}]
			}
		}

		// ── Phase 2: LLM plans setup ────────────────────────────────

		plan_setup: #StepDefinition & {
			action:      "inference"
			description: "Determine what setup actions are needed"
			context: {
				required: ["project_manifest"]
				optional: ["repo_map_formatted"]
			}
			turn: #Turn & {
				// MEDIUM: project setup planning — dev/REASONING_DEPTH_POLICY_2026-08-16.md
				config: effort: 50
				response_shape: "code"
				sections: [
					{type: "role", template:        "personas/project_ops_setup", required: true},
					{type: "problem", template:     "project_ops/task", required: true},
					{type: "problem", ref:          {$ref: "input.setup_focus"}, title: "Focus",
						absent_means: "no dispatch narrows the setup: the task alone says what to do"},
					{type: "context_files", ref:    {$ref: "context.project_listing"}, required: true},
					{type: "dependencies", ref:     {$ref: "context.setup_brief"}, required: true},
					{type: "instruction", template: "project_ops/plan_setup_instruction", required: true},
					{type: "envelope", required: true},
				]
				// Multi-file, varied languages — per-fence language tag is
				// authoritative, declared in the instruction template.
				response: language: ""
				transitions: {
					default:   "write_files"
					no_answer: "build_report_failure"
				}
				config: temperature: "t*0.4"
				retries: 3
			}
			pre_compute: [
				{formatter: "render_project_setup_context", output_key: "setup_brief"
					params: source:                                    {$ref: "input.project_setup_context"}},
				// format_project_listing, NOT format_project_file_list (2026-12-03),
				// for the reason declare_artifacts gives above. This step writes the
				// README, and at the environment rung the program already exists. Shown
				// bare file names, MiMo-V2.6-Pro's arm documented a game it had never
				// seen: "Crown of Embers", "a dying keep", saves in `saves/`. The game
				// was Gullmourne Light, a lighthouse coast, writing `save.json`. The
				// same title went into pyproject.toml and requirements.txt, and
				// .gitignore missed the real save file. Three blind judges charged
				// B10 for it. The listing carries what a README needs: the docstrings
				// that name the program, the path constants it writes, each module's
				// role, and the data files' heads.
				{formatter: "format_project_listing", output_key: "project_listing"
					params: source:                              {$ref: "context.project_manifest"}},
			]
			publishes: ["inference_response"]
		}

		// ── Phase 3: Write config files ─────────────────────────────
		//
		// protect_existing: the env phase CREATES missing config, never
		// REPLACES existing files — the setup planner regenerates
		// scaffolding it deems "typical" on brownfield repos (fsspec: a
		// Poetry pyproject over the real one broke the grader's install).
		// Targeted edits to existing configs belong to diagnosis-driven
		// flows, not setup.

		write_files: #StepDefinition & _templates.write_files & {
			params: protect_existing: true
			resolver: {
				type: "rule"
				rules: [
					// `plan_setup` declares response_shape: "code" and its
					// instruction demands `# === FILE: <path> ===` fences, so a
					// response with no fences is a CONTRACT VIOLATION, not an
					// empty result — the instruction never sanctions writing
					// nothing. This used to be an unconditional `true`, which
					// made a fence-parse failure indistinguishable from success
					// and let the flow proceed to env detection over files that
					// were never written. Routed on `parse_failed` rather than
					// `files_written == 0` deliberately: with
					// protect_existing: true a re-run can legitimately write
					// zero files because they all already exist.
					{condition: "result.parse_failed == true", transition: "build_report_failure"},
					{condition: "true", transition: "check_declared_deps"},
				]
			}
		}

		// ── The dependency CLAIM, checked where it is made ──────────
		//
		// plan_setup emits file BODIES as fences, which is right — TOML inside
		// JSON means escaped newlines and a second parse, and the scaffolding
		// parse floor in guarded_write_file is what catches malformed config.
		// But the same step also decides DEPENDENCIES, and that is structured
		// data smuggled inside a file it happens to write: one run emitted
		// `requires = []` alongside "PyYAML is stdlib", a claim rendered as
		// file content that nothing could validate.
		//
		// Split by KIND, not wholesale: bodies stay fences, and the claim gets
		// checked against the code that has to live with it. Deterministic —
		// `yaml` is not in sys.stdlib_module_names, which is a fact, so this
		// costs no inference call.
		//
		// IT REPAIRS, it no longer merely reports (2026-08-14). The advisory
		// stance was reasoned from import-name -> distribution-name ambiguity,
		// which is real — and the wrong trade. Measured: an arm imported `yaml`
		// with no dependencies block, this check fired and said exactly that,
		// and NOTHING read it. `undeclared_dependencies` had no consumer, and
		// `collect_installs` below derives its command FROM the manifest, so it
		// installed nothing. The model diagnosed the true cause twice ("Declare
		// PyYAML as a project dependency in pyproject.toml"), was unheard, and
		// spent nine diagnose/fix cycles moving the import between files until
		// the 2h wall.
		//
		// The ambiguity survives as a FAILURE MODE CHOICE: a wrong distribution
		// name now fails at `uv pip install` two steps below, loudly, with the
		// name in the error. Silence failed quietly and forever.
		check_declared_deps: #StepDefinition & {
			action:      "check_declared_dependencies"
			description: "Declare imports the dependency manifest is missing"
			context: optional: ["project_manifest", "mission"]
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "detect_env"}]
			}
			publishes: []
		}

		// ── (removed) Phase 4: run setup commands ───────────────────
		//
		// A `run_setup_commands` step ran `execute_project_setup` here. It was
		// DEAD: that action JSON-parses `inference_response` looking for
		// `setup_actions`, while `plan_setup` above declares
		// `response_shape: "code"` and its instruction demands
		// `# === FILE: <path> ===` fences. The two contracts never met, so the
		// step logged "Could not parse setup plan from inference response" and
		// ran zero commands — and its resolver was `{condition: "true"}`, so
		// even that failure was discarded. It contributed the appearance of a
		// command-capable fix path while providing none, which is part of why a
		// stalled environment fix could look survivable
		// (dev/POOLSIDE_TRAP_ROOTCAUSE.md).
		//
		// Removed rather than repaired, for three reasons: installs are already
		// handled properly by collect_installs → run_installs; a command-capable
		// remedy now exists at the point of failure (escalate_env below, bounded
		// and re-verifying); and the only way this step could ever have fired
		// was a model emitting JSON where fences were demanded, which would then
		// run raw model-authored shell VERBATIM — it is the one call site that
		// skips the uv rewriting in _uvize_install_commands.
		//
		// `execute_project_setup` itself is unchanged and still correct: ops
		// (flows/ops/ops_task.cue) feeds it prompts/ops/plan_provision.yaml,
		// which does emit `{"setup_actions": [...]}`.

		// ── Phase 5: Detect validation tooling ──────────────────────

		detect_env: #StepDefinition & {
			action:      "flow"
			description: "Detect and persist validation tooling for this project"
			flow:        "set_env"
			input_map: {
				working_directory: {$ref: "input.working_directory"}
				mission_id:        {$ref: "input.mission_id"}
			}
			on_failed: {
				to:      "collect_installs"
				because: "the install commands known from before are used"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "collect_installs"},
				]
			}
		}

		// ── Phase 6: Install dependencies ─────────────────────────
		//
		// Collect install_command from each language section in env.json,
		// then run them sequentially. Ensures dependencies declared in
		// pyproject.toml, package.json, etc. are actually installed.

		collect_installs: #StepDefinition & {
			action:      "collect_env_field"
			description: "Collect install commands from all language sections in env config"
			params: {
				field:      "install_command"
				output_key: "install_commands"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.commands_found == true", transition: "run_installs"},
					{condition: "true", transition: "collect_test_installs"},
				]
			}
			publishes: ["install_commands"]
		}

		run_installs: #StepDefinition & {
			action:      "flow"
			description: "Run collected install commands sequentially"
			flow:        "run_commands"
			input_map: {
				commands:          {$ref: "context.install_commands"}
				working_directory: {$ref: "input.working_directory"}
				timeout:           120
				stop_on_error:     true
			}
			on_failed: {
				to:      "escalate_env"
				because: "installs that did not run are escalated like installs that failed"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.failed == true and result.failure.key == 'terminal'", transition: "escalate_env", cause: "no_terminal"},
					// all_passed lives in context (via publishes), not in
					// result (sub-flow returns nest under result._returns).
					{condition: "context.get('all_passed') == true", transition: "verify_env"},
					{condition: "true", transition: "escalate_env"},
				]
			}
			publishes: ["all_passed", "terminal_output"]
		}

		// ── Verify the install actually landed ──────────────────────
		//
		// "The install commands exited 0" is NOT "the dependencies are
		// installed". The empty-venv run reported success on every cycle while
		// nothing was installed, and that false success propagated into the
		// workspace ledger ("[provision] … — success") where the next diagnosis
		// read it as settled (dev/POOLSIDE_TRAP_ROOTCAUSE.md).
		//
		// Probes the interpreter the project will actually run under, so it also
		// catches an install that landed in a DIFFERENT interpreter — the
		// failure this whole subsystem exists to prevent. A project that
		// declares no dependencies verifies trivially.

		verify_env: #StepDefinition & {
			action:      "verify_project_env"
			description: "Confirm the declared dependencies are importable"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.env_verified == true", transition: "collect_test_installs"},
					// Declared-but-absent: the install claimed success and did
					// not deliver. Escalate rather than report success.
					{condition: "true", transition: "escalate_env"},
				]
			}
		}

		// ── Install failed → escalate (the only fix path that can RUN) ──
		//
		// This used to go straight to build_report_failure, which returns to the
		// functional sweep, which re-diagnoses. But diagnose_issue's whole action
		// space is "trace a symbol" and this flow's own planner emits config
		// FILES — so an environment defect (a package declared but not
		// installed) had no expressible remedy anywhere on the route. One run
		// re-derived the same CORRECT root cause 26 times and wrote a fix script
		// 22 times that nothing ever executed (dev/POOLSIDE_TRAP_ROOTCAUSE.md).
		//
		// `escalate` is a bounded read/run/write REACT loop that CAN run
		// commands, and its own prompt tells it to re-run the failing signal
		// before changing anything. It shipped with exactly one caller
		// (file_ops.self_correct); OPEN_TASKS §2 records wiring it to the
		// stalled fix-loop as the fix. Invoked as a SUB-FLOW, as every caller
		// does — escalate's terminals are `terminal: true` with a status, so
		// it returns to its invoker and cannot be tail-called.
		//
		// NOTE this is a different sub-case from TRAP_BRIEF §7's A′. There the
		// ground truth was present and IGNORED (static tracing mis-localised to
		// the wrong package), so more ground truth would not have helped. Here
		// localisation was correct every cycle and the remedy was inexpressible
		// — which is precisely what an action space fixes.

		escalate_env: #StepDefinition & {
			action:      "flow"
			description: "Dependency install failed — bounded read/run/write recovery"
			flow:        "escalate"
			context: {
				required: ["install_commands"]
				optional: ["terminal_output", "no_terminal"]
			}
			input_map: {
				failure_evidence:  {$ref: "context.terminal_output", fallback: [{$ref: "context.no_terminal.message"}, "The dependency install commands failed."]}
				expected_outcome:  "The project's declared dependencies are installed and importable by the interpreter that runs the program."
				invoking_flow:     "project_ops"
			}
			on_failed: {
				to:      "build_report_failure"
				because: "the setup is reported as failed"
			}
			resolver: {
				type: "rule"
				rules: [
					// Re-verify rather than take the escalation's word for it —
					// "resolved" is its own claim about its own work, which is
					// the exact class of claim that produced this trap.
					{condition: "result.status == 'resolved'", transition: "verify_env_after_escalation"},
					{condition: "true", transition: "build_report_failure"},
				]
			}
		}

		// Second verification pass. Separate step rather than a loop back to
		// verify_env: escalate_env must not be re-enterable from its own
		// verification, or a persistently-missing dependency would cycle
		// escalate → verify → escalate indefinitely. This terminates.
		verify_env_after_escalation: #StepDefinition & {
			action:      "verify_project_env"
			description: "Re-confirm dependencies after the escalation's repair"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.env_verified == true", transition: "collect_test_installs"},
					{condition: "true", transition: "build_report_failure"},
				]
			}
		}

		// ── Test dependencies — an LLM-set env category ───────────
		//
		// `test_install_command` is a category the tooling detector fills per
		// language when the project DECLARES test deps ([test]/[dev] extras,
		// requirements-dev, poetry dev group, npm dev deps, pytest plugins
		// imported by conftest). Capability-bound + language-agnostic: no
		// hardcoded `pip install -e .[test]` reflex — the detector reads the
		// project's own config. This is what makes the repo's test suite
		// actually runnable (the b5e fsspec wall: pytest-mock absent → every
		// re-test ERRORED at setup and the failing-test seed could never
		// fire). Best-effort: a failed test-deps install must not fail the
		// env phase — the deterministic pytest-error grading surfaces any
		// residue downstream.

		collect_test_installs: #StepDefinition & {
			action:      "collect_env_field"
			description: "Collect test-dependency install commands from env config"
			params: {
				field:      "test_install_command"
				output_key: "test_install_commands"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.commands_found == true", transition: "run_test_installs"},
					{condition: "true", transition: "build_report_success"},
				]
			}
			publishes: ["test_install_commands"]
		}

		run_test_installs: #StepDefinition & {
			action:      "flow"
			description: "Install the project's test dependencies (best-effort)"
			flow:        "run_commands"
			input_map: {
				commands:          {$ref: "context.test_install_commands"}
				working_directory: {$ref: "input.working_directory"}
				timeout:           120
				stop_on_error:     false
			}
			on_failed: {
				to:      "build_report_success"
				because: "the setup is reported as done without the test tools"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "build_report_success"}]
			}
		}

		// ── Build directive reports before tail-call ────────────────

		build_report_success: #StepDefinition & {
			action:      "build_directive_report"
			description: "Build mechanical report for successful project setup"
			context: optional: ["files_changed", "setup_skipped"]
			params: {
				flow_name: "project_ops"
				status:    "success"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "report_success"}]
			}
			publishes: ["directive_report"]
		}

		build_report_failure: #StepDefinition & {
			action:      "build_directive_report"
			description: "Build mechanical report for failed project setup"
			context: optional: ["files_changed", "edit_failure", "setup_skipped"]
			params: {
				flow_name: "project_ops"
				status:    "failed"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "failed"}]
			}
			publishes: ["directive_report"]
		}

		// ── Tail-call terminal steps ──────────────────────────────

		report_success: #StepDefinition & _templates.return_to_director & {
			description: "Project setup complete"
			context: {
				required: ["directive_report"]
				optional: ["files_changed"]
			}
			status: "success"
		}

		failed: #StepDefinition & _templates.return_to_director & {
			description: "Setup failed"
			context: required: ["directive_report"]
			status: "failed"
		}
	}

	entry: "gather_context"
}
