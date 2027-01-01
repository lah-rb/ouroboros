// survey.cue — Functional Survey (one play session, many goals)
//
// Before the functional sweep tests its goals one per cycle through
// interact, the survey plays ONE session through the whole program and
// confirms every goal it shows working. Dispatched once per mission by
// action_functional_sweep_next (mission_actions._sweep_survey) when
// config.functional_survey is on, the startup goal is complete and at least
// two goals wait for their first play test.
//
// The operator's ruling: "front loading a flow that play tests for evidence
// of multiple goals confirmed working ... If the artifact produced isn't
// functional enough to test then the step gives up and hands the badly
// broken artifact to the one by one sweep. If it works well it is an
// opportunity to clear many goals at once and focus on the broken stuff."
// Measured on the live run behind it: the play itself (172 short session
// turns) took 47 minutes, the per-goal deliberation around it (charter,
// evaluation, check derivation: 69 turns) took 264.
//
//   snapshot → project context → world drill-down → charter (the whole
//   route) → run_session → evaluation (in the session when it fits) →
//   evidence check (code) → close → regression checks (one derivation for
//   every confirmed goal) → booking → flush → mission_control
//
// The evaluator's `confirmed` verdict stands only where its quote is what
// the named session turn printed (check_survey_evidence). Confirmed goals
// get a success report and complete; every other goal gets NOTHING booked,
// because any report on a goal turns the sweep from a fresh play test to a
// diagnosis, and the one-by-one sweep is to test them.
//
// GIVE-UP (the operator's rule): no charter, a session that never ran a
// turn, a lost evaluation, or nothing confirmed. Each books nothing, closes
// the tester's session and returns to mission_control; the one-by-one sweep
// then runs exactly as it does without a survey. Every exit after the
// session passes a close, as interact's do (tests/test_functional_survey.py
// pins it the way tests/test_interact_session_release.py pins interact).
//
// last_goal_id goes back EMPTY (no goal_id input): the flow books its own
// per-goal results, as the structural batches do.

package ouroboros

survey: #FlowDefinition & {
	flow:    "survey"
	role:    "play_test"
	version: 1
	description: """
		One play session over the whole program that confirms many functional
		goals at once, each by a quote of what the program printed at a named
		turn. Confirmed goals complete with a report; the rest are left to the
		one-by-one functional sweep. Gives up, booking nothing, when the
		program cannot be played or nothing is confirmed.
		"""

	context_tier: "flow_directive"
	returns: {
		goals_confirmed:     {type: "list", from: "context.survey_verified", optional: true}
		goals_not_confirmed: {type: "list", from: "context.survey_findings", optional: true}
	}

	projections: {
		interaction_context: _projections.interaction_context
	}

	input: {
		// survey_goals: [{id, description}] — the goals the session exercises.
		required: ["mission_id", "flow_directive", "survey_goals", "working_directory"]
		optional: [
			"interaction_context",
			"interactive_prompt",
		]
	}

	defaults: config: temperature: "t*0.6"

	steps: {

		// Pre-session snapshot, as interact takes it: the flush at the tail
		// diffs against it to observe what the session created.
		snapshot_workspace: #StepDefinition & _templates.snapshot_workspace & {
			_next:       "gather_context"
			description: "Record the workspace file listing before the session runs"
		}

		gather_context: #StepDefinition & _templates.gather_project_context & {
			on_failed: {
				to:      "size_world"
				because: "the survey goes on without a view of the project"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "size_world"}]
			}
		}

		// The world's data files reach the charter author whole when they
		// fit, else as an index to pull from (interact's size_world).
		size_world: #StepDefinition & {
			action:      "size_world_view"
			description: "Show the world's data files whole when they fit, else as an index to pull from"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.world_indexed == true", transition: "offer_world_menu"},
					{condition: "true", transition: "plan_survey"},
				]
			}
			publishes: [
				"interaction_context_view",
				"world_base_tokens",
				"world_pulls",
				"world_pulls_block",
				"world_feedback",
			]
		}

		// interact's drill-down, unchanged: proceed ends the loop, and both
		// default and no_answer proceed.
		offer_world_menu: #StepDefinition & {
			action:      "inference"
			description: "Pull the world entries the route needs before writing the charter"
			context: required: ["interaction_context_view", "world_pulls_block", "world_feedback", "world_pulls"]
			turn: #Turn & {
				response_shape: "menu_compound"
				sections: [
					{type: "role", template:    "personas/charter_author", required: true},
					{type: "problem", template: "interact/test_objective_bounded", required: true},
					{type: "evidence",
						ref:   {$ref: "context.world_brief"},
						title: "The project and its world (large files as an index of entries)",
						required: true},
					{type: "evidence",
						ref:   {$ref: "context.world_pulls_block"},
						title: "Entries you pulled",
						absent_means: "nothing has been pulled yet"},
					{type: "evidence",
						ref:   {$ref: "context.world_feedback"},
						title: "Previous request",
						absent_means: "no pull was refused: this is the first turn, or the last pull was served"},
					{type: "instruction", template: "interact/world_drilldown_instruction", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					options: {
						pull_entry: #MenuOption & {
							key:         "pull_entry"
							description: "Read one world entry whole before writing the charter"
							arg: {
								name:        "entry_ref"
								description: "file:/pointer — e.g. data.json:/entries/3"
							}
						}
						proceed: #MenuOption & {
							key:         "proceed"
							description: "I have what the route needs — write the charter now"
						}
					}
					publish_selection: "world_request"
				}
				transitions: {
					options: {
						pull_entry: "fetch_world_entry"
						proceed:    "plan_survey"
					}
					default:   "plan_survey"
					no_answer: "plan_survey"
				}
				// interact's settings for this menu: a context-selection
				// pick (effort 0) whose payload is one pointer, and its reply
				// limit (4.6x the longest reply of such menus on record).
				config: effort:      0
				config: temperature: "t*0.3"
				config: max_tokens:  8192
				retries: 2
			}
			pre_compute: [
				{formatter: "render_interaction_context", output_key: "world_brief"
					params: source:                                   {$ref: "context.interaction_context_view"}},
			]
		}

		fetch_world_entry: #StepDefinition & {
			action:      "fetch_world_entry"
			description: "Read one world entry by pointer from the whole data file"
			context: required: ["world_request_arg", "world_pulls", "world_base_tokens"]
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "offer_world_menu"}]
			}
			publishes: ["world_feedback"]
			may_publish: {
				world_pulls: "the entry asked for is not in the index"
				world_pulls_block: "the entry asked for is not in the index"
			}
		}

		// The charter: ONE session's route through the whole program, every
		// listed goal a stop on it, planned to reach the program's end.
		plan_survey: #StepDefinition & {
			action:      "inference"
			description: "Write the charter for one session that plays the whole program"
			context: {
				required: ["interaction_context_view", "world_pulls_block"]
				optional: ["project_manifest", "repo_map_formatted"]
			}
			turn: #Turn & {
				response_shape: "prose"
				sections: [
					{type: "role", template:          "personas/charter_author", required: true},
					{type: "problem", template:       "interact/test_objective_bounded", required: true},
					{type: "context_files", template: "interact/project_and_code_structure", required: true
						may_lack: "context.repo_map_formatted": "the workspace is empty"},
					{type: "target_entity",
						ref:   {$ref: "context.survey_goal_list"},
						title: "Goals to exercise",
						required: true},
					{type: "dependencies", ref:       {$ref: "context.interaction_brief"}, required: true},
					{type: "evidence",
						ref:   {$ref: "context.world_pulls_block"},
						title: "World entries you pulled",
						absent_means: "the author pulled no entry: the brief shows the data files, whole or as an index"},
					{type: "instruction", template:   "survey/charter", required: true},
					{type: "envelope",
						absent_means: "a prose answer has no format to state, so the renderer adds no envelope"},
				]
				response: {}
				transitions: {
					default: "run_session"
					// No session is open yet; the close is a no-op and keeps
					// one give-up path for every exit.
					no_answer: "end_session_gave_up"
				}
				// The whole-program route over every surveyed goal: deeper
				// planning than interact's one-capability charter (50).
				config: effort:      75
				config: temperature: "t*0.4"
				retries: 3
			}
			pre_compute: [
				{formatter: "render_interaction_context", output_key: "interaction_brief"
					params: source:                                   {$ref: "context.interaction_context_view"}},
				{formatter: "format_project_file_list", output_key: "project_file_list"
					params: source:                                {$ref: "context.project_manifest"}},
				{formatter: "format_survey_goals", output_key: "survey_goal_list"
					params: source:                          {$ref: "input.survey_goals"}},
			]
			publishes: ["execution_persona"]
		}

		// The play session, unchanged. It leaves the tester's inference
		// session open for the evaluation; session_history is its structured
		// per-turn record, which the evidence check reads (a parent
		// publishes it from the child's accumulator, runtime._execute_sub_flow).
		// A session that ran no turn — it never started, or the sub-flow
		// failed — has nothing to judge: give up.
		run_session: #StepDefinition & {
			action:      "flow"
			description: "Play the charter's route through the whole program"
			flow:        "run_session"
			input_map: {
				execution_persona: {$ref: "context.execution_persona"}
				working_directory: {$ref: "input.working_directory"}
				expected_prompt:   {$ref: "input.interactive_prompt", default: ""}
			}
			on_failed: {
				to:      "end_session_gave_up"
				because: "nothing was played, so no goal is confirmed and each is tested by itself"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "len(context.get('session_history') or []) > 0", transition: "choose_eval_mode"},
					{condition: "true", transition: "end_session_gave_up"},
				]
			}
			publishes: ["terminal_output", "inference_session_id", "session_history"]
		}

		// interact's chooser, sized on this flow's own evaluation prompt:
		// in the tester's session when the verdict fits there, else
		// stateless over the fitted transcript.
		choose_eval_mode: #StepDefinition & {
			action:      "probe_eval_context"
			description: "Evaluate in the tester's session when the verdict fits there, else stateless"
			context: optional: ["inference_session_id"]
			params: {
				objective_key: "flow_directive"
				templates: ["personas/interact_evaluator", "survey/evaluate_rules"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.in_session_fits == true", transition: "evaluate_in_session"},
					{condition: "true", transition: "release_session_for_eval"},
				]
			}
		}

		// Ending the session clears the ambient id, so the evaluation below
		// runs stateless, and frees the seat it held.
		release_session_for_eval: #StepDefinition & _templates.close_session & {
			_next:       "evaluate_outcome"
			description: "Release the tester's session so the evaluation runs stateless"
			context: optional: ["inference_session_id"]
		}

		// In the tester's session: the model already holds every turn, so
		// the transcript is not shown again (as the quality gate's in-session
		// assessment; the chooser sized this prompt without it).
		evaluate_in_session: #StepDefinition & {
			action:      "inference"
			description: "Judge every surveyed goal in the tester's session"
			context: optional: ["inference_session_id"]
			turn: #Turn & {
				response_shape: "json_document"
				sections: [
					{type: "role", template:    "personas/interact_evaluator", required: true},
					{type: "problem", template: "interact/test_objective_bounded", required: true},
					{type: "target_entity",
						ref:   {$ref: "context.survey_goal_list"},
						title: "Goals to judge",
						required: true},
					{type: "instruction", template: "survey/evaluate_rules", required: true},
					{type: "envelope", required: true},
				]
				response: schema_id: "survey_evaluation"
				transitions: {
					default: "check_evidence"
					// Through the close, never past it (interact's FIX_LIST
					// tier_20260924 §11.2): a lost verdict must free the seat.
					no_answer: "end_session_gave_up"
				}
				// The verdict that completes goals: interact's evaluator
				// setting.
				config: effort:      75
				config: temperature: "t*0.4"
				retries: 3
			}
			pre_compute: [
				{formatter: "format_survey_goals", output_key: "survey_goal_list"
					params: source:                          {$ref: "input.survey_goals"}},
			]
			publishes: ["inference_response"]
		}

		// Stateless, over the transcript fitted to the serving window: the
		// most recent stretch that fits is kept, with a marker.
		evaluate_outcome: #StepDefinition & {
			action:      "inference"
			description: "Judge every surveyed goal from the session's transcript"
			context: optional: ["terminal_output"]
			turn: #Turn & {
				response_shape: "json_document"
				sections: [
					{type: "role", template:    "personas/interact_evaluator", required: true},
					{type: "evidence", ref:     {$ref: "context.eval_session_tail"}, fit: "tail", required: true},
					{type: "problem", template: "interact/test_objective_bounded", required: true},
					{type: "target_entity",
						ref:   {$ref: "context.survey_goal_list"},
						title: "Goals to judge",
						required: true},
					{type: "instruction", template: "survey/evaluate_rules", required: true},
					{type: "envelope", required: true},
				]
				response: schema_id: "survey_evaluation"
				transitions: {
					default:   "check_evidence"
					no_answer: "end_session_gave_up"
				}
				config: effort:      75
				config: temperature: "t*0.4"
				retries: 3
			}
			pre_compute: [
				{formatter: "format_survey_goals", output_key: "survey_goal_list"
					params: source:                          {$ref: "input.survey_goals"}},
				{formatter: "format_session_tail", output_key: "eval_session_tail"
					params: {source: {$ref: "context.terminal_output"}}},
			]
			publishes: ["inference_response"]
		}

		// The typed proof: a confirmation stands only when its turn is a
		// turn of the session that sent input to the program and every quoted
		// line is a line that turn printed. Nothing confirmed: give up.
		check_evidence: #StepDefinition & {
			action:      "check_survey_evidence"
			description: "Keep a confirmation only where its quote is what the named turn printed"
			context: required: ["inference_response", "session_history"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.verified_count > 0", transition: "end_session_confirmed"},
					{condition: "true", transition: "end_session_gave_up"},
				]
			}
			publishes: ["survey_verified", "survey_findings", "survey_headline", "survey_summary"]
		}

		end_session_confirmed: #StepDefinition & _templates.close_session & {
			_next:       "derive_checks"
			description: "Release the tester's session after the evaluation"
			context: optional: ["inference_session_id"]
		}

		// ONE derivation for every confirmed goal, stateless, grounded in
		// the transcript and in each goal's confirming lines (interact
		// derives one goal's checks per pass, after that goal's own pass).
		derive_checks: #StepDefinition & {
			// Evidence sized to the serving window at render (agent/context_fit.py).
			fit: {session_tail: "tail"}
			action:      "inference"
			description: "Derive the regression checks for every confirmed goal in one reply"
			context: {
				required: ["survey_verified"]
				optional: ["terminal_output"]
			}
			prompt_template: {
				template: "survey/derive_goal_acceptance"
				output:   "parsed"
				context_keys: ["session_tail", "confirmed_goal_list"]
			}
			pre_compute: [
				{formatter: "format_session_tail", output_key: "session_tail"
					params: {source: {$ref: "context.terminal_output"}}},
				{formatter: "format_survey_goals", output_key: "confirmed_goal_list"
					params: {source: {$ref: "context.survey_verified"}}},
			]
			// interact's derive_acceptance: checks are consulted on every later
			// verification, so a wrong one can veto a correct pass.
			config: effort:      75
			config: temperature: "t*0.1"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "store_checks"},
					{condition: "true", transition: "book_results"},
				]
			}
			publishes: ["inference_response"]
		}

		// Each candidate runs on the cold floor (agent/actions/cold_floor.py,
		// operator 2026-12-19): the session's runtime files set aside, so a
		// check meets the program as the session's first turn did. The
		// pre-session snapshot names the files this session wrote —
		// LOAD-BEARING on both store steps: undeclared, the step reads none.
		store_checks: #StepDefinition & {
			action:      "store_survey_acceptance"
			description: "Run each derived check now, keep the passing ones on their goal"
			context: {
				required: ["inference_response", "survey_verified", "workspace_snapshot"]
			}
			params: goals: {$ref: "context.survey_verified"}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.unarmed > 0", transition: "repair_checks"},
					{condition: "true", transition: "book_results"},
				]
			}
			publishes: ["survey_unarmed", "survey_failed_checks"]
		}

		// ONE more derivation, for the goals whose every check was dropped:
		// the same prompt, those goals only, and what each dropped check
		// printed. interact gets this second derivation after the goal's
		// next pass; a surveyed goal is completed below and has none. No
		// step leads back here.
		repair_checks: #StepDefinition & {
			fit: {session_tail: "tail"}
			action:      "inference"
			description: "Derive again for the goals left with no check, shown why each check failed"
			context: {
				required: ["survey_unarmed", "survey_failed_checks"]
				optional: ["terminal_output"]
			}
			prompt_template: {
				template: "survey/derive_goal_acceptance"
				output:   "parsed"
				context_keys: ["session_tail", "confirmed_goal_list", "failed_check_list"]
			}
			pre_compute: [
				{formatter: "format_session_tail", output_key: "session_tail"
					params: {source: {$ref: "context.terminal_output"}}},
				{formatter: "format_survey_goals", output_key: "confirmed_goal_list"
					params: {source: {$ref: "context.survey_unarmed"}}},
				{formatter: "format_failed_checks", output_key: "failed_check_list"
					params: {source: {$ref: "context.survey_failed_checks"}}},
			]
			config: effort:      75
			config: temperature: "t*0.1"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "store_repaired_checks"},
					{condition: "true", transition: "book_results"},
				]
			}
			publishes: ["inference_response"]
		}

		store_repaired_checks: #StepDefinition & {
			action:      "store_survey_acceptance"
			description: "Run each repaired check now, keep the passing ones on their goal"
			context: {
				required: ["inference_response", "survey_unarmed", "workspace_snapshot"]
			}
			params: goals: {$ref: "context.survey_unarmed"}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "book_results"}]
			}
		}

		book_results: #StepDefinition & {
			action:      "book_survey_results"
			description: "Complete the confirmed goals with a report; note what the survey found about the rest"
			context: {
				required: ["survey_verified", "survey_findings", "survey_headline", "survey_summary"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "flush_transient_booked"}]
			}
		}

		// Test isolation, as interact: record what the session wrote.
		flush_transient_booked: #StepDefinition & _templates.flush_transient & {
			_next:       "report_booked"
			description: "Record the files the session created (test isolation)"
		}

		report_booked: #StepDefinition & _templates.return_to_director & {
			_goal_id:    ""
			description: "Survey booked — the one-by-one sweep takes the rest"
			tail_call: input_map: last_status: "success"
		}

		// ── Give up: book nothing, close, return ──────────────────────
		end_session_gave_up: #StepDefinition & _templates.close_session & {
			_next:       "flush_transient_gave_up"
			description: "Release the tester's session (a no-op when none is open)"
			context: optional: ["inference_session_id"]
		}

		flush_transient_gave_up: #StepDefinition & _templates.flush_transient & {
			_next:       "gave_up"
			description: "Record the files the session created (test isolation)"
		}

		gave_up: #StepDefinition & _templates.return_to_director & {
			_goal_id:    ""
			description: "Survey gave up — the one-by-one sweep tests every goal"
			tail_call: input_map: last_status: "failed"
		}
	}

	entry: "snapshot_workspace"
}
