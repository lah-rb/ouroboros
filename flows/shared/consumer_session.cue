// consumer_session.cue — Interactive Session, Consumer Variant (Sub-flow)
//
// run_session with two deliberate removals, for the polish phase (rank 60).
//
// 1. NO SHELL. run_session offers shell_command / send_input / relaunch /
//    close; this offers send_input / relaunch / close. relaunch runs the
//    command that started the product again, after it has exited (the way a
//    consumer starts a program they quit). A consumer has no shell — and shell access
//    invites reading the source, which is exactly what the premise forbids.
//    Everything the consumer knows must come from the product and its own
//    shipped documentation.
//
// 2. THE PROGRAM IS ALREADY RUNNING. With no shell there is nothing to launch
//    with, so start_interactive_session takes a launch_command and runs it
//    BEFORE the first turn. The consumer's opening view is the product's own
//    first screen — "dropped into the startup point" — rather than a prompt
//    they have no way to use.
//
// The persona is the third difference and it lives in the action: `persona`
// selects personas/consumer instead of the default operator, whose text tells
// the model there is software "under test" that it must not modify. A consumer
// knows neither of those things; they were handed a product.
//
// Everything else is deliberately identical to run_session — the confirm_close
// gate (one question per close), stuck/orbit detection, and keeping the
// inference session alive after the PTY closes so the caller can question the
// consumer inside the same KV cache (which is how the report and the
// reflection see the run's own chain of thought, not a re-read transcript).

package ouroboros

consumer_session: #FlowDefinition & {
	flow:    "consumer_session"
	version: 1
	// run_session's shape and scaling: ~2 steps per turn, bounded by how much
	// product there is to use rather than by a task list.
	max_steps: 4000
	description: """
		Interactive session driven by a consumer persona over a
		pre-launched program. No shell: the model can only talk to the
		product. The inference session outlives the PTY so the caller
		can put the questionnaire to the same consumer.
		"""

	context_tier: "session_task"
	returns: {
		terminal_output:      {type: "string", from: "context.terminal_output",     optional: true}
		inference_session_id: {type: "string", from: "context.inference_session_id", optional: true}
		launch_command:       {type: "string", from: "context.launch_command",       optional: true}
		terminal_failure: {type: "string", from: "context.terminal_failure", optional: true}
	}

	input: {
		required: ["execution_persona", "working_directory", "launch_command"]
		optional: ["environment_vars", "expected_prompt"]
	}

	// Warmer than run_session's t*0.8. A consumer is not executing a
	// checklist — a little more variance is the difference between someone
	// poking at the thing and someone reciting the help text back.
	defaults: config: temperature: "t*1.0"

	steps: {

		start_session: #StepDefinition & {
			action:      "start_interactive_session"
			description: "Start PTY, pre-launch the product, seed the consumer voice"
			params: {
				working_directory: {$ref: "input.working_directory"}
				environment_vars:  {$ref: "input.environment_vars", default: ""}
				session_goal:      {$ref: "input.execution_persona"}
				expected_prompt:   {$ref: "input.expected_prompt", default: ""}
				// The two params that make this a consumer rather than an operator.
				persona:        "personas/consumer"
				launch_command: {$ref: "input.launch_command"}
			}
			on_failed: {
				to:      "close_failure"
				because: "without a terminal nothing is played, and the ending gives the cause"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.session_started == true", transition: "plan_interaction"},
					{condition: "true", transition: "close_failure"},
				]
			}
			publishes: ["mcp_connection_id", "mcp_session_id", "inference_session_id", "session_history", "terminal_failure"]
			may_publish: {
				launch_command: "the session was not asked to start a program"
			}
		}

		plan_interaction: #StepDefinition & {
			action:      "inference"
			description: "Consumer decides what to do next — type something, or stop"
			context: {
				required: ["mcp_session_id", "session_history"]
				optional: ["inference_session_id"]
			}
			turn: #Turn & {
				response_shape: "menu_compound"
				sections: [
					// No `role`: the consumer persona is hoisted into the session
					// charter at start (sent once) rather than re-prefilled per turn.
					{type: "evidence", template:    "run_in_terminal/session_state", required: true},
					{type: "instruction", template: "polish_gate/consumer_interaction_rules", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					options: {
						send_input: #MenuOption & {
							key:         "send_input"
							description: "Type something to the program and see what it does. Include \\n at the end."
							arg: {name:  "text", description: "What you want to type"}
						}
						relaunch: #MenuOption & {
							key:         "relaunch"
							description: "After the program has closed: start it again, the same way it was started for you (no argument needed). Not available while it is still running."
						}
						close: #MenuOption & {
							key:         "close"
							description: "Stop using it — when you have formed a real impression of what it is like to use, or when it has stopped being usable. A close is confirmed once: the next turn asks whether you want to end the session, and close again ends it."
							// Optional: the full report follows the close in this
							// same memoryful session, so a bare close is accepted.
							arg: {name:  "reason", description: "Why you are stopping", optional: true}
						}
					}
					publish_selection: "planned_action"
				}
				transitions: {
					options: {
						send_input: "execute_interaction"
						relaunch:   "execute_interaction"
						close:      "confirm_close"
					}
					default:   "execute_interaction"
					no_answer: "close_session"
				}
				// LOW: a two-option menu pick. The deliberation that matters
				// happens in the report and the reflection, not in choosing
				// which key to press — dev/REASONING_DEPTH_POLICY_2026-08-16.md §(a).
				// EFFORT 0 (2026-12-04, dev/effort_line): this low meant "do not
				// think" (a two-option menu pick) — the gate families already served it as thinking
				// OFF; 0 asks that of every family that can switch it off.
				config: effort:      0
				config: temperature: "t*1.0"
				// REPLY LIMIT (operator, 2026-12-14: a menu has a limit unless a
				// long reply is expected, well above the longest one seen): a key
				// and what a user types, at effort 0, 4.6x the longest reply of
				// such menus (1,771 tokens, rewrite offer_context_menu, 362
				// replies). None recorded for this turn.
				config: max_tokens: 8192
				retries: 3
			}
			pre_compute: [
				// Order is load-bearing — format_session_history's output_key
				// collides with its own input key, so it must run second.
				{
					formatter:  "format_last_turn"
					output_key: "last_turn"
					params: source: {$ref: "context.session_history"}
				},
				{
					formatter:  "format_session_history"
					output_key: "session_history"
					params: source: {$ref: "context.session_history"}
				},
			]
			// The terminal view is bounded to a share of the window by its
			// formatters; this sizes both blocks against the prompt actually
			// rendered (agent/context_fit.py) — the most recent part when the
			// whole would not fit what is free.
			fit: {last_turn: "tail", session_history: "tail"}
			publishes: ["inference_response"]
		}

		execute_interaction: #StepDefinition & {
			action:      "send_interaction"
			description: "Send the consumer's input to the running program"
			context: {
				// inference_truncated: send_interaction reads it for a write_file
				// (run_session's menu); this menu offers none.
				required: ["mcp_connection_id", "mcp_session_id", "session_history", "inference_response", "planned_action", "launch_command", "inference_truncated"]
				optional: [
					"planned_action_arg",
					// Cleared by any input: the consumer chose to keep going.
					"close_question_pending",
				]
			}
			on_failed: {
				to:      "close_failure"
				because: "the terminal took no input any more, so the session closes"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.session_done == true", transition: "confirm_close"},
					// SAFEGUARD: a model repeating itself repeats itself at a
					// menu too. Closes directly rather than asking.
					{condition: "result.stuck_detected == true", transition: "close_session"},
					// The program exited — for a consumer that usually means
					// they quit it, which is a legitimate way to finish. The
					// gate asks once whether they are really done.
					{condition: "result.process_exited == true", transition: "confirm_close"},
					{condition: "result.command_sent == true", transition: "plan_interaction"},
					// A relaunch while the program runs is refused: the reason
					// is the turn's output, and the session goes on.
					{condition: "result.refused == true", transition: "plan_interaction"},
					{condition: "true", transition: "close_failure"},
				]
			}
			publishes: [
				"mcp_session_id", "session_history",
			]
			may_publish: {
				launch_command: "this turn did not start the program"
				close_question_pending: "no question about closing was open"
			}
		}

		// run_session's gate: one question per stop or exit, a close that
		// answers it ends the session, at most _MAX_CLOSE_QUESTIONS a session.
		confirm_close: #StepDefinition & {
			action:      "confirm_close_gate"
			description: "Ask once whether they are done; a close that answers it, or any close past the backstop, ends it"
			context: {
				required: ["mcp_session_id", "session_history", "launch_command", "planned_action"]
				optional: [
					"close_questions", "close_question_pending",
					"inference_session_id",
					"planned_action_arg",
				]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.question_asked == true", transition: "plan_interaction"},
					{condition: "true", transition: "close_session"},
				]
			}
			may_publish: {
				close_questions: "no question was asked this time"
				close_question_pending: "no more questions are asked: the session closes"
			}
		}

		// The PTY closes; the INFERENCE session does not. The questionnaire and
		// the reflection are put to this same consumer, in this same KV, which
		// is what lets them draw on the run's own reasoning rather than a
		// transcript read back cold.
		close_session: #StepDefinition & {
			action:      "close_interactive_session"
			description: "Close PTY — the consumer stays available for questions"
			context: {
				required: ["mcp_session_id", "session_history", "mcp_connection_id"]
				optional: ["inference_session_id"]
			}
			params: keep_inference_session: true
			terminal: true
			status:   "success"
			publishes: ["terminal_output"]
			may_publish: {
				inference_session_id: "the session ends here: no verdict is asked in it"
			}
		}

		close_failure: #StepDefinition & {
			action:      "close_interactive_session"
			description: "Close session — failed (inference session preserved)"
			context: {
				required: ["mcp_connection_id", "mcp_session_id", "session_history"]
				optional: ["inference_session_id"]
			}
			params: keep_inference_session: true
			terminal: true
			status:   "failed"
			publishes: ["terminal_output"]
			may_publish: {
				inference_session_id: "the session ends here: no verdict is asked in it"
			}
		}
	}

	entry: "start_session"
}
