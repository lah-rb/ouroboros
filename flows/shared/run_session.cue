// run_session.cue — Interactive Terminal Session (Sub-flow)
//
// MCP-based interactive terminal session. The caller provides an
// execution_persona — a crafted prompt that tells the model WHO it is
// and WHAT it's trying to accomplish.
//
// The model acts as a user: tries things, observes responses, makes
// choices, follows up on unexpected behavior. Supports both shell
// commands and interactive programs (games, REPLs, CLI tools).
//
// Each turn: plan interaction (inference) → execute via MCP terminal →
// evaluate (LLM menu) → loop or close. Writing a file is a pick that names
// it (write_file) followed by a code turn that gives its text (compose_file);
// execute_interaction writes it through effects.write_file, which the
// container sessions (tb, swe: adapters/tb/container_effects.py) route into
// the task container (operator, 2026-12-14: "split the menu and the file").
//
// Uses PTY-based terminal via MCP server — interactive programs that
// read from stdin (input(), readline) work naturally without piping.
//
// Used by:
//   - interact: test product features as a beta tester
//   - quality_gate: UX verification after deterministic checks pass
//
// For deterministic command execution, see run_commands.cue instead.

package ouroboros

run_session: #FlowDefinition & {
	flow:    "run_session"
	version: 3
	// Its step count scales with how much PRODUCT there is to explore (~2
	// steps per turn), so the default ceiling capped exploration at ~95
	// turns; the real guards are the stuck detector, process_exited, the
	// model closing the session and the mission wall clock. This ceiling is a
	// runaway backstop only.
	max_steps: 4000
	description: """
		Interactive terminal session driven by an execution persona.
		The model acts as a user — tries things, observes, adapts.
		Multi-turn with memoryful inference session. Uses PTY via MCP
		for true interactive program support.

		The inference session is kept alive after the PTY closes so
		the calling flow can run evaluation in the same KV cache context.
		The caller is responsible for ending the inference session.
		"""

	context_tier: "session_task"
	returns: {
		terminal_output:      {type: "string", from: "context.terminal_output",      optional: true}
		// Why the terminal did not start: nothing was played, nothing to judge.
		terminal_failure: {type: "string", from: "context.terminal_failure", optional: true}
		inference_session_id: {type: "string", from: "context.inference_session_id",  optional: true}
		// The session's actual interactive launch command (captured by
		// send_interaction; the close question names it as the command that
		// starts the program again). Callers that re-run the
		// program deterministically — the quality gate's finding probes —
		// need this, NOT architecture.run_command, which may be the
		// self-terminating startup-check variant (`printf "quit\n" | ...`).
		launch_command: {type: "string", from: "context.launch_command", optional: true}
	}

	input: {
		required: ["execution_persona", "working_directory"]
		optional: ["environment_vars", "expected_prompt"]
	}

	defaults: config: temperature: "t*0.8"

	steps: {

		start_session: #StepDefinition & {
			action:      "start_interactive_session"
			description: "Start PTY session via MCP terminal server and memoryful inference"
			params: {
				working_directory: {$ref: "input.working_directory"}
				environment_vars:  {$ref: "input.environment_vars", default: ""}
				session_goal:      {$ref: "input.execution_persona"}
				expected_prompt:   {$ref: "input.expected_prompt", default: ""}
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
		}

		plan_interaction: #StepDefinition & {
			action:      "inference"
			description: "Model decides what to do next — shell command, write a file, send input, relaunch, or close"
			context: {
				required: ["mcp_session_id", "session_history"]
				optional: ["inference_session_id"]
			}
			turn: #Turn & {
				response_shape: "menu_compound"
				sections: [
					// No `role` section: the operator persona is hoisted into the
					// session charter (interactive_actions.OPERATOR_PERSONA, sent once
					// at session start) instead of re-prefilled here every turn.
					{type: "evidence", template:    "run_in_terminal/session_state", required: true},
					{type: "instruction", template: "run_in_terminal/plan_interaction_rules", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					// Per-option distinct arg names — first use of this
					// schema feature. Each option declares its own arg
					// independently.
					options: {
						shell_command: #MenuOption & {
							key:         "shell_command"
							description: "Run a bash command. Use when at a shell prompt ($ or #) — launch programs, check files, or run one-off commands."
							arg: {name:  "command", description: "The full bash command to execute"}
						}
						// The pick names the file; compose_file asks for its text.
						write_file: #MenuOption & {
							key:         "write_file"
							description: "Create or replace a file (a script, a config, an output your brief asks for). Name the file here; your next reply gives its complete content, which is written exactly as given. Use this, not a shell heredoc, to write a file."
							arg: {name:  "path", description: "The file to write: relative to the directory the session started in, or absolute"}
						}
						send_input: #MenuOption & {
							key:         "send_input"
							description: "Send input to a running interactive program. Use when the program is waiting at a prompt like '> ' or '? '. Include \\n at the end; \\n alone presses Enter on an empty line."
							arg: {name:  "text", description: "The text to send to the running program"}
						}
						// No argument: the framework runs the session's saved
						// launch command (the first shell_command) again.
						relaunch: #MenuOption & {
							key:         "relaunch"
							description: "After the program has EXITED: start it again with the command that launched it in this session (no argument needed). Refused while the program is still running."
						}
						close: #MenuOption & {
							key:         "close"
							description: "End the session — ONLY when the goal is genuinely achieved (the required output exists) or you have exhausted several DISTINCT approaches AFTER reframing the problem. A single dead end is a cue to reframe, not to close. A close is confirmed once: the next turn asks whether you want to end the session, and close again ends it."
							// Optional: the full report follows the close in this
							// same memoryful session, so a bare close is accepted.
							arg: {name:  "reason", description: "Brief explanation of why closing", optional: true}
						}
					}
					publish_selection: "planned_action"
				}
				transitions: {
					options: {
						shell_command: "execute_interaction"
						write_file:    "compose_file"
						send_input:    "execute_interaction"
						relaunch:      "execute_interaction"
						// NOT close_session: the gate asks once whether the
						// model wants to end the session (the question rides
						// into the NEXT plan turn, no second menu) and a close
						// on that turn ends it.
						close: "confirm_close"
					}
					// Safety — assume shell_command-like intent if
					// unresolvable; close cleanly on retry exhaustion.
					// no_answer stays DIRECT: it fires after the model has
					// failed to produce a parseable answer 3x, so asking it one
					// more question spends a turn to fail the same way.
					default:   "execute_interaction"
					no_answer: "close_session"
				}
				// LOW: a menu pick — measured on the 10h muse arm at 874 calls, 80%
				// of its 104K generated tokens spent thinking about which of three
				// options to press. Mechanical turns pay for CoT they don't use;
				// policy reversed 2026-08-16 (explicit low on mechanical steps).
				// EFFORT 0 (2026-12-04, dev/effort_line): this low meant "do not
				// think" (a menu pick) — the gate families already served it as thinking
				// OFF; 0 asks that of every family that can switch it off.
				// EFFORT 10 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md,
				// operator-approved): the menu is trivial but the arg is the work —
				// in ops this turn writes the commands that solve the task. 10 is a
				// glance where a family has a shallow setting (gpt-oss, qwen38, hy3,
				// deepseek41, step-3.7) and still OFF on binary families, so the hot
				// loop stays cheap. The 07-25 blind boss panel scored medium 31.7
				// against router-low 24.7 on this step (confounded).
				config: effort:      10
				config: temperature: "t*0.6"
				// REPLY LIMIT (operator, 2026-12-14: a menu has a limit, well
				// above the longest reply seen): a key and a command, typed
				// text or a path at effort 10, the short-pick class, 4.6x its
				// longest reply on record (1,771 tokens, rewrite
				// offer_context_menu, 362 replies). This turn's own longest is
				// 789 (250 replies, code_core only, none cut). A file's text is
				// compose_file's, not this reply's.
				config: max_tokens: 8192
				retries: 3
			}
			pre_compute: [
				// format_last_turn MUST run before format_session_history: the
				// latter's output_key collides with its own input key
				// ("session_history"), clobbering the entry list with a rendered
				// string mid-chain (loader.run_pre_compute propagates each output
				// into context immediately). If it ran first, format_last_turn
				// would read a string — last char ≠ dict → empty block, the
				// long-dead ---LAST TURN--- channel. Order = correctness here.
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

		// The text of the file the write_file pick named: a code turn IN the
		// session (the runtime routes on the ambient inference_session_id),
		// so the model writes it with the whole session in its context, as
		// when the file rode in a shell_command's heredoc.
		compose_file: #StepDefinition & {
			action:      "inference"
			description: "Write the complete content of the file the write_file pick named"
			context: {
				// The picked path (write_file's required argument).
				required: ["planned_action_arg"]
				optional: ["inference_session_id"]
			}
			turn: #Turn & {
				response_shape: "code"
				sections: [
					{type: "instruction", template: "run_in_terminal/write_file_instruction", required: true},
					{type: "envelope", required: true},
				]
				// The fence's default; the envelope takes the picked file's
				// own format from target_file_path (pre_compute below).
				response: language: "sh"
				transitions: {
					// execute_interaction writes the block for the picked file,
					// or records a refusal (no block, a block for another file,
					// a text cut at the server's window) and the session goes
					// on, as for any choice it does not carry out.
					default:   "execute_interaction"
					no_answer: "execute_interaction"
				}
				// The settings this text was written under in plan_interaction
				// (effort 10, t*0.6, retries 3). No max_tokens: the text is
				// parsed whole (AGENT.md, "Never truncate or cap LLM output").
				config: effort:      10
				config: temperature: "t*0.6"
				retries: 3
				// An empty attempt is taken back before the retry, as the
				// session code turns of build_structure_session do.
				rewind_on_retry: true
			}
			pre_compute: [
				{formatter: "value_text", output_key: "target_file_path"
					params: source: {$ref: "context.planned_action_arg"}},
			]
			publishes: ["inference_response"]
		}

		execute_interaction: #StepDefinition & {
			action:      "send_interaction"
			description: "Dispatch the model's structured action to MCP terminal"
			context: {
				required: ["mcp_connection_id", "mcp_session_id", "session_history", "inference_response", "planned_action", "inference_truncated"]
				// planned_action / planned_action_arg are published by
				// the preceding plan_interaction turn (via menu_compound
				// publish_selection + arg); the argument is optional
				// because close and some other choices take none.
				// launch_command: read to avoid re-capturing after the
				// first shell command; the close question names it as the
				// command that starts the program again, and quality_gate's
				// finding probes replay it.
				// See action_send_interaction in interactive_actions.py.
				// close_question_pending: read so any action other than close
				// clears it (the model chose to keep going). The step context
				// is a FILTER: an undeclared key is not absent-with-default,
				// it is invisible.
				// inference_truncated: on a write_file, compose_file's text was
				// cut at the server's window, and a cut text is never written.
				optional: [
					"planned_action_arg", "launch_command",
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
					// Model-signalled completion — confirmed like any other
					// model-chosen close.
					{condition: "result.session_done == true", transition: "confirm_close"},
					// SAFEGUARD, not a choice: a model repeating itself will
					// repeat itself at a menu too. Closes directly.
					{condition: "result.stuck_detected == true", transition: "close_session"},
					// Program exited (e.g. the tester quit it). Don't force-
					// close: charters can require state spanning program runs
					// (save → relaunch → load → verify). The gate asks the
					// same question as on a close; to keep going the model
					// chooses relaunch (the saved launch command) or its own
					// shell_command. A forced close here made multi-run arcs
					// impossible.
					{condition: "result.process_exited == true", transition: "confirm_close"},
					// Loop back to plan_interaction after a successful
					// command. Previously there was an intermediate
					// `evaluate` turn here — a cold-temperature binary
					// continue/close checkpoint with its own menu. 779
					// showed that menu confused with plan_interaction's
					// menu (same session, alternating turns, overlapping
					// semantics on close vs close_session) and produced
					// 8/38 unparseable responses (21%) where the model
					// emitted plan-shape {"choice": "send_input", ...}
					// responses at evaluate turns. Removing the step
					// eliminates the menu-confusion class of failures.
					// The model still decides to stop via plan's `close`
					// option, and runtime safeguards (stuck_detected,
					// session_done, process_exited above) catch runaways
					// independent of the model. See run_session.cue
					// change log / archived evaluate step definition if
					// we need to restore the cold-reflection checkpoint.
					{condition: "result.command_sent == true", transition: "plan_interaction"},
					// A choice the action does not carry out (apply_patch, a
					// relaunch while the program runs): the reason is the
					// turn's recorded output and the session goes on, as the
					// refusal tells the model.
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

		// ── Close confirmation: one question per close ──────────────────
		//
		// A model-chosen close and a program exit both come here. The gate
		// asks ONE question in the next plan turn (queued via
		// session_injections): end the session, or keep going? The model
		// answers with the plan menu itself. A close on that turn ends the
		// session at once; any other action clears close_question_pending
		// and the session goes on (send_input to a running program, or
		// relaunch, which the question names, if it has exited). There is no
		// second menu: one tried in 2026-08 (ask_resume) drew 2 of 3 answers
		// in plan vocabulary, unparseable, so "keep testing" fell through to
		// close_session.
		//
		// Backstop: at most _MAX_CLOSE_QUESTIONS questions per session, never
		// reset; past it a close or an exit ends the session without one. A
		// close that answers a question does not count. The close_session
		// exit satisfies check_unguarded_cycles.

		confirm_close: #StepDefinition & {
			action:      "confirm_close_gate"
			description: "Ask once whether to end the session; a close that answers it, or any close past the backstop, ends it"
			context: {
				required: ["mcp_session_id", "session_history", "planned_action"]
				optional: [
					// Questions asked this session (the backstop's count) and
					// whether one is waiting for its answer.
					"close_questions", "close_question_pending",
					// Whether the program is still running, from the last turn.
					// The injection target: the question is queued onto this
					// inference session so the NEXT plan turn carries it.
					"inference_session_id",
					// Named verbatim as the command that starts the program again.
					"launch_command",
					// The model's own close reason (plan menu `close` arg),
					// echoed in the question. planned_action tells the entry
					// paths apart: on the exit path the arg is stale (the
					// previous send_input's text; a live question once called
					// "attack" the close reason), so it is echoed only when
					// planned_action == "close".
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

		// PTY closes but inference session stays alive for the caller
		// to run evaluation in the same KV cache context.
		close_session: #StepDefinition & {
			action:      "close_interactive_session"
			description: "Close PTY — inference session stays alive for caller evaluation"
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
			description: "Close session — failed (inference session preserved for evaluation)"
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
