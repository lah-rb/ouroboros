// escalate.cue — the shared mid-flow recovery primitive (v1)
//
// A deterministic pipeline step hit a wall and hands the failure here instead
// of a hardcoded fallback (the devolution pattern this replaces: file_ops'
// self_correct → whole-file rewrite). Shape is diagnose_issue's proven REACT
// loop — memoryful session + compound menu + budget + typed conclusion — over
// a MINIMAL, READ-ONLY tool set: read_file / run_command / propose_fix /
// conclude.
//
// The defining contract: the outcome REJOINS the invoker's normal
// progression. Terminals carry status "resolved" (invoker re-validates and
// continues) or "deferred" (invoker takes its existing failure path). Never a
// dead end; sub-flow status propagates as result.status (runtime merges
// {"status", **result} for the caller's resolver).
//
// ESCALATION DOES NOT WRITE (operator ruling, 2026-08-11). It used to, via
// guarded_write_file, and that is precisely how a working 17-method engine.py
// became a 2-method stub: an escalation write emitted a body ending in "(rest
// of file unchanged)" and the guard accepted it at 24.2% retention — four
// points above its 20% anti-gut floor, because that floor is a PER-WRITE ratio
// with no memory of what the file used to be. Later writes then measured
// themselves against the wreck and looked healthy at 59%. Every subsequent
// step read a file that literally said the rest was unchanged, and roughly a
// dozen further rewrites chased damage none of them had caused.
//
// The deeper problem is structural, not a threshold: a recovery loop that can
// write is a SECOND authoring path around the flows that own file edits, with
// none of their review. So escalation now proposes and the owning flow
// decides. `propose_fix` records an advisory example the caller can act on;
// nothing here reaches disk. The pick names the file and the next turn,
// draft_proposal, gives its text (operator, 2026-12-14: "split the menu and
// the file"; a menu reply is a pick with at most a short argument).
//
// v1 non-goals (see dev/ESCALATION_PRIMITIVE.md): web search, consult,
// amended(restart), additional adoption sites.

package ouroboros

escalate: #FlowDefinition & {
	flow:    "escalate"
	version: 1
	description: """
		Bounded READ-ONLY recovery loop for a failed deterministic step:
		read/run/propose with a small budget, then conclude resolved
		(invoker re-validates) or
		deferred (invoker's failure path). The shared escalation primitive.
		"""

	// session_task tier: mechanical recovery execution, like run_session /
	// run_commands — the failure evidence + expected outcome ARE the task.
	context_tier: "session_task"
	returns: {
		escalation_started: {type: "bool", from: "context.escalation_started"}
		escalation_summary: {type: "string", from: "context.escalation_summary"}
	}
	ends: {
		resolved: returns: ["escalation_started", "escalation_summary"]
		deferred: {
			returns: ["escalation_started"]
			may_return: {
				escalation_summary: "it had no session to work in"
			}
		}
	}

	input: {
		required: ["failure_evidence", "expected_outcome"]
		// mission_id + working_directory retired 2026-08-05: escalate never
		// read either. Their only use was forwarding them to deep_search,
		// which ignored them too — plumbing three levels deep with no
		// consumer at any level. The two that ARE read (invoking_flow,
		// target_file_path) stay; escalation_actions builds its seed from
		// them via step_input.inputs.
		// force_consult (2026-08-07): the invoker demands the boss consult
		// as the FIRST action — a stuck goal's third escalation means two
		// self-recovery loops already failed and the agent needs direction,
		// not more tooling. The loop proceeds normally after the fold.
		optional: ["target_file_path", "invoking_flow", "force_consult"]
	}

	defaults: config: temperature: "t*0.3"

	// The loop's two limits, declared once (templates.cue tool_loop_gate):
	// tool actions, and failed actions (corrections) before the model is
	// oscillating rather than recovering.
	_escalate_budget:           6
	_escalate_correction_limit: 4

	steps: {

		start_session: #StepDefinition & {
			action:      "open_escalation_session"
			description: "Open the memoryful session; seed = failure evidence + expected outcome"
			context: {
				required: []
			}
			params: {
				force_consult: {$ref: "input.force_consult", default: false}
				// Stated in the seed so the model knows its budget.
				tool_budget: _escalate_budget
			}
			on_failed: {
				to:      "deferred_no_session"
				because: "no session opens, and the caller goes on without an escalation"
			}
			resolver: {
				type: "rule"
				rules: [
					// Forced consult (3rd escalation): the boss speaks before
					// the loop's first tool action. The action publishes a
					// synthetic escalation_choice_arg for the consult prompt.
					{condition: "result.session_started == true and result.force_consult == true", transition: "do_consult"},
					{condition: "result.session_started == true", transition: "work"},
					{condition: "true", transition: "deferred_no_session"},
				]
			}
			publishes: [
				"inference_session_id", "escalation_session_id",
				// False when no session could open: the invoker un-books an
				// escalation that never ran (FIX_LIST tier_20260924 §11.1).
				"escalation_started",
				"escalation_turn", "escalation_corrections",
			]
			may_publish: {
				escalation_choice_arg: "no consult is forced, so the model picks the first action"
			}
		}

		// One compound menu per turn: pick a tool or conclude. The runtime
		// parses {"choice": ...} + arg and routes via transitions.options —
		// nothing hand-rolled here. A reply naming no option is retried with
		// the rejected reply taken back and a note naming it and the valid
		// keys (agent/runtime.py _menu_rejection_note). The instruction's
		// examples must name exactly these options: it offered the retired
		// write_file until 2026-12-05, and the model chose it four times a
		// session (tests/test_escalation_layer.py pins the agreement).
		work: #StepDefinition & {
			action:      "inference"
			description: "Pick one action: read a file, run a command, propose a fix, research, consult, or conclude"
			context: {
				required: ["escalation_session_id", "escalation_turn"]
			}
			turn: #Turn & {
				response_shape: "menu_compound"
				sections: [
					{type: "role", template:        "personas/escalation", required: true},
					{type: "instruction", template: "escalate/work_instruction", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					options: {
						read_file: #MenuOption & {
							key:         "read_file"
							description: "Read a file to see what is actually there"
							arg: {
								name:        "path"
								description: "workspace-relative file path, or one part of it: path:Symbol (code), path:/pointer (data), path:first-last (lines)"
							}
						}
						run_command: #MenuOption & {
							key:         "run_command"
							description: "Run a shell command (verify the failure, test a fix)"
							arg: {
								name:        "command"
								description: "the exact shell command"
							}
						}
						// ESCALATION IS READ-ONLY (operator ruling, 2026-08-11).
						// It used to write files directly, and that is how a
						// working 17-def engine.py became a 2-def stub: an
						// escalation write emitted a body ending in "(rest of
						// file unchanged)" and the guarded write accepted it at
						// 24.2% retention, four points above the anti-gut floor.
						// Every later step then read a file that literally said
						// the rest was unchanged. A recovery loop that can write
						// is a second, unreviewed authoring path around the
						// flows that own file edits; escalation now PROPOSES and
						// the owning flow decides.
						propose_fix: #MenuOption & {
							key:         "propose_fix"
							description: "Propose the fix as an ADVISORY example: name the file here, and the next turn asks for its complete proposed content. It is recorded for the flow that owns the file — it is NOT written to disk."
							// Required (operator, 2026-12-13): the file the proposal
							// is about. Its text comes from the next turn,
							// draft_proposal, and is recorded under this path
							// (action_escalation_propose).
							arg: {
								name:        "path"
								description: "workspace-relative file path the proposal is about"
							}
						}
						web_search: #MenuOption & {
							key:         "web_search"
							description: "Research external knowledge you can't determine from the repo (library/API behavior, error semantics)"
							arg: {
								name:        "question"
								description: "the specific external question to research"
							}
						}
						consult_boss: #MenuOption & {
							key:         "consult_boss"
							description: "Ask the supervising engineer for direction (stuck, going in circles, or unsure the approach is right)"
							arg: {
								name:        "question"
								description: "your current understanding of the situation + the specific question"
							}
						}
						conclude: #MenuOption & {
							key:         "conclude"
							description: "Finish: report resolved (outcome holds) or deferred (cannot hold from here)"
						}
					}
					publish_selection: "escalation_choice"
				}
				transitions: {
					options: {
						read_file:    "do_read"
						run_command:  "do_run"
						propose_fix:  "draft_proposal"
						web_search:   "do_web_search"
						consult_boss: "do_consult"
						conclude:     "conclude"
					}
					default:   "conclude"
					no_answer: "conclude"
				}
				// EFFORT 50 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md):
				// the same REACT shape as diagnose_issue investigate (medium,
				// operator 2026-08-22) — it decides what evidence to gather and
				// when it is sufficient, reached only after a step failed.
				// Undeclared, it served default_effort. (propose_fix wrote its
				// code in this reply until 2026-12-14; draft_proposal writes it
				// now, at the same effort.)
				config: effort:      50
				config: temperature: "t*0.3"
				// REPLY LIMIT (operator, 2026-12-14: a menu has a limit, well
				// above the longest reply seen): the deliberating-menu class
				// (effort 50), 4.7x the longest such reply on record (7,007
				// tokens, diagnose_issue investigate, 385 replies). This turn's
				// own longest is 5,513 (155 replies, none cut), recorded while
				// propose_fix still carried the file's text in the reply.
				config: max_tokens: 32768
				retries: 3
			}
		}

		// The proposal's text, for the file the propose_fix pick named: a
		// code turn IN the escalation session (the runtime routes on the
		// ambient inference_session_id), so the model writes it with all the
		// loop has read and run in its context, as when the text rode in the
		// work reply.
		draft_proposal: #StepDefinition & {
			action:      "inference"
			description: "Write the complete proposed file for the propose_fix pick (recorded, never written)"
			context: {
				// The picked path (propose_fix's required argument).
				required: ["escalation_session_id", "escalation_choice_arg"]
			}
			turn: #Turn & {
				response_shape: "code"
				sections: [
					{type: "instruction", template: "escalate/propose_fix_instruction", required: true},
					{type: "envelope", required: true},
				]
				// The fence's default; the envelope takes the picked file's
				// own format from target_file_path (pre_compute below).
				response: language: "python"
				transitions: {
					// do_propose records the block for the picked file, or makes
					// a missing, cut or abbreviated one a correction, as it did a
					// propose_fix reply without its block.
					default:   "do_propose"
					no_answer: "do_propose"
				}
				// The settings this text was written under in the work reply
				// (effort 50, t*0.3, retries 3). No max_tokens: the text is
				// parsed whole (AGENT.md, "Never truncate or cap LLM output");
				// one cut at the server's window is refused by do_propose.
				config: effort:      50
				config: temperature: "t*0.3"
				retries: 3
				// An empty attempt is taken back before the retry, as the
				// session code turns of build_structure_session do.
				rewind_on_retry: true
			}
			pre_compute: [
				{formatter: "value_text", output_key: "target_file_path"
					params: source: {$ref: "context.escalation_choice_arg"}},
			]
			publishes: ["inference_response"]
		}

		// Tool executors: observations queue into the session (next work turn
		// sees them); corrections (missing file, rejected write) do NOT eat
		// the turn budget — they count against the correction limit, which
		// check_budget enforces with the turn budget.
		do_read: #StepDefinition & {
			action:      "escalation_read"
			description: "Read the named file; inject a bounded view"
			context: {
				required: ["escalation_session_id", "escalation_choice_arg", "escalation_turn", "escalation_corrections"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "check_budget"},
				]
			}
			may_publish: {
				escalation_corrections: "the action was accepted"
				escalation_turn: "a refused action does not use up a turn"
			}
		}

		do_run: #StepDefinition & {
			action:      "escalation_run"
			description: "Run the command; inject exit code + output"
			context: {
				required: ["escalation_session_id", "escalation_choice_arg", "escalation_turn", "escalation_corrections"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "check_budget"},
				]
			}
			// escalation_last_exit: the latest command's exit code — the
			// evidence conclude needs before it may report "resolved".
			may_publish: {
				escalation_last_exit: "no command ran"
				escalation_corrections: "the action was accepted"
				escalation_turn: "a refused action does not use up a turn"
			}
		}

		do_propose: #StepDefinition & {
			action:      "escalation_propose"
			description: "Record draft_proposal's block for the picked file as an advisory proposal — never written to disk"
			context: {
				required: ["escalation_session_id", "inference_response", "escalation_choice_arg", "escalation_turn", "escalation_corrections", "inference_truncated"]
				// escalation_proposals must be DECLARED or _build_step_input
				// filters it out and each proposal overwrites the last.
				// inference_truncated: draft_proposal's text was cut at the
				// server's window, and a cut text is never recorded.
				optional: [
					"escalation_proposals",
				]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "check_budget"},
				]
			}
			may_publish: {
				escalation_proposals: "the action was refused, or it proposed nothing"
				escalation_corrections: "the action was accepted"
				escalation_turn: "a refused action does not use up a turn"
			}
		}

		// web_search tool: dispatch the reflect-and-refine deep_search sub-flow
		// on the model's question. It runs its own bounded multi-query loop and
		// returns a synthesized research_summary; fold_search injects that back
		// into THIS session (as one escalation turn, regardless of how many web
		// queries deep_search ran).
		do_web_search: #StepDefinition & {
			action:      "flow"
			description: "Research the question via the deep_search sub-flow"
			flow:        "deep_search"
			context: required: ["escalation_choice_arg"]
			input_map: {
				brief:             {$ref: "context.escalation_choice_arg"}
			}
			on_failed: {
				to:      "fold_search"
				because: "a search that broke is folded in as one that found nothing"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "fold_search"}]
			}
			publishes: ["research_summary"]
		}

		fold_search: #StepDefinition & {
			action:      "escalation_fold_search"
			description: "Inject the research summary into the session; spend one turn"
			context: {
				required: ["escalation_session_id", "escalation_turn", "escalation_corrections"]
				optional: ["research_summary"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "check_budget"},
				]
			}
			publishes: ["escalation_turn"]
		}

		// consult_boss tool: one STATELESS completion routed to the boss
		// registry entry (config.model — remote provider; the session and
		// head-swap machinery stay untouched). The supervisor sees the
		// escalation's framing + the agent's question, and fold_consult
		// injects the direction back as one escalation turn.
		do_consult: #StepDefinition & {
			action:      "inference"
			description: "Put the situation + question to the supervising boss model"
			context: required: ["escalation_choice_arg"]
			prompt_template: {
				template:     "escalate/boss_consult"
				// A CONSULT: fold_consult folds the reply into the escalation session
				// as advice, unparsed; examples would shape the advice (§5).
				output:       "free_text"
				context_keys: ["escalation_choice_arg"]
				input_keys: ["failure_evidence", "expected_outcome"]
			}
			// HIGH: stuck-goal boss consult — hard by construction — dev/REASONING_DEPTH_POLICY_2026-08-16.md
			// XHIGH (2026-08-16): singular, low-frequency, highest-consequence turn —
			// the research sandwich puts the ceiling at plan/verify ends, never in
			// the loop body. Inert until 2026-12-04: a model-routed step never sent
			// its effort. Boss routes now map it per provider
			// (llmvp/configs/boss/boss_reference.yaml). EFFORT 90 = `--effort xhigh`
			// on a claude_cli boss (operator 2026-12-04, "Bump it down to xhigh";
			// 100 would be max).
			config: effort: 90
			config: {
				model:       "boss-sonnet"
				temperature: 0.4
				max_tokens:  1024
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "fold_consult"}]
			}
			publishes: ["inference_response"]
		}

		fold_consult: #StepDefinition & {
			action:      "escalation_fold_consult"
			description: "Inject the supervisor's direction into the session; spend one turn"
			context: {
				required: ["escalation_session_id", "inference_response", "escalation_turn", "escalation_corrections"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "check_budget"},
				]
			}
			publishes: ["escalation_turn"]
		}

		// Every lap — an action or a correction — passes this one gate.
		check_budget: #StepDefinition & _templates.tool_loop_gate & {
			_turn_key:         "escalation_turn"
			_corrections_key:  "escalation_corrections"
			_budget:           _escalate_budget
			_correction_limit: _escalate_correction_limit
			_conclude:         "conclude"
			_continue:         "work"
		}

		// "resolved" needs evidence from the loop: escalation writes nothing,
		// so the latest run_command must have exited 0 (escalation_last_exit);
		// otherwise the action defers whatever the model says. Two false
		// "resolved"s (tier_20261204-233840, cycle 6) each sent file_ops into
		// another escalation instead of on to diagnose, which made the fix.
		conclude: #StepDefinition & {
			action:      "conclude_escalation"
			description: "One conclude turn → outcome resolved | deferred (fail-safe: deferred; resolved needs a passing command)"
			context: {
				required: ["escalation_session_id"]
				// inference_session_id: fallback session handle the action
				// accepts when the escalation-specific key is absent.
				// escalation_proposals: named in a guarded deferral's summary.
				optional: [
					"inference_session_id", "escalation_last_exit",
					"escalation_proposals",
				]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.outcome == 'resolved'", transition: "end_session_resolved"},
					{condition: "true", transition: "end_session_deferred"},
				]
			}
			publishes: ["escalation_summary"]
		}

		end_session_resolved: #StepDefinition & _templates.close_session & {
			_next:       "resolved"
			description: "Release the escalation session (resolved)"
			context: optional: ["inference_session_id"]
		}

		end_session_deferred: #StepDefinition & _templates.close_session & {
			_next:       "deferred"
			description: "Release the escalation session (deferred)"
			context: optional: ["inference_session_id"]
		}

		// ── Terminals: the invoker branches on result.status ────────
		resolved: #StepDefinition & {
			action:      "noop"
			description: "Escalation resolved — invoker re-validates and continues"
			context: required: ["escalation_summary"]
			terminal: true
			status:   "resolved"
		}

		deferred: #StepDefinition & {
			action:      "noop"
			description: "Escalation deferred — invoker takes its failure path"
			context: required: ["escalation_summary"]
			terminal: true
			status:   "deferred"
		}

		deferred_no_session: #StepDefinition & {
			action:      "noop"
			description: "Could not open a session — defer immediately"
			terminal: true
			status:   "deferred"
		}
	}

	entry: "start_session"
}
