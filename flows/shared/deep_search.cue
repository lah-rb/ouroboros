// deep_search.cue — the shared reflect-and-refine web-research primitive (v1)
//
// A caller needs external knowledge (library/API behavior, error semantics, a
// spec detail) to proceed. This flow runs a bounded single-thread
// reflect-and-refine ReAct loop over web search:
//
//     open_session → [ reflect → search → condense ]* → synthesize
//
// Shape follows the escalate.cue REACT template — memoryful session + compound
// menu + round budget + typed conclusion — specialized for search. Per the
// field survey (memory: deep-search-loop-design) this is NOT a tree: on
// open-ended web problem-solving, iterative reflect-and-refine + condense wins,
// and cheap compute argues against tree search. condense distills each round's
// raw hits to the answer-bearing fact BEFORE folding it into the session, so
// raw pages never enter the session (bounded-context discipline).
//
// Reusable: takes a generic `brief`, returns `research_summary` — escalation is
// the first caller; the scraper / design phase can invoke it unchanged. v1
// non-goals: internal-first routing, parallel best-of-N (deferred until the
// shape proves out).
//
// Gating: web_research off (hermetic SWE) or a missing ~/.exa_key → the session
// declines cleanly to an empty summary (never errors the caller).

package ouroboros

deep_search: #FlowDefinition & {
	flow:    "deep_search"
	version: 1
	description: """
		Bounded reflect-and-refine web-research loop: name the missing fact,
		search it, condense the hits into the session, repeat, then synthesize a
		grounded summary. The shared deep-search primitive.
		"""

	context_tier: "session_task"
	returns: {
		research_summary: {type: "string", from: "context.research_summary", optional: true}
		sufficient:       {type: "string", from: "context.search_sufficient", optional: true}
		queries_run:      {type: "list", from: "context.queries_run", optional: true}
	}

	input: {
		required: ["brief"]
		optional: []
	}

	defaults: config: temperature: "t*0.4"

	// The loop's two limits, declared once (templates.cue tool_loop_gate):
	// search rounds (reflect → search → condense), and failed searches
	// (corrections, which spend no round) before the loop stops and
	// synthesizes what it has.
	_search_budget:           4
	_search_correction_limit: 3

	steps: {

		start_session: #StepDefinition & {
			action:      "open_search_session"
			description: "Open the memoryful research session; seed = the brief"
			context: required: []
			// Stated in the seed and published as search_budget for the
			// reflect prompt, so both say the number the gate enforces.
			params: tool_budget: _search_budget
			on_failed: {
				to:      "unavailable"
				because: "no session opens, and the caller goes on without a search"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.session_started == true", transition: "reflect"},
					{condition: "true", transition: "unavailable"},
				]
			}
			may_publish: {
				search_corrections: "no session: web research is off, or nothing was asked"
				research_summary: "the session is open and has found nothing yet"
				inference_session_id: "no session: web research is off, or nothing was asked"
				search_budget: "no session: web research is off, or nothing was asked"
				search_sufficient: "the session is open and has found nothing yet"
				search_round: "no session: web research is off, or nothing was asked"
				search_queries_run: "no session: web research is off, or nothing was asked"
				search_session_id: "no session: web research is off, or nothing was asked"
			}
		}

		// One compound menu per round: search the named gap, or finish.
		reflect: #StepDefinition & {
			action:      "inference"
			description: "Name the missing fact → search it, or conclude done"
			context: {
				required: ["search_session_id", "search_round", "search_budget"]
			}
			turn: #Turn & {
				response_shape: "menu_compound"
				sections: [
					{type: "role", template:        "personas/deep_search", required: true},
					{type: "instruction", template: "deep_search/reflect_instruction", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					options: {
						search: #MenuOption & {
							key:         "search"
							description: "Search the web for the specific fact you are missing"
							arg: {
								name:        "query"
								description: "the single specific fact to look up (not the whole brief)"
							}
						}
						done: #MenuOption & {
							key:         "done"
							description: "Finish: the findings so far answer the brief"
						}
					}
					publish_selection: "search_choice"
				}
				transitions: {
					options: {
						search: "do_search"
						done:   "synthesize"
					}
					default:   "synthesize"
					no_answer: "synthesize"
				}
				// EFFORT 10 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md):
				// a glance — name the gap or stop. The instruction already has the
				// model state what it knows in its output, and a weak query costs
				// one of four rounds. Undeclared, it served default_effort (100 on
				// gemma-4-31b, 75 on deepseek-v4.1).
				config: effort:      10
				config: temperature: "t*0.4"
				// REPLY LIMIT (operator, 2026-12-14: a menu has a limit unless a
				// long reply is expected, well above the longest one seen): a key
				// and one query at effort 10, 4.6x the longest reply of such menus
				// (1,771 tokens, rewrite offer_context_menu, 362 replies; 789 at
				// effort 10, run_session plan_interaction). None recorded here.
				config: max_tokens: 8192
				retries: 3
			}
		}

		// search executor: one Exa query. Hits → condense; no hits / bad query →
		// a correction (does NOT spend a round) then back to the budget gate,
		// which sends the loop to synthesize at the correction limit.
		do_search: #StepDefinition & {
			action:      "search_run"
			description: "Run one Exa query; publish raw hits for condense"
			context: {
				required: ["search_session_id", "search_choice_arg", "search_round", "search_corrections", "search_queries_run"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.has_hits == true", transition: "condense"},
					{condition: "true", transition: "check_budget"},
				]
			}
			may_publish: {
				search_corrections: "the query was accepted"
				last_query: "the query was refused"
				raw_search_results: "the query was refused"
				search_queries_run: "the query was refused"
			}
		}

		// condense: distill the hits → the answer-bearing fact, fold ONLY that
		// into the session (raw pages never enter it), spend one round.
		condense: #StepDefinition & {
			action:      "condense_results"
			description: "Distill raw hits to the fact; fold into the session"
			context: {
				required: ["search_session_id", "raw_search_results", "last_query", "search_choice_arg", "search_round"]
				optional: [
					// Busy-skip (2026-08-07): set after the first
					// instances-busy failure so later rounds don't retry a
					// second session a limit=1 pool can never grant.
					// LOAD-BEARING both ways — undeclared here the action
					// never sees it; unpublished below it never persists.
					"condense_unavailable",
				]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "check_budget"}]
			}
			publishes: ["search_round"]
			may_publish: {
				condense_unavailable: "the results were condensed"
			}
		}

		// Every lap — a condensed round or a correction — passes this one gate.
		check_budget: #StepDefinition & _templates.tool_loop_gate & {
			_turn_key:         "search_round"
			_corrections_key:  "search_corrections"
			_budget:           _search_budget
			_correction_limit: _search_correction_limit
			_conclude:         "synthesize"
			_continue:         "reflect"
		}

		synthesize: #StepDefinition & {
			action:      "conclude_search"
			description: "One session turn → research_summary + sufficient"
			context: {
				required: ["search_session_id", "search_queries_run"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "end_session"}]
			}
			publishes: ["research_summary", "search_sufficient", "queries_run"]
		}

		end_session: #StepDefinition & _templates.close_session & {
			_next:       "done"
			description: "Release the research session"
			context: optional: ["inference_session_id"]
		}

		// ── Terminals ───────────────────────────────────────────────
		done: #StepDefinition & {
			action:      "noop"
			description: "Research complete — caller consumes research_summary"
			context: required: ["research_summary", "search_sufficient", "queries_run"]
			terminal: true
			status:   "success"
		}

		unavailable: #StepDefinition & {
			action:      "noop"
			description: "No session (web_research off / no key / no brief) — empty summary"
			context: required: ["research_summary", "search_sufficient"]
			terminal: true
			status:   "deferred"
		}
	}

	entry: "start_session"
}
