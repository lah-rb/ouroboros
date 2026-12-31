// chat_control.cue — the middle-manager turn flow (v1)
//
// One conversational turn of the shop's middle manager: the project lead
// (the user) sends a message, and this flow decides how to handle it.
// Today the decision surface is two options — answer directly from what
// the model knows, or search the web first via the Exa MCP (the same
// exa_search action the ops pipeline uses for stuck tasks). The composed
// Markdown answer is published as `answer` and returned to the caller.
//
// Stateless by design: each turn is a self-contained unit of work with no
// mission state, no goal ladder, and no tail call. Conversation memory is
// the browser's job (it packs prior exchanges into the message); when the
// middle manager grows features worth remembering across turns, that comes
// as its own change — not smuggled in through persistence here.
//
// Driven by `ouroboros.py chat-serve` (agent/chat_server.py), which runs
// this flow per browser turn and streams step notices + the answer back
// over GraphQL.

package ouroboros

chat_control: #FlowDefinition & {
	flow:    "chat_control"
	version: 1
	description: """
		One middle-manager turn: decide (answer directly vs web search),
		search when needed, compose the Markdown answer.
		"""

	context_tier: "session_task"
	returns: {
		// Optional FOR NOW, not the intended contract: a later stage replaces
		// this with returns required per ending (done must give it). The
		// no_answer ending has none; its caller reads inference_error.
		answer: {type: "string", from: "context.answer", optional: true}
	}

	input: {
		required: ["message", "charter"]
		// The server's answer to "is there an Exa key?". Absent = assume
		// there is (the action reports a failed connect as zero hits).
		optional: ["search_available"]
	}

	defaults: config: temperature: "t*0.4"

	steps: {

		// With no search tool there is nothing to decide: the turn goes
		// straight to the answer, which is told that search is unavailable.
		route: #StepDefinition & {
			action:      "noop"
			description: "Skip the search decision when this server cannot search"
			context: optional: ["search_available"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "input.get('search_available') == false", transition: "compose_answer"},
					{condition: "true", transition:                                   "decide"},
				]
			}
		}

		// The decision turn: one compound menu, the same shape as
		// deep_search's reflect step — role + instruction sections, the
		// options block, and the envelope that pins the JSON response.
		decide: #StepDefinition & {
			action:      "inference"
			description: "Decide: answer directly or search the web first"
			context:     required: []
			turn: #Turn & {
				response_shape: "menu_compound"
				sections: [
					{type: "role", template:        "personas/chat", required: true},
					{type: "instruction", template: "chat/decide_instruction", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					options: {
						answer_directly: #MenuOption & {
							key:         "answer_directly"
							description: "Answer from your own knowledge — no web search needed"
						}
						web_search: #MenuOption & {
							key:         "web_search"
							description: "Search the web for current or external information first"
							arg: {
								name:        "query"
								description: "the single specific fact to look up (not the whole message restated)"
							}
						}
					}
					publish_selection: "chat_choice"
				}
				transitions: {
					options: {
						answer_directly: "compose_answer"
						web_search:      "run_search"
					}
					// A decision that never came (refused, unparseable after
					// retries) is not a reason to give up the turn: compose
					// answers directly, and fails the turn itself if the model
					// cannot answer at all.
					default:   "compose_answer"
					no_answer: "compose_answer"
				}
				config: temperature: "t*0.4"
				// REPLY LIMIT (operator, 2026-12-14: a menu has a limit unless a
				// long reply is expected, well above the longest one seen). A key
				// or a short query, but no effort is stated, so the serving
				// config's default_effort applies (100 on gemma-4-31b): sized as
				// the effort-50 menus, 4.7x their longest recorded reply (7,007
				// tokens, diagnose_issue investigate). None recorded for this turn.
				config: max_tokens: 32768
				retries: 3
			}
		}

		// The search executor: the ops pipeline's exa_search action, fed the
		// menu's query argument via params (its context.search_queries path
		// stays unused here). Zero hits is not an error — compose is told the
		// search found nothing and says so.
		run_search: #StepDefinition & {
			action:      "exa_search"
			description: "Web-search the named fact via the Exa MCP"
			// search_queries declared like ops_task.exa_search: the action's
			// primary read path; here it stays absent and params.query feeds it.
			context: optional: [
				"chat_choice_arg",
				"search_queries",
			]
			params: {
				query:       {$ref: "context.chat_choice_arg", default: ""}
				num_results: 5
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "compose_answer"}]
			}
			publishes: ["raw_search_results"]
		}

		// Compose the answer. The search block says what happened to search
		// on this turn — the hits, or that the search found nothing, or that
		// this server cannot search — and is absent only when the model chose
		// to answer directly, so the answer can be honest about its footing.
		compose_answer: #StepDefinition & {
			action:      "inference"
			description: "Compose the Markdown answer for the project lead"
			context: optional: [
				"raw_search_results",
				"chat_choice",
				"chat_choice_arg",
				"search_available",
			]
			prompt_template: {
				template:     "chat/compose_answer"
				output:       "free_text"
				context_keys: ["search_block"]
				input_keys:   ["message", "charter"]
			}
			pre_compute: [
				{formatter: "format_chat_search_block", output_key: "search_block"
					params: {
						source:    {$ref: "context.raw_search_results", default: []}
						choice:    {$ref: "context.chat_choice", default: ""}
						query:     {$ref: "context.chat_choice_arg", default: ""}
						available: {$ref: "context.search_available", default: true}
					}},
			]
			config: temperature: "t*0.6"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.tokens_generated > 0", transition: "done"},
					{condition: "true", transition:                        "no_answer"},
				]
			}
			publishes: ["answer"]
		}

		done: #StepDefinition & {
			action:      "noop"
			description: "Turn complete — the answer is published for the caller"
			context:     required: ["answer"]
			terminal:    true
			status:      "success"
		}

		// The model gave no answer (refused, unreachable, or empty). The
		// turn fails with the model's own error still in context, so the
		// caller can say why instead of guessing.
		no_answer: #StepDefinition & {
			action:      "noop"
			description: "Turn failed — the model returned no answer"
			context: optional: ["inference_error"]
			terminal: true
			status:   "failed"
		}
	}

	entry: "route"
}
