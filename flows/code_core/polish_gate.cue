// polish_gate.cue — The Consumer Pass (phase rank 60)
//
// Hands the finished, quality-verified product to someone who did not build
// it. Not a second reviewer: the quality gate already reads the source, runs
// checks and judges correctness. This asks a different question — what is it
// like to USE this — and it is the axis the 2026-08-22 frontier flight scored
// us lowest on (imagination, felt play, craft).
//
// The design turns on three withholdings, and each one is load-bearing:
//
//   1. The brief author sees the project but NOT the mission objective. The
//      original prompt is what turns a consumer back into a developer
//      checking whether the spec was met.
//   2. The consumer is given the brief and the product's own shipped docs,
//      verbatim, in its charter (split_brief: format_project_docs over
//      shipped_docs, the text the brief author read), and nothing else. No
//      source, no shell, no objective. The docs are given because a model
//      cannot credibly play a user who would rather figure a product out
//      than read its manual (operator, 2026-12-22: "The desire for the
//      challenge is hard to see emulated in averages"); without them every
//      discoverability complaint was judged against no manual.
//   3. The consumer is never told what to look for. A user told what to
//      notice is not a user.
//
// The questionnaire is asked one question at a time inside the consumer's own
// inference session, so the answers come from the run's own reasoning rather
// than from a transcript read back cold. The reflection is asked the same way.
//
// Findings become ordinary functional goals (quality when there is no clean
// re-test), each functional one with a pass description triage writes from
// the consumer's session, and clear quality_verified, so the ladder drops
// back down and the gate must re-pass. config.polish_max_entries bounds the loop — see
// flow_sets.PhaseRule(kind="polish_pending").

package ouroboros

polish_gate: #FlowDefinition & {
	flow:    "polish_gate"
	version: 1
	description: """
		A consumer uses the finished product and says what it was like.
		Produces goals, not a verdict — there is no pass/fail here, only
		what a user wanted that they did not get.
		"""

	context_tier: "mission_objective"
	returns: {
		// The raw transcript. Returned so a caller can see what the consumer
		// actually did — the report and the reflection come out of the session
		// KV, so without this the session itself would leave no artifact.
		terminal_output:    {type: "string", from: "context.terminal_output",     optional: true}
		polish_findings:    {type: "string", from: "context.polish_findings",    optional: true}
		// The triage verdict: the same findings, rephrased as target state and
		// each carrying its route and, a functional one, its pass description.
		// The harvest files only these; polish_findings reach the operator,
		// verbatim, when no usable verdict came back (triage_failure below).
		triaged_findings:   {type: "string", from: "context.triaged_findings",   optional: true}
		// Why no triage verdict could be used, after the named repairs and a
		// re-ask (route_polish_findings); "" when one was. The harvest reads
		// it so an unusable verdict is never taken for "nothing found".
		triage_failure: {type: "string", from: "context.triage_failure", optional: true}
		experience_summary: {type: "string", from: "context.experience_summary",  optional: true}
	}

	input: {
		required: ["working_directory", "mission_id", "architecture_run_command"]
		optional: ["architecture", "mission_goals"]
	}

	defaults: config: temperature: "t*0.5"

	steps: {

		scan_project: #StepDefinition & _templates.scan_workspace & {
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.file_count > 0", transition: "read_docs"},
					{condition: "true", transition: "no_product"},
				]
			}
		}

		// The shipped documentation, each file's whole text. Not the scan's
		// manifest: it holds a file's signature, and a markdown file's
		// signature is its heading outline. format_project_docs renders this
		// for every step that shows the docs.
		read_docs: #StepDefinition & {
			action:      "read_shipped_docs"
			description: "Read the documentation that shipped with the product"
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "write_brief"},
				]
			}
			publishes: ["shipped_docs"]
		}

		// The brief author has the project in front of it and NOT the mission
		// objective — see the header. It writes what the consumer is told, and
		// the questions they answer afterwards.
		write_brief: #StepDefinition & {
			action:      "inference"
			description: "Write the consumer's orientation and their questionnaire"
			context: required: ["project_manifest", "shipped_docs"]
			prompt_template: {
				template:     "polish_gate/write_brief"
				output:       "parsed"
				context_keys: ["project_listing", "project_docs"]
				input_keys:   ["architecture_run_command"]
			}
			pre_compute: [
				{
					formatter:  "format_project_listing"
					output_key: "project_listing"
					params: source: {$ref: "context.project_manifest"}
				},
				{
					formatter:  "format_project_docs"
					output_key: "project_docs"
					params: source: {$ref: "context.shipped_docs"}
				},
			]
			// MEDIUM: authoring a brief and a domain-specific question set —
			// the planning tier — dev/REASONING_DEPTH_POLICY_2026-08-16.md §(c).
			config: effort:      50
			config: temperature: "t*0.5"
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "split_brief"},
				]
			}
			publishes: ["inference_response"]
		}

		split_brief: #StepDefinition & {
			action:      "split_consumer_brief"
			description: "Separate the consumer's charter (orientation and shipped docs) from the questionnaire"
			context: required: ["inference_response", "shipped_docs"]
			resolver: {
				type: "rule"
				rules: [
					// No usable orientation means there is nothing honest to
					// put in front of a consumer. Book the entry and leave
					// rather than running a session on a broken brief.
					{condition: "result.failed == true", transition: "no_brief"},
					{condition: "true", transition: "consumer_run"},
				]
			}
			publishes: ["consumer_charter", "questionnaire"]
		}

		consumer_run: #StepDefinition & {
			action:      "flow"
			flow:        "consumer_session"
			description: "The consumer uses the product"
			context: required: ["consumer_charter"]
			input_map: {
				execution_persona: {$ref: "context.consumer_charter"}
				working_directory: {$ref: "input.working_directory"}
				// The product's own entry point. NOT effective_smoke_command,
				// which is the piped self-terminating form — a consumer needs
				// the program to stay open in front of them.
				launch_command: {$ref: "input.architecture_run_command", default: "python main.py"}
			}
			on_failed: {
				to:      "prepare_questionnaire"
				because: "a session that broke is asked about like one that ended"
			}
			resolver: {
				type: "rule"
				rules: [
					// Nobody used the product: there is no one to question.
					{condition: "context.get('terminal_failure', '') != ''", transition: "no_terminal"},
					{condition: "true", transition: "prepare_questionnaire"},
				]
			}
			publishes: ["terminal_output", "inference_session_id", "terminal_failure"]
		}

		// ── The questionnaire, one question per turn ──────────────
		// The consumer never sees the list. A visible list gets answered as a
		// single flattened paragraph; served one at a time each answer is
		// considered separately. Canonical queue shape (quality_gate's finding
		// verification), run INSIDE the consumer's session.

		prepare_questionnaire: #StepDefinition & {
			action:      "prepare_questionnaire"
			description: "Build the question queue"
			context: required: ["questionnaire"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.has_next == true", transition: "ask_question"},
					{condition: "true", transition: "summarize_experience"},
				]
			}
			publishes: ["question_queue", "questionnaire_answers"]
			may_publish: {
				question_current: "the brief asks no questions"
			}
		}

		ask_question: #StepDefinition & {
			action:      "inference"
			description: "Put one question to the consumer, in their own session"
			context: {
				required: ["question_current"]
				// Declaring the session id is what routes this through
				// session_inference — the consumer's whole run, and the
				// reasoning behind it, is already in this KV.
				optional: ["inference_session_id"]
			}
			// A prose TURN, so an empty answer is never recorded as the
			// person's: it is taken back (rewind_on_retry) and asked again.
			// Loop 2 of qwen3.8's open polish arm (2026-12-21): this turn's
			// fifth answer generated 585 tokens and ended inside its unclosed
			// think, the answer came back "", and the report recorded "(no
			// answer given)" while the failed turn stayed in the session.
			turn: #Turn & {
				response_shape: "prose"
				sections: [
					{type: "instruction", template: "polish_gate/ask_question", required: true},
					{type: "envelope",
						absent_means: "a prose answer has no format to state, so the renderer adds no envelope"},
				]
				response: {}
				transitions: {
					default: "record_answer"
					// Every attempt empty: recorded as no answer, and the
					// questionnaire goes on.
					no_answer: "record_answer"
				}
				// MEDIUM (2026-08-16): a substantive account of an experience, not a menu
				// pick — dev/REASONING_DEPTH_POLICY_2026-08-16.md §(f).
				// EFFORT 10 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md): recall in
				// the consumer's own voice, once per question; the pipeline's judgement
				// happens later (conclude, triage_findings). Deep thinking pulls a user's
				// account toward a reviewer's (policy §(g)).
				config: effort:      10
				config: temperature: "t*1.0"
				retries:         3
				rewind_on_retry: true
			}
			publishes: ["inference_response"]
		}

		record_answer: #StepDefinition & {
			action:      "record_answer"
			description: "Store the answer and advance the queue"
			context: {
				required: ["question_queue", "inference_response", "questionnaire_answers"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.has_next == true", transition: "ask_question"},
					{condition: "true", transition: "summarize_experience"},
				]
			}
			publishes: ["question_queue", "questionnaire_answers"]
			may_publish: {
				question_current: "that was the last question"
			}
		}

		// Also inside the consumer's session: this is a look back over what
		// they did and thought, not a re-read of the transcript.
		//
		// A prose TURN, so an empty reflection is taken back and asked again,
		// never handed to conclude and triage as the person's (loop 2 of
		// qwen3.8's open polish arm, 2026-12-21: 603 tokens, all of them
		// reasoning, the turn ended on the model's own stop token inside its
		// unclosed think, and experience_summary was saved empty).
		summarize_experience: #StepDefinition & {
			action:      "inference"
			description: "The consumer reflects on the whole experience"
			context: optional: ["inference_session_id"]
			turn: #Turn & {
				response_shape: "prose"
				sections: [
					{type: "instruction", template: "polish_gate/summarize_experience", required: true},
					{type: "envelope",
						absent_means: "a prose answer has no format to state, so the renderer adds no envelope"},
				]
				response: {}
				transitions: {
					default: "end_session"
					// Every attempt empty: experience_summary is "", and conclude
					// reads the answers alone.
					no_answer: "end_session"
				}
				// MEDIUM: reflection — dev/REASONING_DEPTH_POLICY_2026-08-16.md §(f).
				config: effort:      50
				config: temperature: "t*0.5"
				retries:         3
				rewind_on_retry: true
			}
			publishes: ["experience_summary"]
		}

		end_session: #StepDefinition & _templates.close_session & {
			// end_inference_session reads this, and the step context is a
			// FILTER — undeclared it would be invisible, not defaulted, and the
			// consumer's session would leak for the rest of the process.
			context: optional: ["inference_session_id"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "conclude"},
				]
			}
		}

		// The one step that speaks to the pipeline rather than as the consumer.
		// Stateless on purpose: it reads the record they left, and should not
		// inherit the voice that produced it.
		conclude: #StepDefinition & {
			action:      "inference"
			description: "Turn the consumer's experience into goals"
			context: {
				required: ["questionnaire_answers", "experience_summary"]
			}
			prompt_template: {
				template:     "polish_gate/conclude"
				output:       "parsed"
				context_keys: ["questionnaire_report", "experience_summary"]
				input_keys: []
			}
			pre_compute: [
				{
					formatter:  "format_questionnaire_report"
					output_key: "questionnaire_report"
					params: source: {$ref: "context.questionnaire_answers"}
				},
			]
			// HIGH: a verdict step whose output becomes work items. A wrong
			// finding here spends repair cycles on something no user asked for
			// — dev/REASONING_DEPTH_POLICY_2026-08-16.md §(f), consequence of error.
			config: effort:      75
			config: temperature: "t*0.3"
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "triage_findings"},
				]
			}
			publishes: ["polish_findings"]
		}

		// THE FIRST PROJECT-AWARE STEP IN THIS FLOW. Everything above is blind
		// on purpose — the consumer must not reason about the code, and the
		// brief author must not see the mission objective. That protection is
		// spent by now: the session is closed and the consumer is gone. What
		// remains is a pipeline question (how does each complaint enter the
		// work queue), and answering it blind is what produced goals phrased
		// as complaints and consumed as specifications.
		//
		// It also writes each functional finding's PASS DESCRIPTION (operator,
		// 2026-12-19: "extending the descriptions to the other consumers with
		// appropriate context provided, like the consumer session"). A
		// consumer's complaint has no plan section behind it, so the
		// description is grounded in the session itself: the transcript (what
		// the person typed and what the program printed: the commands and
		// names a tester must use) and the person's own account afterwards
		// (their answers and their reflection: what they expected). The
		// answers are formatted here from questionnaire_answers, the list
		// record_answer keeps.
		//
		// And it is given the shipped documentation (operator, 2026-12-22),
		// by the formatter the brief author and the consumer's charter use:
		// a complaint about not knowing what to type is checked against it,
		// and the docs or the help already answering it make a "docs" route,
		// a change to what the product tells its user, checked by reading.
		triage_findings: #StepDefinition & {
			action:      "inference"
			description: "Route each finding to a direct fix, a documentation remedy or a design pass, with its pass description"
			context: {
				required: ["polish_findings", "project_manifest", "shipped_docs", "questionnaire_answers", "experience_summary"]
				optional: [
					// The consumer's session (consumer_run), their answers
					// (record_answer) and their reflection (summarize_experience).
					"terminal_output",
					// Set by route_findings when it asks again: what was wrong
					// with the previous reply.
					"triage_note",
				]
			}
			prompt_template: {
				template:     "polish_gate/triage"
				output:       "parsed"
				context_keys: [
					"consumer_findings", "existing_architecture", "verified_behaviours", "project_listing",
					"project_docs", "consumer_session", "consumer_answers", "experience_summary",
					"pass_description_rules", "triage_note",
				]
				input_keys: []
			}
			// The transcript is sized to the serving window at render time
			// (agent/context_fit.py): whole beside the rest of the prompt, else
			// its most recent part with a marker, never a character cut. The
			// person's answers and reflection cover what an early cut leaves out.
			fit: {consumer_session: "tail"}
			pre_compute: [
				{
					formatter:  "format_polish_findings"
					output_key: "consumer_findings"
					params: source: {$ref: "context.polish_findings"}
				},
				{
					formatter:  "format_session_tail"
					output_key: "consumer_session"
					params: source: {$ref: "context.terminal_output", default: ""}
				},
				{
					formatter:  "format_questionnaire_report"
					output_key: "consumer_answers"
					params: source: {$ref: "context.questionnaire_answers", default: []}
				},
				// What a pass description is: the text the design derivation and
				// the directive planner share (prompts/goals/pass_description.yaml),
				// drawn here from the person's session read against the design.
				{
					formatter:  "format_pass_description_rules"
					output_key: "pass_description_rules"
					params: {
						basis:  "what the person did and saw in their session and what they said they expected, read against the design: the architecture and the behaviours the product already commits to, all below"
						source: "the design"
					}
				},
				{
					formatter:  "format_existing_architecture"
					output_key: "existing_architecture"
					params: source: {$ref: "input.architecture", default: ""}
				},
				{
					formatter:  "format_polish_verified_behaviors"
					output_key: "verified_behaviours"
					params: source: {$ref: "input.mission_goals", default: ""}
				},
				{
					formatter:  "format_project_listing"
					output_key: "project_listing"
					params: source: {$ref: "context.project_manifest", default: ""}
				},
				{
					formatter:  "format_project_docs"
					output_key: "project_docs"
					params: source: {$ref: "context.shipped_docs", default: {}}
				},
			]
			// HIGH: routing decides whether a finding becomes one goal or a
			// decomposition pass, and a wrong route either strands a compound
			// complaint in the fix loop or spends a replan on a one-line fix —
			// dev/REASONING_DEPTH_POLICY_2026-08-16.md §(f).
			config: effort:      75
			config: temperature: "t*0.3"
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "route_findings"},
				]
			}
			publishes: ["inference_response"]
		}

		// A reply that is almost JSON is read after a named repair; one that
		// cannot be read, or routes none of the person's findings, is asked
		// for again, once, never taken for "nothing found" (loop 3 of the
		// qwen3.8 arm, 2026-12-21: five findings routed in JSON that opened
		// `"findings': [`, discarded whole). Past the re-ask the gate returns
		// triage_failure.
		route_findings: #StepDefinition & {
			action:      "route_polish_findings"
			description: "Parse the triage verdict, asking again for an unusable one"
			context: {
				required: ["inference_response", "polish_findings"]
				optional: ["triage_attempts"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.reask == true", transition: "triage_findings"},
					{condition: "true", transition: "gate_done"},
				]
			}
			publishes: ["triaged_findings", "triage_note", "triage_failure"]
			may_publish: {
				triage_attempts: "the triage settled every finding"
			}
		}

		gate_done: #StepDefinition & _templates.terminal_success

		// No product to use, no usable brief, or no terminal to use it in. The
		// caller books the entry either way — an entry that could not run is
		// still an entry spent, and re-entering on the same broken state would
		// spend the whole budget on it. triage_failure carries the cause, so
		// the harvest never reads it as a consumer who wanted nothing changed.
		_entry_not_run: {
			action:      "polish_entry_not_run"
			terminal:    true
			status:      "failed"
			publishes: ["triage_failure"]
			...
		}
		no_product: #StepDefinition & _entry_not_run & {
			description: "The workspace holds no file to use"
			params: cause: "the workspace scan found no file, so there was no product to use"
		}
		no_brief: #StepDefinition & _entry_not_run & {
			description: "The brief held no orientation for a consumer"
			params: cause: "the consumer brief held no orientation, so nobody was asked to use the product"
		}
		no_terminal: #StepDefinition & _entry_not_run & {
			description: "The consumer's terminal did not start"
			context: required: ["terminal_failure"]
			params: cause: {$ref: "context.terminal_failure"}
		}
	}

	entry: "scan_project"
}
