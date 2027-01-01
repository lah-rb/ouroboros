// diagnose_issue.cue — Trace-and-conclude investigation (v12)
//
// Single action vocabulary, single session, uniform turn shape:
//
//   investigate (menu_compound)
//     ├─ trace <file:symbol>  → inject body + call sites → loop back
//     └─ conclude  → conclude → systemic_scan → author_test → diagnosis
//
// v13 adds the author-test arm: on a repair round the still-open session
// writes a regression test for the goal and keeps it ONLY if it probes red
// against the still-broken code (the one moment a negative control exists).
// It has a single exit to end_session — it can never block the fix.
//
// v12 adds systemic_scan: an optional one-turn pass after conclude that widens
// the diagnosis by PATTERN (sibling symbols sharing the same defect class),
// complementing conclude's causal/vertical widening. See the step's comment.
//
// v11 (dense) strips v10's defensive scaffolding — the advisory (α) gate, the
// hallucination filter, and the conclude-bounce budget extension. Those were
// largely compensating for response-parsing fragility (multi-JSON, fenced
// trailing-content) since hardened in parse_llm_json; the (α) gate itself ran
// >80% false-positive and false-dropped real traced symbols. v11 trusts the
// model + the trace evidence in the KV cache + robust parsing, and surfaces the
// traced-symbol list to the conclude turn as a positive prompt aid (so it names
// a concrete target + co-dependent symbols) rather than a rejection oracle.
//
// Design rationale (v10 replacing v9):
//
//   v9 was a three-phase guided flow (pick_file → pick_action →
//   execute_traces). The 7e7 run walkthrough exposed several failure
//   modes compounding at once:
//     • pick_file's conversational seed caused "I'm ready to help"
//       responses that exhausted retries, falling back to the first
//       file alphabetically (wrong file from turn 1)
//     • Terminal output rendered twice (seed + turn body)
//     • Two competing persona blocks per turn
//     • Stale note leakage via file_context.relevant_notes
//     • Model emitting multi-JSON responses (stream of choices)
//
//   v10 narrows to one prompt shape — every turn asks the same
//   question with accumulated evidence in the KV cache. File selection
//   is folded into the trace arg (symbol_ref is "file.py:symbol").
//   No pick_file, no fallback-to-default-file, no examine_another_file.
//
//   Correction injections on malformed/unknown symbol refs let the
//   model recover without burning turn budget. Budget cap (10 turns)
//   is a noop + rule resolver that routes to conclude.
//
//   Seed sections (Goal / What happened / What crashed / Transcript /
//   Project / Prior attempts) are built by start_diagnosis_session
//   from the dispatch inputs. No conversational framing, no behavioral
//   rules — the persona (rendered by investigate) carries those.

package ouroboros

diagnose_issue: #FlowDefinition & {
	flow:    "diagnose_issue"
	role:    "diagnose"
	version: 13
	description: """
		Trace-and-conclude investigation. Opens a memoryful session,
		seeds it with goal + test result + transcript + project + prior
		attempts, then loops on a single compound menu (trace a symbol,
		or conclude). Each trace injects cross-file evidence into the
		session's KV cache. Model decides when it has enough signal to
		conclude; otherwise the flow auto-concludes after 8 turns.
		"""

	context_tier: "flow_directive"

	// THE SESSION'S ONE ENGINE GUARD, stated once. Every lap in the
	// session — a trace, a correction, a re-asked conclusion, a trace by
	// the test author — counts toward it; check_budget and author_budget
	// both read it, so the two loops cannot drift apart.
	_engine_guard: "context.investigation_turn + context.get('trace_corrections', 0) >= 55"
	returns: {
		root_cause:        {type: "string", from: "context.diagnosis.root_cause", optional: true}
		fix_task_created:  {type: "bool",   from: "context.fix_task_created",     optional: true}
		directive_report:  {type: "dict",   from: "context.directive_report",     optional: true}
	}

	projections: {
		file_context: _projections.file_context
	}

	input: {
		required: ["mission_id", "goal_id", "flow_directive", "working_directory"]
		optional: [
			"goal_description",
			"target_file_path",
			"error_description",
			"error_output",
			"what_happened",
			"error_headline",
			"file_context",
			"failed_attempts_context",
		]
	}

	defaults: config: temperature: "t*0.4"

	steps: {

		// ══════════════════════════════════════════════════════════
		// Phase -1: Stuck-goal external search (ops port, one-shot)
		// ══════════════════════════════════════════════════════════
		//
		// When this goal has already looped through diagnose/fix twice
		// without completing, pull in NEW information via the deep_search
		// reflect-and-refine loop before investigating again — the dynamic
		// anti-give-up arm. One-shot per goal (goal.search_findings
		// sentinel); the seed builder surfaces the stored summary on every
		// later diagnose. deep_search self-gates on web_research/exa-key
		// (empty summary → sentinel), so hermetic runs stay hermetic.

		// Stuck-goal ESCALATION (operator, 2026-08-07). The deep_search web
		// hop this replaces queried the goal's fictional nouns verbatim (the
		// Persona 3 safari); the full escalate flow was the original intent:
		// a bounded read/run/write REACT loop over the actual repo, with the
		// boss consult FORCED on the goal's third escalation. Fires at 2
		// failed attempts and re-fires every 2 more (gate action owns the
		// cadence + the goal's escalation_count).
		search_gate: #StepDefinition & {
			action:      "goal_search_gate"
			description: "Gate the stuck-goal escalation (every 2 failed attempts; boss on the 3rd)"
			context: optional: ["error_headline"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.should_search == true", transition: "do_escalate"},
					{condition: "true", transition: "start_session"},
				]
			}
			// escalation_prior: the goal's counters before this gate booked the
			// escalation — restored by store_search_findings when the escalation
			// never started (§11.1).
			may_publish: {
				mission: "nothing was changed on the mission"
				search_brief: "no escalation is due"
				escalation_prior: "no escalation is due"
				expected_outcome: "no escalation is due"
				force_consult: "no escalation is due"
			}
		}

		do_escalate: #StepDefinition & {
			action:      "flow"
			description: "Run the full escalation loop on the stuck goal (read/run/write/consult)"
			flow:        "escalate"
			context: required: ["search_brief", "expected_outcome", "force_consult"]
			input_map: {
				failure_evidence: {$ref: "context.search_brief"}
				expected_outcome: {$ref: "context.expected_outcome", default: "The goal's behaviour is observable in a test session."}
				invoking_flow:    "diagnose_issue (stuck goal)"
				force_consult:    {$ref: "context.force_consult", default: false}
			}
			on_failed: {
				to:      "store_search_findings"
				because: "the diagnosis starts without an escalation's findings"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "store_search_findings"}]
			}
			// escalate also returns files_changed; deliberately NOT declared —
			// nothing in diagnose consumes it (the escalation's edits show up
			// in the traced code itself), and an unconsumed publish is lint
			// noise. The summary is the contract.
			publishes: ["escalation_started"]
			may_publish: {
				escalation_summary: "the escalation never started"
			}
		}

		store_search_findings: #StepDefinition & {
			action:      "store_goal_search_findings"
			description: "Store the escalation summary on the goal (freshest wins)"
			context: {
				required: ["mission", "escalation_prior"]
				optional: ["escalation_summary", "escalation_started"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "start_session"}]
			}
			may_publish: {
				mission: "nothing was changed on the mission"
			}
		}

		// ══════════════════════════════════════════════════════════
		// Phase 0: Start memoryful session, seed with facts
		// ══════════════════════════════════════════════════════════

		start_session: #StepDefinition & {
			action:      "start_diagnosis_session"
			description: "Open session; inject Goal / What happened / What crashed / Transcript / Project / Prior attempts"
			context: {
				required: ["flow_directive", "file_context"]
				optional: [
					"goal_description",
					"error_output", "error_description",
					"what_happened", "error_headline",
					"failed_attempts_context",
				]
			}
			on_failed: {
				to:      "compile_report_failure"
				because: "no session opens, and the report says nothing was diagnosed"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.session_started == true", transition: "investigate"},
					{condition: "true", transition: "compile_report_failure"},
				]
			}
			// traced_symbols mirrors investigation_turn: seed it here so the
			// initial [] is in the accumulator from turn 0, the gate reads a
			// real (growing) list, and the conclude recap shows the full trail.
			publishes: ["diagnosis_session_id", "inference_session_id", "investigation_turn", "traced_symbols", "unresolved_symbols"]
		}

		// ══════════════════════════════════════════════════════════
		// Investigate turn — menu_compound with trace / conclude
		// ══════════════════════════════════════════════════════════
		//
		// Every turn has the same shape. Role + per-turn instruction
		// + options + envelope. Session seed (facts) is prepended via
		// injection on turn 0; trace evidence is prepended via
		// injection on subsequent turns. KV cache carries the history
		// naturally, so no explicit turn-log rendering here.
		//
		// ``trace`` takes ``symbol_ref`` as a single compound arg
		// formatted ``file.py:symbol`` (e.g.
		// ``engine.py:GameEngine._handle_move``). The runtime publishes
		// the arg at ``investigation_choice_arg`` per the standard
		// compound-menu convention. See _tool_run_command's docblock
		// in diagnosis_session_actions.py for the naming rule.
		//
		// ``conclude`` CARRIES THE DIAGNOSIS INLINE (2026-08-19, operator:
		// one menu shape per session). The same JSON object holds the
		// choice AND the diagnosis fields — there is no separate
		// diagnosis vocabulary for the model to drift into. The runtime
		// menu parse extracts only "choice"; the full object rides the
		// step's publishes (investigation_response) into conclude, which
		// short-circuits its own inference when the payload is usable.
		// WHY: the 08-19 gpt-oss run lost ~7 repair laps because the
		// model answered the OLD separate conclude turn in the menu
		// vocabulary ({"choice":"trace",...} recorded as root_cause) —
		// the 779 menu-confusion class. One shape ends the class.
		//
		// Safety fallbacks route ambiguous / no-answer responses to
		// conclude rather than escalating to failure, so the
		// investigation can still produce SOMETHING from the evidence
		// already accumulated.

		investigate: #StepDefinition & {
			action:      "inference"
			description: "Trace another symbol or conclude — single compound menu, loops until budget or conclude"
			context: {
				required: ["diagnosis_session_id", "investigation_turn", "file_context"]
			}
			turn: #Turn & {
				response_shape: "menu_compound"
				sections: [
					{type: "role", template:        "personas/diagnose_issue", required: true},
					{type: "instruction", template: "diagnose_issue/investigate_instruction", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					options: {
						trace: #MenuOption & {
							key:         "trace"
							description: "Read a symbol's body and every place it's called from"
							arg: {
								name:        "symbol_ref"
								description: "file:symbol — e.g. engine.py:GameEngine._handle_move; for a data file, file:/pointer — e.g. data.json:/entries/3"
							}
						}
						conclude: #MenuOption & {
							key:         "conclude"
							description: "Deliver the diagnosis — the SAME object carries the diagnosis fields (see the format above)"
						}
					}
					publish_selection: "investigation_choice"
				}
				transitions: {
					options: {
						trace:    "execute_trace"
						// All conclude paths route to conclude.
						// Earlier rounds split this into a parallel
						// "compose_diagnosis" step for observability,
						// but the right move was to gate WHAT
						// conclude can emit (see (α) gate inside
						// conclude itself) rather than
						// duplicating the step. Voluntary vs forced
						// distinction is preserved in the action's
						// own observation/telemetry tagging.
						conclude: "conclude"
					}
					// Safety fallbacks — model couldn't answer or
					// retries exhausted. Both route to the same step
					// as voluntary conclude. (α) gate is the layer
					// that distinguishes "real evidence" from "thin
					// session" inside conclude.
					default:   "conclude"
					no_answer: "conclude"
				}
				// MEDIUM (operator, 2026-08-22). This step decides what evidence
				// to gather and when the evidence is sufficient — the substantive
				// half of the repair loop, not a mechanical menu pick. It carried
				// NO declaration, and an undeclared level is NOT neutral: on a
				// per_request family resolve_thinking maps requested=None to the
				// family's LOWEST, so gemma-4-31b ran every investigate turn with
				// its think gate CLOSED for a full 2h arm (0 CoT across 14
				// diagnose sessions). See dev/REASONING_DEPTH_POLICY_2026-08-16.md
				// §(f), substantive judgement medium-high.
				//
				// MUST live in the TURN block, not the step. For a turn step the
				// runtime reads turn.config; a step-level `config:` compiles fine
				// and is never read — which is how the first attempt at this fix
				// (19d61d2) shipped inert and had to be caught in a live arm.
				config: effort:      50
				config: temperature: "t*0.3"
				// REPLY LIMIT (operator, 2026-12-14: a menu has a limit unless a
				// long reply is expected, well above the longest one seen): a
				// trace, or conclude with the diagnosis's short fields inline
				// (no file text). 4.7x the longest of 385 recorded replies (7,007
				// tokens; median 369, none cut).
				config: max_tokens: 32768
				retries: 3
			}
			// The full response object (choice + inline diagnosis fields)
			// for conclude to consume — the runtime publishes response
			// text under every listed key.
			publishes: ["investigation_response"]
		}

		// ══════════════════════════════════════════════════════════
		// Execute trace — load file, extract symbols, inject evidence
		// ══════════════════════════════════════════════════════════
		//
		// Reads ``investigation_choice_arg`` (the ``symbol_ref`` the
		// model provided on ``trace``), splits on ``:``, loads the
		// file, extracts symbols, runs trace_function to build the
		// cross-file evidence block, queues it as a session injection
		// for the next investigate turn.
		//
		// Correction paths (malformed ref, file not found, symbol
		// not found) queue a correction injection instead and route
		// back to investigate WITHOUT incrementing investigation_turn.
		// Honest mistakes don't eat budget — we want the model to
		// recover without pressure.

		execute_trace: #StepDefinition & {
			action:      "execute_symbol_trace"
			description: "Trace the named file:symbol; queue evidence; route back (no budget cost on correction)"
			context: {
				required: ["diagnosis_session_id", "investigation_choice_arg", "investigation_turn", "traced_symbols", "unresolved_symbols", "file_context", "working_directory"]
				optional: [
					// traced_symbols MUST be declared here, not just in
					// conclude — the runtime filters each step's readable
					// context to its declared keys (build_step_input). The
					// action writes it back every turn, but without this
					// declaration it's filtered out of execute_trace's view,
					// so the identical-symbol gate read a perpetually-empty
					// list and never fired (and the list never accumulated
					// past one entry, degrading the conclude recap too).
					// SAME contract for the failed-trace counter: the action
					// increments it on every correction and check_budget's
					// crash guard counts it. Without this declaration the
					// action reads 0 every turn, the guard never sees the
					// correction laps, and an invalid-target loop runs to the
					// max-step crash.
					// Names the project does not define (§20.1): refused on a
					// repeat, never entered into traced_symbols.
					"trace_corrections",
				]
			}
			resolver: {
				type: "rule"
				rules: [
					// Every lap — a trace or a correction — passes the
					// crash guard. A correction spends no investigation
					// (investigation_turn is unchanged) but is counted there.
					{condition: "true", transition: "check_budget"},
				]
			}
			may_publish: {
				trace_corrections: "the trace was accepted"
				unresolved_symbols: "every name asked for was found"
				traced_symbols: "nothing new was traced"
				investigation_turn: "a refused trace does not use up a turn"
			}
		}

		// ══════════════════════════════════════════════════════════
		// Budget check — noop with rule resolver
		// ══════════════════════════════════════════════════════════
		//
		// Cheap deterministic gate after every trace lap. Not a
		// judgment cap (see the rule below): an engine-crash guard
		// that counts successful traces (investigation_turn) and
		// corrections (trace_corrections) together, since both are
		// laps against the 200-step sub-flow ceiling.

		check_budget: #StepDefinition & {
			action:      "noop"
			description: "Route back to investigate or auto-conclude if budget exhausted"
			context: {
				required: ["investigation_turn"]
				optional: ["trace_corrections"]
			}
			resolver: {
				type: "rule"
				rules: [
					// UNCAPPED as judgment (operator, 2026-08-19): a model
					// that cannot decide when its investigation is done
					// should not be run by Ouroboros — the old cap (10)
					// forced conclusions on models mid-thought and fed the
					// menu-vocabulary-at-conclude failure. The bound below
					// is an ENGINE-CRASH GUARD only, sized under the
					// 200-step sub-flow ceiling (~3 steps per trace lap;
					// see d48de69 for the run_session version of this
					// lesson) so a pathological loop parks with a report
					// instead of dying as a failed sub-flow. Corrections
					// count here too (2026-09-26, replacing their own cap
					// of 8): a lap is a lap.
					{condition: _engine_guard, transition: "conclude"},
					{condition: "true", transition:                  "investigate"},
				]
			}
		}

		// ══════════════════════════════════════════════════════════
		// Conclude — final inference, produces the diagnosis JSON
		// ══════════════════════════════════════════════════════════
		//
		// Not gated behind retries here — we route directly from
		// investigate (conclude option), from check_budget (cap hit),
		// or from investigate's fallback (parse exhausted). The action
		// runs one last CONCLUDE_PROMPT inference with the accumulated
		// session history, parses the JSON, publishes
		// hypotheses / diagnosis_text / error_analysis / recommended_flow
		// for compile_diagnosis downstream.

		// ══════════════════════════════════════════════════════════
		// Conclude — final inference over the accumulated evidence
		// ══════════════════════════════════════════════════════════
		//
		// Three paths reach this step:
		//   1. Voluntary — model picked `conclude` from investigate
		//   2. Budget — check_budget hit the turn cap
		//   3. No-answer — investigate's retries exhausted
		//
		// The action runs one CONCLUDE_PROMPT inference over the
		// accumulated session history (the traced symbols' bodies and
		// call sites live in the KV cache), parses the flat diagnosis
		// schema, and publishes the structured fields for the
		// dispatcher. v11 removed the (α) gate and hallucination filter
		// — the traced-symbol list is surfaced to the prompt as a
		// positive aid (name a concrete target + co-dependent symbols)
		// rather than validated against.

		conclude: #StepDefinition & {
			action:      "conclude_diagnosis"
			description: "Run CONCLUDE_PROMPT over the session evidence; publish the structured diagnosis"
			context: {
				// investigation_response: the investigate turn's full response
				// object. When it carries choice=="conclude" with usable
				// diagnosis fields, the action records THAT payload and skips
				// its own CONCLUDE_PROMPT inference — the fallback prompt now
				// fires only when the model failed to speak the one vocabulary
				// (no_answer / crash-guard paths).
				// unresolved_symbols: §20.1, persisted onto the goal as
				// diagnosis_unresolved.
				required: ["diagnosis_session_id", "investigation_turn", "traced_symbols", "unresolved_symbols", "investigation_response"]
				optional: [
					// §16.6/§20.2: the names this session's conclusions were
					// already refuted for — a missing symbol named twice ends
					// the round; a passing test shown once is not shown again.
					"conclusion_refuted",
				]
			}
			resolver: {
				type: "rule"
				rules: [
					// Inline conclude arrived with NO usable fields — a
					// correction injection names the missing keys and the
					// session resumes (uncapped, so the retry is cheap and
					// in-vocabulary).
					// The same missing target named again after being told is not
					// a diagnosis: the round ends failed with the reason
					// (bail_reason), the sweep books it as an attempt and
					// re-diagnoses from the play-test (§11.3).
					{condition: "result.conclusion_rejected == true", transition: "end_session_failure"},
					// The conclusion carried no field at all (its inference
					// failed, or the reply did not parse): not a diagnosis. The
					// round ends failed with the reason (bail_reason).
					{condition: "result.conclusion_empty == true", transition: "end_session_failure"},
					// A refuted conclusion is re-asked THROUGH the budget gate: a
					// re-ask is a lap, bounded by the one engine guard.
					{condition: "result.conclusion_refuted == true", transition: "check_budget"},
					{condition: "result.payload_incomplete == true", transition: "investigate"},
					// Diagnosis ready — widen by pattern before closing.
					{condition: "true", transition: "systemic_scan"},
				]
			}
			may_publish: {
				// Phase A (patch redesign): structured fields from the
				// flattened schema. The dispatcher + downstream flows
				// read these directly instead of re-parsing
				// diagnosis_text.
				// Structured module-fix declaration: the literal module-level
				// line accompanying kind == "module_fix", and what happens to
				// it (add | remove | replace).
				// Not `expected_error`, the exception a retest may accept as
				// PASS: conclude_diagnosis puts it on the goal, and the
				// retest reads it there.
				// Multi-symbol patching (505 round)
				// Retest verdict (2026-08-06): charter steps riding
				// recommended_flow == "retest". LOAD-BEARING — undeclared,
				// _build_step_input filters it out before compile_diagnosis.
				// §16.6/§20.2: what was already refuted; why a rejected
				// conclusion ended the round (read by compile_report_failure);
				// and a test contradiction the model stood by (read by
				// compile_report_done).
				// A refuted target joins the not-in-this-project names (§20.1).
				error_analysis: "the conclusion was sent back to the session, so there is no diagnosis yet"
				diagnosis_text: "the conclusion was sent back to the session, so there is no diagnosis yet"
				recommended_flow: "the diagnosis names no flow: a code edit is the default"
				related_symbols: "the conclusion was sent back to the session, so there is no diagnosis yet"
				hypotheses: "the conclusion was sent back to the session, so there is no diagnosis yet"
				diagnosis_contradiction: "the diagnosis names what the project holds"
				unresolved_symbols: "every name asked for was found"
				target_symbol: "the conclusion was sent back to the session, so there is no diagnosis yet"
				bail_reason: "the round ended with a diagnosis"
				module_statement: "the conclusion was sent back to the session, so there is no diagnosis yet"
				diagnosis_kind: "the conclusion was sent back to the session, so there is no diagnosis yet"
				target_file: "the conclusion was sent back to the session, so there is no diagnosis yet"
				module_operation: "the conclusion was sent back to the session, so there is no diagnosis yet"
				test_guidance: "the conclusion was sent back to the session, so there is no diagnosis yet"
				change_spec: "the conclusion was sent back to the session, so there is no diagnosis yet"
				conclusion_refuted: "the conclusion stands"
				conclusion_rejected: "the conclusion stands"
				diagnosis_confidence: "the conclusion was sent back to the session, so there is no diagnosis yet"
				investigation_turn: "an empty conclusion does not use up a turn"
				root_cause: "the conclusion was sent back to the session, so there is no diagnosis yet"
			}
		}

		// ══════════════════════════════════════════════════════════
		// Systemic scan (v12) — horizontal/pattern widening
		// ══════════════════════════════════════════════════════════
		//
		// Optional one-turn pass AFTER conclude, BEFORE end_session (the
		// session is still open, so the model reasons over the trace
		// evidence + its conclusion in the KV cache). It emulates the dev
		// reflex "is this same bug repeated in sibling symbols?" —
		// horizontal widening that complements conclude's vertical
		// (causal) widening. Confirmed, existence-checked siblings are
		// appended to related_symbols (change_spec generalized to the
		// pattern) so the existing multi-symbol patch fixes the class in
		// one cycle instead of one-per-run. Cheap no-op on local fixes;
		// trace-grounded, not a gate. The model turn runs only when the
		// structural pre-scan finds the pattern at a site outside the
		// target; with no candidates the step records that and moves on.

		systemic_scan: #StepDefinition & {
			action:      "systemic_scan"
			description: "Pattern-widen the diagnosis: append sibling symbols sharing the same defect class"
			context: {
				// root_cause: the faulty access often stands there and not in the
				// change, and the pre-scan looks for what the two name (the
				// operator, 2026-12-31; the step had asked for it in vain).
				required: ["diagnosis_session_id", "root_cause", "working_directory", "target_file", "target_symbol", "related_symbols", "change_spec", "diagnosis_kind"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "author_test_gate"}]
			}
			publishes: ["related_symbols", "change_spec"]
		}

		// ══════════════════════════════════════════════════════════
		// Author test (v13, 2026-08-09) — TDD at the point of repair
		// ══════════════════════════════════════════════════════════
		//
		// Per-goal acceptance checks are derived AFTER a passing session from
		// its transcript alone: session REPLAY, which cannot own its own
		// preconditions. The hy3 run produced `test -f save.json` — a file the
		// pre-session transient flush deletes — and the quit goal was
		// re-tested 51 times for a behaviour that never broke.
		//
		// A real test owns its preconditions, and the only moment a NEGATIVE
		// CONTROL exists is right here: the diagnosis is concluded and the code
		// is still broken. So the author arm runs in the SAME session (the
		// traced symbol bodies, call sites and root cause are already in the KV
		// cache — free context the fix dispatch would otherwise have to re-earn)
		// and the candidate is kept only if it probes RED, from a cold
		// workspace, twice, leaving nothing behind.
		//
		// SAFETY INVARIANT — `author_test` has EXACTLY ONE outgoing transition,
		// to `end_session`. No path through this arm can delay, redirect or
		// block the fix dispatch; every internal failure is a pass-through.
		// The graph test pins that single exit.

		author_test_gate: #StepDefinition & {
			action:      "gate_author_test"
			description: "Is this a repair round that can carry an authored regression test?"
			context: {
				required: ["change_spec", "working_directory", "target_file", "target_symbol", "root_cause", "diagnosis_kind"]
				optional: ["recommended_flow"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.should_author == true", transition: "author_prepare"},
					{condition: "true", transition: "end_session"},
				]
			}
			may_publish: {
				author_test_brief: "this round carries no regression test"
			}
		}

		// The author may READ before it writes (FIX_LIST tier_20260924 §1.2).
		// The authoring turn used to be one shot with no way to look anything
		// up: a helper the traced code called had been seen only as a
		// signature, the author guessed what it did ("_clean_target doesn't
		// lower. So target in name true"), and the test asserted the guess —
		// red before the fix and red after it, at the same line, vetoing a
		// working feature for three rounds. Same menu as the investigation:
		// trace a symbol, or go on and write.
		//
		// The arm's invariant holds: every exit of these three steps leads to
		// author_test (a mute model goes straight there), and the loop is
		// bounded by the session's one engine guard.
		author_prepare: #StepDefinition & {
			action:      "inference"
			description: "Before writing the regression test: trace what it needs, or write"
			context: {
				required: ["diagnosis_session_id", "investigation_turn"]
			}
			turn: #Turn & {
				response_shape: "menu_compound"
				sections: [
					{type: "role", template:        "personas/diagnose_issue", required: true},
					{type: "instruction", template: "diagnose_issue/author_prepare_instruction", required: true},
					{type: "options", required: true},
					{type: "envelope", required: true},
				]
				response: {
					options: {
						trace: #MenuOption & {
							key:         "trace"
							description: "Read a symbol's body and every place it's called from"
							arg: {
								name:        "symbol_ref"
								description: "file:symbol — e.g. parser.py:CommandParser._normalize"
							}
						}
						write: #MenuOption & {
							key:         "write"
							description: "I have read what the test needs — ask me for the test"
						}
					}
					// The SAME selection key as investigate, so execute_symbol_trace
					// reads its argument from the same place.
					publish_selection: "investigation_choice"
				}
				transitions: {
					options: {
						trace: "author_trace"
						write: "author_test"
					}
					default:   "author_test"
					no_answer: "author_test"
				}
				// EFFORT 10: which symbol to read, or go on — a menu pick.
				config: effort:      10
				config: temperature: "t*0.3"
				// REPLY LIMIT (operator, 2026-12-14: a menu has a limit unless a
				// long reply is expected, well above the longest one seen): a key
				// and one symbol ref at effort 10, 4.6x the longest reply of such
				// menus (1,771 tokens, rewrite offer_context_menu, 362 replies).
				// None recorded for this turn.
				config: max_tokens: 8192
				retries: 2
			}
		}

		author_trace: #StepDefinition & {
			action:      "execute_symbol_trace"
			description: "Trace the symbol the test author asked for; queue its body for the next turn"
			context: {
				required: ["diagnosis_session_id", "investigation_choice_arg", "investigation_turn", "traced_symbols", "unresolved_symbols", "file_context", "working_directory"]
				optional: [
					"trace_corrections",
				]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "author_budget"}]
			}
			may_publish: {
				trace_corrections: "the trace was accepted"
				unresolved_symbols: "every name asked for was found"
				traced_symbols: "nothing new was traced"
				investigation_turn: "a refused trace does not use up a turn"
			}
		}

		author_budget: #StepDefinition & {
			action:      "noop"
			description: "Back to the author's menu, or on to the test at the engine guard"
			context: {
				required: ["investigation_turn"]
				optional: ["trace_corrections"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: _engine_guard, transition: "author_test"},
					{condition: "true", transition:       "author_prepare"},
				]
			}
		}

		author_test: #StepDefinition & {
			action:      "author_regression_test"
			description: "Author a regression test for this goal; keep it only if it probes RED from a cold workspace"
			context: {
				required: ["diagnosis_session_id", "author_test_brief", "working_directory"]
			}
			resolver: {
				type: "rule"
				// ONE exit — see the invariant above. Never conditional.
				rules: [{condition: "true", transition: "end_session"}]
			}
			// Deliberately publishes NOTHING. In particular not files_changed:
			// the arm must not arm mission.regression_dirty (a test file is not
			// a product edit) and must not perturb the diagnosis the dispatcher
			// is about to act on. The authored test is persisted straight onto
			// the goal.
			publishes: []
		}

		// ══════════════════════════════════════════════════════════
		// End session + compile diagnosis + tail-call (all unchanged)
		// ══════════════════════════════════════════════════════════

		end_session: #StepDefinition & _templates.close_session & {
			_next:       "compile_diagnosis"
			description: "Close the diagnosis session after conclude"
			context: required: ["inference_session_id"]
		}

		end_session_failure: #StepDefinition & _templates.close_session & {
			_next:       "compile_report_failure"
			description: "Close session on failure path"
			context: required: ["inference_session_id"]
		}

		compile_diagnosis: #StepDefinition & {
			action:      "compile_diagnosis"
			description: "Assemble structured diagnosis"
			context: {
				required: ["hypotheses", "change_spec", "related_symbols", "error_analysis", "diagnosis_text", "target_file", "target_symbol", "diagnosis_kind", "diagnosis_confidence", "root_cause", "module_statement", "module_operation", "test_guidance"]
				optional: ["error_description", "recommended_flow"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "create_fix_task"}]
			}
			publishes: ["diagnosis"]
		}

		create_fix_task: #StepDefinition & {
			action:      "create_fix_task_from_diagnosis"
			description: "Create a follow-up fix task from the diagnosis"
			context: {
				required: ["diagnosis", "error_analysis"]
				optional: ["target_file_path"]
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "compile_report_done"}]
			}
			publishes: ["fix_task_created"]
		}

		compile_report_done: #StepDefinition & {
			action:      "compile_directive_report"
			description: "Summarize diagnosis for goal report"
			context: {
				required: ["diagnosis", "fix_task_created", "diagnosis_text"]
				optional: ["diagnosis_contradiction"]
			}
			params: {
				flow_name: "diagnose_issue"
				status:    "diagnosed"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "done"}]
			}
			publishes: ["directive_report"]
		}

		compile_report_failure: #StepDefinition & {
			action:      "compile_directive_report"
			description: "Summarize failed diagnosis for goal report"
			context: optional: ["diagnosis_text", "bail_reason", "conclusion_rejected", "target_file", "target_symbol"]
			params: {
				flow_name: "diagnose_issue"
				status:    "failed"
			}
			resolver: {
				type: "rule"
				rules: [{condition: "true", transition: "failed"}]
			}
			publishes: ["directive_report"]
		}

		// `status` is what a parent that runs this flow as a sub-flow
		// (file_ops' escalate_diagnose) reads as result.status; without it
		// a tail-call step returns "tail_call" whichever way it ended.
		done: #StepDefinition & _templates.return_to_director & {
			description: "Diagnosis complete — fix task created"
			context: required: ["directive_report"]
			status: "diagnosed"
			tail_call: input_map: last_status: "diagnosed"
		}

		failed: #StepDefinition & _templates.return_to_director & {
			description: "Diagnosis failed"
			context: required: ["directive_report"]
			status: "failed"
			tail_call: input_map: last_status: "failed"
		}
	}

	entry: "search_gate"
}
