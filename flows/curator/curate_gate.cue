// curate_gate.cue — Curation Completion Gate (v1)
//
// Fully DERIVED verdict: pass iff every extracted record is terminal
// for BOTH passes (figtext done/failed/no-figures; review denied /
// review_failed / accepted+packed / accepted+pack_failed), AND the
// merged corpus.json builds with a consistent key registry. A failure
// hands curate_control the pending list, and it reopens the corpus goals;
// with nothing pending it hands back the reason the corpus cannot be
// built, and the controller parks the mission with it: no sweep holds
// work that would change the answer.

package ouroboros

curate_gate: #FlowDefinition & {
	flow:    "curate_gate"
	version: 1
	description: """
		Deterministic curation gate: every extracted paper terminal,
		corpus.json built. The dataset + key registry are the next
		stage's input contract; zero silent inclusions by construction.
		"""

	context_tier: "session_task"
	returns: {
		pending_curation: {type: "list", from: "context.pending_curation"}
		gate_failure_reason: {type: "string", from: "context.gate_failure_reason"}
	}
	ends: {
		success: returns: ["pending_curation"]
		rejected: {
			returns: ["pending_curation"]
			may_return: {
				gate_failure_reason: "papers are pending"
			}
		}
	}

	input: {
		required: ["mission_id", "working_directory"]
		optional: []
	}

	defaults: config: temperature: "t*0.5"

	steps: {

		check: #StepDefinition & {
			action:      "check_curation_complete"
			description: "Every extracted record terminal for both passes?"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.gate_passed == true", transition: "build_corpus"},
					{condition: "true", transition: "gate_fail"},
				]
			}
			publishes: ["pending_curation"]
		}

		build_corpus: #StepDefinition & {
			action:      "build_corpus_dataset"
			description: "Merge accepted envelopes + registry into corpus.json"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.built == true", transition: "gate_pass"},
					{condition: "true", transition: "gate_fail"},
				]
			}
			may_publish: {
				gate_failure_reason: "the corpus was built"
			}
		}

		gate_pass: #StepDefinition & {
			action:      "noop"
			description: "Curation complete — corpus dataset ready"
			terminal:    true
			status:      "success"
		}

		gate_fail: #StepDefinition & {
			action:      "noop"
			description: "Papers pending (the controller reopens) or corpus inconsistent (it parks)"
			terminal:    true
			status:      "rejected"
		}
	}

	entry: "check"
}
