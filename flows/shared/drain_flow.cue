// drain_flow.cue — the single-batch drain flow, one definition.
//
// A worker-pool lane runs its drain flow once per round: one action claims
// and works one batch and publishes a summary dict, which the flow returns.
// An instance sets `flow`, `description`, `lane` (its lane shape,
// flows/shared/flow.cue #Lane) and:
//   _action   the batch action
//   _summary  the context key the action publishes and the flow returns
//   _what     the drain step's description
//   _done     the done step's description
// A balanced lane (lane.balanced) also returns `work_units`, the summary's
// own `work_units` field: the round's work in the balancer's unit.

package ouroboros

_drain_flow: {
	_action:  string
	_summary: string
	_what:    string
	_done:    string

	version:      1
	context_tier: "session_task"
	lane:         #Lane
	returns: (_summary): {type: "dict", from: "context.\(_summary)"}
	ends: success: returns: [_summary]
	if lane.balanced {
		returns: work_units: {type: "int", from: "context.\(_summary).work_units"}
		ends: success: may_return: work_units: "the round stood down"
	}

	input: {
		required: ["working_directory"]
		optional: []
	}

	steps: {
		drain: #StepDefinition & {
			action:      _action
			description: _what
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "done"},
				]
			}
			publishes: [_summary]
		}

		done: #StepDefinition & {
			action:      "noop"
			description: _done
			context: required: [_summary]
			terminal: true
			status:   "success"
		}
	}

	entry: "drain"
}
