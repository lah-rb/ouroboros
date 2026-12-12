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

package ouroboros

_drain_flow: {
	_action:  string
	_summary: string
	_what:    string
	_done:    string

	version:      1
	context_tier: "session_task"
	returns: (_summary): {type: "dict", from: "context.\(_summary)", optional: true}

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
			context: optional: [_summary]
			terminal: true
			status:   "success"
		}
	}

	entry: "drain"
}
