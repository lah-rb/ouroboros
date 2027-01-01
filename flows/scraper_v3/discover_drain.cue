// discover_drain.cue — the discover LANE (flat scraper, 2026-10-10).
//
// One unit = one discovery round for one charter's aspect, chosen by
// discover_lane_select: a charter below its minimum first, then the one
// searched least lately among the thinnest; dry and claimed aspects are
// skipped. The round itself is discover_round, run as a sub-flow with the
// chosen aspect as its input, and the unit ends by booking the round in
// the lane-owned discovery state (agent/intake_control.py), whose dry
// streaks and daily count feed the intake signals. A round that failed is
// released, never booked as dry.
// BRANCH-SAFE: databank and workspace-file writes only, no mission mutation.

package ouroboros

discover_drain: #FlowDefinition & {
	flow:    "discover_drain"
	version: 1
	description: """
		One discovery round for the charter the milestones most need,
		merged into the databank and booked in the discovery state.
		"""

	lane: {
		drain:           "discover"
		pool:            "network"
		local_backoff_s: 300
		intake:          true
	}

	context_tier: "session_task"
	returns: {
		discover_summary: {type: "dict", from: "context.discover_summary"}
	}
	ends: {
		success: {
			may_return: {
				discover_summary: "no round was due"
			}
		}
	}

	input: {
		required: ["working_directory"]
		optional: []
	}

	defaults: config: temperature: "t*0.5"

	steps: {

		load_mission: #StepDefinition & _templates.load_mission_or_stop & {
			_next:       "select"
			description: "Load mission (the research plan's aspects)"
		}

		no_mission: #StepDefinition & _templates.no_mission

		select: #StepDefinition & {
			action:      "discover_lane_select"
			description: "Pick the charter aspect this round searches for"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.selected == true", transition: "round"},
					{condition: "true", transition: "done"},
				]
			}
			may_publish: {
				discover_target: "no aspect is left to search for now"
			}
		}

		round: #StepDefinition & {
			action:      "flow"
			description: "Run the round for the chosen aspect"
			flow:        "discover_round"
			context: required: ["discover_target"]
			input_map: {
				aspect_name:        {$ref: "context.discover_target.aspect_name"}
				aspect_description: {$ref: "context.discover_target.aspect_description", default: ""}
				seed_queries:       {$ref: "context.discover_target.seed_queries", default: []}
				coverage_target:    {$ref: "context.discover_target.coverage_target", default: 10}
				have_count:         {$ref: "context.discover_target.have_count", default: 0}
				corpus_languages:   {$ref: "context.discover_target.corpus_languages", default: []}
				working_directory:  {$ref: "input.working_directory"}
			}
			on_failed: {
				to:      "record"
				because: "the round is given back unbooked, so the aspect is searched again"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "record"},
				]
			}
			publishes: ["discovery_stats"]
		}

		record: #StepDefinition & {
			action:      "discover_lane_record"
			description: "Book the round (or release a failed one); free the aspect"
			context: {
				required: ["discover_target"]
				optional: ["discovery_stats"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "done"},
				]
			}
			may_publish: {
				discover_summary: "no round was searched, or it failed before it was booked"
			}
		}

		done: #StepDefinition & {
			action:      "noop"
			description: "Discovery unit complete"
			context: optional: ["discover_summary"]
			terminal: true
			status:   "success"
		}
	}

	entry: "load_mission"
}
