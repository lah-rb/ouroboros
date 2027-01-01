// research_control_v3.cue — the FLAT scraper controller (operator, 2026-10-10).
//
// WHY. research_control_v2 walked a phase ladder (plan → discovery → catalog →
// gate) built before streams, lanes and the balancer. By October it strangled
// its own lanes: cataloguing ran only in a phase the mission had left, so the
// citation lane's 433 candidates sat untouched for two months; milestones went
// blind outside the gate phase; search could restart only after every queue
// drained. Here intake is LANES (discover, catalog, recover, biblio) like every
// other drain, and the controller only supervises:
//   plan      bootstrap once: research plan (plan_research), as in v2
//   supervise every cycle: milestone goals + measures, the intake lanes held at
//             the pipeline's steady state (agent/intake_control.py), and the
//             completion admission -- every milestone met and nothing owed
//   gate      the research gate's tag-grounding audit, then completion
// It never dispatches discovery or catalog work itself.

package ouroboros

research_control_v3: #FlowDefinition & {
	flow:    "research_control_v3"
	version: 1
	description: """
		Flat scraper controller: supervises milestones and the intake lanes
		every cycle; completes through the research gate once every corpus
		milestone is met and nothing is owed downstream.
		"""

	context_tier: "project_goal"
	returns: {
		final_status: {type: "string", from: "context.mission.status", optional: true}
	}

	input: {
		required: ["mission_id"]
		optional: ["last_result", "last_status", "last_goal_id"]
	}

	defaults: config: temperature: "t*0.5"

	steps: {

		load_state: #StepDefinition & _templates.load_mission & {
			description: "Load mission state and event queue"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.mission.status == 'active'", transition: "apply_last_result"},
					{condition: "result.mission.status == 'paused'", transition: "idle"},
					{condition: "result.mission.status == 'completed'", transition: "completed"},
					{condition: "true", transition: "aborted"},
				]
			}
			publishes: ["mission", "events"]
		}

		apply_last_result: #StepDefinition & {
			action:      "attach_directive_report"
			description: "Attach a returning flow's directive report"
			context: {
				required: ["mission", "events"]
				optional: ["last_result", "last_status", "last_goal_id"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.events_pending == true", transition: "process_events"},
					{condition: "result.needs_plan == true", transition: "dispatch_planning"},
					{condition: "true", transition: "check_phase"},
				]
			}
			publishes: ["mission"]
		}

		process_events: #StepDefinition & _templates.process_events & {_next: "check_phase"}

		check_phase: #StepDefinition & {
			action:      "check_pipeline_phase"
			description: "Plan once; otherwise supervise"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.phase == 'plan'", transition: "dispatch_planning"},
					{condition: "result.phase == 'supervise'", transition: "supervise"},
					{condition: "true", transition: "supervise"},
				]
			}
		}

		dispatch_planning: #StepDefinition & {
			action:      "noop"
			description: "No research plan or goals — dispatch plan_research"
			context: required: ["mission"]
			tail_call: {
				flow: "plan_research"
				input_map: {
					mission_id: {$ref: "input.mission_id"}
				}
			}
		}

		supervise: #StepDefinition & {
			action:      "supervise_corpus"
			description: "Milestones, intake lanes, completion admission"
			context: required: ["mission"]
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.admitted == true", transition: "dispatch_research_gate"},
					{condition: "true", transition: "await_lanes"},
				]
			}
		}

		// The lanes hold the work; the controller yields the loop to them.
		await_lanes: #StepDefinition & {
			action:      "noop"
			description: "Lanes are working — stand down for a cycle"
			tail_call: {
				flow: "research_control_v3"
				input_map: {
					mission_id: {$ref: "input.mission_id"}
				}
				delay: 60
			}
		}

		dispatch_research_gate: #StepDefinition & {
			action:      "flow"
			description: "Research gate: the tag-grounding audit before completion"
			flow:        "research_gate"
			context: required: ["mission"]
			input_map: {
				mission_id:        {$ref: "input.mission_id"}
				working_directory: {$ref: "context.mission.config.working_directory"}
			}
			on_failed: {
				to:      "harvest_findings"
				because: "the gate's findings are filed, and a gate that left none parks the mission"
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.status == 'success'", transition: "completed"},
					// A gate that raised, or ended without results, found
					// nothing out, which is not "no issues".
					{condition: "context.get('gate_results') == None", transition: "gate_blocked"},
					{condition: "true", transition: "harvest_findings"},
				]
			}
			publishes: ["gate_results", "subflow_error"]
		}

		// Ungrounded tags become retags, which the catalog lane takes first;
		// supervision admits the gate again only once nothing is owed.
		harvest_findings: #StepDefinition & {
			action:      "harvest_research_findings"
			description: "Mark retags from the gate's findings"
			context: {
				required: ["mission", "gate_results"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.harvested == true", transition: "await_lanes"},
					// A failed gate never finalizes: with no issue to work on
					// it is a fault of the gate.
					{condition: "true", transition: "gate_blocked"},
				]
			}
			may_publish: {
				gate_failure_reason: "the findings became work"
			}
		}

		gate_blocked: #StepDefinition & _templates.gate_blocked & {
			params: gate: "research_gate"
			_requires: ["mission", "subflow_error"]
			context: optional: ["gate_failure_reason"]
		}

		completed: #StepDefinition & {
			action:      "finalize_mission"
			description: "Mark mission complete"
			context: required: ["mission"]
			terminal: true
			status:   "completed"
		}

		idle: #StepDefinition & _templates.controller_idle & {_self: "research_control_v3"}

		aborted: #StepDefinition & _templates.mission_aborted
	}

	entry: "load_state"
}
