// set.cue — the scraper (research-paper harvesting). No phase ladder: the
// controller plans once and then supervises; intake (discover, catalog,
// recover, biblio) and every corpus stage run as worker-pool lanes (each
// drain flow's `lane`), opened and closed by distance to the milestones
// (agent/intake_control.py). Completion is the controller's admission, not
// a phase.

package ouroboros

flow_sets: scraper_v3: {
	entry_flow: "research_control_v3"
	pooled:     true
	phases: [
		{kind: "requires_planning", phase: "plan", attr: "research_plan"},
		{
			kind:        "terminal"
			phase:       "supervise"
			observation: "Planned -- intake runs as lanes under supervision"
		},
	]
}
