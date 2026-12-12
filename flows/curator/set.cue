// set.cue — the curator set, stage 3 of the corpus pipeline (scrape ->
// extract -> CURATE). fig_review sweeps VLM figure readings; curate reviews
// and packs one paper per dispatch. The gate is the terminal: every
// extracted record terminal for both passes.

package ouroboros

flow_sets: curator: {
	entry_flow: "curate_control"
	phases: [
		{
			kind:        "goal_type_incomplete"
			phase:       "fig_review"
			goal_type:   "fig_review"
			observation: "Figure-review phase: {incomplete}/{total} corpus goal(s) incomplete"
		},
		{
			kind:        "goal_type_incomplete"
			phase:       "curate"
			goal_type:   "curate"
			observation: "Curation phase: {incomplete}/{total} corpus goal(s) incomplete"
		},
		{
			kind:        "terminal"
			phase:       "curate_gate"
			observation: "All curation goals complete — ready for curation gate"
		},
	]
}
