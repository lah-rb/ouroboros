// set.cue — the code_core flow set: the code pipeline (design, structure,
// environment, functional, test suite, quality, polish) behind
// mission_control. The default set of `mission create`.

package ouroboros

flow_sets: code_core: {
	entry_flow: "mission_control"
	routable:   true
	phases:     _code_pipeline_phases
}
