// set.cue — the synthetic-corpus template bank, a standalone set beside the
// scraper (operator ruling: the work must not expand the scraper's lane
// roster). No phase ladder: the controller loops rounds until the bank
// meets its per-cell targets; the lone terminal rule answers
// `mission status`.

package ouroboros

flow_sets: synth: {
	entry_flow: "synth_control"
	phases: [{kind: "terminal", phase: "complete", observation: "Template bank"}]
}
