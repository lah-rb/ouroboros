// figtext_drain.cue — a bounded figure-description drain, one round per run
// of its worker-pool lane (drain "figtext", its `lane` block below).
//
// WHY. The corpus audit (2026-08-16) found 14,345 extracted figures with
// ZERO descriptions (every markdown embeds alt="Image"), while muse's
// vision path runs on its OWN vision contexts — not the 4 batched text
// seats — at a measured vision+text serialization of 0.068. Describing
// figures is therefore nearly-free capacity: it competes with nothing the
// text seats do, and figtext feeds the curator stage directly
// (build_curator_doc inlines it for the grounding gate).
//
// BRANCH-SAFE BY CONSTRUCTION. figtext_drain_batch selects via the
// in-process claim set (no double-describe against a curator fig_review
// dispatch), delegates to the bake-off-validated fig_review pipeline
// (/v1/vision, muse won at 155/192), books databank records only, and
// declines — never books failures — when the tool venv is absent.
// Budget: OUROBOROS_FIGTEXT_FIGS (default 6 ≈ ~4 min at the measured
// ~37 s/figure; 0 disables). Papers whose figure count exceeds the budget
// are left for dedicated curator dispatches, never drained.

package ouroboros

figtext_drain: #FlowDefinition & _drain_flow & {
	flow: "figtext_drain"
	description: """
		Describe a bounded, claimed slice of undescribed figures through
		the fig_review pipeline on muse's vision contexts. Runs as a
		worker-pool lane; mission-clean; returns an attempt summary.
		"""

	lane: {
		drain:    "figtext"
		pool:     "vision"
		balance: {order: 1, queues: ["figures"]}
	}

	_action:  "figtext_drain_batch"
	_summary: "figtext_summary"
	_what:    "Claim + describe a bounded slice of undescribed figures"
	_done:    "Drain complete"
}
