// curate_drain.cue — whole-paper curation on an idle batched text seat, one
// round per run of its worker-pool lane (drain "curate", its `lane` block
// below).
//
// WHY. The 3090 idles through every network-bound stretch of discovery and
// cataloging while hundreds of extracted+figtext-ready papers sit uncurated
// — whole-paper work was deferred only because it could not fit the 32k
// shared cell. With the cell grown, ONE seat-sized paper per round closes
// review+pack continuously in the gaps.
//
// SEAT-SCOPED BY CONSTRUCTION. The action derives its doc budget from the
// LIVE cell (health kvPoolTokens, never config): cell minus the static
// prefix, the sibling lanes' measured p95, and both answer budgets. Under a
// cell too small for whole-paper work it declines every round and costs
// nothing. Papers over budget are left for dedicated dispatches — never
// truncated. Stateless review+pack keeps the context peak at one doc + one
// answer; booking rides action_curate_book_result (envelope, registry,
// tag_review_agreement — the production path). Transport faults decline
// with nothing booked (the fig_review transport-burn lesson).
// Budget: OUROBOROS_CURATE_PAPERS (default 1; 0 disables),
// OUROBOROS_CURATE_DOC_CHARS overrides the derived doc budget.

package ouroboros

curate_drain: #FlowDefinition & _drain_flow & {
	flow: "curate_drain"
	description: """
		Review + pack one seat-sized extracted paper through the curator
		gates on an idle batched text seat. Runs as a worker-pool lane;
		mission-clean; returns an attempt summary.
		"""

	lane: {
		drain:            "curate"
		pool:             "text"
		local_backoff_s:  30
		remote_backoff_s: 30
		// the smallest document worth curating plus one curate turn's
		// non-document cost (fleet.CURATE_MIN_DOC_TOKENS +
		// CURATE_TURN_OVERHEAD_TOKENS)
		est_kv:     18000
		seats:      1
		dynamic_kv: true
		// REVIEWS AND PACKS ARE TWO STAGES (operator, 2026-10-11): a paper's
		// tables, translation and post-review figure reads exist only once
		// its review accepts it, so review sits UPSTREAM of them and packs
		// downstream of everything. Under one "papers" queue review was the
		// last stage, never credited for feeding the rest: curate held 3
		// lanes over 755 waiting reviews while table triage and translation
		// idled on work predicted from those very reviews. A curate lane
		// serves both (its capacity is shared, balancer.finish_hours).
		balance: {order: 4, queues: ["reviews", "packs"]}
	}

	_action:  "curate_drain_batch"
	_summary: "curate_drain_summary"
	_what:    "Claim + curate one paper that fits the live seat budget"
	_done:    "Drain complete"
}
