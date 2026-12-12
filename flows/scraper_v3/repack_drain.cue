// repack_drain.cue — pack-only rounds on a REMOTE engine (v1, 2026-10-01).
//
// WHY. Repacks (accepted papers still owed a pack) were muse's longest queue
// while the 3060 OCR box idled; gemma-4-12b there packs at muse's precision
// (dev/bench_pack_gemma.py). The repack_r* lanes run this flow on
// llmvp_domains["repack_remote"].
//
// The action takes ONLY accepted, pack-owed papers (needs_repack first), packs
// the raw doc with the verdict on record carried verbatim (no review turn),
// and books a pack ONLY when it passed the gates. A gate failure, an over-seat
// window, a non-English raw doc or an engine refusal books nothing: the paper
// stays pending for the muse lanes (no-burn). Transport faults end the round.
//
// SECOND DUTY (2026-10-02). With no pack owed, the round repairs one booked
// partial pack instead: only its missed windows are packed again and the ones
// that pass merge into the stored pack, every round recorded on its window
// (curation_actions.py, the missed-window repair block).

package ouroboros

repack_drain: #FlowDefinition & _drain_flow & {
	flow: "repack_drain"
	description: """
		Pack one accepted paper that still owes a pack, on the lane's remote
		engine; book only a pack that passed the gates, leave every failure
		for the muse lanes. With none owed, re-pack one booked partial pack's
		missed windows and merge the passes. Mission-clean; returns an
		attempt summary.
		"""

	lane: {
		drain:           "repack"
		pool:            "text"
		local_backoff_s: 30
		// one pack window (10-25k tokens) plus its output, as a curate lane's
		// pack turn holds
		est_kv:     25000
		seats:      1
		dynamic_kv: true
		// Packs, then REPAIRS (2026-10-12): accepted papers whose booked pack
		// still owes missed windows (curation_actions.missed_windows_owed).
		// Only the repack drain repairs them, after the packs it may take.
		// Uncounted, 331 windows in 183 papers were invisible to the plan and
		// the box was never sent to gemma.
		balance: {order: 5, queues: ["packs", "repairs"]}
	}

	_action:  "repack_drain_batch"
	_summary: "repack_drain_summary"
	_what:    "Claim + pack one paper owed a pack (book only a pass), else repair one partial pack's missed windows"
	_done:    "Drain complete"
}
