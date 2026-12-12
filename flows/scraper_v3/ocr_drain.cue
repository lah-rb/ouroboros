// ocr_drain.cue — a bounded OCR backlog drain, one round per run of its
// worker-pool lane (drain "ocr", its `lane` block below).
//
// WHY. OCR runs on paddle (the 3060) only inside acquire-dispatch
// overlaps, and the mission spends long stretches in discovery where no
// acquire dispatch happens — measured 2026-08-15: GPU1 at 0% with 224
// PDFs queued. This flow drains a slice of that queue each time its lane
// runs it.
//
// BRANCH-SAFE BY CONSTRUCTION. ocr_drain_batch selects via the in-process
// claim set (no double-OCR against the acquire overlap lane), extraction
// appends databank/extraction.jsonl through append_file, and NOTHING here
// writes the mission document — so it runs under ChildEffects without
// exceptions. Bound: OUROBOROS_OCR_DRAIN_PDFS (default 4; 0 disables).

package ouroboros

ocr_drain: #FlowDefinition & _drain_flow & {
	flow: "ocr_drain"
	description: """
		Drain a bounded, claimed slice of the OCR backlog through the
		resident paddle model. Runs as a worker-pool lane;
		mission-clean; returns an attempt summary.
		"""

	lane: {
		drain:            "ocr"
		pool:             "ocr"
		local_backoff_s:  20
		remote_backoff_s: 20
		balance: {order: 6, queues: ["ocr"]}
	}

	_action:  "ocr_drain_batch"
	_summary: "ocr_summary"
	_what:    "Claim + OCR a bounded slice of the pending backlog"
	_done:    "Drain complete"
}
