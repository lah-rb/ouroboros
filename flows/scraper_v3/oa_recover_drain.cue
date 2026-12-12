// oa_recover_drain.cue — recover oa_unresolved papers through archive
// and aggregator routes (a worker-pool lane; network resource, zero muse seats).
//
// WHY. The unresolved pool (2,244 papers when built) is not retryable by
// re-fetching: 44% are publisher bot-walls where a retry is the same
// request to the same wall, 37% are landing pages whose declared PDF
// refuses automated clients too. Live-probed 2026-08-20: the Wayback
// availability API resolves dead/walled URLs to archived snapshots, the
// citation_pdf_url meta declaration works where the landing page serves
// us, and CORE's keyed by-DOI lookup reaches aggregated copies. The
// action asks those third doors and never beats on the wall.
//
// CALENDAR RE-CHECKS (2026-10-02). The lane also runs a few stale
// acquisition retries per round (the catalog flow's resolve + download, with
// its 1-2-4-8 day backoff) and a monthly re-pass of the recovery that
// re-checks the stored links themselves -- both used to depend on stages
// that finish (see recover_oa_locations).
//
// BRANCH-SAFE: databank-only writes (append_records per record), no
// mission mutation, in-line politeness via the shared per-host pacer.
// Bound: OUROBOROS_OA_RECOVER_PAPERS (default 6; 0 disables).

package ouroboros

oa_recover_drain: #FlowDefinition & _drain_flow & {
	flow: "oa_recover_drain"
	description: """
		Walk a bounded slice of oa_unresolved papers through Wayback,
		citation_pdf_url, and CORE-by-DOI recovery routes, plus a few stale
		acquisition retries and monthly re-checks of earlier misses. A
		success flips the record to oa_pdf so the OCR lane picks it up.
		"""

	lane: {
		drain:           "recover"
		pool:            "network"
		local_backoff_s: 300
		intake:          true
	}

	_action:  "recover_oa_locations"
	_summary: "recover_summary"
	_what:    "Try archive/aggregator routes for unresolved papers"
	_done:    "Recovery slice complete"
}
