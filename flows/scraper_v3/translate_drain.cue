// translate_drain.cue — a bounded lingual-translation drain, one round per
// run of its worker-pool lane (drain "translate", its `lane` block below).
//
// WHY. The lingual verdict (extract_lingual) preserves faithful non-Latin
// extractions whose numerics verified but whose span score measured
// English prose that wasn't there. This flow translates them chunk-by-
// chunk on muse's TEXT seats — which sit idle through the network-bound
// discovery window — and books them back into the corpus only after a
// DETERMINISTIC gate: numeric preservation >= 0.98 (numbers are language-
// invariant anchors), <img> tag count equality (figtext anchoring), a
// repetition guard, and a length-ratio sanity band.
//
// BRANCH-SAFE BY CONSTRUCTION. Claimed selection (one paper per round),
// markdown + databank writes only, no mission writes. Budget:
// OUROBOROS_TRANSLATE_CHUNKS (default 8 chunks ≈ one discovery round at
// ~3k tokens/chunk on 2 seats; 0 disables). Over-budget papers are
// declined for a bigger window, never drained mid-discovery.

package ouroboros

translate_drain: #FlowDefinition & _drain_flow & {
	flow: "translate_drain"
	description: """
		Translate one claimed extract_lingual paper to English on muse
		text seats, verify with the deterministic gate, and book it back
		as extracted (md_en_path) or translate_failed with reasons.
		"""

	lane: {
		drain:    "translate"
		pool:     "text"
		est_kv:   12000
		seats:    1
		balance: {order: 3, queues: ["translate"]}
	}

	_action:  "translate_drain_batch"
	_summary: "translate_summary"
	_what:    "Claim + translate one lingual paper; gate; book"
	_done:    "Drain complete"

	ends: failed: returns: [_summary]

	steps: {
		drain: on_failed: {
			to:      "failed"
			because: "the paper was not translated; the lane reads why in the summary"
		}
		failed: #StepDefinition & _templates.terminal_failure & {
			description: "The paper was not translated"
			context: required: [_summary]
		}
	}
}
