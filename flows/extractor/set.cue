// set.cue — the extractor set, the scraper's stage-pipeline sibling. It
// works an EXISTING databank (working_dir shared with a completed scraper
// mission): one corpus-level pdf_extract goal sweeps OA PDFs through the
// OCR toolchain in batches, then a deterministic gate verifies every record
// reached a terminal extraction state. Zero LLM judgement: the toolchain
// served by the fleet's LLMVP turns pixels into text only.

package ouroboros

flow_sets: extractor: {
	entry_flow: "extract_control"
	phases: [
		{
			kind:        "goal_type_incomplete"
			phase:       "pdf_extract"
			goal_type:   "pdf_extract"
			observation: "Extraction phase: {incomplete}/{total} corpus goal(s) incomplete"
		},
		{
			kind:        "terminal"
			phase:       "extract_gate"
			observation: "All extraction goals complete — ready for extraction gate"
		},
	]
}
