// oversize_cut_drain.cue — cut a document still over the local seat after
// OCR to its corpus-worthy units (oversize stage B's fallback, 2026-10-12).
//
// WHY. The curator reviews a document whose deepest-compression floor fits
// its seat; a thesis OCR'd whole can stay over the local seat and wait for a
// 262k seat that is rarely loaded (the 2026-10-11 pile: 51 documents, waiting
// forever, cut that night by hand-run Sonnet agents). This lane is that
// review: one boss-model call (the code_core escalation path) plans a
// per-unit keep / dataset / cut, and tools/chapter_cut.py applies it --
// original and provenance kept, cut figures moved aside, data staged. The
// curator then reviews the reduced document.
//
// A NETWORK lane: the call waits on the cloud, never on a GPU seat. One
// document per round, the curate claim held while the markdown is rewritten.
// Knobs: OUROBOROS_OVERSIZE_CUT=0 (off), OUROBOROS_OVERSIZE_CUT_DAILY_CAP (40).

package ouroboros

oversize_cut_drain: #FlowDefinition & {
	flow:    "oversize_cut_drain"
	version: 1
	description: """
		Plan and apply a chapter cut for the smallest undecided document whose
		curator floor exceeds the local seat: one escalated call for the unit
		plan, the shared apply for the cut. Returns an attempt summary.
		"""

	context_tier: "session_task"
	returns: {
		oversize_cut_summary: {type: "dict", from: "context.oversize_cut_summary", optional: true}
	}

	input: {
		required: ["working_directory"]
		optional: []
	}

	steps: {
		drain: #StepDefinition & {
			action:      "oversize_cut_batch"
			description: "Cut one undecided document that no local seat can review"
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "done"},
				]
			}
			publishes: ["oversize_cut_summary"]
		}

		done: #StepDefinition & {
			action:      "noop"
			description: "Drain complete"
			context: optional: ["oversize_cut_summary"]
			terminal: true
			status:   "success"
		}
	}

	entry: "drain"
}
