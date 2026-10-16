// ocr_loop_drain.cue — repair one document held for paddle's collapsed OCR
// loops (the OCR-loop stage, 2026-10-16; agent/actions/ocr_loop_actions.py).
//
// WHY. PaddleOCR-VL sometimes loops on a region and the census collapses it to
// `*[degenerate OCR run collapsed ...]*`; the curator read those markers as
// extraction damage. A document carrying one is HELD at booking, out of every
// lane (agent/ocr_loops.py). This lane re-reads each marked page with
// OvisOCR2 on the 3060 box, splices only what sits at the marker, and has
// Sonnet judge each splice against the page image. Released documents go back
// to the work they owe (review, repack, a translation patch); the rest are
// quarantined for the operator.
//
// A NETWORK lane: the judge waits on the cloud and the reader on the box, never
// on a local GPU seat. One document per round. Knobs:
// OUROBOROS_OCR_LOOP_REPAIR=0 (off), OUROBOROS_OCR_LOOP_JUDGE_DAILY_CAP (400).

package ouroboros

ocr_loop_drain: #FlowDefinition & {
	flow:    "ocr_loop_drain"
	version: 1
	description: """
		Repair the next document held for collapsed OCR loops: a backup read
		of each marked page, a splice at the marker, a judgement of the splice
		against the page image. Returns an attempt summary.
		"""

	context_tier: "session_task"
	returns: {
		ocr_loop_summary: {type: "dict", from: "context.ocr_loop_summary", optional: true}
	}

	input: {
		required: ["working_directory"]
		optional: []
	}

	steps: {
		drain: #StepDefinition & {
			action:      "ocr_loop_batch"
			description: "Repair one document held for collapsed OCR loops"
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "done"},
				]
			}
			publishes: ["ocr_loop_summary"]
		}

		done: #StepDefinition & {
			action:      "noop"
			description: "Drain complete"
			context: optional: ["ocr_loop_summary"]
			terminal: true
			status:   "success"
		}
	}

	entry: "drain"
}
