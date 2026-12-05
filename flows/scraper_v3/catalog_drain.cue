// catalog_drain.cue — the catalog LANE (flat scraper, 2026-10-10).
//
// One unit = one acquire+catalog batch from the shared worklist
// (research_plan_actions.catalog_worklist: retags first, then fresh
// candidates, open-access first, then a capped share of stale ones),
// claimed in-process so two catalog lanes never take one paper. The work
// steps are acquire_catalog_v2's -- resolve, download, references and the
// streaming tag turns in one action, a fallback tag turn for leftovers,
// then apply_tags -- and the unit ends by releasing its claims. Under v2
// cataloguing ran only in a controller phase; the citation lane's
// candidates waited for a phase the mission had left. Here it runs
// whenever anything waits. Databank writes only (mission-clean).

package ouroboros

catalog_drain: #FlowDefinition & {
	flow:    "catalog_drain"
	version: 1
	description: """
		Acquire and catalog one batch from the candidate worklist: OA
		resolution, PDF download, references, aspect tagging.
		"""

	context_tier: "session_task"
	returns: {
		catalog_summary: {type: "dict", from: "context.catalog_summary", optional: true}
	}

	input: {
		required: ["working_directory"]
		optional: []
	}

	defaults: config: temperature: "t*0.3"

	steps: {

		load_mission: #StepDefinition & _templates.load_mission & {
			description: "Load mission (research plan aspects for tagging)"
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "select"},
				]
			}
			publishes: ["mission", "events"]
		}

		select: #StepDefinition & {
			action:      "catalog_lane_select"
			description: "Claim the next batch from the worklist"
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.batch_size > 0", transition: "load_batch"},
					{condition: "true", transition: "done"},
				]
			}
			publishes: ["catalog_keys"]
		}

		load_batch: #StepDefinition & {
			action:      "catalog_batch_next"
			description: "Load the claimed paper records from the databank"
			// The action falls back to a context paper_keys when the param is
			// absent; declared so the linter sees it.
			context: {
				required: ["catalog_keys"]
				optional: ["paper_keys"]
			}
			params: paper_keys: {$ref: "context.catalog_keys"}
			resolver: {
				type: "rule"
				rules: [
					{condition: "result.batch_size > 0", transition: "acquire"},
					{condition: "true", transition: "release"},
				]
			}
			publishes: ["catalog_batch"]
		}

		// ONE STEP, THREE LANES. resolve -> download -> fetch_refs used to be
		// three serial steps walking the batch one record at a time, each call
		// paying its own politeness interval. They are fanned out per record
		// inside a single action, gathered with an OCR lane that drains PDFs
		// from EARLIER dispatches AND a tag lane that streams tag turns onto
		// open batched seats while the HTTP waits happen — title+abstract are
		// ready before acquisition starts, so muse works the whole window.
		// The underlying actions still exist and are still registered; only
		// the driving changed. See agent/actions/acquire_overlap_actions.py.
		acquire: #StepDefinition & {
			action:      "acquire_batch"
			description: "Resolve+download+reference concurrently; OCR + tag turns on open seats in parallel"
			context: required: ["catalog_batch", "mission"]
			// OCR is its own fleet lane here (routed to the host serving it);
			// the in-action overlap would OCR through this unrouted lane.
			params: ocr_overlap: false
			resolver: {
				type: "rule"
				rules: [
					// The fallback tag turn runs only for leftovers the lane
					// missed (inference error, unparseable JSON, no plan).
					{condition: "result.untagged > 0", transition: "tag_papers"},
					{condition: "true", transition: "apply_tags"},
				]
			}
			publishes: ["catalog_batch"]
		}

		tag_papers: #StepDefinition & {
			action:      "inference"
			description: "Tag the batch against the plan's aspects (one turn)"
			context: {
				required: ["mission", "catalog_batch"]
			}
			prompt_template: {
				template: "scraper/tag_paper"
				context_keys: ["aspects_block", "papers_block"]
				input_keys: []
			}
			pre_compute: [
				{formatter: "format_aspect_definitions", output_key: "aspects_block"
					params: {source: {$ref: "context.mission.research_plan"}}},
				// only_untagged: the acquire tag lane usually cataloged most
				// of the batch already — this turn re-prompts ONLY leftovers.
				{formatter: "format_catalog_batch", output_key: "papers_block"
					params: {source: {$ref: "context.catalog_batch"}, only_untagged: true}},
			]
			// BUDGET, NOT DEFAULT. Unset, this turn inherits the server's
			// max_tokens_default of 16384 — and the batched engine charges KV
			// by ENTITLEMENT, not use (batched_engine._live_occupancy), so an
			// unset budget reserves 16k cells to spend ~3k. Measured over 954
			// live tag turns: p50 1,696, p95 3,109, max 7,258. 8192 clears the
			// observed max with headroom and halves the reservation.
			// EFFORT 0 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md):
			// screening decisions, the measured muse-overthink case (the
			// 08-16 pin "low", lost in merge a04b52fd); sampled tags are
			// re-verified by research_gate's judge_grounding.
			config: {
				temperature: "t*0.3"
				max_tokens:  8192
				effort:      0
			}
			resolver: {
				type: "rule"
				rules: [
					// apply_tags tolerates a missing/garbled response: untagged
					// papers stay in the worklist for a later batch.
					{condition: "true", transition: "apply_tags"},
				]
			}
			publishes: ["inference_response"]
		}

		apply_tags: #StepDefinition & {
			action:      "apply_paper_tags"
			description: "Validate tags, persist cataloged records, build the report"
			context: {
				required: ["catalog_batch", "mission"]
				optional: ["inference_response"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "release"},
				]
			}
			publishes: ["directive_report"]
		}

		release: #StepDefinition & {
			action:      "catalog_lane_release"
			description: "Free the batch's claims"
			context: {
				required: ["catalog_keys"]
				optional: ["directive_report"]
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "done"},
				]
			}
			publishes: ["catalog_summary"]
		}

		done: #StepDefinition & {
			action:      "noop"
			description: "Catalog unit complete"
			context: optional: ["catalog_summary"]
			terminal: true
			status:   "success"
		}
	}

	entry: "load_mission"
}
