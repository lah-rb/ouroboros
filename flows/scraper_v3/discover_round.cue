// discover_round.cue — ONE discovery round for one aspect, run by the
// discover lane (discover_drain) as a sub-flow (flat scraper, 2026-10-10).
//
// The refine turn's template reads its aspect from input.*, which a lane's
// own input (working_directory) cannot carry, so the lane selects the
// aspect and hands it here through input_map. The flow ENDS (the lane owns
// the unit; nothing returns to a controller) and publishes discovery_stats
// for the lane's booking step. Databank writes only (mission-clean, safe
// under a lane).

package ouroboros

discover_round: #FlowDefinition & {
	flow:    "discover_round"
	version: 1
	description: """
		One scholarly discovery round for one aspect: refine queries,
		search, snowball, merge candidates into the databank.
		"""

	context_tier: "session_task"
	returns: {
		discovery_stats:  {type: "dict", from: "context.discovery_stats", optional: true}
		directive_report: {type: "dict", from: "context.directive_report", optional: true}
	}

	input: {
		required: ["aspect_name", "working_directory"]
		optional: [
			"aspect_description", "seed_queries", "coverage_target",
			"have_count", "corpus_languages",
		]
	}

	defaults: config: temperature: "t*0.5"

	steps: {

		// Feeds the refine turn what has already been SENT for this aspect.
		// Without it the "do NOT repeat these" section of the prompt could
		// only ever show the aspect's static seeds, so every round after the
		// first re-proposed ground it had already covered. Declining (no
		// ledger yet) publishes an empty block and the section drops out.
		load_history: #StepDefinition & {
			action:      "load_query_history"
			description: "Load queries already sent for this aspect"
			params: {
				aspect_name: {$ref: "input.aspect_name"}
				max_shown:   80
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "refine_queries"},
				]
			}
			publishes: ["prior_queries"]
		}

		refine_queries: #StepDefinition & {
			action:      "inference"
			description: "Refine scholarly queries for the aspect"
			// The step input carries only declared context: without this the
			// prompt's prior_queries section never sees load_history's block.
			context: optional: ["prior_queries"]
			prompt_template: {
				template: "scraper/refine_queries"
				output: "parsed"
				context_keys: ["prior_queries"]
				input_keys: [
					"aspect_name", "aspect_description", "seed_queries",
					"coverage_target", "have_count", "corpus_languages",
				]
			}
			// See catalog_drain's tag turn for why an explicit budget matters
			// (unset = the server's default, the window since 2026-12-20 and
			// 16384 before, reserved by entitlement).
			// Measured over 90 live refine turns: p50 ~500, p95 940, max 940.
			// 3072 is 3x the observed max — generous, and still 5x cheaper.
			// EFFORT 10 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md):
			// query strings, breadth beats deliberation (the 08-16 pin "low",
			// lost in merge a04b52fd); as shared research plan_queries.
			config: {
				temperature: "t*0.5"
				max_tokens:  3072
				effort:      10
			}
			resolver: {
				type: "rule"
				rules: [
					// no usable output -> search falls back to seed_queries
					{condition: "result.tokens_generated > 0", transition: "extract_queries"},
					{condition: "true", transition: "search"},
				]
			}
			publishes: ["inference_response"]
		}

		extract_queries: #StepDefinition & {
			action:      "extract_search_queries"
			description: "Parse refined queries into a structured list"
			context: required: ["inference_response"]
			params: {
				max_queries: 4
				// Scales the cap: without this the English queries fill every
				// slot and the native-language ones are truncated away.
				corpus_languages: {$ref: "input.corpus_languages", default: []}
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "search"},
				]
			}
			publishes: ["search_queries"]
		}

		search: #StepDefinition & {
			action:      "scholarly_search"
			description: "Query Semantic Scholar + OpenAlex"
			context: optional: ["search_queries"]
			params: {
				aspect_name:  {$ref: "input.aspect_name"}
				seed_queries: {$ref: "input.seed_queries", default: []}
				// The per-language OpenAlex pass (one more request per query
				// per configured language); scholarly_search reads it here.
				corpus_languages: {$ref: "input.corpus_languages", default: []}
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "snowball"},
				]
			}
			publishes: ["raw_candidates"]
		}

		// The corpus cites far more than it holds — 8,812 referenced works
		// against 39 collected on the first run. A work this aspect's own
		// papers reach for twice is a better relevance signal than a query,
		// and it appends to raw_candidates so merge dedups it as usual.
		snowball: #StepDefinition & {
			action:      "snowball_expand"
			description: "Expand repeatedly-cited but uncollected references"
			context: optional: ["raw_candidates"]
			params: {
				aspect_name:   {$ref: "input.aspect_name"}
				min_citations: 2
				max_expand:    50
			}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "merge"},
				]
			}
			publishes: ["raw_candidates"]
		}

		merge: #StepDefinition & {
			action:      "merge_candidates"
			description: "Dedup candidates into the databank; build the report"
			context: required: ["raw_candidates"]
			params: aspect_name: {$ref: "input.aspect_name"}
			resolver: {
				type: "rule"
				rules: [
					{condition: "true", transition: "done"},
				]
			}
			publishes: ["discovery_stats", "directive_report"]
		}

		done: #StepDefinition & {
			action:      "noop"
			description: "Round complete; the lane books it"
			context: optional: ["discovery_stats", "directive_report"]
			terminal: true
			status:   "success"
		}
	}

	entry: "load_history"
}
