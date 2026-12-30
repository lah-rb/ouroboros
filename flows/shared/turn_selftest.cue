// _turn_schema_selftest.cue — not a production flow; exercises the
// #Turn primitives across all response shapes to confirm the schema
// admits every shape we intend to support and rejects what it should.
//
// Kept as a permanent compile-time self-test: cue-compile fails loudly
// here if a #Turn schema change breaks an intended shape.

package ouroboros

// ── menu_single with projection-sourced options ──────────────────────

_test_menu_single: #Turn & {
	response_shape: "menu_single"
	sections: [
		{type: "role", template: "personas/investigator", required: true},
		{type: "problem", ref: {$ref: "context.error_description"}, required: true},
		{type: "instruction", literal: "Which file is most likely responsible?", required: true},
		{type: "options", required: true},
		{type: "envelope", required: true},
	]
	response: {
		options_from: {source: "projection", projection: "mission_file_list"}
		publish_selection: "selected_file"
	}
	transitions: {
		default:   "examine_selected_file"
		no_answer: "bail_no_answer"
	}
	// A menu states its reply limit (#MenuResponse; flow_lint refuses a
	// menu without one).
	config: {temperature: "t*0.5", max_tokens: 8192}
}

// ── menu_compound — an option with an argument ──────────────────────

_test_menu_compound: #Turn & {
	response_shape: "menu_compound"
	sections: [
		{type: "instruction", literal: "What investigation do you want to run?", required: true},
		{type: "options", required: true},
		{type: "envelope", required: true},
	]
	response: {
		options: {
			grep_symbols: {
				key:         "grep_symbols"
				description: "Grep for a symbol reference across the project"
				arg: {name: "pattern", description: "The symbol to search for"}
			}
			conclude: {
				key:         "conclude"
				description: "I have enough information to produce a result"
			}
		}
	}
	transitions: {
		default:   "dispatch_investigation"
		no_answer: "conclude_forced"
		options: {
			conclude: "compile_diagnosis"
		}
	}
	config: max_tokens: 8192
}

// ── json_document with shared schema ─────────────────────────────────

// (set_env's detect_tooling; schema_id names a schema schemas/ registers.)
_test_json_document: #Turn & {
	response_shape: "json_document"
	sections: [
		{type: "role", template: "personas/env_detector", required: true},
		{type: "evidence", template: "set_env/project_scan", required: true},
		{type: "problem", ref: {$ref: "input.target_file_path"}, title: "Target file", absent_means: "the scan is of the whole project"},
		{type: "instruction", template: "set_env/detect_tooling_rules", required: true},
		{type: "envelope", required: true},
	]
	response: {
		schema_id: "validation_env_config"
	}
	transitions: {
		default:   "persist_env"
		no_answer: "failed"
	}
	config: {temperature: "t*0.0"}
}

// ── code with required python fence ──────────────────────────────────

_test_code: #Turn & {
	response_shape: "code"
	sections: [
		{type: "role", template: "personas/code_author", required: true},
		{type: "target_entity", ref: {$ref: "context.target_file_path"}, required: true},
		{type: "dependencies", ref: {$ref: "context.file_context"}, required: true},
		{type: "instruction", template: "create_file/generate_content", required: true},
		{type: "envelope", required: true},
	]
	response: {
		language: "python"
	}
	transitions: {
		default:   "write_file"
		no_answer: "generate_failed"
	}
}

// ── prose — brief narrative ──────────────────────────────────────────

_test_prose: #Turn & {
	response_shape: "prose"
	sections: [
		{type: "evidence", ref: {$ref: "context.search_results"}, absent_means: "the search found nothing"},
		{type: "instruction", literal: "Summarize what you found in 2-3 sentences.", required: true},
		{type: "envelope", absent_means: "prose has no envelope"},
	]
	response: {}
	transitions: {
		default:   "persist_summary"
		no_answer: "summary_failed"
	}
}

// ── Banner override (pilot shape) ────────────────────────────────────
//
// Demonstrates the override feature (agent/turn_renderer.py renders
// turn.mode_banner in place of the shape's banner).

_test_banner_override: #Turn & {
	response_shape: "prose"
	mode_banner:    "=== TEST EVALUATION ==="
	sections: [
		{type: "instruction", literal: "Evaluate whether the test passed.", required: true},
		{type: "envelope", absent_means: "prose has no envelope"},
	]
	response: {}
	transitions: {
		default:   "record_verdict"
		no_answer: "verdict_failed"
	}
}

// ── Retries at the edges ─────────────────────────────────────────────

_test_retries_disabled: #Turn & {
	response_shape: "prose"
	sections: [
		{type: "instruction", literal: "test", required: true},
		{type: "envelope", absent_means: "prose has no envelope"},
	]
	response: {}
	transitions: {
		default:   "next"
		no_answer: "noop"
	}
	retries: 0
}
