// contract_steps.cue — steps shared by the contract_swarm builders
// (build_contracts, build_structure_contracted, build_structure_integrated).
// Hidden: a builder embeds one as
//   author_contracts: #StepDefinition & _contract_steps.author_contracts
// The env bootstrap and the batch gates they share with build_structure
// live in flows/shared/templates.cue.

package ouroboros

_contract_steps: {
	// Set `description` at the use site. Round-5: coin a shared
	// entity-id namespace ONLY when ≥2 data files exist (cross-file
	// id drift is impossible otherwise).
	load_state: {
		action: "load_mission_state"
		resolver: {
			type: "rule"
			rules: [
				{condition: "result.mission == None", transition: "no_mission"},
				{condition: "context.mission.architecture != None and len(context.mission.architecture.data_shapes or []) >= 2", transition: "author_data_registry"},
				{condition: "true", transition: "author_contracts"},
			]
		}
		publishes: ["mission", "events"]
	}

	// Round-5 SHARED ENTITY-ID REGISTRY. One completion coins the
	// canonical id namespace across the runtime data files (which ids
	// each file DEFINES + which it may REFERENCE in siblings), so the
	// independently-generated data files bind to the same ids and
	// cross-file references resolve. Derived ONCE, before the
	// author⇄parse revision loop; boss-swappable like the other swarm
	// turns. no_answer degrades straight to round-4 (shape-only).
	author_data_registry: {
		action:      "inference"
		description: "Coin one canonical entity-id namespace across the data files"
		context: {
			required: ["mission"]
		}
		turn: #Turn & {
			response_shape: "json_document"
			response: schema_id: "data_entity_registry"
			sections: [
				{type: "role", template: "personas/registry_author", required: true},
				{type: "problem", template: "build_contracts/registry_task", required: true},
				{type: "context_files", ref: {$ref: "context.data_registry_brief"}, required: true},
				{type: "instruction", template: "build_contracts/registry_instruction", required: true},
				{type: "envelope", required: true},
			]
			transitions: {
				default:   "store_data_registry"
				no_answer: "author_contracts"
			}
			// EFFORT 50 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md):
			// several constraints at once (stated quantities, one namespace,
			// every reference resolving); the answer is small against the cap.
			// Left unpinned 08-16 pending reason-then-format — a thinking
			// channel already reasons before the fenced block. Inert when
			// `model` routes the turn to a boss (A7).
			config: {
				temperature: "t*0.2"
				max_tokens:  4096
				model:       string | *""
				effort:      50
			}
			retries: 2
		}
		pre_compute: [
			{formatter: "render_data_registry_brief", output_key: "data_registry_brief"
				params: source: {$ref: "context.mission"}},
		]
		publishes: ["inference_response"]
	}

	store_data_registry: {
		action:      "store_data_registry"
		description: "Parse + clean the registry (drop dangling refs) into data_registry"
		context: {
			required: ["inference_response"]
			optional: ["mission"]
		}
		resolver: {
			type: "rule"
			rules: [{condition: "true", transition: "author_contracts"}]
		}
		publishes: ["data_registry"]
	}

	// One completion, every CONTRACT. Same FILE-marker envelope the
	// batch build uses, but each block is a stub module, not an
	// implementation. no_answer converges downstream: an empty
	// response parses to zero files → apply_results books the
	// attempt → the sweep falls back to serial creation.
	author_contracts: {
		action:      "inference"
		description: "Author per-module symbol contracts (typed stubs + DbC docstrings + doctests)"
		context: {
			required: ["mission"]
			optional: ["contract_feedback"]
		}
		turn: #Turn & {
			response_shape: "code"
			response: language: ""
			sections: [
				{type: "role", template: "personas/contract_author", required: true},
				{type: "problem", template: "build_contracts/task", required: true},
				{type: "context_files", ref: {$ref: "context.batch_blueprint"}, required: true},
				{type: "evidence", ref: {$ref: "context.contract_feedback"}, title: "Revision instructions",
					absent_means: "this is the first draft: no gate or review has asked for a revision"},
				{type: "instruction", template: "build_contracts/author_instruction", required: true},
				{type: "envelope", required: true},
			]
			transitions: {
				default:   "parse_contracts"
				no_answer: "parse_contracts"
			}
			// Contract authoring is a precision task; boss-swappable.
			// Explicit max_tokens so the multi-file stub set is never
			// starved by a low server default (the design step's empty-
			// response failure mode — reasoning eats the whole budget).
			// EFFORT 75 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md):
			// every worker builds against these interfaces — the swarm's
			// highest-leverage turn. Not 100: the cap above is shared with the
			// thinking, and the turn re-runs per revision. Inert when `model`
			// routes it to a boss (A7).
			config: {
				temperature: "t*0.3"
				max_tokens:  16384
				model:       string | *""
				effort:      75
			}
			retries: 2
		}
		pre_compute: [
			{formatter: "render_batch_blueprint", output_key: "batch_blueprint"
				params: source: {$ref: "context.mission.architecture"}},
		]
		publishes: ["inference_response"]
	}

	// Deterministic contract gate: every block must parse as a stub
	// module, frame cleanly (no duplicate top-level names), cover the
	// declared code files, and carry docstrings. Failures become
	// revision instructions threaded back to the author (bounded).
	// `_next`: where a valid set goes (review_contracts in the swarm
	// builders, generate_all_files in build_structure_contracted).
	parse_contracts: {
		_next:       string
		action:      "parse_contracts"
		description: "Parse + validate contract stubs; build skeletons and symbol slices"
		context: {
			required: ["inference_response", "mission"]
			optional: ["contract_revision", "swarm_token_base", "inference_tokens_generated", "data_registry"]
		}
		resolver: {
			type: "rule"
			rules: [
				{condition: "result.no_files == true", transition: "apply_results"},
				{condition: "result.parse_ok == true", transition: _next},
				{condition: "result.revisions_left > 0", transition: "author_contracts"},
				// Revisions exhausted — proceed with the valid subset;
				// invalid files stay missing (serial fallback).
				{condition: "true", transition: _next},
			]
		}
		// Also publishes empty manifest defaults so the no_files path
		// reaches apply_results with its required context satisfied.
		publishes: [
			"contract_set", "contract_feedback", "contract_revision",
			"swarm_token_base", "batch_manifest", "files_changed",
			"primary_code_file",
		]
	}

	// Fresh-context cohesion review (stateless completion = fresh
	// eyes by construction). Boss-swappable via config.model. An
	// unanswerable review proceeds to the workers — the deterministic
	// gates downstream are the real net.
	review_contracts: {
		action:      "inference"
		description: "Fresh-context cohesion review of the contract set"
		context: {
			required: ["contract_set"]
		}
		turn: #Turn & {
			// HIGH: critique: fresh-context cohesion review of the contract set — dev/REASONING_DEPTH_POLICY_2026-08-16.md
			config: effort: 75
			response_shape: "json_document"
			response: schema_id: "contract_review"
			sections: [
				{type: "role", template: "personas/contract_reviewer", required: true},
				{type: "context_files", ref: {$ref: "context.contract_digest"}, required: true},
				{type: "instruction", template: "build_contracts/review_instruction", required: true},
				{type: "envelope", required: true},
			]
			transitions: {
				default:   "apply_review"
				no_answer: "fan_out_workers"
			}
			// CAP 8192 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md,
			// operator ruling; was 4096): the thinking at 75 and the verdict
			// share max_tokens, and a cut answer is a no_answer that sends the
			// workers out unreviewed.
			config: {
				temperature: "t*0.3"
				max_tokens:  8192
				model:       string | *""
			}
			retries: 2
		}
		pre_compute: [
			{formatter: "render_contract_digest", output_key: "contract_digest"
				params: source: {$ref: "context.contract_set"}},
		]
		publishes: ["inference_response"]
	}

	apply_review: {
		action:      "apply_contract_review"
		description: "Apply the reviewer verdict: approve, or send back for revision"
		context: {
			required: ["inference_response", "contract_set"]
			optional: ["contract_revision", "swarm_token_base", "inference_tokens_generated"]
		}
		resolver: {
			type: "rule"
			rules: [
				{condition: "result.revise == true", transition: "author_contracts"},
				{condition: "true", transition: "fan_out_workers"},
			]
		}
		publishes: ["contract_feedback", "contract_revision", "swarm_token_base"]
	}

	// The net-new concurrency primitive: one stateless completion per
	// top-level symbol, fanned out n=symbols wide when the estimated
	// read context fits 80% of the shared KV pool (waved otherwise);
	// the batched server seats decode them concurrently. Unless a use
	// site sets worker_max_tokens, workers carry NO max_tokens cap and
	// take the server's default, the window — generation ends on EOS;
	// hitting the ceiling is named a ramble and fails without retry.
	// Per-output deterministic AST validation with ONE error-threaded
	// retry.
	// max_workers matches the serving config's max_concurrent_requests;
	// pool_budget matches its n_ctx (gpt-oss-120b-a5-swarm.yaml).
	// worker_max_tokens (optional, unset here): each worker's output
	// budget and the pool-fit gate's margin. The batched engine reserves
	// a stream's prompt plus its whole budget at admission, so unset, a
	// shared pool runs fewer workers at once and queues the rest; set it
	// where more workers at a smaller context are wanted (the operator,
	// 2026-12-20: "If more agents running a smaller context is desired, that should be set and specified."). A fixed
	// worker_max_tokens of 4096 starved the largest symbol in every run
	// and was removed on 2026-07-21.
	fan_out_workers: {
		action:      "swarm_generate_symbols"
		description: "Implement every contract symbol with concurrent workers"
		context: {
			required: ["contract_set"]
			optional: ["swarm_token_base"]
		}
		params: {
			max_workers: 32
			pool_budget: 131072
		}
		resolver: {
			type: "rule"
			rules: [
				{condition: "result.any_ok == true", transition: "assemble_files"},
				// Every worker failed — book the attempt; serial fallback.
				{condition: "true", transition: "apply_results"},
			]
		}
		publishes: ["worker_results", "inference_tokens_generated", "batch_manifest", "files_changed", "primary_code_file"]
	}

	// The contract's doctests are the acceptance surface the author
	// wrote for its own workers — run them against the ASSEMBLED
	// modules (symbols depend on siblings, so they can't run
	// per-worker). Failures keep the goal incomplete → repair path.
	// Set `description` at the use site.
	run_doctests: {
		action: "run_contract_doctests"
		context: {
			required: ["files_changed", "contract_set"]
			optional: ["batch_check_results"]
		}
		resolver: {
			type: "rule"
			rules: [
				{condition: "true", transition: "run_type_check"},
			]
		}
		publishes: ["batch_check_results"]
	}
}
