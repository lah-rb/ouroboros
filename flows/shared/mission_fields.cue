// mission_fields.cue — who may change a field of the mission, and what takes a
// count back.
//
// A field that several functions write has a ruling here, and so has every
// field that counts. The operator approved them one by one
// (dev/flow_contract/FIELD_RULINGS.md, with his words); the two he has not seen
// are marked. The linter (agent/mission_rulings.py) finds every function that
// writes the field and refuses what the ruling rules out.
// `ouroboros.py mission-table goals[].status` shows a field with its lines.
//
// What does not keep to its ruling yet is listed under `owed`, with what will
// change. Nothing at run time reads this file.

package ouroboros

// A function that writes: its file and its name.
#Writer: string & =~"^[a-z_]+\\.[a-z_]+$"

#Trigger: or([for t, _ in mission_triggers {t}])

#FieldRuling: {
	// append      entries are added; only what `cleared_by` names takes them out
	// count       goes up; only what `cleared_by` names takes it back
	// widen       goes to `to` and stays; only what `cleared_by` names undoes it
	// owner       the functions in `by` write it, and no other
	// transition  the changes named in `changes`, each by its functions
	// once        set where the record is made, and never again
	// latest      anyone writes it, and the last write stands
	// goes        it will be replaced by `becomes`; nothing new may write it
	ruling: "append" | "count" | "widen" | "owner" | "transition" | "once" | "latest" | "goes"
	why:    string & !=""
	by?: [...#Writer]
	// The triggers that take it back; [] is never.
	cleared_by?: [...#Trigger]
	// Of those, the ones that do not do it yet.
	not_yet?: [...#Trigger]
	// Writers that do something else, and are right to.
	allows?: [#Writer]: string & !=""
	// Writers that do not keep to the ruling yet, and what they become.
	owed?: [#Writer]: string & !=""

	if ruling == "count" {cleared_by: [...]}
	if ruling == "widen" {
		cleared_by: [...]
		to: bool | *true
	}
	if ruling == "owner" {by: [...]}
	if ruling == "goes" {
		by: [...]
		becomes: string & !=""
	}
	if ruling == "transition" {changes: [string]: [#Writer, ...#Writer]}
}

// ── What takes a count back ─────────────────────────────────────────
//
// The operation that is the trigger does the clearing, for every field that
// names it. Most are not one operation yet: `by` has the functions that do each
// one's work today.

_by_play_test: ["mission_actions.complete_functional_goal"]
_by_checks: ["mission_actions._verify_only_recert", "mission_actions.action_regression_sweep"]
_otherwise: {
	"contention_actions._close":                            "superseded"
	"mission_actions._close_quality_goal":                  "edit_passed or left_to_gate"
	"reporting_actions._maybe_complete_goal":               "edit_passed"
	"mission_actions._sweep_first_test":                    "startup_run"
	"batch_structural_actions.action_apply_batch_results":  "edit_passed"
	"curation_actions.action_curate_sweep_next":            "no_work_left"
	"curation_actions.action_fig_review_sweep_next":        "no_work_left"
	"contract_swarm_actions.action_generate_content_batch": "edit_passed"
	"operations_actions.action_judge_task_completion":      "judged"
	"extraction_actions.action_pdf_extract_sweep_next":     "no_work_left"
	"mission_actions.action_structural_sweep_next":         "edit_passed, file_checks or file_gone"
	"mission_actions.apply_startup_verdict":                "startup_run"
	"milestones.apply_status":                              "no_work_left"
	"milestones.sync_goals":                                "no_work_left"
}

mission_triggers: [string]: {
	what: string
	by: [#Writer, ...#Writer]
}
mission_triggers: {
	complete: {
		what: "a goal is completed"
		by: [for w in _by_play_test {w}, for w in _by_checks {w}, for w, _ in _otherwise {w}]
	}
	"complete.play_test": {what: "a goal is completed by a play test", by: _by_play_test}
	"complete.acceptance_checks": {what: "a goal is completed by its checks alone", by: _by_checks}
	reopen: {what: "a completed goal is opened again", by: ["models.reopen"]}
	pass_quality_gate: {what: "the quality gate is satisfied", by: ["models.pass_quality_gate"]}
	fix_booked: {
		what: "an edit or setup round that ran is booked, landed or not"
		by: ["mission_actions._sweep_after_file_ops", "mission_actions._sweep_after_project_ops"]
	}
	escalate: {what: "the goal is escalated", by: ["diagnosis_session_actions.action_goal_search_gate"]}
	criterion_added: {what: "something more is asked of the goal", by: ["obligations.carry_out"]}
	retire: {
		what: "one check of a goal is given up"
		by: ["pipeline_actions.action_reconcile_acceptance", "contention_actions._retire_checks"]
	}
	archive: {what: "records are moved to their files", by: ["archive.archive_mission_overflow"]}
	planned: {what: "the mission got its functional goals", by: ["mission_actions.action_derive_project_goals"]}
	design_pass: {what: "the planner has read it", by: ["mission_actions.action_derive_directive_goals"]}
}

// ── The goal's life ─────────────────────────────────────────────────

mission_fields: [string]: #FieldRuling
mission_fields: {
	"goals[].status": {
		ruling: "owner"
		why:    "it follows from two records, `completed` and `reopened`: only complete(goal, by) and reopen(goal, by, evidence) write them"
		by: ["models.reopen"]
		owed: {
			for w in _by_play_test {(w): "completes it: complete(goal, play_test)"}
			for w in _by_checks {(w): "completes it: complete(goal, acceptance_checks)"}
			for w, by in _otherwise
			if w != "curation_actions.action_curate_sweep_next" && w != "milestones.apply_status" {
				(w): "completes it: complete(goal, \(by))"
			}
			"curation_actions.action_curate_sweep_next":              "completes the curation goal, and sets the word itself to reopen the figure reviews"
			"milestones.apply_status":                                "sets the word both ways, as the measure is met or not"
			"curation_actions.action_reopen_curation_goal":           "sets the word itself: reopen(goal, by, evidence)"
			"extraction_actions.action_reopen_extraction_goal":       "sets the word itself: reopen(goal, by, evidence)"
			"research_plan_actions.action_harvest_research_findings": "sets the word itself on the corpus goal: reopen(goal, by, evidence)"
		}
	}
	"goals[].reports": {
		ruling: "append"
		why:    "the rounds worked on the goal; a reopen hands them to the archive by way of retired_reports"
		cleared_by: ["reopen", "archive"]
		allows: "mission_actions._park_unjudged": "moves the last ones, which judged nothing, to retired_reports"
	}
	"goals[].retired_reports": {
		ruling: "append"
		why:    "reports a reopened goal no longer acts on, on their way to the archive"
		cleared_by: ["archive"]
	}
	"goals[].failed_attempts": {
		ruling: "append"
		why:    "a bound must not be counted from it: the archive empties it when the goal completes"
		cleared_by: ["archive"]
	}
	"goals[].reports_archived": {
		ruling: "count"
		why:    "how many reports the archive holds of the goal"
		by: ["archive.archive_mission_overflow"]
		cleared_by: []
	}
	"goals[].regression_reopened": {
		ruling:  "goes"
		becomes: "reopened.by and completed.by"
		why:     "it means two things at once: a check reopened this goal, and a check may close it again"
		by: [
			"contention_actions._close",
			"mission_actions._reopen_structural_goal",
			"mission_actions._verify_only_recert",
			"mission_actions.action_regression_sweep",
			"mission_actions.action_structural_sweep_next",
			"mission_actions.complete_functional_goal",
		]
	}
	"goals[].regression_check_failed": {
		ruling:  "goes"
		becomes: "reopened.by == regression_check"
		why:     "goal admission asks it alone, so it goes with that record and not before"
		by: [
			"contention_actions._close",
			"mission_actions._verify_only_recert",
			"mission_actions.action_regression_sweep",
			"mission_actions.complete_functional_goal",
		]
	}
	"goals[].regression_autocompleted": {
		ruling:  "goes"
		becomes: "completed.by == acceptance_checks"
		why:     "it says that a check, not a play test, last completed the goal"
		by: [
			"mission_actions._verify_only_recert",
			"mission_actions.action_regression_sweep",
			"mission_actions.complete_functional_goal",
		]
	}
	"goals[].last_completed_at": {
		ruling:  "goes"
		becomes: "completed.at"
		why:     "stamped late, and never for a goal completed without a report"
		by: ["archive.archive_mission_overflow", "milestones.apply_status", "models.reopen"]
	}
	"goals[].capability_absent": {
		ruling: "widen"
		to:     false
		why:    "the goal is made with it; once the feature is there it is never absent again"
		cleared_by: ["complete.play_test", "complete.acceptance_checks"]
	}
	"goals[].filed": {
		ruling: "once"
		why:    "who filed the goal, when, and the round and finding behind it"
	}
	"goals[].description": {
		ruling: "owner"
		why:    "the goal's maker writes it; the brief and the contract text are shown from the design, not copied in"
		by: ["milestones.sync_goals"]
		owed: {
			"mission_actions.action_derive_project_goals": "replaces a module's text by its data file's brief"
			"contract_swarm_actions._enrich_data_goals":   "copies the contract's text in"
		}
	}
	"goals[].added_criteria": {
		ruling: "append"
		why:    "what was asked of the goal after it was filed; not in pass_criteria, which the polish harvest replaces"
		by: ["obligations._ask"]
	}
	"goals[].repro_commands": {ruling: "latest", why: "what the newest probe typed, with verification_evidence"}
	"goals[].verification_evidence": {ruling: "latest", why: "what the newest probe printed, with repro_commands"}

	// ── The goal's checks and its authored test ──────────────────────

	"goals[].acceptance_checks": {
		ruling: "owner"
		why:    "derived checks have one owner and the authored one another; any other change gives a check up: retire(check, why)"
		by: ["authored_test_actions._store", "pipeline_actions.ground_goal_acceptance"]
		owed: {
			"contention_actions._retire_checks":            "takes the checks of a goal that lost out: retire(check, why)"
			"mission_actions._authored_test_at_landing":    "switches the authored check off: retire(check, why)"
			"pipeline_actions.action_gate_goal_acceptance": "switches the authored check off: retire(check, why)"
			"pipeline_actions.action_reconcile_acceptance": "switches one off and takes another out: retire(check, why)"
			"mission_actions._sweep_first_test":            "adds a required check no grounding saw"
		}
	}
	"goals[].acceptance_grounded": {
		ruling: "owner"
		why:    "set by whoever owns acceptance_checks"
		by: ["pipeline_actions.ground_goal_acceptance"]
		owed: {
			"pipeline_actions.action_reconcile_acceptance": "clears it when it gives a check up: retire(check, why)"
			"obligations.carry_out":                        "clears it so that a check is derived for the criterion added"
		}
	}
	"goals[].acceptance_conflicts": {
		ruling: "count"
		why:    "for each check, how often the behaviour passed and the check failed; at the limit the check is given up"
		cleared_by: ["retire"]
	}
	"goals[].acceptance_derive_attempts": {
		ruling: "count"
		why:    "tries at deriving checks that gave none; a new thing to derive starts again"
		cleared_by: ["criterion_added", "retire"]
		not_yet: ["retire"]
	}
	"goals[].authored_test": {
		ruling: "owner"
		why:    "one makes the record, the landing step puts its result in"
		by: ["authored_test_actions._store", "mission_actions._authored_test_at_landing"]
	}
	"goals[].authored_test_attempts": {ruling: "count", why: "tries at writing a test; the gate stops at two", cleared_by: []}
	"goals[].lint_reviewed": {
		ruling: "widen"
		why:    "lint findings had their one pass; a reopened goal gets no second one"
		by: ["check_policy.spend"]
		cleared_by: []
		owed: "contract_swarm_actions.action_swarm_diagnose_batch": "sets the mark itself: check_policy.spend"
	}
	"goals[].import_reviewed": {
		ruling: "widen"
		why:    "the same for imports"
		by: ["check_policy.spend"]
		cleared_by: []
	}

	// ── The goal's counts and bookmarks ──────────────────────────────

	"goals[].gate_failures": {
		ruling: "count"
		why:    "how often the quality gate failed with this goal's finding since it last passed; it outlives a completion on purpose"
		cleared_by: ["pass_quality_gate"]
		allows: {
			"admission_actions._book":                         "a goal filed from the gate starts at 1: this run is the first to fail on it"
			"mission_actions.action_harvest_quality_findings": "as above, for a red test and for the gate that failed without naming a finding"
		}
	}
	"goals[].round_failures": {
		ruling: "count"
		why:    "dispatches that fixed nothing since this quality goal last opened"
		cleared_by: ["complete"]
	}
	"goals[].retest_streak": {
		ruling: "count"
		why:    "re-tests in a row without a fix; at the limit the harness is suspected"
		cleared_by: ["fix_booked", "complete.acceptance_checks", "escalate"]
		owed: "diagnosis_session_actions.action_store_goal_search_findings": "puts back what an escalation that never started had cleared: it is booked once it has started"
	}
	"goals[].escalation_count": {
		ruling: "count"
		why:    "the third one goes to the boss model"
		by: ["diagnosis_session_actions.action_goal_search_gate"]
		cleared_by: []
		owed: "diagnosis_session_actions.action_store_goal_search_findings": "takes back one that never started: it is booked once it has started"
	}
	"goals[].last_escalation_attempts": {
		ruling: "owner"
		why:    "a bookmark into failed_attempts, so it goes with them"
		by: ["diagnosis_session_actions.action_goal_search_gate"]
		cleared_by: ["archive"]
		owed: "diagnosis_session_actions.action_store_goal_search_findings": "puts back the one before an escalation that never started"
	}
	"goals[].creation_parked_at": {
		ruling: "owner"
		why:    "a bookmark into failed_attempts: the creation rounds at which the mission last parked on this file"
		by: ["mission_actions._bounded_creation"]
		cleared_by: ["archive"]
		not_yet: ["archive"]
	}
	"goals[].shape_refutes": {ruling: "count", why: "a shape finding raised on a goal that passed; at two it is ignored", cleared_by: []}
	"goals[].batch_triaged": {ruling: "widen", why: "the triage burst has seen this goal", cleared_by: []}

	// ── What diagnoses and searches left on the goal ─────────────────

	"goals[].diagnosis_traced": {
		ruling: "owner"
		why:    "the symbols earlier diagnoses read; two functions of one step"
		by: ["diagnosis_session_actions._persist_ledgers", "diagnosis_session_actions.action_conclude_diagnosis"]
		cleared_by: ["archive"]
	}
	"goals[].diagnosis_unresolved": {
		ruling: "owner"
		why:    "the symbols they looked for and did not find; as above"
		by: ["diagnosis_session_actions._persist_ledgers", "diagnosis_session_actions.action_conclude_diagnosis"]
		cleared_by: ["archive"]
	}
	"goals[].search_findings": {
		ruling: "append"
		why:    "one entry a source; the goal keeps the last five, older ones go to the archive"
		cleared_by: []
		owed: {
			"mission_actions.action_store_env_escalation_findings":        "replaces the one text, and with it the other escalation's"
			"diagnosis_session_actions.action_store_goal_search_findings": "replaces the one text, with a placeholder when it found nothing"
		}
	}
	"goals[].search_findings_source": {
		ruling:  "goes"
		becomes: "part of an entry of search_findings"
		why:     "it only says which of the two wrote last"
		by: ["diagnosis_session_actions.action_store_goal_search_findings", "mission_actions.action_store_env_escalation_findings"]
	}

	// ── Work that waits ──────────────────────────────────────────────

	"goals": {
		ruling: "append"
		why:    "replaced only by the first design"
		allows: "mission_actions.action_derive_project_goals": "the first design's goals; that none exist yet is not checked"
	}
	"proposals": {
		ruling: "owner"
		why:    "what was proposed as a goal and what became of it: appended, and an entry replaced whole by its next state"
		by: ["ledger.propose", "ledger._replace"]
	}
	"pending_directive": {
		ruling: "append"
		why:    "one entry an author, each naming it; emptied only by the design pass that read them"
		cleared_by: ["design_pass"]
		owed: {
			"contention_actions._add_direction":             "joins its text to the one field"
			"polish_actions.action_harvest_polish_findings": "joins its text to the one field"
			"mission_actions.action_persist_routing":        "replaces what waits by the objective"
			"ouroboros.cmd_mission_reopen":                  "replaces what waits by the new directive"
		}
	}
	"pending_directive_round": {
		ruling:  "goes"
		becomes: "the round of an entry of pending_directive"
		why:     "it says that the directive carries a consumer round's design questions"
		by: ["contention_actions.rule_on_reversal", "mission_actions.action_derive_directive_goals", "polish_actions.action_harvest_polish_findings"]
	}
	"pending_warnings": {
		ruling: "owner"
		why:    "raise_warning finds the one there is, re-arms it and gives it up after its attempts"
		by: ["models.raise_warning"]
		owed: {
			"pipeline_actions.action_gate_goal_acceptance": "appends a record itself, so one finding can stand twice"
			"pipeline_actions.action_reconcile_acceptance": "appends a record itself, so one finding can stand twice"
		}
	}
	"pending_warnings[].status": {
		ruling: "transition"
		why:    "pending, dispatched, abandoned"
		changes: {
			"raised, or given up": ["models.raise_warning"]
			"sent to a diagnosis": ["models.dispatch_warning"]
		}
	}
	"pending_warnings[].attempts": {ruling: "count", why: "diagnoses spent on it", by: ["models.dispatch_warning"], cleared_by: []}
	"reopen_pairs[].state": {
		ruling: "transition"
		why:    "counting, held, then resolved or unreconciled"
		changes: {
			held: ["reopen_pairs.record_reopen"]
			resolved: ["contention_actions.action_apply_contention_resolution"]
			unreconciled: ["contention_actions._unreconciled"]
		}
	}
	"reopen_pairs[].count": {ruling: "count", why: "how often work on the one reopened the other", by: ["reopen_pairs.record_reopen"], cleared_by: []}
	"consumer_session": {
		ruling: "owner"
		why:    "the transcript of the last consumer round that led to proposals"
		by: ["polish_actions.action_harvest_polish_findings"]
	}
	"common_cause_seen": {
		ruling: "append"
		why:    "the common causes already escalated"
		allows: {
			"mission_actions.action_regression_sweep":              "drops the ones that stand no more"
			"mission_actions.action_store_env_escalation_findings": "takes out the one whose escalation never started"
		}
	}

	// ── The mission ──────────────────────────────────────────────────

	"status": {
		ruling: "transition"
		why:    "by the operator's events and the finishing step"
		changes: {
			parked: ["loop.run_agent", "mission_actions.action_park_on_gate_fault"]
			"by an event": ["mission_actions.action_handle_events"]
			"by a command": ["ouroboros.cmd_mission_reopen", "ouroboros.cmd_mission_resume", "ouroboros.cmd_start"]
			"ceiling raised": ["flow_sets.reopen_for_raised_ceiling"]
			finished: ["mission_actions.action_finalize_mission"]
		}
	}
	"architecture": {ruling: "latest", why: "through store_design, where a design's invariants are to be checked"}
	"architecture.coherence_attempts": {ruling: "count", why: "verdicts on this design; a new design is a new record", cleared_by: []}
	"quality_verified": {
		ruling: "owner"
		why:    "one method says that the gate is satisfied; a reopened goal takes it back"
		by: ["models.pass_quality_gate"]
		cleared_by: ["reopen"]
		not_yet: ["reopen"]
		owed: {
			"admission_actions._book":                       "takes it back itself when a goal is filed or reopened"
			"contention_actions.rule_on_reversal":           "takes it back itself when a ruling files a goal"
			"polish_actions.action_harvest_polish_findings": "takes it back itself when a round changes something"
			"flow_sets.reopen_for_raised_ceiling":           "sets it by name for a phase the mission had passed"
		}
	}
	"environment_verified": {
		ruling: "widen"
		// Not yet seen by the operator: the scan could not follow the second writer before S3.
		why: "the project was set up; a mission that had passed the phase gets it back with a raised ceiling"
		cleared_by: []
	}
	"tests_verified": {
		ruling: "widen"
		// As above.
		why: "its test suite was looked at; a mission that had passed the phase gets it back with a raised ceiling"
		cleared_by: []
	}
	"regression_dirty": {
		ruling: "transition"
		why:    "a latch with one writer on each side"
		changes: {
			"an edit landed": ["reporting_actions.action_attach_directive_report"]
			swept: ["mission_actions.action_regression_sweep"]
		}
	}
	"pending_return": {
		ruling: "transition"
		why:    "what a parked flow was to hand over"
		changes: {
			parked: ["loop.run_agent"]
			taken: ["mission_runner.take_pending_return"]
		}
	}
	"notes": {
		ruling: "append"
		why:    "the archive trims it"
		cleared_by: ["archive"]
		owed: {
			for w in ["mission_actions.action_harvest_quality_findings", "mission_actions.action_park_on_gate_fault", "research_plan_actions.action_harvest_research_findings"] {
				(w): "takes the list over from the saved mission, or its own save would lose the gate's notes"
			}
		}
	}

	"updated_at": {ruling: "owner", why: "written with every save and every operation", by: ["manager.apply_ops", "manager.save_mission"]}
	"cycles_consumed": {ruling: "count", why: "the loop's own; no step writes it", by: ["loop._book_cycles", "loop.run_agent"], cleared_by: []}
	"reopen_count": {ruling: "count", why: "how often the mission was reopened by hand", by: ["ouroboros.cmd_mission_reopen"], cleared_by: []}
	"polish_entries": {ruling: "count", why: "consumer rounds spent", cleared_by: []}
	"plans_without_goals": {ruling: "count", why: "planning rounds in a row that gave no functional goals; at the limit the mission parks", cleared_by: ["planned"]}
	"seam_gate_tries": {
		ruling: "count"
		why:    "for each file, the dispatches the seam gate sent for it; a fault that comes back later starts with fewer"
		by: ["mission_actions._phase_exit_seam_gate"]
		cleared_by: []
	}
	"refuted_claims": {
		ruling: "count"
		why:    "for each finding, how often the gate's probes refuted it; at two it is taken for noise"
		by: ["mission_actions.count_refuted_claims"]
		cleared_by: []
	}
	"structural_batch_sent": {ruling: "widen", why: "the one batch of the structural phase; a new design gets no second", cleared_by: []}
	"content_batch_sent": {ruling: "widen", why: "the same for the data files", cleared_by: []}
	"task_definition.attempts": {ruling: "count", why: "rounds an ops task was judged not done", cleared_by: []}
}

// ── Where the scan is wrong ─────────────────────────────────────────
//
// mission_units.cue is written by a walk that ignores the order of statements.
// Where the review found it wrong, an entry here says so and why, and the path
// is left out. An entry nothing needs is an error.

#Corrections: [string]: {
	not_read?: [string]:    string & !=""
	not_written?: [string]: string & !=""
}

mission_corrections: #Corrections & {
	derive_project_goals: not_read: "architecture.*":        "one log line prints the whole design; nothing is done with it"
	format_architecture_summary: not_read: "architecture.*": "the last line prints a source that is neither a dict nor a design"
	format_mission_meta: not_read: {
		"*":        "it prints one field, the one its step names"
		"config.*": "as above: a field of the settings, not the settings"
	}
	// Both check files for no one goal: without a goal_id nobody's pass is spent.
	check_session_file: {
		not_read: "goals[].{id,import_reviewed,lint_reviewed}": "it hands the checks no goal_id"
		not_written: "goals[].{import_reviewed,lint_reviewed}": "it hands the checks no goal_id"
	}
	run_batch_file_checks: {
		not_read: "goals[].{id,import_reviewed,lint_reviewed}": "it hands the checks no goal_id"
		not_written: "goals[].{import_reviewed,lint_reviewed}": "it hands the checks no goal_id"
	}
}
