// mission_fields.cue — what the scan of mission fields gets wrong.
//
// mission_units.cue is written from the source by a walk that ignores the
// order of statements. Where the review found it wrong, the entry here says so
// and why, and the path is left out. An entry nothing needs is an error.

package ouroboros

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
