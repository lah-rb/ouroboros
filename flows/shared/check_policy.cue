// check_policy.cue — what a failed check means.
//
// One rule per check kind (the `tier` a check row carries). Three sites read
// it through one function (agent/check_policy.py verdict): the write flow
// (file_ops run_checks, with the dispatch goal's review record), the
// structural sweep (a goal's last report, its auto-completion and the
// one-pass directive) and the verify-only re-certification of a reopened
// goal. Same findings, same review record: same answer on all three.
//
// A rule says:
//   blocks  does a failure stop the goal from completing.
//   passes  for a rule that blocks: "until_fixed" (it blocks every time it is
//           found) or 1 (it blocks for one repair pass; after that the goal
//           proceeds and the finding is recorded as a note). A rule that does
//           not block records its finding as a note at once (passes 0). The
//           goal records one pass per kind (GoalRecord.import_reviewed and
//           lint_reviewed), so only import and lint can take 1.
//   shown   what the model is shown for a failure: "output" (the check's own
//           output) or "findings" (one line per finding: file:line, the rule
//           code, the tool's message).
//   codes   per-code rules that replace the kind's rule for findings with
//           that code. Only lint findings carry a code (ruff's rule codes).
//
// The list order is the precedence: the first kind whose failure blocks names
// the block reason (syntax before import before lint, as the sweep's
// directives expect).

package ouroboros

#CheckRule: {
	blocks: bool
	passes: 0 | 1 | "until_fixed"
	if blocks {passes: 1 | "until_fixed"}
	if !blocks {passes: 0}
}

#CheckKindRule: {
	#CheckRule
	kind:  string & =~"^[a-z_]+$"
	shown: "output" | "findings"
	codes: [=~"^[A-Za-z0-9-]+$"]: #CheckRule
}

_check_until_fixed: {blocks: true, passes: "until_fixed"}
_check_one_pass: {blocks: true, passes: 1}
// A note: never blocks and spends no pass; the finding is recorded as a note
// on the file, shown to the model the next time it edits that file.
_check_note: {blocks: false, passes: 0}

check_policy: rules: [...#CheckKindRule]
check_policy: rules: [
	// The file does not parse or compile.
	{kind: "syntax", _check_until_fixed, shown: "output", codes: {}},
	// The module does not import. One pass: a module it depends on may simply
	// not be written yet, and that resolves on its own.
	{kind: "import", blocks: true, passes: 1, shown: "output", codes: {}},
	// A finding `ruff check --fix` left. One pass, except the codes below.
	//
	// The per-code values are measured: the lint-policy probe
	// (dev/lint_policy_probe, 73 seeded programs, each finding forced to block
	// and put through the real fix path on muse; run 2026-12-12, rows and
	// workspaces in ~/tmp/lint_probe/live1).
	{
		kind:   "lint"
		blocks: true
		passes: 1
		shown:  "findings"
		codes: {
			// A note. The 8 E-code cases held no defect and took 3 to 42 turns
			// (155 in all); 2 looped to the cycle cap, one leaving a new F811.
			// F401 reaches the model only in a package __init__ (`--fix`
			// removes it elsewhere), where it is usually a re-export: one fix
			// broke a working re-export, the other left the real defect.
			E402: _check_note // module-import-not-at-top-of-file
			E741: _check_note // ambiguous-variable-name
			E742: _check_note // ambiguous-class-name
			E743: _check_note // ambiguous-function-name
			F401: _check_note // unused-import

			// One pass, then a note (as every code this table does not name).
			// 33 cases: each finding gone at the first write, 3 to 31 turns
			// (139 in all), no loop; 3 fixes left the defect behind the finding
			// and 1 changed a working program, so a finding left after its pass
			// is no reason to hold the goal.
			E711: _check_one_pass // none-comparison
			E712: _check_one_pass // true-false-comparison
			E721: _check_one_pass // type-comparison
			E722: _check_one_pass // bare-except
			E731: _check_one_pass // lambda-assignment
			F402: _check_one_pass // import-shadowed-by-loop-var
			F403: _check_one_pass // undefined-local-with-import-star
			F405: _check_one_pass // undefined-local-with-import-star-usage
			F601: _check_one_pass // multi-value-repeated-key-literal
			F602: _check_one_pass // multi-value-repeated-key-variable
			F631: _check_one_pass // assert-tuple
			F634: _check_one_pass // if-tuple
			F722: _check_one_pass // forward-annotation-syntax-error
			F822: _check_one_pass // undefined-export (a name in __all__)
			F841: _check_one_pass // unused-variable
			F842: _check_one_pass // unused-annotation

			// Blocks until fixed. 30 cases, 28 of them crashes or wrong output.
			// The format-string codes were fixed at the first write in 3 to 8
			// turns; F821 (a NameError wherever the line runs), F823 (a local
			// read before assignment) and F811 (the first definition is dead)
			// are the costly ones (F821 3 cases 91 turns, F811 3 cases 68
			// turns, 3 loops), and leaving them ships the defect.
			F501: _check_until_fixed // percent-format-invalid-format
			F502: _check_until_fixed // percent-format-expected-mapping
			F503: _check_until_fixed // percent-format-expected-sequence
			F505: _check_until_fixed // percent-format-missing-argument
			F506: _check_until_fixed // percent-format-mixed-positional-and-named
			F507: _check_until_fixed // percent-format-positional-count-mismatch
			F509: _check_until_fixed // percent-format-unsupported-format-character
			F521: _check_until_fixed // string-dot-format-invalid-format
			F524: _check_until_fixed // string-dot-format-missing-arguments
			F525: _check_until_fixed // string-dot-format-mixing-automatic
			F633: _check_until_fixed // invalid-print-syntax
			F823: _check_until_fixed // undefined-local (used before assignment)
			F821: _check_until_fixed // undefined-name
			F811: _check_until_fixed // redefined-while-unused
		}
	},
	// The program's smoke command fails after the write (run once the
	// environment is verified).
	{kind: "smoke", _check_until_fixed, shown: "output", codes: {}},
	// The cross-file structural gates of a batch or session build.
	{kind: "graph_placement", _check_until_fixed, shown: "output", codes: {}},
	{kind: "data_boundary", _check_until_fixed, shown: "output", codes: {}},
	{kind: "transfer_shape", _check_until_fixed, shown: "output", codes: {}},
	{kind: "field_vocabulary", _check_until_fixed, shown: "output", codes: {}},
	{kind: "typecheck", _check_until_fixed, shown: "output", codes: {}},
	{kind: "doctest", _check_until_fixed, shown: "output", codes: {}},
	{kind: "cross_file", _check_until_fixed, shown: "output", codes: {}},
]
