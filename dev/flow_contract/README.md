# flow_contract: what a field-level flow contract would have to declare

`PLAN.md` is the plan for the change, `QUESTIONS.md` the decisions it needs and has, `FIELD_RULINGS.md` the ruling,
proposed or given, for every field with several writers, `GOAL_MARKS.md` the audit of a goal's marks. The rest is the measurements behind
them (2026-12-30). Nothing here runs in a mission, and `ouroboros.py lint-flows` does not run it.

- `fields.py` walks an action's, a formatter's or a projection's source and names the mission, goal and architecture
  fields it reads and writes, through helpers, searches and accessors. It ignores the order of statements, so it can
  name a field a branch never reaches; where it loses a record it says so (`unseen`).
- `table.py` runs it over every compiled step and turns the result into field -> writers -> readers.
- `recorder.py` records the same while code runs (`Recorder`), compares the mission before and after a unit
  (`ChangeWatch`), and the context keys and params a step asks for
  without declaring them (`InputWatch`). `pytest_plugin.py` does it under the test suite.
- `runs.py` reads what the steps of finished missions published from their history.
- `pairing.py` says for every declared input whether it is there on every path, on some or on none.
- `proof.py` asks how many mission reads have a write on every path; `states.py` what else makes a read sure (its type,
  the mission's state, a record's invariant) and holds the invariants against saved missions.
- `readers.py` says which stored fields some step reads for more than a log line or the field itself: half of the guard
  in `tests/test_stored_fields_have_readers.py`.
- `snapshots.py` says which projections are made, read or out of date; `rulings.py` renders `FIELD_RULINGS.md` from
  `rulings.tsv` and the source.
- `statuses.py`, `carriers.py` count flow endings and what crosses outside the declared context.
- `survey.py` and `survey.tsv` match the 159 surveyed hand-off faults to the plan's stages.

Run from the repository root:

    python -m dev.flow_contract smoke SMOKE.json
    python -m pytest -q tests/test_design_gate.py -p dev.flow_contract.pytest_plugin --flow-contract TESTS.json
    python -m dev.flow_contract runs RUNS.json RUN/history/events ...
    python -m dev.flow_contract states RUN/mission.json ...
    python -m dev.flow_contract rulings
    python -m dev.flow_contract tables DIR --observed SMOKE.json TESTS.json --dry-run WORKLIST.json

For a pass over the whole suite, give the second command `tests` in place of the one file. `--dry-run` takes the
`worklist.json` of `dev/output_contract` (branch `output-dry-run`).

Limits: a change to a dict inside a list is invisible to `Recorder` (`ChangeWatch` sees it); code in other tasks of a
gather is booked on no unit; a field name taken from a table at run time (`agent/flow_sets.py`) is invisible to the
scan.
