# Escalate probe

A real model through escalate's `work` → `propose_fix` → `draft_proposal` → `do_propose`, entered the way a mission
enters it today.

Why a seeded workspace: every escalation on record (2026-12-05 to 12-12) was started by file_ops' `self_correct`,
removed on 2026-12-12 (70110211). Escalate's callers now are diagnose_issue's stuck-goal gate (a goal with two failed
fix attempts), project_ops' failed dependency install and the regression sweep's common cause, and no recorded run
since has reached any of them (the lint-policy probe's reruns live3, live4, live5 and tsplit1 ran diagnose_issue 32
times; its gate never fired).

- `probe.py` seeds a three-file program with one real defect (`restock()` overwrites a stock count instead of adding
  to it; `python check_restock.py` fails with a real AssertionError) and a code_core mission whose functional goal has
  two failed fix attempts on record, the gate's own condition. web_research is off, so the run is hermetic. No
  threshold is lowered and no knob is set.
- It runs the real compiled `diagnose_issue` from its entry with mission_control's dispatch inputs: `search_gate`
  fires, `do_escalate` runs the whole escalate sub-flow on the model, `store_search_findings` stores the summary. It
  stops where the diagnosis would begin (`execute_flow` max_steps 3; the sessions are released).
- Whether the model picks `propose_fix` is the model's choice; `--repeat` gives it fresh tries.

```
uv run python dev/escalate_probe/probe.py --check      # seeding, route and a scripted run; no model
uv run python dev/escalate_probe/probe.py --endpoint http://localhost:8008/graphql \
    --work-dir ~/tmp/escalate_probe --run live1 --repeat 3
uv run ouroboros.py history ls --working-dir ~/tmp/escalate_probe/live1/attempt-1 --limit 50
```

`--check` fails (exit 1, a `BAD` line each) when the seeded program has no defect, the fix does not pass the check,
the gate does not fire on the seeded goal, the mission could search the web, the compiled route
diagnose_issue → escalate → `draft_proposal` → `do_propose` has changed, or the scripted run does not reach a recorded
proposal with the menu limited (32,768) and the text turn uncapped and the program file untouched.

A live pass, per attempt:

```
── attempt 1: PASS: propose_fix -> draft_proposal -> do_propose recorded
   work picks → ['do_read', 'draft_proposal', 'conclude']
   do_propose: escalation turn 2
   turn work (attempt 1): … tokens, max_tokens 32768
   turn draft_proposal (attempt 1): … tokens, max_tokens none
   …
   program unchanged: True; stopped where the diagnosis begins
```

A work pick of `draft_proposal` is a `propose_fix` pick. `do_propose: escalation correction (n): …` means the text
turn gave no usable block (missing, cut, another file's, abbreviated). Rows go to
`<work-dir>/<run>/results.jsonl`; the exit status is 0 when at least one attempt recorded a proposal.
