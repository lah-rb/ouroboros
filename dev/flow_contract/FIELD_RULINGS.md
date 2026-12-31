# Fields with more than one writer: rulings

For the operator (Q11). Each entry has a ruling, why, and every function that writes the field with the lines that do it.
A ruling is PROPOSED unless the entry shows his answer. Fields whose writers disagree come first; then those that agree;
then fields with one writer that are new and need a rule all the same, and those only a record's maker sets. The rulings are in `rulings.tsv`; the snippets are
read from the source by `python -m dev.flow_contract rulings`, at the commit this file was made on.

Kinds of ruling: `owner` (one function writes it, others ask it to), `append`, `count` (only up), `widen` (never goes
back), `transition` (a named set of changes), `latest` (the last write stands).

"Writers" are functions; a function that writes a field at several places is shown at the first. A write through
`archive_overflow` is the archive moving old entries to a file. "While building" means that a step sets the field again on
a record it has made and not saved yet. "Outside any step" is the loop, the archive, the store and the command line.

## Overview

| field | writers | ruling | state |
|---|---|---|---|
| `mission.goals[].status` **(disagree)** | 21 | follows from two records, `completed` and `reopened`; only `complete(goal, by)` and `reopen(goal, by, evidence)` write them | answered |
| `mission.goals[].reports` **(disagree)** | 9 | append; emptied by `reopen` and by the archive | answered |
| `mission.goals[].regression_reopened` **(disagree)** | 6 | goes: derived from `reopened.by` and `completed.by` | answered |
| `mission.goals[].regression_check_failed` **(disagree)** | 4 | goes: it changed nothing | answered |
| `mission.goals[].regression_autocompleted` **(disagree)** | 3 | goes: it is `completed.by` | answered |
| `mission.goals[].capability_absent` **(disagree)** | 3 | widen: once False it stays False; owner `complete` | answered |
| `mission.goals[].search_findings` **(disagree)** | 2 | append, one entry a source; the goal keeps the last five, older ones go to the archive | answered |
| `mission.goals[].search_findings_source` **(disagree)** | 2 | goes: part of the entry above | answered |
| `mission.pending_warnings` **(disagree)** | 3 | owner: `raise_warning` | answered |
| `mission.pending_directive` **(disagree)** | 5 | append, one entry an author; emptied only by the design pass that read them | answered |
| `mission.goals[].acceptance_checks` **(disagree)** | 7 | owner: `ground_goal_acceptance` for derived checks, `_store` for the authored one; `retire(check, why)` for the rest | answered |
| `mission.goals[].acceptance_grounded` **(disagree)** | 3 | owner: whoever owns `acceptance_checks` | answered |
| `mission.goals[].description` **(disagree)** | 3 | owner: the goal's maker; the brief and the contract text are shown from the design, not copied in | answered |
| `mission.goals[].lint_reviewed` **(disagree)** | 2 | owner: `check_policy.spend` | answered |
| `mission.quality_verified` **(disagree)** | 4 | owner: `pass_quality_gate`; `reopen` clears it | answered |
| `mission.goals[].last_completed_at` **(disagree)** | 3 | goes: it is `completed.at` | answered |
| `mission.goals` | 14 | append; replaced only by the first design | answered |
| `mission.goals[].failed_attempts` | 7 | append; the archive moves them once the goal is complete | answered |
| `mission.goals[].gate_failures` | 3 | count; cleared by `pass_quality_gate` alone | answered |
| `mission.goals[].round_failures` | 2 | count; cleared by `complete` | answered |
| `mission.goals[].retest_streak` | 8 | transition: +1 on a retest, 0 on a fix or a pass | answered |
| `mission.goals[].retest_count` | 2 | count (only up) | answered |
| `mission.goals[].escalation_count` | 2 | count (only up) | answered |
| `mission.goals[].last_escalation_attempts` | 3 | owner: the escalation gate | answered |
| `mission.goals[].authored_test` | 2 | owner: `_store`; the landing step sets its result | answered |
| `mission.goals[].authored_test_attempts` | 2 | count (only up) | answered |
| `mission.goals[].diagnosis_traced` | 3 | owner: the diagnosis conclusion | answered |
| `mission.goals[].diagnosis_unresolved` | 3 | owner: the diagnosis conclusion | answered |
| `mission.reopen_pairs[].state` | 3 | transition: counting, held, then resolved or unreconciled | answered |
| `mission.reopen_pairs[].decision` | 2 | owner: the contention resolution | answered |
| `mission.pending_warnings[].status` | 2 | transition: pending, dispatched, abandoned | answered |
| `mission.architecture` | 2 | latest, through `store_design` | answered |
| `mission.common_cause_seen` | 2 | append; `forget(signature)` | answered |
| `mission.polish_entries` | 2 | count (only up) | answered |
| `mission.regression_dirty` | 2 | transition: an edit sets it, the sweep clears it | answered |
| `mission.dispatch_history` | 4 | append; the archive trims it | answered |
| `mission.status` | 8 | transition, by the operator's events and the finishing step | answered |
| `mission.cycles_consumed` | 2 | count (only up) | answered |
| `mission.pending_return` | 2 | transition: the loop sets it when it parks, the next start takes it | answered |
| `mission.updated_at` | 2 | owner: the store | answered |
| `mission.notes` | 40 | append; the archive trims it | answered |
| `mission.goals[].retired_reports` | 3 | append by `reopen` and `_park_unjudged`; emptied by the archive alone | answered |
| `mission.goals[].repro_commands` | 2 | latest, with `verification_evidence` | answered |
| `mission.goals[].verification_evidence` | 2 | latest, with `repro_commands` | answered |
| `mission.goals[].acceptance_derive_attempts` | 2 | count (only up); 0 when what is to be derived changes | answered |
| `mission.proposals` | 2 | owner: `agent/goal_admission/ledger.py`; append, and an entry is replaced whole by its next state | answered |
| `mission.pending_directive_round` | 3 | goes with `pending_directive`: one record holding the text and its round | answered |
| `mission.goals[].batch_triaged` | 1 | widen: set once, by the triage burst | answered |
| `mission.goals[].creation_parked_at` | 1 | owner: `_bounded_creation` | answered |
| `mission.structural_batch_sent` | 1 | widen: set once, by `apply_batch_results` | answered |
| `mission.content_batch_sent` | 1 | widen: set once, by `generate_content_batch` | answered |
| `mission.seam_gate_tries` | 1 | count, one entry a file; owner: the seam gate | answered |
| `mission.refuted_claims` | 1 | count, one entry a finding; owner: `count_refuted_claims` | answered |
| `mission.goals[].added_criteria` | 1 | append; owner: `agent/goal_admission/obligations.py` | answered |
| `mission.consumer_session` | 1 | owner: the polish harvest; the last round's stands | answered |
| `mission.goals[].filed` | 0 | owner: the goal's maker (`agent/goal_factory.py`), once; the model refuses a second write | answered |

## Writers disagree

### `mission.goals[].status`

**follows from two records, `completed` and `reopened`; only `complete(goal, by)` and `reopen(goal, by, evidence)` write them**

Since r107 `GoalRecord.reopen()` opens a goal and clears its old reports, and eight places use it. Five others still set
the word themselves (curation twice, extraction, the research corpus goal twice), and no reopening says who did it or on
what evidence. Completing has no such method: 17 functions set the word, and each does its own part of the rest.
`complete_functional_goal` also clears the regression marks and `capability_absent`; its comment calls that mandatory,
because a later reopen must not inherit them. The completions in the structural report, the batch, the content batch,
the removed file, the first test and the quality sweep leave them. Milestones follow their counts both ways, through the
same two operations.

**Answer:** Agreed. We will probably want to define a fairly strict schema here. and, on the schema's shape, "agreed"
(2026-12-31). At the reopen limit the goal reads as open while the mission is parked on it, and a resume works it once
more: "agreed", being built on `r108-fixes`.

- `action_apply_batch_results`, `agent/actions/batch_structural_actions.py:1661`

  ```python
  decision = check_policy.goal_verdict(goal, report.check_findings)
  if passed and decision.block is None:
      goal.status = "complete"
  ```

- `_close`, `agent/actions/contention_actions.py:218`

  ```python
  goal.status = "complete"
  ```

- `action_generate_content_batch`, `agent/actions/contract_swarm_actions.py:1937`

  ```python
  )
  if passed:
      goal.status = "complete"
  ```

- `action_fig_review_sweep_next`, `agent/actions/curation_actions.py:4455`

  ```python
  batch = _fig_batch(databank)
  if not batch:
      goal.status = "complete"
  ```

- `action_curate_sweep_next`, `agent/actions/curation_actions.py:4752`

  ```python
  reopened = [g for g in mission.goals if g.type == "fig_review"]
  for g in reopened:
      g.status = "incomplete"
  ```

- `action_reopen_curation_goal`, `agent/actions/curation_actions.py:5511`

  ```python
  for g in mission.goals:
      if g.type in ("fig_review", "curate") and g.status == "complete":
          g.status = "incomplete"
  ```

- `action_pdf_extract_sweep_next`, `agent/actions/extraction_actions.py:1111`

  ```python
  batch = (retry + fresh)[:EXTRACT_BATCH_SIZE]
  if not batch:
      goal.status = "complete"
  ```

- `action_reopen_extraction_goal`, `agent/actions/extraction_actions.py:1901`

  ```python
  for g in mission.goals:
      if g.type == "pdf_extract" and g.status == "complete":
          g.status = "incomplete"
  ```

- `action_structural_sweep_next`, `agent/actions/mission_actions.py:2704`

  ```python
  if not file_exists:
      if getattr(goal, "origin", "") == "create_backfill":
          goal.status = "complete"
  ```

- `_sweep_first_test`, `agent/actions/mission_actions.py:3668`

  ```python
      effects, mission, run_command
  ):
      goal.status = "complete"
  ```

- `_verify_only_recert`, `agent/actions/mission_actions.py:4895`

  ```python
          if res.return_code != 0 or getattr(res, "timed_out", False):
              return False
  goal.status = "complete"
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4913`

  ```python
  goal.status = "complete"
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6674`

  ```python
  if not all(r["passed"] for _, r in rows):
      continue  # still failing -> stays reopened (no-op)
  goal.status = "complete"  # AUTO-COMPLETE (do NOT re-derive)
  ```

- `apply_startup_verdict`, `agent/actions/mission_actions.py:68`

  ```python
  ):
      if started:
          g.status = "complete"
  ```

- `_close_quality_goal`, `agent/actions/mission_actions.py:7188`

  ```python
  goal.status = "complete"
  ```

- `action_judge_task_completion`, `agent/actions/operations_actions.py:573`

  ```python
  done = checks_passed and judge_done
  if done and task_goal is not None:
      task_goal.status = "complete"
  ```

- `_maybe_complete_goal`, `agent/actions/reporting_actions.py:566`

  ```python
  if flow_role(report_flow) in STRUCTURAL_WRITER_ROLES and report_status == "success":
      if check_policy.block_reason(goal, last_report.check_findings) is None:
          goal.status = "complete"
  ```

- `action_harvest_research_findings`, `agent/actions/research_plan_actions.py:313`

  ```python
  corpus = by_sig.get(CORPUS_GOAL_SIGNATURE)
  if corpus is not None and corpus.status == "complete":
      corpus.status = "incomplete"
  ```

- `sync_goals`, `agent/milestones.py:137`

  ```python
  if sig not in wanted and not g.milestone.get("retired"):
      g.milestone = {**g.milestone, "retired": True}
      g.status = "complete"
  ```

- `apply_status`, `agent/milestones.py:152`

  ```python
  status = "complete" if m["met"] else "incomplete"
  if g.status != status:
      g.status = status
  ```

- `reopen`, `agent/persistence/models.py:861`

  ```python
  self.retired_reports += self.reports
  self.reports = []
  self.status = "incomplete"
  ```


### `mission.goals[].reports`

**append; emptied by `reopen` and by the archive**

Since r107 only `reopen` and the archive empty the list; the two hand-written clearings are gone. `reopen` still throws
the reports away: the archive has them only if it ran while the goal was complete.

**Answer:** agreed, and that a reopen archives the reports it drops instead of throwing them away: "agreed"
(2026-12-31). Being built on `r108-fixes`.

- `action_apply_batch_results`, `agent/actions/batch_structural_actions.py:1658`

  ```python
      terminal_output=(checks.get("output") or ""),
  )
  goal.reports.append(report)
  ```

- `action_generate_content_batch`, `agent/actions/contract_swarm_actions.py:1919`

  ```python
  passed = outcome["ok"] and written
  detail = outcome["error"] or (write_err or "")
  goal.reports.append(
      DirectiveReport(
          flow="create_content_batch",
  ```

- `action_swarm_diagnose_batch`, `agent/actions/contract_swarm_actions.py:2257`

  ```python
  if kind not in ("fix", "module_fix"):
      kind = "fix"
  goal.reports.append(
      DirectiveReport(
          flow="diagnose_batch",
  ```

- `_park_unjudged`, `agent/actions/mission_actions.py:5055`

  ```python
  goal.retired_reports += reports
  del goal.reports[-len(reports) :]
  ```

- `action_record_unresolved_fix_target`, `agent/actions/mission_actions.py:7461`

  ```python
          observations=f"Target resolution got no answer ({cause}); no goal to record it on",
      )
  goal.reports.append(
      DirectiveReport(
          flow=UNRESOLVED_TARGET_FLOW,
  ```

- `action_attach_directive_report`, `agent/actions/reporting_actions.py:746`

  ```python
  for goal in mission.goals:
      if goal.id == last_goal_id:
          goal.reports.append(report)
  ```

- `action_book_survey_results`, `agent/actions/survey_actions.py:352`

  ```python
      )
      continue
  goal.reports.append(_report_for(entry))
  ```

- `reopen`, `agent/persistence/models.py:860`

  ```python
      self.last_completed_at = _now_iso()
  self.retired_reports += self.reports
  self.reports = []
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:151` (outside any step)

  ```python
      attempts
  )
  goal.reports = []
  ```


### `mission.goals[].regression_reopened`

**goes: derived from `reopened.by` and `completed.by`**

Five readers, and it does hold weight: in five runs 245 goals were closed by checks alone because of it. But it means
two things at once (a check reopened this goal; a check may close it again), and both follow from the last reopening and
the last completion.

**Answer:** The shape makes sense, but do the marks hold their weight? and, on the audit, "agreed" (2026-12-31): the
three marks become the records `completed` and `reopened` (`GOAL_MARKS.md`). Not built yet.

- `_close`, `agent/actions/contention_actions.py:220`

  ```python
  goal.status = "complete"
  goal.superseded_by = superseded_by
  goal.regression_reopened = False
  ```

- `_reopen_structural_goal`, `agent/actions/mission_actions.py:107`

  ```python
  if sg.status == "complete":
      sg.reopen()
      sg.regression_reopened = not getattr(
          sg, "regression_autocompleted", False
      )
  ```

- `action_structural_sweep_next`, `agent/actions/mission_actions.py:2747`

  ```python
  if per_file and recert.block is None:
      goal.status = "complete"
      goal.regression_reopened = False
  ```

- `_verify_only_recert`, `agent/actions/mission_actions.py:4896`

  ```python
              return False
  goal.status = "complete"
  goal.regression_reopened = False
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4919`

  ```python
  goal.status = "complete"
  goal.regression_reopened = False
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6635`

  ```python
      continue
  goal.reopen()
  goal.regression_reopened = not getattr(
      goal, "regression_autocompleted", False
  )
  ```


### `mission.goals[].regression_check_failed`

**goes: it changed nothing**

Three readers, all of which ask `regression_reopened` first. On a functional goal the two are always set together, and
no other goal has checks, so it never changed a route in 194 reopenings.

**Answer:** The shape makes sense, but do the marks hold their weight? and, on the audit, "agreed" (2026-12-31): the
three marks become the records `completed` and `reopened` (`GOAL_MARKS.md`). Not built yet.

- `_close`, `agent/actions/contention_actions.py:221`

  ```python
  goal.superseded_by = superseded_by
  goal.regression_reopened = False
  goal.regression_check_failed = False
  ```

- `_verify_only_recert`, `agent/actions/mission_actions.py:4897`

  ```python
  goal.status = "complete"
  goal.regression_reopened = False
  goal.regression_check_failed = False
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4921`

  ```python
  goal.regression_reopened = False
  goal.regression_autocompleted = False
  goal.regression_check_failed = False
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6641`

  ```python
      goal, "regression_autocompleted", False
  )
  goal.regression_check_failed = True
  ```


### `mission.goals[].regression_autocompleted`

**goes: it is `completed.by`**

Two readers, both only to decide `regression_reopened`. It says that a check, not a play test, last completed the goal.

**Answer:** The shape makes sense, but do the marks hold their weight? and, on the audit, "agreed" (2026-12-31): the
three marks become the records `completed` and `reopened` (`GOAL_MARKS.md`). Not built yet.

- `_verify_only_recert`, `agent/actions/mission_actions.py:4898`

  ```python
  goal.regression_reopened = False
  goal.regression_check_failed = False
  goal.regression_autocompleted = True  # arm the flip-flop guard
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4920`

  ```python
  goal.status = "complete"
  goal.regression_reopened = False
  goal.regression_autocompleted = False
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6677`

  ```python
  goal.regression_reopened = False
  goal.regression_check_failed = False  # episode closed
  goal.regression_autocompleted = True  # arm the flip-flop guard
  ```


### `mission.goals[].capability_absent`

**widen: once False it stays False; owner `complete`**

Three completions clear it, one only when it is set. The structural ones do not, which is harmless while only functional
goals carry it.

**Answer:** The rest in the table look solid. (2026-12-31)

- `_verify_only_recert`, `agent/actions/mission_actions.py:4900`

  ```python
  goal.regression_autocompleted = True  # arm the flip-flop guard
  goal.retest_streak = 0  # the check passed — the harness works for it
  goal.capability_absent = False  # a passing check proves it exists
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4935`

  ```python
  goal.regression_check_failed = False
  if getattr(goal, "capability_absent", False):
      goal.capability_absent = False
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6679`

  ```python
  goal.regression_autocompleted = True  # arm the flip-flop guard
  goal.retest_streak = 0  # check passed — harness works for it
  goal.capability_absent = False  # passing check proves it exists
  ```


### `mission.goals[].search_findings`

**append, one entry a source; the goal keeps the last five, older ones go to the archive**

Two escalations write one text. Each replaces the other's, so what a stuck goal's own escalation found is lost when a
common-cause escalation follows, and the reverse. One of them writes a placeholder when it found nothing, over an
earlier finding.

**Answer:** search_ findings looks good, but I would probably keep the last 5. I think this has precident in
diagnose_issue (2026-12-31). The diagnosis already reads the last five recent issues and the last five dispatches
(`agent/projections.py`). That the older entries go to the goal's archive, and are not thrown away, is the coordinator's
reading, by his ruling on reports.

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2978`

  ```python
      )
  summary = str(step_input.context.get("escalation_summary", "") or "").strip()
  goal.search_findings = summary or "(escalation produced no summary)"
  ```

- `action_store_env_escalation_findings`, `agent/actions/mission_actions.py:6839`

  ```python
  for g in getattr(mission, "goals", []) or []:
      if g.id in ids:
          g.search_findings = text
  ```


### `mission.goals[].search_findings_source`

**goes: part of the entry above**

Exists only to say which of the two wrote last.

**Answer:** The rest in the table look solid. (2026-12-31)

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2979`

  ```python
  summary = str(step_input.context.get("escalation_summary", "") or "").strip()
  goal.search_findings = summary or "(escalation produced no summary)"
  goal.search_findings_source = "stuck-goal escalation"
  ```

- `action_store_env_escalation_findings`, `agent/actions/mission_actions.py:6840`

  ```python
  if g.id in ids:
      g.search_findings = text
      g.search_findings_source = "common-cause escalation"
  ```


### `mission.pending_warnings`

**owner: `raise_warning`**

`raise_warning` finds an existing warning by kind and subject, re-arms it and gives it up after its attempts. Three
actions append a record themselves, so the same finding can stand twice and never be given up.

**Answer:** The rest in the table look solid. (2026-12-31)

- `action_gate_goal_acceptance`, `agent/actions/pipeline_actions.py:2129`

  ```python
  for c in armed:
      c["required"] = False
  mission.pending_warnings.append(
      WarningRecord(
          kind="authored_test_unsatisfied",
  ```

- `action_reconcile_acceptance`, `agent/actions/pipeline_actions.py:2668`

  ```python
  from agent.persistence.models import WarningRecord
  for k in harness:
      mission.pending_warnings.append(
          WarningRecord(
              kind="authored_test_harness_broken",
  ```

- `raise_warning`, `agent/persistence/models.py:1973`

  ```python
  existing = self.find_warning(kind, subject)
  if existing is None:
      self.pending_warnings.append(
          WarningRecord(
              kind=kind,
  ```


### `mission.pending_directive`

**append, one entry an author; emptied only by the design pass that read them**

The contention step and the polish harvest add to what is there, each with its own joining text; the router replaces it
with the objective, and `mission reopen` with the new directive. The design pass then empties the whole field, including
anything added after it read it. A list of entries, each naming its author, removes both. Since goal admission (r108):
the ruling on a reversal can add to it too, through the function the contention step uses.

**Answer:** The rest in the table look solid. (2026-12-31)

- `_add_direction`, `agent/actions/contention_actions.py:231`

  ```python
  )
  prior = str(mission.pending_directive or "").strip()
  mission.pending_directive = f"{prior}\n\n{entry}" if prior else entry
  ```

- `action_derive_directive_goals`, `agent/actions/mission_actions.py:1853`

  ```python
      if entry is ledger.ProposalEntry.PROPOSED:
          functional_count += 1
  mission.pending_directive = ""
  ```

- `action_persist_routing`, `agent/actions/mission_actions.py:7542`

  ```python
  mission.router_findings = findings  # warm start for the routed flow's prompts
  if flow_set == "code_core":
      mission.pending_directive = getattr(mission, "objective", "") or ""
  ```

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:527`

  ```python
      "into goals against the existing architecture:"
  )
  mission.pending_directive = (
      f"{prior_directive}\n\n{preamble}\n{joined}"
  ```

- `cmd_mission_reopen`, `ouroboros.py:439` (outside any step)

  ```python
  directive = (getattr(args, "directive", None) or "").strip()
  if directive:
      mission.pending_directive = directive
  ```


### `mission.goals[].acceptance_checks`

**owner: `ground_goal_acceptance` for derived checks, `_store` for the authored one; `retire(check, why)` for the rest**

Seven writers. Four of them switch `required` off inside a dict, each for its own reason; `_sweep_first_test` adds a
required check that no grounding saw.

**Answer:** The rest in the table look solid. (2026-12-31)

- `_store`, `agent/actions/authored_test_actions.py:779`

  ```python
      if c.get("source") != "authored" and c.get("command") != record["command"]
  ]
  goal.acceptance_checks = [authored_check] + demoted
  ```

- `_retire_checks`, `agent/actions/contention_actions.py:193`

  ```python
  cmd = str(check.get("command") or "")
  if check.get("source") == "authored":
      check["required"] = False
  ```

- `_sweep_first_test`, `agent/actions/mission_actions.py:3565`

  ```python
  cmds = {c.get("command") for c in (goal.acceptance_checks or [])}
  if rt["command"] not in cmds:
      goal.acceptance_checks = list(goal.acceptance_checks or []) + [
          {"command": rt["command"], "name": "repair suite", "required": True}
      ]
  ```

- `_authored_test_at_landing`, `agent/actions/mission_actions.py:3945`

  ```python
  for c in goal.acceptance_checks or []:
      if c.get("source") == "authored":
          c["required"] = False
  ```

- `action_gate_goal_acceptance`, `agent/actions/pipeline_actions.py:2128`

  ```python
  exhibit = await authored_test_exhibit(effects, goal)
  for c in armed:
      c["required"] = False
  ```

- `ground_goal_acceptance`, `agent/actions/pipeline_actions.py:2354`

  ```python
          seen.add(c["command"])
          added += 1
  goal.acceptance_checks = merged
  ```

- `action_reconcile_acceptance`, `agent/actions/pipeline_actions.py:2704`

  ```python
  for k in quarantined:
      check = by_command.get(k, {})
      check["required"] = False
  ```


### `mission.goals[].acceptance_grounded`

**owner: whoever owns `acceptance_checks`**

Set with the checks, cleared by the reconcile step, not touched by the authored test or the first-test check, which also
change them. Since goal admission (r108): a criterion added to the goal clears it, so that a check is derived for the
addition.

**Answer:** The rest in the table look solid. (2026-12-31)

- `ground_goal_acceptance`, `agent/actions/pipeline_actions.py:2356`

  ```python
  goal.acceptance_checks = merged
  if merged:
      goal.acceptance_grounded = True
  ```

- `action_reconcile_acceptance`, `agent/actions/pipeline_actions.py:2788`

  ```python
      )
      logger.info("reconcile: disarmed check on '%s'", goal.description[:50])
  goal.acceptance_grounded = False
  ```

- `carry_out`, `agent/goal_admission/obligations.py:79`

  ```python
  if isinstance(verdict, AddCriteria):
      _ask(goal, proposal, verdict.criteria)
      goal.acceptance_grounded = False
  ```


### `mission.goals[].description`

**owner: the goal's maker; the brief and the contract text are shown from the design, not copied in**

A disagreement of substance, and the seam this plan started from. A module's goal is made with the module's own
responsibility as its text; when the same file is also a data file, `action_derive_project_goals` then REPLACES that
text with `Create FILE with content: BRIEF`. The responsibility is gone, and a brief written without sight of the design
stands as what the file must be, a second time beside `data_shapes[].content_brief`. `_enrich_data_goals` later adds the
data contract and the shared ids to the same text, which logs, notes and dedup keys use as a one-line headline. The
milestones rewrite only their own goals and do not clash. The content-brief repair under test decides part of it. Route
A (the brief is shown the design and told what each decides): the brief no longer contradicts the design, but this write
would still erase the responsibility, so it has to go all the same. Route B (a concept first, the design built on it, no
second brief): the call that feeds this write goes, and the write with it. Under either route the goal keeps its own
text, and a prompt that needs the brief reads it from the design.

**Answer:** The rest in the table look solid. (2026-12-31) The table he read said "written once by the goal's maker";
beside it the coordinator proposed "owned by the goal's maker", so that a milestone of `scraper_v3` can go on rewriting
its own text, and he did not object.

- `_enrich_data_goals`, `agent/actions/contract_swarm_actions.py:556`

  ```python
          goal_changed = True
  if goal_changed:
      g.description = desc
  ```

- `sync_goals`, `agent/milestones.py:132`

  ```python
      changed = True
  elif g.milestone != spec or g.description != describe(s):
      g.milestone, g.description = spec, describe(s)
  ```

- `action_derive_project_goals`, `agent/actions/mission_actions.py:1490` (while building)

  ```python
  if existing_goal is not None:
      if content_brief:
          existing_goal.description = description
  ```


### `mission.goals[].lint_reviewed`

**owner: `check_policy.spend`**

`spend` marks a review as used from the one table of check kinds; the diagnosis burst sets the lint mark itself. Same
value today, two places to change.

**Answer:** The rest in the table look solid. (2026-12-31)

- `action_swarm_diagnose_batch`, `agent/actions/contract_swarm_actions.py:2286`

  ```python
  for g, _, _ in targets:
      if getattr(g, "lint_reviewed", None) is False:
          g.lint_reviewed = True
  ```

- `spend`, `agent/check_policy.py:255`

  ```python
  flag = REVIEW_FLAGS.get(kind)
  if flag and not getattr(goal, flag, False):
      setattr(goal, flag, True)
  ```


### `mission.quality_verified`

**owner: `pass_quality_gate`; `reopen` clears it**

Since r107 one method says that the gate is satisfied, and a raised ceiling sets it through a computed name the scan
cannot follow. The polish harvest clears it. The regression sweep does not when it reopens a goal after the gate passed:
the repair is then not gated again. Since goal admission (r108): the step and the ruling on a reversal clear it when a
goal is filed or reopened; the polish harvest no longer does for a finding it only proposes.

**Answer:** The rest in the table look solid. (2026-12-31)

- `_book`, `agent/actions/admission_actions.py:144`

  ```python
      _gate_reopens_spent(done.goal)
  if done.action in (Action.FILED, Action.REOPENED):
      mission.quality_verified = False
  ```

- `action_apply_reversal_ruling`, `agent/actions/contention_actions.py:435`

  ```python
  _close(goal, filed.id)
  ledger.rule(mission, record, "filed", said, goal_id=filed.id)
  mission.quality_verified = False
  ```

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:540`

  ```python
  landed = reopened + len(directives)
  if landed:
      mission.quality_verified = False
  ```

- `pass_quality_gate`, `agent/persistence/models.py:1935`

  ```python
  self.quality_verified = True
  ```


### `mission.goals[].last_completed_at`

**goes: it is `completed.at`**

`reopen` stamps it since r107 if the goal still has reports. Milestones stamp the moment a goal is met. For every other
goal the archive stamps it when it moves the reports away, so a goal completed without a report never gets one (7 of 289
complete goals in the saved missions).

**Answer:** The rest in the table look solid. (2026-12-31)

- `apply_status`, `agent/milestones.py:154`

  ```python
  g.status = status
  if status == "complete":
      g.last_completed_at = datetime.now(timezone.utc).isoformat()
  ```

- `reopen`, `agent/persistence/models.py:858`

  ```python
  if self.reports and not self.last_completed_at:
      self.last_completed_at = _now_iso()
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:158` (outside any step)

  ```python
  goal.diagnosis_traced = []
  goal.diagnosis_unresolved = []
  goal.last_completed_at = _now_iso()
  ```


## Writers agree

### `mission.goals`

**append; replaced only by the first design**

Eleven functions append, each with its own signature against doubles. `derive_project_goals` replaces the whole list:
right for a first design, wrong if goals exist, and nothing says so. Since goal admission (r108): the polish harvest and
the directive planner no longer append behaviours; the admission step does, for all three sources (`carry_out`, and
`release` after a ruling).

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_derive_curation_goals`, `agent/actions/curation_actions.py:1402`

  ```python
  existing = {g.finding_signature for g in mission.goals}
  if FIG_GOAL_SIGNATURE not in existing:
      mission.goals.append(
          GoalRecord(
              description="VLM figure readings (figtext) for every extracted paper",
  ```

- `action_derive_extraction_goals`, `agent/actions/extraction_actions.py:1051`

  ```python
          ),
      )
  mission.goals.append(
      GoalRecord(
          description=(
  ```

- `action_derive_project_goals`, `agent/actions/mission_actions.py:1673`

  ```python
  goal_dicts = [g.model_dump() for g in goals]
  if hasattr(mission, "goals"):
      mission.goals = goals
  ```

- `action_derive_directive_goals`, `agent/actions/mission_actions.py:1776`

  ```python
      if file_path not in arch.creation_order:
          arch.creation_order.append(file_path)
  mission.goals.append(
      structural_goal(
          description=str(
  ```

- `action_handle_events`, `agent/actions/mission_actions.py:326`

  ```python
      )
      continue
  mission.goals.append(functional_goal(description=msg, origin="directive"))
  ```

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:6055`

  ```python
  )
  filed.gate_failures = 1
  mission.goals.append(filed)
  ```

- `action_run_test_suite_gate`, `agent/actions/mission_actions.py:7068`

  ```python
          reopened += 1
      continue
  mission.goals.append(
      functional_goal(
          description=f"Fix failing test: {node}",
  ```

- `action_derive_task_goal`, `agent/actions/operations_actions.py:243`

  ```python
      for g in mission.goals
  ):
      mission.goals.append(
          GoalRecord(
              description=f"Accomplish: {task_spec}",
  ```

- `_backfill_untracked_file_goals`, `agent/actions/reporting_actions.py:657`

  ```python
  if is_infrastructure_file(path):
      continue
  mission.goals.append(
      structural_goal(
          description=(
  ```

- `action_derive_research_goals`, `agent/actions/research_plan_actions.py:128`

  ```python
  if sig in existing_sigs:
      continue
  mission.goals.append(
      GoalRecord(
          description=(
  ```

- `carry_out`, `agent/goal_admission/obligations.py:65`

  ```python
  if isinstance(verdict, New):
      goal = _as_goal(proposal, absent=absent)
      mission.goals.append(goal)
  ```

- `release`, `agent/goal_admission/obligations.py:95`

  ```python
      return None
  goal = _as_goal(proposal, absent=False)
  mission.goals.append(goal)
  ```

- `sync_goals`, `agent/milestones.py:128`

  ```python
  spec = {k: v for k, v in s.items() if k != "signature"}
  if g is None:
      mission.goals.append(GoalRecord(description=describe(s), type="milestone", origin="milestones",
                                      finding_signature=s["signature"], milestone=spec))  # fmt: skip
  ```

- `cmd_mission_reopen`, `ouroboros.py:426` (outside any step)

  ```python
      print(f"   (skipped duplicate goal: {desc[:60]})")
      continue
  mission.goals.append(
      GoalRecord(
          description=desc,
  ```


### `mission.goals[].failed_attempts`

**append; the archive moves them once the goal is complete**

Seven places, one record type; three name a placeholder as the target, because the attempt changed no one file. A bound
must not be counted from this list: the archive empties it when the goal completes. The quality gate's bound was, and
since r107 has a field of its own (`gate_failures`).

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_sweep_after_file_ops`, `agent/actions/mission_actions.py:4058`

  ```python
      )
  goal.retest_streak = 0
  goal.failed_attempts.append(_edit_attempt(goal, last_report))
  ```

- `_sweep_after_project_ops`, `agent/actions/mission_actions.py:4263`

  ```python
  prior_diag_summary, prior_interact_headline = _prior_diagnosis_context(goal)
  goal.retest_streak = 0  # a fix attempt landed — the streak is over
  goal.failed_attempts.append(
      FailedAttempt(
          target_file=_ENV_ATTEMPT_TARGET,
  ```

- `_sweep_after_diagnose`, `agent/actions/mission_actions.py:4349`

  ```python
  if getattr(last_report, "conclusion_rejected", False):
      from agent.persistence.models import FailedAttempt
      goal.failed_attempts.append(
          FailedAttempt(
              target_file=getattr(last_report, "target_file", "") or "",
  ```

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:6029`

  ```python
  from agent.persistence.models import FailedAttempt
  prior_diag, prior_headline = _prior_diagnosis_context(existing)
  existing.failed_attempts.append(
      FailedAttempt(
          target_file=_ENV_ATTEMPT_TARGET,
  ```

- `action_quality_sweep_next`, `agent/actions/mission_actions.py:7302`

  ```python
  touched = list(_rget(last, "files_affected", []) or [])
  status = str(_rget(last, "status", "") or "")
  goal.failed_attempts.append(
      FailedAttempt(
          target_file=_ENV_ATTEMPT_TARGET,
  ```

- `action_attach_directive_report`, `agent/actions/reporting_actions.py:784`

  ```python
      mission.last_edit_cycle = int(sc.get("cycle", 0) or 0)
  if report.crashed or report.no_turns:
      goal.failed_attempts.append(
          FailedAttempt(
              target_file=report.target_file,
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:152` (outside any step)

  ```python
  )
  goal.reports = []
  goal.failed_attempts = []
  ```


### `mission.goals[].gate_failures`

**count; cleared by `pass_quality_gate` alone**

New in r107. How often the quality gate failed with this goal's finding since it last passed. Two writers, one on each
side. It replaces a count of `failed_attempts`, which the archive emptied each round. It outlives a completion on
purpose, so neither `complete` nor `reopen` touches it. What happens at the limit is ruled under `goals[].status`. Since
goal admission (r108): a goal the step files for the gate starts at one, as one the harvest files itself, and a verdict
that reopens a goal is counted as a finding known by its signature is.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_gate_reopens_spent`, `agent/actions/mission_actions.py:5863`

  ```python
  goal.gate_failures += 1
  ```

- `pass_quality_gate`, `agent/persistence/models.py:1937`

  ```python
  self.quality_verified = True
  for goal in self.goals:
      goal.gate_failures = 0
  ```

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:6054` (while building)

  ```python
      finding_signature=sig,
  )
  filed.gate_failures = 1
  ```


### `mission.goals[].round_failures`

**count; cleared by `complete`**

New in r107. Dispatches that fixed nothing since this quality goal last opened. Its clearing belongs to the completion:
today only `_close_quality_goal` does it.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_close_quality_goal`, `agent/actions/mission_actions.py:7189`

  ```python
  goal.status = "complete"
  goal.round_failures = 0
  ```

- `_quality_round_failed`, `agent/actions/mission_actions.py:7197`

  ```python
  goal.round_failures += 1
  ```


### `mission.goals[].retest_streak`

**transition: +1 on a retest, 0 on a fix or a pass**

The writers agree. `store_goal_search_findings` puts back the value an escalation that never started had changed; under
S6 that step books only what happened, and the undo goes.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_goal_search_gate`, `agent/actions/diagnosis_session_actions.py:2436`

  ```python
  goal.escalation_count = int(getattr(goal, "escalation_count", 0) or 0) + 1
  goal.last_escalation_attempts = attempts
  goal.retest_streak = 0  # the escalation consumes the signal
  ```

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2962`

  ```python
  for field in ("escalation_count", "last_escalation_attempts", "retest_streak"):
      if field in prior:
          setattr(goal, field, int(prior[field] or 0))
  ```

- `_sweep_after_file_ops`, `agent/actions/mission_actions.py:4052`

  ```python
          interactive_prompt=interactive_prompt,
      )
  goal.retest_streak = 0
  ```

- `_sweep_after_project_ops`, `agent/actions/mission_actions.py:4262`

  ```python
  from agent.persistence.models import FailedAttempt
  prior_diag_summary, prior_interact_headline = _prior_diagnosis_context(goal)
  goal.retest_streak = 0  # a fix attempt landed — the streak is over
  ```

- `_sweep_after_diagnose`, `agent/actions/mission_actions.py:4412`

  ```python
  if guidance:
      goal.retest_count = retests_used + 1
      goal.retest_streak = int(getattr(goal, "retest_streak", 0) or 0) + 1
  ```

- `_sweep_interact_failure`, `agent/actions/mission_actions.py:4721`

  ```python
  if getattr(last_report, "acceptance_vetoed", False):
      goal.retest_count = int(getattr(goal, "retest_count", 0) or 0) + 1
      goal.retest_streak = int(getattr(goal, "retest_streak", 0) or 0) + 1
  ```

- `_verify_only_recert`, `agent/actions/mission_actions.py:4899`

  ```python
  goal.regression_check_failed = False
  goal.regression_autocompleted = True  # arm the flip-flop guard
  goal.retest_streak = 0  # the check passed — the harness works for it
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6678`

  ```python
  goal.regression_check_failed = False  # episode closed
  goal.regression_autocompleted = True  # arm the flip-flop guard
  goal.retest_streak = 0  # check passed — harness works for it
  ```


### `mission.goals[].retest_count`

**count (only up)**

Two places add one.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31) Whether the field is deleted waits for the proof he asked for:
"Can you prove that retest_count and attempts_archived are dead and qualifiy whether the death was replacement or rot?"

- `_sweep_after_diagnose`, `agent/actions/mission_actions.py:4408`

  ```python
  retests_used = int(getattr(goal, "retest_count", 0) or 0)
  if guidance:
      goal.retest_count = retests_used + 1
  ```

- `_sweep_interact_failure`, `agent/actions/mission_actions.py:4689`

  ```python
  if getattr(last_report, "verdict_lost", False):
      goal.retest_count = int(getattr(goal, "retest_count", 0) or 0) + 1
  ```


### `mission.goals[].escalation_count`

**count (only up)**

One adds, one takes back what never started: the same undo as the streak.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_goal_search_gate`, `agent/actions/diagnosis_session_actions.py:2434`

  ```python
  }
  if streak >= _RETEST_STREAK_ESCALATE:
      goal.escalation_count = int(getattr(goal, "escalation_count", 0) or 0) + 1
  ```

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2962`

  ```python
  for field in ("escalation_count", "last_escalation_attempts", "retest_streak"):
      if field in prior:
          setattr(goal, field, int(prior[field] or 0))
  ```


### `mission.goals[].last_escalation_attempts`

**owner: the escalation gate**

The second writer is the same undo; since r107 the archive sets it back to 0 with the attempts it counts.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_goal_search_gate`, `agent/actions/diagnosis_session_actions.py:2435`

  ```python
  if streak >= _RETEST_STREAK_ESCALATE:
      goal.escalation_count = int(getattr(goal, "escalation_count", 0) or 0) + 1
      goal.last_escalation_attempts = attempts
  ```

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2962`

  ```python
  for field in ("escalation_count", "last_escalation_attempts", "retest_streak"):
      if field in prior:
          setattr(goal, field, int(prior[field] or 0))
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:140` (outside any step)

  ```python
      continue
  if goal.last_escalation_attempts:
      goal.last_escalation_attempts = 0
  ```


### `mission.goals[].authored_test`

**owner: `_store`; the landing step sets its result**

One makes the record, the other writes the last result into it.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_store`, `agent/actions/authored_test_actions.py:780`

  ```python
  ]
  goal.acceptance_checks = [authored_check] + demoted
  goal.authored_test = dict(record)
  ```

- `_authored_test_at_landing`, `agent/actions/mission_actions.py:3877`

  ```python
  rec["last_result"] = "green" if observed.get("passed") else "red"
  rec["last_run"] = report
  goal.authored_test = rec
  ```


### `mission.goals[].authored_test_attempts`

**count (only up)**

Two places add one, in two outcomes of the same step.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_drop`, `agent/actions/authored_test_actions.py:729`

  ```python
  mission, goal = await _load_goal(effects, goal_id)
  if goal is not None:
      goal.authored_test_attempts = (
          int(getattr(goal, "authored_test_attempts", 0) or 0) + 1
  ```

- `_store`, `agent/actions/authored_test_actions.py:781`

  ```python
  goal.acceptance_checks = [authored_check] + demoted
  goal.authored_test = dict(record)
  goal.authored_test_attempts = (
      int(getattr(goal, "authored_test_attempts", 0) or 0) + 1
  ```


### `mission.goals[].diagnosis_traced`

**owner: the diagnosis conclusion**

Two functions of one action.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_conclude_diagnosis`, `agent/actions/diagnosis_session_actions.py:1703`

  ```python
  goal.test_guidance = test_guidance
  goal.diagnosis_unresolved = _unresolved
  goal.diagnosis_traced = _ledger
  ```

- `_persist_ledgers`, `agent/actions/diagnosis_session_actions.py:1734`

  ```python
      or list(getattr(goal, "diagnosis_unresolved", []) or []) != missing
  ):
      goal.diagnosis_traced = ledger
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:153` (outside any step)

  ```python
  goal.reports = []
  goal.failed_attempts = []
  goal.diagnosis_traced = []
  ```


### `mission.goals[].diagnosis_unresolved`

**owner: the diagnosis conclusion**

As above.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_conclude_diagnosis`, `agent/actions/diagnosis_session_actions.py:1698`

  ```python
  goal.expected_error = expected_error
  goal.test_guidance = test_guidance
  goal.diagnosis_unresolved = _unresolved
  ```

- `_persist_ledgers`, `agent/actions/diagnosis_session_actions.py:1735`

  ```python
  ):
      goal.diagnosis_traced = ledger
      goal.diagnosis_unresolved = missing
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:154` (outside any step)

  ```python
  goal.failed_attempts = []
  goal.diagnosis_traced = []
  goal.diagnosis_unresolved = []
  ```


### `mission.reopen_pairs[].state`

**transition: counting, held, then resolved or unreconciled**

Three writers, one for each change. A model of what `status` could be.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_unreconciled`, `agent/actions/contention_actions.py:148`

  ```python
  pair.state = "unreconciled"
  ```

- `action_apply_contention_resolution`, `agent/actions/contention_actions.py:292`

  ```python
  retired = await _retire_checks(effects, mission, loser, f"goal {winner.id}")
  _close(loser, winner.id)
  pair.state, pair.governing, pair.decision = "resolved", winner.id, decision
  ```

- `record_reopen`, `agent/reopen_pairs.py:103`

  ```python
  )
  if pair.state == "counting" and pair.count >= REOPEN_PAIR_TRIGGER:
      pair.state = "held"
  ```


### `mission.reopen_pairs[].decision`

**owner: the contention resolution**

Written with the state.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_unreconciled`, `agent/actions/contention_actions.py:149`

  ```python
  pair.state = "unreconciled"
  pair.decision = why
  ```

- `action_apply_contention_resolution`, `agent/actions/contention_actions.py:292`

  ```python
  retired = await _retire_checks(effects, mission, loser, f"goal {winner.id}")
  _close(loser, winner.id)
  pair.state, pair.governing, pair.decision = "resolved", winner.id, decision
  ```


### `mission.pending_warnings[].status`

**transition: pending, dispatched, abandoned**

Both writers are methods of the mission record.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `raise_warning`, `agent/persistence/models.py:1987`

  ```python
      return False
  if existing.attempts >= max_attempts:
      existing.status = "abandoned"
  ```

- `dispatch_warning`, `agent/persistence/models.py:2013`

  ```python
      continue
  w.attempts += 1
  w.status = "dispatched"
  ```


### `mission.architecture`

**latest, through `store_design`**

The design parser and the design gate's verdict. Under S3b this is where the design's invariants are checked, so it
needs one door.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_parse_and_store_architecture`, `agent/actions/mission_actions.py:675`

  ```python
          observations=f"Architecture failed validation: {e}",
      )
  mission.architecture = arch
  ```

- `action_ground_design_gate_verdict`, `agent/actions/mission_actions.py:961`

  ```python
  arch.coherence_reason = ""
  arch.coherence_grounded = True
  mission.architecture = arch
  ```


### `mission.common_cause_seen`

**append; `forget(signature)`**

The sweep replaces the list with what it computed, the escalation takes one entry out when it never started.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_regression_sweep`, `agent/actions/mission_actions.py:6545`

  ```python
      if s_ in sig_map
  ]
  mission.common_cause_seen = seen_sigs
  ```

- `action_store_env_escalation_findings`, `agent/actions/mission_actions.py:6816`

  ```python
  seen = list(getattr(mission, "common_cause_seen", None) or [])
  if signature and signature in seen:
      mission.common_cause_seen = [s for s in seen if s != signature]
  ```


### `mission.polish_entries`

**count (only up)**

Two outcomes of one step.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:535`

  ```python
      mission.pending_directive_round = entry
  mission.polish_designed = designed
  mission.polish_entries = entry
  ```

- `_triage_failed`, `agent/actions/polish_actions.py:609`

  ```python
      )
  )
  mission.polish_entries = int(getattr(mission, "polish_entries", 0) or 0) + 1
  ```


### `mission.regression_dirty`

**transition: an edit sets it, the sweep clears it**

A latch with one writer on each side.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_regression_sweep`, `agent/actions/mission_actions.py:6348`

  ```python
  sc = get_step_context() or {}
  cycle = int(sc.get("cycle", 0) or 0)
  mission.regression_dirty = False
  ```

- `action_attach_directive_report`, `agent/actions/reporting_actions.py:775`

  ```python
  crashed_edit = report.crashed and flow_role(report.flow) == "edit"
  if report.files_affected or crashed_edit or report.failed_edit:
      mission.regression_dirty = True
  ```


### `mission.dispatch_history`

**append; the archive trims it**

Two of the three are the archive.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_finalize_mission`, `agent/actions/mission_actions.py:1101`

  ```python
      logger.debug("finalize: transient flush failed", exc_info=True)
  if effects and hasattr(effects, "archive_overflow"):
      await effects.archive_overflow(mission)
  ```

- `action_attach_directive_report`, `agent/actions/reporting_actions.py:748`

  ```python
  goal.reports.append(report)
  sc = get_step_context() or {}
  mission.dispatch_history.append(
      DispatchRecord(
          cycle=int(sc.get("cycle", 0) or 0),
  ```

- `action_book_survey_results`, `agent/actions/survey_actions.py:355`

  ```python
      complete_functional_goal(goal)
      booked += 1
  await effects.archive_overflow(mission)
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:187` (outside any step)

  ```python
      overflow
  )
  del dispatch[:-DISPATCH_CAP]
  ```


### `mission.status`

**transition, by the operator's events and the finishing step**

Most of it is written outside any step: the loop pauses, and three commands and a raised ceiling set it active again,
one command (`mission reopen`) with a count and a directive beside it. Since r107 a gate that could not run parks the
mission in a step of its own.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_park_on_gate_fault`, `agent/actions/mission_actions.py:1047`

  ```python
      )
  )
  mission.status = "paused"
  ```

- `action_finalize_mission`, `agent/actions/mission_actions.py:1077`

  ```python
      )
  if step_input.params.get("abort", False):
      mission.status = "aborted"
  ```

- `action_handle_events`, `agent/actions/mission_actions.py:266`

  ```python
  elif event.type == "pause":
      pause_requested = True
      mission.status = "paused"
  ```

- `reopen_for_raised_ceiling`, `agent/flow_sets.py:260` (outside any step)

  ```python
  if PHASE_RANKS.get(top, 0) <= PHASE_RANKS.get(done_at, 0):
      return None
  mission.status = "active"
  ```

- `run_agent`, `agent/loop.py:426` (outside any step)

  ```python
  _m = await effects.load_mission()
  if _m is not None and getattr(_m, "status", "") == "active":
      _m.status = "paused"
  ```

- `cmd_mission_resume`, `ouroboros.py:293` (outside any step)

  ```python
      dropped = 0
  if mission.status == "paused":
      mission.status = "active"
  ```

- `cmd_mission_reopen`, `ouroboros.py:407` (outside any step)

  ```python
      sys.exit(1)
  prior = mission.status
  mission.status = "active"
  ```

- `cmd_start`, `ouroboros.py:525` (outside any step)

  ```python
      sys.exit(1)
  if mission.status == "paused":
      mission.status = "active"
  ```


### `mission.cycles_consumed`

**count (only up)**

No step writes it. The loop adds to it at three exits, two of them on a whole mission it then saves.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_book_cycles`, `agent/loop.py:195` (outside any step)

  ```python
  try:
      from agent.persistence.models import CounterIncOp
      await effects.mission_apply([CounterIncOp(field="cycles_consumed", n=cycle)])
  ```

- `run_agent`, `agent/loop.py:289` (outside any step)

  ```python
  )
  try:
      _m.cycles_consumed = int(getattr(_m, "cycles_consumed", 0) or 0) + cycle
  ```


### `mission.pending_return`

**transition: the loop sets it when it parks, the next start takes it**

No step writes it.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `run_agent`, `agent/loop.py:619` (outside any step)

  ```python
  [
      MissionStatusOp(status="paused"),
      FieldSetOp(key="pending_return", value=_pending),
  ```

- `take_pending_return`, `agent/mission_runner.py:183` (outside any step)

  ```python
  if not pending:
      return None
  mission.pending_return = {}
  ```


### `mission.updated_at`

**owner: the store**

Written with every save and every operation.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `save_mission`, `agent/persistence/manager.py:240` (outside any step)

  ```python
  state.updated_at = datetime.now(timezone.utc).isoformat()
  ```

- `apply_ops`, `agent/persistence/manager.py:362` (outside any step)

  ```python
  from agent.persistence.models import FieldSetOp
  ops = list(ops) + [
      FieldSetOp(key="updated_at", value=datetime.now(timezone.utc).isoformat())
  ```


### `mission.notes`

**append; the archive trims it**

35 functions in steps and four outside, one operation. The categories and the reader are S7's subject.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_drop`, `agent/actions/authored_test_actions.py:732`

  ```python
      int(getattr(goal, "authored_test_attempts", 0) or 0) + 1
  )
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_apply_batch_results`, `agent/actions/batch_structural_actions.py:1664`

  ```python
  completed += 1
  if decision.notes:
      mission.notes.append(
          NoteRecord(
              content=check_policy.notes_text(decision.notes),
  ```

- `_unreconciled`, `agent/actions/contention_actions.py:168`

  ```python
  )
  logger.error("contention: %s", message.splitlines()[0])
  mission.notes.append(
      NoteRecord(
          content=message,
  ```

- `_retire_checks`, `agent/actions/contention_actions.py:202`

  ```python
  goal.acceptance_checks = kept
  if retired:
      mission.notes.append(
          NoteRecord(
              content=(
  ```

- `action_apply_contention_resolution`, `agent/actions/contention_actions.py:320`

  ```python
      outcome = f"unreconciled ({why[:120]})"
  if pair.state == "resolved":
      mission.notes.append(
          NoteRecord(
              content=(
  ```

- `action_apply_reversal_ruling`, `agent/actions/contention_actions.py:454`

  ```python
      )
      tags = ["contention", "resolved", goal.id, record.id]
  mission.notes.append(
      NoteRecord(content=message, category="general", tags=tags, source_flow="replan")
  ```

- `action_generate_content_batch`, `agent/actions/contract_swarm_actions.py:1943`

  ```python
          failed.append(path)
  mission.content_batch_sent = True
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_swarm_diagnose_batch`, `agent/actions/contract_swarm_actions.py:2290`

  ```python
  for g, _, _ in targets:
      g.batch_triaged = True
  mission.notes.append(
      NoteRecord(
          content=", ".join(g.id for g, _, _ in targets),
  ```

- `action_create_fix_task_from_diagnosis`, `agent/actions/diagnostic_actions.py:170`

  ```python
      else "Diagnosis completed — see directive report"
  )
  saved = await effects.push_note(
      content=note_content,
      category="failure_analysis",
  ```

- `_note_flush_mismatch`, `agent/actions/interactive_actions.py:2249`

  ```python
  writer_line = f" Written by: {', '.join(writers)}." if writers else ""
  try:
      await effects.push_note(
          content=(
              f"{marker}: the post-session flush declared {patterns}, and {stale} "
  ```

- `action_park_on_gate_fault`, `agent/actions/mission_actions.py:1038`

  ```python
  fresh = await effects.load_mission()
  if fresh is not None and len(fresh.notes) > len(mission.notes):
      mission.notes = fresh.notes
  ```

- `_reopen_structural_goal`, `agent/actions/mission_actions.py:110`

  ```python
      sg, "regression_autocompleted", False
  )
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_finalize_mission`, `agent/actions/mission_actions.py:1101`

  ```python
      logger.debug("finalize: transient flush failed", exc_info=True)
  if effects and hasattr(effects, "archive_overflow"):
      await effects.archive_overflow(mission)
  ```

- `_note_accepted_findings`, `agent/actions/mission_actions.py:2085`

  ```python
      return
  from agent.persistence.models import NoteRecord
  mission.notes.append(
      NoteRecord(
          content=check_policy.notes_text(decision.notes),
  ```

- `_note_repair_econ`, `agent/actions/mission_actions.py:2128`

  ```python
      size = 0
  failure_class = _repair_failure_class(report)
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_handle_events`, `agent/actions/mission_actions.py:304`

  ```python
  for event_id, msg, as_goal in user_messages:
      if event_id not in noted:
          mission.notes.append(
              NoteRecord(
                  content=msg,
  ```

- `_phase_exit_seam_gate`, `agent/actions/mission_actions.py:3325`

  ```python
  for line in cruft:
      logger.info("Seam gate: %s", line)
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `_authored_test_at_landing`, `agent/actions/mission_actions.py:3947`

  ```python
          c["required"] = False
  await _quarantine_authored_file(effects, path, "landing")
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:5937`

  ```python
  fresh = await effects.load_mission()
  if fresh is not None and len(fresh.notes) > len(mission.notes):
      mission.notes = fresh.notes
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6645`

  ```python
  bad_check = next(c for c, r in rows if not r["passed"])
  bad_cmd = bad_check["command"]
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_store_env_escalation_findings`, `agent/actions/mission_actions.py:6842`

  ```python
          g.search_findings_source = "common-cause escalation"
          stored += 1
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_parse_and_store_architecture`, `agent/actions/mission_actions.py:702`

  ```python
      ]
      arch_summary += "\nState contracts:\n" + "\n".join(state_lines)
  mission.notes.append(
      NoteRecord(
          content=arch_summary,
  ```

- `action_ground_design_gate_verdict`, `agent/actions/mission_actions.py:980`

  ```python
  mission.architecture = arch
  feedback = reason + ("\n" + "\n".join(f"- {c}" for c in merged) if merged else "")
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_log_validation_notes`, `agent/actions/pipeline_actions.py:1136`

  ```python
  target = str(step_input.context.get("target_file_path") or "").strip()
  try:
      await effects.push_note(
          content=note_content,
          category="lint_warning",
  ```

- `action_check_declared_dependencies`, `agent/actions/pipeline_actions.py:1623`

  ```python
  already = any(n.undeclared_imports == missing for n in mission.notes)
  if not already:
      mission.notes.append(
          NoteRecord(
              content=summary,
  ```

- `action_reconcile_acceptance`, `agent/actions/pipeline_actions.py:2761`

  ```python
  for k in disarmed:
      goal.acceptance_conflicts.pop(k, None)
      mission.notes.append(
          NoteRecord(
              content=(
  ```

- `_triage_failed`, `agent/actions/polish_actions.py:602`

  ```python
  )
  logger.error("polish harvest: %s", message)
  mission.notes.append(
      NoteRecord(
          content=f"{message}\nWhat the consumer reported:\n{listed or '(nothing)'}",
  ```

- `action_apply_quality_gate_results`, `agent/actions/refinement_actions.py:1024`

  ```python
  defer_notes = mode == "completion" and bool(fix_tasks)
  if all_passing and effects:
      await effects.push_note(
          content=(
              "Quality gate PASSED — "
  ```

- `action_push_note`, `agent/actions/refinement_actions.py:63`

  ```python
  saved = False
  if effects:
      saved = await effects.push_note(
          content=content_str,
          category=category,
  ```

- `action_attach_directive_report`, `agent/actions/reporting_actions.py:912`

  ```python
              )
  if effects and hasattr(effects, "archive_overflow"):
      await effects.archive_overflow(mission)
  ```

- `action_apply_research_gate_results`, `agent/actions/research_gate_actions.py:410`

  ```python
          f"{issue['detail'] or 'justification unsupported by abstract'}"
      )
  await effects.push_note(
      content=content,
      category="failure_analysis",
  ```

- `action_harvest_research_findings`, `agent/actions/research_plan_actions.py:280`

  ```python
  fresh = await effects.load_mission()
  if fresh is not None and len(fresh.notes) > len(mission.notes):
      mission.notes = fresh.notes
  ```

- `action_book_survey_results`, `agent/actions/survey_actions.py:355`

  ```python
      complete_functional_goal(goal)
      booked += 1
  await effects.archive_overflow(mission)
  ```

- `action_apply_verification_results`, `agent/actions/verification_actions.py:382`

  ```python
  if target_file:
      note += f" (file: {target_file})"
  await effects.push_note(
      content=note,
      category="failure_analysis",
  ```

- `cycle`, `agent/intake_control.py:310`

  ```python
  if push_note is not None:
      try:
          await push_note(content=f"Intake lanes: {', '.join(changed)} ({dec.summary()})", category="general",
                          tags=["intake"], source_flow=CONTROLLER_NOTE_LABEL)  # fmt: skip
      except Exception:  # noqa: BLE001
  ```

- `_note`, `agent/milestones.py:327`

  ```python
  if push is not None:
      try:
          await push(
              content=content,
              category="general",
  ```

- `push_note`, `agent/effects/child.py:213` (outside any step)

  ```python
      source_flow=source_flow,
  ).model_dump()
  applied = await apply([NoteAppendOp(entry=entry)])
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:174` (outside any step)

  ```python
      overflow
  )
  del notes[:-NOTES_CAP]
  ```

- `_warn_token_limit`, `agent/runtime.py:1359` (outside any step)

  ```python
  if push_note is not None:
      try:
          await push_note(
              content=message,
              category="general",
  ```

- `cmd_mission_message`, `ouroboros.py:491` (outside any step)

  ```python
  pm.push_event(event)
  note = NoteRecord(content=message, source_flow="user_message", event_id=event.id)
  mission.notes.append(note)
  ```


### `mission.goals[].retired_reports`

**append by `reopen` and `_park_unjudged`; emptied by the archive alone**

New in r108. Reports a reopened goal no longer acts on, on their way to the archive. It carries out his answer on
`goals[].reports`.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_park_unjudged`, `agent/actions/mission_actions.py:5054`

  ```python
  goal.retired_reports += reports
  ```

- `reopen`, `agent/persistence/models.py:859`

  ```python
  if self.reports and not self.last_completed_at:
      self.last_completed_at = _now_iso()
  self.retired_reports += self.reports
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:132` (outside any step)

  ```python
  append_goal_records(agent_dir, goal.id, goal.retired_reports, [])
  goal.reports_archived += len(goal.retired_reports)
  goal.retired_reports = []
  ```


### `mission.goals[].repro_commands`

**latest, with `verification_evidence`**

New in goal admission as a shared field. Both writers put in what the newest probe typed: one for a finding known by its
signature, one for a finding the model matched to the goal. One function for both, `take_probe(goal, commands,
printed)`, would keep the pair together.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:6155`

  ```python
  existing.reopen()
  if repro:
      existing.repro_commands = repro
  ```

- `carry_out`, `agent/goal_admission/obligations.py:82`

  ```python
      goal.acceptance_derive_attempts = 0
  elif proposal.observed:
      goal.repro_commands = list(proposal.repro_commands)
  ```


### `mission.goals[].verification_evidence`

**latest, with `repro_commands`**

The same two writers, the same proposal.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:6157`

  ```python
      existing.repro_commands = repro
  if evidence:
      existing.verification_evidence = evidence
  ```

- `carry_out`, `agent/goal_admission/obligations.py:83`

  ```python
  elif proposal.observed:
      goal.repro_commands = list(proposal.repro_commands)
      goal.verification_evidence = proposal.observed
  ```


### `mission.goals[].acceptance_derive_attempts`

**count (only up); 0 when what is to be derived changes**

The derivation counts its tries. A criterion added to the goal is a new thing to derive a check for, so goal admission
starts the count again.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `ground_goal_acceptance`, `agent/actions/pipeline_actions.py:2367`

  ```python
      )
  else:
      goal.acceptance_derive_attempts = (
          int(getattr(goal, "acceptance_derive_attempts", 0) or 0) + 1
  ```

- `carry_out`, `agent/goal_admission/obligations.py:80`

  ```python
  _ask(goal, proposal, verdict.criteria)
  goal.acceptance_grounded = False
  goal.acceptance_derive_attempts = 0
  ```


### `mission.proposals`

**owner: `agent/goal_admission/ledger.py`; append, and an entry is replaced whole by its next state**

New with goal admission: what was proposed as a goal and what became of it. Both writers are in that module; entries are
frozen and refuse a state that contradicts itself. The operator's decisions by hand go through it too.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_replace`, `agent/goal_admission/ledger.py:152`

  ```python
  new = ProposalRecord(**{**dict(record), **changes})
  at = next(i for i, r in enumerate(mission.proposals) if r.id == record.id)
  mission.proposals[at] = new
  ```

- `propose`, `agent/goal_admission/ledger.py:48`

  ```python
          return ProposalEntry.RULED
      repeats = last.goal_id
  mission.proposals.append(
      ProposalRecord(
          signature=proposal.signature,
  ```


### `mission.pending_directive_round`

**goes with `pending_directive`: one record holding the text and its round**

New with goal admission: says that a directive carries a consumer round's design questions. Its three writers are among
that field's. One entry an author, as proposed there, would hold both.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_apply_reversal_ruling`, `agent/actions/contention_actions.py:448`

  ```python
      direction,
  )
  mission.pending_directive_round = record.proposal.round
  ```

- `action_derive_directive_goals`, `agent/actions/mission_actions.py:1854`

  ```python
          functional_count += 1
  mission.pending_directive = ""
  mission.pending_directive_round = None
  ```

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:532`

  ```python
      else f"{preamble}\n{joined}"
  )
  mission.pending_directive_round = entry
  ```


## One writer, new since r107

### `mission.goals[].batch_triaged`

**widen: set once, by the triage burst**

Replaces a mark read back from the mission's notes, which the archive moves away. One reader, the burst's own choice of
goals. Whether a reopened goal may be triaged again is not decided anywhere; today it may not.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_swarm_diagnose_batch`, `agent/actions/contract_swarm_actions.py:2289`

  ```python
          g.lint_reviewed = True
  for g, _, _ in targets:
      g.batch_triaged = True
  ```


### `mission.goals[].creation_parked_at`

**owner: `_bounded_creation`**

The number of failed creation rounds at which the mission last parked on this file. A bookmark into `failed_attempts`:
it must be cleared wherever that list is emptied, and nothing does so today. It only matters while the file does not
exist.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_bounded_creation`, `agent/actions/mission_actions.py:2377`

  ```python
      return _creation_dispatch(goal, file_path)
  for goal, _, rounds in spent:
      goal.creation_parked_at = len(rounds)
  ```


### `mission.structural_batch_sent`

**widen: set once, by `apply_batch_results`**

A one-time marker that was a note. A new design does not clear it, so a redesigned mission gets no second batch: to be
ruled on or written down.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_apply_batch_results`, `agent/actions/batch_structural_actions.py:1716`

  ```python
  else:
      logger.info("🧱 %s", summary)
  mission.structural_batch_sent = True
  ```


### `mission.content_batch_sent`

**widen: set once, by `generate_content_batch`**

As above, for the data files.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_generate_content_batch`, `agent/actions/contract_swarm_actions.py:1942`

  ```python
      else:
          failed.append(path)
  mission.content_batch_sent = True
  ```


### `mission.seam_gate_tries`

**count, one entry a file; owner: the seam gate**

The bound on dispatches for one file, was counted in notes. Nothing clears an entry when the file's fault is repaired,
so a second, later fault starts with fewer tries.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_phase_exit_seam_gate`, `agent/actions/mission_actions.py:3442`

  ```python
      None,
  )
  mission.seam_gate_tries[target] = attempts[target] + 1
  ```


### `mission.refuted_claims`

**count, one entry a finding; owner: `count_refuted_claims`**

How often the gate's probes refuted a claim; at two the harvest takes it for noise. Was counted in notes.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `count_refuted_claims`, `agent/actions/mission_actions.py:5897`

  ```python
  if signature:
      count = mission.refuted_claims.get(signature, 0)
      mission.refuted_claims[signature] = count + 1
  ```


### `mission.goals[].added_criteria`

**append; owner: `agent/goal_admission/obligations.py`**

New with goal admission: what was asked of a goal after it was filed, each entry with its text, who asked, when, and the
consumer round and finding behind it. Beside `pass_criteria` and not in it, because the polish harvest replaces that
text when a consumer reports the goal's finding again; `pass_criteria` keeps the writers it had. Entries are strict and
frozen. `GoalRecord.requirements` shows both to a model.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `_ask`, `agent/goal_admission/obligations.py:146`

  ```python
  if text in (goal.pass_criteria, *(c.text for c in goal.added_criteria)):
      return
  goal.added_criteria.append(
      AddedCriterion(
          text=text,
  ```


### `mission.consumer_session`

**owner: the polish harvest; the last round's stands**

New with goal admission: the transcript of the last consumer round that led to proposals, and the findings it sent to
the design pass.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:542`

  ```python
      mission.quality_verified = False
  if proposed or directives:
      mission.consumer_session = ConsumerSession(
          round=entry,
          transcript=str(step_input.context.get("terminal_output") or "").strip(),
  ```


## Set only where the record is made

### `mission.goals[].filed`

**owner: the goal's maker (`agent/goal_factory.py`), once; the model refuses a second write**

New with goal admission: who filed the goal, when, and the consumer round and finding behind it. It is shaped to stand
beside `completed` and `reopened`. `origin` says the same as `filed.by` and could go once no stored goal lacks the
record.

**Answer:** Blocks 2 and 3 look safe as is. (2026-12-31)

