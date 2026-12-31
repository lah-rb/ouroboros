# Fields with more than one writer: proposed rulings

For the operator's approval (Q11). Each entry has a proposed ruling, why, and every function that writes the field with
the lines that do it. Fields whose writers disagree come first; the rest is agreement written down. The rulings are in
`rulings.tsv`; the snippets are read from the source by `python -m dev.flow_contract rulings`, at the commit this file
was made on.

Kinds of ruling: `owner` (one function writes it, others ask it to), `append`, `count` (only up), `widen` (never goes
back), `transition` (a named set of changes), `latest` (the last write stands).

"Writers" are functions; a function that writes a field at several places is shown at the first. A write through
`archive_overflow` is the archive moving old entries to a file. "While building" means that a step sets the field again on
a record it has made and not saved yet. "Outside any step" is the loop, the archive, the store and the command line.

## Overview

| field | writers | proposed ruling |
|---|---|---|
| `mission.goals[].status` **(disagree)** | 24 | transition: `complete`, `reopen`, `follow_milestone` |
| `mission.goals[].reports` **(disagree)** | 9 | append; emptied by `reopen`, and by the archive once the goal is complete |
| `mission.goals[].regression_reopened` **(disagree)** | 6 | owner: `complete` and `reopen` |
| `mission.goals[].regression_check_failed` **(disagree)** | 4 | owner: `complete` and the regression sweep |
| `mission.goals[].regression_autocompleted` **(disagree)** | 3 | owner: `complete(by)` |
| `mission.goals[].capability_absent` **(disagree)** | 3 | widen: once False it stays False; owner `complete` |
| `mission.goals[].search_findings` **(disagree)** | 2 | append, one entry a source |
| `mission.goals[].search_findings_source` **(disagree)** | 2 | goes: part of the entry above |
| `mission.pending_warnings` **(disagree)** | 4 | owner: `raise_warning` |
| `mission.pending_directive` **(disagree)** | 5 | append, one entry an author; emptied only by the design pass that read them |
| `mission.goals[].acceptance_checks` **(disagree)** | 7 | owner: `ground_goal_acceptance` for derived checks, `_store` for the authored one; `retire(check, why)` for the rest |
| `mission.goals[].acceptance_grounded` **(disagree)** | 2 | owner: whoever owns `acceptance_checks` |
| `mission.goals[].description` **(disagree)** | 3 | owner: the goal's maker, once; the brief and the contract text are shown from the design, not copied in |
| `mission.goals[].lint_reviewed` **(disagree)** | 2 | owner: `check_policy.spend` |
| `mission.quality_verified` **(disagree)** | 3 | owner: the quality gate's verdict; `reopen` clears it |
| `mission.goals[].last_completed_at` **(disagree)** | 2 | owner: `complete` |
| `mission.goals` | 13 | append; replaced only by the first design |
| `mission.goals[].failed_attempts` | 6 | append; the archive moves them once the goal is complete |
| `mission.goals[].retest_streak` | 8 | transition: +1 on a retest, 0 on a fix or a pass |
| `mission.goals[].retest_count` | 2 | count (only up) |
| `mission.goals[].escalation_count` | 2 | count (only up) |
| `mission.goals[].last_escalation_attempts` | 2 | owner: the escalation gate |
| `mission.goals[].authored_test` | 2 | owner: `_store`; the landing step sets its result |
| `mission.goals[].authored_test_attempts` | 2 | count (only up) |
| `mission.goals[].diagnosis_traced` | 3 | owner: the diagnosis conclusion |
| `mission.goals[].diagnosis_unresolved` | 3 | owner: the diagnosis conclusion |
| `mission.reopen_pairs[].state` | 3 | transition: counting, held, then resolved or unreconciled |
| `mission.reopen_pairs[].decision` | 2 | owner: the contention resolution |
| `mission.pending_warnings[].status` | 2 | transition: pending, dispatched, abandoned |
| `mission.architecture` | 2 | latest, through `store_design` |
| `mission.common_cause_seen` | 2 | append; `forget(signature)` |
| `mission.polish_entries` | 2 | count (only up) |
| `mission.regression_dirty` | 2 | transition: an edit sets it, the sweep clears it |
| `mission.dispatch_history` | 4 | append; the archive trims it |
| `mission.status` | 7 | transition, by the operator's events and the finishing step |
| `mission.cycles_consumed` | 2 | count (only up) |
| `mission.pending_return` | 2 | transition: the loop sets it when it parks, the next start takes it |
| `mission.updated_at` | 2 | owner: the store |
| `mission.notes` | 38 | append; the archive trims it |

## Writers disagree

### `mission.goals[].status`

**transition: `complete`, `reopen`, `follow_milestone`**

24 functions set the word and each does its own part of the rest. `complete_functional_goal` also clears the three
regression marks and `capability_absent`; its comment calls that mandatory, because a later reopen must not inherit
them. The completions in the structural report, the batch, the content batch, the backfill, the first test and the
quality sweep leave them. Of the reopenings, only the quality harvest and the research harvest clear the old reports,
and only the regression sweep and the structural reopen mark where the reopening came from. Proposal: two operations,
`complete(goal, by)` and `reopen(goal, by, evidence)`, own every field that changes with the status; nothing else sets
it.

- `action_apply_batch_results`, `agent/actions/batch_structural_actions.py:1661`

  ```python
  decision = check_policy.goal_verdict(goal, report.check_findings)
  if passed and decision.block is None:
      goal.status = "complete"
  ```

- `_close`, `agent/actions/contention_actions.py:195`

  ```python
  goal.status = "complete"
  ```

- `action_generate_content_batch`, `agent/actions/contract_swarm_actions.py:1937`

  ```python
  )
  if passed:
      goal.status = "complete"
  ```

- `action_fig_review_sweep_next`, `agent/actions/curation_actions.py:4447`

  ```python
  batch = _fig_batch(databank)
  if not batch:
      goal.status = "complete"
  ```

- `action_curate_sweep_next`, `agent/actions/curation_actions.py:4728`

  ```python
  worklist = retry + fresh
  if not worklist and not any(_pack_waiting(r) for r in databank.values()):
      goal.status = "complete"
  ```

- `action_reopen_curation_goal`, `agent/actions/curation_actions.py:5458`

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

- `action_reopen_extraction_goal`, `agent/actions/extraction_actions.py:1900`

  ```python
  for g in mission.goals:
      if g.type == "pdf_extract" and g.status == "complete":
          g.status = "incomplete"
  ```

- `action_structural_sweep_next`, `agent/actions/mission_actions.py:2511`

  ```python
  if not file_exists:
      if getattr(goal, "origin", "") == "create_backfill":
          goal.status = "complete"
  ```

- `_sweep_first_test`, `agent/actions/mission_actions.py:3496`

  ```python
      effects, mission, run_command
  ):
      goal.status = "complete"
  ```

- `_verify_only_recert`, `agent/actions/mission_actions.py:4714`

  ```python
          if res.return_code != 0 or getattr(res, "timed_out", False):
              return False
  goal.status = "complete"
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4732`

  ```python
  goal.status = "complete"
  ```

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:5756`

  ```python
      )
      existing.reports = []
  existing.status = "incomplete"
  ```

- `apply_startup_verdict`, `agent/actions/mission_actions.py:61`

  ```python
      and getattr(g, "status", "") != want
  ):
      g.status = want
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6332`

  ```python
      )
      continue
  goal.status = "incomplete"  # reopen idiom (harvester)
  ```

- `action_run_test_suite_gate`, `agent/actions/mission_actions.py:6758`

  ```python
  if existing is not None:
      if existing.status == "complete":
          existing.status = "incomplete"
  ```

- `action_quality_sweep_next`, `agent/actions/mission_actions.py:6954`

  ```python
      )
  )
  goal.status = "complete"
  ```

- `_reopen_structural_goal`, `agent/actions/mission_actions.py:97`

  ```python
  if sg.type == "structural" and file_path in (sg.associated_files or []):
      if sg.status == "complete":
          sg.status = "incomplete"
  ```

- `action_judge_task_completion`, `agent/actions/operations_actions.py:573`

  ```python
  done = checks_passed and judge_done
  if done and task_goal is not None:
      task_goal.status = "complete"
  ```

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:434`

  ```python
  if prior is not None:
      if getattr(prior, "status", "") == "complete":
          prior.status = "incomplete"
  ```

- `_maybe_complete_goal`, `agent/actions/reporting_actions.py:492`

  ```python
  if flow_role(report_flow) in STRUCTURAL_WRITER_ROLES and report_status == "success":
      if check_policy.block_reason(goal, last_report.check_findings) is None:
          goal.status = "complete"
  ```

- `action_harvest_research_findings`, `agent/actions/research_plan_actions.py:304`

  ```python
  goal = by_sig.get(sig)
  if goal is not None and goal.status == "complete":
      goal.status = "incomplete"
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


### `mission.goals[].reports`

**append; emptied by `reopen`, and by the archive once the goal is complete**

The archive moves a complete goal's reports to a file and empties the list. Two writers empty the list when they reopen
a goal, the other reopenings leave it. The survey case behind this (a goal completed again on the spot from its stale
last report) was repaired at one of them.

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

- `action_swarm_diagnose_batch`, `agent/actions/contract_swarm_actions.py:2262`

  ```python
  if kind not in ("fix", "module_fix"):
      kind = "fix"
  goal.reports.append(
      DirectiveReport(
          flow="diagnose_batch",
  ```

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:5755`

  ```python
      )
  )
  existing.reports = []
  ```

- `action_record_unresolved_fix_target`, `agent/actions/mission_actions.py:7088`

  ```python
          observations=f"Target resolution got no answer ({cause}); no goal to record it on",
      )
  goal.reports.append(
      DirectiveReport(
          flow=UNRESOLVED_TARGET_FLOW,
  ```

- `action_attach_directive_report`, `agent/actions/reporting_actions.py:672`

  ```python
  for goal in mission.goals:
      if goal.id == last_goal_id:
          goal.reports.append(report)
  ```

- `action_harvest_research_findings`, `agent/actions/research_plan_actions.py:306`

  ```python
  if goal is not None and goal.status == "complete":
      goal.status = "incomplete"
      goal.reports = []
  ```

- `action_book_survey_results`, `agent/actions/survey_actions.py:352`

  ```python
      )
      continue
  goal.reports.append(_report_for(entry))
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:121` (outside any step)

  ```python
      attempts
  )
  goal.reports = []
  ```


### `mission.goals[].regression_reopened`

**owner: `complete` and `reopen`**

The regression sweep and the structural reopen set it; some completions clear it and the six named above do not.

- `_close`, `agent/actions/contention_actions.py:197`

  ```python
  goal.status = "complete"
  goal.superseded_by = superseded_by
  goal.regression_reopened = False
  ```

- `action_structural_sweep_next`, `agent/actions/mission_actions.py:2576`

  ```python
  if per_file and recert.block is None:
      goal.status = "complete"
      goal.regression_reopened = False
  ```

- `_verify_only_recert`, `agent/actions/mission_actions.py:4715`

  ```python
              return False
  goal.status = "complete"
  goal.regression_reopened = False
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4738`

  ```python
  goal.status = "complete"
  goal.regression_reopened = False
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6335`

  ```python
      continue
  goal.status = "incomplete"  # reopen idiom (harvester)
  goal.regression_reopened = not getattr(
      goal, "regression_autocompleted", False
  )
  ```

- `_reopen_structural_goal`, `agent/actions/mission_actions.py:98`

  ```python
  if sg.status == "complete":
      sg.status = "incomplete"
      sg.regression_reopened = not getattr(
          sg, "regression_autocompleted", False
      )
  ```


### `mission.goals[].regression_check_failed`

**owner: `complete` and the regression sweep**

Set by the regression sweep, cleared by some completions and not by the six named above.

- `_close`, `agent/actions/contention_actions.py:198`

  ```python
  goal.superseded_by = superseded_by
  goal.regression_reopened = False
  goal.regression_check_failed = False
  ```

- `_verify_only_recert`, `agent/actions/mission_actions.py:4716`

  ```python
  goal.status = "complete"
  goal.regression_reopened = False
  goal.regression_check_failed = False
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4740`

  ```python
  goal.regression_reopened = False
  goal.regression_autocompleted = False
  goal.regression_check_failed = False
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6341`

  ```python
      goal, "regression_autocompleted", False
  )
  goal.regression_check_failed = True
  ```


### `mission.goals[].regression_autocompleted`

**owner: `complete(by)`**

A check that passes by itself sets it True, a play test sets it False. That difference is meant, and `by` would carry
it; the structural completions leave the old value.

- `_verify_only_recert`, `agent/actions/mission_actions.py:4717`

  ```python
  goal.regression_reopened = False
  goal.regression_check_failed = False
  goal.regression_autocompleted = True  # arm the flip-flop guard
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4739`

  ```python
  goal.status = "complete"
  goal.regression_reopened = False
  goal.regression_autocompleted = False
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6377`

  ```python
  goal.regression_reopened = False
  goal.regression_check_failed = False  # episode closed
  goal.regression_autocompleted = True  # arm the flip-flop guard
  ```


### `mission.goals[].capability_absent`

**widen: once False it stays False; owner `complete`**

Three completions clear it, one only when it is set. The structural ones do not, which is harmless while only functional
goals carry it.

- `_verify_only_recert`, `agent/actions/mission_actions.py:4719`

  ```python
  goal.regression_autocompleted = True  # arm the flip-flop guard
  goal.retest_streak = 0  # the check passed — the harness works for it
  goal.capability_absent = False  # a passing check proves it exists
  ```

- `complete_functional_goal`, `agent/actions/mission_actions.py:4754`

  ```python
  goal.regression_check_failed = False
  if getattr(goal, "capability_absent", False):
      goal.capability_absent = False
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6379`

  ```python
  goal.regression_autocompleted = True  # arm the flip-flop guard
  goal.retest_streak = 0  # check passed — harness works for it
  goal.capability_absent = False  # passing check proves it exists
  ```


### `mission.goals[].search_findings`

**append, one entry a source**

Two escalations write one text. Each replaces the other's, so what a stuck goal's own escalation found is lost when a
common-cause escalation follows, and the reverse. One of them writes a placeholder when it found nothing, over an
earlier finding.

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2954`

  ```python
      )
  summary = str(step_input.context.get("escalation_summary", "") or "").strip()
  goal.search_findings = summary or "(escalation produced no summary)"
  ```

- `action_store_env_escalation_findings`, `agent/actions/mission_actions.py:6539`

  ```python
  for g in getattr(mission, "goals", []) or []:
      if g.id in ids:
          g.search_findings = text
  ```


### `mission.goals[].search_findings_source`

**goes: part of the entry above**

Exists only to say which of the two wrote last.

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2955`

  ```python
  summary = str(step_input.context.get("escalation_summary", "") or "").strip()
  goal.search_findings = summary or "(escalation produced no summary)"
  goal.search_findings_source = "stuck-goal escalation"
  ```

- `action_store_env_escalation_findings`, `agent/actions/mission_actions.py:6540`

  ```python
  if g.id in ids:
      g.search_findings = text
      g.search_findings_source = "common-cause escalation"
  ```


### `mission.pending_warnings`

**owner: `raise_warning`**

`raise_warning` finds an existing warning by kind and subject, re-arms it and gives it up after its attempts. Three
actions append a record themselves, so the same finding can stand twice and never be given up.

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:5680`

  ```python
  if spent >= _GATE_GOAL_REOPEN_CEILING:
      from agent.persistence.models import WarningRecord
      mission.pending_warnings.append(
          WarningRecord(
              kind="quality_gate_unfixable",
  ```

- `action_gate_goal_acceptance`, `agent/actions/pipeline_actions.py:2117`

  ```python
  for c in armed:
      c["required"] = False
  mission.pending_warnings.append(
      WarningRecord(
          kind="authored_test_unsatisfied",
  ```

- `action_reconcile_acceptance`, `agent/actions/pipeline_actions.py:2656`

  ```python
  from agent.persistence.models import WarningRecord
  for k in harness:
      mission.pending_warnings.append(
          WarningRecord(
              kind="authored_test_harness_broken",
  ```

- `raise_warning`, `agent/persistence/models.py:1684`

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
anything added after it read it. A list of entries, each naming its author, removes both.

- `action_apply_contention_resolution`, `agent/actions/contention_actions.py:276`

  ```python
  )
  prior = str(mission.pending_directive or "").strip()
  mission.pending_directive = f"{prior}\n\n{entry}" if prior else entry
  ```

- `action_derive_directive_goals`, `agent/actions/mission_actions.py:1757`

  ```python
      existing_sigs.add(sig)
      functional_count += 1
  mission.pending_directive = ""
  ```

- `action_persist_routing`, `agent/actions/mission_actions.py:7169`

  ```python
  mission.router_findings = findings  # warm start for the routed flow's prompts
  if flow_set == "code_core":
      mission.pending_directive = getattr(mission, "objective", "") or ""
  ```

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:484`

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

- `_store`, `agent/actions/authored_test_actions.py:779`

  ```python
      if c.get("source") != "authored" and c.get("command") != record["command"]
  ]
  goal.acceptance_checks = [authored_check] + demoted
  ```

- `_retire_checks`, `agent/actions/contention_actions.py:170`

  ```python
  cmd = str(check.get("command") or "")
  if check.get("source") == "authored":
      check["required"] = False
  ```

- `_sweep_first_test`, `agent/actions/mission_actions.py:3398`

  ```python
  cmds = {c.get("command") for c in (goal.acceptance_checks or [])}
  if rt["command"] not in cmds:
      goal.acceptance_checks = list(goal.acceptance_checks or []) + [
          {"command": rt["command"], "name": "repair suite", "required": True}
      ]
  ```

- `_authored_test_at_landing`, `agent/actions/mission_actions.py:3772`

  ```python
  for c in goal.acceptance_checks or []:
      if c.get("source") == "authored":
          c["required"] = False
  ```

- `action_gate_goal_acceptance`, `agent/actions/pipeline_actions.py:2116`

  ```python
  exhibit = await authored_test_exhibit(effects, goal)
  for c in armed:
      c["required"] = False
  ```

- `ground_goal_acceptance`, `agent/actions/pipeline_actions.py:2342`

  ```python
          seen.add(c["command"])
          added += 1
  goal.acceptance_checks = merged
  ```

- `action_reconcile_acceptance`, `agent/actions/pipeline_actions.py:2692`

  ```python
  for k in quarantined:
      check = by_command.get(k, {})
      check["required"] = False
  ```


### `mission.goals[].acceptance_grounded`

**owner: whoever owns `acceptance_checks`**

Set with the checks, cleared by the reconcile step, not touched by the authored test or the first-test check, which also
change them.

- `ground_goal_acceptance`, `agent/actions/pipeline_actions.py:2344`

  ```python
  goal.acceptance_checks = merged
  if merged:
      goal.acceptance_grounded = True
  ```

- `action_reconcile_acceptance`, `agent/actions/pipeline_actions.py:2776`

  ```python
      )
      logger.info("reconcile: disarmed check on '%s'", goal.description[:50])
  goal.acceptance_grounded = False
  ```


### `mission.goals[].description`

**owner: the goal's maker, once; the brief and the contract text are shown from the design, not copied in**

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

- `action_derive_project_goals`, `agent/actions/mission_actions.py:1407` (while building)

  ```python
  if existing_goal is not None:
      if content_brief:
          existing_goal.description = description
  ```


### `mission.goals[].lint_reviewed`

**owner: `check_policy.spend`**

`spend` marks a review as used from the one table of check kinds; the diagnosis burst sets the lint mark itself. Same
value today, two places to change.

- `action_swarm_diagnose_batch`, `agent/actions/contract_swarm_actions.py:2291`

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

**owner: the quality gate's verdict; `reopen` clears it**

Set by the pass, by the harvest when all it found was suppressed, and by a raised ceiling (`reopen_for_raised_ceiling`,
through a computed name the scan cannot follow). Cleared by the polish harvest, but not by the regression sweep when it
reopens a goal after the gate passed: the repair is then not gated again.

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:5928`

  ```python
  )
  if suppressed and not (created or reopened or skipped):
      mission.quality_verified = True
  ```

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:495`

  ```python
  landed = created + reopened + len(directives)
  if landed:
      mission.quality_verified = False
  ```

- `action_mark_quality_verified`, `agent/actions/polish_actions.py:54`

  ```python
  if not mission:
      return StepOutput(result={"ok": False}, observations="No mission")
  mission.quality_verified = True
  ```


### `mission.goals[].last_completed_at`

**owner: `complete`**

Milestones stamp the moment a goal is met. For every other goal the archive stamps it when it moves the reports away, so
a goal completed without a report never gets one (7 of 289 complete goals in the saved missions).

- `apply_status`, `agent/milestones.py:154`

  ```python
  g.status = status
  if status == "complete":
      g.last_completed_at = datetime.now(timezone.utc).isoformat()
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:128` (outside any step)

  ```python
  goal.diagnosis_traced = []
  goal.diagnosis_unresolved = []
  goal.last_completed_at = _now_iso()
  ```


## Writers agree

### `mission.goals`

**append; replaced only by the first design**

Eleven functions append, each with its own signature against doubles. `derive_project_goals` replaces the whole list:
right for a first design, wrong if goals exist, and nothing says so.

- `action_derive_curation_goals`, `agent/actions/curation_actions.py:1394`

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

- `action_derive_project_goals`, `agent/actions/mission_actions.py:1590`

  ```python
  goal_dicts = [g.model_dump() for g in goals]
  if hasattr(mission, "goals"):
      mission.goals = goals
  ```

- `action_derive_directive_goals`, `agent/actions/mission_actions.py:1692`

  ```python
      if file_path not in arch.creation_order:
          arch.creation_order.append(file_path)
  mission.goals.append(
      structural_goal(
          description=str(
  ```

- `action_handle_events`, `agent/actions/mission_actions.py:306`

  ```python
      )
      continue
  mission.goals.append(functional_goal(description=msg, origin="directive"))
  ```

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:5759`

  ```python
  else:
      reopened = False
      mission.goals.append(
          quality_goal(
              # Whole. This description IS the diagnosis brief — the only
  ```

- `action_run_test_suite_gate`, `agent/actions/mission_actions.py:6768`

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

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:465`

  ```python
          description=text, origin="polish_gate", finding_signature=sig
      )
  mission.goals.append(goal)
  ```

- `_backfill_untracked_file_goals`, `agent/actions/reporting_actions.py:583`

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

Worth checking: the quality harvest gives a finding up after three attempts by counting this list on a complete goal,
which the archive may have emptied by then (not traced). Five places, one record type; three name a placeholder as the
target, because the attempt changed no one file.

- `_sweep_after_file_ops`, `agent/actions/mission_actions.py:3869`

  ```python
  prior_diag_summary, prior_interact_headline = _prior_diagnosis_context(goal)
  goal.retest_streak = 0
  goal.failed_attempts.append(
      FailedAttempt(
          target_file=fops_target,
  ```

- `_sweep_after_project_ops`, `agent/actions/mission_actions.py:4083`

  ```python
  prior_diag_summary, prior_interact_headline = _prior_diagnosis_context(goal)
  goal.retest_streak = 0  # a fix attempt landed — the streak is over
  goal.failed_attempts.append(
      FailedAttempt(
          target_file=_ENV_ATTEMPT_TARGET,
  ```

- `_sweep_after_diagnose`, `agent/actions/mission_actions.py:4169`

  ```python
  if getattr(last_report, "conclusion_rejected", False):
      from agent.persistence.models import FailedAttempt
      goal.failed_attempts.append(
          FailedAttempt(
              target_file=getattr(last_report, "target_file", "") or "",
  ```

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:5746`

  ```python
  from agent.persistence.models import FailedAttempt
  prior_diag, prior_headline = _prior_diagnosis_context(existing)
  existing.failed_attempts.append(
      FailedAttempt(
          target_file=_ENV_ATTEMPT_TARGET,
  ```

- `action_quality_sweep_next`, `agent/actions/mission_actions.py:6940`

  ```python
  touched = list(_rget(last, "files_affected", []) or [])
  status = str(_rget(last, "status", "") or "")
  goal.failed_attempts.append(
      FailedAttempt(
          target_file=_ENV_ATTEMPT_TARGET,
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:122` (outside any step)

  ```python
  )
  goal.reports = []
  goal.failed_attempts = []
  ```


### `mission.goals[].retest_streak`

**transition: +1 on a retest, 0 on a fix or a pass**

The writers agree. `store_goal_search_findings` puts back the value an escalation that never started had changed; under
S6 that step books only what happened, and the undo goes.

- `action_goal_search_gate`, `agent/actions/diagnosis_session_actions.py:2420`

  ```python
  goal.escalation_count = int(getattr(goal, "escalation_count", 0) or 0) + 1
  goal.last_escalation_attempts = attempts
  goal.retest_streak = 0  # the escalation consumes the signal
  ```

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2938`

  ```python
  for field in ("escalation_count", "last_escalation_attempts", "retest_streak"):
      if field in prior:
          setattr(goal, field, int(prior[field] or 0))
  ```

- `_sweep_after_file_ops`, `agent/actions/mission_actions.py:3868`

  ```python
      )
  prior_diag_summary, prior_interact_headline = _prior_diagnosis_context(goal)
  goal.retest_streak = 0
  ```

- `_sweep_after_project_ops`, `agent/actions/mission_actions.py:4082`

  ```python
  from agent.persistence.models import FailedAttempt
  prior_diag_summary, prior_interact_headline = _prior_diagnosis_context(goal)
  goal.retest_streak = 0  # a fix attempt landed — the streak is over
  ```

- `_sweep_after_diagnose`, `agent/actions/mission_actions.py:4232`

  ```python
  if guidance:
      goal.retest_count = retests_used + 1
      goal.retest_streak = int(getattr(goal, "retest_streak", 0) or 0) + 1
  ```

- `_sweep_interact_failure`, `agent/actions/mission_actions.py:4540`

  ```python
  if getattr(last_report, "acceptance_vetoed", False):
      goal.retest_count = int(getattr(goal, "retest_count", 0) or 0) + 1
      goal.retest_streak = int(getattr(goal, "retest_streak", 0) or 0) + 1
  ```

- `_verify_only_recert`, `agent/actions/mission_actions.py:4718`

  ```python
  goal.regression_check_failed = False
  goal.regression_autocompleted = True  # arm the flip-flop guard
  goal.retest_streak = 0  # the check passed — the harness works for it
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6378`

  ```python
  goal.regression_check_failed = False  # episode closed
  goal.regression_autocompleted = True  # arm the flip-flop guard
  goal.retest_streak = 0  # check passed — harness works for it
  ```


### `mission.goals[].retest_count`

**count (only up)**

Two places add one.

- `_sweep_after_diagnose`, `agent/actions/mission_actions.py:4228`

  ```python
  retests_used = int(getattr(goal, "retest_count", 0) or 0)
  if guidance:
      goal.retest_count = retests_used + 1
  ```

- `_sweep_interact_failure`, `agent/actions/mission_actions.py:4508`

  ```python
  if getattr(last_report, "verdict_lost", False):
      goal.retest_count = int(getattr(goal, "retest_count", 0) or 0) + 1
  ```


### `mission.goals[].escalation_count`

**count (only up)**

One adds, one takes back what never started: the same undo as the streak.

- `action_goal_search_gate`, `agent/actions/diagnosis_session_actions.py:2418`

  ```python
  }
  if streak >= _RETEST_STREAK_ESCALATE:
      goal.escalation_count = int(getattr(goal, "escalation_count", 0) or 0) + 1
  ```

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2938`

  ```python
  for field in ("escalation_count", "last_escalation_attempts", "retest_streak"):
      if field in prior:
          setattr(goal, field, int(prior[field] or 0))
  ```


### `mission.goals[].last_escalation_attempts`

**owner: the escalation gate**

The second writer is the same undo.

- `action_goal_search_gate`, `agent/actions/diagnosis_session_actions.py:2419`

  ```python
  if streak >= _RETEST_STREAK_ESCALATE:
      goal.escalation_count = int(getattr(goal, "escalation_count", 0) or 0) + 1
      goal.last_escalation_attempts = attempts
  ```

- `action_store_goal_search_findings`, `agent/actions/diagnosis_session_actions.py:2938`

  ```python
  for field in ("escalation_count", "last_escalation_attempts", "retest_streak"):
      if field in prior:
          setattr(goal, field, int(prior[field] or 0))
  ```


### `mission.goals[].authored_test`

**owner: `_store`; the landing step sets its result**

One makes the record, the other writes the last result into it.

- `_store`, `agent/actions/authored_test_actions.py:780`

  ```python
  ]
  goal.acceptance_checks = [authored_check] + demoted
  goal.authored_test = dict(record)
  ```

- `_authored_test_at_landing`, `agent/actions/mission_actions.py:3704`

  ```python
  rec["last_result"] = "green" if observed.get("passed") else "red"
  rec["last_run"] = report
  goal.authored_test = rec
  ```


### `mission.goals[].authored_test_attempts`

**count (only up)**

Two places add one, in two outcomes of the same step.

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

- `action_conclude_diagnosis`, `agent/actions/diagnosis_session_actions.py:1695`

  ```python
  goal.test_guidance = test_guidance
  goal.diagnosis_unresolved = _unresolved
  goal.diagnosis_traced = _ledger
  ```

- `_persist_ledgers`, `agent/actions/diagnosis_session_actions.py:1726`

  ```python
      or list(getattr(goal, "diagnosis_unresolved", []) or []) != missing
  ):
      goal.diagnosis_traced = ledger
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:123` (outside any step)

  ```python
  goal.reports = []
  goal.failed_attempts = []
  goal.diagnosis_traced = []
  ```


### `mission.goals[].diagnosis_unresolved`

**owner: the diagnosis conclusion**

As above.

- `action_conclude_diagnosis`, `agent/actions/diagnosis_session_actions.py:1690`

  ```python
  goal.expected_error = expected_error
  goal.test_guidance = test_guidance
  goal.diagnosis_unresolved = _unresolved
  ```

- `_persist_ledgers`, `agent/actions/diagnosis_session_actions.py:1727`

  ```python
  ):
      goal.diagnosis_traced = ledger
      goal.diagnosis_unresolved = missing
  ```

- `archive_mission_overflow`, `agent/persistence/archive.py:124` (outside any step)

  ```python
  goal.failed_attempts = []
  goal.diagnosis_traced = []
  goal.diagnosis_unresolved = []
  ```


### `mission.reopen_pairs[].state`

**transition: counting, held, then resolved or unreconciled**

Three writers, one for each change. A model of what `status` could be.

- `_unreconciled`, `agent/actions/contention_actions.py:125`

  ```python
  pair.state = "unreconciled"
  ```

- `action_apply_contention_resolution`, `agent/actions/contention_actions.py:259`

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

- `_unreconciled`, `agent/actions/contention_actions.py:126`

  ```python
  pair.state = "unreconciled"
  pair.decision = why
  ```

- `action_apply_contention_resolution`, `agent/actions/contention_actions.py:259`

  ```python
  retired = await _retire_checks(effects, mission, loser, f"goal {winner.id}")
  _close(loser, winner.id)
  pair.state, pair.governing, pair.decision = "resolved", winner.id, decision
  ```


### `mission.pending_warnings[].status`

**transition: pending, dispatched, abandoned**

Both writers are methods of the mission record.

- `raise_warning`, `agent/persistence/models.py:1698`

  ```python
      return False
  if existing.attempts >= max_attempts:
      existing.status = "abandoned"
  ```

- `dispatch_warning`, `agent/persistence/models.py:1724`

  ```python
      continue
  w.attempts += 1
  w.status = "dispatched"
  ```


### `mission.architecture`

**latest, through `store_design`**

The design parser and the design gate's verdict. Under S3b this is where the design's invariants are checked, so it
needs one door.

- `action_parse_and_store_architecture`, `agent/actions/mission_actions.py:655`

  ```python
          observations=f"Architecture failed validation: {e}",
      )
  mission.architecture = arch
  ```

- `action_ground_design_gate_verdict`, `agent/actions/mission_actions.py:941`

  ```python
  arch.coherence_reason = ""
  arch.coherence_grounded = True
  mission.architecture = arch
  ```


### `mission.common_cause_seen`

**append; `forget(signature)`**

The sweep replaces the list with what it computed, the escalation takes one entry out when it never started.

- `action_regression_sweep`, `agent/actions/mission_actions.py:6245`

  ```python
      if s_ in sig_map
  ]
  mission.common_cause_seen = seen_sigs
  ```

- `action_store_env_escalation_findings`, `agent/actions/mission_actions.py:6516`

  ```python
  seen = list(getattr(mission, "common_cause_seen", None) or [])
  if signature and signature in seen:
      mission.common_cause_seen = [s for s in seen if s != signature]
  ```


### `mission.polish_entries`

**count (only up)**

Two outcomes of one step.

- `action_harvest_polish_findings`, `agent/actions/polish_actions.py:491`

  ```python
      )
  mission.polish_designed = designed
  mission.polish_entries = int(getattr(mission, "polish_entries", 0) or 0) + 1
  ```

- `_triage_failed`, `agent/actions/polish_actions.py:558`

  ```python
      )
  )
  mission.polish_entries = int(getattr(mission, "polish_entries", 0) or 0) + 1
  ```


### `mission.regression_dirty`

**transition: an edit sets it, the sweep clears it**

A latch with one writer on each side.

- `action_regression_sweep`, `agent/actions/mission_actions.py:6048`

  ```python
  sc = get_step_context() or {}
  cycle = int(sc.get("cycle", 0) or 0)
  mission.regression_dirty = False
  ```

- `action_attach_directive_report`, `agent/actions/reporting_actions.py:699`

  ```python
  )
  if report.files_affected:
      mission.regression_dirty = True
  ```


### `mission.dispatch_history`

**append; the archive trims it**

Two of the three are the archive.

- `action_finalize_mission`, `agent/actions/mission_actions.py:1028`

  ```python
      logger.debug("finalize: transient flush failed", exc_info=True)
  if effects and hasattr(effects, "archive_overflow"):
      await effects.archive_overflow(mission)
  ```

- `action_attach_directive_report`, `agent/actions/reporting_actions.py:674`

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

- `archive_mission_overflow`, `agent/persistence/archive.py:157` (outside any step)

  ```python
      overflow
  )
  del dispatch[:-DISPATCH_CAP]
  ```


### `mission.status`

**transition, by the operator's events and the finishing step**

Most of it is written outside any step: the loop pauses, and three commands and a raised ceiling set it active again,
one command (`mission reopen`) with a count and a directive beside it.

- `action_finalize_mission`, `agent/actions/mission_actions.py:1004`

  ```python
      )
  if step_input.params.get("abort", False):
      mission.status = "aborted"
  ```

- `action_handle_events`, `agent/actions/mission_actions.py:246`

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

- `run_agent`, `agent/loop.py:469` (outside any step)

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

- `_book_cycles`, `agent/loop.py:232` (outside any step)

  ```python
  try:
      from agent.persistence.models import CounterIncOp
      await effects.mission_apply([CounterIncOp(field="cycles_consumed", n=cycle)])
  ```

- `run_agent`, `agent/loop.py:326` (outside any step)

  ```python
  )
  try:
      _m.cycles_consumed = int(getattr(_m, "cycles_consumed", 0) or 0) + cycle
  ```


### `mission.pending_return`

**transition: the loop sets it when it parks, the next start takes it**

No step writes it.

- `run_agent`, `agent/loop.py:662` (outside any step)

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

34 functions in steps and four outside, one operation. The categories and the reader are S7's subject.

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

- `_unreconciled`, `agent/actions/contention_actions.py:145`

  ```python
  )
  logger.error("contention: %s", message.splitlines()[0])
  mission.notes.append(
      NoteRecord(
          content=message,
  ```

- `_retire_checks`, `agent/actions/contention_actions.py:179`

  ```python
  goal.acceptance_checks = kept
  if retired:
      mission.notes.append(
          NoteRecord(
              content=(
  ```

- `action_apply_contention_resolution`, `agent/actions/contention_actions.py:289`

  ```python
      outcome = f"unreconciled ({why[:120]})"
  if pair.state == "resolved":
      mission.notes.append(
          NoteRecord(
              content=(
  ```

- `action_generate_content_batch`, `agent/actions/contract_swarm_actions.py:1942`

  ```python
      else:
          failed.append(path)
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_swarm_diagnose_batch`, `agent/actions/contract_swarm_actions.py:2293`

  ```python
      if getattr(g, "lint_reviewed", None) is False:
          g.lint_reviewed = True
  mission.notes.append(
      NoteRecord(
          # Content = the triaged goal-id ledger the candidate filter reads.
  ```

- `action_create_fix_task_from_diagnosis`, `agent/actions/diagnostic_actions.py:170`

  ```python
      else "Diagnosis completed — see directive report"
  )
  saved = await effects.push_note(
      content=note_content,
      category="failure_analysis",
  ```

- `_note_flush_mismatch`, `agent/actions/interactive_actions.py:2188`

  ```python
  writer_line = f" Written by: {', '.join(writers)}." if writers else ""
  try:
      await effects.push_note(
          content=(
              f"{marker}: the post-session flush declared {patterns}, and {stale} "
  ```

- `_reopen_structural_goal`, `agent/actions/mission_actions.py:101`

  ```python
      sg, "regression_autocompleted", False
  )
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_finalize_mission`, `agent/actions/mission_actions.py:1028`

  ```python
      logger.debug("finalize: transient flush failed", exc_info=True)
  if effects and hasattr(effects, "archive_overflow"):
      await effects.archive_overflow(mission)
  ```

- `_note_accepted_findings`, `agent/actions/mission_actions.py:1988`

  ```python
      return
  from agent.persistence.models import NoteRecord
  mission.notes.append(
      NoteRecord(
          content=check_policy.notes_text(decision.notes),
  ```

- `_note_repair_econ`, `agent/actions/mission_actions.py:2031`

  ```python
      size = 0
  failure_class = _repair_failure_class(report)
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_handle_events`, `agent/actions/mission_actions.py:284`

  ```python
  for event_id, msg, as_goal in user_messages:
      if event_id not in noted:
          mission.notes.append(
              NoteRecord(
                  content=msg,
  ```

- `_phase_exit_seam_gate`, `agent/actions/mission_actions.py:3154`

  ```python
  for line in cruft:
      logger.info("Seam gate: %s", line)
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `_authored_test_at_landing`, `agent/actions/mission_actions.py:3774`

  ```python
          c["required"] = False
  await _quarantine_authored_file(effects, path, "landing")
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_harvest_quality_findings`, `agent/actions/mission_actions.py:5617`

  ```python
  fresh = await effects.load_mission()
  if fresh is not None and len(fresh.notes) > len(mission.notes):
      mission.notes = fresh.notes
  ```

- `action_regression_sweep`, `agent/actions/mission_actions.py:6345`

  ```python
  bad_check = next(c for c, r in rows if not r["passed"])
  bad_cmd = bad_check["command"]
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_store_env_escalation_findings`, `agent/actions/mission_actions.py:6542`

  ```python
          g.search_findings_source = "common-cause escalation"
          stored += 1
  mission.notes.append(
      NoteRecord(
          content=(
  ```

- `action_parse_and_store_architecture`, `agent/actions/mission_actions.py:682`

  ```python
      ]
      arch_summary += "\nState contracts:\n" + "\n".join(state_lines)
  mission.notes.append(
      NoteRecord(
          content=arch_summary,
  ```

- `action_ground_design_gate_verdict`, `agent/actions/mission_actions.py:960`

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

- `action_reconcile_acceptance`, `agent/actions/pipeline_actions.py:2749`

  ```python
  for k in disarmed:
      goal.acceptance_conflicts.pop(k, None)
      mission.notes.append(
          NoteRecord(
              content=(
  ```

- `_triage_failed`, `agent/actions/polish_actions.py:551`

  ```python
  )
  logger.error("polish harvest: %s", message)
  mission.notes.append(
      NoteRecord(
          content=f"{message}\nWhat the consumer reported:\n{listed or '(nothing)'}",
  ```

- `action_apply_quality_gate_results`, `agent/actions/refinement_actions.py:1015`

  ```python
  if target_file:
      note_content += f" (file: {target_file})"
  await effects.push_note(
      content=note_content,
      category="failure_analysis",
  ```

- `action_push_note`, `agent/actions/refinement_actions.py:62`

  ```python
  saved = False
  if effects:
      saved = await effects.push_note(
          content=content_str,
          category=category,
  ```

- `action_attach_directive_report`, `agent/actions/reporting_actions.py:794`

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

- `action_harvest_research_findings`, `agent/actions/research_plan_actions.py:271`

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

- `archive_mission_overflow`, `agent/persistence/archive.py:144` (outside any step)

  ```python
      overflow
  )
  del notes[:-NOTES_CAP]
  ```

- `_warn_token_limit`, `agent/runtime.py:1313` (outside any step)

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

## Proposed with goal admission, 2026-12-31: waiting for the operator

Not ruled on. Written by hand, beside the rendered part above: these fields gained a writer, or are new, with the
admission step (`agent/goal_admission/`, `agent/actions/admission_actions.py`). `rulings.tsv` has no row for them yet, so
`python -m dev.flow_contract rulings` refuses to render until they are ruled on and entered (it already refused for
`gate_failures`, `round_failures` and `retired_reports`, which came with r107 and r108).

| field | writers | proposed ruling | why |
|---|---|---|---|
| `mission.goals[].pass_criteria` | 2, and the factory | append, one attributed block a source; the factory writes the first | An addition says who asked for it and when, and what the goal was held to stays above it. **Disagree:** the polish harvest replaces the whole text when a consumer reports the same finding again, and with it whatever was added since. |
| `mission.goals[].repro_commands` | 2, and the factory | latest, with `verification_evidence` | Both writers put in what the newest probe typed, one for a finding the signature finds and one for a finding the model matches. |
| `mission.goals[].verification_evidence` | 2, and the factory | latest, with `repro_commands` | The same two. One function for both, `take_probe(goal, commands, printed)`, would keep the pair together. |
| `mission.goals[].acceptance_derive_attempts` | 2 | count (only up); 0 when what is to be derived changes | The derivation counts its tries. An added criterion is a new thing to derive a check for, so the tries start again. |
| `mission.goals[].acceptance_grounded` | 3, was 2 | owner: whoever owns `acceptance_checks`, as proposed above | The third writer clears it when a criterion is added, for the same reason. |
| `mission.goals[].gate_failures` | 4, was 3 (the scan sees 3) | count (only up); 0 when the gate passes | The admission step sets it to one on a goal it files for the gate, as the quality harvest does on the one it files itself. |
| `mission.goals[].filed` | the factory | owner: the goal's maker, once; the model refuses a second write | New: who filed the goal, when, the consumer round and the finding behind it. `origin` says the same as `filed.by` and could go once no stored goal lacks the record. |
| `mission.proposals` | 2, both in `ledger.py` | owner: `ledger.py`; append, and an entry is replaced whole by its next state | New: what was proposed and what became of it. Entries are frozen. |
| `mission.consumer_session` | 1 | owner: the polish harvest; the last round's stands | New: the transcript, for the proposals made from it. |
| `mission.pending_directive_round` | 3 | goes with `pending_directive`: one record holding the text and its round | New: says that a directive carries a round's design questions. Its three writers are three of that field's five; one entry an author, as proposed above, would hold both. |
| `mission.quality_verified` | 4, was 3 | owner: the quality gate's verdict; `reopen` clears it, as proposed above | The admission step and the reversal's ruling clear it when a goal is filed or reopened. The polish harvest no longer does for a finding it only proposes. |
| `mission.goals` | was 13, now 14 | append; replaced only by the first design | The polish harvest and the directive planner no longer append behaviours; the admission step does (`carry_out`, `release`). |
