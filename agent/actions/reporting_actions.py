"""Reporting chain actions — DirectiveReport production and goal attachment.

Tier Records Architecture:
  - compile_directive_report: inference-based summary for file_ops, diagnose_issue, interact
  - build_directive_report: mechanical summary for project_ops
  - attach_directive_report: receives report in mission_control, attaches to goal

These actions implement the Tier 3 → Tier 2 reporting chain.
Flow_directive flows produce a DirectiveReport before tail-calling back
to mission_control. Mission_control attaches the report to the goal.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from agent import check_policy
from agent.flow_facts import flow_role
from agent.models import StepInput, StepOutput

# Non-application files: build/config, tests, dotfiles, and package
# markers. Shared policy for BOTH architecture-drift detection and the
# create-loophole backfill — a bare package ``__init__.py`` or a
# pyproject is not smuggled application code and must NOT accrue a
# structural gate goal. A backfill goal for a file the architecture
# never declares is one the structural sweep cannot select (its walk is
# architecture-derived: creation_order ∪ modules ∪ data_shapes), so it
# strands the sweep in a no-dispatch loop until the guard kills the run
# (2026-07-17 swarm round 3: a `src/__init__.py` backfill goal stalled
# the mission at structural 9/10, before the environment boundary).
_INFRASTRUCTURE_NAMES = frozenset(
    {
        "pyproject.toml",
        "setup.cfg",
        "setup.py",
        "requirements.txt",
        "uv.lock",
        "README.md",
        "readme.md",
        "CHANGELOG.md",
        ".gitignore",
        ".editorconfig",
        ".flake8",
        ".pre-commit-config.yaml",
        "Makefile",
        "Dockerfile",
        "docker-compose.yml",
    }
)
_INFRASTRUCTURE_PREFIXES = (".", "tests/", "test_", "__pycache__/")
_INFRASTRUCTURE_SUFFIXES = ("__init__.py",)


def is_infrastructure_file(filepath: str) -> bool:
    """True for a non-application file (see the policy note above)."""
    if not filepath:
        return False
    if os.path.basename(filepath) in _INFRASTRUCTURE_NAMES:
        return True
    if filepath.startswith(_INFRASTRUCTURE_PREFIXES):
        return True
    if filepath.endswith(_INFRASTRUCTURE_SUFFIXES):
        return True
    return False


logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
# Tier 3 → Tier 2: Directive Report Production
# ══════════════════════════════════════════════════════════════════════


def _coerce_files_list(files_changed: Any) -> list[str]:
    """Normalize files_changed (possibly scalar, None, list) to list[str]."""
    if isinstance(files_changed, list):
        return [str(f) for f in files_changed]
    if files_changed:
        return [str(files_changed)]
    return []


def _wrap_report(report: Any, flow_name: str, status: str) -> StepOutput:
    """Package a DirectiveReport into the standard StepOutput shape."""
    return StepOutput(
        result={"report_compiled": True},
        observations=f"{flow_name} report: {status}",
        context_updates={"directive_report": report.model_dump()},
    )


async def action_compile_directive_report(step_input: StepInput) -> StepOutput:
    """Produce a DirectiveReport using inference to summarize flow results.

    Used by inference-based flow_directive flows (file_ops, diagnose_issue,
    interact) as a step before tail-calling to mission_control.

    Reads accumulated context (files_changed, validation_results,
    terminal_output, edit_summary, diagnosis, etc.)
    and produces a natural language summary via inference.

    Context optional: files_changed, validation_results, terminal_output,
        edit_summary, diagnosis, bail_reason,
        inference_response
    Params: flow_name (str), status (str)
    Publishes: directive_report
    """
    effects = step_input.effects
    params = step_input.params
    ctx = step_input.context

    def held(key: str, default: Any = "") -> Any:
        """The value of a key only some of the flows that report have."""
        return ctx.get(key, default) if step_input.declares(key) else default

    flow_name = params.get("flow_name", step_input.meta.flow_name or "unknown")
    status = params.get("status", "success")

    # Gather available context for summarization
    files_changed = held("files_changed", [])
    validation_results = held("validation_results", {})
    terminal_output = held("terminal_output", "")
    edit_summary = held("edit_summary", "")
    diagnosis = held("diagnosis", {})
    bail_reason = held("bail_reason", "")
    # Why the flow could not do its job, where the step before says so.
    failure = held("failure", None)
    too_large = failure is not None and failure.key == "too_large"
    edit_failure = failure.message if failure and not too_large else ""

    # Build evidence string for inference
    evidence_parts = []
    if files_changed:
        evidence_parts.append(
            f"Files affected: {', '.join(_coerce_files_list(files_changed))}"
        )
    if edit_summary:
        evidence_parts.append(f"Edit summary: {edit_summary}")
    if bail_reason:
        evidence_parts.append(f"Bail reason: {bail_reason}")
    if diagnosis:
        if isinstance(diagnosis, dict):
            root_cause = diagnosis.get("root_cause", "")
            if root_cause:
                evidence_parts.append(f"Diagnosis: {root_cause}")
        else:
            evidence_parts.append(f"Diagnosis: {str(diagnosis)}")
    if terminal_output:
        # Truncate terminal output for the summary prompt
        output_snippet = str(terminal_output)
        evidence_parts.append(f"Terminal output (excerpt):\n{output_snippet}")
    if validation_results:
        if isinstance(validation_results, list):
            passed = [
                c for c in validation_results if isinstance(c, dict) and c.get("passed")
            ]
            failed = [
                c
                for c in validation_results
                if isinstance(c, dict) and not c.get("passed")
            ]
            if passed:
                evidence_parts.append(
                    f"Checks passed: {', '.join(c.get('name', '?') for c in passed)}"
                )
            if failed:
                evidence_parts.append(
                    f"Checks failed: {', '.join(c.get('name', '?') for c in failed)}"
                )

    evidence = (
        "\n".join(evidence_parts)
        if evidence_parts
        else "No detailed evidence available."
    )

    # Build checks lists — and reconstruct the gate's failure text from the
    # failed checks' captured stderr/stdout. The gate (run_checks) records each
    # check's error output on the check dict, but only `validation_results` is
    # threaded to this report step (not the formatted `validation_output`
    # string, and not `terminal_output` — that key is set only by the interact
    # flow's program run). So a file_ops/structural failure report otherwise
    # lands with an EMPTY terminal_output, and the re-diagnose that reads
    # last_report.terminal_output gets no live error: the diagnose seed drops
    # its "## What crashed"/"## Transcript" sections and the model fixates on a
    # stale prior-attempt headline. Proven cache-independent (reproduces
    # identically with flow_kv_cache off). Rebuild it here so the report
    # faithfully records what failed.
    checks_failed = []
    gate_error_blocks: list[str] = []
    if isinstance(validation_results, list):
        for check in validation_results:
            if isinstance(check, dict):
                name = check.get("name", "unknown")
                if not check.get("passed"):
                    checks_failed.append(name)
                    detail = (
                        check_policy.detail(check)
                        or str(check.get("stderr", "") or "").strip()
                        or str(check.get("stdout", "") or "").strip()
                    )
                    gate_error_blocks.append(
                        f"[FAIL] {name}" + (f"\n{detail}" if detail else "")
                    )
    gate_error = "\n".join(gate_error_blocks)
    check_findings = (
        check_policy.findings_of_rows(validation_results)
        if isinstance(validation_results, list)
        else []
    )

    # Files affected as list of strings
    files_list = _coerce_files_list(files_changed)

    # The verdict IS the report (FIX_LIST tier_20260924 §2.1 / §6.1). An
    # interact round's evaluator already wrote the headline and summary the
    # goal needs; a second inference over the transcript used to re-tell
    # them — and told them wrong: 28 of one run's 75 failed verdicts came
    # back "successfully launched … no visible errors", and that text, not
    # the verdict, became the next diagnosis's "What happened". The
    # deterministic evaluator publishes the same two keys, so its mechanical
    # summary rides verbatim too. Other flows have no evaluator and keep the
    # inference below.
    acceptance_vetoed = bool(held("acceptance_vetoed", False))
    verdict_headline = str(held("headline", "") or "").strip()
    verdict_summary = str(held("summary", "") or "").strip()
    play_test = flow_role(flow_name) == "play_test"
    has_verdict = play_test and bool(verdict_headline and verdict_summary)
    # A LOST verdict: the evaluation turn produced no answer (an over-window
    # prompt, no free seat, a degenerate generation), so parse_evaluation
    # never ran and neither key exists. The session's behaviour was never
    # judged — the report says so, names the cause from the turn's own
    # error, and the sweep retests instead of diagnosing.
    # So is a play test whose terminal never started: nothing ran, so there is
    # no behaviour and no command result to judge.
    no_terminal = held("no_terminal", None)
    terminal_failure = no_terminal.message if no_terminal else ""
    # Or one whose run broke: what it printed until then is no account of it.
    broke = failure.message if play_test and failure else ""
    verdict_lost = (
        play_test
        and status == "failed"
        and not verdict_headline
        and not verdict_summary
    )

    summary = f"{flow_name} completed with status: {status}"
    if has_verdict:
        summary = verdict_summary
        if acceptance_vetoed and checks_failed:
            # The evaluator never saw the replay checks; name what vetoed.
            summary += "\n\nDeterministic replay check vetoed the pass: " + ", ".join(
                checks_failed
            )
    elif verdict_lost and terminal_failure:
        summary = (
            f"The terminal did not start: {terminal_failure}. Nothing was run, "
            "so nothing was judged."
        )
    elif verdict_lost and broke:
        summary = (
            f"The program was not run to the end: {broke}. "
            "Its behaviour was not judged."
        )
    elif verdict_lost:
        reason = (
            str(held("inference_error", "") or "").strip()
            or "no parseable answer after the retries"
        )
        summary = (
            f"The evaluator returned no verdict: {reason}. "
            "The session's behaviour was not judged."
        )
    elif flow_role(flow_name) == "edit" and status == "failed" and edit_failure:
        # The cause as the write flow stated it, not re-told by a model, and
        # what is in the workspace for it.
        written = ", ".join(files_list)
        summary = (
            f"The edit stopped after {written} was written: {edit_failure}"
            if written
            else f"Nothing was written: {edit_failure}"
        )
    elif flow_role(flow_name) == "diagnose" and status == "failed" and bail_reason:
        # A diagnosis that ended on a stated reason (a conclusion the project
        # contradicted twice — §16.6/§20.2) reports that reason verbatim: the
        # next round is seeded from it, and a re-telling is how a refutation
        # becomes a rumour (§2.1).
        summary = f"The diagnosis ended without a usable conclusion: {bail_reason}"
    elif effects and evidence_parts:
        prompt = (
            f"Summarize what happened in this {flow_name} execution in 2-3 sentences.\n"
            f"Status: {status}\n\n"
            f"Evidence:\n{evidence}\n\n"
            f"Write a concise, factual summary. Focus on: what was accomplished, "
            f"what failed (if anything), and the current state. "
            f"Do NOT use JSON or structured format — just plain text."
        )
        try:
            # EFFORT 0 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md): a
            # 2-3 sentence compression at the end of every file_ops, diagnose
            # and interact flow, the most frequent model call in code_core.
            # Undeclared it was served default_effort (100 on gemma-4-31b).
            result = await effects.run_inference(
                prompt=prompt,
                config_overrides={"temperature": 0.1, "effort": 0},
            )
            if result.text and result.text.strip():
                summary = result.text.strip()
        except Exception as e:
            logger.warning("Directive report inference failed: %s", e)
            # Fall back to mechanical summary
            summary = "; ".join(evidence_parts) if evidence_parts else summary

    # Extract recommended_flow from diagnosis if present
    recommended_flow = ""
    # Phase A — pull structured operation spec from the diagnosis dict.
    # action_compile_diagnosis populates these from the flattened schema
    # conclude_diagnosis produces. Empty defaults keep non-diagnose reports
    # untouched.
    target_file = ""
    target_symbol = ""
    root_cause = ""
    change_spec = ""
    diagnosis_kind = ""
    module_statement = ""
    module_operation = ""
    # Multi-symbol patching (505 round) — carry related_symbols
    # through so the dispatcher can thread them into subsequent
    # fix dispatches. Non-diagnose flows leave this empty.
    related_symbols: list[str] = []
    if isinstance(diagnosis, dict):
        recommended_flow = diagnosis.get("recommended_flow", "") or ""
        target_file = str(diagnosis.get("target_file", "") or "")
        target_symbol = str(diagnosis.get("target_symbol", "") or "")
        root_cause = str(diagnosis.get("root_cause", "") or "")
        change_spec = str(diagnosis.get("change_spec", "") or "")
        diagnosis_kind = str(diagnosis.get("kind", "") or "")
        module_statement = str(diagnosis.get("module_statement", "") or "")
        module_operation = str(diagnosis.get("module_operation", "") or "")
        raw_rel = diagnosis.get("related_symbols", []) or []
        if isinstance(raw_rel, list):
            related_symbols = [str(s).strip() for s in raw_rel if str(s).strip()]

    # 902 round — when no ``diagnosis`` dict is in context (file_ops
    # flow case; the diagnosis dict only exists in diagnose_issue's
    # own reports), fall back to step_input.params. The file_ops
    # compile_report_success/failure steps pass the flow's inputs in
    # as params via $ref so these values are reachable here. Without
    # this fallback file_ops reports landed with empty target_file /
    # target_symbol, breaking the "## Prior attempts" target-repeat
    # signal downstream — the diagnose seed could only see
    # "patched main.py" instead of "patched main.py:_load_world_data",
    # collapsing 10+ symbol-level repeats into one file-level repeat
    # and the CRITICAL warning never became authoritative.
    params = step_input.params or {}
    if not target_file:
        target_file = str(params.get("target_file_path", "") or "")
    if not target_symbol:
        target_symbol = str(params.get("target_symbol", "") or "")
    if not change_spec:
        change_spec = str(params.get("change_spec", "") or "")
    if not diagnosis_kind:
        diagnosis_kind = str(params.get("diagnosis_kind", "") or "")
    if not module_statement:
        module_statement = str(params.get("module_statement", "") or "")
    if not module_operation:
        module_operation = str(params.get("module_operation", "") or "")
    if not related_symbols:
        params_rel = params.get("related_symbols", []) or []
        if isinstance(params_rel, list):
            related_symbols = [str(s).strip() for s in params_rel if str(s).strip()]

    # Read headline from context — interact's parse_evaluation step publishes
    # it alongside goal_met/summary from the evaluation JSON. Other flows
    # won't have it; default to empty string and propagate whatever's there.
    headline = held("headline", "") or ""
    if too_large:
        headline = failure.message
    if verdict_lost and terminal_failure:
        headline = "The terminal did not start; nothing was run"
    # acceptance_vetoed (operator, 2026-08-07): behaviour passed, replay check
    # failed. Published by reconcile_acceptance and read above; the sweep
    # reads it off the report to retest instead of diagnosing.
    # Size-gate refusal (FIX_LIST tier_20260924 §11.4): rewrite ended at
    # too_large and nothing was written. Rides the report so the sweep can
    # tell a refused dispatch from a failed edit.
    edit_refused = too_large
    # Rejected conclusion (§20.2): the diagnosis named, again after being
    # told, a target the project does not hold. The refuted target rides the
    # report so the sweep can book the round as an attempt.
    conclusion_rejected = bool(held("conclusion_rejected", False))
    if conclusion_rejected:
        target_file = target_file or str(held("target_file", "") or "")
        target_symbol = target_symbol or str(held("target_symbol", "") or "")
    # A contradiction the diagnosis stood by (§16.6): appended to the
    # summary AFTER any summarizing, verbatim, because the summary is what
    # the fix directive and the next seed carry.
    contradiction = str(held("diagnosis_contradiction", "") or "").strip()
    if contradiction:
        summary = (
            f"{summary}\n\nThe project's own run disagreed with part of this "
            f"conclusion, and the diagnosis stood by it: {contradiction}"
        )

    from agent.persistence.models import DirectiveReport, module_operation_of

    report = DirectiveReport(
        flow=flow_name,
        status=status,
        summary=summary,
        headline=headline,
        files_affected=files_list,
        not_applied=held("not_applied", []),
        checks_failed=checks_failed,
        check_findings=check_findings,
        terminal_output=(str(terminal_output) if terminal_output else gate_error),
        recommended_flow=recommended_flow,
        target_file=target_file,
        target_symbol=target_symbol,
        related_symbols=related_symbols,
        root_cause=root_cause,
        change_spec=change_spec,
        diagnosis_kind=diagnosis_kind,
        module_statement=module_statement,
        module_operation=module_operation_of(module_operation),
        acceptance_vetoed=acceptance_vetoed,
        edit_refused=edit_refused,
        verdict_lost=verdict_lost,
        # A terminal that never started played nothing either.
        no_turns=bool(held("no_turns")) or (verdict_lost and bool(terminal_failure)),
        terminal_failure=terminal_failure if verdict_lost else "",
        conclusion_rejected=conclusion_rejected,
    )

    return _wrap_report(report, flow_name, status)


async def action_note_failed_edit(step_input: StepInput) -> StepOutput:
    """Record, on the report of the diagnosis file_ops ran of its own edit's
    failed checks, the edit itself (DirectiveReport.failed_edit).

    Context: directive_report; optional validation_results.
    Params: target_file_path, target_symbol.
    Publishes: directive_report.
    """
    from agent.persistence.models import FailedAttempt

    failed = [
        f"{row.get('name', '?')}: "
        + (
            check_policy.detail(row)
            or str(row.get("stderr") or row.get("stdout") or "")
        )
        for row in step_input.context.get("validation_results") or []
        if not row.get("passed")
    ]
    attempt = FailedAttempt(
        target_file=str(step_input.params["target_file_path"]),
        target_symbol=str(step_input.params["target_symbol"]),
        flow="file_ops",
        reason="the edit failed its checks: " + "\n".join(failed),
        diagnosis_summary="",
    )
    report = {
        **step_input.context["directive_report"],
        "failed_edit": attempt.model_dump(),
    }
    return StepOutput(
        result={"failed_checks": len(failed)},
        observations=f"The edit of {attempt.target_file} failed its checks",
        context_updates={"directive_report": report},
    )


async def action_note_setup_skipped(step_input: StepInput) -> StepOutput:
    """project_ops found an empty workspace: its setup turns are skipped, and
    the report carries this reason.

    Publishes: setup_skipped."""
    reason = (
        "Setup skipped: the workspace is empty, so there is no program to "
        "declare files for or to configure"
    )
    logger.warning("%s: %s", step_input.meta.flow_name, reason)
    return StepOutput(observations=reason, context_updates={"setup_skipped": reason})


async def action_build_directive_report(step_input: StepInput) -> StepOutput:
    """Produce a DirectiveReport mechanically from returns data.

    Used by mechanical flow_directive flows (project_ops) where inference
    summarization is unnecessary. Builds the report directly from
    structured context data.

    Context optional: files_changed, edit_failure, setup_skipped (why
        project_ops asked for no setup), failure (the step that broke)
    Params: flow_name (str), status (str)
    Publishes: directive_report
    """
    params = step_input.params
    ctx = step_input.context

    flow_name = params.get("flow_name", step_input.meta.flow_name or "unknown")
    status = params.get("status", "success")

    files_changed = ctx.get("files_changed", [])

    # Build mechanical summary
    parts = [f"{flow_name} completed with status: {status}"]
    if files_changed:
        parts.append(f"Files: {', '.join(_coerce_files_list(files_changed))}")
    if status == "failed" and ctx.get("edit_failure"):
        parts.append(f"Nothing was written: {ctx['edit_failure']}")
    broke = ctx.get("failure") if step_input.declares("failure") else None
    if broke:
        parts.append(f"It stopped at {broke.step}: {broke.message}")

    if ctx.get("setup_skipped"):
        parts.append(str(ctx["setup_skipped"]))

    summary = ". ".join(parts)

    files_list = _coerce_files_list(files_changed)

    from agent.persistence.models import DirectiveReport

    report = DirectiveReport(
        flow=flow_name,
        status=status,
        summary=summary,
        files_affected=files_list,
    )

    return _wrap_report(report, flow_name, status)


# ══════════════════════════════════════════════════════════════════════
# Tier 2: Goal Report Attachment (mission_control side)
# ══════════════════════════════════════════════════════════════════════


#: Roles (flows/shared/flow.cue) whose success report can complete a
#: structural goal: the flow wrote the goal's file (an edit, or a batch build).
STRUCTURAL_WRITER_ROLES = ("edit", "build")


def _maybe_complete_goal(goal: Any) -> None:
    """Check if a structural goal should be marked complete based on its reports.

    Structural goals complete when a flow that writes the goal's file (role
    edit or build, STRUCTURAL_WRITER_ROLES) reports success and none of its
    findings blocks (agent/check_policy.py block_reason, with the goal's own
    review record).

    Functional goals are NOT completed here — they are completed by the
    functional sweep in mission_control v9, which invokes interact and
    checks goal_met through the flow's own evaluation step.

    Note: report history is preserved on the goal for retrospectives.
    """
    if not hasattr(goal, "reports") or not goal.reports:
        return

    goal_type = getattr(goal, "type", "")
    if goal_type != "structural":
        return  # Only structural goals auto-complete via report check

    last_report = goal.reports[-1]
    report_flow = getattr(last_report, "flow", "")
    report_status = getattr(last_report, "status", "")

    if flow_role(report_flow) in STRUCTURAL_WRITER_ROLES and report_status == "success":
        if check_policy.block_reason(goal, last_report.check_findings) is None:
            goal.status = "complete"
            # failed_attempts are NOT cleared here anymore: the archive
            # sweep relocates them to .agent/archive/goals/<id>.jsonl —
            # clearing was the codebase's one data-destruction site and
            # retry patterns are prime behavioral-mining material.
            logger.info(
                "Goal completed: %s (%d reports preserved)",
                getattr(goal, "description", "")[:60],
                len(goal.reports),
            )


def _backfill_untracked_file_goals(mission: Any, report: Any) -> int:
    """Close the create loophole: a file the agent wrote with no goal
    association was invisible to every gate (the 2026-07-16 bossgame run
    left a stub-content `inventory.py:equip_item` on disk that nothing
    ever checked). Any file a flow reports as affected that no goal
    covers gets a generic structural goal, so the standard gates force
    the agent to bring its own creation to standard — or remove it.

    Scoped to reports of edit-role flows (file_ops): the code authoring. Other
    flows report artifacts that are outputs, not code — downloaded PDFs
    (acquire_catalog), runtime save files (interact) — and must not
    accrete structural goals.

    Returns the number of goals added.
    """
    from agent.goal_factory import structural_goal

    if flow_role(getattr(report, "flow", "")) != "edit":
        return 0
    files = [str(f).strip() for f in (getattr(report, "files_affected", None) or [])]
    if not files:
        return 0

    # PATHS ARE COMPARED NORMALIZED, NOT AS STRINGS (2026-08-25). Design
    # goals carry the architecture's spelling — a bare `world.json` — while
    # file_ops reports the absolute `/tmp/<run>/world.json`. Raw string
    # equality called them different files, so the qwen3.8 polish run
    # backfilled a second structural goal over a data file that already had
    # one, and told the agent to "remove it if it should not exist" about the
    # file that holds the entire game world. It self-closed there; an agent
    # that took the instruction literally would have deleted the content.
    #
    # realpath, not just normpath: on macOS the working directory is handed
    # in as /tmp/<run> while the same file resolves to /private/tmp/<run>, so
    # normpath alone leaves the two spellings unequal. Symbol-suffixed paths
    # ("inventory.py:equip_item") survive this untouched — they normalize to
    # their own distinct key, which is what keeps them backfillable.
    root = str(getattr(getattr(mission, "config", None), "working_directory", "") or "")

    def _key(raw: Any) -> str:
        text = str(raw).strip()
        if not text:
            return ""
        if not os.path.isabs(text) and root:
            text = os.path.join(root, text)
        return os.path.realpath(os.path.normpath(text))

    covered = {
        _key(f)
        for g in mission.goals
        for f in (g.associated_files or [])
        if str(f).strip()
    }
    existing_sigs = {
        getattr(g, "finding_signature", "")
        for g in mission.goals
        if getattr(g, "finding_signature", "")
    }
    # Prior backfills are keyed the same way, so a goal filed under one
    # spelling is not re-filed under the other on a later report.
    backfilled = {
        _key(sig.split(":", 1)[1])
        for sig in existing_sigs
        if sig.startswith("create-backfill:") and ":" in sig
    }

    added = 0
    for path in files:
        key = _key(path)
        sig = f"create-backfill:{path}"
        if not path or key in covered or key in backfilled or sig in existing_sigs:
            continue
        # Infrastructure (package markers, build/config, tests) is not
        # smuggled application code and is not in the architecture, so a
        # gate goal for it can never be selected by the structural sweep
        # — it just strands the sweep. Same policy the drift detector
        # uses to exclude these from application-file accounting.
        if is_infrastructure_file(path):
            continue
        mission.goals.append(
            structural_goal(
                description=(
                    f"{path} was written without a planned goal (no structural "
                    f"goal covers it). Review it against the mission "
                    f"architecture: bring it to gate standard if it belongs, "
                    f"or remove it if it should not exist."
                ),
                associated_files=[path],
                origin="create_backfill",
                finding_signature=sig,
            )
        )
        covered.add(key)
        backfilled.add(key)
        existing_sigs.add(sig)
        added += 1
        logger.info("Create-loophole backfill: goal added for untracked %s", path)
    return added


def _took(seconds: float) -> str:
    s = round(seconds)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


def _dispatch_line(report: Any, goal: Any) -> str:
    """The line a person watching the mission reads as a dispatch lands."""
    from agent.trace import last_work_cycle

    ran = last_work_cycle()
    line = f"Cycle {ran.cycle}" if ran else "Report from before the pause"
    line += f" landed: {report.flow}"
    if goal is not None:
        head = goal.description.strip().split("\n")[0]
        line += f" on {goal.id} '{head[:60]}{'…' if len(head) > 60 else ''}'"
    files = report.files_affected
    if report.target_file:
        line += f", {report.target_file}"
    elif files:
        line += f", {files[0]}" + (f" (+{len(files) - 1})" if files[1:] else "")
    line += f": {report.status}"
    return line + (f" in {_took(ran.seconds)}" if ran else "")


async def action_attach_directive_report(step_input: StepInput) -> StepOutput:
    """Attach a DirectiveReport to the goal that was being advanced.

    Runs in every controller after a flow_directive returns. Reads the
    directive_report from last_result and appends it to the goal's
    reports list. Checks if all goals are complete.

    THE REPORT FIRST, THEN THE EVENTS. An event waiting (a pause, a message)
    is handled in this same cycle, after the report is on its goal: nothing
    hands the report over a second time.

    Context required: mission
    Context optional: last_result, last_status, last_goal_id, events
    Publishes: mission
    """
    effects = step_input.effects
    mission = step_input.context.get("mission")

    if not mission:
        return StepOutput(
            result={"needs_plan": True, "events_pending": False},
            observations="No mission in context",
            context_updates={"mission": mission},
        )

    # A mission without goals has nothing to book on. A pause or an abort does
    # not wait for them to be made: the events go before the plan.
    events = step_input.context.get("events", [])
    if not mission.goals:
        return StepOutput(
            result={"needs_plan": not events, "events_pending": bool(events)},
            observations=(
                f"{len(events)} events pending"
                if events
                else "Mission has no goals — needs planning"
            ),
            context_updates={"mission": mission},
        )

    last_result = step_input.context.get("last_result", {})
    last_goal_id = step_input.context.get("last_goal_id", "")
    last_status = step_input.context.get("last_status", "")

    # Extract directive_report from last_result
    report_data = None
    if isinstance(last_result, dict):
        report_data = last_result.get("directive_report")

    # Attach report to goal if we have both
    if report_data:
        from agent.persistence.models import DirectiveReport

        try:
            if isinstance(report_data, dict):
                report = DirectiveReport(**report_data)
            else:
                report = report_data
        except Exception as e:
            logger.warning("Could not parse directive_report: %s", e)
            report = None

        if report:
            goal = next((g for g in mission.goals if g.id == last_goal_id), None)
            logger.info(_dispatch_line(report, goal))

        if report and last_goal_id:
            from agent.persistence.models import FailedAttempt

            for goal in mission.goals:
                if goal.id == last_goal_id:
                    goal.reports.append(report)
                    # Cross-goal regression suite: arm the sweep — "a file
                    # changed since the last sweep". regression_dirty is the latch.
                    # A crashed edit cannot say what it wrote: assume it did.
                    crashed_edit = report.crashed and flow_role(report.flow) == "edit"
                    if report.files_affected or crashed_edit or report.failed_edit:
                        mission.regression_dirty = True
                    # A CRASH IS AN ATTEMPT, booked here and nowhere else:
                    # every sweep reads its count from failed_attempts, and
                    # a flow that keeps crashing reaches the stuck-goal
                    # escalation (a structural file's creation: its bound)
                    # instead of being dispatched for ever. So is a play test
                    # that played nothing (no_turns; operator, 2026-12).
                    if report.crashed or report.no_turns:
                        goal.failed_attempts.append(
                            FailedAttempt(
                                target_file=report.target_file,
                                target_symbol=report.target_symbol,
                                flow=report.flow,
                                reason=report.summary,
                                diagnosis_summary="",
                                crashed=report.crashed,
                            )
                        )
                    # Nor does a diagnosis of the edit's own failed checks
                    # show the sweep that an edit was tried.
                    if report.failed_edit:
                        from agent.actions.mission_actions import (
                            _prior_diagnosis_context,
                        )

                        diagnosis, headline = _prior_diagnosis_context(goal)
                        report.failed_edit.diagnosis_summary = diagnosis
                        report.failed_edit.pre_headline = headline
                        goal.failed_attempts.append(report.failed_edit)
                    # A structural goal's failed write is booked here for the
                    # same reason: its sweep reads only the last report. It is
                    # a record with its cause (and what bounds a creation,
                    # mission_actions._bounded_creation); goal_search_gate
                    # does not count a structural goal's attempts.
                    if (
                        goal.type == "structural"
                        and flow_role(report.flow) == "edit"
                        and report.status == "failed"
                        and not report.crashed
                    ):
                        from agent.actions.mission_actions import _edit_attempt

                        goal.failed_attempts.append(_edit_attempt(goal, report))
                    # ── Goal completion check ──
                    # Structural goals: complete when an edit or build reports success
                    # and all validation checks pass.
                    # Functional goals: complete when interact reports goal_met.
                    if goal.status == "incomplete":
                        _maybe_complete_goal(goal)
                    break
            else:
                logger.warning("Goal %s not found — report not attached", last_goal_id)

            _backfill_untracked_file_goals(mission, report)
    elif last_goal_id and not report_data:
        logger.info(
            "No directive_report in last_result for goal %s (status=%s)",
            last_goal_id,
            last_status,
        )

    # Mark environment verified after project_ops runs (success or failure).
    # If setup failed (e.g., pip install error), the startup goal's
    # deterministic test will catch it and route through diagnose_issue,
    # which can recommend another project_ops cycle with better context.
    # Without this, project_ops failure loops forever in the environment phase.
    if report_data and isinstance(report_data, dict):
        if flow_role(report_data.get("flow")) == "environment":
            first_env_flip = hasattr(mission, "environment_verified") and not (
                mission.environment_verified
            )
            if hasattr(mission, "environment_verified"):
                mission.environment_verified = True
                logger.info(
                    "Environment verified via project_ops (%s)",
                    report_data.get("status"),
                )
            # Smoke BASELINE: measure the smoke command once on the (still
            # largely untouched) repo, so the post-write smoke check can stand
            # down on failures that pre-date any edit (unbuilt brownfield
            # checkouts). Only on the FIRST flip; best-effort.
            if (
                first_env_flip
                and effects is not None
                and getattr(mission, "smoke_baseline_ok", "absent") is None
            ):
                smoke_cmd = (
                    getattr(
                        getattr(mission, "architecture", None),
                        "effective_smoke_command",
                        "",
                    )
                    or ""
                ).strip()
                if smoke_cmd:
                    try:
                        res = await effects.run_command(
                            ["/bin/sh", "-c", smoke_cmd], timeout=20
                        )
                        mission.smoke_baseline_ok = (
                            res.return_code == 0 and not res.timed_out
                        )
                    except Exception:
                        mission.smoke_baseline_ok = False
                    logger.info(
                        "Smoke baseline on untouched repo: %s (`%s`)",
                        "OK" if mission.smoke_baseline_ok else "FAILING",
                        smoke_cmd[:80],
                    )
            # Workspace ledger (ops port): one durable provision line per
            # project_ops run, so setup planning and diagnose seeds see what
            # the environment already holds instead of re-deriving/re-doing
            # it. The coarse environment_verified flag says "ran once"; the
            # ledger says WHAT happened, per cycle, success or failure.
            if hasattr(mission, "add_ledger_entry"):
                mission.add_ledger_entry(
                    kind="provision",
                    description=str(
                        report_data.get("summary") or "project environment setup"
                    ),
                    status=(
                        "success"
                        if report_data.get("status") == "success"
                        else "failed"
                    ),
                )

    # Archive sweep — the single choke point for all goal-completion
    # sites: completed goals' reports/attempts RELOCATE to append-only
    # JSONL (never deleted), rolling notes/dispatch overflow beyond
    # their caps. Runs every cycle in every flow set's control loop.
    if effects and hasattr(effects, "archive_overflow"):
        await effects.archive_overflow(mission)

    # Save updated state
    if effects:
        await effects.save_mission(mission)

    # Check goal-level completion (used by check_phase)
    all_goals_complete = all(g.status == "complete" for g in mission.goals)

    return StepOutput(
        result={
            "needs_plan": False,
            "events_pending": bool(events),
            "all_goals_complete": all_goals_complete,
        },
        observations=(
            f"Processed cycle result: goal={last_goal_id if last_goal_id else 'none'}, "
            f"status={last_status}"
            + (", ALL GOALS COMPLETE" if all_goals_complete else "")
            + (f"; {len(events)} events pending" if events else "")
        ),
        context_updates={"mission": mission},
    )


# ══════════════════════════════════════════════════════════════════════
# Goal Selection (replaces select_task_for_dispatch)
# ══════════════════════════════════════════════════════════════════════
