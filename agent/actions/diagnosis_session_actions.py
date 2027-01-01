"""Diagnosis session actions — trace-and-conclude investigation for diagnose_issue v11.

Single action vocabulary, single session, uniform turn shape:

  investigate_turn (menu_compound)
    ├─ trace <file:symbol>  → inject body + call sites → loop back
    └─ conclude             → conclude_diagnosis → structured diagnosis

v11 strips v10's defensive scaffolding (the advisory (α) gate, the
hallucination filter, the conclude-bounce loop) now that parse_llm_json is
robust — trust the model + the trace evidence in the session KV cache, and use
the traced-symbol list as a positive prompt aid rather than a rejection oracle.

Designed to replace the v9 guided flow (pick_file → pick_action →
execute_traces → conclude) which suffered from:
  - pick_file exhausting retries with conversational "I'm ready to
    help" responses, then falling back to the first file alphabetically
  - Duplicate terminal-output rendering (in seed + turn body)
  - Two competing persona blocks per turn (seed + turn body)
  - Stale note leakage via file_context.relevant_notes
See the 7e7 debug walkthrough for a full failure reconstruction.

The v10 seed carries pure facts (Goal, What happened, What crashed,
Transcript, Project, Prior attempts) — no conversational framing, no
behavioral rules. The persona (rendered by the investigate turn) and
per-turn instruction carry the "what to do" framing.

All menus use JSON format parsed by parse_llm_json. No bare text prompts.
Session uses ---ACT AS--- persona framing per PROMPTING_CONVENTIONS.md §7.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from agent import languages, pytest_output
from agent.flow_facts import attempt_edited, flow_role
from agent.models import StepInput, StepOutput
from agent.persistence.manager import output_path
from agent.persistence.models import module_operation_of
from agent.effects.protocol import command_output
from agent.formatters import has_findings
from agent.loader import load_prompt_text

logger = logging.getLogger(__name__)

# MAX_INVESTIGATION_TURNS removed 2026-08-19 (was 8, and DEAD — the flow's
# check_budget enforced 10 while the prompt claimed 8). The investigation is
# now uncapped as judgment; check_budget keeps only an engine-crash guard.

# The marker `_sweep_after_project_ops` records instead of a filename, since an
# environment fix has no edit target. Kept here because the warning below has to
# phrase that case differently.
ENV_ATTEMPT_TARGET = "<environment>"

# A diagnosis's verdict on what fixes the goal (its recommended_flow): a code
# edit (file_ops), an environment fix (project_ops), or a re-test with better
# charter steps (retest, no code change).
FIX_VERDICTS = ("file_ops", "project_ops", "retest")


def repeat_target_warning(key: str, count: int) -> str:
    """The warning shown when the same target has been fixed >=2 times in vain.

    SUBJECT MATTERS. "engine.py has failed 2 times" names the FILE, so it reads
    just as easily as "the edits failed to land on disk" — a mechanical write
    failure the model can do nothing about — as "editing it did not resolve the
    goal". Only the second reading is true, and only the second hints that the
    defect may not be in that file at all. TRAP_BRIEF §7 records a run where the
    model re-derived a correct root cause 26 times and patched the wrong target
    every time; the ambiguous phrasing gave it no reason to relocalise.

    So: name the ACTION as the subject, state the CRITERION it failed against
    (the goal, not the write), rule out the mechanical reading explicitly, and
    offer two equally-weighted next moves rather than a prohibition. "DO NOT"
    framing has its own failure modes — models either over-comply and avoid even
    partial-match targets, or rebel against the prohibition.
    """
    if key == ENV_ATTEMPT_TARGET:
        # "editing <environment>" would be nonsense, and the mechanical reading
        # to rule out is different: these commands ran and exited clean.
        return (
            f"CRITICAL: {count} environment fixes have been applied and the "
            f"goal still fails. Each one reported success, so the issue is not "
            f"that they failed to run — it is that running them did not "
            f"resolve the failure. Either the environment change was the wrong "
            f"one, or the defect is not environmental."
        )
    return (
        f"CRITICAL: editing {key} has failed to resolve the goal {count} "
        f"times. The problem is not that the edits failed to apply — they "
        f"applied. It is that they did not fix the failure. Either sharpen "
        f"the instruction for {key}, or the defect lies elsewhere and this "
        f"file is where it merely surfaces."
    )


def _extract_traceback(terminal_output: str) -> str:
    """Extract a Python traceback from terminal output, if present.

    Detects the `Traceback (most recent call last):` marker and
    returns everything from that line through the exception summary
    line (the first line that doesn't start with whitespace after
    the marker — typically `ExceptionClass: message`).

    Returns empty string when no traceback is found, so callers can
    render a `## What crashed` section conditionally.

    Hangs, generic stderr messages, and non-Python errors will
    produce no match and fall through to the plain ## Transcript
    section. That's the intended behavior — hoisting crashes is
    a signal improvement for crashes specifically.
    """
    if (
        not terminal_output
        or "Traceback (most recent call last):" not in terminal_output
    ):
        return ""

    lines = terminal_output.splitlines()
    start = -1
    for i, line in enumerate(lines):
        if "Traceback (most recent call last):" in line:
            start = i
            break
    if start < 0:
        return ""

    # Walk forward from the traceback start. The exception summary
    # is the first line AFTER the start line that begins with a
    # non-whitespace character (traceback frames are indented).
    end = len(lines)
    for i in range(start + 1, len(lines)):
        if lines[i] and not lines[i][0].isspace():
            end = i + 1  # include the summary line itself
            break

    return "\n".join(lines[start:end]).strip()


# ── Persona and system prompt ────────────────────────────────────────

SYSTEM_PROMPT = load_prompt_text("personas/diagnosis")


CONCLUDE_PROMPT = load_prompt_text("diagnose/conclude")


# Systemic-scan prompt (v12). Runs once AFTER conclude, in the same session, so
# the model reasons over the trace evidence + its own conclusion already in the
# KV cache. It emulates the dev reflex "if this is broken, is it broken the same
# way elsewhere?" — horizontal/pattern widening, distinct from the vertical
# (causal) widening conclude already does via related_symbols. Confirmed
# siblings ride the existing multi-symbol patch so the whole class lands at once.
SCAN_PROMPT = load_prompt_text("diagnose/systemic_scan")


async def _failing_test_block(effects, error_output: str) -> str:
    """Extract the body of every failing test named in a pytest transcript,
    so the diagnose seed shows how the code under test is actually called.
    Best-effort: returns '' on any miss (no effects, no node ids, unreadable
    file, symbol not found)."""
    if effects is None or not error_output:
        return ""
    seen: list[tuple[str, str]] = []
    for failed in pytest_output.failed_nodes(error_output):
        path, _, node = failed.partition("::")
        if node and path.endswith(".py") and (path, node) not in seen:
            seen.append((path, node))
    if not seen:
        return ""

    from agent.repomap import extract_file_symbols

    blocks: list[str] = []
    file_cache: dict[str, str] = {}
    for path, node in seen:
        # node may be "TestClass::test_x" or "test_x" or "test_x[param]".
        fn = node.split("::")[-1].split("[")[0]
        try:
            if path not in file_cache:
                fc = await effects.read_file(path)
                file_cache[path] = (
                    getattr(fc, "content", "") or ""
                    if getattr(fc, "exists", False)
                    else ""
                )
            content = file_cache[path]
            if not content:
                continue
            defs, _refs = extract_file_symbols(path, content)
            match = next((d for d in defs if d.name == fn), None)
            if match is None:
                continue
            lines = content.splitlines()
            start = max(0, match.line - 1)
            end = match.end_line if match.end_line else match.line
            body = "\n".join(lines[start:end])
            blocks.append(f"# {path}::{node}\n{body}")
        except Exception:  # noqa: BLE001 — seed enrichment is best-effort
            continue
    if not blocks:
        return ""
    return "```python\n" + "\n\n".join(blocks) + "\n```"


# ══════════════════════════════════════════════════════════════════════
# Phase 0: Start session
# ══════════════════════════════════════════════════════════════════════


async def action_start_diagnosis_session(step_input: StepInput) -> StepOutput:
    """Open a memoryful session and inject seed context with guided framing."""
    effects = step_input.effects
    if not effects:
        return StepOutput.failed(
            "contract",
            "No effects interface — cannot start session",
            result={"session_started": False},
        )

    try:
        session_id = await effects.start_inference_session({"ttl_seconds": 600})
    except Exception as e:
        logger.error("Failed to start diagnosis session: %s", e)
        return StepOutput.failed(
            "action",
            f"Failed to start diagnosis session: {e}",
            result={"session_started": False},
        )

    # ── Build seed context ──────────────────────────────────────
    #
    # Shape is deliberately narrow: facts only, no conversational
    # framing, no behavioral rules. The persona + per-turn instruction
    # (rendered by the investigate step, not here) carry the "what to
    # do" framing. This seed carries the "what happened."
    #
    # Sections (each conditional on having content):
    #   ## Goal              — from input.goal_description
    #   ## What happened     — from input.what_happened (evaluate's summary)
    #   ## What crashed      — extracted traceback, if any, from terminal
    #   ## Transcript        — from input.error_output (raw terminal)
    #   ## Project           — file list + exports from file_context
    #   ## Prior attempts    — compact before/after from failed_attempts_context
    #
    # Deliberately NOT included:
    #   - file_context.relevant_notes (cross-goal leak in 7e7 — biased
    #     diagnoses toward symbols from unrelated prior failures)
    #   - "You will now be guided..." conversational closer
    #   - "CRITICAL RULE: Do NOT speculate" meta-instruction (the
    #     persona says this more effectively by framing the task
    #     positively)
    parts: list[str] = [SYSTEM_PROMPT, ""]

    # Defensive coercion: context values flow in from many upstream
    # actions across many flows, and a single non-str leak (list of
    # lines, dict, number from a misrouted publish) here would kill
    # the whole diagnosis flow with a cryptic "sequence item N:
    # expected str instance, list found" from "\n".join(). Normalize
    # to string for every field we interpolate as a block of text.
    def _as_text(val: object) -> str:
        if val is None:
            return ""
        if isinstance(val, str):
            return val
        if isinstance(val, (list, tuple)):
            return "\n".join(_as_text(x) for x in val)
        return str(val)

    ctx = step_input.context

    # ── ## Goal ─────────────────────────────────────────────────
    goal_description = _as_text(ctx.get("goal_description", ""))
    if goal_description:
        parts.append("## Goal")
        parts.append(goal_description)
        parts.append("")

    # ── ## What happened ────────────────────────────────────────
    # Prefer the structured `what_happened` field (the interact
    # evaluate step's prose summary). Falls back to flow_directive
    # for legacy dispatch paths that predate the plumbing.
    what_happened = _as_text(ctx.get("what_happened", ""))
    if not what_happened:
        fd = _as_text(ctx.get("flow_directive", ""))
        # Strip "Functional test failed for: ..." prefix if present;
        # it duplicates the goal which is already in ## Goal above.
        if fd.startswith("Functional test failed for:"):
            # Keep whatever's after the double newline (the "Test summary:" body)
            tail = fd.split("\n\n", 1)
            what_happened = tail[1].strip() if len(tail) > 1 else fd
            if what_happened.startswith("Test summary:"):
                what_happened = what_happened[len("Test summary:") :].strip()
        else:
            what_happened = fd
    if what_happened:
        parts.append("## What happened")
        parts.append(what_happened)
        parts.append("")

    # ── ## What crashed ─────────────────────────────────────────
    # Extract Python traceback from terminal output if present.
    # Tracebacks are high-signal — hoisting them into their own
    # section saves the model from scanning the transcript for
    # the critical error line, and makes crashes structurally
    # distinct from hangs (which have no traceback to extract).
    error_output = _as_text(ctx.get("error_output", ""))
    traceback_block = _extract_traceback(error_output)
    if traceback_block:
        parts.append("## What crashed")
        parts.append("```")
        parts.append(traceback_block)
        parts.append("```")
        parts.append("")

    # ── ## Transcript ───────────────────────────────────────────
    # Whole when it fits the session beside the rest of the seed; else
    # saved in full and shown as a line index the model traces into
    # (`<saved>:<first>-<last>`). Sized once the other sections are built,
    # since they are the `used` side of the rule — see the slot fill below.
    if error_output:
        parts.append("## Transcript")
        parts.append("```")
        parts.append("\x00transcript\x00")
        parts.append("```")
        parts.append("")

    # ── ## Failing test (how the code is CALLED) ────────────────
    # Repair-goal ground truth: the repo's failing test shows the exact
    # interface — argument count, keyword names, return shape, the guard it
    # expects. The retest's signal wrong-fix (fsspec's `open_async(self, path,
    # mode, **kwargs)` — "takes 2 to 3 positional but 4 were given") happened
    # BOTH arms because neither ever read the failing test. Seed its body so
    # diagnose matches the call site exactly. Best-effort; parses FAILED node
    # ids out of the transcript.
    test_block = await _failing_test_block(effects, error_output)
    if test_block:
        parts.append(
            "## Failing test (how the code is CALLED — match this interface exactly)"
        )
        parts.append(test_block)
        parts.append("")

    # ── ## Project ──────────────────────────────────────────────
    # Architecture module listing for file selection context.
    # Previously labeled "## Project files" — renamed to "## Project"
    # for brevity and to match the redesign's section-name conventions.
    file_context = ctx.get("file_context")
    if isinstance(file_context, dict):
        arch_lines = []
        import_deps = file_context.get("import_deps", [])
        for dep in import_deps:
            if isinstance(dep, dict):
                f = dep.get("file", "")
                r = dep.get("responsibility", "")
                defines = dep.get("defines", [])
                if f:
                    defines_str = ", ".join(defines) if defines else ""
                    arch_lines.append(
                        f"  {f}: {r}"
                        + (f" [exports: {defines_str}]" if defines_str else "")
                    )
        if arch_lines:
            parts.append("## Project")
            parts.extend(arch_lines)
            parts.append("")

    # ── ## Data files ───────────────────────────────────────────
    # Names-only pointer (backstop). The data-aware trace surfaces scoped data
    # CONTENT when a traced symbol reads it; this just ensures the model knows
    # data files exist and are valid trace targets even when not connected to
    # any traced symbol — a bug may live in the data, not the code.
    from agent import languages

    data_file_names: list[str] = []
    if isinstance(file_context, dict):
        for ds in file_context.get("data_shapes", []) or []:
            if isinstance(ds, dict) and ds.get("file"):
                data_file_names.append(ds["file"])
    if not data_file_names:
        try:
            listing = await effects.list_directory(".", recursive=True)
            for entry in getattr(listing, "entries", []) or []:
                p = getattr(entry, "path", "")
                if languages.is_data_path(p) and not getattr(entry, "is_dir", False):
                    data_file_names.append(p)
        except Exception:  # noqa: BLE001 - enumeration is best-effort
            pass
    if data_file_names:
        parts.append("## Data files")
        parts.append(
            "Loaded at runtime — valid trace targets (a bug may live in the "
            "data, not the code): "
            + ", ".join(sorted(set(data_file_names)))
            + ". Trace a data file whole by its name, or ONE entry by an RFC "
            f"6901 pointer, e.g. `{sorted(set(data_file_names))[0]}:/<key>/0` "
            "(JSON, YAML or TOML; a large file comes back as an index of its "
            "entries to pick from)."
        )
        parts.append("")

    # ── ## State contracts ──────────────────────────────────────
    # The architecture's canonical representations for shared/persisted
    # state. A symptom that LOOKS like a bug in the crashing consumer is
    # often the OTHER side deviating from the canonical form — diagnose
    # against the contract, not against whichever consumer crashed.
    if isinstance(file_context, dict):
        state_lines = []
        for ss in file_context.get("state_shapes", []) or []:
            if isinstance(ss, dict) and ss.get("name"):
                state_lines.append(
                    f"  {ss['name']} (owner {ss.get('owner', '')}; consumers "
                    f"{ss.get('consumed_by', '')}): {ss.get('structure', '')}"
                )
        if state_lines:
            parts.append("## State contracts")
            parts.append(
                "Canonical representations every module must conform to. "
                "When two symbols disagree about a shape, the one deviating "
                "from this contract is the defect:"
            )
            parts.extend(state_lines)
            parts.append("")

    # ── ## Prior attempts ───────────────────────────────────────
    # Before/After headline pairing. See design notes:
    #   "Before" = the headline at the time the last patch was taken
    #              (stored on the FailedAttempt as pre_headline)
    #   "After"  = the current interact's headline (this cycle's
    #              error_headline input — state after the last patch)
    # Makes regressions structurally visible: the model sees
    # "forward movement worked, backward hung" → "forward movement
    # now fails" and can reason about the patch as the cause.
    #
    # 2d7 round: previously only surfaced the LAST failed_attempt.
    # When a goal accumulated 6 failed attempts that shifted targets
    # (parse_command → process_command → _handle_take → parse_command
    # again), diagnose had no visibility into the target-shifting
    # pattern and kept re-picking previously-failed targets. Now we
    # enumerate up to the most recent 6, showing target + pre_headline
    # so diagnose can see "last 3 attempts all targeted process_command
    # and the headline never moved — stop targeting process_command."
    failed_attempts = ctx.get("failed_attempts_context")

    # Each prior attempt as the seed presents it: its target and whether it
    # EDITED anything. A diagnose attempt is a rejected conclusion (§20.2),
    # booked so the round counts: nothing was edited, and saying "patched"
    # would send the next round looking for a change that was never made.
    # The section below is written from this, and the step's result carries it
    # (``target`` is "" for an attempt that named nothing).
    def _attempt_target(att: dict) -> str:
        file = att.get("target_file", "") or ""
        symbol = att.get("target_symbol", "") or ""
        if symbol:
            return f"{file or '?'}:{symbol}"
        return file

    prior_attempts: list[dict[str, Any]] = [
        {
            "target": _attempt_target(att),
            "edited": attempt_edited(att.get("flow")) and not att.get("crashed"),
        }
        for att in (failed_attempts if isinstance(failed_attempts, list) else [])
        if isinstance(att, dict)
    ]
    if prior_attempts:
        n = len(failed_attempts)
        attempt_word = "attempt" if n == 1 else "attempts"
        have_word = "has" if n == 1 else "have"
        parts.append("## Prior attempts")
        parts.append(
            f"{n} previous fix {attempt_word} on this goal {have_word} failed."
        )
        parts.append("")

        # Every attempt (2026-09-26): the last-6 cap hid the earliest
        # targets of a long goal — exactly the repeat pattern this section
        # exists to show. Most recent last, so it reads chronologically.
        recent = [att for att in failed_attempts if isinstance(att, dict)]
        had_conclusions = False
        for idx, (att, prior) in enumerate(zip(recent, prior_attempts)):
            display_n = idx + 1
            pre = att.get("pre_headline", "") or ""
            if att.get("crashed"):
                # Not "patched": what it left behind, if anything, is unknown.
                parts.append(f"Attempt {display_n}: {att.get('reason', '')}")
                continue
            if flow_role(att.get("flow")) == "play_test":
                # A session of no turns: nothing was played or edited.
                parts.append(f"Attempt {display_n}: no edit — {att.get('reason', '')}")
                continue
            if not prior["edited"]:
                parts.append(
                    f"Attempt {display_n}: no edit — the diagnosis concluded "
                    f"on {prior['target'] or '?'}, which the project does not hold"
                )
                continue
            parts.append(f"Attempt {display_n}: patched {prior['target'] or '?'}")
            if pre:
                parts.append(f"  State before patch: {pre}")
            # What that round DECIDED (FIX_LIST tier_20260924 §5.2). The seed
            # used to show only where each attempt patched; a second diagnosis
            # reversed the first one's design decision without ever seeing it.
            concluded = _as_text(att.get("diagnosis_summary", "")).strip()
            if concluded:
                parts.append(f"  That round's diagnosis concluded: {concluded}")
                had_conclusions = True

        if had_conclusions:
            parts.append(
                "Those conclusions are earlier rounds' reasoning, not "
                "observations. A change now either keeps what they decided or "
                "says why it overturns it."
            )

        # Final "After" — the current cycle's headline, i.e. state
        # AFTER the most recent patch. This is the evidence this
        # diagnose run is investigating.
        after = _as_text(ctx.get("error_headline", ""))
        if after:
            parts.append(f"Current state: {after}")

        # ── Evidence ledger (cross-round) ──────────────────────────
        # The union of symbols traced by EVERY prior diagnosis round on
        # this goal (goal.diagnosis_traced, carried on each attempt dict
        # as `prior_traced`). Measured before this existed (10h muse arm,
        # 2026-08-16): 71% of all investigate turns were repeat rounds,
        # and 69% of the worst charter's repeat traces re-traced symbols
        # an earlier round had already pulled — each fresh session
        # rebuilt the same mental map blind. Guidance is deliberately
        # directional, not a ban: the fix CHANGED some of these files,
        # and re-tracing what changed is exactly right.
        _ledger = []
        for att in reversed(recent):
            if isinstance(att, dict) and att.get("prior_traced"):
                _ledger = [str(s) for s in att["prior_traced"] if s]
                break
        if _ledger:
            parts.append("")
            parts.append("Symbols already traced in earlier rounds:")
            parts.append("  " + ", ".join(_ledger))
            parts.append(
                "Start from this ledger rather than rebuilding it: re-trace a "
                "listed symbol only if a prior fix touched its file or the "
                "current evidence implicates it specifically. Spend your "
                "traces on what earlier rounds have NOT seen."
            )
        # Names earlier rounds traced or targeted that the project does not
        # define (FIX_LIST tier_20260924 §20.1). They used to sit in the
        # ledger above as "already traced"; a round then reasoned "the
        # ledger says traced, so it exists" and targeted one of them.
        _unresolved = []
        for att in reversed(recent):
            if isinstance(att, dict) and att.get("prior_unresolved"):
                _unresolved = [str(s) for s in att["prior_unresolved"] if s]
                break
        if _unresolved:
            parts.append("")
            parts.append(
                "Names earlier rounds traced or targeted that are NOT in this project:"
            )
            parts.append("  " + ", ".join(_unresolved))
            parts.append(
                "They do not exist — do not target, trace or reason from them. "
                "Trace a file's index to see what it does define."
            )

        # Target-repeat guard. 902 round: the prior "Note: X has been patched
        # multiple times… Consider a different target" framing was soft advice
        # that the model routinely read past. See `repeat_target_warning` for
        # the current phrasing and why it is worded the way it is.
        target_counts: dict[str, int] = {}
        for prior in prior_attempts:
            key = prior["target"]
            if prior["edited"] and key:  # a rejected conclusion edited nothing
                target_counts[key] = target_counts.get(key, 0) + 1
        # Sort by count descending so the worst offender leads the
        # warning. Ties are broken alphabetically for determinism.
        repeat_pairs = sorted(
            ((k, c) for k, c in target_counts.items() if c >= 2),
            key=lambda kc: (-kc[1], kc[0]),
        )
        if repeat_pairs:
            parts.append("")
            for key, count in repeat_pairs:
                parts.append(repeat_target_warning(key, count))
        parts.append("")

    # ── ## Already done / ## External findings (ops ports) ─────
    # Load the mission once (stat-cached) and surface two durable-memory
    # blocks the dispatch plumbing doesn't thread:
    #   workspace_ledger — what prior cycles installed/provisioned, so an
    #     environment-flavored diagnosis doesn't recommend re-doing it;
    #   goal.search_findings — an earlier escalation's summary (stored by
    #     store_goal_search_findings / store_env_escalation_findings),
    #     labelled by goal.search_findings_source.
    try:
        mission = await effects.load_mission()
    except Exception:
        mission = None
    if mission is not None:
        from agent.formatters import format_workspace_ledger

        ledger_block = format_workspace_ledger(
            {"source": getattr(mission, "workspace_ledger", None) or []}, {}
        )
        if ledger_block:
            parts.append(ledger_block)
            parts.append("")
        goal_id = str(step_input.inputs.get("goal_id", "") or "")
        goal = next((g for g in mission.goals if g.id == goal_id), None)
        # This goal's regression test (§5.2): the place an earlier diagnosis
        # recorded what the behaviour must be. The framework runs it itself,
        # by its declared command, before every verdict.
        test_block = await _goal_test_block(effects, goal)
        if test_block:
            parts.append(test_block)
            parts.append("")
        findings = (getattr(goal, "search_findings", "") or "").strip()
        if has_findings(findings):
            # The heading names WHO concluded this. "(web search)" was the
            # label for every value long after the field stopped holding web
            # hits, so an escalation built on a false brief ("each session
            # PASSED") reached the next diagnosis as fresh outside evidence.
            source = (getattr(goal, "search_findings_source", "") or "").strip()
            if source:
                parts.append(f"## Earlier escalation ({source})")
                parts.append(
                    "What an earlier escalation on this goal concluded. It is "
                    "that agent's conclusion, not an observation — weigh it "
                    "against the local evidence:"
                )
            else:
                parts.append("## Earlier findings")
                parts.append(
                    "Findings stored on this goal earlier (source not "
                    "recorded) — weigh them against the local evidence:"
                )
            parts.append(findings)
            parts.append("")

    # Final safety net: force every `parts` entry to str before join.
    # Upstream context plumbing has surprised us with list shapes more
    # than once — the earlier _as_text() coercion handles the known
    # fields but can't cover every append site. Cheap, robust.
    seed_prompt = "\n".join(_as_text(p) if not isinstance(p, str) else p for p in parts)

    # Fill the transcript slot: whole if it fits beside the rest of the seed
    # (a fresh session holds nothing else yet), otherwise saved in full and
    # indexed — the model traces a range of the saved file.
    if error_output:
        from agent.context_fit import measure, output_view

        (rest_tok,), _how = await measure(
            effects, [seed_prompt.replace("\x00transcript\x00", "")]
        )
        transcript = await output_view(
            effects,
            error_output,
            used=rest_tok,
            save_path=output_path(f"diagnose-{session_id}-transcript.txt"),
            label="the transcript",
            how="trace",
        )
        seed_prompt = seed_prompt.replace("\x00transcript\x00", transcript)

    # NOTE: we deliberately do NOT send the seed to the model here.
    # The old pattern was: send seed + "Acknowledge with 'ready'",
    # then send menu. That first ack call required ``max_tokens=20``
    # which was catastrophic for reasoning-model families. We queue
    # the seed as a session injection; pick_suspect_file (the next
    # step) consumes it via session_injections.consume() so one
    # real inference combines seed + menu. See
    # agent/session_injections.py for the pattern.
    from agent.session_injections import queue as queue_injection

    logger.info(
        "Diagnosis session started: %s (seed: %d chars, deferred injection)",
        session_id,
        len(seed_prompt),
    )

    context_updates = {
        "diagnosis_session_id": session_id,
        "inference_session_id": session_id,
        "investigation_turn": 0,
        # Track which symbols the model has traced this session. Used by:
        #   - the identical-symbol gate in execute_symbol_trace
        #     (refuses re-trace requests of already-traced symbols
        #     without burning budget, prevents the spin pattern that
        #     dominated 902/88c/6c2/f3d/e39 runs at 46-79% rate)
        #   - the conclude prompt (v11): surfaced to the model so it names
        #     a concrete target + co-dependent symbols from what it inspected
        # Stored as a list (not a set) because context serializes;
        # de-duplication happens at insertion. Entries are
        # canonicalized to ``file:symbol_part`` (no leading/trailing
        # whitespace, exact symbol the action successfully traced).
        "traced_symbols": [],
        # Names asked for that the project does not define (§20.1) — kept
        # out of traced_symbols so a guess never becomes a fact.
        "unresolved_symbols": [],
    }
    queue_injection(context_updates, step_input.context, seed_prompt)

    return StepOutput(
        result={"session_started": True, "prior_attempts": prior_attempts},
        observations=f"Diagnosis session started: {session_id}",
        context_updates=context_updates,
    )


# ══════════════════════════════════════════════════════════════════════
# v10: single-symbol trace with correction injection
# ══════════════════════════════════════════════════════════════════════

# No separate cap on FAILED trace targets (2026-09-26). Each correction bumps
# `trace_corrections`, and check_budget's ONE engine-crash guard counts every
# lap — traces and corrections alike — under the 200-step sub-flow ceiling.
# The old 8-correction cap (from before diagnose was uncapped on 08-19)
# forced a conclusion the model had not reached; a looping model is the
# degeneration monitor's to catch.


async def _trace_data_view(
    effects: Any, path: str, content: str, pointer: str, used: int
) -> tuple[str, bool]:
    """(view, found) for a data-file trace target: the file (``pointer`` "")
    or one entry (an RFC 6901 pointer, JSON/YAML/TOML) WHOLE when it fits the
    session, else an index of its children by pointer to trace next. A pointer
    that does not resolve returns the nearest existing level as a map
    (found=False) so the correction is also a way forward.

    Replaces the silent whole-file dump the seed's "valid trace targets"
    promise used to lead to — the diagnosis could not read one entry."""
    from agent import context_fit as cf

    if pointer in ("", "/"):
        text, found = content, True
    else:
        text, found = cf.read_data(path, content, pointer)
    if not found:
        return text, False
    label = f"{path}:{pointer}" if pointer not in ("", "/") else path
    f = await cf.fit(effects, text, used=used)
    if f.whole:
        return f"=== {label} (data) ===\n{text}", True
    return (
        f"=== {label} (data — too large to show whole here: {f.describe()}) ===\n"
        f"{cf.data_index(path, content, '' if pointer == '/' else pointer)}\n"
        f"Trace one entry to read it whole: `{path}:/pointer`."
    ), True


async def action_execute_symbol_trace(step_input: StepInput) -> StepOutput:
    """Trace one symbol named as ``file:symbol`` from the investigate
    compound menu, inject the trace evidence, route back for another
    turn. Correction injection on any malformed or unknown reference.

    Replaces the v9 ``action_execute_symbol_traces`` (plural). The v10
    flow condenses pick_file + pick_action into a single compound menu
    where the model provides the symbol reference in one string, and
    this action does the full load+extract+trace chain rather than
    relying on ``suspect_file`` + ``symbol_table`` published by earlier
    steps in the session.

    Input:
      context.investigation_choice_arg: "file.py:symbol" (e.g.
          "engine.py:GameEngine._handle_move"). When the model picks
          ``trace`` at the investigate menu, the compound-option arg
          lands here per the ``publish_selection: investigation_choice``
          + ``arg: symbol_ref`` convention.

      context.working_directory: project root; used for file read.
      context.investigation_turn: current turn counter.
      context.file_context: optional, cross-file reference hints.

    Publishes:
      context.session_injections: appended with either trace evidence
        (on success) or a correction message (on failure).
      context.investigation_turn: incremented only on successful trace.
        Malformed or unknown references don't count against budget —
        we want the model to recover without pressure.

    Result flags (for rule resolver):
      trace_ok: True on successful trace, False otherwise.

    Failure modes and correction injections:
      1. Missing or empty arg:
         "No symbol reference provided. Use `file.py:symbol` —
         for example, `engine.py:GameEngine._handle_move`."
      2. Malformed arg (no colon):
         "Symbol reference `<ref>` is missing the `file:symbol`
         separator. Try `engine.py:GameEngine._handle_move`."
      3. File not found:
         "File `<file>` not found. Files in this project: <list>.
         Pick one and try again."
      4. A symbol whose entry has no body to show (a name the file does
         not define gets the file itself, from trace_function):
         "symbol `<symbol>` in `<file>` has no body to trace. Symbols
         defined in that file: <list>. Pick another, or trace a line range."
    """
    effects = step_input.effects
    ctx = step_input.context
    turn = int(ctx.get("investigation_turn", 0))
    # Total FAILED traces so far. investigation_turn only counts SUCCESSFUL
    # traces; check_budget's crash guard adds these so a model that keeps
    # naming invalid targets parks with a report instead of reaching the
    # flow's max-step ceiling.
    corrections = int(ctx.get("trace_corrections", 0))

    # Pull the compound-option arg. The runtime publishes every
    # menu_compound option's arg at `{publish_selection}_arg` — see
    # _extract_menu_arg in agent/runtime.py. The investigate step
    # declares publish_selection: "investigation_choice", so the
    # symbol_ref arg lands at "investigation_choice_arg".
    symbol_ref = (ctx.get("investigation_choice_arg") or "").strip()

    from agent.session_injections import queue as queue_injection

    def _correction(msg: str, trace_ok: bool = False) -> StepOutput:
        """Queue a correction injection, return without incrementing turn.

        A correction does not spend the investigation, but it is a lap:
        ``trace_corrections`` feeds check_budget's engine-crash guard, which
        counts traces and corrections together."""
        pending: dict[str, Any] = {}
        queue_injection(pending, ctx, f"Trace failed — {msg}")
        result: dict[str, Any] = {"trace_ok": trace_ok}
        if not trace_ok:
            new_corr = corrections + 1
            pending["trace_corrections"] = new_corr
            note = f" #{new_corr}"
        else:
            note = ""
        return StepOutput(
            result=result,
            observations=f"Turn {turn}: trace correction{note} — {msg[:90]}",
            context_updates=pending,
        )

    if not effects:
        return StepOutput(
            result={"trace_ok": False},
            observations="No effects interface — cannot trace",
        )

    # What the diagnosis session already holds — the "used" side of the
    # whole-if-it-fits rule for everything this trace injects.
    from agent.context_fit import session_used

    trace_used = await session_used(effects, str(ctx.get("diagnosis_session_id", "")))

    # ── 1. Validate the reference format ────────────────────────
    if not symbol_ref:
        return _correction(
            "no symbol reference provided. Use `file.py:symbol` — "
            "for example, `engine.py:GameEngine._handle_move`."
        )
    if ":" not in symbol_ref:
        # A bare DATA-file target (no symbol) — the seed advertises data
        # files as valid trace targets ("a bug may live in the data"), so
        # honor a bare data path by returning its full content, mirroring
        # the no-parseable-symbols fallback below. Only for real data files;
        # a bare code path still gets the file:symbol correction.
        from agent import languages

        if languages.is_data_path(symbol_ref):
            try:
                fc = await effects.read_file(symbol_ref)
            except Exception:  # noqa: BLE001 - fall through to the correction
                fc = None
            content = getattr(fc, "content", "") if getattr(fc, "exists", False) else ""
            if content:
                view, _found = await _trace_data_view(
                    effects, symbol_ref, content, "", trace_used
                )
                pending: dict[str, Any] = {}
                queue_injection(pending, ctx, view)
                return StepOutput(
                    result={"trace_ok": True},
                    observations=f"Turn {turn + 1}: traced {symbol_ref} as a data target",
                    context_updates={**pending, "investigation_turn": turn + 1},
                )
        return _correction(
            f"symbol reference `{symbol_ref}` is missing the "
            f"`file:symbol` separator. Try "
            f"`engine.py:GameEngine._handle_move`."
        )

    file_part, _, symbol_part = symbol_ref.partition(":")
    file_part = file_part.strip()
    symbol_part = symbol_part.strip()

    # A DATA file's "symbol" is a pointer to one entry (`world.json:/rooms/3`;
    # `world.json:` or a missing leading slash are accepted).
    from agent import languages as _languages

    if file_part and _languages.is_data_path(file_part):
        pointer = (
            symbol_part
            if symbol_part.startswith("/") or not symbol_part
            else ("/" + symbol_part)
        )
        canonical = f"{file_part}:{pointer}" if pointer else file_part
        if canonical in (ctx.get("traced_symbols") or []):
            return _correction(
                f"`{canonical}` was already traced in this session — see the "
                f"earlier observation above. Trace a different entry or pick "
                f"`conclude` if you have enough evidence."
            )
        try:
            fc = await effects.read_file(file_part)
        except Exception:  # noqa: BLE001
            fc = None
        content = getattr(fc, "content", "") if getattr(fc, "exists", False) else ""
        if not content:
            return _correction(f"data file `{file_part}` not found.")
        view, found = await _trace_data_view(
            effects, file_part, content, pointer, trace_used
        )
        if not found:
            return _correction(view)
        pending = {}
        queue_injection(pending, ctx, view)
        return StepOutput(
            result={"trace_ok": True},
            observations=f"Turn {turn + 1}: traced {canonical} as a data target",
            context_updates={
                **pending,
                "investigation_turn": turn + 1,
                "traced_symbols": list(ctx.get("traced_symbols") or []) + [canonical],
            },
        )

    if not file_part or not symbol_part:
        return _correction(
            f"symbol reference `{symbol_ref}` has an empty "
            f"file or symbol side. Both are required."
        )

    # ── (Identical-symbol gate, e39 round) ──────────────────────
    #
    # Cross-run analysis showed 46-79% of trace requests in the
    # failing-goal sessions were re-requests of already-traced
    # symbols. The dominant cause was delivery-framing — the model
    # couldn't recognize prior trace results as tool returns. The
    # framing fix in trace_actions.py addresses that root cause,
    # but this gate is the belt-and-suspenders: even with clean
    # framing, refuse to re-execute a trace whose output is
    # already in the session's KV cache. The correction injection
    # tells the model the symbol was already traced and points at
    # the earlier evidence in this session, plus prompts for a
    # different action. Doesn't burn budget — same as other
    # corrections, the goal is helpful nudge, not penalty.
    canonical_ref = f"{file_part}:{symbol_part}"
    traced_symbols = ctx.get("traced_symbols") or []
    if canonical_ref in traced_symbols:
        return _correction(
            f"`{canonical_ref}` was already traced in this "
            f"session — see the earlier observation above for "
            f"its body and references. Trace a different "
            f"symbol or pick `conclude` if you have enough "
            f"evidence."
        )
    # A name the file does not define (§20.1) — found by an earlier trace,
    # or by a refuted conclusion: asking again returns nothing new.
    if canonical_ref in (ctx.get("unresolved_symbols") or []):
        return _correction(
            f"`{canonical_ref}` is not defined in `{file_part}` — you were "
            f"already shown what that file holds. Trace a symbol it does "
            f"define, a line range, or pick `conclude`."
        )

    # ── 2. Read the file ────────────────────────────────────────
    from agent.actions.ast_actions import action_extract_symbol_bodies
    from agent.actions.registry import action_read_files
    from agent.actions.trace_actions import trace_function
    from agent.models import FlowMeta

    read_input = StepInput(
        params={"target": file_part},
        meta=FlowMeta(flow_name="diagnose_issue", step_id="execute_trace"),
        effects=effects,
    )
    read_output = await action_read_files(read_input)
    target_file = read_output.context_updates.get("target_file", {})

    if not target_file or not target_file.get("content"):
        # Build a helpful file list from the project file_context.
        file_context = ctx.get("file_context")
        known_files: list[str] = []
        if isinstance(file_context, dict):
            for dep in file_context.get("import_deps", []) or []:
                if isinstance(dep, dict):
                    f = dep.get("file", "")
                    if f:
                        known_files.append(f)
        files_hint = (
            f"Files in this project: {', '.join(known_files)}."
            if known_files
            else "Check the Project section above for valid file paths."
        )
        return _correction(f"file `{file_part}` not found. {files_hint}")

    # ── 2b. A line range reads one part of ANY file ─────────────
    # `path:<first>-<last>` — the way back into text the seed could not
    # show whole (a transcript saved under .agent/outputs/) or a file shown
    # as an index. Sized like every other read: whole when it fits.
    if re.fullmatch(r"\d+\s*-\s*\d+", symbol_part):
        from agent import context_fit as _cf

        text, found = _cf.read_part(
            file_part, target_file.get("content", ""), symbol_part
        )
        if not found:
            return _correction(text)
        _f = await _cf.fit(effects, text, used=trace_used)
        if _f.whole:
            view = f"=== {canonical_ref} ===\n{text}"
        else:
            a, b = (int(x) for x in re.findall(r"\d+", symbol_part))
            mid = (a + b) // 2
            view = (
                f"=== {canonical_ref} — too large to show whole here: "
                f"{_f.describe()}. Trace a narrower range, e.g. "
                f"`{file_part}:{a}-{mid}` then `{file_part}:{mid + 1}-{b}`. ==="
            )
        pending = {}
        queue_injection(pending, ctx, view)
        return StepOutput(
            result={"trace_ok": True},
            observations=f"Turn {turn + 1}: traced {canonical_ref} (lines)",
            context_updates={
                **pending,
                "investigation_turn": turn + 1,
                "traced_symbols": [*traced_symbols, canonical_ref],
            },
        )

    # ── 3. Extract symbols from the file ────────────────────────
    extract_input = StepInput(
        context={"target_file": target_file},
        meta=FlowMeta(flow_name="diagnose_issue", step_id="execute_trace"),
    )
    extract_output = await action_extract_symbol_bodies(extract_input)
    symbol_table = extract_output.context_updates.get("symbol_table", []) or []

    if not symbol_table:
        # File parsed but no symbols — data file, empty file, or
        # tree-sitter couldn't extract. Inject the full file content
        # as evidence so the investigation still gets something.
        content = target_file.get("content", "")
        from agent import context_fit as _cf

        _f = await _cf.fit(effects, content, used=trace_used)
        if _f.whole:
            view = f"=== {file_part} (no parseable symbols — showing full content) ===\n{content}"
        else:
            view = (
                f"=== {file_part} (no parseable symbols; too large to show whole "
                f"here: {_f.describe()}) ===\n{_cf.text_index(content)}"
            )
        pending: dict[str, Any] = {}
        queue_injection(pending, ctx, view)
        return StepOutput(
            result={"trace_ok": True},
            observations=(
                f"Turn {turn + 1}: traced {file_part} as full-file "
                f"(no parseable symbols)"
            ),
            context_updates={**pending, "investigation_turn": turn + 1},
        )

    # ── 4. Run the trace ────────────────────────────────────────
    trace_input = StepInput(
        context={
            "selected_symbol_name": symbol_part,
            "symbol_table": symbol_table,
            "target_file": target_file,
            "file_context": ctx.get("file_context"),
            "trace_used_tokens": trace_used,
        },
        meta=FlowMeta(flow_name="diagnose_issue", step_id="execute_trace"),
        effects=effects,
    )
    trace_output = await trace_function(trace_input)
    traced = trace_output.context_updates.get("traced_context", "")

    if not traced:
        # The name resolved to an entry with no body to show (a name the
        # table lacks gets the file itself from trace_function). List what
        # the file defines: the table's names, already qualified
        # (`GameEngine._handle_move`, `GameEngine.MAX_HP`), of every kind.
        available_str = (
            ", ".join(sorted({s["name"] for s in symbol_table if s.get("name")}))
            or "(none detected)"
        )
        return _correction(
            f"symbol `{symbol_part}` in `{file_part}` has no body to trace. "
            f"Symbols defined in that file: {available_str}. "
            f"Pick another, or trace a line range `{file_part}:<first>-<last>`."
        )

    # ── 4b. Data-aware trace: surface connected data file content ──
    # When the traced symbol loads/reads a data file (directly, or via a
    # self.X populated by a sibling method's load), append that file's
    # key-scoped content so DATA is an equal suspect to CODE — closing the
    # code-vs-data localization wobble. Strictly additive: any failure leaves
    # the code trace intact.
    try:
        from agent.actions.trace_actions import _find_symbol
        from agent.data_trace import build_data_trace_evidence

        target_sym = _find_symbol(symbol_part, symbol_table)
        if target_sym:
            data_trace = await build_data_trace_evidence(
                target_sym=target_sym,
                symbol_table=symbol_table,
                file_content=target_file.get("content", ""),
                file_context=ctx.get("file_context"),
                effects=effects,
                used=trace_used,
            )
            if data_trace.text:
                traced = f"{traced}\n\n{data_trace.text}"
    except Exception:  # noqa: BLE001 - bonus evidence, never break the trace
        logger.debug("data-aware trace evidence failed", exc_info=True)

    # ── 5. Queue trace evidence, increment turn, return OK ──────
    pending = {}
    queue_injection(pending, ctx, traced)
    # Record this symbol as traced. The identical-symbol gate above and the
    # conclude prompt (v11) both read this list. canonical_ref is already
    # file_part:symbol_part stripped of whitespace from the validation block
    # above.
    # ONLY A RESOLVED SYMBOL ENTERS THE LEDGER (FIX_LIST tier_20260924
    # §20.1). trace_function shows the file itself when the name is not in
    # its symbol table (symbol_count 0); recording that name as "traced"
    # made guesses into facts — a later round's seed listed six engine.py
    # methods that never existed, and the conclusion targeted one. An
    # unresolved name goes to its own list, and the seed shows it as "not
    # in this project".
    resolved = int((trace_output.result or {}).get("symbol_count", 0) or 0) > 0
    new_traced = list(traced_symbols)
    new_unresolved = list(ctx.get("unresolved_symbols") or [])
    if resolved:
        new_traced.append(canonical_ref)
    elif canonical_ref not in new_unresolved:
        new_unresolved.append(canonical_ref)
    return StepOutput(
        result={"trace_ok": True, "resolved": resolved},
        observations=(
            f"Turn {turn + 1}: traced {canonical_ref}"
            + ("" if resolved else " (not defined — shown the file instead)")
        ),
        context_updates={
            **pending,
            "investigation_turn": turn + 1,
            "traced_symbols": new_traced,
            "unresolved_symbols": new_unresolved,
        },
    )


# ── A conclusion is checked against the project before anything dispatches
# on it (FIX_LIST tier_20260924 §16.6 / §20.2). Two facts the project itself
# can state: whether the symbol a `fix` targets exists in its file, and
# whether a test the conclusion says is failing actually fails. Conclusion
# 83727 targeted `GameEngine._dispatch_command`, which engine.py never
# defined, and file_ops added it; conclusion 104251 rewrote both NPCs'
# dialogue because `test_npc_dialogue_hints_…` "fails" — it passed. Each
# check refutes only what it can see: a file with no extractable symbols,
# or a project whose tests cannot be listed or run, is left unjudged.

_CITED_TEST_RE = re.compile(r"\btest_[A-Za-z0-9_]+")
_FIX_KINDS = ("fix", "code_fix")

# WHEN A CITATION IS A CLAIM OF FAILURE. Read per sentence, with the test
# references themselves removed (a test called test_error_on_bad_input says
# nothing about itself), and only in the present tense: "fails", "is failing",
# "is red", "does not pass". Everything else is left unjudged — a hypothetical
# ("would fail if…"), a negation ("did not fail"), a description ("fails if
# the guard is removed"), the past ("failed before the fix"), and any sentence
# that also says something passes.
#
# Sized on the corpus, not on fixtures: replayed over tier_20260924's 95
# conclusions, a looser rule (any failure word within 120 characters — it
# counted "regression", "asserts" and "the interact session failed") flagged
# 8 and was right about 2; the other 6 were retest verdicts saying the test
# PASSES, which the check would then have contradicted. This rule flags 3 of
# the 95 and refutes the 2 that claim a failure the run does not show.
_TEST_REF_RE = re.compile(r"(?:[\w./-]*/)?test_[A-Za-z0-9_]+(?:\.py)?(?:::[\w:.]+)?")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.;!?])\s+|\n+")
_NOT_A_FAILURE_RE = re.compile(
    r"\b(?:would|should|will|could|might|may|must|can|cannot|to|not|never|"
    r"no longer|without|from)\s+(?:\w+\s+)?fail\w*"
    r"|\w+n't\s+(?:\w+\s+)?fail\w*"
    r"|\bfails?\s+(?:if|unless)\b",
    re.I,
)
_NOT_PASSING = (
    r"\b(?:does|do|will|can|is|are)\s*(?:not|n't)\s+pass(?:ing)?\b"
    r"|\b(?:cannot|never)\s+pass(?:es)?\b"
)
_FAILING_RE = re.compile(
    r"\bfails?\b|\bfailing\b|\b(?:is|are|stays?|remains?|still)\s+red\b|"
    + _NOT_PASSING,
    re.I,
)
_NOT_PASSING_RE = re.compile(_NOT_PASSING, re.I)
_PASSING_RE = re.compile(r"\bpass(?:es|ed|ing)?\b|\bgreen\b", re.I)


def _cited_failing_tests(text: str) -> list[str]:
    """Test names the text claims are failing NOW, in order of first mention
    (see the rule above)."""
    names: list[str] = []
    for clause in _CLAUSE_SPLIT_RE.split(text or ""):
        cited = _CITED_TEST_RE.findall(clause)
        if not cited:
            continue
        words = _NOT_A_FAILURE_RE.sub(" ", _TEST_REF_RE.sub(" ", clause))
        if not _FAILING_RE.search(words):
            continue
        if _PASSING_RE.search(_NOT_PASSING_RE.sub(" ", words)):
            continue  # "X passes but Y fails": whose failure is not readable here
        for name in cited:
            if name not in names:
                names.append(name)
    return names


async def _project_tests(
    effects: Any,
) -> tuple[dict[str, list[str]], dict[str, list[str]]] | None:
    """({test function: [files]}, {test file stem: [files]}) from one grep
    over the workspace, vendor/cache/.agent dirs excluded (the shared history
    excludes — a quarantined test is not a project test). None when the
    project cannot be listed: unjudged, never a violation."""
    from agent.history.excludes import EXCLUDED_DIR_PATTERNS

    cmd = [
        "grep",
        "-rnoE",
        "--include=*.py",
        *(f"--exclude-dir={d}" for d in EXCLUDED_DIR_PATTERNS),
        "-e",
        r"def test_[A-Za-z0-9_]+",
        ".",
    ]
    try:
        res = await effects.run_command(cmd, timeout=60)
    except Exception:  # noqa: BLE001
        return None
    if getattr(res, "return_code", 2) not in (0, 1):  # grep: 1 = no matches
        return None
    functions: dict[str, list[str]] = {}
    stems: dict[str, list[str]] = {}
    for line in (getattr(res, "stdout", "") or "").splitlines():
        m = re.match(r"^(.*?):\d+:def (test_[A-Za-z0-9_]+)$", line.strip())
        if not m:
            continue
        path = m.group(1)[2:] if m.group(1).startswith("./") else m.group(1)
        functions.setdefault(m.group(2), [])
        if path not in functions[m.group(2)]:
            functions[m.group(2)].append(path)
        stem = path.rsplit("/", 1)[-1][: -len(".py")]
        stems.setdefault(stem, [])
        if path not in stems[stem]:
            stems[stem].append(path)
    return functions, stems


def _resolve_cited_test(
    name: str, functions: dict[str, list[str]], stems: dict[str, list[str]]
) -> str:
    """The pytest target a citation names — a function (`file::name`) or a
    whole test file — or "" when it names nothing, or nothing uniquely.
    Models cite a test by its function OR by its file (three of this run's
    eight citations were file names), and truncate long names; a unique
    prefix still names the test."""

    def one(table: dict[str, list[str]], key: str) -> str:
        files = table.get(key) or []
        return files[0] if len(files) == 1 else ""

    if one(functions, name):
        return f"{one(functions, name)}::{name}"
    if one(stems, name):
        return one(stems, name)
    # A prefix names a test only when everything it could mean lives in ONE
    # file: one function there, or the file itself.
    fn = [n for n in functions if n.startswith(name)]
    st = [n for n in stems if n.startswith(name)]
    files = {f for n in fn for f in functions[n]} | {f for n in st for f in stems[n]}
    if len(files) != 1:
        return ""
    (only,) = files
    return f"{only}::{fn[0]}" if len(fn) == 1 else only


async def _refute_cited_tests(effects: Any, text: str) -> list[tuple[str, str]]:
    """[(cited name, reason)] for every test the conclusion says is failing
    that was RUN and PASSED. One that cannot be found, resolved uniquely or
    run is unjudged (a log line), never a refutation."""
    cited = _cited_failing_tests(text)
    if not cited:
        return []
    listed = await _project_tests(effects)
    if listed is None:
        logger.info(
            "conclude: cited tests unjudged — the project's tests could not be listed"
        )
        return []
    functions, stems = listed
    refuted: list[tuple[str, str]] = []
    for name in cited:
        target = _resolve_cited_test(name, functions, stems)
        if not target:
            logger.info("conclude: `%s` unjudged — it names no test uniquely", name)
            continue
        cmd = f"python -m pytest -q --no-header -p no:cacheprovider {target}"
        try:
            res = await effects.run_command(["/bin/sh", "-c", cmd], timeout=120)
        except Exception:  # noqa: BLE001
            logger.info("conclude: `%s` unjudged — it could not be run", target)
            continue
        out = command_output(res).strip()
        # Exit 0 is also every test skipped: a pass needs a passed test.
        if (
            pytest_output.outcome_of(res) is pytest_output.Outcome.PASSED
            and pytest_output.summary_counts(out).get("passed", 0) > 0
        ):
            refuted.append((name, f"`{name}` passes when run:\n$ {cmd}\n{out}"))
        # red, or nothing ran: the premise holds or cannot be judged
    return refuted


_DOTTED_NAME_RE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")


def _stated_symbol(target_file: str, target_symbol: str) -> str:
    """The dotted name a target_symbol states, or "" when it states none.
    Models also write `parser.py:Command` (file-qualified) and `run()`; prose
    ("player_turn healing logic") is not a name and is left unjudged."""
    sym = target_symbol.strip().strip("`").strip()
    head, sep, tail = sym.partition(":")
    if sep and head in (target_file, target_file.rsplit("/", 1)[-1]):
        sym = tail.strip()
    if sym.endswith("()"):
        sym = sym[:-2]
    return sym if _DOTTED_NAME_RE.fullmatch(sym) else ""


async def _refute_target_symbol(
    effects: Any, cu: dict, traced_symbols: list[str]
) -> tuple[str, str]:
    """(reason, missing name) when a `fix` targets a symbol its file does not
    define — the reason refutes the conclusion, and the name (`file:symbol`,
    or the file) joins the goal's not-in-this-project list. ("", "") when
    there is nothing to refute.

    Refutes only what the file itself can state: the name is not among its
    definitions AND appears nowhere in its text. A name the file mentions
    without defining — a method it calls that does not exist, an instance
    attribute — is a legitimate thing to fix and is left alone, as is a
    symbol a resolved trace showed, a target that is not a plain name, and a
    file with nothing extractable. Replayed over 752 archived fix conclusions
    from 25 arms: 749 name a plain dotted symbol, 2 are file-qualified, 1 is
    prose."""
    nothing = ("", "")
    kind = str(cu.get("diagnosis_kind", "") or "").strip().lower()
    if kind not in _FIX_KINDS or cu.get("recommended_flow") == "retest":
        return nothing
    target_file = str(cu.get("target_file", "") or "").strip()
    target_symbol = str(cu.get("target_symbol", "") or "").strip()
    if not target_file or not target_symbol:
        return nothing
    if f"{target_file}:{target_symbol}" in (traced_symbols or []):
        return nothing
    symbol = _stated_symbol(target_file, target_symbol)
    if not symbol:
        return nothing
    try:
        fc = await effects.read_file(target_file)
    except Exception:  # noqa: BLE001
        return nothing
    if not getattr(fc, "exists", False):
        return (
            f"`{target_file}` does not exist in this project; a `{kind}` changes "
            f"code that exists (a file that must be created is kind `new_file`).",
            target_file,
        )
    content = getattr(fc, "content", "") or ""
    from agent.repomap import extract_file_symbols

    try:
        defs, _refs = extract_file_symbols(target_file, content)
    except Exception:  # noqa: BLE001
        return nothing
    if not defs:
        return nothing
    names: set[str] = set()
    listed: list[str] = []
    for d in defs:
        if getattr(d, "kind", "") == "import":
            continue
        names.add(d.name)
        qualified = f"{d.parent}.{d.name}" if d.parent else d.name
        names.add(qualified)
        listed.append(qualified)
    if symbol in names:
        return nothing
    leaf = symbol.rsplit(".", 1)[-1]
    if re.search(rf"\b{re.escape(leaf)}\b", content):
        return nothing  # mentioned but not defined: unjudged
    return (
        f"`{symbol}` is not defined in `{target_file}`, and nothing in that file "
        f"refers to `{leaf}`. It defines: {', '.join(sorted(set(listed)))}. "
        f"A `{kind}` changes code that exists — name one of these; if the symbol "
        f"must be created, conclude with kind `enhancement` and say what calls it.",
        f"{target_file}:{symbol}",
    )


async def action_conclude_diagnosis(
    step_input: StepInput,
) -> StepOutput:
    """Produce the diagnosis from the session's accumulated trace evidence.

    Reached when the model voluntarily picks ``conclude`` from ``investigate``,
    or via the budget-cap / no-answer fallback. Runs one CONCLUDE_PROMPT
    inference over the session history (the traced symbols' bodies and call
    sites live in the KV cache), parses the flat diagnosis schema, and
    publishes the structured fields for the dispatcher.
    """
    effects = step_input.effects
    session_id = step_input.context.get("diagnosis_session_id", "")
    turn = int(step_input.context.get("investigation_turn", 0))
    if not effects or not session_id:
        return StepOutput.failed(
            "contract",
            "Missing session or effects — skipping conclude",
            result={"investigation_complete": True, "concluded": True},
        )

    # The symbols the model actually traced this session (populated by
    # execute_symbol_trace). v11 uses this POSITIVELY — surfaced in the
    # conclude prompt so the model names a concrete target + co-dependent
    # symbols — not as a validation oracle. The old (α) gate and hallucination
    # filter validated named symbols against a project symbol map and
    # false-dropped real traced symbols; both are removed.
    traced_symbols = step_input.context.get("traced_symbols")
    if not isinstance(traced_symbols, list):
        traced_symbols = []
    unresolved_symbols = step_input.context.get("unresolved_symbols")
    if not isinstance(unresolved_symbols, list):
        unresolved_symbols = []

    # ── Inline conclude payload (2026-08-19: one menu shape per session) ──
    # The investigate turn's conclude choice carries the diagnosis fields in
    # the SAME object. When they arrived, record THEM — no second inference,
    # no second vocabulary. The separate CONCLUDE_PROMPT below survives only
    # as the fallback for no_answer / crash-guard entries, where the model
    # never produced a conclude object at all.
    inline_text = ""
    raw_resp = str(step_input.context.get("investigation_response", "") or "")
    if raw_resp:
        try:
            from agent.llm_json import parse_llm_json

            obj = parse_llm_json(raw_resp)
        except Exception:
            obj = None
        if isinstance(obj, dict) and str(obj.get("choice", "")) == "conclude":
            payload = {k: v for k, v in obj.items() if k != "choice"}
            substantive = (
                any(
                    str(payload.get(k, "") or "").strip()
                    for k in ("target_file", "root_cause", "change_spec")
                )
                or payload.get("recommended_flow") in FIX_VERDICTS
            )
            if substantive:
                import json as _json

                inline_text = _json.dumps(payload)
            else:
                # The model said conclude and delivered nothing. Name the
                # missing keys IN the session and resume the one menu —
                # uncapped, so the correction costs one cheap turn instead
                # of a junk report + an evidence-free downstream edit.
                from agent.session_injections import queue as queue_injection

                context_updates: dict = {}
                queue_injection(
                    context_updates,
                    step_input.context,
                    "[Your `conclude` carried no diagnosis fields. Emit it "
                    'again as ONE object: {"choice": "conclude", '
                    '"target_file": ..., "target_symbol": ..., '
                    '"root_cause": ..., "change_spec": ..., '
                    '"kind": ..., "recommended_flow": ...} — or '
                    "`trace` again if you are not ready.]",
                )
                logger.warning(
                    "Conclude: inline payload EMPTY — correction injected, "
                    "resuming the investigate menu"
                )
                return StepOutput(
                    result={"payload_incomplete": True},
                    observations=(
                        "conclude choice carried no usable fields — "
                        "correction injected, session resumed"
                    ),
                    context_updates=context_updates,
                )

    out = await _conclude_diagnosis(
        effects, session_id, turn, traced_symbols, inline_text=inline_text
    )

    # NOTHING CONCLUDED IS NOT A DIAGNOSIS. The conclude inference failed (its
    # session gone after a degenerate turn) or its reply carried none of the
    # fields: the round ends failed with the reason, so the sweep re-diagnoses
    # instead of dispatching a fix with no target and no change. It used to go
    # on to `done` and report "diagnosed" (lint-policy probe, F821-other: an
    # empty diagnosis became the directive "Fix feature.py: diagnose_issue
    # completed with status: diagnosed").
    if (out.result or {}).get("conclusion_empty"):
        text = str((out.context_updates or {}).get("diagnosis_text", "") or "")
        logger.warning("Conclude: no diagnosis fields — the round ends failed")
        return StepOutput.failed(
            "no_answer",
            "conclusion carried no diagnosis — round ends failed",
            result={"conclusion_empty": True, "investigation_complete": True},
            context_updates={
                "bail_reason": (
                    "the conclusion carried no target, root cause or change"
                    + (f" ({text[:300]})" if text.strip() else "")
                ),
                "investigation_turn": turn + 1,
            },
        )

    # The project checks the conclusion before anything dispatches on it
    # (§16.6 / §20.2). The two checks do not carry the same weight, so they
    # do not carry the same consequence:
    #
    #   A MISSING SYMBOL IS A FACT ABOUT THE FILE — the name is neither
    #   defined nor mentioned in it. Told once, with the file's own symbols
    #   and the legitimate route (kind `enhancement` for code that must be
    #   created), the model concludes again. A different target is a new
    #   conclusion and is checked afresh; naming the SAME missing symbol again
    #   is not a diagnosis, and the round ends failed with the reason.
    #
    #   A PASSING TEST IS A CHALLENGE, NOT A VERDICT — the run is one
    #   invocation at one moment. Of the two this fired on in the run it was
    #   built from, one (69442) cited a test that really had failed in the
    #   session, under bare `pytest`, and passes under `python -m pytest`. So
    #   the model is shown the command and its output once; if it stands by
    #   the claim, the conclusion is accepted and the contradiction rides the
    #   report to the fixer and the next diagnosis.
    #
    # Re-asks are laps: each goes back through check_budget, so the session's
    # one engine guard bounds them. No count of their own.
    cu_out = out.context_updates or {}
    goal_id = str((step_input.inputs or {}).get("goal_id", "") or "")
    already = [str(n) for n in (step_input.context.get("conclusion_refuted") or [])]

    def _reask(names: list[str], message: str, why: str) -> StepOutput:
        from agent.session_injections import queue as queue_injection

        context_updates: dict = {
            "conclusion_refuted": [*already, *names],
            "investigation_turn": turn + 1,
            "unresolved_symbols": unresolved_symbols,
        }
        queue_injection(context_updates, step_input.context, message)
        logger.warning("Conclude: %s — re-asked in the session", why[:200])
        return StepOutput(
            result={"conclusion_refuted": True},
            observations=f"conclusion re-asked: {why[:120]}",
            context_updates=context_updates,
        )

    reason, missing = await _refute_target_symbol(effects, cu_out, traced_symbols)
    if reason:
        # A target the project does not hold is a name "not in this project"
        # by the same evidence as an unresolved trace (§20.1): the trace step
        # refuses it from here on, and the next round's seed lists it.
        if missing not in unresolved_symbols:
            unresolved_symbols = [*unresolved_symbols, missing]
        if missing in already:
            logger.warning(
                "Conclude: REJECTED — the same missing target again after "
                "being told: %s",
                reason[:200],
            )
            # The round ends without a diagnosis, but what it LEARNED is
            # kept: the traces it resolved and the names it found missing.
            await _persist_ledgers(effects, goal_id, traced_symbols, unresolved_symbols)
            return StepOutput.failed(
                "refused",
                f"conclusion rejected: {reason[:120]}",
                result={"conclusion_rejected": True, "investigation_complete": True},
                context_updates={
                    "bail_reason": (
                        "the conclusion named, again after being told, a "
                        "target the project does not hold: " + reason
                    ),
                    "conclusion_rejected": True,
                    # The refuted target, for the attempt the sweep books.
                    "target_file": str(cu_out.get("target_file", "") or ""),
                    "target_symbol": str(cu_out.get("target_symbol", "") or ""),
                    "investigation_turn": turn + 1,
                    "unresolved_symbols": unresolved_symbols,
                },
            )
        return _reask(
            [missing],
            f"[Your conclusion is contradicted by the project: {reason}\n"
            "Conclude again on a target that exists, or `trace` further first.]",
            reason,
        )

    tests = await _refute_cited_tests(
        effects, f"{cu_out.get('root_cause', '')}\n{cu_out.get('change_spec', '')}"
    )
    fresh = [(name, why) for name, why in tests if name not in already]
    if fresh:
        shown = "\n".join(why for _name, why in fresh)
        return _reask(
            [name for name, _why in fresh],
            f"[The project's own run disagrees with your conclusion: {shown}\n"
            "If the test fails in a way this run does not show — another "
            "command, state the session left behind — say how in root_cause and "
            "conclude again. Otherwise conclude on evidence that holds, or "
            "`trace` further first.]",
            shown,
        )
    if tests:
        # Shown the run, the model stood by its claim. Accepted — and the
        # disagreement is recorded where the fixer and the next diagnosis read.
        contradiction = "\n".join(why for _name, why in tests)
        cu_out["diagnosis_contradiction"] = contradiction
        logger.info(
            "Conclude: accepted over a standing contradiction — %s",
            contradiction[:200],
        )

    # Persist the should-raise contract onto the goal. The deterministic retest
    # evaluator runs in a LATER, separate dispatch (the functional sweep fires
    # interact after file_ops returns), by which point this diagnose flow's
    # context is gone — so the goal is the only durable carrier. Refresh on
    # every conclude (set OR clear): a re-diagnose that's no longer should-raise
    # must not leave a stale expected_error relaxing a normal retest.
    if goal_id:
        expected_error = str(out.result.get("expected_error", "") or "")
        # goal.test_guidance rides the same refresh-on-every-conclude
        # contract: every conclusion SETS it to its own guidance or CLEARS it
        # when it gave none, so a stale route can't outlive the diagnosis that
        # wrote it. A retest verdict's guidance drives the retest; a fix
        # verdict's guidance is the post-fix retest's route (rendered by
        # _functional_retest_directive). The sweep, not this persist, owns the
        # honor/cap decision.
        test_guidance = str((out.context_updates or {}).get("test_guidance", "") or "")
        try:
            mission = await effects.load_mission()
            goal = next(
                (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id),
                None,
            )
            _ledger = (
                sorted(
                    set(getattr(goal, "diagnosis_traced", []) or [])
                    | set(traced_symbols)
                )
                if goal is not None
                else []
            )
            _unresolved = (
                sorted(
                    set(getattr(goal, "diagnosis_unresolved", []) or [])
                    | set(unresolved_symbols)
                )
                if goal is not None
                else []
            )
            if goal is not None and (
                getattr(goal, "expected_error", "") != expected_error
                or getattr(goal, "test_guidance", "") != test_guidance
                or list(getattr(goal, "diagnosis_traced", []) or []) != _ledger
                or list(getattr(goal, "diagnosis_unresolved", []) or []) != _unresolved
            ):
                goal.expected_error = expected_error
                goal.test_guidance = test_guidance
                goal.diagnosis_unresolved = _unresolved
                # The cross-round trace ledger — union, never replace: round
                # N+1's seed shows everything ANY prior round traced, which is
                # what stops it re-tracing the same five symbols (71% of the
                # 10h arm's investigate volume was repeat rounds doing that).
                goal.diagnosis_traced = _ledger
                await effects.save_mission(mission)
        except Exception:
            pass  # non-critical — evaluator falls back to blanket error scan

    return out


async def _persist_ledgers(
    effects: Any, goal_id: str, traced: list[str], unresolved: list[str]
) -> None:
    """Union a session's resolved traces and not-in-project names into the
    goal's cross-round ledgers. Best-effort: a ledger is an aid, and a save
    that fails must not turn a finished round into a crash."""
    if not goal_id:
        return
    try:
        mission = await effects.load_mission()
        goal = next(
            (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id), None
        )
        if goal is None:
            return
        ledger = sorted(set(getattr(goal, "diagnosis_traced", []) or []) | set(traced))
        missing = sorted(
            set(getattr(goal, "diagnosis_unresolved", []) or []) | set(unresolved)
        )
        if (
            list(getattr(goal, "diagnosis_traced", []) or []) != ledger
            or list(getattr(goal, "diagnosis_unresolved", []) or []) != missing
        ):
            goal.diagnosis_traced = ledger
            goal.diagnosis_unresolved = missing
            await effects.save_mission(mission)
    except Exception:  # noqa: BLE001
        logger.debug("conclude: ledger persist failed", exc_info=True)


# ══════════════════════════════════════════════════════════════════════
# Retained helpers used by the new Step C actions above
# ══════════════════════════════════════════════════════════════════════


async def _conclude_diagnosis(
    effects: Any,
    session_id: str,
    turn: int,
    traced_symbols: list[str] | None = None,
    inline_text: str = "",
) -> StepOutput:
    """Run the conclude inference and publish the structured diagnosis.

    v11 dense path — no (α) gate, no hallucination filter, no bounce loop.
    We trust the model + the trace evidence accumulated in the session KV
    cache + robust ``parse_llm_json``. ``traced_symbols`` is surfaced in the
    prompt as a positive aid for naming a concrete target + co-dependent
    symbols; then we parse, lightly dedupe ``related_symbols``, and publish
    the flat schema for the dispatcher.
    """
    # Surface what the model inspected so it names a concrete target and lists
    # co-dependent symbols, rather than emitting an empty target_file on a
    # multi-symbol fix.
    prompt = CONCLUDE_PROMPT
    if traced_symbols:
        traced_list = "\n".join(f"  - {s}" for s in traced_symbols)
        prompt = (
            "You inspected these symbols this session:\n"
            f"{traced_list}\n\n"
            "If the fix spans more than one of them, set target_symbol to the "
            "primary and list the co-dependent ones in related_symbols "
            "(file-qualified).\n\n" + CONCLUDE_PROMPT
        )

    if inline_text:
        # One-shape path: the diagnosis arrived ON the investigate turn's
        # conclude object. Record it verbatim — the composition already
        # happened in-session with all trace evidence in KV, and running
        # CONCLUDE_PROMPT anyway would reintroduce the second vocabulary
        # this path exists to remove. (Cost note: this skips the explicit
        # reasoning:"high" (effort 75) ride the fallback inference carries —
        # the menu turn runs at investigate's own effort, 50 since 2026-08-22
        # (diagnose_issue.cue; it was the family default when this was written).
        # Measured acceptable: gpt-oss emitted 0 CoT at conclude-high anyway;
        # watch qwen-class depth.)
        diagnosis_text = inline_text
    else:
        try:
            # Task-scaled temperature (t*0.7 of the model default) rather
            # than a flat 0.4 overwrite. A flat low temp lands near the
            # greedy regime that worsens repetition looping on some models
            # (notably Qwen3-Next); t* tracks each model's base so the
            # conclude stays deterministic-ish without bottoming out.
            # reasoning "high" (effort 75 since 2026-12-04): conclude
            # produces the change_spec that drives the repair dispatch.
            # Custom actions bypass the runtime's reasoning_router (it routes
            # TURN steps only), so the effort rides config_overrides here;
            # head-swap families splice mid-session, gate families open the
            # think gate for the turn.
            result = await effects.session_inference(
                session_id, prompt, {"temperature": "t*0.7", "effort": 75}
            )
            diagnosis_text = result.text.strip() if result.text else ""
        except Exception as e:
            diagnosis_text = f"Conclude failed: {e}"

    # Parse the diagnosis JSON and publish structured fields so the
    # dispatcher can route without re-parsing. Phase A (patch redesign):
    # the schema is flat — target_file / target_symbol / change_spec /
    # kind / confidence / recommended_flow — rather than the previous
    # nested fix_hypothesis object.
    recommended_flow: str | None = None
    target_file: str = ""
    target_symbol: str = ""
    change_spec: str = ""
    kind: str = ""
    module_statement: str = ""
    module_operation = module_operation_of("")
    confidence: str = ""
    root_cause: str = ""
    # Should-raise contract (deterministic-evaluator support). Non-empty only
    # when the fix's success is that some input must now RAISE — the exception
    # type the retest should accept as PASS. Persisted onto the goal by
    # action_conclude_diagnosis (the diagnose flow context is gone by retest
    # time). See GoalRecord.expected_error + evaluate_deterministic_result.
    expected_error: str = ""
    # Multi-symbol patching (505 round). List of co-dependent
    # symbols in the same file that must change alongside
    # target_symbol. Empty when the change is local to
    # target_symbol. CONCLUDE_PROMPT asks for at most 6.
    related_symbols: list[str] = []
    # Retest verdict (2026-08-06): concrete charter steps accompanying
    # recommended_flow == "retest" — the code is right, the session never
    # reached the behavior. Empty for every other verdict.
    test_guidance: str = ""
    try:
        from agent.llm_json import parse_llm_json

        parsed = parse_llm_json(diagnosis_text)
        if isinstance(parsed, dict):
            candidate = parsed.get("recommended_flow")
            if candidate in FIX_VERDICTS:
                recommended_flow = candidate
            # Models emit test_guidance as either a string or a JSON array of
            # steps (hy3's phase-two verdict did the latter, and str() turned
            # it into a Python-repr blob). Join arrays line-per-step so the
            # charter author gets clean numbered steps either way.
            raw_guidance = parsed.get("test_guidance", "")
            if isinstance(raw_guidance, list):
                test_guidance = "\n".join(
                    str(s).strip() for s in raw_guidance if str(s).strip()
                )
            else:
                test_guidance = str(raw_guidance or "").strip()
            # A retest verdict without steps is unactionable — the sweep
            # would dispatch a session no better charted than the one that
            # just failed. Demote it to the default fix path rather than
            # publish an empty promise.
            if recommended_flow == "retest" and not test_guidance:
                # Log the demote — forensically this must be
                # distinguishable from "the model never emitted retest"
                # (the hy3 Boss Nyx round had zero retest occurrences in
                # the log and no way to tell which failure it was).
                logger.warning(
                    "Conclude: retest verdict DEMOTED — no test_guidance "
                    "accompanied it"
                )
                recommended_flow = None
            # Guidance on a FIX verdict is kept (FIX_LIST tier_20260924
            # §12.5). It used to be zeroed here as a "symmetric guard"
            # against a stale charter override — but the persist below
            # refreshes goal.test_guidance on EVERY conclude, so staleness
            # never outlives the next diagnosis, while zeroing threw away the
            # one route the post-fix retest needed: diagnosis 92935 wrote a
            # full route for the world after its own fix, the retest charter
            # (93229) got none, and the tester was sent to `map`.
            target_file = str(parsed.get("target_file", "") or "")
            target_symbol = str(parsed.get("target_symbol", "") or "")
            change_spec = str(parsed.get("change_spec", "") or "")
            kind = str(parsed.get("kind", "") or "")
            module_statement = str(parsed.get("module_statement", "") or "")
            module_operation = module_operation_of(parsed.get("module_operation"))
            confidence = str(parsed.get("confidence", "") or "")
            root_cause = str(parsed.get("root_cause", "") or "")
            expected_error = str(parsed.get("expected_error", "") or "").strip()
            raw_related = parsed.get("related_symbols", [])
            if isinstance(raw_related, list):
                related_symbols = [
                    str(s).strip() for s in raw_related if str(s).strip()
                ]
            # Dedupe + drop primary; compile_diagnosis repeats this
            # defensively. No count cap (2026-09-26): a cut here made a
            # 9-symbol diagnosis patch 6 and report the batch done.
            seen: set[str] = {target_symbol} if target_symbol else set()
            deduped: list[str] = []
            for s in related_symbols:
                if s in seen:
                    continue
                seen.add(s)
                deduped.append(s)
            related_symbols = deduped
    except Exception:
        pass

    context_updates: dict[str, Any] = {
        "investigation_turn": turn + 1,
        # Legacy aliases — compile_diagnosis and downstream reporting
        # read these. Kept populated with the raw diagnosis text until
        # those consumers migrate to the structured fields below.
        "diagnosis_text": diagnosis_text,
        "hypotheses": diagnosis_text,
        "error_analysis": diagnosis_text,
        # Structured fields from the flattened schema (Phase A).
        "target_file": target_file,
        "target_symbol": target_symbol,
        "related_symbols": related_symbols,
        "change_spec": change_spec,
        "diagnosis_kind": kind,
        "module_statement": module_statement,
        "module_operation": module_operation,
        "diagnosis_confidence": confidence,
        "root_cause": root_cause,
        "test_guidance": test_guidance,
    }
    if recommended_flow is not None:
        context_updates["recommended_flow"] = recommended_flow

    obs = (
        f"Turn {turn + 1}: conclude — diagnosis {len(diagnosis_text)} "
        f"chars, target={target_file}:{target_symbol or '<whole file>'}, "
        f"kind={kind!r}, related={len(related_symbols)}, "
        f"module_statement={module_statement!r} ({module_operation}), "
        f"recommended_flow={recommended_flow!r}"
    )

    return StepOutput(
        result={
            "investigation_complete": True,
            "concluded": True,
            # For action_conclude_diagnosis, which puts it on the goal.
            "expected_error": expected_error,
            # No field of the schema came back (the inference failed or its
            # reply did not parse): there is nothing to dispatch on.
            "conclusion_empty": not (
                target_file
                or target_symbol
                or change_spec
                or root_cause
                or module_statement
                or recommended_flow
            ),
        },
        observations=obs,
        context_updates=context_updates,
    )


# ══════════════════════════════════════════════════════════════════════
# Systemic scan (v12) — horizontal/pattern widening after conclude
# ══════════════════════════════════════════════════════════════════════


async def _existence_check_siblings(effects: Any, siblings: list[str]) -> list[str]:
    """Keep only file-qualified siblings whose symbol resolves in its file's AST.

    Reads each named file once via ``effects.read_file`` and resolves symbols
    with ``extract_file_symbols`` (``agent/repomap.py``, the same extractor the
    trace path uses). Drops bare (non-file-qualified) entries and names that
    don't exist on disk — those genuinely can't be patched. This is an
    EXISTENCE check, not an evidence gate: unlike the removed (α) gate (which
    dropped real *traced* symbols), it only removes names with no referent.
    """
    from agent.repomap import extract_file_symbols

    by_file: dict[str, list[str]] = {}
    for entry in siblings:
        if ":" not in entry:
            continue  # require file-qualified path:symbol
        f_part, s_part = entry.split(":", 1)
        f_part, s_part = f_part.strip(), s_part.strip()
        if f_part and s_part:
            by_file.setdefault(f_part, []).append(s_part)

    confirmed: list[str] = []
    for f_part, sym_parts in by_file.items():
        try:
            fc = await effects.read_file(f_part)
        except Exception:  # noqa: BLE001 - unreadable file → drop its siblings
            continue
        if not getattr(fc, "exists", False) or not getattr(fc, "content", ""):
            continue
        defs, _refs = extract_file_symbols(f_part, fc.content)
        names: set[str] = set()
        for d in defs:
            names.add(d.name)  # bare name or already-qualified
            if d.parent:
                names.add(f"{d.parent}.{d.name}")  # qualified Class.method
        # Match the sibling's EXACT form. No bare-tail fallback: a qualified
        # `Ghost.execute` must NOT be confirmed just because some other class
        # also defines `execute`.
        for s_part in sym_parts:
            if s_part in names:
                confirmed.append(f"{f_part}:{s_part}")
    return confirmed


# Candidate `<root>.<attr>` accesses in the diagnosis text. Lowercase root
# favors instance variables (the copy-paste-defect carriers) over Type.method.
_ACCESS_RE = re.compile(r"\b([a-z_][a-zA-Z0-9_]*)\.([a-zA-Z_][a-zA-Z0-9_]*)\b")
# Roots that are never useful defect carriers (module refs, dunder noise).
_ACCESS_STOPWORDS = {"self", "cls", "py", "os", "sys", "re", "json"}


async def _files_mentioning(effects: Any, attrs: list[str]) -> list[str] | None:
    """Project .py files whose text contains ``.attr`` for any of ``attrs`` —
    one grep over the workspace, vendor/cache dirs excluded (the shared
    history excludes). Over-inclusive by design (`.name` also finds
    `.names`); the tree-sitter pass decides. None when grep is unavailable,
    and the caller reads every file instead."""
    if not attrs:
        return []
    from agent.history.excludes import EXCLUDED_DIR_PATTERNS

    pattern = r"\.(" + "|".join(re.escape(a) for a in attrs) + ")"
    cmd = [
        "grep",
        "-rlE",
        "--include=*.py",
        *(f"--exclude-dir={d}" for d in EXCLUDED_DIR_PATTERNS),
        "-e",
        pattern,
        ".",
    ]
    try:
        res = await effects.run_command(cmd, timeout=60)
    except Exception:  # noqa: BLE001 — fall back to reading every file
        return None
    rc = getattr(res, "return_code", 2)
    if rc == 1:
        return []  # grep ran and found nothing
    if rc != 0:
        return None
    return [
        ln[2:] if ln.startswith("./") else ln
        for ln in (getattr(res, "stdout", "") or "").splitlines()
        if ln.strip()
    ]


async def _find_systemic_access_sites(
    effects: Any,
    working_directory: str,
    root_cause: str,
    change_spec: str,
    target_file: str,
    target_symbol: str,
) -> tuple[str, list[str]]:
    """Structural sibling search for the access pattern the diagnosis flagged.

    The systemic question — "is this broken the same way elsewhere?" — is a
    usage-pattern search the model can't do from memory and the name/call-graph
    walk can't see (an attribute access like ``command.name`` is not a reference
    to any *symbol*). We extract the ``<root>.<attr>`` access(es) named in the
    diagnosis text, then use :func:`repomap.find_attribute_access_sites`
    (tree-sitter) to locate every sibling site across the project. Patterns that
    repeat across >=2 enclosing functions are surfaced as evidence + candidate
    sibling symbols.

    Returns ``(evidence_text, sibling_symbols)`` — both empty when nothing
    repeats. Never raises: the scan must never break the diagnosis.
    """
    from agent.repomap import find_attribute_access_sites

    # 1. Candidate <root>.<attr> patterns from the model's own diagnosis text.
    candidates: list[tuple[str, str]] = []
    seen_c: set[tuple[str, str]] = set()
    for m in _ACCESS_RE.finditer(f"{root_cause}\n{change_spec}"):
        root, attr = m.group(1), m.group(2)
        if root in _ACCESS_STOPWORDS or (root, attr) in seen_c:
            continue
        seen_c.add((root, attr))
        candidates.append((root, attr))
    if not candidates:
        return "", []

    # 2. Read every project Python file that can hold a site — one whose text
    #    mentions `.attr` for a candidate attr. No file-count cap (2026-09-26;
    #    was the first 200 listed, so bigger repos were silently half
    #    scanned): one grep narrows the reads, and without grep every file is
    #    read and filtered by the same test. Effects are bound to the mission
    #    workspace, so paths are relative to ".".
    attrs = sorted({attr for _root, attr in candidates})
    paths = await _files_mentioning(effects, attrs)
    if paths is None:
        try:
            listing = await effects.list_directory(".", recursive=True)
        except Exception:  # noqa: BLE001 - no listing → no structural scan
            return "", []
        paths = [
            getattr(e, "path", "")
            for e in getattr(listing, "entries", []) or []
            if not getattr(e, "is_dir", False)
            and getattr(e, "path", "").endswith(".py")
        ]
    files: dict[str, str] = {}
    for path in paths:
        try:
            fc = await effects.read_file(path)
        except Exception:  # noqa: BLE001 - skip unreadable, keep scanning
            continue
        content = getattr(fc, "content", "") if getattr(fc, "exists", False) else ""
        if content and any(f".{a}" in content for a in attrs):
            files[path] = content
    if not files:
        return "", []

    # 3. Surface each diagnosis pattern that has access sites in a function
    #    OTHER than the diagnosed target — those are the unfixed siblings. (Note
    #    the defect can be N accesses in ONE function, as in step37's main(), so
    #    the signal is "escapes the target", not "spans many functions".)
    primary = f"{target_file}:{target_symbol}"
    lines: list[str] = []
    siblings: set[str] = set()
    for root, attr in candidates:
        sites = find_attribute_access_sites(files, attr, root_name=root)
        if not sites:
            continue
        sib_here = sorted(
            {
                f"{s.file_path}:{s.function}"
                for s in sites
                if f"{s.file_path}:{s.function}" != primary
            }
        )
        if not sib_here:
            continue  # only the target itself touches it — nothing to widen to
        siblings.update(sib_here)
        loc_count = len({(s.file_path, s.function) for s in sites})
        lines.append(
            f"  `{root}.{attr}` — {len(sites)} access site(s) "
            f"across {loc_count} function(s):"
        )
        for s in sites:
            lines.append(f"    - {s.file_path}:{s.line} in {s.function}")

    if not lines:
        return "", []
    evidence = (
        "STRUCTURAL SCAN (tree-sitter) — the access pattern(s) from your "
        "diagnosis repeat across the codebase. If the root cause is a contract "
        "mismatch, EVERY site below shares the same defect and must change "
        "together:\n" + "\n".join(lines)
    )
    return evidence, sorted(siblings)


async def action_systemic_scan(step_input: StepInput) -> StepOutput:
    """Optional post-conclude pass: catch sibling symbols sharing the defect class.

    A structural pre-scan (tree-sitter, _find_systemic_access_sites) first looks
    for the access patterns the diagnosis names, in its root cause or its change,
    at sites outside the target. Only when it
    finds candidates does ONE inference run in the still-open diagnosis session
    (so the model reasons over the trace evidence + its own conclusion already
    in the KV cache) to name file-qualified sibling symbols and the pattern's
    change_spec; the candidates and the model's siblings are existence-checked
    and appended to ``related_symbols`` — generalizing ``change_spec`` to the
    pattern — so the existing multi-symbol patch fixes the whole class at once.
    With no candidates the pass records "no candidates" and continues: the
    model-only turn answered "not systemic" on 14 of 14 December runs.

    Trace-grounded, not a gate: a wrongly-included but real sibling is harmless
    (the patch's rewrite turn sees its body and no-ops it). Skipped cheaply for
    local ops (no target symbol / new-file) and degrades to a pass-through when
    the session is unavailable or the model says "local".
    """
    effects = step_input.effects
    ctx = step_input.context
    session_id = ctx.get("diagnosis_session_id", "")
    target_symbol = ctx.get("target_symbol", "") or ""
    kind = ctx.get("diagnosis_kind", "") or ""
    related = list(ctx.get("related_symbols", []) or [])
    change_spec = ctx.get("change_spec", "") or ""
    target_file = ctx.get("target_file", "") or ""
    working_directory = ctx.get("working_directory", "") or ""

    def _passthrough(reason: str, scanned: bool = False) -> StepOutput:
        return StepOutput(
            result={"scanned": scanned, "siblings_added": 0},
            observations=f"systemic_scan: {reason}",
            context_updates={
                "related_symbols": related,
                "change_spec": change_spec,
            },
        )

    if not effects or not session_id:
        return _passthrough("no session/effects — skipped")
    # Whole-file / new-file / import ops have no symbol-level siblings.
    if not target_symbol or kind in ("new_file", "module_fix"):
        return _passthrough("local op (no target symbol / new file / import) — skipped")

    # Structural sibling search (tree-sitter) — give the model the usage-site
    # recall it can't get from memory or the name/call-graph walk, then let it
    # confirm. Best-effort; never blocks the scan.
    mech_evidence, mech_siblings = "", []
    try:
        mech_evidence, mech_siblings = await _find_systemic_access_sites(
            effects,
            working_directory,
            ctx.get("root_cause") or "",
            change_spec,
            target_file,
            target_symbol,
        )
    except Exception:  # noqa: BLE001 - evidence is a bonus, never break the scan
        pass
    if not mech_siblings:
        return _passthrough(
            "no candidates (the structural pre-scan found the pattern at no "
            "site outside the target) — model turn skipped"
        )

    scan_prompt = f"{SCAN_PROMPT}\n\n{mech_evidence}"
    try:
        # t* task-scaled (same rationale as conclude) — was a flat 0.3 overwrite;
        # this scan runs on the same large session and is equally loop-exposed.
        # reasoning "high" (effort 75 since 2026-12-04): the cross-file
        # widening pass — seam bugs BETWEEN files are the campaign's decisive
        # defect class, and this is the one turn that hunts them deliberately.
        # Same router-bypass note as conclude above.
        result = await effects.session_inference(
            session_id, scan_prompt, {"temperature": "t*0.5", "effort": 75}
        )
        text = result.text.strip() if result.text else ""
    except Exception as e:  # noqa: BLE001 - never break the diagnosis on scan
        return _passthrough(f"inference failed ({e}) — kept diagnosis as-is")

    from agent.llm_json import parse_llm_json

    parsed = parse_llm_json(text)
    # The structural scan found the pattern repeating, so the scan proceeds
    # whatever the model's verdict — mechanical recall isn't gated by model
    # conservatism (step37's command.name×7 was missed by the model-only scan
    # 6 times). The model adds precision: siblings and the pattern's spec.
    raw = parsed.get("siblings", []) if isinstance(parsed, dict) else []
    model_named = [
        str(s).strip() for s in (raw if isinstance(raw, list) else []) if str(s).strip()
    ]
    # Merge model-named (precision) with structurally-found siblings (recall);
    # both are existence-checked below.
    named = list(dict.fromkeys(model_named + mech_siblings))
    confirmed = await _existence_check_siblings(effects, named)

    # Dedupe against the primary target + existing related. Every confirmed
    # sibling rides the patch — no count cap (2026-09-26).
    seen = set(related)
    if target_symbol:
        seen.add(target_symbol)
    added = [s for s in confirmed if not (s in seen or seen.add(s))]
    related = related + added

    pattern_spec = (
        str(parsed.get("pattern_change_spec", "") or "").strip()
        if isinstance(parsed, dict)
        else ""
    )
    if added and pattern_spec:
        # Generalize the change_spec so the multi-symbol patch applies the same
        # fix to the target and every sibling.
        change_spec = (
            f"{pattern_spec}\n(Primary target: {change_spec})"
            if change_spec
            else pattern_spec
        )

    src = f" [{len(mech_siblings)} from structural scan]" if mech_siblings else ""
    obs = (
        f"systemic_scan: {len(added)} sibling(s) added {added}{src}"
        if added
        else (
            "systemic_scan: flagged but "
            f"{len(named)} candidate(s) failed existence check{src}"
        )
    )
    return StepOutput(
        result={"scanned": True, "siblings_added": len(added)},
        observations=obs,
        context_updates={
            "related_symbols": related,
            "change_spec": change_spec,
        },
    )


# ══════════════════════════════════════════════════════════════════════
# Stuck-goal external search (ops port — the anti-give-up dynamic arm)
# ══════════════════════════════════════════════════════════════════════
# Mirrors ops_task's exa_probe_gate → exa_search → store_search_findings,
# scoped per GOAL: when a goal has looped through the diagnose/fix cycle
# without completing (len(failed_attempts) >= 2) and hasn't been searched,
# pull in NEW information the agent can't derive alone. One-shot via
# goal.search_findings (a sentinel even on zero hits); the seed builder
# (start_diagnosis_session) surfaces the stored hits every later diagnose.


async def _goal_test_block(effects: Any, goal: Any) -> str:
    """The seed section for a goal's authored regression test, or ""."""
    rec = dict(getattr(goal, "authored_test", None) or {}) if goal is not None else {}
    if not rec.get("path"):
        return ""
    from agent.actions.authored_test_actions import authored_test_exhibit

    if rec.get("quarantined"):
        status = (
            f"Status: dropped — {rec['quarantined']}. It no longer counts "
            f"toward the verdict."
        )
        last_run = str(rec.get("last_run", "") or "")
    elif rec.get("last_result") in ("green", "red"):
        status = (
            f"Status: {rec['last_result'].upper()} when the framework last ran "
            f"it, right after the most recent fix landed."
        )
        last_run = str(rec.get("last_run", "") or "")
    else:
        status = (
            "Status: not run since it was written. It was RED against the code "
            "as it stood then — that run is below."
        )
        last_run = str(rec.get("red_evidence", "") or "")
    exhibit = await authored_test_exhibit(effects, goal, last_run)
    if not exhibit:
        return ""
    return (
        "## This goal's regression test\n"
        "An earlier diagnosis of this goal wrote this test to pin what the "
        "behaviour must be. The framework runs it itself, with the command "
        "below, before every verdict.\n"
        f"{status}\n\n{exhibit}"
    )


def _streak_play_tests(goal: Any) -> list:
    """The play-test reports behind the current retest streak: every play-test
    report since the goal's last code or environment change, oldest first."""
    plays: list = []
    for r in reversed(getattr(goal, "reports", None) or []):
        role = flow_role(getattr(r, "flow", ""))
        if role in ("edit", "environment"):
            break
        if role == "play_test":
            plays.append(r)
    return list(reversed(plays))


def _play_test_line(report: Any) -> tuple[bool, str]:
    """(behaviour passed, one line saying what the play-test showed)."""
    headline = (getattr(report, "headline", "") or "").strip()
    summary = (getattr(report, "summary", "") or "").strip()
    said = headline or summary or "(no account recorded)"
    if getattr(report, "acceptance_vetoed", False):
        return True, f"- behaviour PASSED; the replay check vetoed the pass — {said}"
    if getattr(report, "verdict_lost", False):
        return False, f"- no verdict — {summary or said}"
    if getattr(report, "status", "") == "success":
        return True, f"- PASSED — {said}"
    return False, f"- FAILED — {said}"


# One more than the quarantine's 3 contradictions (operator: "larger than
# what a single quarantine requires"): a loop that outlasts the strongest
# existing wear-out bound has earned the environment-suspicion escalation.
_RETEST_STREAK_ESCALATE = 4


async def action_goal_search_gate(step_input: StepInput) -> StepOutput:
    """Gate the stuck-goal ESCALATION (operator, 2026-08-07: the deep_search
    web hop is replaced by the full escalate flow — its original intent).

    Fires when a goal has >= 2 failed attempts and RE-FIRES every 2 further
    attempts; each fire runs the bounded read/run/write/consult REACT loop
    with the failure evidence as its seed. On the goal's THIRD escalation
    the boss consult is FORCED as the first action — two self-recoveries
    without resolution mean the agent needs direction, not more tooling.
    (The old web-search hop queried the goal's fictional nouns verbatim —
    the Persona 3 safari; escalation reads the actual repo.)

    Inputs: goal_id.  Result: should_search (the flow routes on it).
    Publishes: mission, search_brief (failure evidence), expected_outcome,
    force_consult (when firing).
    """
    effects = step_input.effects
    goal_id = str(step_input.inputs.get("goal_id", "") or "")
    try:
        mission = await effects.load_mission() if effects else None
    except Exception:
        mission = None
    goal = next(
        (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id), None
    )
    if mission is None or goal is None:
        return StepOutput(
            result={"should_search": False},
            observations="goal-escalation: no goal — skip",
        )
    if goal.type == "structural":
        # Its failed attempts are a record of failed writes, with a bound of
        # their own (mission_actions.CREATION_ROUNDS), and no evidence for an
        # escalation about behaviour.
        return StepOutput(
            result={"should_search": False},
            observations="goal-escalation: structural goal — skip",
        )
    attempts = len(getattr(goal, "failed_attempts", None) or [])
    last_at = int(getattr(goal, "last_escalation_attempts", 0) or 0)
    # ── RETEST-STREAK TRIGGER (operator rule, 2026-08-28) ────────────
    # Honest retest verdicts never append to failed_attempts, so the
    # attempts cadence below is structurally blind to a retest loop: the
    # tmp_cleaner incident ran 15 rounds of diagnose-certifies-correct →
    # interact-passes → sweep-reopens on ONE goal without this gate ever
    # firing. A streak of consecutive honored retests longer than a
    # quarantine (3 contradictions) fingerprints a check/harness fault, not
    # code — escalate with that framing instead of re-diagnosing the code.
    streak = int(getattr(goal, "retest_streak", 0) or 0)
    # What the goal held before this gate books anything: restored by
    # store_goal_search_findings when the escalation never started.
    prior = {
        "escalation_count": int(getattr(goal, "escalation_count", 0) or 0),
        "last_escalation_attempts": last_at,
        "retest_streak": streak,
    }
    if streak >= _RETEST_STREAK_ESCALATE:
        goal.escalation_count = int(getattr(goal, "escalation_count", 0) or 0) + 1
        goal.last_escalation_attempts = attempts
        goal.retest_streak = 0  # the escalation consumes the signal
        if effects:
            try:
                await effects.save_mission(mission)
            except Exception:  # noqa: BLE001 - gate must not die on a save
                logger.debug("goal-escalation: save failed", exc_info=True)
        check_cmds = [
            str(c.get("command"))
            for c in (getattr(goal, "acceptance_checks", None) or [])
            if c.get("required", True)
        ]
        # The sweep's reopen note carries the check's rc + stderr tail — the
        # only durable copy of WHY the check fails. Newest matching note wins.
        note_tag = goal.finding_signature or goal.id
        last_failure = ""
        for n in reversed(getattr(mission, "notes", None) or []):
            if (
                getattr(n, "source_flow", "") == "regression_sweep_next"
                and note_tag in (getattr(n, "tags", None) or [])
                # the sweep's reopen note (its "resolved" note is "general")
                and getattr(n, "category", "") == "failure_analysis"
            ):
                last_failure = str(n.content)
                break
        # THE BRIEF SAYS WHAT THE PLAY-TESTS SHOWED (FIX_LIST tier_20260924
        # §8.1). The streak has two writers: a replay-check veto (behaviour
        # PASSED) and an honoured retest verdict (behaviour FAILED, the
        # diagnosis called the code correct). The brief was written for the
        # first and sent for both — three escalations in one run were told
        # "each behavioural session PASSED" about sessions that had failed
        # ("Reliquary access unreachable; Bog Thrall permanently blocks…"),
        # and each concluded the harness was broken. So it is built from the
        # goal's own reports: every play-test since the last code change, in
        # the evaluator's words, and the framing follows what they show.
        played = [_play_test_line(r) for r in _streak_play_tests(goal)]
        behaviour_held = bool(played) and all(ok for ok, _line in played)
        evidence = (
            f"Goal ({goal.type}): {goal.description.strip()}\n\n"
            f"This goal has now been re-verified {streak} consecutive times "
            f"with no code change in between: each diagnosis certified the "
            f"code correct (a retest verdict).\n"
        )
        if played:
            evidence += (
                "What each play-test since the last code change showed:\n"
                + "\n".join(line for _ok, line in played)
                + "\n"
            )
        if behaviour_held or not played:
            evidence += (
                "SUSPECTED BROAD ENVIRONMENT / HARNESS FAILURE. The behaviour "
                "held each time, yet the goal's required acceptance check "
                "keeps failing and the regression sweep keeps reopening it. "
                "Working code plus a persistently red check with no edits in "
                "between means the CHECK or the HARNESS it runs on is broken, "
                "not the code.\n"
            )
        else:
            evidence += (
                "THE DIAGNOSES AND THE PLAY-TESTS DISAGREE. The diagnoses say "
                "the code is correct; the play-tests above kept failing. One "
                "of the two is wrong: either the code has a defect the "
                "diagnoses did not see, or something on the way to the "
                "behaviour stops every session before it gets there. Start "
                "from the last play-test's failure and find which.\n"
            )
        if check_cmds:
            evidence += "The check(s): " + "; ".join(check_cmds) + "\n"
        if last_failure:
            evidence += f"Last recorded check failure: {last_failure}\n"
        if behaviour_held or not played:
            evidence += (
                "Run the check by hand and read its error before anything "
                "else. If the interpreter/venv cannot run it (missing module, "
                "broken venv), the repair is an environment fix, never a code "
                "edit."
            )
            expected = (
                "The goal's acceptance check runs and passes, or the specific "
                "harness/environment fault preventing it from running is "
                "identified and named."
            )
        else:
            expected = (
                "A behavioural test session can observe this goal working — "
                "or the specific defect or blocked step that keeps the "
                "play-tests from getting there is identified and named. The "
                f"goal:\n{goal.statement().strip()}"
            )
        return StepOutput(
            result={"should_search": True},
            observations=(
                f"goal-escalation: RETEST-STREAK escalation (streak={streak}, "
                f"escalation #{goal.escalation_count}) — suspecting the "
                f"environment, not the code"
            ),
            context_updates={
                "mission": mission,
                "search_brief": evidence,
                "expected_outcome": expected,
                "force_consult": goal.escalation_count >= 3,
                "escalation_prior": prior,
            },
        )
    if attempts < 2 or attempts - last_at < 2:
        return StepOutput(
            result={"should_search": False},
            observations=(
                f"goal-escalation: skip (attempts={attempts}, "
                f"last_escalation_at={last_at}, retest_streak={streak})"
            ),
        )

    goal.escalation_count = int(getattr(goal, "escalation_count", 0) or 0) + 1
    goal.last_escalation_attempts = attempts
    # "Make sure the boss is consulted on the 3rd escalation" — forced from
    # the third onward; by then self-recovery has had two full loops.
    force_consult = goal.escalation_count >= 3
    if effects:
        try:
            await effects.save_mission(mission)
        except Exception:  # noqa: BLE001 - gate must not die on a save
            logger.debug("goal-escalation: save failed", exc_info=True)

    headline = str(step_input.context.get("error_headline", "") or "").strip()
    attempt_lines = [
        f"- {getattr(a, 'flow', '?')} on "
        f"{getattr(a, 'target_file', '?')}:{getattr(a, 'target_symbol', '') or ''}"
        f" — {getattr(a, 'reason', '') or getattr(a, 'diagnosis_summary', '')}"
        for a in (getattr(goal, "failed_attempts", None) or [])
    ]
    evidence = (
        f"Goal ({goal.type}): {goal.description.strip()}\n"
        f"This goal has failed {attempts} fix attempts. "
        f"Escalation #{goal.escalation_count} for this goal.\n"
    )
    if headline:
        evidence += f"Latest observed failure: {headline}\n"
    if attempt_lines:
        evidence += "Prior fix attempts:\n" + "\n".join(attempt_lines)
    # What settles the goal: a play test shows a functional one working; no
    # play test looks at a quality finding, the gate that filed it does.
    if goal.type == "functional":
        expected = (
            f"A behavioural test session can observe this working: "
            f"{goal.statement().strip()}"
        )
    else:
        expected = (
            f"The finding no longer stands when the quality gate looks again: "
            f"{goal.statement().strip()}"
        )
    return StepOutput(
        result={"should_search": True},
        observations=(
            f"goal-escalation: escalating (attempts={attempts}, "
            f"escalation #{goal.escalation_count}"
            f"{', BOSS CONSULT FORCED' if force_consult else ''})"
        ),
        context_updates={
            "mission": mission,
            "search_brief": evidence,
            "expected_outcome": expected,
            "force_consult": force_consult,
            "escalation_prior": prior,
        },
    )


# ══════════════════════════════════════════════════════════════════════
# Author-test gate (v13) — the TDD arm's eligibility decision
# ══════════════════════════════════════════════════════════════════════


_AUTHORED_TEST_MAX_ATTEMPTS = 2

# Packaging and tooling manifests. They are data files by extension and the
# program does not read ANY of them while running, so naming them as its input
# actively misleads the test author.
_NOT_RUNTIME_DATA = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        "poetry.lock",
        "setup.cfg",
        "tox.ini",
        "ruff.toml",
        "mypy.ini",
        "pytest.ini",
        "package.json",
        "package-lock.json",
        "tsconfig.json",
        "compiled.json",
    }
)
_SKIP_DIRS = frozenset(
    {"node_modules", "__pycache__", "site-packages", "dist", "build"}
)


async def _input_data_files(effects, transients: list[str]) -> list[str]:
    """Data files the program READS, as opposed to the ones it writes.

    The brief already names the transients so a test never asserts on a runtime
    file it did not create. This is the complement, and it exists because of the
    opposite failure: on 2026-08-10 three CORRECT tests died in setup because
    each one ``os.chdir``-ed into a temp directory to isolate its writes, and
    the program opens ``world.yaml`` by bare relative path. The assertion never
    ran; the quarantine then read the red as "the test is wrong" and disarmed
    all three.

    RECURSIVE, and the path is kept. The first version scanned the root only
    and returned ``['pyproject.toml']`` for a project whose world file sat in
    ``data/world.yaml`` — naming the packaging manifest as the program's
    runtime input, which is worse than saying nothing, and missing the one file
    the rule exists to name. Caught before it reached a model.

    Excluded: the packaging/tooling manifests (nothing reads those at run time),
    anything already known to be a runtime OUTPUT, and the usual non-source
    trees. Best-effort — an empty list degrades the rule to its generic wording
    rather than failing the gate.
    """
    if effects is None:
        return []
    try:
        listing = await effects.list_directory(".", recursive=True)
    except Exception:  # noqa: BLE001 — brief detail is best-effort
        return []
    out: list[str] = []
    transient_set = {str(t).lstrip("./") for t in transients}
    for e in getattr(listing, "entries", None) or []:
        if not getattr(e, "is_file", False):
            continue
        path = str(getattr(e, "path", "") or getattr(e, "name", "") or "").lstrip("./")
        name = path.rsplit("/", 1)[-1]
        if not path or name.lower() in _NOT_RUNTIME_DATA:
            continue
        if any(part in _SKIP_DIRS or part.startswith(".") for part in path.split("/")):
            continue
        if languages.is_data_path(name) and path not in transient_set:
            out.append(path)
    return sorted(out)


async def action_gate_author_test(step_input: StepInput) -> StepOutput:
    """Decide whether this diagnosis round can carry an authored regression test.

    The arm is only worth running when a NEGATIVE CONTROL exists — a concrete
    code defect, still unfixed, about to be repaired. Every condition below
    exists because without it the authored test would be unfalsifiable, or
    would land somewhere it can never run:

      * ``authored_tests == "off"`` — the operator kill switch.
      * repair profile — the grader supplies the failing test, and
        ``repair_write_reason`` blocks a new test file anyway.
      * no resolvable functional goal — warning-channel diagnoses dispatch
        with ``goal_id: ""`` and have no acceptance rung to hang a test on.
      * an authored test already exists — one per goal.
      * ``authored_test_attempts >= 2`` — a model that cannot write a red
        test twice will not on the third try, and each try costs an
        inference on the repair path.
      * ``recommended_flow`` not in {"", "file_ops"} — a retest or
        project_ops verdict means NO CODE CHANGE is coming, so a red test
        would stay red forever and immortalize the goal.
      * junk / empty ``target_file`` — nothing concrete to write against.
      * deterministic interaction_mode (v1 only) — the acceptance rung sits
        on interact's exploratory arm, so a deterministic goal's authored
        test would never run in-session (see the plan's Deferred section).

    Publishes ``author_test_brief`` — including, load-bearing, the mission's
    TRANSIENT SET: the literal files the test may not assume exist. That list
    is the direct answer to the `test -f save.json` class.

    Inputs: goal_id.  Result: should_author.
    """
    from agent.actions.mission_actions import _JUNK_TARGET_TOKENS
    from agent.actions.pipeline_actions import is_repair_profile

    effects = step_input.effects
    ctx = step_input.context
    goal_id = str(step_input.inputs.get("goal_id", "") or "")

    def _skip(reason: str) -> StepOutput:
        # Logged, not just observed: step observations do not reach the run
        # log, so without this a declined gate is indistinguishable from an
        # arm that never ran — and the eligibility rate is the first number
        # on the live watchlist.
        logger.info("author-test gate: skip (%s)", reason)
        return StepOutput(
            result={"should_author": False},
            observations=f"author-test gate: skip ({reason})",
        )

    if effects is None:
        return _skip("no effects")
    try:
        mission = await effects.load_mission()
    except Exception:  # noqa: BLE001 - the gate never breaks the diagnosis
        return _skip("mission unavailable")
    if mission is None:
        return _skip("no mission")

    mode = str(getattr(getattr(mission, "config", None), "authored_tests", "auto"))
    if mode == "off":
        return _skip("authored_tests=off")
    if is_repair_profile(mission):
        return _skip("repair profile — the grader owns the failing test")

    goal = next(
        (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id), None
    )
    if goal is None:
        return _skip("no goal (warning-channel diagnosis)")
    if getattr(goal, "type", "") != "functional":
        return _skip(f"goal type {getattr(goal, 'type', '?')!r} — not functional")
    # A goal whose SUBJECT is a test file is never a behaviour worth pinning
    # with another test. Without this the arm writes tests about tests: on
    # gpt-oss-medium the chain reached
    # test_save_command_… → test_fix_failing_test__… → …_regression.py
    # before the test_gate guard cut the generator. Belt to that brace —
    # either alone stops the recursion, and both are one comparison.
    if str(getattr(goal, "origin", "") or "") == "test_gate":
        return _skip("test_gate goal — its subject is a test, not a behaviour")
    if getattr(goal, "authored_test", None):
        return _skip("goal already has an authored test")
    attempts = int(getattr(goal, "authored_test_attempts", 0) or 0)
    if attempts >= _AUTHORED_TEST_MAX_ATTEMPTS:
        return _skip(f"{attempts} authoring attempts already spent")
    if str(getattr(goal, "interaction_mode", "") or "") == "deterministic":
        return _skip("deterministic goal — no in-session acceptance rung (v1)")

    flow = str(ctx.get("recommended_flow", "") or "").strip().lower()
    if flow not in ("", "file_ops"):
        return _skip(f"recommended_flow={flow!r} — no code change, no negative control")

    target_file = str(ctx.get("target_file", "") or "").strip()
    if target_file.lower() in _JUNK_TARGET_TOKENS:
        return _skip(f"junk/empty target_file {target_file!r}")

    # PYTEST PREFLIGHT — last, because it costs a subprocess and every cheap
    # check above has already said go. Control #1 classifies red from pytest's
    # output (rc 1 + named FAILED nodes + clean collection); with no pytest in
    # the workspace EVERY candidate classifies as BROKEN and is dropped, so the
    # arm would burn one or two in-session inferences per goal to guarantee
    # nothing. Found live on hy3 (2026-08-09): the artifact's own venv had no
    # pytest, which the plan never accounted for. We do NOT install it — that
    # would be an unrequested write into a graded deliverable.
    if not await _pytest_available(effects):
        return _skip("no pytest in the workspace — red would be unclassifiable")

    # The transient set: declared patterns + everything the mission has
    # OBSERVED a session write at runtime. The test may not assume any of it.
    from agent.actions.interactive_actions import _transient_flush_plan

    try:
        patterns, _protected, observed = _transient_flush_plan(mission)
    except Exception:  # noqa: BLE001 - brief detail is best-effort
        patterns, observed = [], []
    transients = sorted({*patterns, *observed})
    data_files = await _input_data_files(effects, transients)

    slug = _authored_test_slug(goal.description)
    brief = {
        # The statement (headline and pass description): THE GOAL the test
        # pins. The slug above keeps the headline.
        "goal_description": goal.statement().strip(),
        "target_file": target_file,
        "target_symbol": str(ctx.get("target_symbol", "") or "").strip(),
        "change_spec": str(ctx.get("change_spec", "") or "").strip(),
        "root_cause": str(ctx.get("root_cause", "") or "").strip(),
        "suggested_path": f"tests/test_{slug}.py" if slug else "tests/test_goal.py",
        "working_directory": str(ctx.get("working_directory", "") or "").strip(),
        "transient_files": transients,
        "data_files": data_files,
        "attempt": attempts + 1,
    }
    logger.info(
        "author-test gate: AUTHORING (attempt %d) for '%s' against %s",
        attempts + 1,
        goal.description[:50],
        target_file,
    )
    return StepOutput(
        result={"should_author": True},
        observations=(
            f"author-test gate: authoring (attempt {attempts + 1}) for "
            f"'{goal.description[:50]}' against {target_file}"
        ),
        context_updates={"author_test_brief": brief},
    )


#: The interpreters that have answered the pytest probe yes, by
#: ``_interpreter_key``. One process can serve more than one workspace, and a
#: workspace gains its own interpreter when the agent creates its venv.
_PYTEST_RUNNABLE: set[tuple[str, str]] = set()


def _interpreter_key(effects) -> tuple[str, str]:
    """What the probe's answer depends on: the workspace, and the venv its
    commands run under ("" when they run under the ambient interpreter)."""
    venv = (effects.venv_env_overrides() or {}).get("VIRTUAL_ENV", "")
    return str(getattr(effects, "working_directory", "") or ""), venv


async def _pytest_available(effects) -> bool:
    """Is pytest runnable in the workspace? Cache POSITIVE answers only, per
    interpreter (``_interpreter_key``).

    A negative is a statement about the workspace RIGHT NOW, and workspaces
    gain pytest mid-run — the agent's own setup.sh installs into its venv,
    and the operator can provision it. Caching False froze the arm off for
    the whole mission on the first gpt-oss-medium run (2026-08-09): the
    agent had built a real venv (python resolves, no pytest), the first
    probe failed, and no later install could ever re-enable authoring.
    Re-probing costs one bounded subprocess per repair round — rare and
    cheap against an arm that is the run's primary instrument.
    """
    key = _interpreter_key(effects)
    if key in _PYTEST_RUNNABLE:
        return True
    try:
        res = await effects.run_command(
            ["python", "-m", "pytest", "--version"], timeout=20
        )
        available = int(getattr(res, "return_code", 1) or 0) == 0
    except Exception:  # noqa: BLE001 - an infra miss reads as unavailable
        available = False
    if available:
        _PYTEST_RUNNABLE.add(key)
        return True

    # THE ARM PROVISIONS ITS OWN TOOL. Availability used to depend on the
    # artifact volunteering a test dependency for a program that has no tests
    # yet — and nothing in the objective asks for one. Across two consecutive
    # gpt-oss runs on the same brief it went both ways: the first declared
    # `pytest>=8.0.0` in a dev extra (which the env phase then never installed,
    # a separate bug), the second declared nothing at all. Same model, same
    # prompt, and whether the run's primary testing instrument existed came
    # down to that coin flip.
    #
    # pytest is OUR requirement, not the artifact's: it is the runner the
    # authored-test loop classifies red and green with. So install it into the
    # workspace's own interpreter rather than wait, and do NOT touch the
    # manifest — the artifact does not owe a dependency on our instrument, and
    # writing one in would both corrupt a scored file and mislead its reader.
    if await _provision_pytest(effects):
        # Keyed afresh: an install into an empty venv makes it the interpreter.
        _PYTEST_RUNNABLE.add(_interpreter_key(effects))
        return True

    logger.info(
        "author-test gate: pytest is not runnable in this workspace and could "
        "not be installed — authoring skips this round (re-probed on the next)"
    )
    return False


async def _provision_pytest(effects) -> bool:
    """Install pytest into the workspace interpreter. True only if it then runs.

    Best-effort and self-verifying: the install claiming success is not the
    claim that matters (the lesson project_ops' verify_env already encodes), so
    the return value is a fresh `pytest --version`, not the installer's exit
    code. Bounded, and a failure just leaves the arm off for this round.
    """
    for cmd in (
        ["uv", "pip", "install", "pytest"],
        ["python", "-m", "pip", "install", "pytest"],
    ):
        try:
            await effects.run_command(cmd, timeout=120)
            probe = await effects.run_command(
                ["python", "-m", "pytest", "--version"], timeout=20
            )
            if int(getattr(probe, "return_code", 1) or 0) == 0:
                logger.info(
                    "author-test gate: provisioned pytest into the workspace "
                    "via `%s` — the arm is the reason it is needed, so it is "
                    "NOT added to the project's manifest",
                    " ".join(cmd),
                )
                return True
        except Exception:  # noqa: BLE001 — an installer miss is not fatal
            continue
    return False


def _authored_test_slug(text: str) -> str:
    """A filesystem-safe stem for the authored test, from the goal description."""
    from agent.actions.mission_actions import _directive_slug

    return _directive_slug(text).replace("-", "_").strip("_")[:48]


async def action_store_goal_search_findings(step_input: StepInput) -> StepOutput:
    """Store the escalation summary on the GOAL so every later diagnose seed
    surfaces it. (Named for the web-search era it replaced; the field —
    goal.search_findings — is the same seed slot.) The gate re-fires every 2
    failed attempts, so each escalation's summary REPLACES the previous one:
    the freshest supervisor/self-recovery account wins.

    Context: mission, escalation_summary.
    Inputs: goal_id.  Publishes: mission.
    """
    effects = step_input.effects
    mission = step_input.context.get("mission")
    goal_id = str(step_input.inputs.get("goal_id", "") or "")
    goal = next(
        (g for g in getattr(mission, "goals", []) or [] if g.id == goal_id), None
    )
    if goal is None:
        return StepOutput(result={"stored": False}, observations="goal-search: no goal")
    # AN ESCALATION THAT NEVER STARTED IS NOT AN ESCALATION (FIX_LIST
    # tier_20260924 §11.1). Five times in one run the session could not open
    # ("All inference instances are busy") and the flow ended at
    # deferred_no_session with no inference at all — yet the gate had already
    # booked it: escalation_count rose, the retest streak reset, and the
    # goal's findings were overwritten with "(escalation produced no
    # summary)". Goal 40ab721a spent all three of its escalations that way,
    # the forced boss consult among them. Keyed on the escalation's own
    # positive signal: a loop that started and then crashed stays booked.
    if step_input.context.get("escalation_started") is False:
        prior = step_input.context.get("escalation_prior") or {}
        for field in ("escalation_count", "last_escalation_attempts", "retest_streak"):
            if field in prior:
                setattr(goal, field, int(prior[field] or 0))
        if effects:
            await effects.save_mission(mission)
        logger.info(
            "goal-escalation: the escalation for '%s' never started — not "
            "counted (escalation_count=%d, retest_streak=%d); earlier findings kept",
            goal.description[:50],
            int(getattr(goal, "escalation_count", 0) or 0),
            int(getattr(goal, "retest_streak", 0) or 0),
        )
        return StepOutput(
            result={"stored": False, "escalation_unbooked": True},
            observations="goal-search: the escalation never started — not counted",
            context_updates={"mission": mission},
        )
    summary = str(step_input.context.get("escalation_summary", "") or "").strip()
    goal.search_findings = summary or "(escalation produced no summary)"
    goal.search_findings_source = "stuck-goal escalation"
    if effects:
        await effects.save_mission(mission)
    stored = bool(summary)
    return StepOutput(
        result={"stored": stored},
        observations=(
            f"goal-search: stored research summary ({len(goal.search_findings)} chars)"
            if stored
            else "goal-search: empty summary — sentinel stored"
        ),
        context_updates={"mission": mission},
    )
