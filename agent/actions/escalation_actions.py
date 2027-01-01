"""Escalation layer v1 — the shared mid-flow recovery primitive.

A deterministic pipeline step hit a wall (a failed validation check, a
rejected write, a broken setup). Instead of a hardcoded single fallback (the
devolution pattern: file_ops' self_correct → whole-file rewrite), the invoker
hands the failure to THIS flow: a bounded REACT loop (diagnose_issue's proven
memoryful-session + compound-menu shape) over a minimal, READ-ONLY tool menu —
read_file / run_command / propose_fix / web_search / consult_boss / conclude —
with a typed outcome that rejoins the invoker's normal progression:

    resolved → the invoker re-validates and continues as if its own step
               had succeeded
    deferred → the invoker takes its existing failure path (never a dead end)

Design rules (dev/archive/docs/ESCALATION_PRIMITIVE.md):
  - Block verdicts, not attempts: deferring honestly is a valid outcome;
    burning the budget appeasing an unfixable check is not.
  - Escalation writes nothing (operator ruling, 2026-08-11): propose_fix
    records an advisory body for the flow that owns the file; commands go
    through effects.run_command. No raw power.
  - Corrections (missing file, refused proposal) queue guidance and do NOT
    eat the turn budget — honest mistakes recover without pressure.
  - "resolved" needs evidence from the loop itself (action_conclude_escalation).

web_search tool (added v1.1): when the fix needs external knowledge (library/
API behavior, error semantics) the model dispatches the deep_search sub-flow —
a bounded reflect-and-refine web loop — and its synthesized findings fold back
into this session as one turn. Gated on mission web_research (+ ~/.exa_key).

v1 non-goals: consult menu entry, amended(restart) mode, adoption sites beyond
file_ops.self_correct.
"""

from __future__ import annotations

import logging

from agent.actions.web_search import web_research_enabled
from agent.llm_json import parse_llm_json
from agent.persistence.manager import output_path
from agent.models import StepInput, StepOutput
from agent.session_injections import queue as queue_injection
from agent.session_loop import correction, observe, run_tool, tool_budget, used
from agent.loader import load_prompt_text

logger = logging.getLogger(__name__)

# ONE budget number, kept in agreement across the constant, the instruction
# template, and escalate.cue's check_budget rule (the diagnose template's
# 8-vs-10 drift is the cautionary tale).
# The loop's limits live in flows/shared/escalate.cue (_escalate_budget,
# _escalate_correction_limit), enforced by its tool_loop_gate step; the
# seed states the budget from params.tool_budget (agent/session_loop.py).

# The session's persona: the head of its seed turn.
SYSTEM_PROMPT = load_prompt_text("personas/escalation_seed")

CONCLUDE_PROMPT = load_prompt_text("escalate/conclude")


async def _sized(step_input: StepInput, text: str, kind: str, label: str) -> str:
    """Output, evidence or findings WHOLE when they fit the session; else
    saved under .agent/outputs and shown as a line index to read from. It
    replaces 4,000-char head cuts that kept the start and lost the error at
    the end."""
    from agent.context_fit import output_view

    sid = str(step_input.context.get("escalation_session_id", "") or "session")
    turn = int(step_input.context.get("escalation_turn", 0) or 0)
    return await output_view(
        step_input.effects,
        (text or "").strip(),
        used=await used(step_input, "escalation_session_id"),
        save_path=output_path(f"escalation-{sid}-{turn}-{kind}.txt"),
        label=label,
    )


async def action_open_escalation_session(step_input: StepInput) -> StepOutput:
    """Open the memoryful escalation session and queue the seed (facts only:
    who escalated, what failed, what must become true, where to look).

    Inputs: invoking_flow, failure_evidence, expected_outcome,
            target_file_path (optional).
    Publishes: inference_session_id, escalation_session_id, escalation_turn,
               escalation_corrections.
    """
    effects = step_input.effects
    if not effects:
        return StepOutput.failed(
            "contract",
            "No effects interface — cannot start escalation",
            result={"session_started": False},
            context_updates={"escalation_started": False},
        )
    try:
        session_id = await effects.start_inference_session({"ttl_seconds": 600})
    except Exception as e:  # noqa: BLE001
        logger.error("Failed to start escalation session: %s", e)
        # escalation_started: False is the POSITIVE signal that no session
        # ever opened (FIX_LIST tier_20260924 §11.1) — the invoker un-books
        # an escalation that never ran. A crash later in the loop publishes
        # nothing, and stays booked.
        return StepOutput.failed(
            "action",
            f"Failed to start escalation session: {e}",
            result={"session_started": False},
            context_updates={"escalation_started": False},
        )

    inputs = step_input.inputs or {}
    parts: list[str] = [SYSTEM_PROMPT, ""]
    invoking = str(inputs.get("invoking_flow", "") or "a pipeline step")
    parts.append("## What failed")
    parts.append(f"The `{invoking}` step hit a deterministic failure:")
    parts.append("```")
    from agent.context_fit import estimate_tokens, output_view

    parts.append(
        await output_view(
            effects,
            str(inputs.get("failure_evidence", "") or "(no evidence provided)").strip(),
            used=estimate_tokens(SYSTEM_PROMPT),
            save_path=output_path(f"escalation-{session_id}-evidence.txt"),
            label="the failure evidence",
        )
    )
    parts.append("```")
    parts.append("")
    parts.append("## Expected outcome (conclude 'resolved' only when this holds)")
    parts.append(
        str(inputs.get("expected_outcome", "") or "The failure above no longer occurs.")
    )
    parts.append("")
    target = str(inputs.get("target_file_path", "") or "")
    if target:
        parts.append("## Focus")
        parts.append(f"The change under validation targets `{target}`.")
        parts.append("")
    # web_search availability. deep_search self-gates too, but announce it so the
    # model doesn't reach for a disabled tool in a hermetic mission (SWE).
    if await web_research_enabled(effects):
        parts.append(
            "You may use `web_search` for external knowledge (library/API "
            "behavior, error semantics) you cannot get from the repo."
        )
    else:
        parts.append("`web_search` is unavailable in this mission — rely on the repo.")
    parts.append("")
    budget = tool_budget(step_input)
    if budget:
        parts.append(f"You have up to {budget} tool actions.")

    updates: dict = {
        "inference_session_id": session_id,
        "escalation_session_id": session_id,
        "escalation_started": True,
        "escalation_turn": 0,
        "escalation_corrections": 0,
    }
    # Forced boss consult (operator, 2026-08-07): a stuck goal's third
    # escalation routes to the consult BEFORE the first tool action — two
    # self-recovery loops already failed, so the supervisor speaks first.
    # The consult prompt reads escalation_choice_arg (normally the model's
    # own question from the work menu); under force we synthesize the
    # question from the evidence the invoker passed.
    queue_injection(updates, step_input.context, "\n".join(parts))
    if step_input.params.get("force_consult", False):
        updates["escalation_choice_arg"] = (
            "This is a repeated escalation for the same failure — prior "
            "self-recovery attempts did not resolve it. Given the evidence "
            "above: is the premise of these repair attempts wrong, and what "
            "should the next concrete action be?"
        )
        logger.info(
            "Escalation session started for %s: %s (boss consult forced)",
            invoking,
            session_id,
        )
        return StepOutput(
            result={"session_started": True, "force_consult": True},
            observations=f"Escalation opened for {invoking} — boss consult forced",
            context_updates=updates,
        )
    logger.info("Escalation session started for %s: %s", invoking, session_id)
    return StepOutput(
        result={"session_started": True, "force_consult": False},
        observations=f"Escalation opened for {invoking}",
        context_updates=updates,
    )


def _correction(step_input: StepInput, msg: str) -> StepOutput:
    """A failed action (agent/session_loop.py)."""
    return correction(
        step_input, msg, corrections_key="escalation_corrections", label="escalation"
    )


def _observe(
    step_input: StepInput, message: str, extra: dict | None = None
) -> StepOutput:
    """An action that ran (agent/session_loop.py)."""
    return observe(
        step_input, message, turn_key="escalation_turn", label="escalation", extra=extra
    )


async def action_escalation_read(step_input: StepInput) -> StepOutput:
    """read_file tool: the named file — or one part of it, `path:<Symbol>`,
    `path:/pointer`, `path:<first>-<last>` — WHOLE when it fits the session,
    else the file's index to read a part from (agent/context_fit.py).

    Context: escalation_choice_arg (the path), counters.
    """
    from agent.context_fit import read_file_view

    ref = str(step_input.context.get("escalation_choice_arg", "") or "").strip()
    view, error = await read_file_view(
        step_input.effects, ref, used=await used(step_input, "escalation_session_id")
    )
    if error:
        return _correction(step_input, error)
    return _observe(step_input, view)


async def action_escalation_run(step_input: StepInput) -> StepOutput:
    """run_command tool: /bin/sh -c the command, inject exit code + output.

    Context: escalation_choice_arg (the command), counters.
    Publishes: escalation_last_exit — the latest command's exit code (None
    when it could not run), the evidence conclude's guard reads.
    """
    cmd = str(step_input.context.get("escalation_choice_arg", "") or "").strip()
    if not cmd:
        return _correction(step_input, "run_command needs a command argument.")
    sid = str(step_input.context.get("escalation_session_id", "") or "session")
    turn = int(step_input.context.get("escalation_turn", 0) or 0)
    text, rc, error = await run_tool(
        step_input.effects,
        cmd,
        used=await used(step_input, "escalation_session_id"),
        save_path=output_path(f"escalation-{sid}-{turn}-run.txt"),
    )
    if error:
        out = _correction(step_input, error)
        out.context_updates["escalation_last_exit"] = None
        return out
    return _observe(step_input, text, extra={"escalation_last_exit": rc})


async def action_escalation_propose(step_input: StepInput) -> StepOutput:
    """propose_fix tool: record the proposed file as ADVISORY ONLY.

    ESCALATION IS READ-ONLY (operator ruling, 2026-08-11). Escalation once
    wrote through guarded_write_file, and that is how a working 17-method
    engine.py became a 2-method stub: an escalation write emitted a body
    ending in "(rest of file unchanged)" and the guard accepted it at 24.2%
    retention — four points above its anti-gut floor, because that floor is a
    PER-WRITE ratio with no memory of the file's original shape. Later writes measured against the wreck and looked healthy.

    The threshold was not the real problem. A recovery loop that can write is a
    SECOND authoring path around the flows that own file edits, carrying none
    of their review, and it opened exactly the hole it was meant to patch. So
    the proposal is recorded and handed back; the owning flow decides.

    The work menu's propose_fix pick names the file; the next turn,
    draft_proposal, gives its text (operator, 2026-12-14: "split the menu and
    the file"). The pick owns the path: only the block for it is recorded
    (``block_for_path``). A proposal that is missing, cut at the server's
    window or abbreviated is refused as a correction rather than recorded,
    because an incomplete body is worse than no proposal: it reads as a
    complete file to whoever applies it. The ``code_author`` persona forbids
    placeholders; the check is the write path's own
    (``file_ops_actions.elision_marker``, case-insensitive).

    Context: inference_response (draft_proposal's reply), inference_truncated
             (that reply was cut), escalation_choice_arg (the picked path),
             escalation_proposals, counters.
    """
    from agent.actions.file_ops_actions import elision_marker
    from agent.markdown_fence import block_for_path

    raw = str(step_input.context.get("inference_response", "") or "")
    path = str(step_input.context.get("escalation_choice_arg", "") or "").strip()
    # A cut text is never read as the file (AGENT.md: truncated output is not
    # parsed); its unclosed fence would parse as a shorter file.
    if step_input.context.get("inference_truncated"):
        return _correction(
            step_input,
            f"your proposal for {path} was cut off before it was complete, so "
            "nothing was recorded. Propose the file again, or a smaller change.",
        )
    body, others = block_for_path(raw, path)
    if body is None:
        seen = f" (it had blocks for {', '.join(others[:4])})" if others else ""
        return _correction(
            step_input,
            f"propose_fix recorded nothing: your reply had no fenced code block "
            f"with the complete content of {path}{seen}.",
        )

    # A marker on a line the file already holds is its code (elision_marker),
    # so the file is read for a proposal that holds a marker.
    if elision_marker(body, ""):
        fc = await step_input.effects.read_file(path) if step_input.effects else None
        on_disk = (fc.content or "") if getattr(fc, "exists", False) else ""
        if marker := elision_marker(body, on_disk):
            return _correction(
                step_input,
                f"proposal for {path} is ABBREVIATED — it contains {marker!r}. "
                "A partial body is worse than none: whoever applies it cannot "
                "tell what you left out. Either propose the COMPLETE file, or "
                "propose a single named symbol and say which one.",
            )

    proposals = list(step_input.context.get("escalation_proposals", []) or [])
    proposals.append({"path": path, "content": body})
    # Queued into the session like every other observation. It used to be
    # only a log line, so the model's next turn heard nothing but the
    # runtime's "[... was accepted and executed.]" and could read its proposal
    # as applied. (It also overwrote the corrections COUNTER with a list,
    # which raised on the next proposal after any correction.)
    # Blocks for other files are not recorded: the pick names the file.
    unrecorded = (
        f" Your blocks for {', '.join(others[:4])} were not recorded: a "
        "proposal is for the one file you named, so choose propose_fix again "
        "for another file."
        if others
        else ""
    )
    out = _observe(
        step_input,
        f"Observation: recorded your proposal for {path} as ADVISORY "
        f"({len(body)} chars). Nothing was written — "
        "escalation is read-only, so the file is unchanged; the flow that "
        "owns it decides whether to apply it." + unrecorded,
        extra={"escalation_proposals": proposals},
    )
    out.result["proposed"] = [path]
    return out


async def action_conclude_escalation(step_input: StepInput) -> StepOutput:
    """One conclude turn in the session → {outcome, summary, key_change}.
    Fail-safe: an unparseable/withheld conclusion is DEFERRED — the invoker's
    failure path runs; we never fabricate a resolution.

    Guard: a "resolved" with no evidence from the loop is DEFERRED. Escalation
    writes nothing, so the outcome can only have come to hold through a
    command it ran: "resolved" needs the LATEST run_command to have exited 0
    (a check that passed, or a change a command made that nothing has
    contradicted since). The model's word is not enough: in tier_20261204-233840 it
    reported "I fixed them" twice for a file escalation never touched (its
    write_file replies had all been rejected), and each false resolution sent
    file_ops round its retry loop into a second escalation instead of on to
    diagnose, where the fix was finally made.

    Pending session injections (the last action's observation when the budget
    ran out, a rejected menu reply's note) are prepended to the conclude turn,
    so the model concludes on what actually happened.

    Context: escalation_session_id (required), escalation_last_exit,
             escalation_proposals (optional).
    Result: outcome ("resolved" | "deferred").
    Publishes: escalation_summary. Not files_changed: escalation changes no
    file, so the invoker keeps its own list and re-validates every file in it.
    """
    from agent.session_injections import consume as consume_injections

    effects = step_input.effects
    session_id = step_input.context.get(
        "escalation_session_id"
    ) or step_input.context.get("inference_session_id")
    prompt, injection_clears = consume_injections(step_input.context, CONCLUDE_PROMPT)
    outcome = "deferred"
    summary = ""
    try:
        # EFFORT 10 (2026-12-04, dev/effort_line/STEP_RECOMMENDATIONS.md): a
        # report of what the loop established; the invoker re-validates a
        # "resolved". Unset, it served the config's default_effort.
        res = await effects.session_inference(
            session_id, prompt, {"temperature": "t*0.2", "effort": 10}
        )
        text = getattr(res, "text", None) or str(res or "")
        parsed = parse_llm_json(text)
        if isinstance(parsed, dict) and parsed.get("outcome") in (
            "resolved",
            "deferred",
        ):
            outcome = parsed["outcome"]
            summary = str(parsed.get("summary", "") or "")
        else:
            summary = "conclusion unparseable — deferred (fail-safe)"
    except Exception as e:  # noqa: BLE001
        summary = f"conclude turn failed ({type(e).__name__}) — deferred"

    # A "resolved" the loop cannot back is deferred: the invoker's failure
    # path is the route that applies fixes (escalation proposes; the owning
    # flow decides). The invoker re-validates a "resolved" either way.
    guarded = False
    evidence = step_input.context.get("escalation_last_exit") == 0
    if outcome == "resolved" and not evidence:
        outcome, guarded = "deferred", True
        proposed = sorted(
            {
                str(p.get("path", ""))
                for p in step_input.context.get("escalation_proposals", []) or []
                if isinstance(p, dict) and p.get("path")
            }
        )
        note = (
            "deferred by the flow: the model concluded resolved, but escalation "
            "writes nothing and no command it ran showed the outcome holding"
        )
        if proposed:
            note += f"; fix proposed for {', '.join(proposed)}, not applied"
        summary = f"{summary} [{note}]".strip()

    return StepOutput(
        result={"outcome": outcome, "guarded": guarded},
        observations=f"escalation {outcome}: {summary[:140]}",
        context_updates={
            "escalation_summary": summary,
            **injection_clears,
        },
    )


async def action_escalation_fold_search(step_input: StepInput) -> StepOutput:
    """web_search fold-back: inject the deep_search research_summary into the
    escalation session as ONE turn.

    The deep_search sub-flow already ran its own bounded multi-query
    reflect-and-refine loop; here we only fold its synthesized findings so the
    next work turn (and the conclude turn) reason over them. Counts as one
    escalation turn regardless of how many web queries deep_search ran.

    Context: research_summary (from the sub-flow), counters.
    """
    summary = str(step_input.context.get("research_summary", "") or "").strip()
    if not summary:
        return _observe(
            step_input,
            "Observation (web_search): no usable findings returned — proceed from "
            "the code, or conclude.",
        )
    return _observe(
        step_input,
        "Observation (web_search findings):\n"
        + await _sized(step_input, summary, "web", "the findings"),
    )


async def action_escalation_fold_consult(step_input: StepInput) -> StepOutput:
    """consult_boss fold-back: inject the supervising boss model's direction
    into the escalation session as ONE turn.

    The do_consult step already ran the stateless boss completion (routed
    to the boss registry entry via config.model); here we only fold its
    text so the next work turn reasons over the direction. A failed or
    empty consult degrades to an observation — the loop never stalls on
    the supervisor being unreachable.

    Context: inference_response (the boss's reply), counters.
    """
    guidance = str(step_input.context.get("inference_response", "") or "").strip()
    if not guidance:
        return _observe(
            step_input,
            "Observation (consult_boss): the supervisor was unreachable or "
            "returned nothing — proceed on your own judgment, or conclude.",
        )
    return _observe(
        step_input,
        "Observation (supervisor direction):\n"
        + await _sized(step_input, guidance, "consult", "the direction"),
    )
