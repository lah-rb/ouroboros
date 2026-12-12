"""Bookkeeping for a memoryful tool loop — the escalation, router and
deep-search sessions.

A tool action that ran is a TURN; one that failed (a missing file, a
malformed argument) is a CORRECTION, queued back into the session so the
model recovers without spending its budget. Neither is counted against a
limit here: the loop's flow declares both numbers once and its
``_templates.tool_loop_gate`` step (flows/shared/templates.cue) routes every
lap to conclude when either is reached. The seed states the action budget to
the model from ``params.tool_budget``, the same value the gate reads.
"""

from __future__ import annotations

from typing import Any

from agent.effects.protocol import command_output
from agent.models import StepInput, StepOutput
from agent.session_injections import queue as queue_injection


def tool_budget(step_input: StepInput) -> int:
    """The loop's action budget as its flow declared it (0 when not passed)."""
    try:
        return int(step_input.params.get("tool_budget") or 0)
    except (TypeError, ValueError):
        return 0


async def used(step_input: StepInput, session_key: str) -> int:
    """What the loop's session (its id at `session_key`) holds -- the "used"
    side of the whole-if-it-fits rule (agent/context_fit.py) for everything
    the loop shows it."""
    from agent.context_fit import session_used

    return await session_used(
        step_input.effects, str(step_input.context.get(session_key, ""))
    )


async def run_tool(
    effects: Any, cmd: str, *, used: int, save_path: str, timeout: int = 30
) -> tuple[str, int | None, str]:
    """The run_command tool: ``/bin/sh -c cmd`` -> (observation, exit code,
    error). `error` is set, and the rest empty, when the command could not
    run. The output is shown WHOLE when it fits the session (`used`), else
    saved at `save_path` and shown as a line index to read from."""
    from agent.context_fit import output_view

    try:
        res = await effects.run_command(["/bin/sh", "-c", cmd], timeout=timeout)
    except Exception as e:  # noqa: BLE001
        return "", None, f"command failed to run: {e}"
    rc = getattr(res, "return_code", None)
    shown = await output_view(
        effects,
        command_output(res).strip(),
        used=used,
        save_path=save_path,
        label="the command output",
    )
    return f"Observation:\n$ {cmd}\n[exit {rc}]\n{shown}", rc, ""


def correction(
    step_input: StepInput, msg: str, *, corrections_key: str, label: str
) -> StepOutput:
    """Queue a correction and bump the corrections counter — NOT the turn
    budget (honest mistakes recover without pressure)."""
    corrections = int(step_input.context.get(corrections_key, 0) or 0) + 1
    updates: dict = {corrections_key: corrections}
    queue_injection(updates, step_input.context, f"Action failed — {msg}")
    return StepOutput(
        result={"action_ok": False},
        observations=f"{label} correction ({corrections}): {msg[:120]}",
        context_updates=updates,
    )


def observe(
    step_input: StepInput,
    message: str,
    *,
    turn_key: str,
    label: str,
    extra: dict | None = None,
) -> StepOutput:
    """Queue an observation and bump the turn count."""
    turn = int(step_input.context.get(turn_key, 0) or 0) + 1
    updates: dict = {turn_key: turn}
    if extra:
        updates.update(extra)
    queue_injection(updates, step_input.context, message)
    return StepOutput(
        result={"action_ok": True},
        observations=f"{label} turn {turn}",
        context_updates=updates,
    )
