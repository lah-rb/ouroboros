"""Interactive terminal actions — MCP-based PTY sessions.

Replaces the old terminal_actions.py. Uses the MCP terminal server for
all terminal interaction, supporting both shell commands and interactive
programs (games, REPLs, CLI tools that read from stdin).

Actions:
  - action_start_interactive_session: connect to MCP terminal, create PTY session
  - action_send_interaction: parse model's structured action, dispatch to MCP
  - action_close_interactive_session: close PTY session, produce transcript
  - action_close_terminal: close a command batch's PTY session, no transcript
  - action_execute_commands_batch_mcp: run a list of commands sequentially (for run_commands flow)
"""

from __future__ import annotations

import json
import logging

from agent.models import StepInput, StepOutput
from agent.loader import load_prompt_text

logger = logging.getLogger(__name__)

# RPC ceiling for send_input / read_output. The PTY settle's container-activity
# gate DEFERS the no-output backstop while a container is still working (a long
# --quiet download), up to CONTAINER_HARD_MAX_MS (~7min) server-side. This RPC
# timeout MUST exceed that ceiling or the client aborts the call mid-download
# (the original failure: settle deferred correctly, but the 60s RPC default cut
# it off). Local sessions return at their settle (~30s), so this is just an
# unused ceiling for them.
_INTERACT_RPC_TIMEOUT_S = 450.0


async def _send_input(
    effects, conn_id: str, session_id: str, text: str, *, settle_ms, timeout_ms
) -> dict:
    """send_input on the PTY server and wait for the response. The RPC
    timeout is the long ceiling above, or longer when the server is told to
    wait longer than that, so the client never gives up before the server."""
    try:
        server_wait_s = float(timeout_ms) / 1000
    except (TypeError, ValueError):
        server_wait_s = 0.0  # the server judges a malformed value itself
    return await effects.mcp_call_tool(
        conn_id,
        "send_input",
        {
            "session_id": session_id,
            "text": text,
            "await_response": True,
            "settle_ms": settle_ms,
            "timeout_ms": timeout_ms,
        },
        timeout=max(_INTERACT_RPC_TIMEOUT_S, server_wait_s + 30),
    )


# Operator persona — hoisted into the session CHARTER (sent once, turn 1) rather
# than re-rendered as a per-turn `role` section. The persona is invariant across
# turns, so re-prefilling its ~370 tokens on every one of a session's turns was
# ~11% of the run's total fresh prefill for no benefit (plan_interaction is 78% of
# fresh prefill; this scaffolding is invariant). In the charter it lives in the
# session KV from turn 1 and is never re-prefilled. Mirrors the established pattern
# in diagnosis_session_actions.SYSTEM_PROMPT (persona in the session seed, §7).
# The BUILD-vs-OBSERVE distinction here is canonical — the formerly-duplicate
# `## Rules` block in plan_interaction_rules.yaml was dropped; its one unique
# nuance ("deprecation warnings are not failures") is folded in below.
OPERATOR_PERSONA = load_prompt_text("personas/operator")

# The session's voice is a PARAMETER, not a constant. The operator persona
# frames the model as a tester — "do NOT modify, patch, or install the software
# under test", "if you see an error trace, read it and report it" — which is
# correct for every caller that existed when it was written and wrong for a
# consumer, who has no idea there is a thing "under test". Callers that pass
# nothing keep the operator verbatim.
_DEFAULT_SESSION_PERSONA = "personas/operator"


def _session_persona(name: str) -> str:
    """Persona text for a session, falling back to the operator on any miss."""
    ref = (name or "").strip() or _DEFAULT_SESSION_PERSONA
    if ref == _DEFAULT_SESSION_PERSONA:
        return OPERATOR_PERSONA
    try:
        return load_prompt_text(ref)
    except Exception:  # noqa: BLE001 — a bad persona ref must not kill the run
        logger.warning("Unknown session persona %r — using the operator", ref)
        return OPERATOR_PERSONA


# ── start_interactive_session ─────────────────────────────────────────


def _terminal_not_started(
    cause: str, conn_id: str = "", history: dict | None = None
) -> StepOutput:
    """The one result of a terminal that did not start. ``terminal_failure``
    is the typed signal the callers route on: nothing ran, so there is no
    output, no exit code and nothing to judge."""
    logger.error("The terminal did not start: %s", cause)
    return StepOutput(
        result={"session_started": False},
        observations=f"The terminal did not start: {cause}",
        context_updates={
            "mcp_connection_id": conn_id,
            "mcp_session_id": "",
            "inference_session_id": "",
            **(history or {}),
            "terminal_failure": cause,
        },
    )


async def action_start_interactive_session(step_input: StepInput) -> StepOutput:
    """Start a PTY session via the MCP terminal server.

    Also starts a memoryful inference session so the model retains
    context across plan → execute → evaluate turns.

    Params (with the launch and persona ones): transcript (default True;
    False for a command batch, run_commands, which keeps no per-turn history).

    Publishes: mcp_connection_id, mcp_session_id, inference_session_id,
               session_history (with a transcript), terminal_failure (why it did not start; ""
               when it did)
    """
    effects = step_input.effects
    params = step_input.params

    working_dir = params.get("working_directory") or "."
    env_vars = params.get("environment_vars")
    history: dict = {"session_history": []} if params.get("transcript", True) else {}

    if not effects:
        return _terminal_not_started("no effects interface", history=history)

    # Parse env_vars if string
    if isinstance(env_vars, str):
        try:
            env_vars = json.loads(env_vars)
        except (json.JSONDecodeError, ValueError):
            env_vars = None

    # Connect to the terminal MCP server (reuses existing connection)
    try:
        conn_id = await effects.mcp_connect("terminal")
    except Exception as e:
        return _terminal_not_started(
            f"no connection to the terminal server: {e}", history=history
        )

    # Create a PTY session. Activate the project's uv venv (if one exists) so the
    # program runs under the per-project interpreter — not whatever bare `python`
    # resolves to on the ambient PATH. The PTY merges these over its base env.
    pty_env: dict = dict(env_vars) if isinstance(env_vars, dict) else {}
    try:
        pty_env.update(effects.venv_env_overrides() or {})
    except Exception:  # noqa: BLE001 - activation is best-effort
        pass

    expected_prompt = params.get("expected_prompt", "")
    _persona_text = _session_persona(str(params.get("persona", "") or ""))
    try:
        create_args = {
            "working_directory": working_dir,
            "env": pty_env or None,
        }
        if expected_prompt:
            create_args["expected_prompt"] = expected_prompt
        result = await effects.mcp_call_tool(
            conn_id,
            "create_session",
            create_args,
        )
        session_id = result.get("session_id", "")
    except Exception as e:
        return _terminal_not_started(f"no PTY session: {e}", conn_id, history)
    if not session_id:
        return _terminal_not_started(
            f"the terminal server created no session: {result}", conn_id, history
        )

    # Start memoryful inference session
    inference_session_id = ""
    if hasattr(effects, "start_inference_session"):
        try:
            inference_session_id = await effects.start_inference_session(
                {"ttl_seconds": 300}
            )
        except Exception:
            inference_session_id = ""

    context_updates: dict = {
        "mcp_connection_id": conn_id,
        "mcp_session_id": session_id,
        "inference_session_id": inference_session_id,
        **history,
        "terminal_failure": "",
    }

    # Queue the operator persona + session charter (execution_persona) as a
    # session injection so the FIRST plan_interaction turn receives them prepended
    # to its prompt; runtime's _execute_turn_inference consumes session_injections
    # before its first inference call, after which they live in the session KV.
    # The persona is hoisted here (sent once) rather than re-rendered per turn —
    # the plan_interaction turn no longer carries a `role` section, so this is the
    # only place the model sees it. Both are invariant, so they cost prefill once
    # instead of every turn.
    # PRE-LAUNCH. A consumer has no shell — the menu offers only send_input and
    # close — so nothing can start the program the way an operator does. When a
    # launch_command is given it is run HERE, before the first turn, so the
    # consumer's opening view is the product's own first screen rather than a
    # prompt they have no way to use. Best-effort: a launch that fails leaves
    # the transcript showing why, which is itself the finding.
    launch_command = str(params.get("launch_command", "") or "").strip()
    if launch_command and session_id:
        try:
            launch_result = await _send_input(
                effects,
                conn_id,
                session_id,
                launch_command + "\n",
                settle_ms=1500,
                timeout_ms=30000,
            )
            context_updates["launch_command"] = launch_command
            context_updates["session_history"] = [
                {
                    "turn": 0,
                    "action": "launch",
                    "input": launch_command,
                    "output": launch_result.get("output", ""),
                    "status": launch_result.get("status", "error"),
                    "program_running": True,
                }
            ]
            logger.info("Pre-launched %r for session %s", launch_command, session_id)
        except Exception as e:  # noqa: BLE001 — the transcript records the failure
            logger.error("Pre-launch failed for %r: %s", launch_command, e)

    session_goal = params.get("session_goal", "")
    if isinstance(session_goal, str) and session_goal.strip() and inference_session_id:
        from agent.session_injections import queue as queue_injection

        seed = (
            f"{_persona_text}\n\n"
            f"---TEST CHARTER---\n{session_goal.strip()}\n---END CHARTER---"
        )
        queue_injection(context_updates, step_input.context, seed)
        logger.info(
            "Queued persona + session charter for inference session %s (%d chars)",
            inference_session_id,
            len(seed),
        )

    return StepOutput(
        result={
            "session_started": True,
            "session_id": session_id,
        },
        observations=f"Interactive session started: pty={session_id}"
        + (f" (memoryful: {inference_session_id})" if inference_session_id else ""),
        context_updates=context_updates,
    )


# ── send_interaction ──────────────────────────────────────────────────

# Above this many chars, a turn's FULL output is persisted to a workspace file
# (Guard G3) so the agent can grep it via its shell — the bytes survive even for
# one-shot commands the bounded prompt view can't reproduce. Under /tmp so it
# never pollutes the graded workspace.
_SAVE_OUTPUT_THRESHOLD = 4000


async def _save_full_output(effects, output: str, turn) -> str | None:
    """Persist a large turn's full output to /tmp/.ouro_out/t<turn>.log so the
    agent can `grep` it. Best-effort; returns the path or None."""
    if effects is None or not output or len(output) <= _SAVE_OUTPUT_THRESHOLD:
        return None
    path = f"/tmp/.ouro_out/t{turn}.log"
    try:
        await effects.write_file(path, output)
        return path
    except Exception:
        return None


# Identical (input, output) exchanges required before the next identical send
# is called stuck. Operator-set (2026-08-07): 5 — genuine circling, not the
# 2-3 repeats navigation legitimately needs.
_STUCK_IDENTICAL_RUNS = 4  # 4 identical priors → the 5th send trips
# Longest orbit period the cycle detector will look for. The live period-12
# replay orbit sets the floor; headroom above it, but bounded so the
# per-send sweep stays trivial. A period-N orbit needs
# N*_STUCK_IDENTICAL_RUNS turns of perfect periodicity before it can fire.
_ORBIT_MAX_PERIOD = 24

# NO SESSION TURN BUDGET — deliberate, and re-affirmed after a failure that
# looked like an argument for one (operator, 2026-08-21).
#
# The 90-turn cap that lived here until 08-21 was a WORK limit and truncated
# real work: it closed a quality-gate session on turn 90 of a ~92-turn game
# with the tester holding the weakness item at the last gate, and the gate
# then truthfully reported the endgame "untested". A cap that scales with
# nothing punishes the biggest worlds most.
#
# Removing it exposed a real hole — qwen3-next-coder orbited ONE session to
# 335 turns with zero goal progress and the arm could not be staged — but a
# turn count is the wrong instrument for it. A turn budget cannot tell an
# orbit from a large world; only the WALL can, and the wall already exists.
# The fix belongs in the tier runner's time-up path (hard kill after the
# grace period), not here. See agent/tier/runner.py.
#
# What closes a session from in here: _STUCK_IDENTICAL_RUNS byte-identical
# repeats, the period-N orbit check in action_send_interaction (the same bar
# for A-B-A-B and longer replay cycles), process_exited, and the model's own
# close. Beyond those, the tier runner's wall.

# A screen-orbit cycle detector (≤3 distinct screens over a 12-turn window,
# all previously seen → force-close) lived here for one day (58eb83c) and
# was REMOVED by operator verdict (2026-08-17): it closed a quality-gate
# exploration session mid-brief straight through close_session — bypassing
# the confirm_close gate entirely — on a `>`-only combat-screen orbit that
# the session might have walked out of. It was a band-aid for the lost-model
# orbit, and the real levers are upstream: charters that fit the session
# (6d07d92), the close question below, and the bounds listed above. Do
# not reintroduce a mid-session force-close without an operator decision.


async def action_send_interaction(step_input: StepInput) -> StepOutput:
    """Parse the model's structured interaction and dispatch to MCP.

    The model outputs a JSON action:
      {"action": "shell_command", "command": "python main.py"}
      {"action": "send_input", "text": "go north\\n"}
      {"action": "read_output"}
      {"action": "close", "reason": "goal achieved"}
      {"action": "relaunch"}   (the session's launch command, after an exit)
      {"action": "write_file", "path": "run.sh"}   (its text: compose_file's
          reply, the turn after the pick; written through effects.write_file)

    Dispatches to the appropriate MCP tool, appends to session_history.
    """
    effects = step_input.effects
    conn_id = step_input.context.get("mcp_connection_id", "")
    session_id = step_input.context.get("mcp_session_id", "")
    session_history = list(step_input.context.get("session_history", []))
    inference_response = step_input.context.get("inference_response", "")

    if not effects or not conn_id or not session_id:
        return StepOutput(
            result={"command_sent": False},
            observations="No effects, connection, or session",
            context_updates={
                "mcp_session_id": session_id,
                "session_history": session_history,
            },
        )

    # Extract the action. Runtime's menu_compound path already
    # published the chosen option key as `planned_action` and the arg
    # as `planned_action_arg` — prefer those (single source of truth
    # with the schema). Fall back to re-parsing the raw response for
    # cases where this action is called outside a menu_compound turn
    # (tests, legacy paths, read_output extras like settle_ms that
    # aren't modeled in the single-arg schema).
    #
    # Prior to this (pre-76d-round), the action unconditionally re-
    # parsed `inference_response` with its own `_parse_interaction_action`,
    # running a second parser in parallel with the runtime's menu_arg
    # extractor. Both parsers agreed by convention (schema arg.name
    # "command" matched hardcoded "command" here) but drift between
    # schema and this code would be silent. The static-analysis audit
    # flagged `planned_action` and `planned_action_arg` as published-
    # but-never-consumed, which is how we found this.
    planned_action = step_input.context.get("planned_action")
    planned_action_arg = step_input.context.get("planned_action_arg")

    action_data: dict | None = None
    if planned_action:
        action_data = {"choice": planned_action}
        if planned_action_arg is not None:
            # The arg is the option's declared `arg.name` from the schema —
            # "command", "text", "reason" or "path". Hydrate under every
            # name so the branch logic below (which reads by specific key)
            # finds the value regardless of which action fired. The branches
            # are mutually exclusive, so double-writing is safe.
            for arg_key in ("command", "text", "reason", "path"):
                action_data[arg_key] = planned_action_arg

    # Still may need to parse raw for read_output timing extras (settle_ms,
    # timeout_ms) that the schema doesn't model, or for test/legacy paths
    # where the runtime hasn't published these keys.
    if action_data is None:
        action_data = _parse_interaction_action(str(inference_response))

    if not action_data:
        return StepOutput(
            result={"command_sent": False, "parse_failed": True},
            observations=f"Could not parse interaction from: {str(inference_response)[:200]}",
            context_updates={
                "mcp_session_id": session_id,
                "session_history": session_history,
            },
        )

    action_type = action_data.get("choice", "")

    # ── Close action: signal session done ──────────────────────
    if action_type == "close":
        reason = action_data.get("reason", "session complete")
        return StepOutput(
            result={
                "command_sent": False,
                "session_done": True,
                "close_reason": reason,
            },
            observations=f"Model requested close: {reason}",
            context_updates={
                "mcp_session_id": session_id,
                "session_history": session_history,
            },
        )

    # Any action other than close answers a pending close question with
    # "keep going": the question is no longer pending, so the model's next
    # close is asked again (up to the backstop in action_confirm_close_gate).
    question_answered = (
        {"close_question_pending": False}
        if step_input.context.get("close_question_pending")
        else {}
    )

    # ── Read output: poll without sending ──────────────────────
    if action_type == "read_output":
        try:
            result = await effects.mcp_call_tool(
                conn_id,
                "read_output",
                {
                    "session_id": session_id,
                    # Settle / timeout defaults raised after 2d7 round —
                    # 10s timeout was tight for Python subprocesses doing
                    # post-IO work (YAML load, state serialization). A
                    # timed-out read was substituting the empty-output
                    # annotation into the transcript, the evaluator saw
                    # "no prompt detected" instead of the subsequent
                    # real output, and a correct fix was scored failing.
                    # 30s covers typical interpreter warm-up + world-load
                    # without impacting genuinely-hung detection (which
                    # needs multiple consecutive no-output reads, not a
                    # single short timeout).
                    "settle_ms": action_data.get("settle_ms", 750),
                    "timeout_ms": action_data.get("timeout_ms", 30000),
                },
                timeout=_INTERACT_RPC_TIMEOUT_S,
            )
        except Exception as e:
            logger.error("read_output failed: %s", e)
            result = {"output": f"ERROR: {e}", "status": "error"}

        entry = {
            "turn": len(session_history),
            "action": "read_output",
            "output": result.get("output", ""),
            "status": result.get("status", "error"),
        }

        # ── Prompt-aware annotation for read_output ──────────
        # 6c2 round — like send_input, use flow-profile metadata to
        # distinguish "program responded, no prompt tag" from
        # "nothing arrived in read window". read_output has no
        # command echo to hide behind, so empty output is common;
        # the question is whether the stream PROFILE suggests the
        # program is active (bytes arrived, just without a prompt
        # tag) vs genuinely idle.
        child_alive = result.get("interactive_child", False)
        prompt_found = result.get("prompt_detected", False)
        status = result.get("status", "error")
        settled_cleanly = result.get("settled_cleanly", False)
        total_bytes = result.get("total_bytes_received", 0)

        if settled_cleanly and entry["output"].strip():
            # Response complete with output — don't annotate, the
            # output speaks for itself. This is the 6c2 primary
            # failure case: the game DID respond, we DID capture
            # bytes, old logic annotated "no prompt detected" on
            # top.
            pass
        elif status == "no_new_output" and child_alive:
            # Buffer was empty the entire wait — nothing arrived.
            # Either we drained the response on the previous turn
            # (and the program is idle) or the program truly has
            # nothing to say. Signal-level annotation.
            entry["output"] = (
                "[signal: no bytes arrived during read window — "
                "the previous response may already be captured, or "
                "the program is idle without a prompt tag]"
            )
            logger.info(
                "Turn %d: no bytes arrived on read_output (total_bytes=%d)",
                entry["turn"],
                total_bytes,
            )
        elif (
            child_alive
            and not entry["output"].strip()
            and status in ("settled", "timeout")
        ):
            # Output arrived (or status is post-wait) but there is
            # no printable content after stripping. With
            # settled_cleanly False here (handled above), this is
            # the case where either output came in but stripped to
            # nothing, or timeout fired with output still in
            # flight.
            if total_bytes > 0 and not settled_cleanly:
                entry["output"] = (
                    "[signal: output still arriving at timeout "
                    "— program is producing but did not idle "
                    "within the read window]"
                )
            else:
                entry["output"] = (
                    "[signal: read window elapsed with no "
                    "capturable output — program state undetermined]"
                )
            logger.info(
                "Turn %d: read_output empty output " "(bytes=%d, clean=%s, status=%s)",
                entry["turn"],
                total_bytes,
                settled_cleanly,
                status,
            )

        entry["output_file"] = await _save_full_output(
            effects, entry.get("output", ""), entry["turn"]
        )
        session_history.append(entry)

        return StepOutput(
            result={
                "command_sent": True,
                "status": result.get("status", "error"),
                "process_exited": result.get("status") == "process_exited",
            },
            observations=f"Read output: status={result.get('status')}, "
            f"{len(result.get('output', ''))} chars",
            context_updates={
                "mcp_session_id": session_id,
                "session_history": session_history,
                **question_answered,
            },
        )

    # ── Send input or shell command ────────────────────────────
    # Both are line-oriented: the receiving program (shell, or an input()/
    # readline REPL) blocks until it sees the newline that terminates the line.
    # Guarantee one trailing newline rather than trusting the model — or the
    # response pipeline — to preserve it. (A dropped trailing \n was the
    # input-side "phantom": the program sat in read() forever, producing no
    # output, and the harness reported a hang that wasn't one. Root-fixed in
    # parse_llm_json; this is the belt-and-suspenders guarantee at the boundary.)
    #
    # A choice the framework does not carry out is a REFUSAL: nothing is sent,
    # the reason is recorded as the turn's output (so the model reads it on its
    # next plan turn), and the session goes on (result `refused`; both session
    # flows route it to the plan menu). Being a recorded turn, a refusal the
    # model keeps choosing meets the stuck detector like any repetition.
    refusal = ""
    # A write_file's text, from compose_file (None for every other action),
    # and the files its reply gave blocks for besides the picked one.
    content: str | None = None
    unwritten: list[str] = []
    if action_type == "shell_command":
        text = action_data.get("command", "")
        # apply_patch guard: `apply_patch` is a codex-harness verb, NOT a shell
        # command — in these containers it no-ops with "command not found",
        # silently leaving the file unchanged. The fsspec/astropy testers
        # burned turns "patching" via apply_patch heredocs that never applied,
        # then reported the unchanged file as a failure. Intercept it, don't
        # send it, and steer back to the tester's actual role: verify + report,
        # never edit. (Editing is a separate flow's job.)
        if text.strip().startswith("apply_patch"):
            refusal = (
                "apply_patch is not available in this environment and does "
                "nothing here — the file was NOT changed. You are verifying, "
                "not editing: do not attempt to modify files. Continue "
                "exercising the behavior and REPORT what you observe; a "
                "defect you find is reported, not fixed, in this session."
            )
        elif text and not text.endswith("\n"):
            text += "\n"
    elif action_type == "write_file":
        # The pick named the file; compose_file, the turn after it, gave its
        # text (inference_response). Nothing goes to the terminal: the file
        # is written through the effects (in the task container on the tb
        # and swe sessions).
        text = str(action_data.get("path") or "").strip()
        content, refusal, unwritten = _file_to_write(
            text,
            str(inference_response or ""),
            truncated=bool(step_input.context.get("inference_truncated")),
        )
    elif action_type == "relaunch":
        # The session's saved launch command, run again: how a session goes
        # on after the program has exited (a save -> quit -> relaunch -> load
        # check), in both session flows. Only after an exit: sent to a live
        # program, the command would be typed into its own input.
        launch = str(step_input.context.get("launch_command") or "").strip()
        if not launch:
            refusal = (
                "relaunch has nothing to run: no command has launched the "
                "program in this session yet."
            )
        elif _last_child_running(session_history):
            refusal = (
                "the program is still running, so relaunch did nothing: it "
                "starts the program again only after it has exited. Keep "
                "driving it with send_input."
            )
        # Recorded as the choice when refused, as the command when run.
        text = "relaunch" if refusal else launch + "\n"
    elif action_type == "send_input":
        # A text that is present but empty is a bare Enter — an empty line is
        # input a program can be waiting for (a "press Enter" prompt, an
        # empty-command check). Only a send with no text at all is empty.
        given = action_data.get("text")
        text = "" if given is None else str(given)
        if given is not None and not text.endswith("\n"):
            text += "\n"
    else:
        return StepOutput(
            result={"command_sent": False, "unknown_action": action_type},
            observations=f"Unknown action type: {action_type}",
            context_updates={
                "mcp_session_id": session_id,
                "session_history": session_history,
            },
        )

    if not text:
        return StepOutput(
            result={"command_sent": False},
            observations="Empty input text",
            context_updates={
                "mcp_session_id": session_id,
                "session_history": session_history,
            },
        )

    # ── Stuck detection: repeated input WITHOUT progress ───────────────
    # A bare duplicate-input check killed every post-prologue session on
    # hy3 (2026-08-07): navigation games legitimately repeat commands
    # ("go north" three times in a row walks Cave Mouth → Crossroads), and
    # the detector closed the session on the SECOND consecutive move —
    # "ended after step 2 of 10", thirty-plus times, immune to every
    # prompt fix because the persona never chose to stop. Stuck means
    # repetition with IDENTICAL output — no state change — and the operator
    # set the bar at FIVE (2026-08-07): the same input has already run
    # _STUCK_IDENTICAL_RUNS times producing byte-identical responses, and
    # the tester is sending it yet again. "At that point it really looks
    # like circling, not productive terminal time." Repeated input whose
    # output changes is progress; the orbit check below and the tier
    # runner's wall bound the rest.
    # What this turn sends, compared as _exchange compares a recorded turn.
    sent = (text.strip(), content or "")
    if len(session_history) >= _STUCK_IDENTICAL_RUNS:
        tail = session_history[-_STUCK_IDENTICAL_RUNS:]
        outputs = {(e.get("output", "") or "").strip() for e in tail}
        same_run = all(_exchange(e) == sent for e in tail) and len(outputs) == 1
        if text.strip() and same_run:
            return StepOutput(
                result={
                    "command_sent": False,
                    "stuck_detected": True,
                    "duplicate_input": text.strip(),
                },
                observations=(
                    f"Stuck: '{text.strip()[:60]}' repeated with identical "
                    f"output {_STUCK_IDENTICAL_RUNS} times — no state change"
                ),
                context_updates={
                    "mcp_session_id": session_id,
                    "session_history": session_history,
                },
            )

    # ── N-period orbits (A-B-A-B … up to full replay routes) ──────────
    # The single-input check above is period-1 only, and any longer cycle
    # slips it by construction: an alternation never yields
    # _STUCK_IDENTICAL_RUNS consecutive identical entries. Live, twice on
    # one model (qwen3-next-coder, 2026-08-21/22): a period-2 orbit
    # ({"python main.py", "look"} against a byte-identical broken boot, 324
    # turns) and then a PERIOD-12 one — relaunch, replay an entire
    # 11-move walkthrough route byte-for-byte, hit the same wall, relaunch
    # (186 turns; only the runner's wall kill ended it). The relaunch
    # anchors these loops: each reset re-runs a deterministic program from
    # a fresh boot, so the whole route repeats EXACTLY — which is also why
    # byte-identity is a fair bar for arbitrarily long periods. Same bar as
    # period-1, generalized (operator, 2026-08-22): every position of the
    # cycle must repeat with BYTE-IDENTICAL input AND output
    # _STUCK_IDENTICAL_RUNS times, and the send being planned must continue
    # the cycle. Varying output at any position is progress and never trips
    # (the combat case with moving HP counters that got the 58eb83c screen
    # detector removed — protected then, protected now). Fires on the
    # SMALLEST period first, so a 2-cycle is never reported as its own
    # multiple. Cost is bounded: ~_ORBIT_MAX_PERIOD string-compare sweeps
    # over at most _ORBIT_MAX_PERIOD*_STUCK_IDENTICAL_RUNS entries.
    _max_period = min(_ORBIT_MAX_PERIOD, len(session_history) // _STUCK_IDENTICAL_RUNS)
    for _period in range(2, _max_period + 1):
        _need = _period * _STUCK_IDENTICAL_RUNS
        if len(session_history) < _need:
            continue
        _tail = session_history[-_need:]
        _pairs = [(_exchange(e), (e.get("output", "") or "").strip()) for e in _tail]
        _periodic = all(
            _pairs[i] == _pairs[i + _period] for i in range(_need - _period)
        )
        _continues = sent == _pairs[-_period][0]
        _distinct_inputs = len({p_[0] for p_ in _pairs[:_period]}) > 1
        if _periodic and _continues and _distinct_inputs and text.strip():
            _cycle = " -> ".join(p_[0][0][:30] for p_ in _pairs[:_period])
            return StepOutput(
                result={
                    "command_sent": False,
                    "stuck_detected": True,
                    "duplicate_input": text.strip(),
                },
                observations=(
                    f"Stuck: period-{_period} orbit [{_cycle}] repeated "
                    f"{_STUCK_IDENTICAL_RUNS} times with byte-identical "
                    f"outputs — no state change"
                ),
                context_updates={
                    "mcp_session_id": session_id,
                    "session_history": session_history,
                },
            )

    if refusal:
        not_done = "not written" if action_type == "write_file" else "not run"
        session_history.append(
            {
                "turn": len(session_history),
                "action": action_type,
                "input": text.strip(),
                "output": f"[{not_done}: {refusal}]",
                "status": "refused",
                "child_running": _last_child_running(session_history),
            }
        )
        logger.info(
            "Turn %d: %s refused — %s", len(session_history) - 1, action_type, refusal
        )
        return StepOutput(
            result={"command_sent": False, "refused": True, "stuck_detected": False},
            observations=f"{action_type} refused: {refusal}",
            context_updates={
                "mcp_session_id": session_id,
                "session_history": session_history,
                **question_answered,
            },
        )

    if action_type == "write_file":
        return await _write_file_turn(
            effects,
            text,
            content or "",
            session_id,
            session_history,
            question_answered,
            unwritten=unwritten,
        )

    # ── Send via MCP ───────────────────────────────────────────
    # Shell commands and a relaunch need a longer settle — the child process
    # may take time to start producing output (e.g., Python interpreter init).
    default_settle = 1000 if action_type in ("shell_command", "relaunch") else 500
    try:
        result = await _send_input(
            effects,
            conn_id,
            session_id,
            text,
            settle_ms=action_data.get("settle_ms", default_settle),
            timeout_ms=action_data.get("timeout_ms", 30000),
        )
    except Exception as e:
        logger.error("send_input failed: %s", e)
        result = {"output": f"ERROR: {e}", "status": "error"}

    entry = {
        "turn": len(session_history),
        "action": action_type,
        "input": text.strip(),
        "output": result.get("output", ""),
        "status": result.get("status", "error"),
        # Whether a launched program (not the shell) still owns the terminal.
        # Recorded per turn so the close question can tell "resume by driving
        # the running program" from "resume by launching it again" without a
        # second round trip — sending the launch command to a LIVE program
        # would type it into the program's own stdin.
        "child_running": bool(result.get("interactive_child", False)),
    }
    if result.get("exit_code") is not None:
        entry["exit_code"] = result["exit_code"]

    # ── Prompt-aware annotation for send_input / shell_command ────
    #
    # 6c2 round — the PTY layer now publishes flow-profile metadata
    # (total_bytes_received, peak_rate_bps, idle_duration_s,
    # settled_cleanly). We use those to decide whether an ambiguous
    # "may be processing or waiting" annotation is warranted, rather
    # than inferring from the coarse {status, prompt_found} pair.
    #
    # The old logic fired the annotation when status was settled/
    # timeout/no_new_output AND prompt wasn't found AND output was
    # empty/echo-only. That conflated two distinct cases:
    #
    #   (a) Program responded with output that lacks a prompt tag at
    #       the tail — evaluator should see the response, not a
    #       pessimistic "no prompt detected" annotation layered on
    #       top of it.
    #   (b) Program produced no output at all in the wait window —
    #       genuinely ambiguous; annotation helps the reader
    #       understand what they're looking at.
    #
    # settled_cleanly distinguishes (a) from (b) directly: True →
    # we saw a burst-then-idle profile (response happened, maybe no
    # prompt tag); False → either no burst observed or program still
    # producing at timeout. Only case (b) deserves the ambiguous
    # annotation. Case (a) gets a softer note if the output lacks a
    # prompt tag, because the evaluator still benefits from knowing
    # the interaction state is undetermined — but the note no longer
    # asserts the program "may still be processing" when we have
    # direct evidence it produced a response and went idle.
    child_alive = result.get("interactive_child", False)
    prompt_found = result.get("prompt_detected", False)
    status = result.get("status", "error")
    settled_cleanly = result.get("settled_cleanly", False)
    total_bytes = result.get("total_bytes_received", 0)

    if (
        child_alive
        and status in ("settled", "timeout", "no_new_output")
        and not prompt_found
    ):
        output_content = entry["output"].strip()

        if action_type == "shell_command":
            # The PTY echoes the command text. If the output is just
            # the echo (roughly command length + shell prompt chars),
            # the program hasn't produced meaningful output yet.
            cmd_echo_threshold = len(text.strip()) + 20
            if len(output_content) <= cmd_echo_threshold:
                entry["output"] = (
                    output_content
                    + "\n[process started — output settled but no prompt detected; "
                    "program may still be initializing or waiting for input]"
                ).strip()
                logger.info(
                    "Turn %d: interactive child running after shell_command "
                    "(no prompt detected, output is echo-only)",
                    entry["turn"],
                )
        elif action_type == "send_input":
            # 6c2 — three cases to distinguish:
            #   (1) settled_cleanly AND output present → program
            #       responded, no prompt tag. Leave the output
            #       alone; evaluator reads the response directly.
            #   (2) settled_cleanly AND output empty (rare — implies
            #       a burst that drained to whitespace after
            #       stripping). Note it as "responded without
            #       capturable output" rather than "may be
            #       processing".
            #   (3) NOT settled_cleanly AND output empty → truly
            #       ambiguous. Kept the original annotation phrasing
            #       but tag it so the evaluator knows this is a
            #       signal-level observation, not a claim about
            #       program state.
            if settled_cleanly and output_content:
                # Case (1) — no annotation needed. Response is the
                # output.
                pass
            elif settled_cleanly and not output_content:
                # Case (2) — response completed with no printable
                # content. Unusual but possible (e.g., program
                # consumed input, did work, returned to its read
                # without printing). Still a valid "responded"
                # state; don't imply ongoing processing.
                entry["output"] = (
                    "[response complete — program produced no "
                    "printable output for this input and is idle]"
                )
                logger.info(
                    "Turn %d: clean-settle with empty output after "
                    "send_input (%d bytes received)",
                    entry["turn"],
                    total_bytes,
                )
            elif not output_content:
                # Case (3) — no clean settle AND no output. True
                # ambiguity. The annotation describes what the
                # signal looked like, not what the program is
                # doing.
                if total_bytes == 0:
                    entry["output"] = (
                        "[signal: no bytes arrived during read window "
                        "— program may have consumed input silently, "
                        "or is genuinely idle without a prompt tag]"
                    )
                else:
                    # Bytes arrived but never went idle for the
                    # settle window — program still producing when
                    # timeout hit.
                    entry["output"] = (
                        "[signal: output still arriving at timeout "
                        "— program is producing but did not idle "
                        "within the read window]"
                    )
                logger.info(
                    "Turn %d: ambiguous signal after send_input "
                    "(bytes=%d, clean=%s, status=%s)",
                    entry["turn"],
                    total_bytes,
                    settled_cleanly,
                    status,
                )

    entry["output_file"] = await _save_full_output(
        effects, entry.get("output", ""), entry["turn"]
    )
    session_history.append(entry)

    context_updates = {
        "mcp_session_id": session_id,
        "session_history": session_history,
        **question_answered,
    }
    # Remember the session's first shell command — it launched the
    # program. The close question names it as the command that starts the
    # program again, and quality_gate's finding probes replay it.
    if action_type == "shell_command" and not step_input.context.get("launch_command"):
        context_updates["launch_command"] = text.strip()

    return StepOutput(
        result={
            "command_sent": True,
            "status": result.get("status", "error"),
            "process_exited": result.get("status") == "process_exited",
            "stuck_detected": False,
        },
        observations=f"Turn {entry['turn']}: {action_type} → "
        f"status={result.get('status')}, {len(result.get('output', ''))} chars",
        context_updates=context_updates,
    )


def _exchange(entry: dict) -> tuple[str, str]:
    """What a recorded turn sent, for the repetition checks: its input, and a
    write_file's text beside its path (the same path written with other text
    is progress, not a repeat)."""
    return ((entry.get("input", "") or "").strip(), entry.get("content") or "")


def _file_to_write(
    path: str, raw: str, *, truncated: bool
) -> tuple[str | None, str, list[str]]:
    """The text compose_file gave for the file a write_file pick named, or
    why nothing is written: ``(content, "", others)`` or ``(None, reason,
    others)``, ``others`` the files the reply gave blocks for besides it.

    The pick owns the path (``block_for_path``): an unmarked fence is the
    picked file's, a block for another file is not, prose is never a file.
    A text cut at the server's window is never written (AGENT.md: truncated
    output is not parsed): its unclosed fence would parse as a shorter file.
    """
    from agent.markdown_fence import block_for_path

    if truncated:
        reason = (
            f"your content for {path} was cut off before it was complete, so "
            "nothing was written."
        )
        return None, reason, []
    body, others = block_for_path(raw, path)
    if body is None:
        seen = f" (it had blocks for {', '.join(others[:4])})" if others else ""
        reason = (
            "your reply after choosing write_file had no fenced code block with "
            f"the content of {path}{seen}, so nothing was written."
        )
        return None, reason, others
    return body, "", others


async def _write_file_turn(
    effects,
    path: str,
    content: str,
    session_id: str,
    session_history: list,
    question_answered: dict,
    *,
    unwritten: list[str],
) -> StepOutput:
    """Write a write_file pick's text through the effects (the task container
    on the tb and swe sessions) and record it as the session's turn: the path
    as its input, the text beside it (the transcript shows what was written,
    as it showed a heredoc's), the write's outcome as its output. The
    terminal is not touched, so whether a program owns it carries over."""
    try:
        written = await effects.write_file(path, content)
        ok, error = bool(written.success), str(written.error or "")
        size = int(written.bytes_written or 0)
    except Exception as e:  # noqa: BLE001 — recorded as the turn's outcome
        logger.error("write_file failed: %s", e)
        ok, error, size = False, f"{type(e).__name__}: {e}", 0
    if ok:
        output = f"[wrote {size} bytes to {path}]"
        if unwritten:
            output += (
                f" [not written: your blocks for {', '.join(unwritten[:4])}; "
                "write_file writes the one file you named]"
            )
    else:
        output = f"[not written: {error or 'the write failed'}]"
    entry = {
        "turn": len(session_history),
        "action": "write_file",
        "input": path,
        "content": content,
        "output": output,
        "status": "written" if ok else "error",
        "child_running": _last_child_running(session_history),
    }
    session_history.append(entry)
    logger.info("Turn %d: write_file %s — %s", entry["turn"], path, output)
    return StepOutput(
        result={
            "command_sent": True,
            "status": entry["status"],
            "process_exited": False,
            "stuck_detected": False,
        },
        observations=f"Turn {entry['turn']}: write_file {path} → {entry['status']}",
        context_updates={
            "mcp_session_id": session_id,
            "session_history": session_history,
            **question_answered,
        },
    )


def _parse_interaction_action(raw: str) -> dict | None:
    """Extract a structured interaction action from model response.

    Expects the Step C menu_compound schema: ``{"choice": "...", ...}``
    where ``choice`` is the option key (``shell_command``, ``send_input``,
    ``close``) and the sibling key is the option's argument
    (``command``, ``text``, ``reason``).

    Uses parse_llm_json for robustness against malformed LLM output
    (trailing commas, missing quotes, incomplete objects, thinking preamble).
    Returns None if no valid action can be extracted — the caller
    handles retries or session close.
    """
    from agent.llm_json import parse_llm_json

    obj = parse_llm_json(raw)
    if isinstance(obj, dict) and "choice" in obj:
        return obj
    return None


# ── close_interactive_session ─────────────────────────────────────────


async def action_close_terminal(step_input: StepInput) -> StepOutput:
    """Close the step's PTY session and, unless params.keep_inference_session
    asks for it to be kept, end its inference session.

    run_commands closes a command batch with it. It returns no output of its
    own: execute_commands_batch wrote the batch's, and is its one writer.

    Result: total_turns (what the server counted; 0 when there was no
    terminal to close or it did not answer).
    """
    effects = step_input.effects
    conn_id = step_input.context.get("mcp_connection_id", "")
    session_id = step_input.context.get("mcp_session_id", "")
    inference_session_id = step_input.context.get("inference_session_id", "")

    turns = 0
    if effects and conn_id and session_id:
        try:
            closed = await effects.mcp_call_tool(
                conn_id, "close_session", {"session_id": session_id}
            )
            turns = closed.get("total_turns", 0)
        except Exception as e:
            logger.warning("Failed to close PTY session: %s", e)

    # End inference session ONLY if not keeping it for caller evaluation
    if (
        not step_input.params.get("keep_inference_session", False)
        and effects
        and inference_session_id
        and hasattr(effects, "end_inference_session")
    ):
        try:
            await effects.end_inference_session(inference_session_id)
        except Exception:
            pass
    return StepOutput(
        result={"session_closed": True, "total_turns": turns},
        observations=f"Terminal closed: {turns} turns",
    )


async def action_close_interactive_session(step_input: StepInput) -> StepOutput:
    """Close the PTY session, optionally preserving the inference session.

    When params.keep_inference_session is True, the inference session
    is left alive so the calling flow can run evaluation inside the
    same KV cache context. The caller must end the session explicitly
    via action_end_inference_session.

    Publishes: terminal_output, terminal_status, session_summary,
               inference_session_id (when kept alive)
    """
    inference_session_id = step_input.context.get("inference_session_id", "")
    session_history = step_input.context.get("session_history", [])
    session_summary = step_input.context.get("session_summary", "")
    keep_inference = step_input.params.get("keep_inference_session", False)
    closed = await action_close_terminal(step_input)
    total_turns = closed.result["total_turns"]

    # Build terminal output transcript from session history
    transcript_parts = []
    for entry in session_history:
        if isinstance(entry, dict):
            turn = entry.get("turn", "?")
            action = entry.get("action", "?")
            inp = entry.get("input", "")
            output = entry.get("output", "")
            transcript_parts.append(f"[Turn {turn}] ({action})")
            if inp:
                transcript_parts.append(f"  > {inp}")
            # A write_file turn's text: what was written, as a heredoc's
            # command showed it.
            if entry.get("content") is not None:
                transcript_parts.append(entry["content"])
            if output:
                transcript_parts.append(output)
    terminal_output = "\n".join(transcript_parts) if transcript_parts else ""

    terminal_status = f"{total_turns} turns"

    summary = session_summary or f"Terminal session completed: {total_turns} turns"

    context_out = {
        "terminal_output": terminal_output,
        "terminal_status": terminal_status,
        "session_summary": summary,
    }

    # Pass the inference session ID back so the caller can evaluate
    # inside the same KV cache context.
    if keep_inference and inference_session_id:
        context_out["inference_session_id"] = inference_session_id

    return StepOutput(
        result={
            "session_closed": True,
            "total_turns": total_turns,
        },
        observations=summary,
        context_updates=context_out,
    )


# ── execute_commands_batch_mcp ────────────────────────────────────────


async def action_execute_commands_batch_mcp(step_input: StepInput) -> StepOutput:
    """Execute a list of commands sequentially via MCP terminal.

    Drop-in replacement for the old execute_commands_batch. Used by
    the run_commands flow for deterministic command execution.

    Params:
        commands: list of shell command strings
        stop_on_error: if true, stop on first non-zero exit code (default true)
        command_timeout: per-command timeout in seconds (default 30)

    Publishes: terminal_output, exit_codes, all_passed
    """
    effects = step_input.effects
    conn_id = step_input.context.get("mcp_connection_id", "")
    session_id = step_input.context.get("mcp_session_id", "")
    commands = step_input.params.get("commands", [])
    stop_on_error = step_input.params.get("stop_on_error", True)
    timeout_ms = int(step_input.params.get("command_timeout", 30)) * 1000

    if not effects or not conn_id or not session_id:
        return StepOutput(
            result={"command_sent": False},
            observations="No effects, connection, or session",
            context_updates={
                "terminal_output": "",
                "exit_codes": [],
                "all_passed": False,
            },
        )

    # Normalize commands
    if isinstance(commands, str):
        commands = [commands]
    if not isinstance(commands, list):
        commands = [str(commands)]

    output_parts = []
    exit_codes = []
    all_passed = True
    # Whether an interactive program owned the terminal when the NEXT
    # command was sent — decides the transcript framing below.
    child_running = False

    for cmd in commands:
        cmd = str(cmd).strip()
        if not cmd:
            continue

        try:
            result = await _send_input(
                effects,
                conn_id,
                session_id,
                cmd + "\n",
                settle_ms=500,
                timeout_ms=timeout_ms,
            )

            output = result.get("output", "")
            status = result.get("status", "error")
            exit_code = result.get("exit_code")

            # FRAME FAITHFULLY (2026-08-18). This transcript is EVIDENCE:
            # the quality gate's probe judge reads it to decide whether a
            # claimed defect is real, and its rubric treats a shell-executed
            # line as proof the program was not running. The old
            # unconditional `$ {cmd}` prefix fabricated exactly that signal
            # for input typed INTO a running program — a live probe typed
            # `help` into the game, the game answered with its full command
            # list, and the judge still confirmed "help does not work"
            # because the transcript said `$ help`. `$` is only true when
            # the SHELL executed the line; input consumed by a running
            # child renders bare, composing with the program's own echoed
            # prompt in the captured output.
            output_parts.append(f"$ {cmd}" if not child_running else cmd)
            output_parts.append(output if output else "(no output)")
            child_running = bool(result.get("interactive_child", False))

            # For shell commands, try to detect exit code from status
            # If process exited, use the exit_code. Otherwise assume
            # success if settled, failure if timeout/error.
            if exit_code is not None:
                exit_codes.append(exit_code)
                if exit_code != 0:
                    all_passed = False
            elif status == "settled":
                exit_codes.append(0)
            else:
                exit_codes.append(-1)
                all_passed = False

            if not all_passed and stop_on_error:
                output_parts.append(f"(stopping — status: {status})")
                break

        except Exception as e:
            output_parts.append(f"$ {cmd}")
            output_parts.append(f"ERROR: {e}")
            exit_codes.append(-1)
            all_passed = False
            if stop_on_error:
                break

    terminal_output = "\n".join(output_parts)

    return StepOutput(
        result={
            "command_sent": True,
            "all_passed": all_passed,
        },
        observations=f"Executed {len(exit_codes)} commands, all_passed={all_passed}",
        context_updates={
            "mcp_session_id": session_id,
            "terminal_output": terminal_output,
            "exit_codes": exit_codes,
            "all_passed": all_passed,
        },
    )


# ── end_inference_session ────────────────────────────────────────────


async def action_end_inference_session(step_input: StepInput) -> StepOutput:
    """End a memoryful inference session, releasing its seat.

    Used by interact after evaluation completes inside the session that
    was kept alive by run_session's close_session step.

    Safe to call when no session exists (no-ops gracefully).
    """
    effects = step_input.effects
    session_id = step_input.context.get("inference_session_id", "")

    if not effects or not session_id:
        return StepOutput(
            result={"session_ended": False},
            observations="No inference session to end",
        )

    if not hasattr(effects, "end_inference_session"):
        return StepOutput(
            result={"session_ended": False},
            observations="Effects interface lacks end_inference_session",
        )

    try:
        await effects.end_inference_session(session_id)
        # Clear the ambient inference_session_id so DOWNSTREAM inference steps
        # don't route through the now-dead session. inference_session_id is on
        # the ambient-context whitelist (agent.models.AMBIENT_CONTEXT_KEYS), so it
        # flows into every later step automatically; without this, the quality
        # gate's `summarize` step (which runs right after end_ux_session) was
        # inheriting the released UX session and getting an instant empty
        # response (tokens_out=0), routing the gate to pass_empty and producing
        # NO findings — silently neutering the whole gate verdict.
        return StepOutput(
            result={"session_ended": True},
            observations=f"Inference session {session_id} ended",
            context_updates={"inference_session_id": ""},
        )
    except Exception as e:
        logger.warning("Failed to end inference session %s: %s", session_id, e)
        return StepOutput(
            result={"session_ended": False},
            observations=f"Failed to end session: {e}",
            context_updates={"inference_session_id": ""},
        )


# ══════════════════════════════════════════════════════════════════════
# Close confirmation — one question per close, answered in the plan menu
# ══════════════════════════════════════════════════════════════════════


# The backstop: the most close questions one session is asked. Past it, a
# close or a program exit ends the session without a question. The count
# belongs to the session, not to a program run, and is never reset, so it
# bounds the questions. A close that answers a question costs nothing, so a
# finished session spends one question and a save → quit → relaunch → load
# arc spends two (one at the exit, one at the final close).
_MAX_CLOSE_QUESTIONS = 2

CLOSE_QUESTION_PROMPT = load_prompt_text("run_in_terminal/close_notice")


def _last_child_running(session_history: list) -> bool:
    """Was an interactive program still on the terminal at the last turn?

    Read from the session's own history rather than probed live: the MCP
    result already carries it (``interactive_child`` in the terminal
    server's response), and re-probing from here would need another round
    trip to answer a question we were just told the answer to.
    """
    for entry in reversed(session_history or []):
        if not isinstance(entry, dict):
            continue
        if "child_running" in entry:
            return bool(entry.get("child_running"))
        status = str(entry.get("status", "") or "")
        if status == "process_exited":
            return False
        if status:
            # Any other completed turn without an explicit flag: fall back
            # to "still running", the pre-existing assumption.
            return True
    return False


def _render_close_question(
    child_running: bool,
    launch_command: str,
    close_reason: str,
    voluntary: bool,
) -> str:
    """Substitute the question by literal token replacement (never str.format:
    the prompt text is free prose and one brace would KeyError at runtime,
    the same trap author_test's renderer documents).

    ``voluntary`` tells the gate's two entry paths apart, and the wording
    does too. On the model's own `close` the arg is its close reason; on the
    exit path planned_action_arg is stale, the previous send_input's text
    (a live question once told a model its close reason was "attack").
    """
    if child_running:
        state_line = "The program is still RUNNING and waiting for your input."
        resume_line = "Continue driving it with send_input, exactly as you have been."
    else:
        state_line = "The program has EXITED."
        resume_line = (
            f"Start it again with relaunch, which runs `{launch_command}` again."
            if launch_command
            else "Start it again with the shell_command you launched it with."
        )
    if voluntary:
        reason = (close_reason or "").strip()
        entry_line = "You chose to close this session. " + (
            f'Your stated reason was: "{reason[:200]}"'
            if reason
            else "You gave no reason."
        )
    else:
        entry_line = "The program run ended, which would normally end this session too."
    text = CLOSE_QUESTION_PROMPT
    for token, value in {
        "{state_line}": state_line,
        "{resume_line}": resume_line,
        "{entry_line}": entry_line,
    }.items():
        text = text.replace(token, value)
    return text


async def action_confirm_close_gate(step_input: StepInput) -> StepOutput:
    """Ask once whether the model wants to end the session; otherwise end it.

    Reached when the model chooses ``close`` and when the program run ends
    (``session_done`` / ``process_exited`` from send_interaction). In order:

    - A question is pending (``close_question_pending``: set here when the
      question is queued, cleared by action_send_interaction on any other
      action). This close is the model's answer, so the session ends now.
      It does not count against the backstop.
    - ``close_questions`` has reached _MAX_CLOSE_QUESTIONS: the session ends
      without a question.
    - Otherwise the question is queued into the next plan turn (through
      session_injections, no extra inference), the count goes up by one,
      the flag is set, and the flow returns to the plan menu.

    The model answers with the plan menu's own options: ``close`` ends the
    session; any other action keeps it going (send_input to a program that
    is still running, or the launch command the question names when it has
    exited). There is no second menu: one tried in 2026-08 (ask_resume) got
    2 of 3 answers back in plan vocabulary, unparseable, and those "keep
    testing" answers fell through to close_session. Two menu shapes in one
    session and the model answers in the dominant one.

    WORDING HAZARD the question must carry: the runtime auto-injects
    "[Your previous selection of 'close' ... was accepted and executed.]"
    on every menu turn. The question is queued behind it and must LEAD by
    contradicting it: "The session has NOT closed yet."

    Context: session_history, close_questions, close_question_pending,
    inference_session_id, launch_command, planned_action, planned_action_arg.
    Result: question_asked, answered, child_running.
    Publishes: close_questions, close_question_pending.
    """
    from agent.session_injections import queue as queue_injection

    ctx = step_input.context
    asked = int(ctx.get("close_questions", 0) or 0)
    child_running = _last_child_running(list(ctx.get("session_history") or []))

    # Each decision is LOGGED, not only observed: step observations do not
    # reach the run log, and "never asked" must not read like "asked and
    # declined" (this step's predecessor sat dead for 5,162 interactions
    # that way).
    if ctx.get("close_question_pending") is True:
        logger.info(
            "confirm_close: the close answers the question (%d asked) — ending "
            "the session",
            asked,
        )
        return StepOutput(
            result={
                "question_asked": False,
                "answered": True,
                "child_running": child_running,
            },
            observations="confirm_close: the close answers the question — closing",
            context_updates={"close_question_pending": False},
        )
    if asked >= _MAX_CLOSE_QUESTIONS:
        logger.info(
            "confirm_close: backstop reached (%d/%d asked) — ending the session "
            "without a question",
            asked,
            _MAX_CLOSE_QUESTIONS,
        )
        return StepOutput(
            result={
                "question_asked": False,
                "answered": False,
                "child_running": child_running,
            },
            observations=f"confirm_close: {asked} questions already asked — closing",
        )

    # planned_action tells the entry paths apart: "close" is the model's own
    # choice (its arg is a real close reason); anything else means the
    # program run ended and the arg is the PREVIOUS turn's input.
    voluntary = str(ctx.get("planned_action", "") or "") == "close"
    question = _render_close_question(
        child_running,
        str(ctx.get("launch_command", "") or "").strip(),
        str(ctx.get("planned_action_arg", "") or "") if voluntary else "",
        voluntary,
    )
    updates: dict = {"close_questions": asked + 1, "close_question_pending": True}
    queue_injection(updates, ctx, question)
    logger.info(
        "confirm_close: question %d/%d queued, program %s — returning to the "
        "plan menu",
        asked + 1,
        _MAX_CLOSE_QUESTIONS,
        "running" if child_running else "exited",
    )
    return StepOutput(
        result={
            "question_asked": True,
            "answered": False,
            "child_running": child_running,
        },
        observations=(
            f"confirm_close: question {asked + 1} queued "
            f"(program {'running' if child_running else 'exited'})"
        ),
        context_updates=updates,
    )


# ══════════════════════════════════════════════════════════════════════
# Transient-file flush — behavioral test isolation
# ══════════════════════════════════════════════════════════════════════


async def action_note_lost_ux_assessment(step_input: StepInput) -> StepOutput:
    """An assessment that was lost says so, instead of vanishing.

    FIX_LIST tier_20260924 §6.2. The quality gate's summary includes the UX
    session's assessment only `when` it is non-empty, so a lost one — the
    assessment turn refused at the window, no free seat — simply dropped out
    and the gate's verdict was formed without its UX half, with nothing
    saying so. The same rule as the curator's: a gate must not read "nothing
    was checked" as "nothing was wrong".

    Context: ux_session_assessment, inference_error.
    Publishes: ux_session_assessment (only when it was empty).
    """
    ctx = step_input.context
    if str(ctx.get("ux_session_assessment", "") or "").strip():
        return StepOutput(
            result={"assessment_lost": False},
            observations="UX assessment present",
        )
    reason = (
        str(ctx.get("inference_error", "") or "").strip()
        or "the assessment turn returned nothing"
    )
    logger.warning("quality gate: UX assessment LOST — %s", reason[:200])
    return StepOutput(
        result={"assessment_lost": True},
        observations=f"UX assessment lost: {reason[:120]}",
        context_updates={
            "ux_session_assessment": (
                f"(The UX session ran, but its assessment was lost: {reason}. "
                f"The UX half of this gate was NOT judged — its absence is not "
                f"a clean session.)"
            )
        },
    )


_NO_TURNS = "the session produced no turns"


async def action_note_empty_session(step_input: StepInput) -> StepOutput:
    """The play session ended with no turn played: the evaluation fails, and
    says so, without asking the evaluator.

    ``no_turns`` rides the report (DirectiveReport.no_turns), which books the
    round as an attempt. It is not a lost verdict, which the sweep
    retests as it was: a session that cannot start would be replayed without
    limit.

    Context: subflow_error (why, when the session raised).
    Publishes: headline, summary, no_turns.
    """
    raised = str(step_input.context.get("subflow_error") or "")
    why = f" (the session failed: {raised})" if raised else ""
    logger.warning("%s: %s%s", step_input.meta.flow_name, _NO_TURNS, why)
    return StepOutput(
        observations=_NO_TURNS,
        context_updates={
            "headline": _NO_TURNS,
            "summary": (
                f"The evaluation failed: {_NO_TURNS}{why}. Nothing was played, so "
                f"nothing about the goal was observed."
            ),
            "no_turns": True,
        },
    )


async def action_note_gate_without_terminal(step_input: StepInput) -> StepOutput:
    """A gate had no terminal to run the program in: it ends without a
    verdict, and its cause parks the mission.

    Context: terminal_failure. Params: command (the program's launch).
    Publishes: gate_failure_reason.
    """
    cause = (
        f"its terminal did not start: {step_input.context['terminal_failure']}. "
        f"Program: `{step_input.params['command']}`. Nothing was run, so nothing "
        "was judged. `mission resume` runs the gate again."
    )
    return StepOutput(
        observations=f"{step_input.meta.flow_name}: {cause}",
        context_updates={"gate_failure_reason": cause},
    )


async def action_probe_eval_context(step_input: StepInput) -> StepOutput:
    """Choose the evaluation mode: in the tester's session when the verdict
    FITS there, else stateless over the fitted transcript.

    In-session is the original design (operator, 2026-08-07: "the original
    behavior should be the default with bigger context models") — the full
    transcript is already in KV. It used to be chosen by the WINDOW alone
    (nCtxSeq >= 64k), which could not see a session that had itself filled the
    window: on tier_20260924-191710 a 124-turn tester session reached
    262,715 tokens of a 262,144 window and the in-session evaluation
    (265,673) lost its verdict. Now the whole-if-it-fits rule decides
    (agent/context_fit.py): in-session iff the session's occupancy + the
    evaluation prompt + the output reserve fit the window. When the effects
    cannot report the session's occupancy, the stateless mode — the one that
    cannot lose a verdict — runs."""
    from agent import context_fit as cf
    from agent.loader import load_prompt_text

    effects = step_input.effects
    session_id = str(step_input.context.get("inference_session_id", "") or "")
    window, reported = await cf.serving_window(effects)
    tracked = getattr(effects, "session_tokens", None) is not None
    if not (session_id and tracked and reported):
        why = (
            "no tester session"
            if not session_id
            else ("occupancy unknown" if not tracked else "window unknown")
        )
        return StepOutput(
            result={"in_session_fits": False, "n_ctx": window},
            observations=f"evaluation mode: stateless tail ({why})",
        )
    # What the verdict turn will add to the session: the objective and the
    # evaluator's own prompt. interact's by default; another caller (the
    # quality gate's UX assessment) names its own.
    objective_key = str(step_input.params.get("objective_key") or "flow_directive")
    templates = step_input.params.get("templates") or (
        "personas/interact_evaluator",
        "interact/evaluate_rules",
    )
    parts = [str(step_input.inputs.get(objective_key) or "")]
    for tid in templates:
        try:
            parts.append(load_prompt_text(tid))
        except Exception:  # noqa: BLE001 — a missing template only undercounts
            pass
    used = await cf.session_used(effects, session_id)
    f = await cf.fit(effects, "\n\n".join(parts), used=used, window=window)
    return StepOutput(
        result={"in_session_fits": f.whole, "n_ctx": window, "session_tokens": used},
        observations=(
            f"evaluation mode: {'in-session' if f.whole else 'stateless tail'} "
            f"(session holds {used} of {window}; {f.describe()})"
        ),
    )


def _transient_flush_plan(mission) -> tuple[list[str], set[str], list[str]]:
    """The shared account of what counts as transient: declared fnmatch
    patterns, the protected set (canonical modules + declared data files,
    minus exact transient declarations), and the mission's OBSERVED list.
    """
    import fnmatch as _fn  # noqa: F401 - imported for callers' use

    arch = getattr(mission, "architecture", None) if mission else None
    patterns = [
        str(p).strip()
        for p in (getattr(arch, "transient_files", None) or [])
        if str(p).strip()
    ]
    protected: set[str] = set()
    if arch is not None:
        try:
            protected.update(arch.canonical_files())
        except Exception:  # noqa: BLE001 - canonical list is best-effort
            protected.update(m.file for m in getattr(arch, "modules", []) or [])
        protected.update(
            ds.file for ds in getattr(arch, "data_shapes", []) or [] if ds.file
        )
        from agent.actions.mission_actions import transient_exact_names

        protected -= transient_exact_names(arch)
    safe_patterns = [
        p for p in patterns if not p.startswith(("/", "~")) and ".." not in p
    ]
    observed = [
        str(p)
        for p in (getattr(mission, "observed_transient_files", None) or [])
        if str(p).strip() and not str(p).startswith(("/", "~")) and ".." not in str(p)
    ]
    return safe_patterns, protected, observed


def known_transients(
    entries: list[str], plan: tuple[list[str], set[str], list[str]]
) -> list[str]:
    """The known transient files among ``entries`` (workspace file paths):
    those a declared pattern or the mission's observed list names, never a
    protected one. ``plan`` is _transient_flush_plan's. What
    flush_known_transients deletes, and what the cold floor under acceptance
    checks sets aside (agent/actions/cold_floor.py)."""
    import fnmatch

    safe_patterns, protected, observed = plan
    observed_set = set(observed)
    return sorted(
        {
            path
            for path in entries
            if path
            and path not in protected
            and (
                path in observed_set
                or any(fnmatch.fnmatch(path, pat) for pat in safe_patterns)
            )
        }
    )


async def flush_known_transients(effects, mission) -> list[str]:
    """Delete every known transient file: declared patterns + the mission's
    observed list. The DELETION half of the deferred-flush design (operator,
    2026-08-07): runs at interact ENTRY (before the pre-session snapshot),
    on mission pause, and at mission completion — never at session end, so
    a session's runtime files stay inspectable until the next test needs a
    clean floor.

    First it puts back what an interrupted acceptance-check run left set
    aside (cold_floor.restore_leftover_stash), so the floor is taken from
    the workspace as that run would have left it.
    """
    if effects is None or mission is None:
        return []
    from agent.actions.cold_floor import restore_leftover_stash

    await restore_leftover_stash(effects)
    plan = _transient_flush_plan(mission)
    safe_patterns, _protected, observed = plan
    if not safe_patterns and not observed:
        return []
    try:
        listing = await effects.list_directory(".", recursive=True)
        entries = [
            getattr(e, "path", "")
            for e in getattr(listing, "entries", []) or []
            if not getattr(e, "is_dir", False)
        ]
    except Exception:  # noqa: BLE001 - flush is best-effort, never fatal
        entries = []
    victims = known_transients(entries, plan)
    flushed: list[str] = []
    for path in victims:
        try:
            result = await effects.run_command(["rm", "-f", path], timeout=10)
            if getattr(result, "return_code", 1) == 0:
                flushed.append(path)
        except Exception as e:  # noqa: BLE001 - keep flushing the rest
            logger.warning("flush_known_transients: rm failed for %s: %s", path, e)
    if flushed:
        logger.info(
            "flush_known_transients: cleared %d stale transient(s) before "
            "session/park: %s",
            len(flushed),
            ", ".join(flushed),
        )
    return flushed


async def action_snapshot_workspace(step_input: StepInput) -> StepOutput:
    """Record the workspace file listing BEFORE any session runs.

    The other half of OPEN_TASKS §11's universal fix: with a pre-session
    snapshot, the post-session flush can compute `appeared = now − snapshot`
    and OBSERVE which files the program wrote, instead of trusting a
    declaration predicted off a lossy signature listing. Observation is
    deterministic, language-agnostic, and cannot go stale — the declaration
    missed `save.json` for an entire 8-hour run because the filename lived in
    a default argument no extractor surfaced.

    Publishes: workspace_snapshot (sorted list of file paths). An EMPTY list
    is a real snapshot (empty workspace: everything later is "appeared");
    only an absent key means "no snapshot taken" and drops the flush back to
    declaration-only behaviour.
    """
    effects = step_input.effects
    if effects is None:
        return StepOutput(result={"snapshot_files": 0}, observations="no effects")
    # PRE-SESSION FLUSH (deferred-deletion design, operator 2026-08-07):
    # session end only RECORDS observed runtime files; the deletion happens
    # here, immediately before the snapshot, so this session starts on a
    # clean floor while the previous session's files stayed inspectable in
    # the gap between them.
    pre_flushed: list[str] = []
    try:
        mission = await effects.load_mission()
    except Exception:  # noqa: BLE001 - flush is best-effort, never fatal
        mission = None
    if mission is not None:
        pre_flushed = await flush_known_transients(effects, mission)
    try:
        listing = await effects.list_directory(".", recursive=True)
        entries = sorted(
            {
                getattr(e, "path", "")
                for e in getattr(listing, "entries", []) or []
                if getattr(e, "path", "") and not getattr(e, "is_dir", False)
            }
        )
    except Exception:  # noqa: BLE001 - snapshot is best-effort, never fatal
        entries = []
    obs = f"Workspace snapshot: {len(entries)} file(s) before session"
    if pre_flushed:
        obs += f" (pre-flushed {len(pre_flushed)} stale transient(s))"
    return StepOutput(
        result={"snapshot_files": len(entries), "pre_flushed": len(pre_flushed)},
        observations=obs,
        context_updates={"workspace_snapshot": entries},
    )


async def action_flush_transient_files(step_input: StepInput) -> StepOutput:
    """RECORD transient files at session end; deletion is deferred.

    Deferred-deletion design (operator, 2026-08-07): this end-of-session
    step observes which runtime files the session created (snapshot diff),
    records them on ``mission.observed_transient_files``, and raises the
    declaration warning — but deletes NOTHING. The deletion happens at the
    next interact entry's pre-session flush (action_snapshot_workspace), on
    mission pause, and at mission completion, so the artifact's runtime
    files stay inspectable between sessions (an acceptance check may look
    for save.json after the session that wrote it) while no session ever
    STARTS with stale state.

    Programs under test write side-effect files (saves, caches, logs)
    into the shared working directory, and those files persist into the
    NEXT behavioral session. The gemma run's poison class: quitting saved
    ``game_over: true`` to state.json, main.py auto-loaded it on launch,
    and every later test saw "game has already ended" — 25 fix rounds
    against a symptom no code change could clear.

    The architecture declares which files the program creates at runtime
    (``architecture.transient_files``, names or fnmatch globs); this
    action deterministically deletes the matches after the session ends.

    Safety: only relative patterns are honored (no absolute paths, no
    ``..``), and files that are architecture canonical modules or
    declared input data (data_shapes) are never deleted even if a glob
    matches them.

    Result: recorded (int — the files recorded for the pre-session flush)
    """
    import fnmatch

    effects = step_input.effects
    if effects is None:
        return StepOutput(result={"recorded": 0}, observations="no effects")

    try:
        mission = await effects.load_mission()
    except Exception:  # noqa: BLE001 - flush is best-effort, never fatal
        mission = None
    arch = getattr(mission, "architecture", None) if mission else None
    patterns = [
        str(p).strip()
        for p in (getattr(arch, "transient_files", None) or [])
        if str(p).strip()
    ]
    # NO EARLY RETURN ON AN EMPTY DECLARATION.
    #
    # There used to be one here, and it made the tripwire below unreachable for
    # the case that matters MOST: nothing declared at all. A WRONG declaration
    # was reported; an ABSENT one was silent. Found while planning to move this
    # declaration to project_ops, where absent gets more likely — the new step
    # can fail, the model can omit the field, and brownfield / top_phase runs
    # never reach it. Moving the declaration onto a backstop with this hole in
    # it would have been worse than leaving the declaration where it was.
    declared = bool(patterns)

    # Never delete project source or declared input data.
    protected: set[str] = set()
    if arch is not None:
        try:
            protected.update(arch.canonical_files())
        except Exception:  # noqa: BLE001 - canonical list is best-effort
            protected.update(m.file for m in getattr(arch, "modules", []) or [])
        protected.update(
            ds.file for ds in getattr(arch, "data_shapes", []) or [] if ds.file
        )
        # An EXACT transient declaration outranks the data_shapes exemption.
        # A design that lists the same path both ways is saying "author this"
        # and "this is runtime state" at once; the operator ruling (2026-08-06)
        # is that transient wins. Without this, a save file the running program
        # writes itself is protected from the flush and ships in the artifact —
        # which is how two arms shipped a save file judges then read as
        # evidence. GLOBS still lose to the exemption, so a broad `*.json`
        # cannot silently swallow declared input data.
        from agent.actions.mission_actions import transient_exact_names

        protected -= transient_exact_names(arch)

    safe_patterns = [
        p for p in patterns if not p.startswith(("/", "~")) and ".." not in p
    ]

    try:
        listing = await effects.list_directory(".", recursive=True)
        entries = [
            getattr(e, "path", "")
            for e in getattr(listing, "entries", []) or []
            if not getattr(e, "is_dir", False)
        ]
    except Exception:  # noqa: BLE001 - flush is best-effort, never fatal
        entries = []

    victims = sorted(
        {
            path
            for path in entries
            if path
            and path not in protected
            and any(fnmatch.fnmatch(path, pat) for pat in safe_patterns)
        }
    )

    # ── OBSERVATION (OPEN_TASKS §11's universal fix, built 2026-08-06) ──
    # With a pre-session snapshot on the accumulator, the transient set is
    # OBSERVED rather than predicted: `appeared = now − snapshot`, filtered
    # through the same program-generated heuristic the tripwire uses. Files
    # the session itself created, that look like runtime state, and that no
    # declaration accounts for, get flushed regardless — the declaration
    # missed `save.json` for an entire 8-hour run because the filename lived
    # in a default argument no signature extractor surfaced, and every
    # behavioural test inherited the previous test's state.
    #
    # SAFETY comes from the conjunction: appeared-this-session AND
    # state-suffixed AND not protected AND not dot/config. A file that
    # PRE-DATES the session is never observation-flushed, however
    # state-like it looks — we did not watch it appear, so deleting it is
    # not ours to decide (it still gets the tripwire below).
    #
    # An EMPTY snapshot list is a real snapshot (empty workspace); only an
    # ABSENT key means no snapshot step ran (quality_gate today, brownfield
    # resumes, older flows) and drops back to declaration-only behaviour.
    snapshot = step_input.context.get("workspace_snapshot")
    observed: list[str] = []
    if isinstance(snapshot, list):
        snap_set = {str(p) for p in snapshot}
        appeared = [p for p in entries if p not in snap_set]
        observed = [
            p
            for p in _unaccounted_state_files(appeared, protected, safe_patterns)
            if p not in set(victims)
        ]

    # DEFERRED DELETION (operator, 2026-08-07). Session end no longer
    # deletes anything — it RECORDS. Deleting here made the artifact
    # uninspectable (a save-goal acceptance check looking for save.json
    # after the session would false-fail against our own flush) and hid
    # runtime files from the operator. The deletion now happens at the
    # NEXT interact entry (pre-snapshot, in action_snapshot_workspace),
    # on mission pause, and at mission completion — the contamination
    # guarantee is preserved (no session ever STARTS with stale state)
    # while the gap between sessions keeps the files on disk.
    recorded: list[str] = []
    if mission is not None and (victims or observed):
        known = set(getattr(mission, "observed_transient_files", None) or [])
        for path in observed:
            if path not in known:
                mission.observed_transient_files.append(path)
                known.add(path)
                recorded.append(path)

    # An observed runtime file is evidence of a missing/incomplete
    # DECLARATION. The observed list above is the operational, self-healing
    # account (the pre-session flush reads it); the warning below keeps the
    # audit trail and gives the declaration repair a route. The queue
    # de-duplicates while pending, re-arms if the file keeps appearing
    # after a fix attempt, and abandons after WARNING_MAX_ATTEMPTS so it
    # can never starve the functional loop.
    observed_flushed = list(observed)
    if observed_flushed and mission is not None:
        raised = 0
        for path in observed_flushed:
            raised += bool(
                mission.raise_warning(
                    kind="unaccounted_runtime_file",
                    subject=path,
                    evidence=(
                        f"The behavioural session created `{path}` (absent from "
                        f"the pre-session snapshot, present at session close), "
                        f"it matches the program-generated state heuristic, and "
                        f"no architecture.transient_files entry accounts for it "
                        f"(declared: {safe_patterns or 'nothing'}). It was "
                        f"RECORDED by observation and will be deleted at the "
                        f"next session's pre-flush, so no later session starts "
                        f"with its state — but the declaration is still wrong, "
                        f"and any session path without a snapshot stays exposed."
                    ),
                    prescribed_fix=(
                        f"Declare `{path}` in architecture.transient_files, "
                        f"citing the write site in the source (the project_ops "
                        f"declare_artifacts step persists this)."
                    ),
                    source_flow="flush_transient_files",
                )
            )
        if raised or recorded:
            try:
                await effects.save_mission(mission)
            except Exception:  # noqa: BLE001 - flush is best-effort, never fatal
                logger.debug("flush: could not persist warnings", exc_info=True)
        logger.warning(
            "flush_transient_files: OBSERVED %d undeclared runtime file(s) "
            "created by this session and recorded them for pre-session flush: "
            "%s (%d warning(s) queued for the declaration fix)",
            len(observed_flushed),
            ", ".join(observed_flushed),
            raised,
        )
    elif recorded and mission is not None:
        try:
            await effects.save_mission(mission)
        except Exception:  # noqa: BLE001 - flush is best-effort, never fatal
            logger.debug("flush: could not persist observed list", exc_info=True)

    accounted = victims + observed
    if accounted:
        observation = (
            f"Recorded {len(accounted)} transient file(s) for pre-session "
            f"flush: {', '.join(accounted)}"
        )
        if observed_flushed:
            observation += (
                f" ({len(observed_flushed)} by observation, undeclared: "
                f"{', '.join(observed_flushed)})"
            )
    elif not declared:
        observation = "no transient_files declared — nothing to flush"
    else:
        observation = f"No transient files matched {safe_patterns}"
    logger.info("flush_transient_files: %s", observation)

    # ── TRIPWIRE ────────────────────────────────────────────────────────
    # "No transient files matched" is IDENTICAL whether the workspace is clean
    # or the declaration is aimed at filenames the program never writes. That
    # silence cost a full arm on 2026-07-29: the architecture declared
    # ['save.json', '*.autosave.json'] and the built code wrote
    # `game_state.json`, so the flush no-oped 22/22 times and 91% of behavioural
    # sessions RESUMED MID-GAME. One of them resumed in a room where its test
    # move was legitimately invalid, read the correct refusal as a parser bug,
    # burned 3 goal attempts, and triggered a 586s diagnosis that concluded the
    # code was fine.
    #
    # So: say what IS sitting there that looks generated. Advisory only —
    # nothing is deleted on a heuristic.
    #
    # NOT gated on `flushed == 0`. A PARTIAL mismatch contaminates just as
    # surely: declare `state.json`, have the program also write `progress.db`,
    # and the flush reports success while the second file survives into every
    # later session. Gating on total failure would have caught 2026-07-29 and
    # missed its narrower sibling. (Found by mutation testing — the version
    # gated on `not flushed` passed every test.)
    # Files observation just flushed (and queued warnings for) are handled —
    # re-reporting them here would double-signal. What remains is the set the
    # observation deliberately does NOT touch: state-like files that PRE-DATE
    # the session (a save shipped by the batch, a leftover from a snapshotless
    # path), which still deserve the human-facing note.
    stale = [
        p
        for p in _unaccounted_state_files(entries, protected, safe_patterns)
        if p not in set(accounted)
    ]
    if stale:
        logger.warning(
            "flush_transient_files: %s and recorded %d, but these look "
            "program-generated and nothing accounts for them: %s — if the program "
            "writes any of these, they are NOT scheduled for the pre-session "
            "flush and every later session inherits their state",
            f"declared {safe_patterns}" if declared else "NOTHING was declared",
            len(accounted),
            ", ".join(stale),
        )
        await _note_flush_mismatch(effects, mission, safe_patterns, stale)

    return StepOutput(
        result={"recorded": len(accounted)},
        observations=observation,
    )


# Extensions that mean "the program wrote this while running", minus the config
# files that merely share an extension. A false positive here costs one log
# line; a false negative costs what 2026-07-29 cost.
_STATE_SUFFIXES = (
    ".json",
    ".log",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".pickle",
    ".pkl",
    ".cache",
    ".tmp",
    ".bak",
    ".out",
    ".dat",
    ".state",
    ".sav",
)
_CONFIG_NAMES = frozenset(
    {
        "package.json",
        "package-lock.json",
        "tsconfig.json",
        "composer.json",
        "compile_commands.json",
        "pyrightconfig.json",
        "biome.json",
        "deno.json",
        ".eslintrc.json",
        "env.json",
        "cargo.json",
        "angular.json",
        "nest-cli.json",
    }
)


def _unaccounted_state_files(
    entries: list[str], protected: set[str], patterns: list[str]
) -> list[str]:
    """Files that look program-generated and that nothing accounts for.

    Deliberately NOT "every unmatched file": the scaffolding step writes
    pyproject.toml, ruff.toml, .gitignore and friends, none of which are in
    `modules`, so flagging all unmatched files would bury the signal in exactly
    the noise that trains an operator to ignore a warning."""
    import fnmatch
    import posixpath

    out = []
    for path in entries:
        if not path or path in protected:
            continue
        if any(fnmatch.fnmatch(path, pat) for pat in patterns):
            continue  # already accounted for
        base = posixpath.basename(path)
        if base in _CONFIG_NAMES or base.startswith("."):
            continue
        if base.endswith(_STATE_SUFFIXES):
            out.append(path)
    return sorted(out)


async def _note_flush_mismatch(
    effects, mission, patterns: list[str], stale: list[str]
) -> None:
    """Hand the mismatch to whoever diagnoses the next failure.

    The whole point (operator, 2026-07-29): a diagnostician that is TOLD the
    save was never flushed fixes this in one cycle, instead of investigating
    game logic for ten PTY turns. `failure_analysis` is one of the three
    categories `_filter_notes_for_file` surfaces as `relevant_notes`.

    PUSHED ONCE. That list is capped at 8 and sorted newest-first, so a note
    after each of 22 sessions would evict the real diagnoses it is meant to sit
    beside — the warning would crowd out the findings.

    TAGGED TO THE WRITERS, NOT THE ARTIFACT (fixed 2026-08-06). This note used
    to be tagged with the stale filenames themselves — and
    `_filter_notes_for_file` surfaces a note only to whoever is working on a
    tagged file. Nobody ever works on `save.json`; it is a runtime artifact,
    not a goal target. The note spent an entire 8-hour run addressed to a
    reader who cannot exist. The files someone WILL work on are the modules
    that write the artifact, so grep the canonical sources for the filename
    and tag those."""
    marker = "TEST-HARNESS CONTAMINATION"
    try:
        existing = getattr(mission, "notes", None) or []
        if any(marker in (getattr(n, "content", "") or "") for n in existing):
            return
    except Exception:  # noqa: BLE001 - a note is never worth failing a step
        pass

    # Best-effort writer lookup: which canonical module mentions the filename?
    writers: list[str] = []
    try:
        arch = getattr(mission, "architecture", None)
        candidates = list(getattr(arch, "canonical_files", lambda: [])())
        import posixpath

        basenames = {posixpath.basename(s) for s in stale}
        for f in candidates:
            if len(writers) >= 4:
                break
            try:
                fc = await effects.read_file(f)
                content = getattr(fc, "content", "") or ""
            except Exception:  # noqa: BLE001
                continue
            if any(b in content for b in basenames):
                writers.append(f)
    except Exception:  # noqa: BLE001 - tagging is best-effort
        writers = []

    writer_line = f" Written by: {', '.join(writers)}." if writers else ""
    try:
        await effects.push_note(
            content=(
                f"{marker}: the post-session flush declared {patterns}, and {stale} "
                f"are present, look program-generated, and are matched by nothing. "
                f"If the program writes one of those, it was NOT cleared and every "
                f"later test session starts from the previous session's state "
                f"(a resumed session, entries that are already there, work already "
                f"marked done). "
                f"Before diagnosing a behavioural failure, check whether the run "
                f"under test resumed instead of starting fresh — a 'wrong' "
                f"response can be correct for the state it was actually in. The "
                f"fix is the DECLARATION, not the program: name the file the code "
                f"actually writes.{writer_line}"
            ),
            category="failure_analysis",
            # Writer files first — those are paths a goal actually targets, so
            # the note surfaces when someone touches the code that writes the
            # artifact. Stale names stay for the content-substring match.
            tags=(writers + stale)[:4],
            source_flow="flush_transient_files",
        )
        logger.info("flush_transient_files: pushed contamination note for diagnosis")
    except Exception:  # noqa: BLE001
        logger.debug("flush_transient_files: note push failed", exc_info=True)


# ── The play-tester's world view: whole if it fits, else drill in ────────
#
# The charter author plans routes from the world's data files. They reach it
# WHOLE (the interaction projection, 2026-09-26) — unless a file does not fit
# the author's prompt by the whole-if-it-fits rule (agent/context_fit.py).
# Such a file is shown as a two-level pointer overview instead, and the
# author pulls the entries it needs (``offer_world_menu`` → ``fetch_world_
# entry``) before writing the charter. No pick or correction cap: the menu's
# proceed ends the loop; degeneration monitoring is the backstop.


def _charter_rest_text(ictx: dict, directive: str) -> str:
    """The charter author's prompt apart from the world's data files: the
    brief without them, the objective and the fixed templates it renders."""
    from agent.loader import load_prompt_text
    from agent.renderers import render_interaction_context

    brief = render_interaction_context(
        {"source": {**ictx, "data_file_contents": {}}}, {}
    )
    parts = [brief, directive]
    for tid in ("personas/charter_author", "interact/charter_function"):
        try:
            parts.append(load_prompt_text(tid))
        except Exception:  # noqa: BLE001 — a missing template only undercounts
            pass
    return "\n\n".join(parts)


async def action_size_world_view(step_input: StepInput) -> StepOutput:
    """Size the world's data files for the charter author: each file WHOLE
    while it fits (smallest first), else its pointer overview.

    Result: world_indexed (routes to the drill-down menu).
    Publishes: interaction_context_view (the projection with oversized files
    replaced by their overview), world_base_tokens (the author's prompt apart
    from pulled entries), and empty world_pulls / world_pulls_block /
    world_feedback."""
    from agent import context_fit as cf

    effects = step_input.effects
    ictx = dict(step_input.inputs.get("interaction_context") or {})
    files = dict(ictx.get("data_file_contents") or {})
    directive = str(step_input.inputs.get("flow_directive") or "")
    (rest,), _how = await cf.measure(effects, [_charter_rest_text(ictx, directive)])
    kept: dict[str, str] = {}
    indexed: list[str] = []
    used = rest
    for path, content in sorted(files.items(), key=lambda kv: len(kv[1] or "")):
        f = await cf.fit(effects, content or "", used=used)
        if f.whole:
            kept[path] = content
            used += f.tokens
        else:
            indexed.append(path)
            kept[path] = (
                f"(too large to show whole here: {f.describe()} — pull the "
                f"entries the test needs by pointer, e.g. `{path}:/<key>/0`)\n"
                + cf.data_overview(path, content or "")
            )
            logger.info("world view: %s indexed — %s", path, f.describe())
    view = {**ictx, "data_file_contents": kept}
    return StepOutput(
        result={"world_indexed": bool(indexed)},
        observations=(
            f"world view: {len(files) - len(indexed)} data file(s) whole"
            + (f", {len(indexed)} indexed: {', '.join(indexed)}" if indexed else "")
        ),
        context_updates={
            "interaction_context_view": view,
            "world_base_tokens": used,
            "world_pulls": [],
            "world_pulls_block": "",
            "world_feedback": "",
        },
    )


async def action_fetch_world_entry(step_input: StepInput) -> StepOutput:
    """Read one world entry the charter author asked for (``file:/pointer``)
    from the WHOLE data file, sized against what the author's prompt already
    holds. A wrong pointer, or an entry still too large, answers with the
    index at that level so the next pull can go one level deeper.

    Context: world_request_arg, world_pulls, world_base_tokens.
    Publishes: world_pulls, world_pulls_block, world_feedback."""
    from agent import context_fit as cf

    ctx = step_input.context
    effects = step_input.effects
    ref = str(ctx.get("world_request_arg") or "").strip()
    pulls: list[dict] = list(ctx.get("world_pulls") or [])
    files = dict(
        (step_input.inputs.get("interaction_context") or {}).get("data_file_contents")
        or {}
    )

    def _feedback(msg: str) -> StepOutput:
        return StepOutput(
            result={"fetched": False},
            observations=f"world entry correction: {msg[:120]}",
            context_updates={"world_feedback": msg},
        )

    path, _, pointer = ref.partition(":")
    path, pointer = path.strip(), pointer.strip()
    if path not in files:
        return _feedback(
            f"'{ref}' is not an entry of the world's data files "
            f"({', '.join(sorted(files)) or 'none'}). The form is file:/pointer."
        )
    if pointer and not pointer.startswith("/"):
        pointer = "/" + pointer
    content = files[path] or ""
    text, found = cf.read_data(path, content, pointer)
    if not found:
        return _feedback(text)
    (pulled,), _how = await cf.measure(
        effects, ["\n\n".join(p.get("text", "") for p in pulls)]
    )
    f = await cf.fit(
        effects, text, used=int(ctx.get("world_base_tokens") or 0) + pulled
    )
    if not f.whole:
        return _feedback(
            f"{ref} is too large to pull whole here ({f.describe()}). Pull one "
            f"of its entries instead:\n{cf.data_index(path, content, pointer)}"
        )
    pulls.append({"ref": f"{path}:{pointer}", "text": text})
    block = "\n\n".join(f"── {p['ref']} ──\n{p['text']}" for p in pulls)
    return StepOutput(
        result={"fetched": True},
        observations=f"world entry pulled: {path}:{pointer}",
        context_updates={
            "world_pulls": pulls,
            "world_pulls_block": block,
            "world_feedback": "",
        },
    )
