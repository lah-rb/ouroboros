#!/usr/bin/env python3
"""Ouroboros CLI — mission management and agent execution.

Usage:
    uv run ouroboros.py mission create --mission_config game_challenge  # missions/game_challenge.yaml
    uv run ouroboros.py mission create --objective "..." [options]   # from CLI flags
    uv run ouroboros.py mission status [--working-dir /path]
    uv run ouroboros.py mission pause [--working-dir /path]
    uv run ouroboros.py mission resume [--working-dir /path]
    uv run ouroboros.py mission abort [--working-dir /path]
    uv run ouroboros.py mission message "text" [--working-dir /path]
    uv run ouroboros.py mission history [--working-dir /path]
    uv run ouroboros.py mission clean [--working-dir /path] [--archive DIR | --delete]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from agent.cli_common import load_mission_or_exit as _load_mission_or_exit
from agent.cli_common import resolve_working_dir
from agent.persistence.manager import PersistenceManager
from agent.persistence.models import (
    EFFECTS_PROFILES,
    HISTORY_MODES,
    Event,
    MissionState,
    NoteRecord,
)


def cmd_mission_create(args: argparse.Namespace) -> None:
    """Create a new mission.

    Supports two modes:
    1. CLI flags: --objective, --principles, --tasks, etc.
    2. YAML config: --mission_config <name_or_path>

    When --mission_config is used, YAML values are loaded first, then
    any explicit CLI flags override them.
    """
    # ── Load from YAML config if provided ─────────────────────
    yaml_config = None
    if args.mission_config:
        from agent.mission_config import (
            load_mission_config,
            run_lifecycle_commands,
        )

        try:
            yaml_config = load_mission_config(args.mission_config)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Error loading mission config: {e}")
            sys.exit(1)

    # ── Resolve parameters (CLI flags override YAML) ──────────
    from agent.flow_sets import flow_set_error
    from agent.mission_config import merge_create_flags, mission_config_for

    merged = merge_create_flags(yaml_config, vars(args))
    # Both lifecycle hooks ask this: a dry run prints their commands.
    dry_run = merged.effects_profile == "dry_run"

    # Run pre_create commands before mission creation
    if yaml_config and yaml_config.pre_create:
        try:
            run_lifecycle_commands(
                yaml_config.pre_create, phase="pre_create", dry_run=dry_run
            )
        except RuntimeError as e:
            print(f"Error: {e}")
            sys.exit(1)

    objective = merged.objective
    if not objective:
        print("Error: --objective is required (via CLI flag or YAML config)")
        sys.exit(1)

    working_dir = resolve_working_dir(merged.working_dir)
    if not os.path.isdir(working_dir):
        print(f"Error: Working directory does not exist: {working_dir}")
        sys.exit(1)

    # Flow set: OURO_FLOW_SET env (hard override) > --flow-set > YAML >
    # default (DEFAULT_FLOW_SET). "auto" routes in-graph via the `classify`
    # flow (LLM picks flow_set + profile); any concrete value SKIPS routing.
    problem = flow_set_error(merged.flow_set)
    if problem:
        print(f"Error: {problem}")
        sys.exit(1)

    principles = list(merged.principles)
    tasks_list = list(merged.tasks)

    # ── Create the mission ────────────────────────────────────
    pm = PersistenceManager(working_dir)

    if pm.mission_exists():
        print(f"Error: Mission already exists at {pm.agent_dir}/mission.json")
        print(
            "  To start fresh, move it away first: "
            f"ouroboros.py mission clean --working-dir {working_dir} --archive DIR"
        )
        sys.exit(1)

    # before .agent is made: the config records what the directory held
    config = mission_config_for(merged, working_dir)
    pm.init_agent_dir()

    mission = MissionState(objective=objective, principles=principles, config=config)

    # Add initial task descriptions as notes (goals are derived by the agent)
    if tasks_list:
        for task_desc in tasks_list:
            mission.notes.append(
                NoteRecord(
                    content=task_desc,
                    category="requirement_discovered",
                    source_flow="cli_create",
                )
            )

    pm.save_mission(mission)

    # CHARTERS + MILESTONES (2026-10-10): the YAML names a charter file; it is
    # validated and activated in the workspace, where the curator reads it and
    # the controller turns its milestones into the mission's goals.
    charters_rel = merged.charters
    if charters_rel:
        from pathlib import Path

        from agent.actions.charters import CHARTERS_PATH, parse_charter_text

        from agent.paths import repo_root

        src = Path(repo_root()) / charters_rel
        text = src.read_text(encoding="utf-8")
        cs = parse_charter_text(text)  # an invalid file stops the create here
        dst = Path(working_dir) / CHARTERS_PATH
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
        print(
            f"   Charters: {charters_rel} ({len(cs.charters)} charters, milestones {cs.milestones or 'none'}) -> {dst}"
        )

    source = "YAML config" if yaml_config else "CLI flags"
    print(f"✅ Mission created: {mission.id} (from {source})")
    print(f"   Objective: {mission.objective}")
    print(f"   Working dir: {working_dir}")
    print(f"   Effects: {config.effects_profile}")
    print(f"   Flow set: {config.flow_set}")
    if principles:
        print(f"   Principles: {', '.join(principles)}")
    if tasks_list:
        print(f"   Notes from tasks: {len(tasks_list)}")
        for desc in tasks_list:
            print(f"     - {desc}")
    print(f"   State: {pm.agent_dir}/mission.json")

    # ── Run post_create commands after mission creation ───────
    if yaml_config and yaml_config.post_create:
        print()
        try:
            run_lifecycle_commands(
                yaml_config.post_create,
                phase="post_create",
                dry_run=dry_run,
                stream_output=True,
            )
        except RuntimeError as e:
            print(f"Error: {e}")
            sys.exit(1)


#: How many operator warnings `mission status` lists (the newest).
_STATUS_WARNINGS = 5


def _print_operator_warnings(notes: list) -> None:
    """The "Warnings" section of `mission status`: the newest notes carrying
    an operator-warning tag (persistence.models.OPERATOR_WARNING_TAGS), at
    most _STATUS_WARNINGS, each as its time, where it happened (the note's
    other tags, else its source flow) and its first line. Nothing when there
    are none."""
    from agent.persistence.models import OPERATOR_WARNING_TAGS

    warnings = [n for n in notes if set(n.tags) & set(OPERATOR_WARNING_TAGS)]
    if not warnings:
        return
    warnings.sort(key=lambda n: n.timestamp, reverse=True)
    shown = warnings[:_STATUS_WARNINGS]
    count = (
        f"{len(shown)} newest of {len(warnings)}"
        if len(warnings) > len(shown)
        else str(len(shown))
    )
    print(f"\n  Warnings ({count}):")
    for n in shown:
        when = n.timestamp[:19].replace("T", " ")
        where = "/".join(t for t in n.tags if t not in OPERATOR_WARNING_TAGS)
        line = (n.content.strip().splitlines() or [""])[0]
        print(f"    {when}  {where or n.source_flow}  {line}")


def cmd_mission_status(args: argparse.Namespace) -> None:
    """Show mission status."""
    pm, mission = _load_mission_or_exit(args)

    print(f"Mission: {mission.id}")
    print(f"  Status: {mission.status}")
    print(f"  Objective: {mission.objective}")
    if mission.principles:
        print(f"  Principles: {', '.join(mission.principles)}")
    print(f"  Created: {mission.created_at}")
    print(f"  Updated: {mission.updated_at}")
    print(f"  Effects: {mission.config.effects_profile}")
    print(f"  LLMVP: {mission.config.llmvp_endpoint}")
    _print_operator_warnings(mission.notes)

    if mission.goals:
        complete = sum(1 for g in mission.goals if g.status == "complete")
        print(f"\n  Goals ({complete}/{len(mission.goals)} complete):")
        for g in mission.goals:
            type_tag = f" [{g.type}]" if g.type == "functional" else ""
            files_str = (
                f" → {', '.join(g.associated_files)}" if g.associated_files else ""
            )
            print(f"    [{g.status:10s}] {g.description}{type_tag}{files_str}")
            if g.reports:
                last = g.reports[-1]
                print(
                    f"                  Last report: {last.flow} ({last.status}) — {last.summary[:80]}"
                )

    events = pm.read_events()
    if events:
        print(f"\n  Pending events: {len(events)}")
        for e in events:
            print(f"    [{e.type}] {e.payload.get('message', e.payload)}")

    from agent.history import reader as history_reader

    if history_reader.has_history(pm.agent_dir):
        runs = history_reader.list_runs(pm.agent_dir)
        turns = sum(int(r.get("turns") or 0) for r in runs)
        commits = sum(int(r.get("commits") or 0) for r in runs)
        print(f"\n  History: {turns} turns / {commits} commits / {len(runs)} run(s)")


def cmd_mission_pause(args: argparse.Namespace) -> None:
    """Pause the mission."""
    pm, mission = _load_mission_or_exit(args)

    if mission.status != "active":
        print(f"Mission is '{mission.status}', not active. Cannot pause.")
        sys.exit(1)

    event = Event(type="pause", payload={"reason": "User requested pause via CLI"})
    pm.push_event(event)
    print("⏸  Pause event pushed. Mission will pause at next cycle.")


def cmd_mission_resume(args: argparse.Namespace) -> None:
    """Resume a paused mission."""
    pm, mission = _load_mission_or_exit(args)

    # A resume supersedes any pause still QUEUED. `mission pause` only queues
    # the event; the agent applies it at a cycle boundary, applies every queued
    # pause, and ignores resume events. An agent stopped mid-cycle (`tier
    # pause` SIGTERMs it after a 30 min drain) leaves the mission `active` with
    # the pause still queued, and the resumed agent parked itself after 0
    # cycles (2026-12-02: the MiMo exact arm, recorded as completed).
    if mission.status in ("paused", "active"):
        dropped = pm.drop_events({"pause"})
        if dropped is None:
            print("⚠  Could not clear queued pause events; the agent may park.")
    else:
        dropped = 0
    if mission.status == "paused":
        mission.status = "active"
        pm.save_mission(mission)
        event = Event(type="resume", payload={"reason": "User resumed via CLI"})
        pm.push_event(event)
        print("▶  Mission resumed.")
    elif mission.status == "active":
        if dropped:
            print(
                f"▶  Mission is active; dropped {dropped} queued pause event(s), "
                f"so it will not park."
            )
        else:
            print("Mission is already active.")
    elif mission.status == "completed":
        # Phase stacking: a completed mission reopens when its ceiling has
        # been RAISED above the phase it completed at (set-top-phase, or an
        # edited config). Equal-or-below keeps the terminal state.
        from agent.flow_sets import (
            DEFAULT_TOP_PHASE,
            FlowSetError,
            reopen_for_raised_ceiling,
        )

        try:
            reopened = reopen_for_raised_ceiling(mission)
        except FlowSetError as e:
            print(f"Error: {e}")
            sys.exit(1)
        if reopened:
            done_at, top, seeded = reopened
            pm.save_mission(mission)
            event = Event(
                type="resume",
                payload={
                    "reason": (
                        f"Ceiling raised {done_at} -> {top} — resuming the "
                        f"phase ladder"
                    )
                },
            )
            pm.push_event(event)
            print(f"▶  Mission reopened: ceiling {done_at} -> {top}.")
            if seeded:
                print(f"   Already earned at '{done_at}': {', '.join(seeded)}")
        else:
            done_at = str(mission.completed_at_phase or DEFAULT_TOP_PHASE)
            top = str(mission.config.top_phase or DEFAULT_TOP_PHASE)
            print(
                f"Mission completed at top_phase '{done_at}' and the ceiling "
                f"is not higher ('{top}'). Raise it first: "
                f"mission set-top-phase <phase>"
            )
    else:
        print(f"Mission is '{mission.status}'. Cannot resume.")
        sys.exit(1)


def cmd_mission_set_top_phase(args: argparse.Namespace) -> None:
    """Set the mission's phase ceiling (a rung of flow_sets.TOP_PHASES)."""
    from agent.flow_sets import TOP_PHASES

    pm, mission = _load_mission_or_exit(args)
    phase = args.phase
    if phase not in TOP_PHASES:
        print(f"Unknown phase {phase!r}. Choose from: {', '.join(TOP_PHASES)}")
        sys.exit(1)
    old = mission.config.top_phase
    mission.config.top_phase = phase
    pm.save_mission(mission)
    print(
        f"top_phase: {old} -> {phase}. "
        + (
            "Run `mission resume` to reopen and continue the ladder."
            if mission.status == "completed"
            else "Takes effect at the next phase check."
        )
    )


def cmd_mission_abort(args: argparse.Namespace) -> None:
    """Abort the mission."""
    pm, mission = _load_mission_or_exit(args)

    event = Event(type="abort", payload={"reason": "User aborted via CLI"})
    pm.push_event(event)
    print("🛑 Abort event pushed. Mission will abort at next cycle.")


def cmd_mission_reopen(args: argparse.Namespace) -> None:
    """Reopen a finished mission so `start` can run it again.

    A completed (or aborted) mission can't be restarted — its status is
    terminal. Reopen flips it back to 'active'. Phase is a pure function of
    goal state (see action_check_pipeline_phase), so what runs next follows
    automatically: with every goal already complete the agent goes straight to
    the quality gate (a clean re-run); add new scope first (Phase 2) and it
    works those goals before re-gating. Use `mission resume` for a *paused*
    mission — this is only for terminal states.
    """
    pm, mission = _load_mission_or_exit(args)

    if mission.status == "active":
        print("Mission is already active — just run `start`.")
        return
    if mission.status == "paused":
        print(
            "Mission is paused. Use `mission resume` (reopen is for finished missions)."
        )
        sys.exit(1)
    if mission.status not in ("completed", "aborted"):
        print(f"Mission is '{mission.status}'. Nothing to reopen.")
        sys.exit(1)

    prior = mission.status
    mission.status = "active"
    mission.reopen_count += 1

    # ── New scope (Phase 2) ───────────────────────────────────────────
    # Two ways to add direction on reopen (the rest re-gate as before):
    #   --add-goal "..."  append a concrete goal directly (simple extension)
    #   --directive "..." queue a high-level direction for the planning pass
    #                     to decompose into goals (brownfield design step)
    from agent.persistence.models import GoalRecord

    added = 0
    existing = {g.description.strip().lower() for g in mission.goals}
    for desc in getattr(args, "add_goal", None) or []:
        desc = desc.strip()
        if not desc:
            continue
        if desc.lower() in existing:
            print(f"   (skipped duplicate goal: {desc[:60]})")
            continue
        mission.goals.append(
            GoalRecord(
                description=desc,
                type="functional",
                status="incomplete",
                origin="directive",
            )
        )
        existing.add(desc.lower())
        added += 1

    directive = (getattr(args, "directive", None) or "").strip()
    if directive:
        mission.pending_directive = directive

    pm.save_mission(mission)
    pm.push_event(
        Event(
            type="reopen",
            payload={
                "from_status": prior,
                "reopen_count": mission.reopen_count,
                "goals_added": added,
                "directive": bool(directive),
            },
        )
    )

    incomplete = [g for g in mission.goals if g.status == "incomplete"]
    print(f"♻  Mission reopened (was '{prior}', reopen #{mission.reopen_count}).")
    if added:
        print(f"   +{added} goal(s) added directly — `start` will work them.")
    if directive:
        print(f'   Directive queued: "{directive[:70]}"')
        print(
            "   `start` will decompose it into goals via the planning pass "
            "before working them."
        )
    if not added and not directive:
        if incomplete:
            print(
                f"   {len(incomplete)} incomplete goal(s) — `start` will work "
                f"them, then re-gate."
            )
        else:
            print("   All goals complete — `start` will re-run the quality gate.")
    print("   Run: ouroboros.py start --working-dir " + os.path.dirname(pm.agent_dir))


def cmd_mission_message(args: argparse.Namespace) -> None:
    """Send a message to the agent."""
    pm, mission = _load_mission_or_exit(args)

    message = args.message
    as_goal = bool(getattr(args, "as_goal", False))
    event = Event(type="user_message", payload={"message": message, "as_goal": as_goal})
    pm.push_event(event)

    # Also add as a note to mission state. NOTE: against a LIVE agent this
    # direct save is advisory only — the running process holds mission state
    # in memory and its next save wins. The event is the reliable carrier;
    # handle_events appends the note (and the goal, for --as-goal) inside the
    # process at the next cycle boundary, unless a note already carries the
    # event's id (this one, when no agent was running): one message, one note.
    note = NoteRecord(content=message, source_flow="user_message", event_id=event.id)
    mission.notes.append(note)
    pm.save_mission(mission)

    if as_goal:
        print(f"🎯 Goal message sent (lands at next cycle boundary): {message}")
    else:
        print(f"💬 Message sent: {message}")


def cmd_mission_history(args: argparse.Namespace) -> None:
    """Show the mission's recent turns (``history ls --turns``)."""
    from agent.history.cli import cmd_history

    args.history_command = "ls"
    args.turns = True
    args.runs = False
    args.commits = False
    args.run = None
    args.limit = getattr(args, "limit", None) or 50
    cmd_history(args)


def cmd_start(args: argparse.Namespace) -> None:
    """Start the agent on an active mission."""
    pm, mission = _load_mission_or_exit(
        args, hint="Use 'ouroboros.py mission create' first."
    )
    working_dir = pm.working_directory

    if mission.status not in ("active", "paused"):
        print(f"Mission is '{mission.status}'. Cannot start.")
        sys.exit(1)

    # The mission's effects profile decides where the run's effects land. A
    # dry run works in a copy, its mission with it, so everything below that
    # reads or saves the mission does it there.
    dry_run = mission.config.effects_profile == "dry_run"
    if dry_run:
        from agent.effects.dry_run import copy_for_dry_run
        from agent.flow_sets import FLOW_SETS

        spec = FLOW_SETS.get(mission.config.flow_set)
        if spec is not None and spec.pooled:
            print(
                f"Error: effects_profile dry_run does not cover the flow set "
                f"{spec.name!r}: its worker pool goes on past a step that cannot "
                "be done, so nothing would end the dry run at its first command"
            )
            sys.exit(1)
        pm = PersistenceManager(copy_for_dry_run(working_dir))
        working_dir = pm.working_directory
        mission = pm.load_mission()

    if mission.status == "paused":
        mission.status = "active"
        pm.save_mission(mission)

    # Set up logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)-5s | %(message)s",
    )

    print("🚀 Starting Ouroboros agent")
    print(f"   Mission: {mission.id}")
    print(f"   Objective: {mission.objective}")
    print(
        f"   Working dir: {working_dir}"
        + (" (a copy: dry run, the mission's own is left as it is)" if dry_run else "")
    )
    print(f"   LLMVP: {mission.config.llmvp_endpoint}")
    # Code-liveness stamp: a long-running agent process keeps the code it
    # started with. Recording the SHA here makes "were the fixes actually
    # in that run?" answerable from the log instead of from memory (the
    # 2026-07-16 bossgame A/B ran 32h on pre-fix code, undetected).
    from agent.paths import code_stamp

    agent_sha, dirty = code_stamp()
    if agent_sha and dirty is not None:
        print(f"   Agent code: {agent_sha}{' (dirty)' if dirty else ''}")
    print()

    # History recording mode: OURO_HISTORY env > --history > mission config
    # > "full".
    from agent.mission_config import resolve_history_mode

    try:
        history_mode = resolve_history_mode(
            getattr(args, "history", None), getattr(mission.config, "history", None)
        )
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"   History: {history_mode} (.agent/history/)")

    # Entry flow derives from the mission's flow set (registry, not
    # persisted). A set this build does not have (retired, or unknown)
    # stops the start here.
    from agent.flow_sets import FlowSetError, get_flow_set

    try:
        flow_set = get_flow_set(mission.config.flow_set)
    except FlowSetError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"   Flow set: {flow_set.name} (entry: {flow_set.entry_flow})")

    # The run's knobs (agent/knobs.py): the mission's values over the
    # environment, for every knob() read in this process and the tools it
    # spawns; a live `mission knobs set` re-binds them.
    from agent import knobs

    knobs.bind(getattr(mission.config, "knobs", None))
    if mission.config.knobs:
        print(f"   Knobs: {', '.join(sorted(mission.config.knobs))} (the mission's)")

    # Build effects
    from agent.effects.dry_run import DryRunEffects, DryRunEnded
    from agent.effects.local import LocalEffects
    from agent.history.store import HistoryLocked

    effects = (DryRunEffects if dry_run else LocalEffects)(
        working_directory=working_dir,
        llmvp_endpoint=mission.config.llmvp_endpoint,
        llmvp_domains=getattr(mission.config, "llmvp_domains", None),
        fleet=getattr(mission.config, "fleet", None),
        history_mode=history_mode,
        history_meta={
            "agent_sha": agent_sha,
            "flow_set": flow_set.name,
            "entry_flow": flow_set.entry_flow,
            "snapshot_excludes": list(
                getattr(mission.config, "history_snapshot_excludes", None) or []
            ),
        },
    )
    try:
        effects.history_open(mission.id)
    except HistoryLocked as e:
        print(f"Error: {e}")
        print("  Another process is running this mission. Pause it first.")
        sys.exit(1)

    # Termination policy: CLI flags beat mission config beats defaults.
    from agent.mission_config import resolve_run_policy

    try:
        max_cycles, max_wall_clock_s = resolve_run_policy(
            mission.config,
            cli_max_cycles=args.max_cycles,
            cli_max_wall_clock=getattr(args, "max_wall_clock", None),
        )
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    policy = "until completed" if max_cycles is None else f"≤{max_cycles} cycles"
    if max_wall_clock_s:
        policy += f", ≤{max_wall_clock_s / 3600:.1f}h wall clock"
    print(f"   Run: {policy}")

    # Run the agent loop on the shared isolated harness (dedicated thread +
    # event loop + drain; see agent/mission_runner.py), replaying the inputs
    # a budget park left (take_pending_return).
    from agent.mission_runner import run_mission_isolated, take_pending_return

    entry_inputs = take_pending_return(pm, mission)
    if entry_inputs:
        print(f"   Resuming with pending return ({len(entry_inputs)} key(s))")

    try:
        outcome = run_mission_isolated(
            effects,
            mission_id=mission.id,
            entry_flow=flow_set.entry_flow,
            max_cycles=max_cycles,
            max_wall_clock_s=max_wall_clock_s,
            entry_inputs=entry_inputs,
        )
        if dry_run:
            ended = isinstance(outcome.error, DryRunEnded)
            print(f"\n{effects.report(ended)}")
            if ended:
                return
        if outcome.parked:
            # Budget stop, not a crash — the mission is parked as paused and
            # `mission resume` / `start` continues it.
            print(f"\n⏸  {outcome.park_message}")
            return
        if outcome.error is not None:
            raise outcome.error
        result = outcome.result
        print()
        print(f"{'=' * 60}")
        print(f"Agent terminated: {result.status}")
        print(f"Steps: {' → '.join(result.steps_executed)}")
        if result.observations:
            print("Observations:")
            for obs in result.observations[-5:]:
                print(f"  {obs}")
        print(f"{'=' * 60}")
    except KeyboardInterrupt:
        print("\n⏹  Agent interrupted by user.")
    except Exception as e:
        print(f"\n❌ Agent error: {e}")
        if args.verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)


def cmd_chat_serve(args: argparse.Namespace) -> None:
    """Serve the middle-manager chat: the page at /, GraphQL at /graphql.

    One flow per browser turn (flows/chat/chat_control.cue), driven through
    the normal engine on a dedicated thread; see agent/chat_server.py for
    the topology. Configured like a mission (--mission_config YAML); CLI
    flags override YAML values.
    """
    from agent.chat_server import (
        DEFAULT_CHAT_PORT,
        DEFAULT_CHAT_STATE_DIR,
        ChatDriver,
        build_app,
    )
    from agent.paths import DEFAULT_LLMVP_ENDPOINT

    yaml_config = None
    if args.mission_config:
        from agent.mission_config import load_mission_config

        try:
            yaml_config = load_mission_config(args.mission_config)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            sys.exit(1)
        except Exception as e:
            print(f"Error loading mission config: {e}")
            sys.exit(1)

    # The charter is the middle manager's standing instructions — the YAML
    # objective, overridable per launch.
    objective = args.objective or (yaml_config.objective if yaml_config else None)
    if not objective:
        print(
            "Error: a charter is required (--objective, or --mission_config "
            "with an objective)"
        )
        sys.exit(1)

    # The chat's state directory (its history of turns). The YAML's
    # working_dir counts only when the file sets it: the model default "."
    # would put chat state in whatever directory the server was started from
    # — the repository, as it did on the first live run.
    yaml_dir = (
        yaml_config.working_dir
        if yaml_config and "working_dir" in yaml_config.model_fields_set
        else None
    )
    working_dir = resolve_working_dir(
        args.working_dir or yaml_dir or DEFAULT_CHAT_STATE_DIR
    )
    try:
        os.makedirs(working_dir, exist_ok=True)
    except OSError as e:
        print(f"Error: cannot create the chat state directory {working_dir}: {e}")
        sys.exit(1)

    port = args.port or (yaml_config.port if yaml_config else None) or DEFAULT_CHAT_PORT
    llmvp_endpoint = (
        args.llmvp_endpoint
        or (yaml_config.llmvp_endpoint if yaml_config else None)
        or DEFAULT_LLMVP_ENDPOINT
    )

    driver = ChatDriver(
        working_dir=working_dir,
        llmvp_endpoint=llmvp_endpoint,
        charter=objective.strip(),
    )
    try:
        driver.start()
    except RuntimeError as e:
        print(f"Error: {e}")
        sys.exit(1)

    app = build_app(driver, port=port)

    import uvicorn

    print(f"Ouroboros chat — middle manager on http://127.0.0.1:{port}/")
    print(f"  chat state  : {working_dir}")
    print(f"  LLMVP       : {llmvp_endpoint}")
    print(
        "  web search  : "
        + (
            "available"
            if driver.exa_key_present
            else "UNAVAILABLE (~/.exa_key missing — direct answers only)"
        )
    )
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    except KeyboardInterrupt:
        print("\n⏹  Chat server stopped.")


def cmd_cue_compile(args: argparse.Namespace) -> None:
    """Validate CUE schemas and compile all flow sets to compiled.json.

    Thin shell over agent.flow_compile.compile_flows (see its module
    docstring for the pipeline).
    """
    from agent.flow_compile import FlowCompileError, compile_flows
    from agent.paths import flows_dir

    try:
        compiled_path, flow_count = compile_flows(flows_dir())
    except FlowCompileError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"Done. {compiled_path} generated.")
    print(f"Flow count: {flow_count}")


def cmd_lint_flows(args: argparse.Namespace) -> None:
    """Run the comprehensive flow context linter (agent/flow_lint.py)."""
    from agent.flow_lint import lint
    from agent.paths import compiled_flows_path

    compiled_path = getattr(args, "compiled", None) or compiled_flows_path()
    if not os.path.exists(compiled_path):
        print(
            f"Error: {compiled_path} not found. Run 'ouroboros.py cue-compile' first."
        )
        sys.exit(1)

    results = lint(compiled_path=compiled_path, verbose=args.verbose)
    shown = [r for r in results if args.verbose or r.level in ("ERROR", "WARNING")]
    for r in shown:
        print(str(r))
    errors = sum(1 for r in results if r.level == "ERROR")
    warnings = sum(1 for r in results if r.level == "WARNING")
    print(f"\n{errors} errors, {warnings} warnings")
    if errors:
        sys.exit(1)


def cmd_mission_table(args: argparse.Namespace) -> None:
    """Show who reads and writes the mission's fields, or write what each action
    does to them from its source."""
    from pathlib import Path

    from agent.flow_compile import FlowCompileError, export_flows
    from agent.mission_contract import UNITS_FILE, write_units
    from agent.mission_rulings import report
    from agent.paths import flows_dir

    if not args.write:
        print(report(args.field))
        return
    path = Path(flows_dir()) / UNITS_FILE
    try:
        merged = export_flows(flows_dir())
    except FlowCompileError as e:
        print(f"Error: {e}")
        sys.exit(1)
    count = write_units(merged, path)
    print(f"{path}: {count} units. Look at the difference, then run cue-compile.")


def _run_module(module: str) -> None:
    """Run ``python -m <module>`` from the repo root and exit with its code."""
    import subprocess

    from agent.paths import repo_root

    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root() + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, "-m", module], cwd=repo_root(), env=env)
    sys.exit(result.returncode)


def cmd_smoke(args: argparse.Namespace) -> None:
    """Run the smoke test suite against compiled.json."""
    from agent.paths import compiled_flows_path

    if not os.path.exists(compiled_flows_path()):
        print(
            f"Error: {compiled_flows_path()} not found. "
            "Run 'ouroboros.py cue-compile' first."
        )
        sys.exit(1)
    _run_module("agent.flow_smoke")


def cmd_cli_smoke(args: argparse.Namespace) -> None:
    """Format every subcommand's help and import every handler (import rot)."""
    _run_module("agent.cli_smoke")


def _here(name: str) -> str:
    """The handler spec of a function in this file: ``"<module>:<name>"``.

    ``__name__`` is ``__main__`` when this file runs as the CLI and
    ``ouroboros`` when cli-smoke imports it; either way the spec imports the
    module already loaded."""
    return f"{__name__}:{name}"


def _leaf(parser: argparse.ArgumentParser, handler: str) -> argparse.ArgumentParser:
    """Bind a command's parser to its handler spec (see ``run_handler``)."""
    parser.set_defaults(handler=handler)
    return parser


def _group(parser: argparse.ArgumentParser, dest: str):
    """A command with sub-commands: its own help prints when none is given."""
    parser.set_defaults(handler=None, help_parser=parser)
    return parser.add_subparsers(dest=dest)


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """The sub-command parsers of ``parser`` by name (aliases excluded)."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            names = {a.dest for a in action._choices_actions}
            return {n: p for n, p in action.choices.items() if n in names}
    return {}


def _effects_profile(name: str) -> str:
    """--effects-profile's value; a deleted one is refused in its own words."""
    from agent.persistence.models import known_effects_profile

    try:
        return known_effects_profile(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def build_parser() -> argparse.ArgumentParser:
    """The whole CLI. Every runnable command's parser carries a ``handler``
    default ("module:function", imported only when that command runs);
    cli-smoke walks this tree and imports every handler."""
    from agent.cli_common import working_dir_parser
    from agent.flow_sets import DEFAULT_FLOW_SET, DEFAULT_TOP_PHASE, TOP_PHASES
    from agent.mission_config import SURVEY_WORDS
    from agent.paths import DEFAULT_LLMVP_ENDPOINT

    wd = working_dir_parser()

    parser = argparse.ArgumentParser(
        prog="ouroboros",
        description="Ouroboros — flow-driven autonomous coding agent",
    )
    parser.set_defaults(handler=None, help_parser=parser)
    subparsers = parser.add_subparsers(dest="command")

    # ── start subcommand ──────────────────────────────────────────
    start_p = _leaf(
        subparsers.add_parser(
            "start", parents=[wd], help="Start the agent on a mission"
        ),
        _here("cmd_start"),
    )
    start_p.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Max work-flow cycles (default: mission config, else 50; "
        "missions with run_until: completed run unbounded unless capped)",
    )
    start_p.add_argument(
        "--max-wall-clock",
        default=None,
        help="Park the mission as paused after this much wall time "
        '("3h", "90m", "1h30m", or seconds; default: mission config)',
    )
    start_p.add_argument("-v", "--verbose", action="store_true", help="Debug logging")
    start_p.add_argument(
        "--history",
        choices=HISTORY_MODES,
        default=None,
        help="History recording for this run (default: mission config, else "
        "full — every turn's prompt/response/thinking, every workspace "
        "change; metrics = numbers only; off = in-memory ledger only). "
        "OURO_HISTORY env overrides.",
    )

    # ── blueprint subcommand ──────────────────────────────────────
    bp_p = _leaf(
        subparsers.add_parser("blueprint", help="Generate architectural blueprint"),
        "agent.blueprint.cli:cmd_blueprint",
    )
    bp_p.add_argument(
        "--format",
        choices=["pdf", "md"],
        default=None,
        help="Output format (default: both PDF and Markdown)",
    )
    bp_p.add_argument(
        "--output",
        help="Output directory (default: current working directory)",
    )

    # ── trace subcommand ──────────────────────────────────────────
    trace_p = _leaf(
        subparsers.add_parser(
            "trace", parents=[wd], help="View runtime trace summaries"
        ),
        "agent.trace_cli:cmd_trace",
    )
    trace_p.add_argument("--mission", help="Filter by mission ID")
    trace_p.add_argument("--run", help="History run id (default: the latest run)")
    trace_p.add_argument(
        "--format",
        choices=["summary", "detail"],
        default="summary",
        help="Output format (default: summary)",
    )
    trace_p.add_argument(
        "--output",
        help="Output file path (default: trace_{mission_id}.md in cwd)",
    )

    # ── cue-compile subcommand ────────────────────────────────────
    _leaf(
        subparsers.add_parser(
            "cue-compile",
            help="Validate CUE schemas and compile flows to compiled.json",
        ),
        _here("cmd_cue_compile"),
    )

    # ── lint-flows subcommand (alias: lint) ───────────────────────
    lf_p = _leaf(
        subparsers.add_parser(
            "lint-flows",
            aliases=["lint"],
            help="Run the flow contract linter (agent/flow_lint.py)",
        ),
        _here("cmd_lint_flows"),
    )
    lf_p.add_argument("--verbose", action="store_true", help="Show all checks")
    lf_p.add_argument(
        "--compiled", help="Path to compiled.json (default: flows/compiled.json)"
    )

    # ── mission-table subcommand ──────────────────────────────────
    table_p = _leaf(
        subparsers.add_parser(
            "mission-table",
            help="Who reads and writes each field of the mission, and its ruling",
        ),
        _here("cmd_mission_table"),
    )
    table_p.add_argument(
        "field",
        nargs="*",
        help="Show these fields with every line that writes them, like "
        "'goals[].status' (default: one line for each field)",
    )
    table_p.add_argument(
        "--write",
        action="store_true",
        help="Write flows/shared/mission_units.cue, what each action reads and "
        "writes, from the source",
    )

    # ── smoke subcommand ──────────────────────────────────────────
    _leaf(
        subparsers.add_parser(
            "smoke", help="Run smoke test suite against compiled flows"
        ),
        _here("cmd_smoke"),
    )

    # ── cli-smoke subcommand ──────────────────────────────────────
    _leaf(
        subparsers.add_parser(
            "cli-smoke",
            help="Format every subcommand's help and import every handler "
            "(catches import rot)",
        ),
        _here("cmd_cli_smoke"),
    )

    # ── chat-serve subcommand ─────────────────────────────────────
    cs_p = _leaf(
        subparsers.add_parser(
            "chat-serve",
            help="Serve the middle-manager chat: page at /, GraphQL at /graphql",
        ),
        _here("cmd_chat_serve"),
    )
    cs_p.add_argument(
        "--mission_config",
        help="Mission YAML config name or path (charter, working_dir, port, llmvp_endpoint)",
    )
    cs_p.add_argument(
        "--objective", help="Middle-manager charter (overrides YAML objective)"
    )
    cs_p.add_argument(
        "--working-dir",
        help="Directory for chat state (default: YAML value or <runs root>/chat, "
        "the OUROBOROS_RUNS knob)",
    )
    cs_p.add_argument(
        "--port", type=int, help="Port to serve on (default: YAML port or 8009)"
    )
    cs_p.add_argument(
        "--llmvp-endpoint",
        help=f"LLMVP GraphQL endpoint (default: YAML value or {DEFAULT_LLMVP_ENDPOINT})",
    )

    # ── tier subcommand ───────────────────────────────────────────
    tier_parser = subparsers.add_parser(
        "tier", help="Run a tier batch (serial model arms, blind-staged per arm)"
    )
    tier_sub = _group(tier_parser, "tier_command")

    tier_run = tier_sub.add_parser("run", help="Start a batch (detaches by default)")
    tier_run.add_argument(
        "--models",
        required=True,
        help="Comma-separated config names, run in this order",
    )
    tier_run.add_argument("--mission", default="game_challenge_tier")
    tier_run.add_argument(
        "--wall",
        default="2h",
        help="Grinder wall: the arm's first inspection point, not its end",
    )
    tier_run.add_argument("--top-phase", default=DEFAULT_TOP_PHASE)
    # The functional survey (MissionConfig.functional_survey) for every arm
    # the batch creates. Unset, each arm's mission takes the mission default
    # (on).
    tier_run.add_argument(
        "--functional-survey",
        choices=tuple(SURVEY_WORDS),
        default=None,
        help="Run the functional survey on every arm (on) or none (off); "
        "default: the mission default (on)",
    )
    tier_run.add_argument(
        "--budget-h",
        type=float,
        default=11.0,
        help="Stop STARTING new arms past this many hours",
    )
    # Contemplator arms are governed by a 30-cycle cap and a 4h wall (their
    # first inspection; TIER_RUBRIC v2 §2), NOT by --wall — which is why
    # passing --wall to a contemplator does nothing. A different cap is
    # OFF-PROTOCOL (the batch header and STATE.json say so: not
    # cycle-comparable); a different wall only moves the first inspection.
    tier_run.add_argument(
        "--contemplator-cycles",
        type=int,
        default=None,
        help="Override the 30-cycle contemplator cap (off-protocol)",
    )
    tier_run.add_argument(
        "--contemplator-wall",
        default=None,
        help="Contemplator wall, their first inspection point (default 4h)",
    )
    # The server comes down when the chain ends. A batch is scheduled work, not
    # a service window — leaving ~75-98GB wired for nobody is the wrong resting
    # state. active_config is restored either way.
    tier_run.add_argument(
        "--leave-server-up",
        action="store_true",
        help="Reboot production after the chain instead of "
        "leaving the server down (default: down)",
    )
    tier_run.add_argument(
        "--foreground",
        action="store_true",
        help="Run in this process instead of detaching",
    )
    tier_run.add_argument(
        "--_worker", dest="worker", action="store_true", help=argparse.SUPPRESS
    )
    tier_run.add_argument("--base", default="", help=argparse.SUPPRESS)
    tier_run.add_argument(
        "--resume-consumed-s", type=float, default=0.0, help=argparse.SUPPRESS
    )
    tier_run.add_argument(
        "--_extend", dest="extend", action="store_true", help=argparse.SUPPRESS
    )
    tier_run.add_argument(
        "--resume-prior-elapsed-s", type=float, default=0.0, help=argparse.SUPPRESS
    )
    tier_run.add_argument("--resume-serve", default=None, help=argparse.SUPPRESS)

    tier_sub.add_parser("status", help="Current arm, progress, and what has staged")
    # An arm past its wall runs on until it is answered (TIER_RUBRIC v2 §2);
    # with no answer it is inspected again. See agent/tier/inspection.py.
    from agent.tier.inspection import JUDGEMENTS

    tier_judge = tier_sub.add_parser(
        "judge", help="Answer the current arm's latest inspection"
    )
    tier_judge.add_argument(
        "answer",
        choices=JUDGEMENTS,
        help="continue: run on to the next inspection; stop: end the arm now",
    )
    tier_sub.add_parser(
        "list", help="All tier runs and their state (finds paused ones)"
    )
    # Pause rides the mission's own pause: agent/loop.py drains cleanly at the
    # next cycle boundary, so nothing is cancelled mid-generation. Prefer it
    # over skip for any arm worth keeping.
    tier_sub.add_parser(
        "pause", help="Park the current arm cleanly and free the machine (resumable)"
    )
    tier_extend = tier_sub.add_parser(
        "extend",
        help="Give a short contemplator arm the cycle budget it never spent",
    )
    tier_extend.add_argument("--run", help="Run dir or tier_<stamp> name")
    tier_extend.add_argument("--arm", help="Arm label (required if >1 eligible)")
    tier_extend.add_argument(
        "--list",
        action="store_true",
        help="Show every arm's extend verdict and exit (changes nothing)",
    )
    tier_extend.add_argument("--foreground", action="store_true")
    tier_extend.add_argument(
        "--replace-judged",
        action="store_true",
        help="Allow replacing an artifact already cited in LADDER.md",
    )

    tier_resume = tier_sub.add_parser(
        "resume", help="Pick a paused batch back up where it stopped"
    )
    tier_resume.add_argument(
        "--top-phase",
        default=None,
        help="Default: the top phase the batch was started with",
    )
    tier_resume.add_argument(
        "--functional-survey",
        choices=tuple(SURVEY_WORDS),
        default=None,
        help="Default: what the batch was started with (the mission default, "
        "unless it named on or off)",
    )
    tier_resume.add_argument("--budget-h", type=float, default=11.0)
    tier_resume.add_argument(
        "--serve",
        default=None,
        metavar="CONFIG",
        help="Serve the paused arm from this llmvp config from here on: a "
        "variant of the arm's own config (a routing lean, say). The record "
        "names every config that served it, in the order run",
    )

    tier_sub.add_parser(
        "skip", help="Abandon the current arm, stage what exists, continue"
    )
    tier_sub.add_parser("stop", help="Let the current arm finish, then end the chain")
    tier_sub.add_parser("force-stop", help="Abandon the current arm AND end the chain")
    for tier_leaf in _subparsers(tier_parser).values():
        _leaf(tier_leaf, "agent.tier.cli:cmd_tier")

    # A blind flight (agent/tier/flight/README.md). Not `tier judge`, which
    # answers an inspection. Preparing and flying are two commands because the
    # dispatcher's expectation is written between them.
    from agent.tier.flight import DEFAULT_BUDGET_USD, DEFAULT_WALL

    tier_flight = tier_sub.add_parser(
        "flight", help="Fly an artifact blind against a standard, before a judge"
    )
    flight_sub = _group(tier_flight, "flight_command")
    flight_prepare = flight_sub.add_parser(
        "prepare", help="Build the packets, show how each side starts; no judge"
    )
    flight_prepare.add_argument(
        "--challenger",
        required=True,
        help="<run>:<arm> of a tier run, a staged/armNN path, another artifact's "
        "directory (with --challenger-config), or a standard's name",
    )
    flight_prepare.add_argument(
        "--standard",
        required=True,
        help="guardian, floor, frontier, or another role of the standards file",
    )
    flight_prepare.add_argument(
        "--judge-model", required=True, metavar="ID", help="The judging Claude model"
    )
    flight_prepare.add_argument(
        "--challenger-config",
        metavar="NAME",
        help="The model that made the challenger, when no run manifest says",
    )
    flight_prepare.add_argument(
        "--side", choices=("A", "B"), help="The challenger's side (default: drawn)"
    )
    flight_prepare.add_argument(
        "--seats", type=int, choices=(1, 3), default=1, help="Judges (default: 1)"
    )
    flight_prepare.add_argument(
        "--budget",
        type=float,
        default=DEFAULT_BUDGET_USD,
        metavar="USD",
        help="Cap per judge, at list price (default: %(default)s)",
    )
    flight_prepare.add_argument(
        "--wall",
        default=DEFAULT_WALL,
        help="Limit per judge: 90s, 10m, 3h (default: %(default)s)",
    )
    flight_fly = flight_sub.add_parser(
        "fly", help="Run the prepared judges, once the expectation is written"
    )
    flight_panel = flight_sub.add_parser(
        "panel", help="Seat judges 2 and 3 on a CLOSE flight, or replace a void one"
    )
    flight_panel.add_argument(
        "--because",
        metavar="REASON",
        help="Why a panel is owed when the judge did not flag CLOSE",
    )
    flight_show = flight_sub.add_parser("show", help="Print the cards again")
    for flight_verb in (flight_fly, flight_panel, flight_show):
        flight_verb.add_argument("flight", help="The flight's name")
    for flight_leaf in _subparsers(tier_flight).values():
        _leaf(flight_leaf, "agent.tier.flight.cli:cmd_flight")

    # ── mission subcommand ────────────────────────────────────────
    mission_parser = subparsers.add_parser("mission", help="Mission management")
    mission_sub = _group(mission_parser, "mission_command")

    # mission create
    create_p = _leaf(
        mission_sub.add_parser("create", parents=[wd], help="Create a new mission"),
        _here("cmd_mission_create"),
    )
    create_p.add_argument(
        "--mission_config",
        help="Load mission from YAML config (name or path; bare names resolve in cwd then missions/)",
    )
    create_p.add_argument(
        "--objective",
        help="Mission objective (required unless provided by --mission_config)",
    )
    create_p.add_argument("--principles", nargs="*", help="Guiding principles")
    create_p.add_argument(
        "--effects-profile", type=_effects_profile, choices=EFFECTS_PROFILES
    )
    create_p.add_argument("--llmvp-endpoint", help="LLMVP GraphQL endpoint URL")
    create_p.add_argument(
        "--flow-set",
        help=f"Flow set to run the mission with (default: {DEFAULT_FLOW_SET}; "
        "'auto' lets the LLM route between the routable sets in-graph)",
    )
    create_p.add_argument("--tasks", nargs="*", help="Initial task descriptions")
    create_p.add_argument(
        "--history",
        choices=HISTORY_MODES,
        default=None,
        help="History recording mode for the mission (default full)",
    )
    create_p.add_argument(
        "--top-phase",
        dest="top_phase",
        choices=TOP_PHASES,
        help="Stackable-phase ceiling: highest phase to pursue before "
        f"'complete' (default {DEFAULT_TOP_PHASE} — the full pipeline). "
        "Experiments use structural/functional for clean phase-boundary stops.",
    )
    create_p.add_argument(
        "--functional-survey",
        dest="functional_survey",
        choices=tuple(SURVEY_WORDS),
        default=None,
        help="Before the one-by-one functional sweep, play-test the whole "
        "program once and confirm the goals it shows working (default: the "
        "mission YAML's functional_survey, on when it names none)",
    )

    # mission status / pause
    _leaf(
        mission_sub.add_parser("status", parents=[wd], help="Show mission status"),
        _here("cmd_mission_status"),
    )
    _leaf(
        mission_sub.add_parser("pause", parents=[wd], help="Pause the mission"),
        _here("cmd_mission_pause"),
    )

    # mission fleet (agent/scheduler/fleet_cli.py)
    from agent.scheduler.fleet_cli import add_fleet_parser

    add_fleet_parser(mission_sub, wd)

    # knobs + mission knobs (agent/knobs_cli.py)
    from agent.knobs_cli import add_knobs_parsers

    add_knobs_parsers(subparsers, mission_sub, wd)

    # mission resume
    _leaf(
        mission_sub.add_parser("resume", parents=[wd], help="Resume a paused mission"),
        _here("cmd_mission_resume"),
    )

    # mission set-top-phase
    stp_p = _leaf(
        mission_sub.add_parser(
            "set-top-phase",
            parents=[wd],
            help="Raise/lower the mission's phase ceiling (stackable phases)",
        ),
        _here("cmd_mission_set_top_phase"),
    )
    stp_p.add_argument("phase", help="|".join(TOP_PHASES))

    # mission abort
    _leaf(
        mission_sub.add_parser("abort", parents=[wd], help="Abort the mission"),
        _here("cmd_mission_abort"),
    )

    # mission reopen
    reopen_p = _leaf(
        mission_sub.add_parser(
            "reopen",
            parents=[wd],
            help="Reopen a finished (completed/aborted) mission so `start` can run again",
        ),
        _here("cmd_mission_reopen"),
    )
    reopen_p.add_argument(
        "--add-goal",
        action="append",
        metavar="DESCRIPTION",
        help="Append a concrete goal directly (repeatable). For simple "
        "extensions that need no planning. Duplicates are skipped.",
    )
    reopen_p.add_argument(
        "--directive",
        help="Queue a high-level direction for the planning pass to decompose "
        "into structural/functional goals (brownfield design step).",
    )

    # mission message
    msg_p = _leaf(
        mission_sub.add_parser(
            "message", parents=[wd], help="Send a message to the agent"
        ),
        _here("cmd_mission_message"),
    )
    msg_p.add_argument("message", help="Message text")
    msg_p.add_argument(
        "--as-goal",
        action="store_true",
        help=(
            "Deliver the message as a new functional goal (origin=directive) "
            "instead of an advisory note. The running agent appends it at the "
            "next cycle boundary via the event pipeline."
        ),
    )

    # mission history
    _leaf(
        mission_sub.add_parser(
            "history", parents=[wd], help="Show flow execution history"
        ),
        _here("cmd_mission_history"),
    )

    # mission proposals (agent/goal_admission/)
    from agent.goal_admission.cli import add_proposals_parser

    add_proposals_parser(mission_sub, wd)

    # mission clean (agent/cleanup/)
    from agent.cleanup.cli import add_clean_parser

    add_clean_parser(mission_sub, wd)

    # ── history subcommand ────────────────────────────────────────
    from agent.history.cli import add_history_parser

    history_parser = add_history_parser(subparsers)
    history_parser.set_defaults(handler=None, help_parser=history_parser)
    for history_leaf in _subparsers(history_parser).values():
        _leaf(history_leaf, "agent.history.cli:cmd_history")

    # ── llmvp subcommand ──────────────────────────────────────────
    from agent.llmvp_cli import add_llmvp_parser

    add_llmvp_parser(subparsers)

    return parser


def resolve_handler(spec: str):
    """The function a ``"module:function"`` handler spec names."""
    import importlib

    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def main() -> None:
    args = build_parser().parse_args()
    if args.handler is None:
        args.help_parser.print_help()
        return
    resolve_handler(args.handler)(args)


if __name__ == "__main__":
    main()
