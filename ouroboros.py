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
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from agent.persistence.manager import PersistenceManager
from agent.persistence.models import (
    Event,
    MissionConfig,
    MissionState,
    NoteRecord,
)


def _resolve_working_dir(raw: str | None) -> str:
    """Absolute working directory from a CLI flag or YAML value, `~` and all.

    `~` is expanded HERE because os.path.realpath does not do it, and a
    mission YAML is the one place the tilde reaches Python unexpanded — an
    interactive shell expands `--working-dir ~/corpora/x` before argv, but
    a quoted `working_dir: "~/corpora/x"` in YAML arrives literally and
    would resolve to a directory named `~` under the repo.

    That tilde is the point: it is what lets a COMMITTED mission file name
    a corpus without naming a machine. The alternative is the absolute path
    that shipped `/Users/lah-rb/corpora/ouroboros-spectra` to a Linux box
    and cost 99 papers (see manager._rebind_working_directory).
    """
    return os.path.realpath(os.path.expanduser(raw or os.getcwd()))


def _load_mission_or_exit(args: argparse.Namespace):
    """Open the mission at --working-dir (or cwd); exit 1 when none exists.

    The shared front door for every mission-management subcommand —
    previously seven near-identical open blocks.
    """
    working_dir = _resolve_working_dir(args.working_dir)
    pm = PersistenceManager(working_dir)
    mission = pm.load_mission()
    if mission is None:
        print("No active mission found.")
        print(f"  (looked in {pm.agent_dir}/)")
        sys.exit(1)
    return pm, mission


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

        # Run pre_create commands before mission creation
        if yaml_config.pre_create:
            dry_run = (
                args.effects_profile == "dry_run"
                or yaml_config.effects_profile == "dry_run"
            )
            try:
                run_lifecycle_commands(
                    yaml_config.pre_create,
                    phase="pre_create",
                    dry_run=dry_run,
                )
            except RuntimeError as e:
                print(f"Error: {e}")
                sys.exit(1)

    # ── Resolve parameters (CLI flags override YAML) ──────────
    objective = args.objective or (yaml_config.objective if yaml_config else None)
    if not objective:
        print("Error: --objective is required (via CLI flag or YAML config)")
        sys.exit(1)

    working_dir_raw = (
        args.working_dir
        or (yaml_config.working_dir if yaml_config else None)
        or os.getcwd()
    )
    working_dir = _resolve_working_dir(working_dir_raw)

    if not os.path.isdir(working_dir):
        print(f"Error: Working directory does not exist: {working_dir}")
        sys.exit(1)

    effects_profile = (
        args.effects_profile
        or (yaml_config.effects_profile if yaml_config else None)
        or "local"
    )

    llmvp_endpoint = (
        args.llmvp_endpoint
        or (yaml_config.llmvp_endpoint if yaml_config else None)
        or "http://localhost:8008/graphql"
    )

    # Precedence: OURO_FLOW_SET env (hard override) > CLI flag > YAML > "auto".
    # "auto" (the full-local default) routes in-graph via the `classify` flow
    # (LLM picks flow_set + profile); any concrete value SKIPS routing — the
    # override path for human/API-managed runs.
    flow_set = (
        os.environ.get("OURO_FLOW_SET")
        or getattr(args, "flow_set", None)
        or (yaml_config.flow_set if yaml_config else None)
        or "auto"
    )
    from agent.flow_sets import FLOW_SETS

    if flow_set not in FLOW_SETS:
        print(f"Error: unknown flow set '{flow_set}' — known: {sorted(FLOW_SETS)}")
        sys.exit(1)

    principles = (
        args.principles or (yaml_config.principles if yaml_config else None) or []
    )

    tasks_list = args.tasks or (yaml_config.tasks if yaml_config else None) or []

    # ── Create the mission ────────────────────────────────────
    pm = PersistenceManager(working_dir)

    if pm.mission_exists():
        print(f"Error: Mission already exists at {pm.agent_dir}/mission.json")
        print("  Use 'mission abort' first, or delete .agent/ to start fresh.")
        sys.exit(1)

    pm.init_agent_dir()

    structural_mode = (
        getattr(args, "structural_mode", None)
        or (yaml_config.structural_mode if yaml_config else None)
        or "parallel"
    )

    top_phase = (
        getattr(args, "top_phase", None)
        or (yaml_config.top_phase if yaml_config else None)
        or "quality"
    )

    config = MissionConfig(
        working_directory=working_dir,
        # `mission create` builds projects: greenfield by definition. The
        # ingest/adoption path stamps "ingest" via its own flow; legacy
        # missions carry "" and keep the old inference behavior.
        origin=("ingest" if flow_set == "ingest_workspace" else "greenfield"),
        top_phase=top_phase,
        effects_profile=effects_profile,
        llmvp_endpoint=llmvp_endpoint,
        flow_set=flow_set,
        structural_mode=structural_mode,
        deep_research=(yaml_config.deep_research if yaml_config else False),
        run_until=(yaml_config.run_until if yaml_config else "cycle_budget"),
        max_cycles=(yaml_config.max_cycles if yaml_config else None),
        max_wall_clock_s=(yaml_config.max_wall_clock if yaml_config else None),
        corpus_target=(yaml_config.corpus_target if yaml_config else 0),
        polish_max_entries=(yaml_config.polish_max_entries if yaml_config else 1),
        # Per-domain routing and the synth knobs come from YAML only. Until
        # 2026-09-11 llmvp_domains was declared on both config models but
        # never copied here, so a remote lane could only be configured by
        # editing mission.json after the fact (dev/set_ocr_domain.py).
        llmvp_domains=dict(yaml_config.llmvp_domains) if yaml_config else {},
        fleet=dict(yaml_config.fleet) if yaml_config else {},
        synth=dict(yaml_config.synth) if yaml_config else {},
        history=(
            getattr(args, "history", None)
            or (yaml_config.history if yaml_config else None)
            or "full"
        ),
        history_snapshot_excludes=(
            list(yaml_config.history_snapshot_excludes) if yaml_config else []
        ),
    )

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
    charters_rel = yaml_config.charters if yaml_config else ""
    if charters_rel:
        from pathlib import Path

        from agent.actions.charters import CHARTERS_PATH, parse_charter_text

        src = Path(__file__).resolve().parent / charters_rel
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
        from agent.mission_config import run_lifecycle_commands

        print()
        dry_run = effects_profile == "dry_run"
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


def cmd_mission_fleet(args: argparse.Namespace) -> None:
    """Show or change the mission's FLEET while it runs (symmetric lanes P5).

    A change is validated against the current fleet, then queued as a
    `fleet` event: the controller applies it at its next cycle (or at the
    next start) and the worker pool reconciles its lanes -- no restart.
    """
    import json as _json

    from agent.persistence.models import Event
    from agent.scheduler.fleet import FleetError, apply_patch, desired_lanes

    pm, mission = _load_mission_or_exit(args)
    fleet = dict(getattr(mission.config, "fleet", None) or {})
    action = args.fleet_command
    if action in (None, "show"):
        if not fleet:
            print("No fleet block: the legacy lane builders decide the lanes.")
            return
        plan = desired_lanes(fleet, local_endpoint=mission.config.llmvp_endpoint)
        hosts = fleet.get("hosts") or {}
        for name, h in hosts.items():
            if name == "network":
                continue
            print(
                f"  {name:8} model={h.get('model', '-'):28} admission={h.get('admission', 'none')}"
            )
        print("  lanes: " + _json.dumps(fleet.get("lanes") or {}))
        print("  running now: " + ", ".join(ln.name for ln in plan.lanes))
        for w in plan.warnings:
            print(f"  note: {w}")
        pending = [e for e in pm.read_events() if e.type == "fleet"]
        if pending:
            print(f"  {len(pending)} fleet change(s) queued, applied at the next cycle")
        return
    if action == "eta":
        _fleet_eta(args, pm, mission, fleet)
        return
    if action == "assign":
        patch = {
            "op": "assign",
            "drain": args.drain,
            "host": args.host,
            "n": int(args.n),
        }
    elif action == "set-model":
        patch = {"op": "set_model", "host": args.host, "model": args.model}
    elif action == "set-admission":
        patch = {"op": "set_admission", "host": args.host, "admission": args.mode}
    elif action == "balancer":
        patch = _balancer_patch(args, pm, fleet)
        if patch is None:
            return
    else:
        print(f"unknown fleet command {action!r}")
        sys.exit(2)
    if not fleet:
        print(
            "This mission has no fleet block; write one first (tools/fleet.py write --union)."
        )
        sys.exit(1)
    try:
        apply_patch(fleet, patch)
    except FleetError as e:
        print(f"Rejected: {e}")
        sys.exit(1)
    pm.push_event(Event(type="fleet", payload=patch))
    print(
        f"Queued {patch}; the controller applies it at its next cycle (lanes follow, no restart)."
    )


def _fleet_eta(args: argparse.Namespace, pm, mission, fleet: dict) -> None:
    """`mission fleet eta`: hours left by the balancer's estimate -- the last
    cycle's projection (aged by the time since), or a fresh one (--fresh)."""
    import asyncio as _asyncio
    import json as _json
    import os as _os
    import time as _time

    from agent.scheduler.balancer import (
        BALANCER_STATE,
        RateBook,
        eta_report,
        explain,
        format_eta,
        measure_queues,
        read_log,
    )

    root = getattr(pm, "_working_dir", ".")
    rows = read_log(root)
    if args.fresh:
        if not fleet:
            print("No fleet block: nothing to estimate.")
            sys.exit(1)
        from agent.effects.local import LocalEffects
        from agent.scheduler.worker_pool import _disabled_lanes

        try:
            with open(_os.path.join(root, BALANCER_STATE)) as fh:
                rates = RateBook(_json.load(fh).get("rates"))
        except (OSError, ValueError):
            rates = RateBook()
        raw = _asyncio.run(measure_queues(LocalEffects(root), fleet))
        row = explain(fleet, raw, rates, disabled=set(_disabled_lanes()))
        row["at"] = _time.time()
        row["decision"] = "fresh estimate (no cycle ran)"
        rows = rows + [row]
    rep = eta_report(rows)
    if args.json:
        print(_json.dumps(rep, indent=1, default=str))
        return
    for line in format_eta(rep):
        print(line)


def _balancer_patch(args: argparse.Namespace, pm, fleet: dict):
    """The `balancer` fleet patch for `mission fleet balancer ...` (None after
    `show`, which only prints)."""
    import json as _json
    import os as _os

    from agent.scheduler.balancer import BALANCER_LOG, PROFILES, settings

    act, vals = args.balancer_action, list(args.values or [])
    if act == "show":
        cfg = settings(fleet)
        print(
            f"  balancer: {'ON' if cfg.get('enabled') else 'off'}, profile "
            f"{cfg['profile']} ({PROFILES[cfg['profile']]['about']})"
        )
        print("  limits: " + _json.dumps(cfg.get("limits") or {}))
        print(
            "  timing: "
            + ", ".join(
                f"{k}={cfg[k]}"
                for k in (
                    "period_s",
                    "dwell_s",
                    "swap_dwell_s",
                    "min_gain_h",
                    "min_gain_frac",
                    "swap_cost_h",
                )
            )
        )
        log = _os.path.join(getattr(pm, "_working_dir", "."), BALANCER_LOG)
        if _os.path.exists(log):
            last = open(log).read().strip().splitlines()[-1:]
            if last:
                row = _json.loads(last[0])
                print(f"  last cycle: {row.get('decision')}")
                cur, best = row.get("current") or {}, row.get("best") or {}
                print(f"    now:  {cur.get('lanes')} -> {cur.get('makespan_h')} h")
                print(
                    f"    best: {best.get('lanes')} {best.get('models') if best.get('swaps') else ''}"
                    f" -> {best.get('makespan_h')} h"
                )
        return None
    if act in ("on", "off"):
        return {"op": "balancer", "set": {"enabled": act == "on"}}
    if act == "profile":
        if len(vals) != 1 or vals[0] not in PROFILES:
            print(f"profile: one of {sorted(PROFILES)}")
            sys.exit(2)
        return {"op": "balancer", "set": {"profile": vals[0]}}
    if act == "limit":
        try:
            if len(vals) == 2 and vals[0] == "total":
                change = {"total": int(vals[1])}
            elif len(vals) == 2:
                change = {"hosts": {vals[0]: {"total": int(vals[1])}}}
            elif len(vals) == 3:
                change = {"hosts": {vals[0]: {"drains": {vals[1]: int(vals[2])}}}}
            else:
                raise ValueError
        except ValueError:
            print("limit total N | limit HOST N | limit HOST DRAIN N")
            sys.exit(2)
        return {"op": "balancer", "set": {"limits": change}}
    if act == "set":
        if not args.file:
            print("set --file BLOCK.json")
            sys.exit(2)
        return {"op": "balancer", "set": _json.load(open(args.file))}
    print(f"unknown balancer action {act!r}")
    sys.exit(2)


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
        from agent.flow_sets import PHASE_RANKS

        top = str(getattr(mission.config, "top_phase", "") or "quality")
        done_at = str(getattr(mission, "completed_at_phase", "") or "quality")
        if PHASE_RANKS.get(top, 0) > PHASE_RANKS.get(done_at, 0):
            mission.status = "active"
            # Seed the flags this mission ALREADY earned. Completing at a phase
            # means every rule at or below its rank was satisfied; without this
            # the reopen re-verifies each tier below the new ceiling from
            # scratch, which is the opposite of what stacking promises.
            from agent.flow_sets import flags_satisfied_at, get_flow_set

            _spec = get_flow_set(
                str(getattr(mission.config, "flow_set", "") or "code_core")
            ).phases
            _seeded = [
                f
                for f in flags_satisfied_at(done_at, _spec)
                if not getattr(mission, f, False)
            ]
            for _flag in _seeded:
                setattr(mission, _flag, True)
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
            if _seeded:
                print(f"   Already earned at '{done_at}': {', '.join(_seeded)}")
        else:
            print(
                f"Mission completed at top_phase '{done_at}' and the ceiling "
                f"is not higher ('{top}'). Raise it first: "
                f"mission set-top-phase <phase>"
            )
    else:
        print(f"Mission is '{mission.status}'. Cannot resume.")
        sys.exit(1)


def cmd_mission_set_top_phase(args: argparse.Namespace) -> None:
    """Set the mission's phase ceiling (see flow_sets.PHASE_RANKS)."""
    from agent.flow_sets import PHASE_RANKS

    pm, mission = _load_mission_or_exit(args)
    phase = args.phase
    if phase not in PHASE_RANKS:
        print(f"Unknown phase {phase!r}. Choose from: {', '.join(PHASE_RANKS)}")
        sys.exit(1)
    old = getattr(mission.config, "top_phase", "quality")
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
    # handle_events re-appends the note (and the goal, for --as-goal) inside
    # the process at the next cycle boundary.
    note = NoteRecord(content=message, source_flow="user_message")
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


def cmd_lint(args: argparse.Namespace) -> None:
    """Run flow contract validation."""
    from agent.blueprint.analyzer import analyze
    from agent.blueprint.lint import lint_flows

    try:
        ir = analyze()
    except Exception as e:
        print(f"Error analyzing flows: {e}")
        sys.exit(1)

    results = lint_flows(ir, verbose=args.verbose)

    # Filter by flow if specified
    if args.flow:
        results = [r for r in results if r.flow == args.flow]

    for r in results:
        print(str(r))

    errors = [r for r in results if r.level == "ERROR"]
    warnings = [r for r in results if r.level == "WARNING"]
    infos = [r for r in results if r.level == "INFO"]

    print(f"\n{len(errors)} errors, {len(warnings)} warnings", end="")
    if args.verbose:
        print(f", {len(infos)} info")
    else:
        print()

    if errors:
        sys.exit(1)


def cmd_start(args: argparse.Namespace) -> None:
    """Start the agent on an active mission."""
    working_dir = _resolve_working_dir(args.working_dir)
    pm = PersistenceManager(working_dir)

    mission = pm.load_mission()
    if mission is None:
        print("No active mission found.")
        print(f"  (looked in {pm.agent_dir}/)")
        print("  Use 'ouroboros.py mission create' first.")
        sys.exit(1)

    if mission.status not in ("active", "paused"):
        print(f"Mission is '{mission.status}'. Cannot start.")
        sys.exit(1)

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
    print(f"   Working dir: {working_dir}")
    print(f"   LLMVP: {mission.config.llmvp_endpoint}")
    # Code-liveness stamp: a long-running agent process keeps the code it
    # started with. Recording the SHA here makes "were the fixes actually
    # in that run?" answerable from the log instead of from memory (the
    # 2026-07-16 bossgame A/B ran 32h on pre-fix code, undetected).
    agent_sha = ""
    try:
        import subprocess as _sp

        repo = os.path.dirname(os.path.abspath(__file__))
        sha = _sp.run(
            ["git", "-C", repo, "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        agent_sha = sha
        dirty = bool(
            _sp.run(
                ["git", "-C", repo, "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        )
        if sha:
            print(f"   Agent code: {sha}{' (dirty)' if dirty else ''}")
    except Exception:
        pass
    print()

    # History recording mode: OURO_HISTORY env > --history > mission config
    # > "full". The retired --trace-* flags are accepted and do nothing.
    from agent.mission_config import resolve_history_mode

    if getattr(args, "trace_thinking", False) or getattr(args, "trace_prompts", False):
        print(
            "   note: --trace-thinking/--trace-prompts are retired — recording "
            "is on by default; use --history metrics|off to reduce it"
        )
    try:
        history_mode = resolve_history_mode(
            getattr(args, "history", None), getattr(mission.config, "history", None)
        )
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"   History: {history_mode} (.agent/history/)")

    # Entry flow derives from the mission's flow set (registry, not
    # persisted — getattr keeps pre-flow-set mission.json files working).
    from agent.flow_sets import get_flow_set

    flow_set = get_flow_set(getattr(mission.config, "flow_set", "code_core"))
    print(f"   Flow set: {flow_set.name} (entry: {flow_set.entry_flow})")

    # Build effects
    from agent.effects.local import LocalEffects
    from agent.history.store import HistoryLocked

    effects = LocalEffects(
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

    # Resolve flows directory
    flows_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flows")
    prompts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")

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
    # event loop + drain; see agent/mission_runner.py).
    from agent.mission_runner import run_mission_isolated

    # Resumable-park replay (epoch v2.0): a budget park lands at the
    # work→entry boundary BEFORE the entry flow books the finished flow's
    # report; the tail-call inputs were persisted as pending_return. Replay
    # them here (clearing first, so a crash mid-run cannot replay twice) and
    # the report books exactly as if the process had continued.
    entry_inputs = None
    pending = dict(getattr(mission, "pending_return", {}) or {})
    if pending:
        mission.pending_return = {}
        pm.save_mission(mission)
        pending["mission_id"] = mission.id
        entry_inputs = pending
        print(f"   Resuming with pending return ({len(pending)} key(s))")

    try:
        outcome = run_mission_isolated(
            effects,
            mission_id=mission.id,
            entry_flow=flow_set.entry_flow,
            max_cycles=max_cycles,
            max_wall_clock_s=max_wall_clock_s,
            flows_dir=flows_dir,
            prompts_dir=prompts_dir,
            entry_inputs=entry_inputs,
        )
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
    working_dir = _resolve_working_dir(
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
        or "http://localhost:8008/graphql"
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

    flows_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "flows")
    try:
        compiled_path, flow_count = compile_flows(flows_dir)
    except FlowCompileError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"Done. {compiled_path} generated.")
    print(f"Flow count: {flow_count}")


def cmd_lint_flows(args: argparse.Namespace) -> None:
    """Run the comprehensive flow context linter (agent/flow_lint.py)."""
    from agent.flow_lint import lint

    project_root = os.path.dirname(os.path.abspath(__file__))
    compiled_path = (
        args.compiled
        if getattr(args, "compiled", None)
        else os.path.join(project_root, "flows", "compiled.json")
    )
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


def cmd_smoke(args: argparse.Namespace) -> None:
    """Run the smoke test suite against compiled.json."""
    import subprocess

    project_root = os.path.dirname(os.path.abspath(__file__))
    smoke_script = os.path.join(project_root, "dev", "smoke_test.py")

    if not os.path.exists(smoke_script):
        print(f"Error: smoke test not found: {smoke_script}")
        sys.exit(1)

    compiled_path = os.path.join(project_root, "flows", "compiled.json")
    if not os.path.exists(compiled_path):
        print(
            f"Error: {compiled_path} not found. Run 'ouroboros.py cue-compile' first."
        )
        sys.exit(1)

    env = os.environ.copy()
    env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, smoke_script], cwd=project_root, env=env)
    sys.exit(result.returncode)


def cmd_cli_smoke(args: argparse.Namespace) -> None:
    """Exercise --help on every subcommand; catches import-chain rot."""
    import subprocess

    project_root = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(project_root, "dev", "cli_smoke.py")

    if not os.path.exists(script):
        print(f"Error: CLI smoke script not found: {script}")
        sys.exit(1)

    env = os.environ.copy()
    env["PYTHONPATH"] = project_root + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run([sys.executable, script], cwd=project_root, env=env)
    sys.exit(result.returncode)


def _llmvp_graphql(endpoint: str, query: str, variables: dict | None = None) -> dict:
    """POST one GraphQL request to LLMVP; exits with the error on failure.

    No client timeout — a model swap legitimately holds the request open
    for minutes while weights load."""
    import httpx

    try:
        resp = httpx.post(
            endpoint,
            json={"query": query, "variables": variables or {}},
            timeout=None,
        )
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPError as exc:
        print(f"Error: cannot reach LLMVP at {endpoint}: {exc}")
        sys.exit(1)
    if data.get("errors"):
        msgs = "; ".join(e.get("message", str(e)) for e in data["errors"])
        print(f"Error from LLMVP: {msgs}")
        sys.exit(1)
    return data["data"]


def cmd_llmvp_peek(args: argparse.Namespace) -> None:
    """Show what generations in flight have produced so far (LLMVP's peek).

    One shot by default; ``--follow`` re-reads every ``--interval`` seconds
    and prints only what each row added since the last read."""
    import time as _time

    query = (
        "query($id: String, $tail: Int, $recent: Boolean!) { "
        "peek(requestId: $id, tail: $tail, recent: $recent) { requestId key "
        "state elapsedSeconds now thinking answer thinkingChars answerChars "
        "rawChars } }"
    )

    def read(tail):
        return _llmvp_graphql(
            args.endpoint,
            query,
            {"id": args.request_id, "tail": tail, "recent": bool(args.recent)},
        )["peek"]

    def header(row) -> str:
        return (
            f"── {row['key']}  {row['state']}  {row['elapsedSeconds']:.0f}s  "
            f"now={row['now']}  thinking {row['thinkingChars']:,} / answer "
            f"{row['answerChars']:,} chars"
        )

    if not args.follow:
        rows = read(args.tail)
        if not rows:
            print(
                "nothing in flight"
                + ("" if args.recent else " (--recent for finished)")
            )
        for row in rows:
            print(header(row))
            if row["thinking"]:
                print("[thinking]\n" + row["thinking"])
            if row["answer"]:
                print("[answer]\n" + row["answer"])
        return

    seen: dict = {}  # key -> (thinking chars, answer chars) already printed
    done: set = set()
    try:
        while True:
            rows = [r for r in read(None) if r["key"] not in done]
            present = {r["key"] for r in rows}
            for key in [k for k in seen if k not in present and k not in done]:
                print(f"\n── {key} ended")  # gone from flight, not asked by id
                done.add(key)
            for row in rows:
                t0, a0 = seen.get(row["key"], (None, None))
                if t0 is None:
                    print(header(row))
                    keep = args.tail or 0
                    t0 = max(0, row["thinkingChars"] - keep) if keep else 0
                    a0 = max(0, row["answerChars"] - keep) if keep else 0
                new_t, new_a = row["thinking"][t0:], row["answer"][a0:]
                if new_t:
                    print(new_t, end="", flush=True)
                if new_a:
                    if a0 == 0:
                        print("\n[answer]")
                    print(new_a, end="", flush=True)
                seen[row["key"]] = (row["thinkingChars"], row["answerChars"])
                if row["state"] != "generating":
                    print(f"\n── {row['key']} {row['state']}")
                    done.add(row["key"])
            if args.request_id and seen and all(k in done for k in seen):
                return
            _time.sleep(args.interval)
    except KeyboardInterrupt:
        print()


def cmd_llmvp_models(args: argparse.Namespace) -> None:
    """List the server's swappable model configs."""
    data = _llmvp_graphql(
        args.endpoint,
        "{ models { name family ggufSizeGb weightsPresent active provider error } }",
    )
    for m in data["models"]:
        marker = "→" if m["active"] else " "
        note = (
            "MISSING WEIGHTS"
            if not m["weightsPresent"] and not m["error"]
            else (m["error"] or "")
        )
        size = (
            f"{m['ggufSizeGb']:7.1f} GB"
            if m["provider"] == "local_llama"
            else f"{'remote':>10s}"
        )
        print(f"{marker} {m['name']:32s} {m['family']:9s} {size}  {note}")


def cmd_llmvp_swap(args: argparse.Namespace) -> None:
    """Hotswap the served model to a named config (waits for completion)."""
    print(f"Swapping LLMVP to {args.name!r} (drain {args.drain_s:.0f}s) …")
    data = _llmvp_graphql(
        args.endpoint,
        """
        mutation($name: String!, $drainS: Float!) {
          swapModel(name: $name, drainS: $drainS) {
            ok name previous noop rolledBack drainForced
            expiredSessions evictedStreams teardownMs loadMs totalMs error
          }
        }
        """,
        {"name": args.name, "drainS": args.drain_s},
    )
    r = data["swapModel"]
    if r["noop"]:
        print(f"Already serving {r['name']} — nothing to do.")
        return
    if r["ok"]:
        print(
            f"✅ {r['previous']} → {r['name']} in {r['totalMs'] / 1000:.1f}s "
            f"(teardown {r['teardownMs'] / 1000:.1f}s, load {r['loadMs'] / 1000:.1f}s)"
        )
        if r["drainForced"]:
            print(
                f"   drain forced: {r['expiredSessions']} sessions expired, "
                f"{r['evictedStreams']} streams evicted"
            )
    else:
        state = "rolled back to previous model" if r["rolledBack"] else "MODELLESS"
        print(f"❌ swap failed ({state}): {r['error']}")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="ouroboros",
        description="Ouroboros — flow-driven autonomous coding agent",
    )
    subparsers = parser.add_subparsers(dest="command")

    # ── start subcommand ──────────────────────────────────────────
    start_p = subparsers.add_parser("start", help="Start the agent on a mission")
    start_p.add_argument("--working-dir", help="Working directory (default: cwd)")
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
        choices=["full", "metrics", "off"],
        default=None,
        help="History recording for this run (default: mission config, else "
        "full — every turn's prompt/response/thinking, every workspace "
        "change; metrics = numbers only; off = in-memory ledger only). "
        "OURO_HISTORY env overrides.",
    )
    # Retired 2026-09-24: recording is on by default. Accepted so old
    # invocations keep working; they change nothing.
    start_p.add_argument(
        "--trace-thinking", action="store_true", help=argparse.SUPPRESS
    )
    start_p.add_argument("--trace-prompts", action="store_true", help=argparse.SUPPRESS)

    # ── blueprint subcommand ──────────────────────────────────────
    bp_p = subparsers.add_parser("blueprint", help="Generate architectural blueprint")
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
    trace_p = subparsers.add_parser("trace", help="View runtime trace summaries")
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
    trace_p.add_argument("--working-dir", help="Working directory (default: cwd)")

    # ── lint subcommand ───────────────────────────────────────────
    lint_p = subparsers.add_parser("lint", help="Run flow contract validation")
    lint_p.add_argument("--flow", help="Lint a specific flow (default: all)")
    lint_p.add_argument(
        "--verbose", action="store_true", help="Show all checks, not just warnings"
    )

    # ── cue-compile subcommand ────────────────────────────────────
    subparsers.add_parser(
        "cue-compile", help="Validate CUE schemas and compile flows to compiled.json"
    )

    # ── lint-flows subcommand ─────────────────────────────────────
    lf_p = subparsers.add_parser(
        "lint-flows", help="Run comprehensive flow context linter"
    )
    lf_p.add_argument("--verbose", action="store_true", help="Show all checks")
    lf_p.add_argument(
        "--compiled", help="Path to compiled.json (default: flows/compiled.json)"
    )

    # ── smoke subcommand ──────────────────────────────────────────
    subparsers.add_parser("smoke", help="Run smoke test suite against compiled flows")

    # ── cli-smoke subcommand ──────────────────────────────────────
    subparsers.add_parser(
        "cli-smoke",
        help="Exercise --help on every subcommand (catches import rot)",
    )

    # ── chat-serve subcommand ─────────────────────────────────────
    cs_p = subparsers.add_parser(
        "chat-serve",
        help="Serve the middle-manager chat: page at /, GraphQL at /graphql",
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
        help="Directory for chat state (default: YAML value or ~/ouroboros-runs/chat)",
    )
    cs_p.add_argument(
        "--port", type=int, help="Port to serve on (default: YAML port or 8009)"
    )
    cs_p.add_argument(
        "--llmvp-endpoint",
        help="LLMVP GraphQL endpoint (default: YAML value or localhost:8008)",
    )

    # ── tier subcommand ───────────────────────────────────────────
    tier_parser = subparsers.add_parser(
        "tier", help="Run a tier batch (serial model arms, blind-staged per arm)"
    )
    tier_sub = tier_parser.add_subparsers(dest="tier_command")

    tier_run = tier_sub.add_parser("run", help="Start a batch (detaches by default)")
    tier_run.add_argument(
        "--models",
        required=True,
        help="Comma-separated config names, run in this order",
    )
    tier_run.add_argument("--mission", default="game_challenge_tier")
    tier_run.add_argument("--wall", default="2h", help="Per-arm backstop")
    tier_run.add_argument("--top-phase", default="quality")
    tier_run.add_argument(
        "--budget-h",
        type=float,
        default=11.0,
        help="Stop STARTING new arms past this many hours",
    )
    # Contemplator arms are governed by a 30-cycle cap and a 4h safety wall
    # (TIER_RUBRIC v2 §2), NOT by --wall — which is why passing --wall to a
    # contemplator silently does nothing. These raise those governors for a
    # deliberate completion run; the batch header and STATE.json both mark
    # such an arm OFF-PROTOCOL and not cycle-comparable.
    tier_run.add_argument(
        "--contemplator-cycles",
        type=int,
        default=None,
        help="Override the 30-cycle contemplator cap (off-protocol)",
    )
    tier_run.add_argument(
        "--contemplator-wall",
        default=None,
        help="Override the 4h contemplator safety wall (off-protocol)",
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

    tier_sub.add_parser("status", help="Current arm, progress, and what has staged")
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
    tier_resume.add_argument("--top-phase", default="quality")
    tier_resume.add_argument("--budget-h", type=float, default=11.0)

    tier_sub.add_parser(
        "skip", help="Abandon the current arm, stage what exists, continue"
    )
    tier_sub.add_parser("stop", help="Let the current arm finish, then end the chain")
    tier_sub.add_parser("force-stop", help="Abandon the current arm AND end the chain")

    # ── mission subcommand ────────────────────────────────────────
    mission_parser = subparsers.add_parser("mission", help="Mission management")
    mission_sub = mission_parser.add_subparsers(dest="mission_command")

    # mission create
    create_p = mission_sub.add_parser("create", help="Create a new mission")
    create_p.add_argument(
        "--mission_config",
        help="Load mission from YAML config (name or path; bare names resolve in cwd then missions/)",
    )
    create_p.add_argument(
        "--objective",
        help="Mission objective (required unless provided by --mission_config)",
    )
    create_p.add_argument("--working-dir", help="Working directory (default: cwd)")
    create_p.add_argument("--principles", nargs="*", help="Guiding principles")
    create_p.add_argument(
        "--effects-profile", choices=["local", "git_managed", "dry_run"]
    )
    create_p.add_argument("--llmvp-endpoint", help="LLMVP GraphQL endpoint URL")
    create_p.add_argument(
        "--flow-set",
        help="Flow set to run the mission with (default: 'auto' — the LLM routes "
        "ops vs code_core in-graph; name a set to skip routing)",
    )
    create_p.add_argument("--tasks", nargs="*", help="Initial task descriptions")
    create_p.add_argument(
        "--history",
        choices=["full", "metrics", "off"],
        default=None,
        help="History recording mode for the mission (default full)",
    )
    create_p.add_argument(
        "--top-phase",
        dest="top_phase",
        choices=[
            "structural",
            "environment",
            "functional",
            "test_suite",
            "quality",
            "polish",
        ],
        help="Stackable-phase ceiling: highest phase to pursue before "
        "'complete' (default quality — the full pipeline). Experiments use "
        "structural/functional for clean phase-boundary stops.",
    )

    # mission status
    status_p = mission_sub.add_parser("status", help="Show mission status")
    status_p.add_argument("--working-dir", help="Working directory (default: cwd)")

    # mission pause
    pause_p = mission_sub.add_parser("pause", help="Pause the mission")
    pause_p.add_argument("--working-dir", help="Working directory (default: cwd)")

    # mission fleet (symmetric lanes: which drains run on which hosts, live)
    fleet_p = mission_sub.add_parser(
        "fleet", help="Show or change which drains run on which inference hosts (live)"
    )
    fleet_p.add_argument("--working-dir", help="Working directory (default: cwd)")
    fleet_sub = fleet_p.add_subparsers(dest="fleet_command")
    fs_show = fleet_sub.add_parser(
        "show", help="Hosts, models, assignments, running lanes"
    )
    fs_show.add_argument("--working-dir", help="Working directory (default: cwd)")
    fs_assign = fleet_sub.add_parser("assign", help="Run N lanes of DRAIN on HOST")
    fs_assign.add_argument("drain")
    fs_assign.add_argument("host")
    fs_assign.add_argument("n", type=int)
    fs_assign.add_argument("--working-dir", help="Working directory (default: cwd)")
    fs_model = fleet_sub.add_parser(
        "set-model", help="Swap HOST to MODEL (lanes follow)"
    )
    fs_model.add_argument("host")
    fs_model.add_argument("model")
    fs_model.add_argument("--working-dir", help="Working directory (default: cwd)")
    fs_adm = fleet_sub.add_parser(
        "set-admission", help="none | liveness | full for HOST"
    )
    fs_adm.add_argument("host")
    fs_adm.add_argument("mode", choices=("none", "liveness", "full"))
    fs_adm.add_argument("--working-dir", help="Working directory (default: cwd)")
    fs_eta = fleet_sub.add_parser(
        "eta",
        help="The balancer's estimate of the hours left until the owed work is done",
    )
    fs_eta.add_argument(
        "--fresh",
        action="store_true",
        help="measure the queues now (~3 s) instead of reading the last cycle",
    )
    fs_eta.add_argument("--json", action="store_true", help="the raw report")
    fs_eta.add_argument("--working-dir", help="Working directory (default: cwd)")
    fs_bal = fleet_sub.add_parser(
        "balancer",
        help="The makespan balancer: show | on | off | profile NAME | "
        "limit total N | limit HOST N | limit HOST DRAIN N | set --file F.json",
    )
    fs_bal.add_argument(
        "balancer_action", choices=("show", "on", "off", "profile", "limit", "set")
    )
    fs_bal.add_argument("values", nargs="*")
    fs_bal.add_argument("--file", help="set: a JSON balancer block to merge")
    fs_bal.add_argument("--working-dir", help="Working directory (default: cwd)")

    # mission resume
    resume_p = mission_sub.add_parser("resume", help="Resume a paused mission")
    resume_p.add_argument("--working-dir", help="Working directory (default: cwd)")

    # mission set-top-phase
    stp_p = mission_sub.add_parser(
        "set-top-phase",
        help="Raise/lower the mission's phase ceiling (stackable phases)",
    )
    stp_p.add_argument(
        "phase", help="structural|environment|functional|test_suite|quality|polish"
    )
    stp_p.add_argument("--working-dir", help="Working directory (default: cwd)")

    # mission abort
    abort_p = mission_sub.add_parser("abort", help="Abort the mission")
    abort_p.add_argument("--working-dir", help="Working directory (default: cwd)")

    # mission reopen
    reopen_p = mission_sub.add_parser(
        "reopen",
        help="Reopen a finished (completed/aborted) mission so `start` can run again",
    )
    reopen_p.add_argument("--working-dir", help="Working directory (default: cwd)")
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
    msg_p = mission_sub.add_parser("message", help="Send a message to the agent")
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
    msg_p.add_argument("--working-dir", help="Working directory (default: cwd)")

    # mission history
    hist_p = mission_sub.add_parser("history", help="Show flow execution history")
    hist_p.add_argument("--working-dir", help="Working directory (default: cwd)")

    # ── history subcommand ────────────────────────────────────────
    from agent.history.cli import add_history_parser

    history_parser = add_history_parser(subparsers)

    # ── llmvp subcommand ──────────────────────────────────────────
    llmvp_parser = subparsers.add_parser(
        "llmvp", help="LLMVP server operations (model catalog, hotswap, peek)"
    )
    llmvp_sub = llmvp_parser.add_subparsers(dest="llmvp_command")
    _default_endpoint = "http://localhost:8008/graphql"

    models_p = llmvp_sub.add_parser("models", help="List swappable model configs")
    models_p.add_argument("--endpoint", default=_default_endpoint)

    peek_p = llmvp_sub.add_parser(
        "peek", help="Show what generations in flight have produced so far"
    )
    peek_p.add_argument("--request-id", default=None, help="One request (or key)")
    peek_p.add_argument(
        "--tail", type=int, default=None, help="Only the last N characters"
    )
    peek_p.add_argument(
        "--recent", action="store_true", help="Also the last finished generations"
    )
    peek_p.add_argument(
        "--follow", action="store_true", help="Keep reading; print only new text"
    )
    peek_p.add_argument("--interval", type=float, default=2.0)
    peek_p.add_argument("--endpoint", default=_default_endpoint)

    swap_p = llmvp_sub.add_parser(
        "swap", help="Hotswap the served model to a named config"
    )
    swap_p.add_argument("name", help="Config name (llmvp/configs/{name}.yaml)")
    swap_p.add_argument("--endpoint", default=_default_endpoint)
    swap_p.add_argument(
        "--drain-s",
        type=float,
        default=60.0,
        help="Finish window for in-flight work before force-clear (default 60)",
    )

    args = parser.parse_args()

    if args.command == "start":
        cmd_start(args)
    elif args.command == "blueprint":
        from agent.blueprint.cli import cmd_blueprint

        cmd_blueprint(args)
    elif args.command == "trace":
        from agent.trace_cli import cmd_trace

        cmd_trace(args)
    elif args.command == "lint":
        cmd_lint(args)
    elif args.command == "cue-compile":
        cmd_cue_compile(args)
    elif args.command == "lint-flows":
        cmd_lint_flows(args)
    elif args.command == "smoke":
        cmd_smoke(args)
    elif args.command == "cli-smoke":
        cmd_cli_smoke(args)
    elif args.command == "chat-serve":
        cmd_chat_serve(args)
    elif args.command == "tier":
        if not args.tier_command:
            tier_parser.print_help()
        else:
            from agent.tier.cli import cmd_tier

            cmd_tier(args)
    elif args.command == "mission":
        dispatch = {
            "create": cmd_mission_create,
            "status": cmd_mission_status,
            "pause": cmd_mission_pause,
            "resume": cmd_mission_resume,
            "fleet": cmd_mission_fleet,
            "abort": cmd_mission_abort,
            "set-top-phase": cmd_mission_set_top_phase,
            "reopen": cmd_mission_reopen,
            "message": cmd_mission_message,
            "history": cmd_mission_history,
        }
        handler = dispatch.get(args.mission_command)
        if handler:
            handler(args)
        else:
            mission_parser.print_help()
    elif args.command == "history":
        if not getattr(args, "history_command", None):
            history_parser.print_help()
        else:
            from agent.history.cli import cmd_history

            cmd_history(args)
    elif args.command == "llmvp":
        dispatch = {
            "models": cmd_llmvp_models,
            "peek": cmd_llmvp_peek,
            "swap": cmd_llmvp_swap,
        }
        handler = dispatch.get(args.llmvp_command)
        if handler:
            handler(args)
        else:
            llmvp_parser.print_help()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
