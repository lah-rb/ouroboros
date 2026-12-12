"""`ouroboros.py mission fleet`: show or change which drains run on which
inference hosts while a mission runs (symmetric lanes P5), the balancer's
estimate of the hours left (`eta`) and its settings (`balancer`)."""

from __future__ import annotations

import argparse
import sys

from agent.cli_common import load_mission_or_exit, working_dir_parser


def _leaf(parser: argparse.ArgumentParser, handler: str) -> argparse.ArgumentParser:
    """Bind a command's parser to its handler spec (ouroboros.run_handler)."""
    parser.set_defaults(handler=handler)
    return parser


def add_fleet_parser(mission_sub, wd: argparse.ArgumentParser) -> None:
    """The `mission fleet` command and its sub-commands under `mission`."""
    # mission fleet (symmetric lanes: which drains run on which hosts, live).
    # `fleet` takes --working-dir itself and so does each fleet sub-command;
    # theirs default to SUPPRESS so `fleet --working-dir X show` keeps X.
    fleet_wd = working_dir_parser(default=argparse.SUPPRESS)
    fleet_handler = f"{__name__}:cmd_mission_fleet"
    fleet_p = _leaf(
        mission_sub.add_parser(
            "fleet",
            parents=[wd],
            help="Show or change which drains run on which inference hosts (live)",
        ),
        fleet_handler,
    )
    fleet_sub = fleet_p.add_subparsers(dest="fleet_command")
    _leaf(
        fleet_sub.add_parser(
            "show", parents=[fleet_wd], help="Hosts, models, assignments, running lanes"
        ),
        fleet_handler,
    )
    fs_assign = _leaf(
        fleet_sub.add_parser(
            "assign", parents=[fleet_wd], help="Run N lanes of DRAIN on HOST"
        ),
        fleet_handler,
    )
    fs_assign.add_argument("drain")
    fs_assign.add_argument("host")
    fs_assign.add_argument("n", type=int)
    fs_model = _leaf(
        fleet_sub.add_parser(
            "set-model", parents=[fleet_wd], help="Swap HOST to MODEL (lanes follow)"
        ),
        fleet_handler,
    )
    fs_model.add_argument("host")
    fs_model.add_argument("model")
    from agent.scheduler.fleet import ADMISSION

    fs_adm = _leaf(
        fleet_sub.add_parser(
            "set-admission",
            parents=[fleet_wd],
            help=f"{' | '.join(ADMISSION)} for HOST",
        ),
        fleet_handler,
    )
    fs_adm.add_argument("host")
    fs_adm.add_argument("mode", choices=ADMISSION)
    from agent.roles import ROLE_DEFAULTS

    fs_role = _leaf(
        fleet_sub.add_parser(
            "set-role",
            parents=[fleet_wd],
            help="Set KEY of ROLE (the non-lane work: agent/roles.py) to VALUE",
        ),
        fleet_handler,
    )
    fs_role.add_argument("role", choices=sorted(ROLE_DEFAULTS))
    fs_role.add_argument("key")
    fs_role.add_argument("value")
    fs_eta = _leaf(
        fleet_sub.add_parser(
            "eta",
            parents=[fleet_wd],
            help="The balancer's estimate of the hours left until the owed work is done",
        ),
        fleet_handler,
    )
    fs_eta.add_argument(
        "--fresh",
        action="store_true",
        help="measure the queues now (~3 s) instead of reading the last cycle",
    )
    fs_eta.add_argument("--json", action="store_true", help="the raw report")
    fs_bal = _leaf(
        fleet_sub.add_parser(
            "balancer",
            parents=[fleet_wd],
            help="The makespan balancer: show | on | off | profile NAME | "
            "limit total N | limit HOST N | limit HOST DRAIN N | set --file F.json",
        ),
        fleet_handler,
    )
    fs_bal.add_argument(
        "balancer_action", choices=("show", "on", "off", "profile", "limit", "set")
    )
    fs_bal.add_argument("values", nargs="*")
    fs_bal.add_argument("--file", help="set: a JSON balancer block to merge")


def cmd_mission_fleet(args: argparse.Namespace) -> None:
    """Show or change the mission's FLEET while it runs (symmetric lanes P5).

    A change is validated against the current fleet, then queued as a
    `fleet` event: the controller applies it at its next cycle (or at the
    next start) and the worker pool reconciles its lanes -- no restart.
    """
    import json as _json

    from agent.persistence.models import Event
    from agent.scheduler.fleet import (
        NO_FLEET_MESSAGE,
        FleetError,
        apply_patch,
        assign_patch,
        desired_lanes,
    )

    pm, mission = load_mission_or_exit(args)
    fleet = dict(getattr(mission.config, "fleet", None) or {})
    action = args.fleet_command
    if action in (None, "show"):
        if not fleet:
            print(NO_FLEET_MESSAGE)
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
        from agent.roles import ROLE_DEFAULTS, role

        for name in ROLE_DEFAULTS:
            print(f"  role {name}: " + _json.dumps(role(name, fleet)))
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
        patch = assign_patch(args.drain, args.host, args.n)
    elif action == "set-model":
        patch = {"op": "set_model", "host": args.host, "model": args.model}
    elif action == "set-admission":
        patch = {"op": "set_admission", "host": args.host, "admission": args.mode}
    elif action == "set-role":
        patch = _role_patch(args)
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


def _role_patch(args: argparse.Namespace) -> dict:
    """The `set_role` patch for `mission fleet set-role ROLE KEY VALUE` (an
    int-valued key takes an int)."""
    from agent.roles import ROLE_DEFAULTS

    value: object = args.value
    if isinstance(ROLE_DEFAULTS[args.role].get(args.key), int):
        try:
            value = int(args.value)
        except ValueError:
            print(f"{args.role}.{args.key} takes a whole number")
            sys.exit(2)
    return {"op": "set_role", "role": args.role, "set": {args.key: value}}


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
        fleet_priors,
        explain,
        format_eta,
        measure_queues,
        read_log,
    )

    root = pm.working_directory
    rows = read_log(root)
    if args.fresh:
        if not fleet:
            print("No fleet block: nothing to estimate.")
            sys.exit(1)
        from agent.effects.local import LocalEffects
        from agent.scheduler.fleet import disabled_lanes

        try:
            with open(_os.path.join(root, BALANCER_STATE)) as fh:
                rates = RateBook(_json.load(fh).get("rates"), fleet_priors(fleet))
        except (OSError, ValueError):
            rates = RateBook(priors=fleet_priors(fleet))
        raw = _asyncio.run(measure_queues(LocalEffects(root), fleet))
        row = explain(fleet, raw, rates, disabled=disabled_lanes())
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

    from agent.scheduler.balancer import PROFILES, last_row, settings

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
        row = last_row(pm.working_directory)
        if row is not None:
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
