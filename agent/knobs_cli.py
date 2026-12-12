"""`ouroboros.py knobs` (the knob registry, agent/knobs.py, with each knob's
value now and its source) and `ouroboros.py mission knobs` (a mission's run
knobs, changed live through a `knobs` event)."""

from __future__ import annotations

import argparse
import json
import sys

from agent.cli_common import resolve_working_dir, working_dir_parser


def _leaf(parser: argparse.ArgumentParser, handler: str) -> argparse.ArgumentParser:
    """Bind a command's parser to its handler spec (ouroboros.run_handler)."""
    parser.set_defaults(handler=handler)
    return parser


def add_knobs_parsers(subparsers, mission_sub, wd: argparse.ArgumentParser) -> None:
    """`knobs` at the top level and `mission knobs {show,set,unset}`."""
    k_p = _leaf(
        subparsers.add_parser(
            "knobs",
            parents=[wd],
            help="Every knob: scope, default, the value now and where it came from",
        ),
        f"{__name__}:cmd_knobs",
    )
    k_p.add_argument("--json", action="store_true", help="One JSON row per knob")
    handler = f"{__name__}:cmd_mission_knobs"
    mk_wd = working_dir_parser(default=argparse.SUPPRESS)
    mk_p = _leaf(
        mission_sub.add_parser(
            "knobs", parents=[wd], help="Show or change the mission's run knobs (live)"
        ),
        handler,
    )
    mk_sub = mk_p.add_subparsers(dest="knobs_command")
    _leaf(
        mk_sub.add_parser("show", parents=[mk_wd], help="The knobs the mission sets"),
        handler,
    )
    set_p = _leaf(
        mk_sub.add_parser("set", parents=[mk_wd], help="Set run knob NAME to VALUE"),
        handler,
    )
    set_p.add_argument("name")
    set_p.add_argument("value")
    unset_p = _leaf(
        mk_sub.add_parser(
            "unset",
            parents=[mk_wd],
            help="Drop NAME (the environment or default rules)",
        ),
        handler,
    )
    unset_p.add_argument("name")


def _mission_at(working_dir):
    """The mission at `working_dir` (cwd when None), or None."""
    from agent.persistence.manager import PersistenceManager

    try:
        return PersistenceManager(resolve_working_dir(working_dir)).load_mission()
    except Exception:  # noqa: BLE001 -- the registry prints without a mission
        return None


def cmd_knobs(args: argparse.Namespace) -> None:
    """Print the registry with each knob's value now and its source (the
    mission at --working-dir, the environment, or the default)."""
    from agent.knobs import table

    mission = _mission_at(getattr(args, "working_dir", None))
    rows = table(mission if mission is not None else {})
    if args.json:
        for row in rows:
            print(json.dumps(row, default=str))
        return
    for row in rows:
        mark = "" if row["source"] == "default" else f"  [{row['source']}]"
        print(
            f"{row['name']}  ({row['scope']}, {row['type']}) = {row['value']!r}{mark}"
        )
        print(f"    {row['doc']}  default: {row['default']!r}")


def cmd_mission_knobs(args: argparse.Namespace) -> None:
    """Show the mission's knobs, or queue a change as a `knobs` event: the
    controller applies it at its next cycle (or at the next start)."""
    from agent import knobs
    from agent.cli_common import load_mission_or_exit
    from agent.persistence.models import Event

    pm, mission = load_mission_or_exit(args)
    current = dict(getattr(mission.config, "knobs", None) or {})
    action = args.knobs_command
    if action in (None, "show"):
        if not current:
            print("  the mission sets no knobs (`ouroboros.py knobs` lists them)")
        for name, value in sorted(current.items()):
            print(f"  {name} = {value!r}")
        pending = [e for e in pm.read_events() if e.type == "knobs"]
        if pending:
            print(f"  {len(pending)} knob change(s) queued, applied at the next cycle")
        return
    try:
        if action == "set":
            value = knobs.normalized({args.name: args.value})[args.name]
            payload = {"set": {args.name: value}}
        elif args.name in knobs.KNOBS:
            payload = {"unset": [args.name]}
        else:
            raise knobs.KnobError(f"unknown knob {args.name!r}")
    except knobs.KnobError as e:
        print(f"Rejected: {e}")
        sys.exit(1)
    pm.push_event(Event(type="knobs", payload=payload))
    print(f"Queued {payload}; the controller applies it at its next cycle.")
