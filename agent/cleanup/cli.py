"""``ouroboros.py mission clean``: list, archive or delete a mission's state.

mission clean [--working-dir W]                    list it; nothing is touched
mission clean [--working-dir W] --archive [DIR]    move it into DIR/<date>_<id>/
mission clean [--working-dir W] --delete           destroy it
mission clean --agent-dir DIR ...                  a preserved .agent directory
mission clean --mission ID --token-records DIR ... on another serving host
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys

from agent.cleanup.model import CleanError, Refusal, State, total
from agent.cli_common import resolve_working_dir
from agent.paths import mission_archive_root

#: The refusals a flag of its own overrides, and its help.
_EVEN = {
    Refusal.CHANGED: "Also take what is not as it was recorded",
    Refusal.SHARED: "Also take what another mission or another copy refers to",
    Refusal.CITED: "Although a tier batch, a key or a written record cites it",
}


def add_clean_parser(mission_sub, wd: argparse.ArgumentParser):
    p = mission_sub.add_parser(
        "clean",
        parents=[wd],
        help="List all a mission left; --archive moves it away, --delete destroys it",
    )
    p.set_defaults(handler="agent.cleanup.cli:cmd_mission_clean")
    act = p.add_mutually_exclusive_group()
    act.add_argument(
        "--archive",
        nargs="?",
        const="",
        metavar="DIR",
        help="Move everything into one dated directory under DIR, with a manifest "
        "(no DIR: the knob OUROBOROS_MISSION_ARCHIVE)",
    )
    act.add_argument(
        "--delete", action="store_true", help="Destroy everything listed as taken"
    )
    for refusal, text in _EVEN.items():
        p.add_argument(refusal.flag, action="store_true", help=text)
    p.add_argument(
        Refusal.WORKSPACE_UNRECORDED.flag,
        choices=("empty", "occupied"),
        help="What the directory held when the mission was made in it, for a "
        "mission that does not record it: empty (its files are the mission's) or "
        "occupied (a project's, which stay)",
    )
    p.add_argument(
        "--agent-dir",
        metavar="DIR",
        help="A preserved .agent directory, in place of a workspace's",
    )
    p.add_argument(
        "--mission",
        metavar="ID",
        help="With --token-records: the mission, on a host that served it and "
        "holds none of its state",
    )
    p.add_argument(
        "--token-records",
        metavar="DIR",
        help="With --mission: the server's token_records folder",
    )
    return p


def _request(args: argparse.Namespace):
    from agent.cleanup.engine import Request

    if bool(args.mission) != bool(args.token_records):
        raise CleanError("--mission and --token-records go together")
    places = [
        n
        for n, v in (
            ("--working-dir", args.working_dir),
            ("--agent-dir", args.agent_dir),
            ("--token-records", args.token_records),
        )
        if v
    ]
    if len(places) > 1:
        raise CleanError(f"{' and '.join(places)}: name one place")
    if args.workspace_was and (args.agent_dir or args.token_records):
        raise CleanError("--workspace-was is about a workspace")

    def absolute(path):
        return os.path.realpath(os.path.expanduser(path)) if path else None

    here = not (args.agent_dir or args.token_records)
    return Request(
        workspace=resolve_working_dir(args.working_dir) if here else None,
        # not resolved: a link is refused, by name
        agent_dir=(
            os.path.abspath(os.path.expanduser(args.agent_dir))
            if args.agent_dir
            else None
        ),
        mission_id=args.mission or "",
        token_records=absolute(args.token_records),
        workspace_was=args.workspace_was or "",
        archive=(
            absolute(args.archive or mission_archive_root())
            if args.archive is not None
            else None
        ),
        delete=args.delete,
        overrides=frozenset(
            r for r in _EVEN if getattr(args, r.flag[2:].replace("-", "_"))
        ),
        command=shlex.join(sys.argv),
    )


def format_survey(s) -> str:
    """The inventory: every item, what is left, what cites the mission."""
    from agent.cleanup.holders import UNATTRIBUTABLE

    m = s.subject
    lines = [f"mission {m.mission_id}" + (f" ({m.status})" if m.status else "")]
    if m.workspace:
        said = m.workspace_before or "not recorded"
        lines.append(f"workspace {m.workspace}, when the mission was made: {said}")
    if m.token_records:
        lines.append(
            "only this host's part is listed; whether the mission still runs is "
            "known where its workspace is"
        )
    lines.append("")
    cited = ", cited" if s.cited.found else ""
    rows = [
        (i.state.value + (cited if i.takeable else ""), i)
        for i in s.holding.items
        if i.state is not State.GONE
    ]
    if rows:
        wide = max(len(state) for state, _ in rows)
        lines.append(f"{'state':<{wide}} {'bytes':>13} {'files':>6}  item")
        for state, i in rows:
            count = (f"{i.bytes:,}", i.files) if i.takeable else ("-", "-")
            lines.append(f"{state:<{wide}} {count[0]:>13} {count[1]:>6}  {i.path}")
            if i.why and i.takeable:
                lines.append(f"{'':<{wide + 23}}{i.why}")
    else:
        lines.append("no items")
    gone = sum(i.state is State.GONE for i in s.holding.items)
    if gone:
        lines.append(f"{gone} token record{'' if gone == 1 else 's'} already gone")
    for title, body in (
        ("on other hosts, not reached from here", s.holding.elsewhere),
        ("left where it is", [f"{x.path}: {x.why}" for x in [*s.holding.left, *s.cited.left]]),  # fmt: skip
        ("not attributable to one mission, so not listed", [f"{a}: {b}" for a, b in UNATTRIBUTABLE]),  # fmt: skip
        ("cited by", [f"[{c.how}] {c.where}: {c.what}" for c in s.cited.found]),
    ):
        if body:
            lines += ["", f"{title}:", *(f"  {line}" for line in body)]
    if not s.cited.found:
        lines += ["", "no citation found by these searches:"]
    else:
        lines += ["", "looked for citations in:"]
    lines += [f"  {x}" for x in s.cited.looked]
    if m.copies:
        lines.append(f"  other copies of its state: {', '.join(m.copies)}")
    else:
        lines.append(f"  no other copy of its state in {s.copies_looked}")
    if s.unfinished:
        u = s.unfinished
        into = f" into {u['archive']}" if u["archive"] else ""
        lines += ["", f"an {u['action']} begun {u['at']}{into} was cut short"]
    return "\n".join(lines)


def format_refusals(s) -> str:
    return "\n".join(
        f"refused, {r.refusal.label}: {r.why}"
        + (f" ({r.refusal.flag} overrides)" if r.refusal in _EVEN else "")
        for r in s.refused
    )


def cmd_mission_clean(args: argparse.Namespace) -> None:
    from agent.cleanup import engine

    try:
        req = _request(args)
        if not (req.archive or req.delete):
            s = engine.survey(req)
            print(format_survey(s))
            print()
            if s.refused:
                print(format_refusals(s))
            what = total(s.takeable)
            print(
                f"nothing touched. --archive DIR would move {what} into "
                f"DIR/<date>_{s.subject.mission_id}/; --delete would destroy them"
                + ("; both are refused as it stands" if s.refused else "")
            )
            return
        s, done = engine.take(req)
    except CleanError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(format_survey(s))
    print()
    if done is None:
        print(format_refusals(s))
        print("nothing touched")
        sys.exit(1)
    if done.archive:
        print(f"archived {total(done.items)} in {done.archive}")
        for path in done.lost:
            print(f"WARNING: {path} was listed by the run that was cut short, and is now neither there nor in the archive")  # fmt: skip
    else:
        print(f"deleted {total(done.items)}")
    print(f"receipt: {done.receipt}")
