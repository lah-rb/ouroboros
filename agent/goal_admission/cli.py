"""`ouroboros.py mission proposals`: what waits to be compared with the goals, and the
operator's hand on it.

The admission step parks the mission on a proposal the model cannot decide, and a resume
asks again. This is the way on when asking again does not help."""

from __future__ import annotations

import argparse
import sys


def add_proposals_parser(mission_sub, wd: argparse.ArgumentParser) -> None:
    p = mission_sub.add_parser(
        "proposals",
        parents=[wd],
        help="List the proposed goals that wait; --file or --drop decides by hand",
    )
    p.set_defaults(handler="agent.goal_admission.cli:cmd_mission_proposals")
    act = p.add_mutually_exclusive_group()
    act.add_argument(
        "--file", nargs="+", metavar="ID", help="File each as a goal of its own"
    )
    act.add_argument(
        "--drop",
        nargs="+",
        metavar="ID",
        help="Drop each: no goal, and not proposed again in the same words",
    )
    p.add_argument("--why", default="", help="Your reason, kept with the decision")


def cmd_mission_proposals(args: argparse.Namespace) -> None:
    from agent.actions.admission_actions import drop_by_hand, file_by_hand
    from agent.cli_common import load_mission_or_exit
    from agent.goal_admission import ledger
    from agent.persistence.models import made_by

    pm, mission = load_mission_or_exit(args)
    waiting = {r.id: r for r in ledger.waiting(mission)}
    chosen = args.file or args.drop
    if not chosen:
        if not waiting:
            print("No proposed goal waits.")
        for r in waiting.values():
            p = r.proposal
            print(f"{r.id}  {r.sentence}")
            print(f"    from the {made_by(p.origin, p.round, p.at)}, {p.type}")
            if r.fault:
                print(f"    not decided: {r.fault}")
        return
    if mission.status != "paused":
        print(
            f"Mission is '{mission.status}', not paused: its process would save over "
            "this. Run `mission pause` first."
        )
        sys.exit(1)
    unknown = [i for i in chosen if i not in waiting]
    if unknown:
        print(f"No proposal waits under {', '.join(unknown)}. Nothing was changed.")
        sys.exit(1)
    for record in dict.fromkeys(waiting[i].id for i in chosen):
        entry = waiting[record]
        if args.file:
            goal = file_by_hand(mission, entry, args.why.strip())
            print(f"filed as goal {goal.id}: {entry.sentence}")
        else:
            drop_by_hand(mission, entry, args.why.strip())
            print(f"dropped: {entry.sentence}")
    pm.save_mission(mission)
    left = len(ledger.waiting(mission))
    print(f"{left} still waiting. `mission resume` goes on.")
