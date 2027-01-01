"""`ouroboros.py mission proposals`: the proposed goals that are not decided, the
operator's hand on them, and what was decided.

The admission step parks the mission on a proposal the model cannot decide, and a resume
asks again; --file and --drop are the way on when asking again does not help. A reversal
the design pass found no ground to rule on parks nothing, and is left to the operator:
--rule."""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from agent.persistence.models import MissionState, ProposalRecord

_SIDES = ("proposal", "goal")


def add_proposals_parser(mission_sub, wd: argparse.ArgumentParser) -> None:
    p = mission_sub.add_parser(
        "proposals",
        parents=[wd],
        help="List the proposed goals not decided; --file, --drop or --rule decides",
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
    act.add_argument(
        "--rule",
        nargs=2,
        metavar=("ID", "SIDE"),
        help="Decide a proposal that reverses a goal. SIDE proposal: it is filed, and "
        "the goal is closed with its checks. SIDE goal: the goal stands",
    )
    act.add_argument(
        "--decided", action="store_true", help="List what was decided, and by whom"
    )
    p.add_argument("--why", default="", help="Your reason, kept with the decision")


def cmd_mission_proposals(args: argparse.Namespace) -> None:
    from agent.cli_common import load_mission_or_exit
    from agent.goal_admission import ledger

    pm, mission = load_mission_or_exit(args)
    if not (args.file or args.drop or args.rule):
        decided = [r for r in mission.proposals if r.proposal is None]
        blocks = (
            [decided_lines(r) for r in decided]
            if args.decided
            else _undecided_blocks(mission)
        )
        print("\n".join(blocks) or "No proposed goal is there to list.")
        return
    if mission.status == "active":
        _stop(
            "The mission is active: its process would save over this. Run "
            "`mission pause` first."
        )
    why = args.why.strip()
    if args.rule:
        _rule(mission, *args.rule, why)
    else:
        _file_or_drop(mission, args.file or args.drop, bool(args.file), why)
    pm.save_mission(mission)
    left = len(ledger.waiting(mission))
    print(f"{left} still waiting. `mission resume` goes on.")


def _stop(message: str) -> NoReturn:
    print(message)
    sys.exit(1)


def _file_or_drop(
    mission: MissionState, chosen: list[str], file: bool, why: str
) -> None:
    from agent.actions.admission_actions import drop_by_hand, file_by_hand
    from agent.goal_admission import ledger

    waiting = {r.id: r for r in ledger.waiting(mission)}
    unknown = [i for i in chosen if i not in waiting]
    if unknown:
        _stop(f"No proposal waits under {', '.join(unknown)}. Nothing was changed.")
    for entry in [waiting[i] for i in dict.fromkeys(chosen)]:
        if file:
            goal = file_by_hand(mission, entry, why)
            print(f"filed as goal {goal.id}: {entry.sentence}")
        else:
            drop_by_hand(mission, entry, why)
            print(f"dropped: {entry.sentence}")


def _rule(mission: MissionState, chosen: str, side: str, why: str) -> None:
    from agent.actions.contention_actions import rule_on_reversal
    from agent.effects.local import LocalEffects
    from agent.goal_admission import contract, ledger
    from agent.goal_admission.proposal import nameable

    record = next((r for r in ledger.open_reversals(mission) if r.id == chosen), None)
    if record is None:
        _stop(f"No open reversal under {chosen}. Nothing was changed.")
    if side not in _SIDES:
        _stop(f"Rule for one of {', '.join(_SIDES)}, not {side}. Nothing was changed.")
    if record.goal_id not in {g.id for g in nameable(mission.goals)}:
        ledger.compare_again(mission, record)
        print(
            f"Goal {record.goal_id} stands no more, so there is nothing to rule on. "
            "The proposal waits to be compared with the goals there are."
        )
        return
    decision = why or "The operator ruled."
    ruling = (
        contract.ForProposal(governs="proposal", decision=decision)
        if side == "proposal"
        else contract.ForGoal(governs="goal", decision=decision)
    )
    effects = LocalEffects(mission.config.working_directory, history_mode="off")
    asyncio.run(rule_on_reversal(effects, mission, record, ruling, by="operator"))
    print(f"ruled for the {side}: {record.sentence}")


def _undecided_blocks(mission: MissionState) -> list[str]:
    from agent.goal_admission import ledger
    from agent.persistence.models import made_by

    sentences = {g.id: g.description.splitlines()[0] for g in mission.goals}
    blocks = []
    for r in (*ledger.waiting(mission), *ledger.open_reversals(mission)):
        p = r.proposal
        lines = [
            f"{r.id}  {r.sentence}",
            f"    from the {made_by(p.origin, p.round, p.at)}, {p.type}",
        ]
        if r.fault:
            lines.append(f"    not decided: {r.fault}")
        if r.goal_id:
            lines.append(
                f"    reverses goal {r.goal_id}: {sentences.get(r.goal_id, 'gone')}"
            )
            left = f"left open by the design pass: {r.ruling}"
            lines.append(f"    {left if r.ruling else 'waits for the design pass'}")
        blocks.append("\n".join(lines))
    return blocks


def decided_lines(r: ProposalRecord) -> str:
    """One decided proposal: what came of it, by whom and when, and the reason given."""
    of_goal = f", goal {r.goal_id}" if r.goal_id else ""
    lines = [
        f"{r.id}  {r.sentence}",
        f"    proposed {r.at}",
        f"    {r.state}{of_goal}, by the {r.decided_by} {r.decided_at}",
    ]
    if r.ruling:
        lines.append(f"    {r.ruling}")
    return "\n".join(lines)
