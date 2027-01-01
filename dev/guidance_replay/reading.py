"""The blind reading pack of a replay, and the count of the answers.

A reader is shown a goal and one session's transcript and says whether the session got
to the behaviour. Nothing in the pack names an arm. It has a part for each arm there is,
and no part has two runs of one case: a reader who is given items of one part only never
sees a second run of a case.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from enum import Enum
from pathlib import Path

from dev.content_brief.judge_pack import checked_paths, sign_test, wilson
from dev.content_brief.routes import RouteError
from dev.guidance_replay import costs, routes
from dev.guidance_replay.costs import PAIRS
from dev.guidance_replay.replay import Arm, Job, ReplayError, Store, _write
from dev.guidance_replay.stored import Verdict


class Reached(str, Enum):
    YES = "yes"
    PARTLY = "partly"
    NO = "no"


class Why(str, Enum):
    """Why a session did not get there, or only partly."""

    WRONG_ROUTE = "wrong_route"
    STRAYED = "strayed"
    STOPPED = "stopped_early"
    PROGRAM = "program_in_the_way"


README = """\
# Did the session get there?

Each file in the `items` folder of a part (`part1`, `part2`, ...) has the goal of a play test and the
transcript of one session with the program, its turns numbered from 0 (`[Turn 0]`). Read
it and answer: did this session get to the behaviour the goal speaks of, and at which turn
did it first get there?

Write `verdicts/<id>.json` for every item you are given:

    {"id": "q001", "reached": "yes", "arrived_at": 7, "line": "...", "why": ""}

- `reached`: `yes` when the session brought the program to the situation and did the
  thing, so that the transcript shows how the program behaves there. Whether the program
  then behaved RIGHT is another matter: a session that shows the fault is a `yes`.
  `partly` when it showed a part of what the goal asks for. `no` when the transcript
  does not show it.
- `arrived_at`: for a `yes`, the number of the FIRST turn whose output shows the behaviour,
  or its fault; not the last turn that confirms it. Otherwise `null`.
- `line`: the line of the transcript of that turn that shows it, copied exactly; for a `no`, the line
  where the session went another way, or its last line.
- `why`: empty for a `yes`. Otherwise one of `wrong_route` (it followed steps that could
  not lead there), `strayed` (it did other things), `stopped_early` (it was on the way
  and ended), `program_in_the_way` (the program itself kept it from going on).

Judge the transcript only. Do not run anything and do not look at other items to decide
one.
"""

ITEM = """\
# {id}

## The goal
{kind}

{goal}

## The transcript

{fence}
{transcript}
{fence}
"""

KINDS = {
    True: "A review reported this as a DEFECT. The session was to do what the report "
    "speaks of, and so show whether the defect is still there.",
    False: "The program is to have this. The session was to try it out.",
}


def _hide(transcript: str, workspace: Path) -> str:
    """The transcript with the run's own directory under a name all runs share."""
    names = [str(workspace)]
    if workspace.is_relative_to(Path.home()):
        names.append(f"~/{workspace.relative_to(Path.home())}")
    for name in names:
        transcript = transcript.replace(name, "/project")
    return transcript.replace(workspace.name, "project")


def _route(route: routes.Route | None) -> dict | None:
    return route and {"commands": route.commands, "kind": route.kind.value}


def write_pack(store: Store, pack: Path, key: Path, seed: int) -> str:
    """Write an item for every run of every case whose runs are all there, each with a
    transcript."""
    try:
        pack, key = checked_paths(pack, key)
    except RouteError as e:
        raise ReplayError(str(e)) from e
    rng = random.Random(seed)
    known = routes.read()
    parts: list[list[tuple[Job, dict]]] = [[] for _ in Arm]
    left_out = {}
    for case in store.cases():
        runs = [
            (job, store.result(job)) for job in (Job(case, a) for a in store.arms(case))
        ]
        if any(result is None for _, result in runs):
            left_out[case.name] = "a run is missing"
            continue
        if any(not result["transcript"] for _, result in runs):
            left_out[case.name] = "a run has no transcript"
            continue
        for part, one in zip(rng.sample(parts, len(runs)), runs):
            part.append(one)
    if not any(parts):
        raise ReplayError("no case has all of its runs")
    (pack / "verdicts").mkdir(parents=True)
    (pack / "README.md").write_text(README)
    entries = []
    for number, part in enumerate(parts, 1):
        rng.shuffle(part)
        folder = pack / f"part{number}" / "items"
        folder.mkdir(parents=True)
        for job, result in part:
            item_id = f"q{len(entries) + 1:03}"
            text = _hide(result["transcript"], Path(result["workspace"]))
            fence = "`" * 6
            while fence in text:
                fence += "`"
            body = ITEM.format(
                id=item_id,
                kind=KINDS[job.case.defect],
                goal=job.case.goal,
                fence=fence,
                transcript=text.strip("\n"),
            )
            (folder / f"{item_id}.md").write_text(body)
            entries.append(
                {
                    "id": item_id,
                    "item": str(folder / f"{item_id}.md"),
                    "case": job.case.name,
                    "arm": job.arm.value,
                    "verdict": result["verdict"],
                    "known_not_arrived": job.case.known_not_arrived,
                    "use": job.case.use,
                    "previous": job.case.previous,
                    "walk": result["walk"],
                    "route": _route(known.get((job.case.run_id, job.case.cycle))),
                }
            )
    _write(key, {"seed": seed, "items": entries, "left_out": left_out})
    cases = len({e["case"] for e in entries})
    lines = [f"{len(entries)} items of {cases} cases, in {len(parts)} parts"]
    lines += [f"left out: {case}: {why}" for case, why in left_out.items()]
    return "\n".join(lines)


# ── tally ─────────────────────────────────────────────────────────────


def _answer(directory: Path, entry: dict) -> dict:
    path = directory / f"{entry['id']}.json"
    try:
        said = json.loads(path.read_text())
    except FileNotFoundError as e:
        raise ReplayError(f"{path.name} is missing") from e
    except json.JSONDecodeError as e:
        raise ReplayError(f"{path.name} is not JSON: {e}") from e
    if not isinstance(said, dict) or said.get("id") != entry["id"]:
        raise ReplayError(f"{path.name} does not answer {entry['id']}")
    try:
        reached = Reached(said.get("reached"))
        why = None if reached is Reached.YES else Why(said.get("why"))
    except ValueError as e:
        raise ReplayError(f"{path.name}: {e}") from e
    turns = _walked(entry)
    at = said.get("arrived_at")
    if reached is not Reached.YES:
        at = None
    elif type(at) is not int or not 0 <= at < _turns_shown(entry):
        raise ReplayError(f"{path.name}: arrived_at {at!r} is no turn of its session")
    shown = " ".join(Path(entry["item"]).read_text().split())
    line = " ".join(str(said.get("line", "")).split())
    return {
        **entry,
        "reached": reached,
        "why": why,
        "turns": turns,
        "arrived_at": at,
        "quoted": bool(line) and line in shown,
    }


def _walked(entry: dict) -> list[dict] | None:
    """The session's turns with their cost; None when its records could not be read."""
    return (entry["walk"] or {}).get("turns")


def _turns_shown(entry: dict) -> int:
    return len(re.findall(r"^\[Turn \d+\] \(", Path(entry["item"]).read_text(), re.M))


def _share(count: int, whole: int) -> str:
    if not whole:
        return "none"
    low, high = wilson(count, whole)
    return f"{count} of {whole} ({count / whole:.0%}; 95 % {low:.0%} to {high:.0%})"


def _by_arm(answers: Sequence[dict]) -> list[str]:
    """One line for each thing counted, the arms side by side."""
    of = {arm: [a for a in answers if a["arm"] == arm.value] for arm in Arm}
    rows: list[tuple[str, Callable[[dict], bool]]] = [
        ("arrived (higher is better)", lambda a: a["reached"] is Reached.YES),
        ("arrived partly", lambda a: a["reached"] is Reached.PARTLY),
        (
            "passed, by the flow (higher is better)",
            lambda a: a["verdict"] == Verdict.PASSED.value,
        ),
        (
            "a check refused a pass (lower is better)",
            lambda a: a["verdict"] == Verdict.REFUSED.value,
        ),
    ]
    rows += [
        (
            f"not there, or partly: {why.value} (lower is better)",
            lambda a, why=why: a["why"] is why,
        )
        for why in Why
    ]
    lines = [f"{'':60}" + "".join(f"{arm.value:36}" for arm in Arm).rstrip()]
    for name, test in rows:
        shares = [_share(sum(map(test, got)), len(got)) for got in of.values()]
        lines.append(f"{name:60}" + "".join(f"{s:36}" for s in shares).rstrip())
    return lines


def _paired(answers: Sequence[dict]) -> list[str]:
    """Two arms at a time over the cases that have both, for arriving (a partly counts as
    not arrived) and for passing. The p is the exact sign test's over the cases in which
    the two differ."""
    arrived = {(a["case"], a["arm"]): a["reached"] is Reached.YES for a in answers}
    passed = {
        (a["case"], a["arm"]): a["verdict"] == Verdict.PASSED.value for a in answers
    }
    return [*_pairs("ARRIVED", arrived), *_pairs("PASSED, by the flow", passed)]


def _pairs(name: str, did: dict[tuple[str, str], bool]) -> list[str]:
    heads = ("both", "only the first", "only the second", "neither", "cases", "p")
    lines = [f"{name:30}" + "".join(f"{h:>17}" for h in heads)]
    for first, second in PAIRS:
        both = [
            (did[case, first.value], did[case, second.value])
            for case in {case for case, _ in did}
            if (case, first.value) in did and (case, second.value) in did
        ]
        if not both:
            continue
        pairs = Counter(both)
        one, other = pairs[True, False], pairs[False, True]
        counts = (pairs[True, True], one, other, pairs[False, False], len(both))
        arms = f"{first.value} against {second.value}"
        lines.append(
            f"{arms:30}"
            + "".join(f"{n:>17}" for n in counts)
            + f"{sign_test(one, other):>17.3f}"
        )
    return lines


def tally(key_path: Path, directory: Path, tps: Sequence[int] = ()) -> str:
    """The count of every answer and what the walks cost, read at the writing speeds
    ``tps``; raises on an answer that is missing or is none."""
    if not key_path.is_file():
        raise ReplayError(f"{key_path} is not a file")
    key = json.loads(key_path.read_text())
    answers = [_answer(directory, entry) for entry in key["items"]]
    groups: list[tuple[str, Callable[[dict], bool]]] = [
        ("ALL CASES", lambda a: True),
        (
            "CASES WHOSE STORED TEST DID NOT ARRIVE (chosen for that: their shares say "
            "nothing of re-tests at large)",
            lambda a: a["known_not_arrived"],
        ),
        ("THE OTHER CASES, drawn at random", lambda a: not a["known_not_arrived"]),
        ("FIRST USES of a guidance", lambda a: a["use"] == 1),
        ("LATER USES of a guidance", lambda a: a["use"] > 1),
        (
            "CASES WHOSE REUSED CHARTER WAS WRITTEN WITH GUIDANCE (it carries a route)",
            lambda a: a["previous"] and a["previous"]["guided"],
        ),
        (
            "CASES WHOSE REUSED CHARTER WAS WRITTEN WITHOUT GUIDANCE",
            lambda a: a["previous"] and not a["previous"]["guided"],
        ),
    ]
    blocks = []
    for name, test in groups:
        got = [a for a in answers if test(a)]
        if got:
            blocks.append("\n".join([name, *_by_arm(got), "", *_paired(got)]))
    blocks.append(costs.table(answers, tps))
    unquoted = [a["id"] for a in answers if not a["quoted"]]
    if unquoted:
        blocks.append(
            f"{len(unquoted)} answers quote a line their item does not have: "
            + ", ".join(unquoted)
        )
    blocks += [f"left out: {case}: {why}" for case, why in key["left_out"].items()]
    return "\n\n".join(blocks)
