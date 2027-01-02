"""What the record of runs and changes says of the mission's test files.

WHICH RESULTS NO LONGER SPEAK FOR THE PROGRAM (action_run_stale_tests, the gate).

A mission's tests are run when something asks for them: a goal's check in the
regression sweep, a repair, a diagnosis. A file that nothing asked for since
the program changed holds a result about a program that is gone, and the
quality gate used to pass on it. Here the gate runs such a file again: one
pytest command for the file alone, as the mission runs its acceptance checks,
on the cold floor. A file that passes adds nothing. One that fails, and fails
again when it is run a second time (as the regression sweep asks before it opens
a goal), is a row of the gate's evidence and a finding that no summary talks
away: the gate ends rejected with it (operator, 2027-01-01).

WHICH SIDE IS WRONG IS NOT KNOWN HERE. The finding holds the test, its source and
what it printed, and becomes a quality goal (red_test_goal; settle_apart files the
same one for a goal's own test): quality_sweep_next has it diagnosed, the diagnosis
names the program's file or the test's, file_ops edits the one it names, and the
next gate runs the test again. A test that stays red opens its goal again, until the
mission parks with it.

WHICH EDIT BROKE A TEST (round_that_broke). A goal's own test runs when its edit
lands (mission_actions._authored_test_at_landing). The edit is taken back only when
the record says that the test passed on the program the edit found.

WHAT IS COMPARED is the order of the history store's own entries
(``agent/history/reader.py`` workspace_log): the last recorded command that ran
the whole file, and the last recorded change to the file itself or to the
program. The program is its source and data files, test support included;
another test file, a document and a known runtime file are not.
"""

from __future__ import annotations

import logging
import posixpath
import re
import shlex
from dataclasses import dataclass, field

from agent import languages, pytest_output
from agent.actions.authored_test_actions import (
    _canonical_command,
    _runs_pytest,
    exhibit_of_test,
    is_test_file,
)
from agent.actions.check_result import check_result
from agent.effects.protocol import command_output
from agent.flow_facts import flow_role
from agent.goal_factory import quality_goal
from agent.models import StepInput, StepOutput
from agent.persistence.models import GoalRecord

logger = logging.getLogger(__name__)

#: The start of a finding's signature, and so of its goal's: one per test file.
RED_TEST_SIGNATURE = "red-test:"

#: The seconds one test file may take: the most a stored check may ask for.
_TIMEOUT = 120

_SHELL = re.compile(r"[;&|><`$\n]")
#: pytest options that leave every test of a named file in the run.
_WHOLE_FILE = re.compile(r"-q+|-v+|-s|-x|-r\w+|--no-header|--tb=\w+")
#: A file that holds no test judges nothing.
_NOT_RED = (pytest_output.Outcome.PASSED, pytest_output.Outcome.NO_TESTS)


@dataclass
class DueTests:
    """What the gate does with each test file that it does not leave as it is."""

    run: list[str] = field(default_factory=list)
    #: Came with the workspace; the mission neither changed nor ran them.
    untouched: list[str] = field(default_factory=list)


def files_run(command: str) -> set[str]:
    """The test files a recorded command ran from the first test to the last:
    those it names, when it is one plain pytest command that selects nothing
    inside them. Any other command is no run of a file."""
    plain = command.removeprefix("/bin/sh -c ")
    if _SHELL.search(plain) or not _runs_pytest(plain):
        return set()
    words = shlex.split(plain)
    words = words[words.index("pytest") + 1 :] if "pytest" in words else words[1:]
    named: set[str] = set()
    while words:
        word = words.pop(0)
        if word == "-p" and words:
            words.pop(0)
        elif word.startswith("-"):
            if not _WHOLE_FILE.fullmatch(word):
                return set()
        elif "::" in word:
            return set()
        else:
            named.add(posixpath.normpath(word))
    return named


def _of_the_program(path: str, transients: set[str]) -> bool:
    ext = languages.ext_of(path)
    return (
        (languages.is_source(ext) or ext in languages.DATA_EXTENSIONS)
        and path not in transients
        and not path.startswith(".agent/")
        and not is_test_file(path)
    )


def due_test_files(log: list[dict], files: list[str], transients: set[str]) -> DueTests:
    """Which of ``files`` (the workspace's test files) are run again.

    ``log``: workspace_log's entries, oldest first. A file is due when its last
    recorded run did not pass, or is older than the last change to the program
    or to the file, or when the mission wrote the file and no run of it is
    recorded."""
    came_with: set[str] = set()
    changed: dict[str, int] = {}
    passed: dict[str, int] = {}
    ran: set[str] = set()
    program = -1
    for at, entry in enumerate(log):
        if "command" in entry:
            for path in files_run(entry["command"]):
                ran.add(path)
                if entry["passed"]:
                    passed[path] = at
                else:
                    passed.pop(path, None)
            continue
        paths = entry["changed"]
        if entry["first"]:
            came_with.update(paths)
            continue
        changed.update((path, at) for path in paths)
        if any(_of_the_program(path, transients) for path in paths):
            program = at
    due = DueTests()
    for path in sorted(files):
        if path in came_with and path not in changed and path not in ran:
            due.untouched.append(path)
        elif passed.get(path, -1) <= max(program, changed.get(path, -1)):
            due.run.append(path)
    return due


# ── the edit behind a red test ───────────────────────────────────────


@dataclass(frozen=True)
class EditRound:
    """What one dispatch of an edit changed: log[begin:end], and the commit of the
    tree it was made to."""

    begin: int
    end: int
    before: str


def last_edit_round(log: list[dict]) -> EditRound | None:
    """The round that made the workspace's last change; None when no edit did."""
    mine: list[int] = []
    for at in reversed(range(len(log))):
        entry = log[at]
        if all(p.startswith(".agent/") for p in entry.get("changed", ())):
            continue  # a command, or the mission's own file
        if flow_role(entry["by"]) != "edit":
            break
        if mine and entry["round"] != log[mine[0]]["round"]:
            break
        mine.append(at)
    return EditRound(mine[-1], mine[0] + 1, log[mine[-1]]["before"]) if mine else None


def round_that_broke(
    log: list[dict], path: str, transients: set[str]
) -> EditRound | None:
    """The last edit round, when it is what broke the test at ``path``, which is red
    now: the file's last run passed on the program as the round found it, and the
    round changed the program or the file."""
    edit = last_edit_round(log)
    if edit is None:
        return None
    found = due_test_files(log[: edit.begin], [path], transients)
    left = due_test_files(log[: edit.end], [path], transients)
    return edit if left.run and not (found.run or found.untouched) else None


def passed_once(log: list[dict], path: str) -> bool:
    return any(e.get("passed") and path in files_run(e["command"]) for e in log)


def transients_in(log: list[dict], mission, paths=()) -> set[str]:
    """The known runtime files among those the log and ``paths`` name."""
    from agent.actions.interactive_actions import (
        _transient_flush_plan,
        known_transients,
    )

    named = {p for e in log for p in e.get("changed", ())} | set(paths)
    return set(known_transients(sorted(named), _transient_flush_plan(mission)))


# ── the gate's step ──────────────────────────────────────────────────


def red_test_finding(path: str, command: str, source: str, last_run: str) -> dict:
    """The gate's finding for a test file that is red on the program as it is."""
    text = f"`{path}` fails on the program as it is now"
    return {
        "issue": text,
        "description": text,
        # Settled by an edit and the gate's next run of the file: no play test
        # shows what a test does.
        "class": "quality",
        "file": path,
        "signature": f"{RED_TEST_SIGNATURE}{path}",
        "verification_evidence": exhibit_of_test(path, command, source, last_run),
        "names": [
            posixpath.basename(path),
            *(
                node.split("::")[-1].split("[")[0]
                for node in pytest_output.failed_nodes(last_run)
                if "::" in node
            ),
        ],
    }


def red_test_goal(red: dict) -> GoalRecord:
    """The goal a red test is settled by: a diagnosis of the test and the program,
    an edit of the one it names, and the gate's next run of the file."""
    return quality_goal(
        description=red["description"],
        origin="quality_gate",
        finding_signature=red["signature"],
        associated_files=[red["file"]],
        verification_evidence=red["verification_evidence"],
    )


async def settle_apart(effects, mission, goal: GoalRecord, printed: str) -> None:
    """The goal's own test may no longer hold the goal up. It stays where it is,
    loses its veto, and becomes a goal of its own: the one the gate would file for
    a red test, opened now. ``printed`` is its failure; "" when it could not be run,
    which is not red: then no goal is made."""
    for check in goal.acceptance_checks:
        if check.get("source") == "authored":
            check["required"] = False
    if not printed:
        return
    path, command = goal.authored_test["path"], goal.authored_test["command"]
    source = (await effects.read_file(path)).content or ""
    red = red_test_finding(path, command, source, printed)
    there = {g.finding_signature: g for g in mission.goals}.get(red["signature"])
    if there is None:
        mission.goals.append(red_test_goal(red))
        return
    there.verification_evidence = red["verification_evidence"]
    if there.status == "complete":
        there.reopen()


def with_red_tests(fix_tasks: list, red_tests: list[dict]) -> list:
    """The summary's findings and those of the red tests. What the summary says
    itself of a red test (it names the file, or a test that failed in it) is the
    same finding told again, without the test."""
    names = {name for red in red_tests for name in red["names"]}

    def told_again(task) -> bool:
        if isinstance(task, dict):
            task = task.get("issue") or task.get("description") or ""
        return any(re.search(rf"\b{re.escape(n)}\b", str(task)) for n in names)

    return [t for t in fix_tasks if not told_again(t)] + red_tests


async def action_run_stale_tests(step_input: StepInput) -> StepOutput:
    """Run again every test file whose last result is older than the program.

    Publishes: validation_results (a row per failure), red_tests (the same as
    findings).
    """
    from agent.actions.cold_floor import cold_floor
    from agent.actions.diagnosis_session_actions import _pytest_available

    effects = step_input.effects

    def said(text: str, rows=(), red_tests=(), **result) -> StepOutput:
        told = {"validation_results": [*rows], "red_tests": [*red_tests]}
        return StepOutput(
            result={"ran": 0, "failed": len(rows), **result},
            observations=text,
            context_updates=told,
        )

    log = await effects.workspace_log()
    if log is None:
        logger.warning("stale tests: no record of runs and changes is kept here")
        return said("No record of runs and changes: no test file run again")
    listing = await effects.list_directory(".", recursive=True)
    paths = [e.path for e in listing.entries if e.is_file]
    mission = await effects.load_mission()
    transients = transients_in(log, mission, paths)
    due = due_test_files(log, [p for p in paths if is_test_file(p)], transients)
    left = (
        f"; {len(due.untouched)} came with the workspace and were never run by "
        "the mission, left as they are"
        if due.untouched
        else ""
    )
    if not due.run:
        return said(f"Every test result is of the program as it is{left}")
    if not await _pytest_available(effects):
        logger.warning("stale tests: pytest does not run here: %s", due.run)
        return said(f"pytest does not run here; not run: {', '.join(due.run)}")
    rows, red_tests, unsteady = [], [], []
    async with cold_floor(effects, mission, None) as floor:
        for path in due.run:
            command = _canonical_command(path)
            for run in (1, 2):  # a red is believed when it holds
                res = await floor.run(["/bin/sh", "-c", command], timeout=_TIMEOUT)
                red = pytest_output.outcome_of(res) not in _NOT_RED
                if not red:
                    break
            if not red:
                unsteady += [path] if run == 2 else []
                continue
            source = await effects.read_file(path)
            printed = command_output(res)
            red_tests.append(
                red_test_finding(path, command, source.content or "", printed)
            )
            rows.append(
                check_result(
                    path,
                    command,
                    False,
                    stdout=res.stdout,
                    stderr=res.stderr,
                    return_code=res.return_code,
                )
            )
    failed = ", ".join(row["name"] for row in rows)
    once = f"; red once, then green: {', '.join(unsteady)}" if unsteady else ""
    return said(
        f"Ran again {len(due.run)} test file(s) whose last result was older than "
        f"the program: {f'failed: {failed}' if rows else 'all passed'}{once}{left}",
        rows,
        red_tests,
        ran=len(due.run),
    )
