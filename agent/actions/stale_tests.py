"""The test files whose last result no longer speaks for the program.

A mission's tests are run when something asks for them: a goal's check in the
regression sweep, a repair, a diagnosis. A file that nothing asked for since
the program changed holds a result about a program that is gone, and the
quality gate used to pass on it. Here the gate runs such a file again: one
pytest command for the file alone, as the mission runs its acceptance checks,
on the cold floor. A file that fails is a row of the gate's evidence; a file
that passes adds nothing.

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

from agent import languages
from agent.actions.authored_test_actions import (
    _canonical_command,
    _runs_pytest,
    is_test_file,
)
from agent.actions.check_result import check_result
from agent.models import StepInput, StepOutput

logger = logging.getLogger(__name__)

#: The seconds one test file may take: the most a stored check may ask for.
_TIMEOUT = 120

_SHELL = re.compile(r"[;&|><`$\n]")
#: pytest options that leave every test of a named file in the run.
_WHOLE_FILE = re.compile(r"-q+|-v+|-s|-x|-r\w+|--no-header|--tb=\w+")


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


async def action_run_stale_tests(step_input: StepInput) -> StepOutput:
    """Run again every test file whose last result is older than the program.

    Publishes: validation_results (a row per failure).
    """
    from agent.actions.cold_floor import cold_floor
    from agent.actions.diagnosis_session_actions import _pytest_available
    from agent.actions.interactive_actions import (
        _transient_flush_plan,
        known_transients,
    )

    effects = step_input.effects

    def said(text: str, rows: list[dict], **result) -> StepOutput:
        return StepOutput(
            result={"ran": 0, "failed": len(rows), **result},
            observations=text,
            context_updates={"validation_results": rows},
        )

    log = await effects.workspace_log()
    if log is None:
        logger.warning("stale tests: no record of runs and changes is kept here")
        return said("No record of runs and changes: no test file run again", [])
    listing = await effects.list_directory(".", recursive=True)
    paths = [e.path for e in listing.entries if e.is_file]
    mission = await effects.load_mission()
    everything = {p for e in log for p in e.get("changed", ())} | set(paths)
    transients = known_transients(sorted(everything), _transient_flush_plan(mission))
    due = due_test_files(log, [p for p in paths if is_test_file(p)], set(transients))
    left = (
        f"; {len(due.untouched)} came with the workspace and were never run by "
        "the mission, left as they are"
        if due.untouched
        else ""
    )
    if not due.run:
        return said(f"Every test result is of the program as it is{left}", [])
    if not await _pytest_available(effects):
        logger.warning("stale tests: pytest does not run here: %s", due.run)
        return said(f"pytest does not run here; not run: {', '.join(due.run)}", [])
    rows = []
    async with cold_floor(effects, mission, None) as floor:
        for path in due.run:
            command = _canonical_command(path)
            res = await floor.run(["/bin/sh", "-c", command], timeout=_TIMEOUT)
            if res.return_code == 0 and not res.timed_out:
                continue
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
    return said(
        f"Ran again {len(due.run)} test file(s) whose last result was older than "
        f"the program: {f'failed: {failed}' if rows else 'all passed'}{left}",
        rows,
        ran=len(due.run),
    )
