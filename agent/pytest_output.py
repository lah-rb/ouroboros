"""Reading a pytest run: its outcome from the exit status, and the few things
only pytest's report says.

The verdict is the exit status, which pytest documents (``pytest.ExitCode``).
Every caller passes the command's return code and classifies by ``Outcome``.
The output is read only for what the status cannot say, and only from
pytest's own report lines: the failing node ids, the failure-site lines, the
final summary line's counts, and the one line that says why a run died before
its tests. A change in pytest's wording is fixed here once.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any


class Outcome(Enum):
    """What a pytest command's exit status says."""

    #: 0: no test failed (each passed, was skipped or xfailed).
    PASSED = "passed"
    #: 1: tests ran and some failed or errored. Also the interpreter's own
    #: status when pytest itself could not start ("No module named pytest"),
    #: so a caller acting on failures reads the failing node ids.
    TESTS_FAILED = "tests_failed"
    #: 2 (pytest's INTERRUPTED): errors during collection stopped the run, e.g.
    #: a test module that does not import.
    COLLECTION_ERROR = "collection_error"
    #: 3: pytest crashed (a plugin or a conftest hook raised).
    INTERNAL_ERROR = "internal_error"
    #: 4: a bad option or path, or a conftest.py that failed to import.
    USAGE_ERROR = "usage_error"
    #: 5: no tests were collected.
    NO_TESTS = "no_tests"
    #: Not a pytest status: the command timed out, was killed by a signal, or
    #: the shell could not start it.
    DID_NOT_RUN = "did_not_run"


_BY_STATUS = {
    0: Outcome.PASSED,
    1: Outcome.TESTS_FAILED,
    2: Outcome.COLLECTION_ERROR,
    3: Outcome.INTERNAL_ERROR,
    4: Outcome.USAGE_ERROR,
    5: Outcome.NO_TESTS,
}


def outcome(return_code: int | None, *, timed_out: bool = False) -> Outcome:
    """The outcome of a pytest command from its return code.

    The status is pytest's only when nothing stands between pytest and the
    shell: callers run pytest as the whole command (no pipe, no chain).
    """
    if timed_out or return_code is None:
        return Outcome.DID_NOT_RUN
    return _BY_STATUS.get(return_code, Outcome.DID_NOT_RUN)


def outcome_of(res: Any) -> Outcome:
    """The outcome of a command result (``CommandResult``'s return_code and
    timed_out)."""
    return outcome(
        getattr(res, "return_code", None),
        timed_out=bool(getattr(res, "timed_out", False)),
    )


#: pytest's line for a conftest.py that failed to import (exit 4 also covers
#: a bad option or path, which is not a broken suite).
_CONFTEST_RE = re.compile(r"(?m)^ImportError while loading conftest .*$")


def collection_broken(result: Outcome, out: str) -> bool:
    """Did pytest die before running the tests: errors during collection,
    an internal error, or a conftest.py that failed to import?"""
    if result in (Outcome.COLLECTION_ERROR, Outcome.INTERNAL_ERROR):
        return True
    return result is Outcome.USAGE_ERROR and bool(_CONFTEST_RE.search(out or ""))


#: pytest's own lines naming why a run died before its tests: the ERRORS
#: section's ``ERROR collecting <path>`` header, the short summary's
#: ``ERROR <path> - <exception>`` for a module (not a test node), and the
#: conftest import line.
_EVIDENCE_RE = re.compile(
    r"(?m)^_* ?(ERROR collecting \S+)"
    r"|^(ERROR (?!\S*::)\S+ - .+)$"
    r"|^(ImportError while loading conftest .+)$"
)
_INTERNAL_RE = re.compile(r"(?m)^INTERNALERROR> \S.*$")


def collection_evidence(out: str) -> str:
    """The first of pytest's lines saying why the run died before its tests,
    else its last ``INTERNALERROR>`` line (the exception); "" when the output
    has none."""
    m = _EVIDENCE_RE.search(out or "")
    if m:
        return next(g for g in m.groups() if g).strip()
    internal = _INTERNAL_RE.findall(out or "")
    return internal[-1].strip() if internal else ""


#: A failing test in pytest's summary: ``FAILED <node>`` (any node) and
#: ``ERROR <path>::<name>`` (an erroring test; a bare ``ERROR <path>`` is a
#: collection error).
_FAILED_RE = re.compile(r"(?m)^FAILED (\S+)")
_ERROR_RE = re.compile(r"(?m)^ERROR (\S+::\S+)")


def failed_nodes(out: str) -> list[str]:
    """The failing node ids: every FAILED node, then the ERROR nodes not
    already listed."""
    nodes = _FAILED_RE.findall(out or "")
    return nodes + [n for n in _ERROR_RE.findall(out or "") if n not in nodes]


#: pytest's per-failure location line: ``path/to/file.py:14: TypeError``.
_SITE_RE = re.compile(r"(?m)^(\S+\.py):(\d+): (\w+)$")


def failure_sites(out: str) -> list[tuple[str, int, str]]:
    """Every failure location line, in order: (path, line, exception name)."""
    return [(p, int(n), exc) for p, n, exc in _SITE_RE.findall(out or "")]


#: pytest's final summary line: nothing but its counts, then the duration,
#: with or without the ``=`` bars (``1 failed, 2 passed, 1 warning in 0.03s``,
#: ``no tests ran in 0.00s``).
_PART = (
    r"(?:\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|deselected"
    r"|warnings?|rerun|tests? collected)|no tests (?:ran|collected))"
)
_SUMMARY_RE = re.compile(
    rf"(?m)^=*[ \t]*({_PART}(?:, {_PART})*)(?: in \d+(?:\.\d+)?s\b[^\n]*?)?[ \t=]*$"
)
_COUNT_RE = re.compile(
    r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed|deselected|warnings?)\b"
)


def summary_counts(out: str) -> dict[str, int]:
    """The counts on pytest's last summary line (``{"passed": 3, "error": 1}``;
    plurals folded), {} when the output has no summary line."""
    lines = _SUMMARY_RE.findall(out or "")
    if not lines:
        return {}
    return {k.rstrip("s"): int(n) for n, k in _COUNT_RE.findall(lines[-1])}


def gave_verdict(result: Outcome, out: str) -> bool:
    """Did pytest judge the tests, green or red?

    Exit 0 needs a passed test on the summary line (it is also the status when
    every test was skipped); exit 1 needs pytest's own report of a failure
    (it is also the interpreter's status when pytest could not start); exit 2
    is red (the test module does not import). Every other outcome ran no test.
    """
    if result is Outcome.PASSED:
        return summary_counts(out).get("passed", 0) > 0
    if result is Outcome.TESTS_FAILED:
        counts = summary_counts(out)
        return bool(failed_nodes(out) or counts.get("failed") or counts.get("error"))
    return result is Outcome.COLLECTION_ERROR
