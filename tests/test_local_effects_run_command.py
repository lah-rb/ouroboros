"""LocalEffects.run_command — the timeout/kill path, pinned at last.

This exact branch (local.py: process-group SIGKILL + bounded drain) hung a
mission for 72 minutes on 2026-07-16: an sh -c heredoc check forked, the
old proc.kill() killed only sh, and the un-bounded post-kill communicate()
waited forever on the orphan's pipes. The fix shipped without a test; the
suite-quality eval found the gap. These tests drive the REAL run_command.
"""

import asyncio
import subprocess
import time
import uuid

import pytest

from agent.effects.local import LocalEffects


@pytest.fixture()
def effects(tmp_path):
    fx = LocalEffects(working_directory=str(tmp_path))
    fx._kill_drain_s = 0.5  # production: 5 s
    return fx


@pytest.fixture()
def unique_sleep():
    """A `sleep` command line no other process has: its duration carries a
    fresh number, so `pgrep -f` finds this test's process and no other one.
    (The marker used to be the test's tmp_path name, the same in every pytest
    session: with four copies of the suite running at once the orphan check
    found another copy's sleep and failed 9 runs in 12, the 2026-12-13
    audit.) Whatever is left of it is killed at teardown, pass or fail."""
    word = f"sleep 8.{uuid.uuid4().int % 10**9:09d}"
    yield word
    subprocess.run(["pkill", "-KILL", "-f", word], check=False)


def _alive(word: str) -> list[str]:
    found = subprocess.run(["pgrep", "-f", word], capture_output=True, text=True)
    return found.stdout.split()


def test_run_command_success(effects):
    r = asyncio.run(effects.run_command(["echo", "hello"]))
    assert r.return_code == 0 and r.stdout.strip() == "hello"
    assert r.timed_out is False


def test_run_command_timeout_returns_bounded(effects):
    t0 = time.monotonic()
    r = asyncio.run(effects.run_command(["sleep", "30"], timeout=1))
    wall = time.monotonic() - t0
    assert r.timed_out is True and r.return_code == -1
    assert "timed out" in r.stderr
    assert wall < 10  # the whole point: the timeout path itself must be bounded


def test_run_command_timeout_kills_forked_grandchildren(effects, unique_sleep):
    """The wedge shape: sh -c forks, the grandchild holds the pipes.

    The process-group kill must take the WHOLE tree down and return within
    the drain bound — not wait for the grandchild's pipe EOF.
    """
    t0 = time.monotonic()
    r = asyncio.run(
        effects.run_command(
            ["/bin/sh", "-c", f"/bin/sh -c '{unique_sleep}' & sleep 30"],
            timeout=1,
        )
    )
    wall = time.monotonic() - t0
    assert r.timed_out is True
    assert wall < 10
    left = _alive(unique_sleep)
    assert left == [], f"orphaned processes survived: {left}"


def test_a_descendant_outside_the_group_does_not_hold_run_command(
    effects, unique_sleep
):
    """The rest of the wedge class: a check that starts something in a
    session of its own (`setsid`, a daemonising server) leaves a process the
    group kill cannot reach, holding the stdout/stderr pipes. The drain after
    the kill is bounded and the pipes are abandoned: without the bound,
    run_command waited exactly as long as that process lived (the audit's
    probe: 12 s for a 12 s sleep, the 72-minute wedge with one more fork)."""
    t0 = time.monotonic()
    r = asyncio.run(
        effects.run_command(
            ["/bin/sh", "-c", f"setsid {unique_sleep} & sleep 30"], timeout=1
        )
    )
    wall = time.monotonic() - t0
    assert _alive(unique_sleep), "the setsid process must outlive the group kill"
    assert r.timed_out is True and r.return_code == -1
    assert wall < 1 + effects._kill_drain_s + 2, f"run_command took {wall:.1f}s"


def test_run_command_never_shell_interprets(effects):
    # create_subprocess_exec semantics: metacharacters are argv, not shell.
    r = asyncio.run(effects.run_command(["echo", "a && rm -rf /"]))
    assert r.return_code == 0
    assert "a && rm -rf /" in r.stdout
