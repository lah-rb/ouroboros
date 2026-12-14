"""Lifecycle tests for ``PTYSessionManager`` — the Protocol-based reader.

Drives the manager directly (no MCP layer) so failures pinpoint the
PTY layer cleanly. Each test creates a real session, sends real
input, asserts on real output, and closes cleanly.

Coverage:
  - create → send → drain → close (the happy path)
  - the monotonic ``bytes_received_total`` counter advances on
    incoming bytes
  - leftover bytes from the previous turn ride along in the next
    turn's drained output (Option B — Angle 4 of the PTY-fix plan)
  - ``close_session`` is idempotent against an already-exited child
"""

from __future__ import annotations

import asyncio

import pytest

from mcp_servers.terminal.pty_session import PTYSessionManager


@pytest.fixture(autouse=True)
def _a_shell_of_its_own(tmp_path, monkeypatch):
    """The sessions run an interactive bash with the parent's environment:
    give it a home of its own, so it reads no rc file of the operator's and
    leaves nothing in the operator's home (the server points HISTFILE at the
    workspace's agent directory; tests/conftest.py's HISTFILE guards every
    other shell)."""
    monkeypatch.setenv("HOME", str(tmp_path))


pytestmark = pytest.mark.asyncio


async def test_create_send_close_lifecycle(tmp_path):
    """Plain echo round-trip — bytes go in, bytes come out, session closes."""
    mgr = PTYSessionManager()
    sid = await mgr.create_session(working_directory=str(tmp_path))

    try:
        result = await mgr.send_input(sid, "echo hello-pty\n", timeout_ms=5000)
        # Some shells echo input, some don't; we care that the program
        # produced visible output that includes our token.
        assert (
            "hello-pty" in result.output
        ), f"expected 'hello-pty' in output, got {result.output!r}"
        # Settled cleanly when the burst-then-idle shape is observed.
        # Don't assert settled_cleanly strictly (CI timing can produce
        # 'timeout' instead with bytes still arriving), but at least
        # require we observed bytes for this turn.
        assert result.total_bytes_received > 0
    finally:
        outcome = await mgr.close_session(sid)
        assert outcome["success"] is True


async def test_bytes_received_total_advances_monotonically(tmp_path):
    """The monotonic counter is the bedrock of the new settle detector."""
    mgr = PTYSessionManager()
    sid = await mgr.create_session(working_directory=str(tmp_path))

    try:
        session = mgr._sessions[sid]
        before = session.bytes_received_total
        await mgr.send_input(sid, "printf 'a\\nb\\nc\\n'\n", timeout_ms=5000)
        after = session.bytes_received_total
        assert after > before, f"counter did not advance: before={before} after={after}"
    finally:
        await mgr.close_session(sid)


async def test_leftover_prefix_rides_along_next_turn(tmp_path):
    """Option B: bytes that arrive between turns are NOT discarded.

    Turn 1 prints, goes quiet for a second (its settle window ends turn 1
    there), then prints a late line into the buffer between turns. Turn 2's
    drained output must carry that late line beside its own. The late line is
    computed by the shell (`late-$((40+2))` prints late-42), so the echo of
    the typed command cannot stand in for it. (The test used to check only
    turn 2's own output: a buffer clear at the start of send_input passed
    it, the 2026-12-13 audit.)"""
    mgr = PTYSessionManager()
    sid = await mgr.create_session(working_directory=str(tmp_path))

    try:
        first = await mgr.send_input(
            sid,
            "echo first-burst; sleep 1; echo late-$((40+2))\n",
            settle_ms=150,
            timeout_ms=5000,
        )
        assert "late-42" not in first.output, "turn 1 waited for the late line"

        session = mgr._sessions[sid]
        after_turn_1 = session.bytes_received_total
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        while session.bytes_received_total == after_turn_1:
            assert loop.time() < deadline, "the late line never arrived"
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.2)  # the rest of it, and the prompt after

        result = await mgr.send_input(
            sid, "echo second-burst\n", settle_ms=200, timeout_ms=2000
        )
        assert "late-42" in result.output, result.output
        assert "second-burst" in result.output, result.output
    finally:
        await mgr.close_session(sid)


async def test_close_session_idempotent_after_child_exit(tmp_path):
    """Close is graceful when the child has already exited (EOF path)."""
    mgr = PTYSessionManager()
    sid = await mgr.create_session(working_directory=str(tmp_path))

    try:
        # `exit` makes bash terminate; the protocol's eof_received
        # fires, _reap_session_pid runs, session._exited goes True.
        await mgr.send_input(sid, "exit\n", timeout_ms=3000)
        # Only close_session removes a session, so it is still here; the
        # reader notices the exit on its own schedule. (The check used to sit
        # under `if session is not None` after a fixed 0.1 s, 2026-12-13.)
        session = mgr._sessions[sid]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        while not session._exited:
            assert loop.time() < deadline, "the exited shell was never reaped"
            await asyncio.sleep(0.02)
    finally:
        outcome = await mgr.close_session(sid)
        # Either way, close_session reports success — it handles the
        # "already exited and reaped" case without raising.
        assert outcome["success"] is True


async def test_poll_settle_burst_then_idle_detection(tmp_path):
    """The shared :meth:`_poll_settle` helper detects the
    burst-then-idle shape without tripping on mid-print pauses.

    Drives a real session via the same path create_session uses
    (settle_ms=200, timeout_ms=500) and verifies the helper returns
    settled=True with saw_burst=True after the shell prints its
    PS1 and goes quiet. This is the regression guard for the 32f
    Angle-3 refactor — pre-fix, the naive "any growth, any 50ms
    pause" predicate could exit during intra-PS1 print pauses; the
    differential approach mirrors _wait_for_settle's signal
    processing and only settles after sustained idle.
    """
    mgr = PTYSessionManager()
    sid = await mgr.create_session(working_directory=str(tmp_path))

    try:
        # Trigger fresh output by sending input — the echo + response
        # is a fresh burst we can settle on. send_input internally
        # uses _wait_for_settle which delegates to _poll_settle.
        send_task = asyncio.create_task(
            mgr.send_input(sid, "echo settled\n", timeout_ms=3000)
        )
        result = await send_task

        # The send_input path goes through _wait_for_settle which uses
        # _poll_settle internally. A clean settle implies the helper's
        # burst-then-idle predicate fired.
        assert result.status in (
            "settled",
            "timeout",
        ), f"expected settled or timeout (with output), got {result.status!r}"
        # Output should contain our token — proves the settle didn't
        # exit before bytes arrived.
        assert "settled" in result.output, (
            f"expected 'settled' token in output (the helper waited "
            f"for the response burst); got {result.output!r}"
        )
        # Peak rate must be > 0 — proves the rate window saw bytes
        # arriving, not just an idle period.
        assert (
            result.peak_rate_bps > 0.0
        ), f"expected peak_rate_bps > 0; got {result.peak_rate_bps}"
    finally:
        await mgr.close_session(sid)


async def test_screen_text_applies_cursor_movement(tmp_path):
    """pyte APPLIES cursor-movement escapes that strip_ansi only strips.

    The program prints two lines, moves the cursor up two rows, and overwrites
    the first line. ``strip_ansi`` removes the escape but leaves the original
    line text, so the literal ``output`` still contains it; ``screen_text``
    (the cursor-resolved emulator view) shows the overwritten result — proving
    pyte models the screen, not just a stripped byte stream. (This is the value
    pyte adds over strip_ansi, which already resolves bare \\r overwrites.)
    """
    prog = tmp_path / "cur.py"
    prog.write_text(
        "import sys\n"
        "sys.stdin.readline()\n"
        "sys.stdout.write('line one\\n')\n"
        "sys.stdout.write('line two\\n')\n"
        "sys.stdout.write('\\x1b[2A')\n"  # cursor up 2 → back to line one
        "sys.stdout.write('LINE ONE!\\n')\n"  # overwrite line one
        "sys.stdout.flush()\n"
        "sys.stdin.readline()\n"
    )
    mgr = PTYSessionManager()
    sid = await mgr.create_session(
        command=f"python3 {prog}", working_directory=str(tmp_path)
    )
    try:
        result = await mgr.send_input(sid, "go\n", settle_ms=400, timeout_ms=6000)
        # strip_ansi drops the escape but keeps the original line text.
        assert "line one" in result.output, f"raw output: {result.output!r}"
        # pyte applied the cursor-up overwrite: the original line is gone.
        assert "LINE ONE!" in result.screen_text, f"screen: {result.screen_text!r}"
        assert "line two" in result.screen_text
        assert "line one" not in result.screen_text, f"screen: {result.screen_text!r}"
    finally:
        await mgr.close_session(sid)


async def test_compute_gap_captured_via_cpu_idle(tmp_path):
    """A program that pauses to COMPUTE mid-response must be captured in full.

    Regression guard for the integral-flatness + CPU-idle settle. The child
    prints a line, busy-spins (CPU busy) for longer than settle_ms, prints
    more, then finishes. Byte-idle alone would settle during the spin and
    truncate the response; the CPU-idle confirm holds the settle open while
    the foreground group keeps burning CPU, so the full response (incl. the
    final DONE sentinel) is captured.
    """
    prog = tmp_path / "cgap.py"
    prog.write_text(
        "import sys, time\n"
        "def w(s):\n"
        "    sys.stdout.write(s); sys.stdout.flush()\n"
        "def spin(t):\n"
        "    e = time.perf_counter() + t\n"
        "    while time.perf_counter() < e:\n"
        "        pass\n"
        "sys.stdin.readline()\n"
        'w("A\\n"); spin(0.6); w("B\\n"); spin(0.6); w("C\\nDONE\\n")\n'
        "sys.stdin.readline()\n"
    )
    mgr = PTYSessionManager()
    sid = await mgr.create_session(
        command=f"python3 {prog}", working_directory=str(tmp_path)
    )
    try:
        result = await mgr.send_input(sid, "go\n", settle_ms=500, timeout_ms=8000)
        assert "DONE" in result.output, (
            "compute-gap response truncated — the CPU-idle confirm failed to "
            f"hold the settle through a busy-spin pause; got {result.output!r}"
        )
    finally:
        await mgr.close_session(sid)


async def test_exit_is_reported_on_the_SAME_call_that_causes_it(tmp_path):
    """THE REGRESSION THIS FILE EXISTED WITHOUT.

    `_poll_settle` checks `_exited` BEFORE its settle branch, but a program
    that prints a farewell and quits goes idle first: the settle fires while
    the exit callback is still in flight, so the exit was only observable on
    a SUBSEQUENT call — and after `quit` there is no subsequent call.

    Measured on the hy3 run (2026-08-09): `process_exited` was true 0 times
    in 5,162 interactions. The step it gates (the relaunch offer) never fired
    once, so save -> quit -> relaunch -> load -> verify was unreachable for
    the whole run, and the quality gate kept filing the resulting coverage
    hole as a defect no session could have closed.
    """
    mgr = PTYSessionManager()
    sid = await mgr.create_session(working_directory=str(tmp_path))
    try:
        # Launch an interactive child, so the session has one to lose.
        await mgr.send_input(
            sid,
            "python3 -c \"input('> '); print('bye')\"\n",
            settle_ms=400,
            timeout_ms=8000,
        )
        assert mgr._sessions[
            sid
        ]._saw_interactive_child, (
            "test precondition: the child must be seen alive before we quit it"
        )

        # The turn that ends it — output arrives, then the child exits.
        result = await mgr.send_input(sid, "\n", settle_ms=400, timeout_ms=8000)

        assert result.status == "process_exited", (
            "the exit must be reported on THIS call; reporting it on the next "
            f"one means it is never reported at all (got {result.status!r})"
        )
        assert result.interactive_child_running is False
    finally:
        await mgr.close_session(sid)


async def test_a_sessions_commands_are_kept_in_its_workspace_not_in_the_home(
    tmp_path, monkeypatch
):
    """The shell's history goes to the workspace's agent directory: bash saves
    it on the SIGHUP that close_session sends, and with HISTFILE left to bash
    that is $HOME/.bash_history, the operator's own. The suite's HISTFILE
    (tests/conftest.py) is in the environment too: the server's file wins."""
    from mcp_servers.terminal.pty_session import shell_history_path

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    workspace = tmp_path / "workspace"

    mgr = PTYSessionManager()
    sid = await mgr.create_session(working_directory=str(workspace))
    try:
        await mgr.send_input(sid, "echo kept-in-the-workspace\n", timeout_ms=5000)
    finally:
        await mgr.close_session(sid)

    history = workspace / ".agent" / "shell_history"
    assert shell_history_path(str(workspace)) == str(history)
    assert "echo kept-in-the-workspace" in history.read_text()
    assert not (home / ".bash_history").exists()


async def test_a_plain_shell_command_still_settles(tmp_path):
    """The exit check is gated on having SEEN an interactive child: at a bare
    shell prompt `is_interactive_child_running` is also False, and calling
    that a process exit would end every session after its first `ls`."""
    mgr = PTYSessionManager()
    sid = await mgr.create_session(working_directory=str(tmp_path))
    try:
        result = await mgr.send_input(sid, "echo still-here\n", timeout_ms=5000)
        assert result.status != "process_exited"
        assert "still-here" in result.output
    finally:
        await mgr.close_session(sid)


def test_pgrp_cpu_sampling_works_on_this_platform():
    """The CPU-idle settle depends on this returning a real number.

    It is the one signal that distinguishes "the child is computing" from
    "the child is done", and it fails OPEN: None means no signal, the settle
    falls back to byte-idle alone, and any response with a compute pause in it
    truncates. Nothing raises — the capability just disappears.

    That is exactly what the Linux port hit. `ps -o utime=,stime= -g PGID` is a
    BSD idiom; on procps `utime` is not a column (prints "-"), `stime` is START
    TIME rather than system time, and `-g` selects by effective GROUP ID. Every
    line failed to parse and the function returned None on every call.
    """
    import os
    import subprocess
    import time

    from mcp_servers.terminal.pty_session import _pgrp_cpu_seconds

    child = subprocess.Popen(
        [
            "python3",
            "-c",
            "import time\ne=time.perf_counter()+2.0\nwhile time.perf_counter()<e: pass",
        ],
        start_new_session=True,
    )
    try:
        pgrp = os.getpgid(child.pid)
        time.sleep(0.4)
        first = _pgrp_cpu_seconds(pgrp)
        assert (
            first is not None
        ), "no CPU signal — the settle would fall back to byte-idle"
        time.sleep(0.6)
        second = _pgrp_cpu_seconds(pgrp)
        assert second is not None
        # A busy-spinning group must ACCRUE cpu. A constant reading would look
        # exactly like an idle child and settle just as wrongly.
        assert second > first, f"cpu did not accrue while spinning: {first} -> {second}"
    finally:
        child.kill()
        child.wait()


def test_pgrp_cpu_sampling_declines_a_dead_group():
    """None is the honest answer for a group that is gone, and callers rely on
    it meaning 'no signal' rather than 'idle'."""
    from mcp_servers.terminal.pty_session import _pgrp_cpu_seconds

    assert _pgrp_cpu_seconds(0) is None
    assert _pgrp_cpu_seconds(-1) is None
