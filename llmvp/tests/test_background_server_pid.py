"""Background-server PID handling — a pid is not an identity.

Two hazards lived in `stop_background_server`, both in uncovered code:

* PID REUSE. The stop path read an int from PID_FILE, checked only
  `psutil.Process(pid).is_running()` — true for ANY live process holding that
  number — then SIGTERMed it and, ten seconds later, SIGKILLed it. After a
  reboot or pid wraparound that is a SIGKILL aimed at an unrelated program.
  Nothing verified the target was actually our server.

* UNSTOPPABLE ORPHAN. A blanket `finally` removed PID_FILE unconditionally,
  including on the `except Exception: return False` path. A server that failed
  to die was then a running process holding the GPU with no PID file, which
  the CLI reports as "no background server is running" — forever.

Both are now guarded by `_owning_server_process`, which signals only a process
whose cmdline identifies it as ours.
"""

from __future__ import annotations


from types import SimpleNamespace

import pytest

import api.main as main


class _FakeProc:
    """psutil.Process stand-in with a controllable cmdline and liveness."""

    def __init__(self, cmdline, running=True):
        self._cmdline = cmdline
        self._running = running

    def is_running(self):
        return self._running

    def cmdline(self):
        return self._cmdline


@pytest.fixture
def pid_file(tmp_path, monkeypatch):
    f = tmp_path / "llmvp.pid"
    monkeypatch.setattr(main, "PID_FILE", str(f))
    return f


# ── identity ──────────────────────────────────────────────────────────────


def test_owning_process_accepts_our_server(monkeypatch):
    monkeypatch.setattr(
        main.psutil, "Process", lambda pid: _FakeProc(["python", "api/main.py"])
    )
    assert main._owning_server_process(4321) is not None


def test_owning_process_rejects_a_recycled_pid(monkeypatch):
    """THE hazard: a live process that is NOT ours must never be signalled."""
    monkeypatch.setattr(
        main.psutil, "Process", lambda pid: _FakeProc(["/usr/bin/ssh", "prod-box"])
    )
    assert main._owning_server_process(4321) is None


def test_owning_process_rejects_a_dead_pid(monkeypatch):
    monkeypatch.setattr(
        main.psutil,
        "Process",
        lambda pid: _FakeProc(["python", "api/main.py"], running=False),
    )
    assert main._owning_server_process(4321) is None


def test_owning_process_rejects_an_unreadable_process(monkeypatch):
    def _boom(pid):
        raise main.psutil.AccessDenied(pid)

    monkeypatch.setattr(main.psutil, "Process", _boom)
    assert main._owning_server_process(4321) is None


# ── stop ──────────────────────────────────────────────────────────────────


def test_stop_never_signals_a_recycled_pid(pid_file, monkeypatch):
    """A recycled pid must be treated as stale: cleaned up, never killed."""
    pid_file.write_text("4321")
    monkeypatch.setattr(
        main.psutil, "Process", lambda pid: _FakeProc(["/usr/bin/ssh", "prod-box"])
    )
    kills = []
    monkeypatch.setattr(main.os, "kill", lambda pid, sig: kills.append((pid, sig)))

    assert main.stop_background_server() is True
    assert kills == [], "signalled a process that was not our server"
    assert not pid_file.exists()


def test_stop_keeps_the_pid_file_when_the_server_survives(pid_file, monkeypatch):
    """The orphan guard: if the process is still alive after SIGKILL, the file
    must SURVIVE so the CLI can still reach it."""
    pid_file.write_text("4321")
    monkeypatch.setattr(
        main.psutil, "Process", lambda pid: _FakeProc(["python", "api/main.py"])
    )
    monkeypatch.setattr(main.os, "kill", lambda pid, sig: None)  # signals do nothing
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    monkeypatch.setattr(main.time, "time", _fake_clock())

    assert main.stop_background_server() is False
    assert pid_file.exists(), (
        "dropped the PID file for a server that is STILL RUNNING — it is now "
        "unreachable and the CLI will report 'not running' forever"
    )


def test_stop_removes_the_pid_file_once_the_server_is_gone(pid_file, monkeypatch):
    pid_file.write_text("4321")
    state = {"alive": True}

    def _proc(pid):
        return _FakeProc(["python", "api/main.py"], running=state["alive"])

    def _kill(pid, sig):
        state["alive"] = False  # SIGTERM lands

    monkeypatch.setattr(main.psutil, "Process", _proc)
    monkeypatch.setattr(main.os, "kill", _kill)
    monkeypatch.setattr(main.time, "sleep", lambda s: None)

    assert main.stop_background_server() is True
    assert not pid_file.exists()


def test_stop_without_a_pid_file_is_a_clean_no_op(pid_file):
    assert not pid_file.exists()
    assert main.stop_background_server() is False


def test_stop_cleans_up_an_unreadable_pid_file(pid_file):
    pid_file.write_text("not-a-number")
    assert main.stop_background_server() is True
    assert not pid_file.exists()


# ── start ─────────────────────────────────────────────────────────────────


def test_start_refuses_when_a_live_server_owns_the_pid(pid_file, monkeypatch):
    pid_file.write_text("4321")
    monkeypatch.setattr(
        main.psutil, "Process", lambda pid: _FakeProc(["python", "api/main.py"])
    )
    with pytest.raises(RuntimeError, match="already running"):
        main.start_background_server()


def test_start_clears_a_stale_pid_file_instead_of_refusing(pid_file, monkeypatch):
    """A crashed server leaves the file behind. Refusing on file existence
    alone made hand-deleting it the only recovery."""
    pid_file.write_text("4321")
    monkeypatch.setattr(
        main.psutil, "Process", lambda pid: _FakeProc(["/usr/bin/ssh", "prod"])
    )
    # Stop before the heavy subprocess launch — the staleness handling is the
    # behavior under test, not the spawn.
    monkeypatch.setattr(
        main, "get_config", lambda: (_ for _ in ()).throw(RuntimeError("stop here"))
    )
    with pytest.raises(RuntimeError, match="stop here"):
        main.start_background_server()
    assert not pid_file.exists(), "stale PID file was not cleared"


def _fake_clock():
    """Monotonic-ish clock that runs past any timeout on repeated calls."""
    ticks = iter([0.0] + [i * 5.0 for i in range(1, 200)])

    def _t():
        try:
            return next(ticks)
        except StopIteration:
            return 1e6

    return _t


# ── foreground registration (2026-07-26) ──────────────────────────────────


def test_foreground_server_registers_so_stop_can_find_it(pid_file, monkeypatch):
    """A foreground server used to be INVISIBLE to --stop, because only
    --backend wrote PID_FILE. On 2026-07-25 one held port 8008 for seven
    hours while an overnight chain's --stop calls all reported success
    against a different pid, and the config switches they were meant to
    perform silently never happened."""
    monkeypatch.setattr(main.os, "getpid", lambda: 4321)
    main._register_foreground_pid()
    assert pid_file.read_text().strip() == "4321"


def test_foreground_refuses_when_a_live_server_already_owns_the_pid(
    pid_file, monkeypatch
):
    pid_file.write_text("999")
    monkeypatch.setattr(
        main.psutil, "Process", lambda pid: _FakeProc(["python", "api/main.py"])
    )
    with pytest.raises(RuntimeError, match="already running"):
        main._register_foreground_pid()


def test_foreground_claims_over_a_stale_pid(pid_file, monkeypatch):
    pid_file.write_text("999")
    monkeypatch.setattr(
        main.psutil, "Process", lambda pid: _FakeProc(["/usr/bin/ssh", "prod"])
    )
    monkeypatch.setattr(main.os, "getpid", lambda: 4321)
    main._register_foreground_pid()
    assert pid_file.read_text().strip() == "4321"


def test_release_only_removes_our_own_pid_file(pid_file, monkeypatch):
    """A later server may legitimately own PID_FILE by the time we exit;
    removing it then would make THAT server unstoppable."""
    pid_file.write_text("5555")  # someone else's
    monkeypatch.setattr(main.os, "getpid", lambda: 4321)
    main._release_foreground_pid()
    assert pid_file.exists(), "clobbered another server's PID file"

    pid_file.write_text("4321")  # ours
    main._release_foreground_pid()
    assert not pid_file.exists()


def test_main_registers_and_releases_around_the_foreground_server(
    pid_file, monkeypatch
):
    """WIRING test, not a unit test. The helpers above can all pass while
    main() never calls them — verified by mutation 2026-07-26: deleting the
    _register_foreground_pid() call site broke nothing. That is precisely the
    bug this work fixes (a foreground server that never registers), so the
    call site itself has to be pinned.
    """
    seen = {}

    def _fake_run_server(**kwargs):
        # mid-serve: the pid file must exist and be ours
        seen["pid_during_serve"] = pid_file.read_text().strip()

    monkeypatch.setattr(main, "run_server", _fake_run_server)
    monkeypatch.setattr(main.os, "getpid", lambda: 4321)
    monkeypatch.setattr(main.sys, "argv", ["api/main.py"])

    class _Cfg:
        class app:
            host, port, log_level, backend_timeout = "0.0.0.0", 8008, "info", 180

        class logging:
            directory = "logs"

        class model:
            path = "/tmp/none.gguf"

    monkeypatch.setattr(main, "get_config", lambda: _Cfg())
    monkeypatch.setattr(main, "init_config", lambda *a, **k: _Cfg())

    rc = main.main()

    assert rc == 0
    assert seen.get("pid_during_serve") == "4321", (
        "foreground server did not register in PID_FILE — --stop cannot find "
        "it, which is how one held port 8008 for seven hours"
    )
    assert not pid_file.exists(), "PID file not released on clean exit"


def test_backend_child_does_not_refuse_its_own_registration(pid_file, monkeypatch):
    """REGRESSION 2026-07-26. start_background_server writes the CHILD's pid,
    then the child re-execs main.py WITHOUT --backend and reaches
    _register_foreground_pid. It must recognize its own pid rather than
    concluding a server is already running.

    The first version of the foreground-registration change did not, so every
    --backend start killed itself:
        "Server started in background (PID: 91015)"
        "RuntimeError: A server is already running (PID: 91015)"
    Caught in production, not by the unit tests — those all used a pid
    different from the one in the file, which is the one case that works.
    """
    pid_file.write_text("4321")
    monkeypatch.setattr(main.os, "getpid", lambda: 4321)  # we ARE 4321
    monkeypatch.setattr(
        main.psutil, "Process", lambda pid: _FakeProc(["python", "api/main.py"])
    )
    main._register_foreground_pid()  # must NOT raise
    assert pid_file.read_text().strip() == "4321"


# ── a server that exits during startup (2026-12-13) ──────────────────────


class _ExitedChild:
    """A server process that has already ended with ``code``."""

    pid = 4321

    def __init__(self, code):
        self.returncode = code

    def poll(self):
        return self.returncode


def test_the_wait_ends_at_once_when_the_server_has_exited(monkeypatch):
    """A refused config or a missing persona file ends the server in a second;
    the wait used to poll the dead process for the whole timeout."""
    asked = []
    monkeypatch.setattr(
        main.urllib.request, "urlopen", lambda *a, **k: asked.append(a) or 1 / 0
    )
    with pytest.raises(main.ServerExitedAtStartup, match="code 3"):
        main._wait_until_ready("127.0.0.1", 1, timeout=180, proc=_ExitedChild(3))
    assert asked == [], "a dead process is not polled"


def test_a_server_that_exits_at_startup_is_reported_and_leaves_no_pid_file(
    pid_file, monkeypatch, tmp_path
):
    """--backend used to print a warning after the full timeout and return as
    if started, leaving a PID file that named a dead process. It raises now,
    with the server's own last lines."""
    from types import SimpleNamespace

    log_dir = tmp_path / "logs"
    cfg = SimpleNamespace(
        app=SimpleNamespace(host="127.0.0.1", port=1, backend_timeout=180),
        logging=SimpleNamespace(directory=log_dir),
    )
    monkeypatch.setattr(main, "get_config", lambda: cfg)

    def popen(cmd, stdout, stderr, start_new_session):
        stdout.write("FileNotFoundError: persona [default]: no such file\n")
        return _ExitedChild(3)

    monkeypatch.setattr(main.subprocess, "Popen", popen)
    with pytest.raises(RuntimeError) as err:
        main.start_background_server()
    assert "code 3" in str(err.value)
    assert "persona [default]: no such file" in str(err.value)
    assert not pid_file.exists()

    # A server that got as far as registering removes the PID file itself as
    # it dies (seen live): the report is the same, not a FileNotFoundError.
    real_wait = main._wait_until_ready

    def wait_after_the_child_cleaned_up(*a, **k):
        pid_file.unlink()
        return real_wait(*a, **k)

    monkeypatch.setattr(main, "_wait_until_ready", wait_after_the_child_cleaned_up)
    with pytest.raises(RuntimeError, match="code 3"):
        main.start_background_server()


# ── --restart waits on its own server, never on a name ─────────────────────


def _restartable(monkeypatch):
    """This machine names a model (a restart is refused where none is named),
    and the relaunch's log (/tmp/llmvp_restart.log) is not opened for real."""
    monkeypatch.setattr(main, "active_config_path", lambda: "a-model.yaml")
    real = open

    def opener(path, *a, **k):
        if path == "/tmp/llmvp_restart.log":
            return SimpleNamespace()
        return real(path, *a, **k)

    monkeypatch.setattr(main, "open", opener, raising=False)


def test_restart_waits_on_the_pid_file_server_and_not_on_a_name(monkeypatch, pid_file):
    """`llmvp.py --restart` waited until no `api/main.py` was left by name
    (pgrep) before relaunching, so another LLMVP on the machine (the Mac's
    website server) held it for the whole 90 s. It waits on the server PID_FILE
    named, which --stop stops, and runs no process lookup by name."""
    pid_file.write_text("4321")
    ran: list = []
    asked: list = []
    gone_after = 2  # the stopped server is still exiting for two looks

    def run(args, **kw):
        ran.append(list(args))
        if args[0] == "pgrep":  # what the old wait asked: another LLMVP is up
            return SimpleNamespace(stdout=b"777\n", returncode=0)
        pid_file.unlink()  # --stop: our server signalled, its file removed
        return SimpleNamespace(stdout=b"", returncode=0)

    def owner(pid):
        asked.append(pid)
        return (
            _FakeProc(["python", "api/main.py"]) if len(asked) <= gone_after else None
        )

    relaunched: list = []
    monkeypatch.setattr(main.subprocess, "run", run)
    monkeypatch.setattr(main, "_owning_server_process", owner)
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    monkeypatch.setattr(
        main.subprocess, "Popen", lambda cmd, **kw: relaunched.append(cmd)
    )
    _restartable(monkeypatch)

    assert main.restart_background_server(purge=False) == 0
    assert [a for a in ran if a[0] == "pgrep"] == []
    assert ran == [[main.sys.executable, ran[0][1], "--stop"]]
    assert asked == [4321, 4321, 4321]
    assert len(relaunched) == 1 and relaunched[0][-1] == "--backend"


def test_restart_with_no_background_server_waits_on_nothing(monkeypatch, pid_file):
    ran: list = []
    monkeypatch.setattr(
        main.subprocess, "run", lambda args, **kw: ran.append(list(args))
    )
    monkeypatch.setattr(
        main, "_owning_server_process", lambda pid: pytest.fail("no pid to ask")
    )
    monkeypatch.setattr(main.time, "sleep", lambda s: None)
    monkeypatch.setattr(main.subprocess, "Popen", lambda cmd, **kw: None)
    _restartable(monkeypatch)
    assert main.restart_background_server(purge=False) == 0
    assert [a[-1] for a in ran] == ["--stop"]
