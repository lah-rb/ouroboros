"""The context probe stops only the servers it started (core/context_probe.py).

Until 2026-12-21 the probe found its rung servers with `pgrep -f api/main.py`
and SIGTERMed every match but itself. On the Mac that reaches the website's own
LLMVP, a process the probe never started, and the machines' standing rule is
that no process is looked up by name. It now keeps the server it starts (in a
session of its own) and signals that server's process group, which also holds a
child it spawned, and nothing else; a stranger already on a rung's port stops
the run instead of answering for the rung. These run over a stubbed process
table: nothing is signalled for real.
"""

from __future__ import annotations

import os
import signal
import socket
from types import SimpleNamespace

import pytest

import core.context_probe as cp
import core.wired_mem_recorder as recorder

SERVER, CHILD, STRANGER = 4000, 4001, 777


class _Table:
    """The machine's processes, pid -> (process group, command line), and every
    signal sent, as os.kill / os.killpg see them. ``ignores``: the signals the
    members of a group survive."""

    def __init__(self, ignores=()):
        self.procs = {
            STRANGER: (STRANGER, "python api/main.py"),  # the website's LLMVP
            os.getpid(): (os.getpgid(0), "python api/main.py --probe-context x"),
        }
        self.sent: list = []
        self.ignores = set(ignores)

    def start_server(self):
        self.procs[SERVER] = (SERVER, "python api/main.py")
        self.procs[CHILD] = (SERVER, "python -m some_gpu_worker")  # its child

    def kill(self, pid, sig):
        self.sent.append(("kill", pid, sig))
        if pid not in self.procs:
            raise ProcessLookupError(pid)
        if sig and sig not in self.ignores:
            del self.procs[pid]

    def killpg(self, pgid, sig):
        self.sent.append(("killpg", pgid, sig))
        members = [p for p, (g, _cmd) in self.procs.items() if g == pgid]
        if not members:
            raise ProcessLookupError(pgid)
        if sig and sig not in self.ignores:
            for p in members:
                del self.procs[p]

    def run(self, args, **kw):
        """subprocess.run, which knows only `pgrep -f <pattern>`."""
        assert args[:2] == ["pgrep", "-f"], args
        pids = [str(p) for p, (_g, cmd) in self.procs.items() if args[2] in cmd]
        return SimpleNamespace(stdout="\n".join(pids) + "\n", returncode=0)

    def signalled(self, pid) -> list:
        return [s for s in self.sent if s[1] == pid]


class _Proc:
    """subprocess.Popen of a started server: alive while its pid is in the
    table."""

    def __init__(self, table, pid=SERVER):
        self.table, self.pid = table, pid

    def poll(self):
        return None if self.pid in self.table.procs else 0


@pytest.fixture
def table(monkeypatch):
    t = _Table()
    monkeypatch.setattr(cp.os, "kill", t.kill)
    monkeypatch.setattr(cp.os, "killpg", t.killpg)
    monkeypatch.setattr(cp.subprocess, "run", t.run)
    monkeypatch.setattr(cp.time, "sleep", lambda s: None)
    return t


def _healthy(query: str, timeout: int = 10) -> dict:
    if "health { status }" in query:
        return {"data": {"health": {"status": "ok"}}}
    if "decodeFailures" in query:
        return {"data": {"health": {"decodeFailures": 0, "unservable": False}}}
    return {
        "data": {"completion": {"text": "def merge(a, b): ...", "generatedTokens": 9}}
    }


@pytest.fixture
def probe(monkeypatch, tmp_path, table):
    """A Probe whose rung server is a stand-in in the process table."""
    monkeypatch.setattr(cp, "LLMVP", tmp_path)
    monkeypatch.setattr(recorder, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(cp, "q", _healthy)
    # raising=False: the same tests ran against the probe before the change,
    # which had no port check
    monkeypatch.setattr(cp, "port_in_use", lambda cfg: None, raising=False)

    def popen(*a, **k):
        assert k.get("start_new_session") is True  # its own process group
        table.start_server()
        return _Proc(table)

    monkeypatch.setattr(cp.subprocess, "Popen", popen)
    p = object.__new__(cp.Probe)
    p.args = SimpleNamespace(boot_timeout=60, gens=2, resolution=2048, no_write=True)
    p.base = tmp_path / "run"
    p.base.mkdir()
    p.results = []
    p.server = None
    p.lines = []
    p.log = p.lines.append
    return p


def _config(tmp_path):
    path = tmp_path / "configs" / "text-model.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text("model:\n  name: text-model\n  n_ctx: 8192\n")
    return path


def test_a_rung_signals_only_the_server_it_started(probe, table, tmp_path):
    """THE HAZARD: another LLMVP on the machine (the Mac's website server) and
    the probe itself both run api/main.py; only the rung's own server, and the
    child in its process group, are stopped."""
    r = probe.rung("text-model", _config(tmp_path), 4096, vision=False)
    assert r.verdict == "pass"
    assert table.signalled(STRANGER) == []
    assert table.signalled(os.getpid()) == []
    assert STRANGER in table.procs and os.getpid() in table.procs
    assert ("killpg", SERVER, signal.SIGTERM) in table.sent
    assert SERVER not in table.procs and CHILD not in table.procs
    assert probe.server is None


def test_a_stranger_on_the_rungs_port_stops_the_run_unsignalled(
    probe, table, tmp_path, monkeypatch
):
    """The probe no longer clears the way by name: a server it did not start on
    the rung's port would answer the rung's health checks and generations, so
    the run stops there, before anything is edited, started or signalled."""
    monkeypatch.setattr(cp, "port_in_use", lambda cfg: 8008, raising=False)
    path = _config(tmp_path)
    before = path.read_text()
    with pytest.raises(RuntimeError, match="port 8008 .* already answers"):
        probe.rung("text-model", path, 4096, vision=False)
    assert table.sent == []
    assert SERVER not in table.procs
    assert path.read_text() == before


def test_a_server_left_by_an_earlier_rung_is_stopped_before_the_next(
    probe, table, tmp_path
):
    """A rung that raised before its stop left its server up: the next rung
    stops that one (its own) before it starts another."""
    left = 5000
    table.procs[left] = (left, "python api/main.py")
    probe.server = _Proc(table, pid=left)
    probe.rung("text-model", _config(tmp_path), 4096, vision=False)
    assert table.sent[:2] == [
        ("killpg", left, 0),
        ("killpg", left, signal.SIGTERM),
    ]
    assert left not in table.procs
    assert table.signalled(STRANGER) == []


def test_a_run_stops_its_own_server_when_a_rung_fails(probe, table, monkeypatch):
    """run()'s finally stops the server a failed rung left up, and only it."""
    monkeypatch.setattr(cp, "WIRED_RECORDER", probe.base / "no-recorder.py")
    probe.args.configs = ["text-model"]
    probe.prev_pointer = "text-model"
    probe.ceiling_gb, probe.rec = 100.0, None

    def model(cfg):
        table.start_server()
        probe.server = _Proc(table)
        raise RuntimeError("rung failed mid-way")

    probe.model = model
    with pytest.raises(RuntimeError, match="mid-way"):
        probe.run()
    assert SERVER not in table.procs and CHILD not in table.procs
    assert table.signalled(STRANGER) == []


# ── stop_started ──────────────────────────────────────────────────────


def test_a_group_that_ignores_sigterm_is_killed_after_180_s(table):
    table.ignores = {signal.SIGTERM}
    table.start_server()
    lines: list = []
    cp.stop_started(_Proc(table), lines.append)
    sent = [s for s in table.sent if s[2] != 0]
    assert sent == [
        ("killpg", SERVER, signal.SIGTERM),
        ("killpg", SERVER, signal.SIGKILL),
    ]
    assert len([s for s in table.sent if s[2] == 0]) == 182  # 1 + 180 + 1 checks
    assert lines == [
        f"    server pid {SERVER} ignored SIGTERM 180s — SIGKILL to its group"
    ]
    assert SERVER not in table.procs and STRANGER in table.procs


def test_a_group_that_survives_sigkill_is_an_error(table):
    table.ignores = {signal.SIGTERM, signal.SIGKILL}
    table.start_server()
    with pytest.raises(RuntimeError, match="group 4000 survived SIGKILL"):
        cp.stop_started(_Proc(table), lambda line: None)
    assert table.signalled(STRANGER) == []


def test_nothing_started_or_nothing_left_is_not_signalled(table):
    cp.stop_started(None, lambda line: None)
    assert table.sent == []
    cp.stop_started(_Proc(table), lambda line: None)  # its group is gone
    assert table.sent == [("killpg", SERVER, 0)]


def test_the_leader_is_reaped_before_its_group_is_read(table):
    """A server that exited is a zombie in its group until the probe waits on
    it: the check polls it first."""
    polled: list = []

    class _Zombie(_Proc):
        def poll(self):
            polled.append(len(table.sent))
            return super().poll()

    cp.stop_started(_Zombie(table), lambda line: None)
    assert polled[0] == 0  # before the first look at the group


# ── port_in_use ───────────────────────────────────────────────────────


def test_port_in_use_sees_a_listener_and_not_a_closed_port(monkeypatch):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    monkeypatch.setattr(cp, "_port", lambda name: port)
    try:
        assert cp.port_in_use("any") == port
    finally:
        listener.close()
    assert cp.port_in_use("any") is None


def test_a_member_the_probe_may_not_signal_still_counts(monkeypatch):
    """EPERM from the group means a member is there (it changed its user): the
    group is not gone, and the stop keeps waiting rather than moving on."""

    def killpg(pgid, sig):
        raise PermissionError(pgid)

    monkeypatch.setattr(cp.os, "killpg", killpg)
    assert cp._group_alive(SimpleNamespace(pid=SERVER, poll=lambda: None))


# ── the recorder samples the rung server by its pid ───────────────────


def test_the_rung_servers_pid_is_on_file_while_it_is_up(
    probe, table, tmp_path, monkeypatch
):
    """The recorder (core/wired_mem_recorder.py --pid-file) samples the process in this file: the rung server
    while it is up, nothing after its stop."""
    seen: list = []
    real = cp.stop_started

    def stop(server, log):
        if server is not None:
            seen.append((probe.base / cp.RUNG_PID_FILE).read_text())
        real(server, log)

    monkeypatch.setattr(cp, "stop_started", stop)
    probe.rung("text-model", _config(tmp_path), 4096, vision=False)
    assert seen == [str(SERVER)]
    assert not (probe.base / cp.RUNG_PID_FILE).exists()


def test_the_run_starts_the_recorder_on_the_rung_pid_file(probe, table, monkeypatch):
    started: list = []

    def popen(args, **kw):
        started.append(list(args))
        return SimpleNamespace(pid=6000, poll=lambda: None, terminate=lambda: None)

    monkeypatch.setattr(cp.subprocess, "Popen", popen)
    monkeypatch.setattr(
        cp, "WIRED_RECORDER", cp.Path(__file__)
    )  # exists: the run starts it
    probe.args.configs = []
    probe.prev_pointer = "text-model"
    probe.ceiling_gb, probe.rec = 100.0, None
    probe.run()
    (args,) = started
    assert args[args.index("--pid-file") + 1] == str(probe.base / cp.RUNG_PID_FILE)
    assert "--watch" not in args
