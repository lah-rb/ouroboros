"""The wired-memory flight recorder (core/wired_mem_recorder.py) samples ONE process, the one it is told.

Until 2026-12-21 its watched_rss column was the first process whose command line held `api/main.py` (--watch). On
the Mac that can be the website's LLMVP instead of the context probe's rung server, and the machines' rule is that
no process is looked up by name. It now takes --pid, or --pid-file (the context probe's rung server, re-read every
sample). A stubbed process table: nothing is read from the real one.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import core.wired_mem_recorder as rec


class _Proc:
    def __init__(self, pid, rss):
        self.pid, self._rss = pid, rss

    def memory_info(self):
        return SimpleNamespace(rss=self._rss)


@pytest.fixture
def table(monkeypatch):
    """pid -> (command line, RSS); psutil.Process reads it, process_iter (a scan by command line) must not be
    used at all."""
    procs = {
        777: ("python api/main.py", 9_000),  # the website's LLMVP
        4000: ("python api/main.py", 4_000),  # the probe's rung server
    }

    def process(pid):
        if pid not in procs:
            raise rec.psutil.NoSuchProcess(pid)
        return _Proc(pid, procs[pid][1])

    def scan(*a, **k):
        raise AssertionError("the recorder scanned the process table by command line")

    monkeypatch.setattr(rec.psutil, "Process", process)
    monkeypatch.setattr(rec.psutil, "process_iter", scan)
    return procs


def test_a_pid_is_sampled_and_no_other(table):
    assert rec.Watched(pid=4000).rss() == 4_000


def test_the_pid_file_is_read_again_at_every_sample(table, tmp_path):
    """The context probe's rung server changes from rung to rung: the file says which, and no file means
    none is up."""
    f = tmp_path / "rung_server.pid"
    w = rec.Watched(pid_file=f)
    assert w.rss() == 0
    f.write_text("4000")
    assert w.rss() == 4_000
    table[4001] = ("python api/main.py", 5_000)
    f.write_text("4001\n")
    assert w.rss() == 5_000
    f.unlink()
    assert w.rss() == 0


def test_a_process_that_is_gone_reads_zero(table):
    w = rec.Watched(pid=4000)
    assert w.rss() == 4_000
    del table[4000]
    w._proc = None
    assert w.rss() == 0
    assert rec.Watched(pid=5).rss() == 0


def test_nothing_named_is_sampled_without_a_pid(table):
    assert rec.Watched().rss() == 0


def test_the_command_line_takes_a_pid_or_a_pid_file_and_no_name():
    ap = rec.build_parser()
    assert ap.parse_args(["--pid", "12"]).pid == 12
    assert str(ap.parse_args(["--pid-file", "/x/p"]).pid_file) == "/x/p"
    with pytest.raises(SystemExit):
        ap.parse_args(["--watch", "api/main.py"])
    with pytest.raises(SystemExit):
        ap.parse_args(["--pid", "1", "--pid-file", "/x"])
