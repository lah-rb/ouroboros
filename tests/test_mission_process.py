"""A mission is running in a directory when a process IS its `ouroboros.py start`, by the kernel's record of that
process; never because some command line holds the words.

On 2026-12-25 a shell whose text happened to hold "ouroboros.py start" and a workspace's name made `mission clean` refuse
"running", which nothing overrides and which would have kept a tier arm from starting. The processes here are real ones:
a script named ouroboros.py that only sleeps.
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
import time

import pytest

from agent import processes
from agent.history.store import mission_is_running

NAME = "asked-about-ws"


@pytest.fixture
def run(tmp_path):
    """Start a real process and wait until the kernel shows its vector; every one is ended after the test."""
    (tmp_path / "repo").mkdir()
    script = tmp_path / "repo" / "ouroboros.py"
    script.write_text("import time\ntime.sleep(60)\n")
    started = []

    def start(*argv, cwd=None, program=(sys.executable,), script=str(script)):
        full = [*program, *([script] if script else []), *map(str, argv)]
        proc = subprocess.Popen(full, cwd=cwd)
        started.append(proc)
        for _ in range(200):
            if any(p == proc.pid and v == full for p, v, _ in processes.processes()):
                return proc
            time.sleep(0.02)
        raise AssertionError(f"{full} never showed")

    yield start
    for proc in started:
        proc.kill()
        proc.wait()


@pytest.fixture
def ws(tmp_path):
    path = tmp_path / "a" / NAME
    path.mkdir(parents=True)
    return path


def test_a_real_start_on_the_directory_is_running(run, ws):
    assert mission_is_running(str(ws)) is False
    proc = run("start", "--working-dir", ws)
    assert mission_is_running(str(ws)) is True
    assert processes.mission_process(str(ws)) == proc.pid
    proc.kill()
    proc.wait()
    assert mission_is_running(str(ws)) is False
    assert not (ws / ".agent").exists(), "asking creates nothing"


@pytest.mark.parametrize(
    "how",
    ["equals", "shortened", "after others", "relative", "link", "no argument", "options", "the last of two"],
)  # fmt: skip
def test_the_directory_is_read_as_the_command_reads_it(run, ws, tmp_path, how):
    link = tmp_path / "link"
    link.symlink_to(ws)
    argv, kw = {
        "equals": ([f"--working-dir={ws}"], {}),
        "shortened": (["--work", ws], {}),
        "after others": (["--max-cycles", "5", "-v", "--working-dir", ws], {}),
        "relative": (["--working-dir", NAME], {"cwd": ws.parent}),
        "link": (["--working-dir", link], {}),
        "no argument": ([], {"cwd": ws}),
        "options": (["--working-dir", ws], {"program": (sys.executable, "-u", "-X", "dev")}),
        "the last of two": (["--working-dir", "/elsewhere", "--working-dir", ws], {}),
    }[how]  # fmt: skip
    run("start", *argv, **kw)
    assert mission_is_running(str(ws)) is True


@pytest.mark.parametrize(
    "how",
    ["a shell that holds the words", "an argument of another script", "python -c", "another command", "same base name",
     "a directory inside it", "relative from elsewhere", "no argument from elsewhere", "the name in another option"],
)  # fmt: skip
def test_what_only_looks_like_it_is_not_running(run, ws, tmp_path, how):
    words = f"python ouroboros.py start --working-dir {ws}"
    other = tmp_path / "b" / NAME
    other.mkdir(parents=True)
    (ws / "inner").mkdir()
    sleeper = tmp_path / "repo" / "other.py"
    sleeper.write_text("import time\ntime.sleep(60)\n")
    argv, kw = {
        "a shell that holds the words": (["-c", f"sleep 60; : '{words}'"], {"program": ("/bin/sh",), "script": None}),
        "an argument of another script": (["ouroboros.py", "start", "--working-dir", ws], {"script": str(sleeper)}),
        "python -c": (["-c", "import time; time.sleep(60)", "ouroboros.py", "start", "--working-dir", ws], {"script": None}),
        "another command": (["mission", "status", "--working-dir", ws], {}),
        "same base name": (["start", "--working-dir", other], {}),
        "a directory inside it": (["start", "--working-dir", ws / "inner"], {}),
        "relative from elsewhere": (["start", "--working-dir", NAME], {"cwd": tmp_path / "b"}),
        "no argument from elsewhere": (["start"], {"cwd": other}),
        "the name in another option": (["start", "--working-dir", other, "--max-wall-clock", ws], {}),
    }[how]  # fmt: skip
    run(*argv, **kw)
    assert mission_is_running(str(ws)) is False


def test_the_runners_own_start_line_is_recognised(ws):
    """What agent/tier/runner.py spawns: this interpreter, a script named relative to its directory."""
    argv = [sys.executable, "ouroboros.py", "start", "--working-dir", str(ws), "--max-cycles", "3"]  # fmt: skip
    assert processes.start_arguments(argv) == argv[3:]
    assert processes.start_arguments([sys.executable, "-m", "ouroboros", "start"]) == []


@pytest.mark.parametrize(
    "before",
    [["vim"], ["/usr/bin/tail", "-f"], ["uv", "run"], ["python3", "-c"], ["python3", "-"], ["python3", "-m"], []],
    ids=" ".join,
)  # fmt: skip
def test_only_python_running_the_script_is_the_command(before):
    assert processes.start_arguments([*before, "ouroboros.py", "start"]) is None


@pytest.mark.parametrize("script", ["other.py", "ouroboros.py.bak", "/x/ouroboros.py/y"])  # fmt: skip
def test_another_script_with_a_start_of_its_own_is_not_the_command(script):
    assert processes.start_arguments(["python3", script, "start"]) is None


def test_a_start_whose_directory_the_kernel_does_not_tell_counts(ws, monkeypatch):
    """Another user's: its arguments can be read and its working directory not."""
    table = [(1, ["/usr/bin/python3", "ouroboros.py", "start"], lambda: None)]
    monkeypatch.setattr(processes, "processes", lambda: iter(table))
    assert mission_is_running(str(ws)) is True


def test_with_no_process_records_it_counts_as_running(ws, tmp_path, monkeypatch):
    """Fails closed: no /proc, or one that is not this machine's."""
    with pytest.raises(processes.ProcessesUnreadable):
        list(processes._linux(str(tmp_path / "none")))
    (tmp_path / "proc" / "1").mkdir(parents=True)
    with pytest.raises(processes.ProcessesUnreadable):
        list(processes._linux(str(tmp_path / "proc")))

    def none():
        raise processes.ProcessesUnreadable("no records")

    monkeypatch.setattr(processes, "processes", none)
    assert mission_is_running(str(ws)) is True


def test_a_macos_record_reads_as_its_vector():
    """KERN_PROCARGS2: argc, the executable, padding, the arguments, then the environment, which is no argument."""
    argv = ["/opt/Python", "ouroboros.py", "start", "", "--working-dir", "/w s"]
    body = b"/opt/Python\0\0\0\0" + b"".join(a.encode() + b"\0" for a in argv)
    blob = struct.pack("i", len(argv)) + body + b"HOME=/x\0PWD=/y\0"
    assert processes.procargs2(blob) == argv
    assert processes.start_arguments(argv) == ["", "--working-dir", "/w s"]
    assert processes.procargs2(b"") == []


def test_this_process_is_in_the_records_as_it_is():
    mine = next(p for p in processes.processes() if p[0] == os.getpid())
    assert mine[1][0] and mine[2]() == os.getcwd()
