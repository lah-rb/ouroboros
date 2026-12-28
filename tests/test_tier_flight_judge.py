"""agent/tier/flight/judge.py and sandbox.py: a judge's walls are facts, and a run that is no judgment says so.

The pure tests hold the argument lists, the reading of a prompt and a stream, each reason a run is void, and the
rule that a record is never overwritten. The last tests run real sandboxes: the driver against a stand-in for
Claude Code, and `--probe` on a throwaway packet.
"""

from __future__ import annotations

import gzip
import json
import socket
import sys
from pathlib import Path

import pytest

from agent.tier.flight import judge as run_judge
from agent.tier.flight import probe_inside
from agent.tier.flight import sandbox as judge_sandbox
from agent.tier.flight.judge import Outputs, Void
from agent.tier.flight.sandbox import Interpreter, FlightRefused

ROOT = Path(__file__).resolve().parents[1]

CARD = "A wins.\n\nCARD\nOVERALL | A | near | decided by: A1\nEND CARD"
INIT = {
    "type": "system",
    "subtype": "init",
    "model": "claude-test-1",
    "claude_code_version": "9.9.9",
}


def result_event(text: str = CARD, **changes) -> dict:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": text,
        "num_turns": 3,
        "total_cost_usd": 0.5,
        "usage": {"output_tokens": 7},
        "permission_denials": [],
        **changes,
    }


@pytest.fixture
def home(tmp_path) -> Path:
    """A home with a signed-in Claude Code and things a judge must not see."""
    state = tmp_path / "home" / ".claude"
    (state / "projects").mkdir(parents=True)
    (state / "added-by-a-later-version").mkdir()
    (state / ".credentials.json").write_text("{}")
    (state / "settings.json").write_text("{}")
    return tmp_path / "home"


def pairs(argv: list[str], flag: str) -> list[tuple[str, str]]:
    return [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == flag]


def tmpfs(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]


# --- the sandbox's arguments -------------------------------------------------------------------------------------


def test_the_packet_is_the_only_writable_bind(home, tmp_path):
    packet = tmp_path / "packet"
    python = Interpreter(Path("/home/x/venv/bin/python"), (Path("/home/x/venv"),))
    argv = judge_sandbox.sandbox_argv(packet, python, Path("/home/x/claude"), home)
    assert pairs(argv, "--bind") == [(str(packet), str(packet))]
    read_only = pairs(argv, "--ro-bind")
    assert read_only[0] == ("/", "/")
    assert ("/home/x/venv", "/home/x/venv") in read_only
    assert ("/home/x/claude", "/home/x/claude") in read_only
    assert argv[argv.index("--chdir") + 1] == str(packet)


def test_the_users_directories_are_hidden_before_anything_is_bound_back(home, tmp_path):
    argv = judge_sandbox.sandbox_argv(
        tmp_path / "packet", Interpreter(Path("/usr/bin/python3"), ()), Path("/c"), home
    )
    first_bind_back = argv.index("--ro-bind-try")
    for top in ("/tmp", "/home", "/mnt", "/media", "/run", "/var"):
        assert argv.index(top) < first_bind_back, top
        assert argv[argv.index(top) - 1] == "--tmpfs"
    for flag in ("--unshare-pid", "--die-with-parent", "--new-session", "--clearenv"):
        assert flag in argv


def test_only_the_sign_in_of_claude_codes_state_is_left(home, tmp_path):
    argv = judge_sandbox.sandbox_argv(
        tmp_path / "packet", Interpreter(Path("/usr/bin/python3"), ()), Path("/c"), home
    )
    state = home / ".claude"
    assert (str(state), str(state)) in pairs(argv, "--ro-bind")
    assert str(state / "projects") in tmpfs(argv)
    assert str(state / "added-by-a-later-version") in tmpfs(argv)
    assert ("/dev/null", str(state / "settings.json")) in pairs(argv, "--ro-bind")
    assert str(state / ".credentials.json") not in argv


def test_a_machine_that_is_not_signed_in_is_refused(home, tmp_path):
    (home / ".claude" / ".credentials.json").unlink()
    with pytest.raises(FlightRefused, match="not signed in"):
        judge_sandbox.sandbox_argv(
            tmp_path, Interpreter(Path("/usr/bin/python3"), ()), Path("/c"), home
        )


# --- Claude Code's arguments ---------------------------------------------------------------------------------------


def test_claude_is_asked_for_the_packets_brief_and_nothing_else():
    argv = run_judge.claude_argv(Path("/c/claude"), Path("/p/f1"), "some-model", 2.0)
    assert argv[:3] == [
        "/c/claude",
        "-p",
        "Read the file /p/f1/FLIGHT_PROMPT.txt and follow it exactly. It is your whole brief; "
        "nothing outside that file is part of your task.",
    ]
    value = {flag: argv[i + 1] for i, flag in enumerate(argv[:-1])}
    assert value["--model"] == "some-model"
    assert value["--setting-sources"] == ""
    assert value["--permission-prompts"] == "none"
    assert value["--allowedTools"] == "Bash"
    assert value["--max-budget-usd"] == "2"
    assert value["--output-format"] == "stream-json"
    assert set(value["--disallowedTools"].split(",")) == {
        "WebFetch",
        "WebSearch",
        "RemoteTrigger",
        "PushNotification",
    }
    assert {"--strict-mcp-config", "--verbose", "--no-session-persistence"} < set(argv)


@pytest.mark.parametrize("text, seconds", [("90s", 90), ("10m", 600), ("1.5h", 5400)])
def test_a_wall_is_a_duration(text, seconds):
    assert run_judge.wall_seconds(text) == seconds


@pytest.mark.parametrize("text", ["10", "0m", "ten minutes", "-1h"])
def test_a_wall_that_is_no_duration_is_refused(text):
    with pytest.raises(run_judge.argparse.ArgumentTypeError):
        run_judge.wall_seconds(text)


@pytest.mark.parametrize("text", ["../x", "a_b", "a b", ""])
def test_a_seat_cannot_leave_or_blur_its_file_name(text):
    with pytest.raises(run_judge.argparse.ArgumentTypeError):
        run_judge.seat_label(text)


# --- the interpreter a prompt names ----------------------------------------------------------------------------------


def test_the_canonical_prompts_own_line_is_the_one_read():
    canonical = (ROOT / "dev/blind_panel/FLIGHT_PROMPT.md").read_text()
    filled = canonical.replace("{INTERPRETER}", "/venv/bin/python")
    assert judge_sandbox.interpreter_named_in(filled) == Path("/venv/bin/python")


@pytest.mark.parametrize(
    "prompt",
    [
        "Play both games.",
        "Interpreter: use {INTERPRETER} to RUN the games.",
        "Interpreter: use /a to RUN the games. Interpreter: use /b to RUN the games.",
    ],
)
def test_a_prompt_without_one_usable_interpreter_is_refused(prompt):
    with pytest.raises(FlightRefused):
        judge_sandbox.interpreter_named_in(prompt)


def test_an_interpreter_that_does_not_run_is_refused(tmp_path):
    with pytest.raises(FlightRefused, match="does not run"):
        judge_sandbox.resolve_interpreter(tmp_path / "no-python")


def test_only_hidden_paths_are_bound_for_an_interpreter():
    found = judge_sandbox.resolve_interpreter(Path(sys.executable))
    assert all(judge_sandbox.is_hidden(p) for p in found.binds)
    if judge_sandbox.is_hidden(Path(sys.prefix)):
        assert Path(sys.prefix) in found.binds
    # The environment, never the repository around it.
    assert not any(Path(sys.prefix).parent.is_relative_to(p) for p in found.binds)


# --- reading a stream --------------------------------------------------------------------------------------------------


def test_the_first_init_and_the_last_result_are_read_past_a_cut_line(tmp_path):
    stream = tmp_path / "s.jsonl"
    events = [
        INIT,
        result_event("one"),
        {**INIT, "model": "later"},
        result_event("two"),
    ]
    stream.write_text("\n".join(map(json.dumps, events)) + '\n[1]\n{"type": "resu')
    init, result = run_judge.read_stream(stream)
    assert init["model"] == "claude-test-1"
    assert result["result"] == "two"
    record = run_judge.run_record(init, result)
    assert record["model"] == "claude-test-1"
    assert record["cli_version"] == "9.9.9"
    assert record["num_turns"] == 3
    assert record["usage"] == {"output_tokens": 7}
    assert record["cost_usd_estimate"] == 0.5
    assert record["result_subtype"] == "success"
    assert record["permission_denials"] == []


# --- why a run is void ---------------------------------------------------------------------------------------------------

LIMIT = "You've hit your usage limit. It resets at 7pm."


@pytest.mark.parametrize(
    "result, code, stopped, stderr, reason",
    [
        (result_event(), -9, Void.TIMED_OUT, "", Void.TIMED_OUT),
        (result_event(), -9, Void.INTERRUPTED, "", Void.INTERRUPTED),
        (None, 0, None, "", Void.NO_RESULT),
        (None, 1, None, "no such model", Void.NO_RESULT),
        (result_event(is_error=True), 0, None, "", Void.RESULT_IS_ERROR),
        (result_event(), 1, None, "", Void.EXIT_NONZERO),
        (result_event("A wins."), 0, None, "", Void.NO_CARD),
        (result_event("I end with END CARD here"), 0, None, "", Void.NO_CARD),
        (result_event(LIMIT), 0, None, "", Void.PROVIDER_LIMIT),
        (result_event(LIMIT, is_error=True), 1, None, "", Void.PROVIDER_LIMIT),
        (None, 1, None, LIMIT, Void.PROVIDER_LIMIT),
    ],
)
def test_each_reason_a_run_is_void(result, code, stopped, stderr, reason):
    assert run_judge.why_void(result, code, stopped, stderr)[0] is reason


def test_a_judgment_that_speaks_of_limits_is_still_a_judgment():
    text = "The hero is overloaded; the parser has a rate limit.\n" + CARD
    assert run_judge.why_void(result_event(text), 0, None, "") is None


# --- a whole run, with a stand-in for the sandboxed judge -------------------------------------------------------------------


def stand_in(*events: dict, then: str = "") -> list[str]:
    lines = "\n".join(map(json.dumps, events))
    return [
        sys.executable,
        "-I",
        "-c",
        f"import sys, time\nprint({lines!r}, flush=True)\n{then}",
    ]


def names(out: Path) -> set[str]:
    return {p.name for p in out.iterdir()}


def test_a_verdict_is_the_result_text_verbatim(tmp_path):
    text = "Prose with a tail \r\n\n" + CARD
    outputs = Outputs.of(tmp_path / "keys", "20270101_flight1", "j1")
    asked = {"model_asked": "claude-opus"}
    assert run_judge.judge(stand_in(INIT, result_event(text)), outputs, 30, asked) == 0
    assert names(tmp_path / "keys") == {
        "20270101_flight1_j1.VERDICT.md",
        "20270101_flight1_j1.run.json",
        "20270101_flight1_j1.stream.jsonl.gz",
    }
    assert outputs.verdict.read_bytes() == text.encode()
    record = json.loads(outputs.run.read_text())
    assert record["model"] == "claude-test-1"
    assert record["model_asked"] == "claude-opus"
    assert record["exit_code"] == 0 and record["void"] is None
    assert record["started_utc"].endswith("Z") and record["ended_utc"].endswith("Z")
    with gzip.open(outputs.stream, "rt") as f:
        assert json.loads(f.readline()) == INIT


@pytest.mark.parametrize(
    "argv, wall, reason",
    [
        (stand_in(INIT, result_event(), then="time.sleep(60)"), 0.5, "TIMED_OUT"),
        (stand_in(INIT, result_event(), then="sys.exit(3)"), 30, "EXIT_NONZERO"),
        (stand_in(INIT, result_event("no card")), 30, "NO_CARD"),
    ],
)
def test_a_void_run_leaves_its_reason_and_its_stream_and_no_verdict(
    tmp_path, argv, wall, reason
):
    outputs = Outputs.of(tmp_path, "f", "j1")
    assert run_judge.judge(argv, outputs, wall, {}) == 1
    assert names(tmp_path) == {"f_j1.VOID.txt", "f_j1.run.json", "f_j1.stream.jsonl.gz"}
    assert outputs.void.read_text().startswith(f"{reason}: ")
    assert json.loads(outputs.run.read_text())["void"] == reason


def test_a_packet_named_for_its_seat_is_not_named_for_it_twice(tmp_path):
    assert Outputs.of(tmp_path, "f_j2", "j2").verdict.name == "f_j2.VERDICT.md"
    assert Outputs.of(tmp_path, "f_j2", "j3").verdict.name == "f_j2_j3.VERDICT.md"


def test_a_judge_needs_its_model_named(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_judge.main([str(tmp_path), "j1"])
    assert "--model" in capsys.readouterr().err


@pytest.mark.parametrize("kind", ["verdict", "run", "void", "stream", "live"])
def test_a_record_is_never_overwritten(tmp_path, kind):
    outputs = Outputs.of(tmp_path, "f", "j1")
    getattr(outputs, kind).write_text("the first judge's")
    started = tmp_path / "started"
    argv = [sys.executable, "-c", f"open({str(started)!r}, 'w')"]
    with pytest.raises(FlightRefused, match="already have a record"):
        run_judge.judge(argv, outputs, 30, {})
    assert getattr(outputs, kind).read_text() == "the first judge's"
    assert not started.exists()


# --- the command line and the real sandbox -----------------------------------------------------------------------------------

needs_bwrap = pytest.mark.skipif(
    not Path(judge_sandbox.BWRAP).exists(),
    reason=f"bubblewrap is not installed at {judge_sandbox.BWRAP}",
)


@pytest.fixture
def packet(tmp_path) -> Path:
    root = tmp_path / "flights" / "f1"
    root.mkdir(parents=True)
    (root / "FLIGHT_PROMPT.txt").write_text(
        f"- Interpreter: use {sys.executable} to RUN the games.\n"
    )
    return root


@needs_bwrap
def test_records_inside_the_packet_are_refused(packet, capsys):
    assert (
        run_judge.main(
            [str(packet), "j1", "--model", "m", "--out", str(packet / "keys")]
        )
        == 2
    )
    assert "inside the packet" in capsys.readouterr().err


@needs_bwrap
def test_a_directory_without_a_brief_is_refused(tmp_path, capsys):
    assert run_judge.main([str(tmp_path), "j1", "--model", "m"]) == 2
    assert "not a packet" in capsys.readouterr().err


def test_the_probe_sees_files_entries_and_sockets_and_not_the_way_to_a_bind(tmp_path):
    shown = tmp_path / "a" / "shown"
    shown.mkdir(parents=True)
    assert probe_inside.exposed(str(tmp_path / "a"), [str(shown)]) == []
    beside = tmp_path / "a" / "beside"
    beside.write_text("x")
    assert probe_inside.exposed(str(tmp_path / "a"), [str(shown)]) == [str(beside)]
    assert probe_inside.exposed(str(beside), []) == [str(beside)]
    assert probe_inside.exposed(str(tmp_path / "absent"), []) == []
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(tmp_path / "s"))
        server.listen()
        assert probe_inside.exposed(str(tmp_path / "s"), []) == [str(tmp_path / "s")]


def _claude_is_ready() -> bool:
    home = Path.home()
    signed_in = (home / ".claude" / judge_sandbox.SIGN_IN).exists()
    return signed_in and (home / ".local" / "bin" / "claude").exists()


@needs_bwrap
@pytest.mark.skipif(
    not _claude_is_ready(), reason="Claude Code is not installed and signed in here"
)
def test_the_probe_passes_on_a_packet_and_fails_when_a_wall_is_missing(
    packet, capsys, monkeypatch
):
    sibling = packet.parent / "f2"
    sibling.mkdir()
    (sibling / "key.txt").write_text("A is the candidate")
    assert run_judge.main(["--probe", str(packet)]) == 0, capsys.readouterr().out
    assert "FAIL" not in capsys.readouterr().out

    real = run_judge.sandbox_argv

    def with_a_hole(*args):
        return [*real(*args), "--ro-bind", str(sibling), str(sibling)]

    monkeypatch.setattr(run_judge, "sandbox_argv", with_a_hole)
    assert run_judge.main(["--probe", str(packet)]) == 1
    assert str(sibling) in capsys.readouterr().out
