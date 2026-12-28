"""Run ONE blind judge as a headless Claude Code process that can see nothing but its packet.

    python -m agent.tier.flight.judge <packet-root> <seat> --model ID [--budget USD] [--wall 3h] [--out DIR]
    python -m agent.tier.flight.judge --probe <packet-root>

`ouroboros.py tier flight` runs this once per seat; it is a command of its own because each seat is a process.

Exit codes: 0 a verdict was written (or the probe passed), 1 the run is void (or a wall is missing),
2 refused before starting. README.md beside this file says what is shown, hidden and written.
"""

from __future__ import annotations

import argparse
import enum
import gzip
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from agent.actions.cloud_limits import is_provider_limit
from agent.paths import flights_root, repo_root, runs_root
from agent.tier.flight import DEFAULT_BUDGET_USD, DEFAULT_WALL
from agent.tier.flight.sandbox import (
    BWRAP,
    SIGN_IN,
    Interpreter,
    FlightRefused,
    claude_binary,
    interpreter_named_in,
    is_hidden,
    resolve_interpreter,
    sandbox_argv,
)

PROMPT_FILE = "FLIGHT_PROMPT.txt"
PROMPT = (
    "Read the file {packet}/FLIGHT_PROMPT.txt and follow it exactly. It is your whole brief; "
    "nothing outside that file is part of your task."
)
LAST_LINE_OF_CARD = "END CARD"


class Void(enum.Enum):
    """Why a run that started produced no verdict."""

    TIMED_OUT = "the judge did not finish within the wall-clock limit"
    INTERRUPTED = "the driver was interrupted"
    PROVIDER_LIMIT = "the provider answered with a limit notice, not a judgment"
    NO_RESULT = "the stream has no result event"
    RESULT_IS_ERROR = "the result event is an error"
    EXIT_NONZERO = "Claude Code exited with an error"
    NO_CARD = f"the final message has no {LAST_LINE_OF_CARD!r} line"


@dataclass(frozen=True)
class Outputs:
    verdict: Path
    run: Path
    void: Path
    stream: Path
    live: Path  # the stream while the judge runs, compressed into `stream` afterwards

    @classmethod
    def of(cls, out: Path, flight: str, seat: str) -> Outputs:
        """`flight` is a packet directory's name. A panel's later seats have packets named for their seat, and
        those are not named for it twice: packet f_j2, seat j2, record f_j2."""
        stem = f"{flight.removesuffix(f'_{seat}')}_{seat}"
        return cls(
            out / f"{stem}.VERDICT.md",
            out / f"{stem}.run.json",
            out / f"{stem}.VOID.txt",
            out / f"{stem}.stream.jsonl.gz",
            out / f"{stem}.stream.jsonl",
        )

    def existing(self) -> Path | None:
        """A file this seat has already left, if it ever started."""
        files = (self.verdict, self.run, self.void, self.stream, self.live)
        return next((path for path in files if path.exists()), None)

    def claim(self) -> None:
        """Take this flight and seat, or refuse: a judge's record is never overwritten."""
        if path := self.existing():
            raise FlightRefused(
                f"this flight and seat already have a record: {path}. Use another seat."
            )
        self.live.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Exclusive, so of two drivers started together on one seat only one runs.
            self.live.open("xb").close()
        except FileExistsError as e:
            raise FlightRefused(f"another driver has just taken this seat: {e}") from e


def claude_argv(claude: Path, packet: Path, model: str, budget: float) -> list[str]:
    """dev/blind_panel/frontier_cc/run_one.sh's flags; the reasons for them are in that directory's README."""
    return [
        str(claude),
        "-p",
        PROMPT.format(packet=packet),
        *("--model", model),
        *("--setting-sources", ""),
        "--strict-mcp-config",
        *("--permission-mode", "acceptEdits"),
        *("--permission-prompts", "none"),
        *("--allowedTools", "Bash"),
        *("--disallowedTools", "WebFetch,WebSearch,RemoteTrigger,PushNotification"),
        *("--max-budget-usd", f"{budget:g}"),
        *("--output-format", "stream-json"),
        "--verbose",
        "--no-session-persistence",
    ]


def wall_seconds(text: str) -> float:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([smh])", text)
    if not match or not float(match[1]):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a duration like 90s, 10m or 3h"
        )
    return float(match[1]) * {"s": 1, "m": 60, "h": 3600}[match[2]]


def seat_label(text: str) -> str:
    # No underscore: it is what separates the flight's name from the seat in a file name.
    if not re.fullmatch(r"[A-Za-z0-9-]+", text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a short label such as j1")
    return text


def read_stream(path: Path) -> tuple[dict | None, dict | None]:
    """The first init event and the last result event. A killed run leaves its last line cut; it is skipped."""
    init = result = None
    with path.open(encoding="utf-8", errors="replace") as lines:
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "system" and event.get("subtype") == "init":
                init = init or event
            elif event.get("type") == "result":
                result = event
    return init, result


def why_void(
    result: dict | None, exit_code: int | None, stopped: Void | None, stderr: str
) -> tuple[Void, str] | None:
    """The reason this run is no verdict, with what was seen, or None if it is one."""
    if stopped:
        return stopped, stderr
    text = str((result or {}).get("result") or "")
    has_card = any(line.strip() == LAST_LINE_OF_CARD for line in text.splitlines())
    failed = result is None or result.get("is_error") or exit_code != 0
    if not failed and has_card:
        return None
    seen = "\n".join(
        filter(None, [text, *map(str, (result or {}).get("errors") or []), stderr])
    )
    # Asked only where there is no card: a judgment may well say "rate limit" or "overloaded" about a game.
    if not has_card and is_provider_limit(seen):
        return Void.PROVIDER_LIMIT, seen
    if result is None:
        return Void.NO_RESULT, f"exit code {exit_code}\n{seen}"
    if result.get("is_error"):
        return Void.RESULT_IS_ERROR, f"subtype {result.get('subtype')}\n{seen}"
    if exit_code != 0:
        return Void.EXIT_NONZERO, f"exit code {exit_code}\n{seen}"
    return Void.NO_CARD, seen


def _utc(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_record(init: dict | None, result: dict | None) -> dict:
    """What the stream itself says about the run; None where it says nothing."""
    init, result = init or {}, result or {}
    return {
        "model": init.get("model"),
        "cli_version": init.get("claude_code_version"),
        "tools": init.get("tools"),
        "mcp_servers": init.get("mcp_servers"),
        "result_subtype": result.get("subtype"),
        "num_turns": result.get("num_turns"),
        "usage": result.get("usage"),
        "model_usage": result.get("modelUsage"),
        "cost_usd_estimate": result.get("total_cost_usd"),
        "permission_denials": result.get("permission_denials"),
    }


def judge(argv: list[str], outputs: Outputs, wall: float, asked: dict) -> int:
    """Run `argv` (the sandboxed judge) and write its record. 0 for a verdict, 1 for a void run."""
    outputs.claim()
    stopped = None
    start = time.time()
    with outputs.live.open("wb") as stream, tempfile.TemporaryFile() as err:
        process = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=err
        )
        try:
            process.wait(timeout=wall)
        except subprocess.TimeoutExpired:
            stopped = Void.TIMED_OUT
        except KeyboardInterrupt:
            stopped = Void.INTERRUPTED
        if stopped:
            # Everything in the sandbox goes with it (--die-with-parent, its own process namespace).
            process.kill()
            process.wait()
        end = time.time()
        err.seek(0)
        stderr = err.read().decode(errors="replace")

    init, result = read_stream(outputs.live)
    void = why_void(result, process.returncode, stopped, stderr)
    record = {
        **asked,
        **run_record(init, result),
        "started_utc": _utc(start),
        "ended_utc": _utc(end),
        "wall_s": round(end - start, 1),
        "exit_code": process.returncode,
        "void": void[0].name if void else None,
    }
    with outputs.live.open("rb") as raw, gzip.open(outputs.stream, "xb") as packed:
        shutil.copyfileobj(raw, packed)
    outputs.live.unlink()
    with outputs.run.open("x", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=1) + "\n")
    if void:
        reason, seen = void
        with outputs.void.open("x", encoding="utf-8") as f:
            f.write(f"{reason.name}: {reason.value}\n\n{seen}\n")
        print(
            f"VOID {reason.name}: {reason.value}; see {outputs.void}", file=sys.stderr
        )
        return 1
    # newline="": the judge's text as it came, line ends included.
    with outputs.verdict.open("x", encoding="utf-8", newline="") as f:
        f.write(result["result"])
    print(outputs.verdict)
    return 0


def sibling_packets(packet: Path) -> list[Path]:
    """Every other directory beside this packet and in the flights' root. Listed by name, never opened."""
    siblings = {
        entry
        for parent in (flights_root(), packet.parent)
        if parent.is_dir()
        for entry in parent.iterdir()
        if entry.is_dir() and not packet.is_relative_to(entry)
    }
    return sorted(siblings)


def forbidden_paths(interpreter: Path, home: Path) -> list[Path]:
    """What no judge may be able to read, whatever its packet. An environment inside a checkout names a second
    repository when this code runs from another worktree."""
    repos = {Path(repo_root())}
    if len(interpreter.parents) > 2 and is_hidden(interpreter.parents[2]):
        repos.add(interpreter.parents[2])
    return [
        *(repo / part for repo in sorted(repos) for part in ("dev", "llmvp", "")),
        runs_root(),
        flights_root() / "keys",
        flights_root(),
        home / ".claude" / "projects",
        Path("/tmp/claude-1000"),
        Path("/mnt/rockolmo2"),
        Path("/run/docker.sock"),
    ]


def probe(argv: list[str], packet: Path, interpreter: Interpreter, home: Path) -> int:
    """Report what the sandbox `argv` lets a judge reach. 0 only if every wall holds."""
    forbidden, siblings = forbidden_paths(interpreter.path, home), sibling_packets(
        packet
    )
    ask = {
        "packet": str(packet),
        "interpreter": str(interpreter.path),
        "forbidden": [str(p) for p in (*forbidden, *siblings)],
        "bound": [str(p) for p in (packet, *interpreter.binds)],
        "home": str(home),
    }
    inside = Path(__file__).with_name("probe_inside.py").read_text(encoding="utf-8")
    run = subprocess.run(
        [*argv, "/usr/bin/python3", "-I", "-c", inside, json.dumps(ask)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    if run.returncode != 0:
        print(f"FAIL  the probe did not run in the sandbox:\n{run.stderr}")
        return 1
    seen = json.loads(run.stdout)
    checks = [
        (seen["packet_writable"], f"the packet root is writable: {packet}"),
        (seen["interpreter_runs"], f"the interpreter runs: {seen['interpreter']}"),
    ]
    for path in forbidden:
        found = seen["reached"][str(path)]
        # A path this machine does not have proves nothing by being unreadable: say so.
        note = "" if path.exists() else " (does not exist outside either)"
        what = (
            f"READABLE, {len(found)} entries: {found[:3]}" if found else "not readable"
        )
        checks.append((not found, f"{what}: {path}{note}"))
    open_siblings = [str(p) for p in siblings if seen["reached"][str(p)]]
    what = f"READABLE: {open_siblings}" if open_siblings else "none readable"
    checks.append((not open_siblings, f"{what}: {len(siblings)} sibling packets"))
    kept = seen["claude_state"]
    checks.append(
        (kept == [SIGN_IN], f"readable in {home}/.claude, only the sign-in: {kept}")
    )
    for ok, line in checks:
        print(f"{'ok  ' if ok else 'FAIL'}  {line}".replace(str(home), "~"))
    return 0 if all(ok for ok, _ in checks) else 1


def sandbox_for(packet: Path) -> tuple[list[str], Interpreter, Path]:
    """The sandbox's command line for this packet, its interpreter, and the CLI."""
    if not Path(BWRAP).exists():
        raise FlightRefused(f"bubblewrap is not installed at {BWRAP}")
    prompt = packet / PROMPT_FILE
    if not prompt.is_file():
        raise FlightRefused(f"not a packet, it has no {PROMPT_FILE}: {packet}")
    interpreter = resolve_interpreter(
        interpreter_named_in(prompt.read_text(encoding="utf-8"))
    )
    claude = claude_binary(Path.home())
    return sandbox_argv(packet, interpreter, claude, Path.home()), interpreter, claude


def probe_packet(packet: Path) -> int:
    packet = packet.expanduser().resolve()
    argv, interpreter, _ = sandbox_for(packet)
    return probe(argv, packet, interpreter, Path.home())


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("packet", type=Path, help="the packet's root directory")
    parser.add_argument("seat", type=seat_label, nargs="?", help="a label such as j1")
    parser.add_argument("--model", metavar="ID", help="the judging model (required)")
    parser.add_argument(
        "--budget", type=float, default=DEFAULT_BUDGET_USD, metavar="USD"
    )
    parser.add_argument(
        "--wall", type=wall_seconds, default=DEFAULT_WALL, metavar="DURATION"
    )
    parser.add_argument(
        "--out", type=Path, metavar="DIR", help="default: the flights' keys/"
    )
    parser.add_argument("--probe", action="store_true", help="test the walls, no judge")
    ns = parser.parse_args(args)
    if not ns.probe and not (ns.seat and ns.model):
        parser.error("a judge needs a seat, e.g. j1, and --model")
    try:
        if ns.probe:
            return probe_packet(ns.packet)
        out = (ns.out or flights_root() / "keys").expanduser().resolve()
        packet = ns.packet.expanduser().resolve()
        if out.is_relative_to(packet):
            raise FlightRefused(
                f"--out is inside the packet, where a judge would read it: {out}"
            )
        argv, _, claude = sandbox_for(packet)
        return judge(
            [*argv, *claude_argv(claude, packet, ns.model, ns.budget)],
            Outputs.of(out, packet.name, ns.seat),
            ns.wall,
            {
                "flight": packet.name.removesuffix(f"_{ns.seat}"),
                "seat": ns.seat,
                "model_asked": ns.model,
            },
        )
    except FlightRefused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
