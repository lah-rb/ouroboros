#!/usr/bin/env python3
"""Run ONE blind judge as a headless Claude Code process that can see nothing but its packet.

    run_judge.py <packet-root> <seat> [--model ID] [--budget USD] [--wall 3h] [--out DIR]
    run_judge.py --probe <packet-root>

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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path[:0] = [str(HERE), str(REPO)]

from agent.actions.cloud_limits import is_provider_limit  # noqa: E402
from judge_sandbox import (  # noqa: E402
    BWRAP,
    SIGN_IN,
    Interpreter,
    Refused,
    claude_binary,
    interpreter_named_in,
    resolve_interpreter,
    sandbox_argv,
)

DEFAULT_MODEL = "claude-opus-5-6"
DEFAULT_OUT = Path("~/tier_flights/keys")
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
        stem = f"{flight}_{seat}"
        return cls(
            out / f"{stem}.VERDICT.md",
            out / f"{stem}.run.json",
            out / f"{stem}.VOID.txt",
            out / f"{stem}.stream.jsonl.gz",
            out / f"{stem}.stream.jsonl",
        )

    def claim(self) -> None:
        """Take this flight and seat, or refuse: a judge's record is never overwritten."""
        for path in (self.verdict, self.run, self.void, self.stream, self.live):
            if path.exists():
                raise Refused(
                    f"this flight and seat already have a record: {path}. Use another seat."
                )
        self.live.parent.mkdir(parents=True, exist_ok=True)
        try:
            # Exclusive, so of two drivers started together on one seat only one runs.
            self.live.open("xb").close()
        except FileExistsError as e:
            raise Refused(f"another driver has just taken this seat: {e}") from e


def claude_argv(claude: Path, packet: Path, model: str, budget: float) -> list[str]:
    """frontier_cc/run_one.sh's flags; the reasons for them are in that directory's README."""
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


def sibling_packets(packet: Path, home: Path) -> list[Path]:
    """Every other directory beside this packet and in ~/tier_flights. Listed by name, never opened."""
    siblings = {
        entry
        for parent in (home / "tier_flights", packet.parent)
        if parent.is_dir()
        for entry in parent.iterdir()
        if entry.is_dir() and not packet.is_relative_to(entry)
    }
    return sorted(siblings)


def forbidden_paths(home: Path) -> list[Path]:
    """What no judge may be able to read, whatever its packet."""
    flights = home / "tier_flights"
    repo = home / "Repos" / "ouroboros"
    return [
        repo / "dev",
        repo / "llmvp",
        repo,
        home / "ouroboros-runs",
        flights / "keys",
        flights,
        home / ".claude" / "projects",
        Path("/tmp/claude-1000"),
        Path("/mnt/rockolmo2"),
        Path("/run/docker.sock"),
    ]


def probe(argv: list[str], packet: Path, interpreter: Interpreter, home: Path) -> int:
    """Report what the sandbox `argv` lets a judge reach. 0 only if every wall holds."""
    forbidden, siblings = forbidden_paths(home), sibling_packets(packet, home)
    ask = {
        "packet": str(packet),
        "interpreter": str(interpreter.path),
        "forbidden": [str(p) for p in (*forbidden, *siblings)],
        "bound": [str(p) for p in (packet, *interpreter.binds)],
        "home": str(home),
    }
    inside = (HERE / "probe_inside.py").read_text(encoding="utf-8")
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


def main(args: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("packet", type=Path, help="the packet's root directory")
    parser.add_argument("seat", type=seat_label, nargs="?", help="a label such as j1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--budget", type=float, default=20.0, metavar="USD")
    parser.add_argument("--wall", type=wall_seconds, default="3h", metavar="DURATION")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, metavar="DIR")
    parser.add_argument("--probe", action="store_true", help="test the walls, no judge")
    ns = parser.parse_args(args)
    if not ns.probe and not ns.seat:
        parser.error("a judge needs a seat, e.g. j1")
    try:
        if not Path(BWRAP).exists():
            raise Refused(f"bubblewrap is not installed at {BWRAP}")
        packet, out = ns.packet.expanduser().resolve(), ns.out.expanduser().resolve()
        prompt = packet / PROMPT_FILE
        if not prompt.is_file():
            raise Refused(f"not a packet, it has no {PROMPT_FILE}: {packet}")
        if out.is_relative_to(packet):
            raise Refused(
                f"--out is inside the packet, where a judge would read it: {out}"
            )
        home = Path.home()
        interpreter = resolve_interpreter(
            interpreter_named_in(prompt.read_text(encoding="utf-8"))
        )
        claude = claude_binary(home)
        argv = sandbox_argv(packet, interpreter, claude, home)
        if ns.probe:
            return probe(argv, packet, interpreter, home)
        return judge(
            [*argv, *claude_argv(claude, packet, ns.model, ns.budget)],
            Outputs.of(out, packet.name, ns.seat),
            ns.wall,
            {"flight": packet.name, "seat": ns.seat, "model_asked": ns.model},
        )
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
