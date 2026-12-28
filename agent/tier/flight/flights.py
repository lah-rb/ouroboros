"""Prepare a blind flight, fly it, seat its panel, and read its cards.

Two phases, because the rubric's pre-registration is absolute (TIER_RUBRIC_v2.md section 9): `prepare` builds the
packets and reports how each artifact starts, the dispatcher writes what they expect, and only then does `fly` start
a judge. Everything that names an artifact is in the flights' keys/, outside every packet.

    <flights>/<flight>/                 seat 1's packet (A/, B/, FLIGHT_PROMPT.txt)
    <flights>/<flight>_j2/              a later seat's packet, its own, sides flipped
    <flights>/keys/<flight>.flight.json what was prepared; the code reads this
    <flights>/keys/<packet>.KEY.txt     which side is which, for a person
    <flights>/keys/<flight>.RECORD.md   the expectation, the packet builds and the launch check
    <flights>/keys/<flight>_<seat>.*    a judge's verdict, run, stream or void (judge.py), and card.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from agent.fsio import atomic_write_json
from agent.paths import blind_panel_lib, flights_root, repo_root
from agent.tier.flight import card as cards
from agent.tier.flight.judge import PROMPT_FILE, Outputs, probe_packet, wall_seconds
from agent.tier.flight.sandbox import (
    Interpreter,
    FlightRefused,
    launch_argv,
    resolve_interpreter,
)
from agent.tier.flight.sides import Side, find_sides

PANEL_DIR = Path(repo_root()) / "dev" / "blind_panel"
BUILDER = PANEL_DIR / "make_judge_packet.py"
BRIEF = PANEL_DIR / "FLIGHT_PROMPT.md"

EXPECTATION = "## Expectation (written before any judge starts)"
PANEL_EXPECTATION = "## Expectation for the panel (written before it flies)"
_WRITE_HERE = (
    "<!-- Write what you expect below this comment. No judge starts while this section is empty, "
    "and it is not revised after the flight. -->"
)
LAUNCH_TIMEOUT_S = 20
LAUNCH_LINES = 12
LAUNCH_WIDTH = 200
LAUNCH_KEEP = 65536


def _keys() -> Path:
    return flights_root() / "keys"


def record_path(flight: str) -> Path:
    return _keys() / f"{flight}.RECORD.md"


def _state_path(flight: str) -> Path:
    return _keys() / f"{flight}.flight.json"


def load(flight: str) -> dict:
    try:
        return json.loads(_state_path(flight).read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise FlightRefused(
            f"no prepared flight {flight!r}: {_state_path(flight)}"
        ) from e


def outputs_of(flight: str, seat: dict) -> Outputs:
    return Outputs.of(_keys(), seat["packet"], seat["seat"])


def card_path(flight: str, seat: dict) -> Path:
    return _keys() / f"{flight}_{seat['seat']}.card.json"


def other(side: str) -> str:
    return "B" if side == "A" else "A"


# ── preparing ─────────────────────────────────────────────────────────


def next_flight(root: Path, today: str) -> str:
    """The next flight's name. Numbers run on across days, and a panel's packets carry their flight's."""
    numbers = [
        int(m[1])
        for p in (root.iterdir() if root.is_dir() else ())
        if p.is_dir() and (m := re.match(r"\d{8}_flight(\d+)(?:_|$)", p.name))
    ]
    return f"{today}_flight{max(numbers, default=0) + 1}"


def fill_brief(packet: Path, interpreter: Path) -> str:
    """The judge's block of FLIGHT_PROMPT.md, everything after its rule line, for this packet."""
    _, rule, block = BRIEF.read_text(encoding="utf-8").partition("\n---\n")
    filled = block.replace("{PACKET_ROOT}", str(packet)).replace(
        "{INTERPRETER}", str(interpreter)
    )
    left = re.findall(r"\{[A-Z_]+\}", filled)
    if not rule or left:
        raise FlightRefused(
            f"{BRIEF} cannot be filled: rule line {bool(rule)}, left {left}"
        )
    return filled.lstrip("\n")


def _build_side(packet: Path, letter: str, side: Side) -> str:
    """Build one side and check it against its source. Returns the builder's report."""
    out = packet / letter
    # A process per side: the leak scan adds the model's name to its own lists, and one side's must not
    # block the other.
    run = subprocess.run(
        [sys.executable, str(BUILDER), side.source, "--out", str(out)]
        + ["--arm-identifier", side.config],
        capture_output=True,
        text=True,
    )
    report = (run.stdout + run.stderr).strip()
    if run.returncode != 0:
        raise FlightRefused(f"the packet of {side.name} cannot be judged:\n{report}")
    builder = blind_panel_lib(BUILDER.stem)
    differences = builder.unexplained_differences(
        builder.artifact_in(Path(side.source).resolve()), out / "artifact"
    )
    if differences:
        raise FlightRefused(
            f"the packet of {side.name} is not its source:\n" + "\n".join(differences)
        )
    return report


def entry_points(artifact: Path) -> list[list[str]]:
    """The ways this artifact looks startable, likeliest first, as interpreter arguments."""
    top = [n for n in ("main.py", "play.py") if (artifact / n).is_file()]
    packages = [p.parent.name for p in sorted(artifact.glob("*/__main__.py"))]
    nested = [str(p.relative_to(artifact)) for p in sorted(artifact.glob("*/main.py"))]
    lone = [p.name for p in sorted(artifact.glob("*.py"))]
    if top or packages or nested or len(lone) != 1:
        lone = []
    return (
        [[n] for n in top]
        + [["-m", p] for p in packages]
        + [[n] for n in nested + lone]
    )


#: Runs in the sandbox's empty working directory: $1 the packet's artifact, $2 the mark, then the program. The mark
#: says the copy was made, so that a sandbox that failed is never reported as the artifact's own exit.
_LAUNCH = 'cp -a "$1"/. . || exit 1; echo "$2"; shift 2; exec "$@" 2>&1'


def _bounded_output(pipe) -> tuple[bytes, bytes, int]:
    """The first and last bytes of a stream and its newlines, reading it all: a program that prints for ever must
    fill neither the pipe nor the memory."""
    head, tail, newlines = b"", b"", 0
    while chunk := pipe.read1(65536):
        newlines += chunk.count(b"\n")
        room = LAUNCH_KEEP - len(head)
        head += chunk[:room]
        tail = (tail + chunk[room:])[-LAUNCH_KEEP:] if len(chunk) > room else tail
    return head, tail, newlines


def launch_check(artifact: Path, interpreter: Interpreter) -> str:
    """How the artifact starts, on a copy inside a sandbox, with nothing on its input. A report and not a gate: a
    traceback at end of input is a defect some artifacts ship."""
    ways = entry_points(artifact)
    if not ways:
        return "NO ENTRY POINT FOUND (looked for main.py, play.py, a package with __main__.py, one lone .py)"
    mark = f"launched {secrets.token_hex(8)}"
    with (
        tempfile.TemporaryFile() as errors,
        subprocess.Popen(
            [*launch_argv(artifact, interpreter, Path.home())]
            + ["/bin/sh", "-c", _LAUNCH, "sh", str(artifact), mark]
            + [str(interpreter.path), *ways[0]],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=errors,
        ) as process,
        ThreadPoolExecutor(1) as reader,
    ):
        output = reader.submit(_bounded_output, process.stdout)
        try:
            process.wait(timeout=LAUNCH_TIMEOUT_S)
            status = f"exit status {process.returncode}"
        except subprocess.TimeoutExpired:
            status = f"TIMED OUT, still running after {LAUNCH_TIMEOUT_S} s"
        finally:
            # Everything in the sandbox goes with bwrap, so the pipe closes and the reader ends.
            process.kill()
        head, tail, newlines = output.result()
        errors.seek(0)
        failure = errors.read().decode(errors="replace").strip()
    first, _, rest = head.decode(errors="replace").partition("\n")
    if first != mark:
        raise FlightRefused(
            f"an artifact could not be started in the sandbox: {failure}"
        )
    lines = rest.splitlines()
    shown = lines[:LAUNCH_LINES]
    if len(lines) > LAUNCH_LINES:
        # A traceback names its error last.
        last = (tail.decode(errors="replace").splitlines() or lines)[-1]
        shown += [f"... ({newlines} lines)", last]
    # One endless line is kept short too.
    shown = [line[:LAUNCH_WIDTH] for line in shown]
    more = f"; also {', '.join(' '.join(w) for w in ways[1:])}" if ways[1:] else ""
    return "\n".join([f"{' '.join(ways[0])}: {status}{more}", *shown])


def _contents(packet: Path) -> dict[str, str]:
    """Every entry of the packet's two sides, with what it holds."""
    held = {}
    for side in "AB":
        for path in (packet / side).rglob("*"):
            if path.is_symlink():
                what = f"link to {path.readlink()}"
            elif path.is_file():
                what = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                what = "directory"
            held[str(path.relative_to(packet))] = what
    return held


def _launch_both(packet: Path, sides: dict[str, str], interpreter: Path) -> dict:
    """The launch report of each role, from a packet that is the same afterwards."""
    before, resolved = _contents(packet), resolve_interpreter(interpreter)
    reports = {
        role: launch_check(packet / letter / "artifact", resolved)
        for role, letter in sides.items()
    }
    after = _contents(packet)
    changed = sorted(
        name
        for name in before.keys() | after.keys()
        if before.get(name) != after.get(name)
    )
    if changed:
        raise FlightRefused(
            f"the packet changed while its artifacts were launched: {', '.join(changed)}"
        )
    return reports


def _indented(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())


def _build_packet(state: dict, seat: dict) -> dict[str, str]:
    """One seat's packet, checked and probed, with its key. Returns the builder's reports by role."""
    root = flights_root()
    packet = root / seat["packet"]
    key = _keys() / f"{seat['packet']}.KEY.txt"
    if key.exists():
        raise FlightRefused(f"a key for {seat['packet']} already exists: {key}")
    try:
        packet.mkdir(parents=True)
    except FileExistsError as e:
        raise FlightRefused(f"the packet already exists: {packet}") from e
    try:
        reports, lines = {}, []
        for role in ("challenger", "standard"):
            side = Side(**state[role])
            letter = seat["challenger_side"]
            letter = letter if role == "challenger" else other(letter)
            reports[role] = _build_side(packet, letter, side)
            lines.append(
                f"{letter} = the {role}: {side.name}, made by {side.config}, from {side.source}"
            )
        (packet / PROMPT_FILE).write_text(
            fill_brief(packet, Path(state["interpreter"])), encoding="utf-8"
        )
        print(f"\nprobe of {packet.name}'s sandbox")
        if probe_packet(packet) != 0:
            raise FlightRefused("a wall of the judge's sandbox is missing (FAIL above)")
    except BaseException:
        shutil.rmtree(packet)
        raise
    _keys().mkdir(parents=True, exist_ok=True)
    key.write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")
    return reports


def prepare(
    challenger: str,
    standard: str,
    judge_model: str,
    *,
    config: str | None = None,
    side: str | None = None,
    seats: int = 1,
    budget: float,
    wall: str,
    draw=random.SystemRandom().choice,
) -> str:
    """Everything up to the expectation. Returns the flight's name."""
    try:
        wall_seconds(wall)
    except argparse.ArgumentTypeError as e:
        raise FlightRefused(f"--wall: {e}") from e
    root = flights_root()
    against = find_sides(challenger, standard, config)
    flight = next_flight(root, datetime.now().strftime("%Y%m%d"))
    first = side or draw("AB")
    state = {
        "flight": flight,
        "prepared_utc": _now(),
        "challenger": asdict(against[0]),
        "standard": asdict(against[1]),
        "judge_model": judge_model,
        "budget_usd": budget,
        "wall": wall,
        # The environment this command runs in: the one the judges' games must run under.
        "interpreter": sys.executable,
        "side": "drawn" if side is None else "given",
        "seats": [_seat(flight, n, first) for n in range(1, seats + 1)],
    }
    for path in (record_path(flight), _state_path(flight)):
        if path.exists():
            raise FlightRefused(f"{path} already exists, though no packet does")
    built: list[dict] = []
    try:
        for seat in state["seats"]:
            reports = _build_packet(state, seat)
            built.append(seat)
        packet = root / flight
        launches = _launch_both(
            packet,
            {"challenger": first, "standard": other(first)},
            Path(state["interpreter"]),
        )
        record_path(flight).write_text(
            _new_record(state, reports, launches), encoding="utf-8"
        )
        _save(state)
    except BaseException:
        _discard(built)
        raise
    print(f"\n{flight}: {state['challenger']['name']} against {standard}")
    for role, report in launches.items():
        print(f"\nlaunch of the {role} ({state[role]['name']}), at end of input")
        print(_indented(report))
    print(
        f"\nNo judge has started. Write what you expect in\n  {record_path(flight)}\n"
        f"then: ouroboros.py tier flight fly {flight}"
    )
    return flight


def _discard(seats: list[dict]) -> None:
    """Remove what this preparation built; nothing has been judged on it."""
    for seat in seats:
        shutil.rmtree(flights_root() / seat["packet"])
        (_keys() / f"{seat['packet']}.KEY.txt").unlink()


def _seat(flight: str, n: int, first: str) -> dict:
    return {
        "seat": f"j{n}",
        "packet": flight if n == 1 else f"{flight}_j{n}",
        "challenger_side": first if n == 1 else other(first),
    }


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _save(state: dict) -> None:
    atomic_write_json(str(_state_path(state["flight"])), state)


def _new_record(state: dict, reports: dict, launches: dict) -> str:
    challenger, standard = state["challenger"], state["standard"]
    parts = [
        f"# {state['flight']}: {challenger['name']} against {standard['name']}",
        f"- challenger: {challenger['name']}, made by {challenger['config']}, from {challenger['source']}\n"
        f"- standard: {standard['name']}, made by {standard['config']}, from {standard['source']}\n"
        f"- judging model asked for: {state['judge_model']}; seats: {len(state['seats'])}; "
        f"side {state['side']}\n- prepared: {state['prepared_utc']}",
        EXPECTATION,
        _WRITE_HERE,
        "## Launch check",
        *(f"The {r}:\n\n{_indented(text)}" for r, text in launches.items()),
        "## Packet builds",
        *(f"The {r}:\n\n{_indented(text)}" for r, text in reports.items()),
    ]
    return "\n\n".join(parts) + "\n"


# ── flying ────────────────────────────────────────────────────────────


def expectation(flight: str, heading: str) -> str:
    """What the dispatcher wrote under `heading`, comments aside. Refuses when it is nothing."""
    path = record_path(flight)
    if not path.is_file():
        raise FlightRefused(f"no judge may start: the flight has no record at {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    if heading not in lines:
        raise FlightRefused(f"no judge may start: {path} has no section {heading!r}")
    section = []
    for line in lines[lines.index(heading) + 1 :]:
        if line.startswith("## "):
            break
        section.append(line)
    text = re.sub(r"<!--.*?-->", "", "\n".join(section), flags=re.S).strip()
    if not text:
        raise FlightRefused(
            f"no judge may start: the expectation is not written. Fill {heading!r} in {path}"
        )
    return text


def _pending(state: dict) -> list[dict]:
    return [s for s in state["seats"] if not outputs_of(state["flight"], s).existing()]


def seat_command(state: dict, seat: dict) -> list[str]:
    return [sys.executable, "-m", "agent.tier.flight.judge"] + [
        str(flights_root() / seat["packet"]),
        seat["seat"],
        *("--model", state["judge_model"]),
        *("--budget", str(state["budget_usd"])),
        *("--wall", state["wall"]),
        *("--out", str(_keys())),
    ]


def fly(flight: str) -> int:
    """Run every prepared seat that has not flown, together, then read the flight."""
    state = load(flight)
    pending = _pending(state)
    if not pending:
        raise FlightRefused(
            f"every seat of {flight} has flown: ouroboros.py tier flight show {flight}"
        )
    written = {EXPECTATION: expectation(flight, EXPECTATION)}
    if "panel" in state:
        written[PANEL_EXPECTATION] = expectation(flight, PANEL_EXPECTATION)
    for seat in pending:
        used = flights_root() / seat["packet"] / "scratch"
        if used.exists():
            raise FlightRefused(f"the packet has been played in already: {used}")
    # What was expected, as it stood when the judges started: a later edit of the record shows.
    state.setdefault("expected", []).append(
        {"utc": _now(), "seats": [s["seat"] for s in pending], "text": written}
    )
    _save(state)
    names = ", ".join(s["seat"] for s in pending)
    print(f"flying {flight}: {names}, {state['judge_model']}", flush=True)
    judges = [
        subprocess.Popen(seat_command(state, seat), cwd=repo_root()) for seat in pending
    ]
    try:
        for process in judges:
            process.wait()
    except KeyboardInterrupt:
        # The judges' drivers were interrupted with this one; each writes why its run is void.
        for process in judges:
            process.wait()
    return show(flight)


def panel(flight: str, because: str | None = None) -> int:
    """Seat the judges a panel of three still lacks: prepare them, and fly them once their expectation is written."""
    state = load(flight)
    first = state["seats"][0]
    pending = _pending(state)
    if first in pending:
        raise FlightRefused(
            f"{flight} has not flown: ouroboros.py tier flight fly {flight}"
        )
    if not pending:
        _seat_panel(state, because)
        try:
            if "panel" in state:
                expectation(flight, PANEL_EXPECTATION)
        except FlightRefused:
            print(
                f"\nNo judge has started. Write what you expect of the panel in\n  {record_path(flight)}\n"
                f"then: ouroboros.py tier flight panel {flight}"
            )
            return 0
    return fly(flight)


def _flagged_close(state: dict, seat: dict) -> bool:
    try:
        return read_seat(state, seat)["flags"]["close"]
    except cards.UnreadableCard:
        return False


def _seat_panel(state: dict, because: str | None) -> None:
    flight, seats = state["flight"], state["seats"]
    standing = [s for s in seats if not outputs_of(flight, s).void.exists()]
    if len(standing) >= 3:
        raise FlightRefused(f"{flight} has its three judges")
    if len(seats) == 1:
        if not standing:
            raise FlightRefused(
                f"{flight}'s only judge is void: prepare a new flight, there is no card to seat a panel on"
            )
        reason = "seat j1 flagged CLOSE" if _flagged_close(state, seats[0]) else because
        if not reason:
            raise FlightRefused(
                f"{flight}'s judge did not flag CLOSE. If the rubric owes a panel for another reason "
                '(a tier boundary, a split you were told to escalate), say it: --because "..."'
            )
        state["panel"] = {"because": reason}
    # Seat 1 on its side and two flipped, less the seats that stand: a void judge's side is seated again.
    first = seats[0]["challenger_side"]
    sides = [first, other(first), other(first)]
    for seat in standing:
        sides.remove(seat["challenger_side"])
    new = [
        {
            "seat": f"j{n}",
            "packet": f"{flight}_j{n}",
            "challenger_side": side,
        }
        for n, side in enumerate(sides, len(seats) + 1)
    ]
    built: list[dict] = []
    try:
        for seat in new:
            _build_packet(state, seat)
            built.append(seat)
    except BaseException:
        _discard(built)
        raise
    record = record_path(flight)
    text = record.read_text(encoding="utf-8")
    if "panel" in state and PANEL_EXPECTATION not in text.splitlines():
        because = state["panel"]["because"]
        record.write_text(
            f"{text.rstrip()}\n\n{PANEL_EXPECTATION}\n\n<!-- Why a panel: {because} -->\n\n{_WRITE_HERE}\n",
            encoding="utf-8",
        )
    seats += new
    _save(state)


# ── reading ───────────────────────────────────────────────────────────


def read_seat(state: dict, seat: dict) -> dict:
    """A seat's card, unblinded: from its card.json, else from its verdict, which writes the card.json."""
    path = card_path(state["flight"], seat)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    outputs = outputs_of(state["flight"], seat)
    verdict = outputs.verdict.read_text(encoding="utf-8")
    card = cards.read_card(verdict)
    run = json.loads(outputs.run.read_text(encoding="utf-8"))
    side = seat["challenger_side"]
    data = {
        "flight": state["flight"],
        "seat": seat["seat"],
        "sides": {side: "challenger", other(side): "standard", "TIE": "tie"},
        "challenger": state["challenger"],
        "standard": state["standard"],
        "judge_model_asked": state["judge_model"],
        "judge_model": run["model"],
        "wall_s": run["wall_s"],
        "cost_usd_estimate": run["cost_usd_estimate"],
        "card": card,
        "tallies": cards.tallies(card),
        "flags": cards.flags(card, verdict),
    }
    atomic_write_json(str(path), data)
    return data


def _step(entry: dict) -> str:
    return entry["margin"] + (", mixed" if entry["mixed"] else "")


def card_text(data: dict) -> str:
    """One card with the sides named."""
    who, card = data["sides"], data["card"]
    lines = [
        f"seat {data['seat']}: judge {data['judge_model']}, {data['wall_s']} s, "
        f"{data['cost_usd_estimate']:.2f} USD (estimate)"
    ]
    if data["judge_model"] != data["judge_model_asked"]:
        lines.append(f"  NOT THE MODEL ASKED FOR: {data['judge_model_asked']}")
    for side in "AB":
        name, job = data[who[side]]["name"], card["jobs"][side]
        lines.append(
            f"  {side} = the {who[side]}, {name}: {job['state']} | {job['steps']}"
        )
    for axis, title in cards.AXES.items():
        entry = card["axes"][axis]
        lines.append(
            f"  {axis:<4}{title:<17}{who[entry['choice']]:<12}{_step(entry):<20}{entry['why']}"
        )
    for panel_name, tally in data["tallies"].items():
        counts = ", ".join(f"{who[s]} {tally[s]}" for s in "AB")
        lines.append(f"  {panel_name}: {counts}")
    gate = card["gate"]
    completes = {"ONLY A": f"ONLY THE {who['A']}", "ONLY B": f"ONLY THE {who['B']}"}
    lines.append(
        f"  gate: {completes.get(gate['line'], gate['line']).upper()}; decided the overall: {gate['decided']}; "
        f"own weighing agrees: {gate['own_weighing_agrees']}"
    )
    overall = card["overall"]
    lines.append(
        f"  OVERALL: {who[overall['choice']]}, {_step(overall)}; decided by: {overall['decided_by']}"
    )
    found = data["flags"]
    raised = [
        n
        for n, up in (
            ("SELF-FLAG: CLOSE", found["close"]),
            ("PANEL SPLIT", found["panel_split"]),
        )
        if up
    ]
    lines.append(f"  flags: {', '.join(raised) or 'none'}")
    lines += [f"  THE CARD CONTRADICTS ITSELF: {c}" for c in found["contradictions"]]
    return "\n".join(lines)


def show(flight: str) -> int:
    """Print every card and what is owed. 0 when the flight has every card it seats."""
    state = load(flight)
    read, owed = [], []
    print(
        f"\n{flight}: {state['challenger']['name']} against {state['standard']['name']}"
    )
    for seat in state["seats"]:
        outputs, name = outputs_of(flight, seat), seat["seat"]
        if outputs.verdict.exists():
            try:
                data = read_seat(state, seat)
            except cards.UnreadableCard as e:
                print(f"\nseat {name}: UNREADABLE CARD: {e}")
                owed.append(
                    f"seat {name}'s verdict must be read by hand: {outputs.verdict}"
                )
                continue
            read.append(data)
            print(f"\n{card_text(data)}")
        elif outputs.void.exists():
            reason = outputs.void.read_text(encoding="utf-8").splitlines()[0]
            print(f"\nseat {name}: VOID, {reason}")
        elif outputs.live.exists():
            print(f"\nseat {name}: flying, or its driver was killed: {outputs.live}")
        else:
            print(f"\nseat {name}: not flown")
    # One judge, or a panel of three; a void seat that was replaced is not missed.
    whole = len(read) >= (1 if len(state["seats"]) == 1 else 3)
    if len(read) >= 3:
        winner, said = _vote(read)
        print(f"\nthe panel's overall: {winner or 'no majority'} ({said})")
    print("\nowed next:")
    for line in owed + _owed(state, read) or ["nothing from this flight"]:
        print(f"  - {line}")
    print("  The repository's record of the flight is yours to write.")
    return 0 if whole else 1


def _owed(state: dict, read: list[dict]) -> list[str]:
    flight, seats = state["flight"], state["seats"]
    command = f"ouroboros.py tier flight panel {flight}"
    void = [s["seat"] for s in seats if outputs_of(flight, s).void.exists()]
    pending = [s["seat"] for s in _pending(state)]
    lines = []
    if pending:
        lines.append(
            f"{', '.join(pending)} to fly: ouroboros.py tier flight fly {flight}"
        )
    if split := [d["seat"] for d in read if d["flags"]["panel_split"]]:
        lines.append(
            f"HALT: PANEL SPLIT ({', '.join(split)}). No tier is recorded until the operator rules"
        )
    if len(seats) == 1:
        if void:
            lines.append("a new flight: the only judge is void")
        elif read and read[0]["flags"]["close"]:
            lines.append(f"a panel of three, the judge flagged CLOSE: {command}")
        return lines
    if len(seats) - len(void) < 3:
        lines.append(f"a judge for each void seat ({', '.join(void)}): {command}")
    elif len(read) >= 3 and not (vote := _vote(read))[0]:
        lines.append(f"the operator's ruling: the panel has no majority ({vote[1]})")
    return lines


def _vote(read: list[dict]) -> tuple[str, str]:
    """The overall more than half the cards give ("" for none), and the count."""
    votes = Counter(d["sides"][d["card"]["overall"]["choice"]] for d in read)
    winner, count = votes.most_common(1)[0]
    said = ", ".join(f"{who} {n}" for who, n in votes.items())
    return (winner if count * 2 > len(read) else ""), said
