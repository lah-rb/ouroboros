"""The two artifacts of a flight: a standard by its role, and a challenger by where it was staged."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from agent.knobs import knob
from agent.paths import repo_root, runs_root
from agent.tier.flight.sandbox import FlightRefused
from agent.tier.runner import arm_config, manifest_rows


@dataclass(frozen=True)
class Side:
    name: str  # as the dispatcher calls it: a role, or <run>:armNN
    config: str  # the model's name, for the packet's leak scan
    source: str


def standards_file() -> Path:
    named = knob("OUROBOROS_TIER_STANDARDS")
    if named:
        return Path(named).expanduser()
    return Path(repo_root()) / "dev/blind_panel/anchors/v2.0/standards.yaml"


def standards() -> dict[str, Side]:
    """Every role of the standards file, its artifact there and its model named."""
    path = standards_file()
    try:
        roles = yaml.safe_load(path.read_text(encoding="utf-8"))
        found = {
            role: Side(role, said["config"], str(path.parent / said["directory"]))
            for role, said in roles.items()
        }
    except (OSError, yaml.YAMLError, AttributeError, KeyError, TypeError) as e:
        raise FlightRefused(f"the standards file cannot be read: {path}: {e!r}") from e
    for side in found.values():
        if not Path(side.source).is_dir():
            raise FlightRefused(
                f"standard {side.name!r} has no directory at {side.source}"
            )
    return found


def find_standard(role: str) -> Side:
    known = standards()
    if role not in known:
        raise FlightRefused(
            f"no standard {role!r}; {standards_file()} has {', '.join(known)}"
        )
    return known[role]


def _staged(run: Path, arm: str) -> tuple[Path, str]:
    """A staged arm's directory, and its config from the run's own manifest ("" when it does not say)."""
    staged = run / "staged" / arm
    # The last row for a slot is the artifact there now: an extended arm replaces its first.
    labels = [label for dest, label, _ in manifest_rows(run) if Path(dest).name == arm]
    return staged, arm_config(labels[-1]) if labels else ""


def find_challenger(what: str, config: str | None = None) -> Side:
    """`what` is a standard's role, <run>:<arm>, or a directory. `config` is for one no manifest names."""
    if what in (known := standards()):
        side, recorded = known[what], known[what].config
        name, source = side.name, Path(side.source)
    elif arm := re.fullmatch(r"([^/:]+):(?:arm)?(\d+)", what):
        slot = f"arm{int(arm[2]):02d}"
        source, recorded = _staged(runs_root() / arm[1], slot)
        name = f"{arm[1]}:{slot}"
    else:
        source, recorded = Path(what).expanduser().resolve(), ""
        name = source.name
        if source.parent.name == "staged":
            run = source.parent.parent
            source, recorded = _staged(run, source.name)
            name = f"{run.name}:{source.name}"
    if not source.is_dir():
        raise FlightRefused(f"no challenger at {source}")
    if recorded and config and recorded != config:
        raise FlightRefused(
            f"{name} is recorded as made by {recorded}, not {config}: leave --challenger-config out"
        )
    if not (recorded or config):
        raise FlightRefused(
            f"no manifest names the model that made {name}: give it with --challenger-config, "
            "or the leak scan cannot look for its name"
        )
    return Side(name, recorded or config, str(source))


def find_sides(challenger: str, standard: str, config: str | None) -> tuple[Side, Side]:
    against = find_standard(standard)
    side = find_challenger(challenger, config)
    if Path(side.source).resolve() == Path(against.source).resolve():
        raise FlightRefused(
            f"the challenger is the standard: both are {against.source}"
        )
    return side, against
