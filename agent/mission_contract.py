"""What each action, formatter and projection declares of the mission, held
against what its source does.

The declarations are in flows/shared/mission_units.cue, one entry a unit, and
CUE shows them on every step that runs the unit (``mission`` in flow.cue
#StepDefinition). ``ouroboros.py mission-table --write`` writes the file from
the scan (agent/mission_scan.py); the linter refuses a flow set whose entries
say anything else, in either direction. So a change to an action that reads or
writes another field shows in the file, where it can be seen and refused.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from agent.mission_scan import KINDS, Access, all_paths, record_paths
from agent.mission_table import Step, build

UNITS_FILE = "shared/mission_units.cue"
UNITS_KEY = "mission_units"
CORRECTIONS_KEY = "mission_corrections"

_MISSION = "mission."
_BRACED = re.compile(r"^(.*)\{([^{}]+)\}$")


@dataclass(frozen=True)
class Use:
    """The fields read, and (field, kind of write) for those written. A path is
    from the mission: ``goals[].status``."""

    reads: frozenset[str] = frozenset()
    writes: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class Fault:
    """``flow.step``, or ``mission_units.unit``, and what is wrong there."""

    flow: str
    step: str
    check: str
    message: str

    def __str__(self) -> str:
        return f"{self.flow}.{self.step} {self.check}: {self.message}"


# ── Paths ─────────────────────────────────────────────────────────────


def expand(short: str) -> list[str]:
    """``goals[].{id,status}`` -> ``goals[].id``, ``goals[].status``."""
    braced = _BRACED.match(short)
    if not braced:
        return [short]
    return [braced[1] + name.strip() for name in braced[2].split(",")]


def fold(paths: Iterable[str]) -> list[str]:
    """The fields of one record written together; the reverse of ``expand``."""
    by_record = defaultdict(list)
    for path in sorted(paths):
        record, dot, name = path.rpartition(".")
        by_record[record + dot].append(name)
    out = list(by_record.pop("", []))
    for record, names in by_record.items():
        one = len(names) == 1
        out.append(record + (names[0] if one else f"{{{','.join(names)}}}"))
    return sorted(out)


def leaves(paths: Iterable[str]) -> frozenset[str]:
    """The paths to declare: a field on the way to another is implied, and
    ``config.*`` (the record as a whole) says every field of it."""
    held = set(paths)
    whole = tuple(p[:-1] for p in held if p.endswith("*"))
    kept = {p for p in held if p.endswith("*") or not p.startswith(whole or ("\0",))}
    return frozenset(
        p
        for p in kept
        if not any(q.startswith((f"{p}.", f"{p}[]")) for q in kept if q != p)
    )


def known_paths() -> set[str]:
    """Every field of every record, and every record as a whole."""
    fields = {p.removeprefix(_MISSION) for p in all_paths()}
    return fields | {f"{p}.*".removeprefix(_MISSION) for p in record_paths().values()}


# ── The two sides ─────────────────────────────────────────────────────


def scanned(
    units: dict[str, Access], corrections: dict[str, dict]
) -> tuple[dict[str, Use], list[Fault]]:
    """What the source of each unit that touches the mission does, without what
    the review found wrong in the scan (flows/shared/mission_fields.cue); and
    the corrections nothing needs."""
    found, idle = {}, []
    for unit, access in units.items():
        reads = {p.removeprefix(_MISSION) for p in access.reads}
        writes = {
            (w.path.removeprefix(_MISSION), w.kind)
            for w in access.writes
            if not w.fresh
        }
        wrong = corrections.get(unit) or {}
        no_read, no_write = (
            {p for short in wrong.get(key) or {} for p in expand(short)}
            for key in ("not_read", "not_written")
        )
        for path in sorted((no_read - reads) | (no_write - {p for p, _ in writes})):
            message = f"corrects '{path}', which the scan does not find there"
            idle.append(
                Fault(CORRECTIONS_KEY, unit, "mission_correction_idle", message)
            )
        use = Use(
            leaves(reads - no_read),
            frozenset(w for w in writes if w[0] not in no_write),
        )
        if use.reads or use.writes:
            found[unit] = use
    for unit in sorted(corrections.keys() - units.keys()):
        message = "corrects a unit no flow runs"
        idle.append(Fault(CORRECTIONS_KEY, unit, "mission_correction_idle", message))
    return found, idle


def declared(compiled: dict) -> dict[str, Use]:
    return {
        unit: Use(
            frozenset(p for short in entry["reads"] for p in expand(short)),
            frozenset((p, k) for p, kinds in entry["writes"].items() for k in kinds),
        )
        for unit, entry in (compiled.get(UNITS_KEY) or {}).items()
    }


# ── Where they differ ─────────────────────────────────────────────────


def faults(compiled: dict) -> Iterator[Fault]:
    """Everything the linter asks of the mission table."""
    steps, units = build(compiled)
    yield from unit_faults(compiled, units)
    yield from ref_faults(steps)


def unit_faults(compiled: dict, units: dict[str, Access]) -> Iterator[Fault]:
    says = declared(compiled)
    does, idle = scanned(units, compiled.get(CORRECTIONS_KEY) or {})
    yield from idle
    for unit, access in sorted(units.items()):
        for lost in sorted(access.unseen):
            yield Fault(
                UNITS_KEY,
                unit,
                "mission_unseen",
                f"the scan loses a mission record at {lost}: name the field where "
                f"it is read, so that it can be declared",
            )
    known = known_paths()
    for unit in sorted({*says, *does}):
        want, have = does.get(unit, Use()), says.get(unit, Use())
        wrong = sorted(({p for p, _ in have.writes} | have.reads) - known)
        for path in wrong:
            message = f"declares '{path}', and the mission has no such field"
            yield Fault(UNITS_KEY, unit, "mission_path_unknown", message)
        more = _said(want, have, units.get(unit))
        if more:
            yield Fault(
                UNITS_KEY,
                unit,
                "mission_undeclared",
                f"{more}, which its entry does not say. If it should, run "
                f"`ouroboros.py mission-table --write`",
            )
        less = _said(have, want, None)
        if less and not wrong:
            yield Fault(
                UNITS_KEY,
                unit,
                "mission_unneeded",
                f"its entry says it {less}, and the source does not: run "
                f"`ouroboros.py mission-table --write`",
            )


def _said(one: Use, other: Use, access: Access | None) -> str:
    """What ``one`` has and ``other`` has not, in words, with the lines."""
    parts = []
    for path in sorted(one.reads - other.reads):
        places = access.read_at.get(_MISSION + path, ()) if access else ()
        parts.append(f"reads '{path}'" + _at(places))
    for path, kind in sorted(one.writes - other.writes):
        places = [
            w.where
            for w in (access.writes if access else ())
            if (w.path, w.kind) == (_MISSION + path, kind)
        ]
        parts.append(f"writes '{path}' ({kind})" + _at(places))
    return ", ".join(parts)


def _at(places: Iterable[str]) -> str:
    return f" at {min(places)}" if places else ""


def ref_faults(steps: dict[tuple[str, str], Step]) -> Iterator[Fault]:
    """A reference or a placeholder that names a field the record has not."""
    for (flow, name), step in sorted(steps.items()):
        for path in sorted(step.unknown):
            message = f"refers to 'context.{path}', and the record has no such field"
            yield Fault(flow, name, "mission_path_unknown", message)


# ── The file ──────────────────────────────────────────────────────────

_HEAD = """// mission_units.cue — what each action, formatter and projection reads and
// writes of the mission.
//
// Written by `ouroboros.py mission-table --write` from the source; do not edit
// it. The linter refuses a compile where the two differ, so a change to an
// action that touches another field of the mission shows here. What the scan
// gets wrong is corrected in mission_fields.cue, with the reason.
//
// A path starts at the mission; `goals[].{id,status}` is two fields of every
// goal, and `config.*` a record used as a whole. A write says what it does to
// the field: KINDS in agent/mission_scan.py.

package ouroboros

"""


def render(uses: dict[str, Use]) -> str:
    """The text of UNITS_FILE."""
    out = [f"{UNITS_KEY}: {{"]
    for unit, use in sorted(uses.items()):
        out.append(f"\t{unit}: {{")
        reads = [json.dumps(p) for p in fold(use.reads)]
        if len(reads) == 1:
            out.append(f"\t\treads: [{reads[0]}]")
        elif reads:
            out += ["\t\treads: [", *(f"\t\t\t{r}," for r in reads), "\t\t]"]
        kinds = defaultdict(list)
        for path, kind in sorted(use.writes, key=lambda w: (w[0], KINDS.index(w[1]))):
            kinds[path].append(kind)
        if kinds:
            lines = (
                f"\t\t\t{json.dumps(p)}: {json.dumps(k)}" for p, k in kinds.items()
            )
            out += ["\t\twrites: {", *lines, "\t\t}"]
        out.append("\t}")
    return _HEAD + "\n".join([*out, "}"]) + "\n"


def write_units(compiled: dict, path: Path) -> int:
    """Write UNITS_FILE for these flows; the number of units in it."""
    _, units = build(compiled)
    uses, _ = scanned(units, compiled.get(CORRECTIONS_KEY) or {})
    path.write_text(render(uses), encoding="utf-8")
    return len(uses)
