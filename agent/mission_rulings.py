"""Who may change a field of the mission, and what takes a count back.

A field that several functions write has a ruling in
flows/shared/mission_fields.cue, as the operator approved it, and so has every
field that counts. The linter finds each function that writes the field, in a
step or outside any (the loop, the store, the command line), and refuses what
the ruling rules out. What does not keep to its ruling yet is listed there as
``owed``, with what will change; the linter refuses an entry that is owed no
longer, so the list cannot go stale.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import PurePath
from typing import Iterable, Iterator

from pydantic.fields import FieldInfo

from agent.mission_contract import Fault, known_paths, ref_faults, unit_faults
from agent.mission_scan import Write, field_path, record_paths
from agent.mission_table import (
    Step,
    build,
    distinct_writes,
    field_table,
    flows_file,
    outside_writes,
    rewrites,
)

FIELDS_KEY = "mission_fields"
TRIGGERS_KEY = "mission_triggers"

_MISSION = "mission."
#: The kinds of write that take a value back.
_BACK = ("clear", "remove", "lower")


def writer(write: Write) -> str:
    """``mission_actions._close_quality_goal``."""
    file = write.where.rpartition(":")[0]
    return f"{PurePath(file).stem}.{write.function}"


def writers(steps: dict[tuple[str, str], Step], outside: set[Write]) -> set[Write]:
    """Every write to a stored record, a field a step sets again on one it is
    still making included."""
    stored = {w for w in outside if not w.fresh}
    return distinct_writes(steps) | rewrites(steps) | stored


def _by_field(written: Iterable[Write]) -> dict[str, list[Write]]:
    found = defaultdict(list)
    for write in written:
        found[write.path.removeprefix(_MISSION)].append(write)
    return found


# ── What the linter asks ──────────────────────────────────────────────


def table_faults(compiled: dict) -> Iterator[Fault]:
    """Everything the linter asks of the mission table: the declarations of
    mission_units.cue and the rulings of mission_fields.cue. Flows that touch no
    mission have neither."""
    steps, units = build(compiled)
    yield from unit_faults(compiled, units)
    yield from ref_faults(steps)
    if FIELDS_KEY in compiled or any(s.reads or s.writes for s in steps.values()):
        outside = outside_writes(compiled, steps)
        yield from faults(compiled, writers(steps, outside))
        for path in read_and_never_written(steps, outside):
            message = "a step reads it, and no code sets it: the branch never runs"
            yield Fault(FIELDS_KEY, path, "field_unwritten", message)


def faults(compiled: dict, written: set[Write]) -> Iterator[Fault]:
    rules = compiled.get(FIELDS_KEY) or {}
    triggers = {
        name: set(entry["by"])
        for name, entry in (compiled.get(TRIGGERS_KEY) or {}).items()
    }
    writes = _by_field(written)
    known = known_paths()
    everyone = {writer(w) for w in written}
    for name, by in sorted(triggers.items()):
        for gone in sorted(by - everyone):
            message = f"'{gone}' writes no field of the mission"
            yield Fault(TRIGGERS_KEY, name, "trigger_gone", message)
    for path in sorted({*rules, *writes}):
        for check, message in (
            _field_faults(rules[path], writes.get(path, []), triggers)
            if path in rules
            else _unruled(writes[path])
        ):
            yield Fault(FIELDS_KEY, path, check, message)
        if path not in known:
            message = "the mission has no such field"
            yield Fault(FIELDS_KEY, path, "mission_path_unknown", message)


def _unruled(writes: list[Write]) -> Iterator[tuple[str, str]]:
    who = sorted({writer(w) for w in writes})
    counted = any(w.kind == "raise" for w in writes)
    if len(who) > 1 or counted:
        why = "counts something" if counted else "has several writers"
        yield "field_unruled", (
            f"{why} ({', '.join(who)}) and no ruling in "
            f"flows/shared/mission_fields.cue: who may change it, and what takes "
            f"it back?"
        )


def _field_faults(
    rule: dict, writes: list[Write], triggers: dict[str, set[str]]
) -> Iterator[tuple[str, str]]:
    cleared_by = rule.get("cleared_by") or []
    clearing = set().union(*(triggers.get(t, set()) for t in cleared_by))
    excepted = {**(rule.get("allows") or {}), **(rule.get("owed") or {})}
    breaking = defaultdict(list)
    for write in writes:
        if not _keeps(rule, write, clearing):
            breaking[writer(write)].append(write)
    for who in sorted(breaking.keys() - excepted.keys()):
        first = min(breaking[who], key=lambda w: w.where)
        yield "ruling_broken", (
            f"is ruled '{rule['ruling']}', and {who} does '{first.kind}' at "
            f"{first.where}"
        )
    for who in sorted(excepted.keys() - breaking.keys()):
        yield "exception_idle", f"{who} keeps to the ruling: take it off the list"

    now = {writer(w) for w in writes}
    named = {*(rule.get("by") or [])}.union(*(rule.get("changes") or {}).values())
    for who in sorted(named - now):
        yield "writer_gone", f"{who} does not write it"

    late = rule.get("not_yet") or []
    taken = {writer(w) for w in writes if w.kind in _BACK}
    for trigger in cleared_by:
        done = bool(taken & triggers.get(trigger, set()))
        if done and trigger in late:
            yield "clearing_there", f"'{trigger}' clears it: take it off not_yet"
        if not done and trigger not in late:
            yield "clearing_missing", (
                f"'{trigger}' is to clear it and no function of it does: say so "
                f"in not_yet, or clear it there"
            )


def _keeps(rule: dict, write: Write, clearing: set[str]) -> bool:
    """Whether the write is one the ruling allows."""
    who, ruling = writer(write), rule["ruling"]
    mine = "by" not in rule or who in rule["by"]
    if write.kind in _BACK and who in clearing:
        return True
    if ruling == "latest":
        return True
    if ruling in ("owner", "goes"):
        return mine
    if ruling == "transition":
        return any(who in functions for functions in rule["changes"].values())
    going = {"append": "append", "count": "raise", "widen": "set"}.get(ruling)
    if rule.get("to") is False:  # a mark the record is made with
        return False
    return write.kind == going and mine


# ── A field read and never written ────────────────────────────────────


def _fields() -> dict[str, FieldInfo]:
    return {
        field_path(cls, name): spec
        for cls in record_paths()
        for name, spec in cls.model_fields.items()
    }


def read_and_never_written(steps: dict, outside: set[Write]) -> list[str]:
    """The fields a step reads that no code sets, not where the record is made
    either, and whose default says nothing."""
    made = {w.path for s in steps.values() for w in s.access.writes}
    made |= {w.path for w in outside}
    known = _fields()
    out = []
    for path in field_table(steps):
        record = f"{path.rpartition('.')[0]}.*"
        if path.endswith("*") or path in made or record in made:
            continue
        if known[path].default_factory is None or "[" in str(known[path].annotation):
            out.append(path.removeprefix(_MISSION))
    return sorted(out)


# ── Reading the table ─────────────────────────────────────────────────


def _ruled(rule: dict | None, count: int) -> str:
    if not rule:
        return "one writer" if count else "set where its record is made"
    parts = [rule["ruling"]]
    if "cleared_by" in rule:
        parts.append(f"cleared by {', '.join(rule['cleared_by']) or 'nothing'}")
    if rule.get("becomes"):
        parts.append(f"becomes {rule['becomes']}")
    return "; ".join(parts)


def report(paths: list[str]) -> str:
    """The table of the compiled flows, or these fields of it."""
    compiled = json.loads(flows_file().read_text(encoding="utf-8"))
    steps, _ = build(compiled)
    written = writers(steps, outside_writes(compiled, steps))
    if not paths:
        return render(compiled, steps, written)
    return "\n\n".join(show(compiled, steps, written, path) for path in paths)


def show(compiled: dict, steps: dict, written: set[Write], path: str) -> str:
    """One field: its ruling, every line that writes it, every step that reads
    it."""
    rule = (compiled.get(FIELDS_KEY) or {}).get(path)
    row = field_table(steps).get(_MISSION + path)
    lines = _by_field(written)[path]
    ruled = _ruled(rule, len(lines))
    out = [path, f"  {ruled}", *([f"  {rule['why']}"] if rule else [])]
    out.append("  written by:")
    owed = (rule or {}).get("owed") or {}
    for write in sorted(lines, key=lambda w: (w.function, w.where)):
        late = f"  OWED: {owed[writer(write)]}" if writer(write) in owed else ""
        out.append(f"    {write.kind:8} {writer(write)} ({write.where}){late}")
    readers = sorted(row.readers) if row else []
    out.append("  read by:")
    return "\n".join([*out, *(f"    {flow}.{step}" for flow, step in readers)])


def render(compiled: dict, steps: dict, written: set[Write]) -> str:
    """Every field on one line: readers, writing functions, ruling."""
    rows, writes = field_table(steps), _by_field(written)
    rules = compiled.get(FIELDS_KEY) or {}
    paths = {p.removeprefix(_MISSION) for p in rows if not p.endswith("*")}
    out = [f"{'readers':>7} {'writers':>7}  field: ruling"]
    for path in sorted(paths | writes.keys()):
        row = rows.get(_MISSION + path)
        count = len({writer(w) for w in writes.get(path, ())})
        out.append(
            f"{len(row.readers) if row else 0:7} {count:7}  {path}: "
            f"{_ruled(rules.get(path), count)}"
        )
    return "\n".join(out)
