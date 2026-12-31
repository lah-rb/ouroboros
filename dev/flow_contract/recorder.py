"""Which mission fields running code reads and writes.

While installed, the record classes report every access to one of their fields;
it is booked on the outermost unit running (an action, a formatter or a
projection). A list or dict changed in place shows no write of its own: it is
compared with a copy taken when it was read. A change inside a dict inside a
list is not seen.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel

from agent.loader import _formatter_registry
from agent.models import AMBIENT_CONTEXT_KEYS
from agent.persistence.models import MissionState
from agent.projections import MATERIALIZER_REGISTRY
from dev.flow_contract.fields import field_path, record_paths

# Saving and loading touch every field; that is not what a step reads.
_STORAGE = ("agent/persistence/", "agent/effects/")
_DUMPS = ("model_dump", "model_dump_json")


def all_units() -> dict[Any, str]:
    """Code object -> name, for every action, formatter and projection."""
    from agent.actions.registry import build_action_registry

    registry = build_action_registry()
    units = {}
    for group in (
        {n: registry.get(n) for n in registry.registered_actions},
        _formatter_registry,
        MATERIALIZER_REGISTRY,
    ):
        for name, fn in group.items():
            units.setdefault(fn.__code__, name)
    return units


def _parts(value: Any) -> list:
    if isinstance(value, dict):
        return [x for kv in value.items() for x in kv]
    return list(value)


class Recorder:
    def __init__(self, units: dict[Any, str]):
        self.units = units
        self._seen: dict[str, dict[str, dict[str, str]]] = {}
        self._held: dict[int, tuple[Any, list, str, str, str]] = {}
        self._names = {c: set(c.model_fields) for c in record_paths()}

    # booking

    def _unit(self) -> tuple[str, str]:
        """(outermost unit on the stack, the line that made the access);
        ("", "") outside any unit and inside storage code."""
        frame, unit, where = sys._getframe(3), "", ""
        while frame is not None:
            file = frame.f_code.co_filename
            if not unit and any(part in file for part in _STORAGE):
                if "persistence/models.py" not in file:
                    return "", ""
            if not where:
                where = f"{Path(file).name}:{frame.f_lineno}"
            unit = self.units.get(frame.f_code, unit)
            frame = frame.f_back
        return unit, where

    def _book(self, side: str, path: str, unit: str, where: str) -> None:
        if unit:
            both = self._seen.setdefault(unit, {"reads": {}, "writes": {}})
            both[side].setdefault(path, where)

    def read(self, rec: Any, name: str, value: Any) -> None:
        unit, where = self._unit()
        if name in _DUMPS:
            self._book("reads", f"{record_paths()[type(rec)]}.*", unit, where)
            return
        path = field_path(type(rec), name)
        self._book("reads", path, unit, where)
        if isinstance(value, (list, dict)):
            self._settle(id(value))
            if unit:
                self._held[id(value)] = (value, _parts(value), path, unit, where)

    def write(self, rec: Any, name: str) -> None:
        unit, where = self._unit()
        self._book("writes", field_path(type(rec), name), unit, where)

    def _settle(self, key: int) -> None:
        held = self._held.pop(key, None)
        if held is None:
            return
        value, before, path, unit, where = held
        now = _parts(value)
        if len(now) != len(before) or any(a is not b for a, b in zip(now, before)):
            self._book("writes", path, unit, where)

    # results

    def accesses(self) -> dict[str, dict[str, dict[str, str]]]:
        """unit -> {"reads": {path: first line seen}, "writes": ...}."""
        for key in list(self._held):
            self._settle(key)
        return self._seen

    def write_file(self, path: str | Path) -> None:
        text = json.dumps(self.accesses(), indent=1, sort_keys=True)
        Path(path).write_text(text + "\n")

    @contextlib.contextmanager
    def installed(self) -> Iterator["Recorder"]:
        for cls in record_paths():
            self._patch(cls)
        try:
            yield self
        finally:
            for cls in record_paths():
                del cls.__getattribute__
                del cls.__setattr__

    def _patch(self, cls: type) -> None:
        names = self._names[cls]
        get, put = cls.__getattribute__, cls.__setattr__
        recorder = self

        def getter(rec, name):
            value = get(rec, name)
            if name in names or name in _DUMPS:
                recorder.read(rec, name, value)
            return value

        def setter(rec, name, value):
            put(rec, name, value)
            if name in names:
                recorder.write(rec, name)

        cls.__getattribute__ = getter
        cls.__setattr__ = setter


def changed(before: Any, after: Any, path: str = "mission") -> set[str]:
    """The fields that differ between two states of one record. An entry of a
    list is matched by its id where it has one; a list that lost or gained an
    entry differs itself."""
    out: set[str] = set()
    for name in type(after).model_fields:
        here = f"{path}.{name}"
        old, new = before.__dict__[name], after.__dict__[name]
        if isinstance(new, BaseModel) and isinstance(old, BaseModel):
            out |= changed(old, new, here)
        elif isinstance(new, list) and new and isinstance(new[0], BaseModel):
            known = {_name_of(r, i): r for i, r in enumerate(old or [])}
            now = {_name_of(r, i): r for i, r in enumerate(new)}
            if list(known) != list(now):
                out.add(here)
            for key in known.keys() & now.keys():
                out |= changed(known[key], now[key], f"{here}[]")
        elif old != new:
            out.add(here)
    return out


def _name_of(record: BaseModel, index: int) -> Any:
    return record.__dict__.get("id", index)


class ChangeWatch:
    """The mission before and after each unit runs, compared whole: a change
    shows however the code reached the record. Only units whose step input has
    a mission, in its context or in its effects, are seen."""

    _TOOL = 4

    def __init__(self, units: dict[Any, str]):
        self.units = units
        self.changes: dict[str, set[str]] = {}
        self.ran: dict[str, int] = {}
        self._open: dict[int, tuple[str, list[tuple[Any, Any]]]] = {}

    @staticmethod
    def _missions(frame: Any) -> list[Any]:
        found = []
        for value in frame.f_locals.values():
            context = getattr(value, "context", None)
            if isinstance(context, dict):
                found.append(context.get("mission"))
            for effects in (getattr(value, "effects", None), value):
                found.append((getattr(effects, "_state", None) or {}).get("mission"))
                store = getattr(effects, "_persistence", None)
                cached = getattr(store, "_mission_cache", None)
                found.append(cached[1] if cached else None)
        real = {id(m): m for m in found if isinstance(m, MissionState)}
        return list(real.values())

    def _start(self, code: Any, _offset: int) -> Any:
        if code not in self.units:
            return sys.monitoring.DISABLE
        frame = sys._getframe(1)
        held = [(m, m.model_copy(deep=True)) for m in self._missions(frame)]
        self._open[id(frame)] = (self.units[code], held)
        return None

    def _end(self, code: Any, _offset: int, _value: Any) -> Any:
        if code not in self.units:
            return sys.monitoring.DISABLE
        unit, held = self._open.pop(id(sys._getframe(1)), ("", []))
        if held:
            self.ran[unit] = self.ran.get(unit, 0) + 1
        for mission, before in held:
            found = changed(before, mission)
            if found:
                self.changes.setdefault(unit, set()).update(found)
        return None

    @contextlib.contextmanager
    def installed(self) -> Iterator["ChangeWatch"]:
        monitor = sys.monitoring
        events = monitor.events
        monitor.use_tool_id(self._TOOL, "flow_contract")
        monitor.register_callback(self._TOOL, events.PY_START, self._start)
        monitor.register_callback(self._TOOL, events.PY_RETURN, self._end)
        monitor.set_events(self._TOOL, events.PY_START | events.PY_RETURN)
        try:
            yield self
        finally:
            monitor.set_events(self._TOOL, 0)
            monitor.free_tool_id(self._TOOL)
            monitor.restart_events()


def unnamed_changes(static: dict[str, Any], watch: dict[str, Any]) -> list[tuple]:
    """(unit, field) changed while running, which the scan does not name as
    written, built records' fields included."""
    out = []
    for unit, paths in watch.items():
        known = {w.path for w in static[unit].writes} if unit in static else set()
        out += [(unit, p) for p in sorted(paths) if p not in known]
    return out


class _Watched(dict):
    """A step's context or params that books the keys asked for in vain."""

    def __init__(self, data: dict, book: Any):
        super().__init__(data)
        self._book = book

    def get(self, key, default=None):
        self._book(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self._book(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self._book(key)
        return super().__contains__(key)


class InputWatch:
    """Reads of context keys and params a step does not declare: today they
    give the default, silently. The runtime's own reads (the goal of a trace
    row, the session handle) are not a step's."""

    def __init__(self) -> None:
        self.steps: set[tuple[str, str]] = set()
        self.reads: dict[tuple[str, str, str, str], int] = {}

    @contextlib.contextmanager
    def installed(self) -> Iterator["InputWatch"]:
        from agent import runtime

        plain = runtime._build_step_input

        def build(step_def, step_name, flow_def, *args, **kwargs):
            made = plain(step_def, step_name, flow_def, *args, **kwargs)
            at = (flow_def.flow, step_name)
            self.steps.add(at)
            context = step_def.context
            known = {*context.required, *context.optional, *AMBIENT_CONTEXT_KEYS}
            known |= {p.output_key for p in step_def.pre_compute}
            made.context = _Watched(made.context, self._booker(at, "context", known))
            params = set(step_def.params)
            made.params = _Watched(made.params, self._booker(at, "param", params))
            return made

        runtime._build_step_input = build
        try:
            yield self
        finally:
            runtime._build_step_input = plain

    def _booker(self, at: tuple[str, str], kind: str, known: set[str]):
        from agent import runtime

        def book(key: Any) -> None:
            asker = sys._getframe(2).f_code.co_filename
            if key not in known and asker != runtime.__file__:
                row = (*at, kind, str(key))
                self.reads[row] = self.reads.get(row, 0) + 1

        return book


def compare(static: dict[str, Any], observed: list[dict]) -> dict[str, list]:
    """Observed (unit, side, path, where), split by whether the scan names it.
    A list the scan books as changed in place was read to change it; a field
    of a record read whole (``.*``) is named by that."""
    out: dict[str, set] = {"named": set(), "unnamed": set()}
    for run in observed:
        for unit, sides in run.items():
            access = static.get(unit)
            if access is None:
                out.setdefault("not a shipped unit", set()).add((unit, "", "", ""))
                continue
            wrote = {w.path for w in access.writes}
            for side, paths in sides.items():
                known = wrote if side == "writes" else access.reads | access.built
                for path, where in paths.items():
                    whole = f"{path.rpartition('.')[0]}.*"
                    hit = path in known
                    if side == "reads":
                        hit = hit or whole in known or path in wrote
                    out["named" if hit else "unnamed"].add((unit, side, path, where))
    return {k: sorted(v) for k, v in out.items()}
