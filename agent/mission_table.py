"""The scan of every compiled step, and the table field -> writers -> readers."""

from __future__ import annotations

import functools
import importlib
import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent.actions.registry import build_action_registry
from agent.loader import _formatter_registry, step_template_ids
from agent.mission_scan import (
    REPO,
    Access,
    Box,
    Const,
    Rec,
    Scanner,
    Write,
    field_path,
    _flat,
    _of_annotation,
)
from agent.models import RUNTIME_ACTIONS, is_flow
from agent.projections import MATERIALIZER_REGISTRY

# A pseudo-step per projection a flow declares: the runtime materializes it
# before the flow's first step.
PROJECTION = "projection:"
_IN_TEMPLATE = re.compile(r"\{context\.(\w+(?:\.\w+)*)")
_IN_CONDITION = re.compile(
    r"context(?:\.get\(\s*['\"](\w+)['\"][^)]*\)|\.(?!get\b)(\w+))((?:\.\w+)*)"
)


@dataclass
class Step:
    flow: str
    name: str
    action: str
    declares: set[str]
    access: Access = field(default_factory=Access)
    # The action, the formatters or the projection it runs.
    units: list[str] = field(default_factory=list)
    # References into a record that has no such field.
    unknown: set[str] = field(default_factory=set)

    @property
    def reads(self) -> set[str]:
        return self.access.reads

    @property
    def in_place(self) -> set[Write]:
        return {w for w in self.access.writes if not w.fresh}

    @property
    def writes(self) -> set[str]:
        return {w.path for w in self.in_place}


@dataclass
class Row:
    writers: set[tuple[str, str]] = field(default_factory=set)
    readers: set[tuple[str, str]] = field(default_factory=set)
    write_functions: set[str] = field(default_factory=set)


def refs(node: Any) -> list[str]:
    """Every ``$ref`` path in a piece of a step."""
    if isinstance(node, dict):
        own = [node["$ref"]] if isinstance(node.get("$ref"), str) else []
        return own + [r for v in node.values() for r in refs(v)]
    if isinstance(node, list):
        return [r for v in node for r in refs(v)]
    return []


def _follow(
    scanner: Scanner,
    path: str,
    access: Access,
    where: str,
    unknown: set[str] | None = None,
) -> frozenset:
    """The value a dotted context path names; its fields count as read, and a
    path to no field is put in ``unknown``."""
    key, *rest = path.split(".")
    values = scanner.context.get(key, frozenset())
    for name in rest:
        out: frozenset = frozenset()
        for value in values:
            if isinstance(value, Rec) and name in value.cls.model_fields:
                here = field_path(value.cls, name)
                access.read(here, where)
                note = value.cls.model_fields[name].annotation
                out |= _of_annotation(note, here)
            elif isinstance(value, Rec):
                derived = getattr(value.cls, name, None)
                if isinstance(derived, property):  # effective_smoke_command
                    given = {"self": frozenset({value})}
                    access.add(scanner.call(derived.fget, given, 0)[1])
                elif unknown is not None:
                    unknown.add(path)
            elif isinstance(value, Box) and value.origin:
                out |= {value}
        values = out
    return values


@functools.cache
def _prompt_text(template: str) -> str:
    for suffix in (".md", ".txt", ".yaml"):
        path = REPO / "prompts" / f"{template}{suffix}"
        if path.exists():
            return path.read_text(encoding="utf-8")
    return ""


def _scan_step(
    scanner: Scanner, registry, units: dict, flow: str, name: str, step: dict
) -> Step:
    context = step.get("context") or {}
    declares = {*(context.get("required") or []), *(context.get("optional") or [])}
    out = Step(flow, name, step["action"], declares)
    here = f"flow {flow}.{name}"
    if step["action"] not in RUNTIME_ACTIONS:
        found = scanner.scan(registry.get(step["action"]))
        _add_unit(units, out, step["action"], found)
    computed = set()
    for each in step.get("pre_compute") or []:
        computed.add(each["output_key"])
        given = {}
        for key, value in (each.get("params") or {}).items():
            path = value.get("$ref", "") if isinstance(value, dict) else ""
            space, _, path = path.partition(".")
            if isinstance(value, str):  # format_mission_meta's field
                given[key] = frozenset({Const(value)})
            elif space in ("context", "input"):
                kept = _follow(scanner, path, out.access, here, out.unknown)
                if kept:
                    given[key] = kept
        fn = _formatter_registry[each["formatter"]]
        found = scanner.scan(fn, params=given)
        _add_unit(units, out, each["formatter"], found)
    _hand_on(scanner, step)
    rest = {k: v for k, v in step.items() if k != "pre_compute"}
    paths = [r[len("context.") :] for r in refs(rest) if r.startswith("context.")]
    for template in step_template_ids(step):
        paths += _IN_TEMPLATE.findall(_prompt_text(template))
    for rule in (step.get("resolver") or {}).get("rules") or []:
        for got, dotted, more in _IN_CONDITION.findall(rule.get("condition", "")):
            paths.append((got or dotted) + more)
    for path in paths:
        if path.split(".")[0] not in computed:
            _follow(scanner, path, out.access, here, out.unknown)
    return out


def _hand_on(scanner: Scanner, step: dict) -> None:
    """A record passed to another flow is known there under its input's name."""
    tail = step.get("tail_call") or {}
    maps = [step.get("input_map"), tail.get("input_map")]
    maps += (tail.get("targets") or {}).values()
    maps += [b.get("input_map") for b in step.get("branches") or []]
    for each in maps:
        for key, value in (each or {}).items():
            path = value.get("$ref", "") if isinstance(value, dict) else ""
            if path.startswith("context."):
                held = _follow(scanner, path[len("context.") :], Access(), "")
                if any(_flat(held)):
                    known = scanner.context.get(key, frozenset())
                    scanner.context[key] = known | held


def _add_unit(units: dict[str, Access], step: Step, name: str, found: Access) -> None:
    units.setdefault(name, Access()).add(found)
    step.units.append(name)
    step.access.add(found)


def _flows_of(compiled: dict) -> list[tuple[str, dict]]:
    return sorted((k, v) for k, v in compiled.items() if is_flow(v))


def _ruled_names(compiled: dict, kind: str = "") -> dict[str, set[str]]:
    """The mission fields the phase rules (of one kind) name (agent/flow_sets.py
    PhaseRule): the code reads them as ``getattr(mission, rule.flag)``."""
    names: dict[str, set[str]] = {"flag": set(), "attr": set()}
    for spec in (compiled.get("flow_sets") or {}).values():
        for rule in spec.get("phases") or []:
            for attribute, held in names.items():
                if rule.get(attribute) and kind in ("", rule["kind"]):
                    held.add(rule[attribute])
    return names


def build(flows: dict) -> tuple[dict[tuple[str, str], Step], dict[str, Access]]:
    """(flow, step) -> what it reads and writes, for every compiled step and
    every projection; and the same by action, formatter and projection. Three
    passes: a record published under a key is followed into the steps that
    read that key."""
    registry = build_action_registry()
    scanner = Scanner(names=_ruled_names(flows))
    for _ in range(3):
        steps: dict[tuple[str, str], Step] = {}
        units: dict[str, Access] = {}
        known = dict(scanner.context)
        for flow, definition in _flows_of(flows):
            for name, projection in (definition.get("projections") or {}).items():
                fn = MATERIALIZER_REGISTRY[projection["materializer"]]
                step = Step(flow, PROJECTION + name, projection["materializer"], set())
                _add_unit(units, step, step.action, scanner.scan(fn))
                steps[flow, step.name] = step
            for name, step in definition["steps"].items():
                steps[flow, name] = _scan_step(
                    scanner, registry, units, flow, name, step
                )
        if scanner.context == known:
            break
        scanner.forget()
    return steps, units


def build_steps(flows: dict) -> dict[tuple[str, str], Step]:
    return build(flows)[0]


def field_table(steps: dict[tuple[str, str], Step]) -> dict[str, Row]:
    rows: dict[str, Row] = {}
    for at, step in steps.items():
        for path in step.reads:
            rows.setdefault(path, Row()).readers.add(at)
        for write in step.in_place:
            row = rows.setdefault(write.path, Row())
            row.writers.add(at)
            row.write_functions.add(write.function)
    return rows


def fields_made(steps: dict[tuple[str, str], Step]) -> set[str]:
    """The fields some step names when it makes a record."""
    writes = (w for s in steps.values() for w in s.access.writes)
    return {w.path for w in writes if w.fresh and not w.path.endswith("*")}


def distinct_writes(steps: dict[tuple[str, str], Step]) -> set[Write]:
    """The write sites in the source, each once."""
    return {w for s in steps.values() for w in s.in_place}


def rewrites(steps: dict[tuple[str, str], Step]) -> set[Write]:
    """A field set again on a record its own step is still building: a second
    author of the value, before anything is saved."""
    all_writes = {w for s in steps.values() for w in s.access.writes}
    placed = {(w.where, w.path) for w in all_writes if not w.fresh}
    return {
        w
        for w in all_writes
        if w.fresh and w.kind != "make" and (w.where, w.path) not in placed
    }


# Not the mission's records: other data, or fixtures.
_ELSEWHERE = ("agent/tier/", "agent/blueprint/", "agent/cleanup/")


@functools.cache
def _own_functions() -> list[Any]:
    """Every function and method of agent/ and the command line."""
    out = []
    files = [REPO / "ouroboros.py", *sorted((REPO / "agent").rglob("*.py"))]
    for file in files:
        name = str(file.relative_to(REPO))
        if name.startswith(_ELSEWHERE) or "smoke" in name:
            continue
        parts = file.relative_to(REPO).with_suffix("").parts
        module = importlib.import_module(".".join(p for p in parts if p != "__init__"))
        held = list(vars(module).values())
        for each in list(held):
            if inspect.isclass(each) and each.__module__ == module.__name__:
                held += list(vars(each).values())
        for each in held:
            fn = (
                inspect.unwrap(getattr(each, "__func__", each)) if _runs(each) else None
            )
            if fn is not None and fn.__code__.co_filename == module.__file__:
                out.append(fn)
    return out


def _runs(value: Any) -> bool:
    return inspect.isfunction(value) or isinstance(value, (classmethod, staticmethod))


def outside_writes(flows: dict, steps: dict[tuple[str, str], Step]) -> set[Write]:
    """Writes to the mission that no step makes: the loop, the archive, the
    persistence layer, the command line."""
    in_steps = {w.where for s in steps.values() for w in s.access.writes}
    # reopen_for_raised_ceiling sets the flags of the rules it passes.
    scanner = Scanner(names=_ruled_names(flows, "flag_unset"))
    found = set()
    for fn in _own_functions():
        found |= {w for w in scanner.scan(fn).writes if not w.fresh}
    return {w for w in found if w.where not in in_steps}


def flows_file() -> Path:
    from agent.paths import compiled_flows_path

    return Path(compiled_flows_path())
