"""Which mission fields a function reads and writes, read from its source.

An abstract walk that follows the mission's records (agent/persistence/models)
through assignments, loops, searches, helpers and accessors such as
``get_field``. A value is a set of what a name may hold; the walk ignores the
order of statements, so it can name a field a branch never reaches, and it says
in ``unseen`` where it lost a record.
"""

from __future__ import annotations

import ast
import builtins
import copy
import functools
import importlib
import inspect
import sys
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel

from agent.models import StepInput
from agent.persistence import models as records
from agent.persistence.archive import archive_mission_overflow
from agent.persistence.models import ArchitectureState, MissionState

REPO = Path(__file__).resolve().parents[1]
_MAX_DEPTH = 14

#: What a write does to a field:
#:   set      gives it a value             clear    takes it back to 0, "",
#:   raise    adds to a number                      False, None, [] or {}
#:   lower    takes from a number          replace  puts another list or dict
#:   append   adds an entry to a list               in its place
#:   remove   takes entries out            change   changes what an entry holds,
#:                                                  or their order
#: and ``make``, a value the record is built with.
KINDS = ("set", "raise", "lower", "append", "remove", "change", "replace", "clear")

_APPENDS = {"append": "append", "extend": "append", "add": "append"}
_MUTATORS = {
    **_APPENDS,
    "insert": "append",
    "remove": "remove",
    "pop": "remove",
    "popitem": "remove",
    "clear": "clear",
    "discard": "remove",
    "update": "change",
    "setdefault": "change",
    "sort": "change",
    "reverse": "change",
}
# The mission ops (records.MissionOp), the field each one changes (a fixed one,
# or the one its keyword names) and what it does to it.
_OPS = {
    "NoteAppendOp": ("notes", "append"),
    "LedgerAppendOp": ("workspace_ledger", "append"),
    "WarningAppendOp": ("pending_warnings", "append"),
    "MissionStatusOp": ("status", "set"),
}
_NAMED_OPS = {
    "CounterIncOp": ("field", "raise"),
    "FieldSetOp": ("key", ""),  # by its value
    "PlanReplaceOp": ("section", "set"),
}
# Calls that hand a record on without reading its fields.
_PASS = {
    *("list", "tuple", "set", "sorted", "reversed", "iter", "filter", "frozenset"),
    *("takewhile", "dropwhile"),
}
_PICK = {"next", "min", "max"}
_HARMLESS = {"isinstance", "len", "bool", "any", "all", "id", "type", "callable"}
_WHOLE = {"str", "repr", "dumps", "dict", "vars", "format", "hash"}


# ── Values ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Rec:
    """A mission record; ``fresh`` when it is being built here."""

    cls: type
    fresh: bool = False


@dataclass(frozen=True)
class Box:
    """A list or dict: what it holds, and the field it IS (not a copy of)."""

    of: frozenset = frozenset()
    origin: str = ""
    fresh: bool = False


@dataclass(frozen=True)
class Tup:
    each: tuple[frozenset, ...]


@dataclass(frozen=True)
class Struct:
    """A dict literal with constant keys."""

    items: tuple[tuple[str, frozenset], ...]


@dataclass(frozen=True)
class Const:
    value: str


@dataclass(frozen=True)
class Marker:
    """ "step", "context", "effects", or "effects.<method>"."""

    name: str


@dataclass(frozen=True)
class Imported:
    """A module, class or function."""

    obj: Any = field(hash=False, compare=False)
    key: int = 0


@dataclass(frozen=True)
class Closure:
    """A function or lambda defined inside the function being walked."""

    node: Any = field(hash=False, compare=False)
    frame: Any = field(hash=False, compare=False)
    key: int = 0


@dataclass(frozen=True)
class Made:
    """An object of a class of ours that is no record: its methods are followed,
    and the records it was made with."""

    cls: type
    items: tuple[tuple[str, frozenset], ...] = ()


NOTHING: frozenset = frozenset()


# What an untyped argument of these names holds, for a function scanned alone.
_BY_NAME = {
    "mission": frozenset({Rec(MissionState)}),
    "goal": frozenset({Rec(records.GoalRecord)}),
    "effects": frozenset({Marker("effects")}),
}


def _live(obj: Any) -> Imported:
    return Imported(obj, id(obj))


# ── The records and their paths ───────────────────────────────────────


def _of_annotation(note: Any, origin: str, fresh: bool = False) -> frozenset:
    """What a field annotated ``note`` holds."""
    if isinstance(note, (str, typing.ForwardRef)):
        note = eval(getattr(note, "__forward_arg__", note), vars(records))
    outer = typing.get_origin(note)
    args = typing.get_args(note)
    if outer in (typing.Union, types.UnionType):
        return frozenset().union(*(_of_annotation(a, origin, fresh) for a in args))
    if note in (list, dict, set, tuple) or outer in (list, dict, set, tuple):
        inner = args[-1:] if (outer or note) is dict else args[:1]
        held = frozenset().union(
            NOTHING, *(_of_annotation(a, origin, fresh) for a in inner)
        )
        return frozenset({Box(held, origin, fresh)})
    if inspect.isclass(note) and issubclass(note, BaseModel):
        return frozenset({Rec(note, fresh)})
    return NOTHING


@functools.cache
def record_paths() -> dict[type, str]:
    """Every record type of the mission -> its path from the mission."""
    found: dict[type, str] = {MissionState: "mission"}
    todo = [MissionState]
    while todo:
        cls = todo.pop(0)
        for name, spec in cls.model_fields.items():
            for value in _flat(_of_annotation(spec.annotation, "")):
                rec, inside = value
                if rec.cls not in found:
                    mark = "[]" if inside else ""
                    found[rec.cls] = f"{found[cls]}.{name}{mark}"
                    todo.append(rec.cls)
    return found


def _flat(values: frozenset, inside: bool = False) -> Iterable[tuple[Rec, bool]]:
    for value in values:
        if isinstance(value, Rec):
            yield value, inside
        elif isinstance(value, Box):
            yield from _flat(value.of, True)


def field_path(cls: type, name: str) -> str:
    """``GoalRecord, "status"`` -> ``mission.goals[].status``."""
    return f"{record_paths()[cls]}.{name}"


def all_paths() -> list[str]:
    """Every field of every mission record, as a path."""
    return [field_path(cls, n) for cls in record_paths() for n in cls.model_fields]


def is_container(path: str) -> bool:
    """Whether the field holds a list or a dict."""
    return any(isinstance(v, Box) for v in _field_values()[path])


@functools.cache
def _field_values() -> dict[str, frozenset]:
    return {
        field_path(cls, n): _of_annotation(spec.annotation, field_path(cls, n))
        for cls in record_paths()
        for n, spec in cls.model_fields.items()
    }


# ── What was found ────────────────────────────────────────────────────


@dataclass(frozen=True)
class Write:
    path: str
    kind: str  # one of KINDS, or make
    where: str
    function: str
    fresh: bool = False  # on a record the function is building
    op: bool = False  # by a mission op, not in place


@dataclass
class Access:
    read_at: dict[str, set[str]] = field(default_factory=dict)
    # Fields read on a record the function itself is building.
    built: set[str] = field(default_factory=set)
    writes: set[Write] = field(default_factory=set)
    save_at: set[str] = field(default_factory=set)
    unseen: set[str] = field(default_factory=set)
    # Field reads through getattr with a default: a missing field is silent.
    soft_at: set[str] = field(default_factory=set)
    # Context keys asked for by a constant name.
    context: set[str] = field(default_factory=set)

    @property
    def reads(self) -> set[str]:
        return set(self.read_at)

    @property
    def saves(self) -> int:
        return len(self.save_at)

    def read(self, path: str, where: str) -> None:
        self.read_at.setdefault(path, set()).add(where)

    def add(self, other: "Access") -> None:
        for path, where in other.read_at.items():
            self.read_at.setdefault(path, set()).update(where)
        self.built |= other.built
        self.writes |= other.writes
        self.save_at |= other.save_at
        self.unseen |= other.unseen
        self.soft_at |= other.soft_at
        self.context |= other.context


# ── Source lookup ─────────────────────────────────────────────────────


@functools.cache
def _functions_of(file: str) -> dict[int, Any]:
    """First line (as code objects count it) -> function node."""
    tree = ast.parse(Path(file).read_text(encoding="utf-8"))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.decorator_list[0] if node.decorator_list else node
            out[first.lineno] = node
    return out


@functools.cache
def _place(file: str) -> str:
    path = Path(file)
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else path.name


@functools.cache
def _is_own_file(file: str) -> bool:
    return Path(file).is_relative_to(REPO)


def _is_ours(fn: Any) -> bool:
    code = getattr(fn, "__code__", None)
    if code is None or fn.__module__.startswith("agent.effects"):
        return False
    return _is_own_file(code.co_filename)


# ── The walk ──────────────────────────────────────────────────────────


class Scanner:
    """Scans functions; what one publishes under a context key is known to
    the next (``context``), so a second pass over the same functions sees
    records that travel under keys other than ``mission``.

    ``names``: the field names a table outside the source holds, by the
    attribute the code reads them from (``getattr(mission, rule.flag)``)."""

    def __init__(self, names: dict[str, Iterable[str]] | None = None) -> None:
        self.names = {
            attribute: frozenset(Const(name) for name in held)
            for attribute, held in (names or {}).items()
        }
        self.context: dict[str, frozenset] = {
            "mission": frozenset({Rec(MissionState)}),
            "architecture": frozenset({Rec(ArchitectureState)}),
        }
        self._memo: dict[tuple, tuple[frozenset, Access]] = {}
        self._running: set[tuple] = set()

    def forget(self) -> None:
        """Before another pass: results depend on ``context``."""
        self._memo.clear()

    def scan(self, fn: Any, params: dict[str, Any] | None = None) -> Access:
        """``params``: the record type (or value set) a renderer's params
        hold, by name; for a function with typed arguments, leave it out."""
        fn = inspect.unwrap(fn)
        code = fn.__code__
        node = _functions_of(code.co_filename)[code.co_firstlineno]
        args: dict[str, frozenset] = {}
        hints = {a.arg: a.annotation for a in _arguments(node)}
        for name, note in hints.items():
            text = ast.unparse(note) if note is not None else ""
            if text == StepInput.__name__ or name == "step_input":
                args[name] = frozenset({Marker("step")})
            elif text in ("", "Any"):
                if name in _BY_NAME:
                    args[name] = _BY_NAME[name]
            elif isinstance(getattr(records, text, None), type):
                cls = getattr(records, text)
                if cls in record_paths():
                    args[name] = frozenset({Rec(cls)})
        if params is not None:
            held = tuple(
                (k, v if isinstance(v, frozenset) else frozenset({Rec(v)}))
                for k, v in sorted(params.items())
            )
            args["params"] = frozenset({Struct(held)})
            spaces = (("context", frozenset({Marker("context")})),)
            args["namespaces"] = frozenset({Struct(spaces)})
        return self.call(fn, args, 0)[1]

    def call(self, fn: Any, args: dict, depth: int) -> tuple[frozenset, Access]:
        code = fn.__code__
        node = _functions_of(code.co_filename).get(code.co_firstlineno)
        if node is None or depth > _MAX_DEPTH:
            return NOTHING, Access()
        frame = _Frame(self, node, fn.__globals__, code.co_filename, depth)
        return self.run(frame, args)

    def run(self, frame: "_Frame", args: dict) -> tuple[frozenset, Access]:
        key = (id(frame.node), tuple(sorted(args.items(), key=lambda kv: kv[0])))
        memo = frame.closure is None
        if memo and key in self._memo:
            return self._memo[key]
        if key in self._running:
            return NOTHING, Access()
        self._running.add(key)
        try:
            out = frame.walk(args)
        finally:
            self._running.discard(key)
        if memo and not self._running:
            self._memo[key] = out
        elif memo:
            self._memo.setdefault(key, out)
        return out


def _arguments(node: Any) -> list[ast.arg]:
    a = node.args
    return [*a.posonlyargs, *a.args, *a.kwonlyargs]


class _Frame:
    def __init__(self, scanner, node, module, file, depth, closure=None, name=None):
        self.scanner = scanner
        self.node = node
        self.module = module
        self.file = file
        self.depth = depth
        self.closure = closure
        self.name = name or getattr(node, "name", "<lambda>")
        self.env: dict[str, frozenset] = {}
        self.found = Access()
        self.returned: frozenset = NOTHING
        # Only a function that takes a field's name as an argument is worth
        # walking once per name.
        self.names_fields = _uses_computed_names(node)
        self.said = _said_once(node)

    def walk(self, args: dict) -> tuple[frozenset, Access]:
        for name, values in args.items():
            self.env[name] = values
        body = self.node.body
        if isinstance(self.node, ast.Lambda):
            self.returned = self.ev(body)
            return self.returned, self.found
        for _ in range(4):
            before = dict(self.env)
            for stmt in body:
                self.do(stmt)
            if self.env == before:
                break
        return self.returned, self.found

    # statements

    def do(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self.bind(node.name, frozenset({Closure(node, self, id(node))}))
        elif isinstance(node, ast.ClassDef):
            return
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            self.imports(node)
        elif isinstance(node, ast.Assign):
            values = self.ev(node.value)
            for target in node.targets:
                self.assign(target, values, node.value)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self.assign(node.target, self.ev(node.value), node.value)
        elif isinstance(node, ast.AugAssign):
            self.ev(node.value)
            self.ev(node.target)
            if not isinstance(node.target, ast.Name):
                # ``x.n += 1`` is ``x.n = x.n + 1``.
                whole = ast.BinOp(node.target, node.op, node.value)
                self.assign(node.target, NOTHING, whole)
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    self.mutate(self.ev(target.value), "remove", node)
        elif isinstance(node, ast.Return):
            if node.value is not None:
                self.returned |= self.ev(node.value)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            self.assign(node.target, self.elements(self.ev(node.iter)))
            self.block(node.body + node.orelse)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                values = self.ev(item.context_expr)
                if item.optional_vars is not None:
                    self.assign(item.optional_vars, values)
            self.block(node.body)
        else:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.expr):
                    self.ev(child)
                elif isinstance(child, ast.stmt):
                    self.do(child)
                elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
                    self.do(child)

    def block(self, body: list) -> None:
        for stmt in body:
            self.do(stmt)

    def imports(self, node: Any) -> None:
        for alias in node.names:
            try:
                if isinstance(node, ast.Import):
                    obj = importlib.import_module(alias.name.split(".")[0])
                    name = alias.asname or alias.name.split(".")[0]
                else:
                    module = importlib.import_module(node.module or "agent")
                    obj = getattr(module, alias.name, None)
                    if obj is None:
                        obj = importlib.import_module(f"{node.module}.{alias.name}")
                    name = alias.asname or alias.name
            except Exception:  # noqa: BLE001 - an optional dependency
                continue
            self.bind(name, frozenset({_live(obj)}))

    def bind(self, name: str, values: frozenset) -> None:
        self.env[name] = self.env.get(name, NOTHING) | values

    def assign(
        self, target: ast.AST, values: frozenset, given: ast.AST | None = None
    ) -> None:
        """``given``: the expression the values came from."""
        if isinstance(target, ast.Name):
            self.bind(target.id, values)
        elif isinstance(target, (ast.Tuple, ast.List)):
            pairs = given.elts if isinstance(given, (ast.Tuple, ast.List)) else []
            for i, each in enumerate(target.elts):
                picked = NOTHING
                for value in values:
                    if isinstance(value, Tup) and i < len(value.each):
                        picked |= value.each[i]
                    elif isinstance(value, Box):
                        picked |= value.of
                own = pairs[i] if len(pairs) == len(target.elts) else None
                self.assign(each, picked, own)
        elif isinstance(target, ast.Starred):
            self.assign(target.value, values)
        elif isinstance(target, ast.Attribute):
            for value in self.ev(target.value):
                if isinstance(value, Rec):
                    self.put(value, target.attr, given, target)
        elif isinstance(target, ast.Subscript):
            counted = _count_of(self.spelled(given), _last_name(target.value))
            self.mutate(self.ev(target.value), counted or "change", target)
            index = self.ev(target.slice)
            self.hold(target.value, values, [c for c in index if _is_const(c)])

    def hold(self, node: ast.AST, values: frozenset, keys: list = ()) -> None:
        """``rows[key] = goal``, ``groups[key].append(goal)``: the local name
        at the root holds the record from here on."""
        kept = frozenset(v for v in values if _held(v))
        if not kept:
            return
        if keys:
            held = frozenset({Struct(((k.value, kept),)) for k in keys})
        else:
            held = frozenset({Box(kept)})
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("setdefault", "get"):
                self.hold(node.func.value, held)
        elif isinstance(node, ast.Subscript):
            self.hold(node.value, held)
        elif isinstance(node, ast.Name):
            if not any(isinstance(v, Box) and v.origin for v in self.ev(node)):
                self.bind(node.id, held)

    # expressions

    def ev(self, node: Any) -> frozenset:
        method = getattr(self, f"ev_{type(node).__name__}", None)
        if method is not None:
            return method(node)
        out = NOTHING
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.ev(child)
        return out

    def ev_Constant(self, node):
        if isinstance(node.value, str) and node.value.isidentifier():
            return frozenset({Const(node.value)})
        return NOTHING

    def ev_Name(self, node):
        frame = self
        while frame is not None:
            if node.id in frame.env:
                return frame.env[node.id]
            frame = frame.closure
        obj = self.module.get(node.id, getattr(builtins, node.id, None))
        if inspect.ismodule(obj) or inspect.isclass(obj) or callable(obj):
            return frozenset({_live(obj)})
        if isinstance(obj, (tuple, list, frozenset, set)) and len(obj) < 60:
            if all(isinstance(x, str) for x in obj):
                return frozenset({Box(frozenset(Const(x) for x in obj))})
        if isinstance(obj, dict) and all(isinstance(x, str) for x in obj.values()):
            return frozenset({Box(frozenset(Const(x) for x in obj.values()))})
        return NOTHING

    def ev_Await(self, node):
        return self.ev(node.value)

    def ev_Starred(self, node):
        return self.ev(node.value)

    def ev_NamedExpr(self, node):
        values = self.ev(node.value)
        self.assign(node.target, values)
        return values

    def ev_BoolOp(self, node):
        each = [self.ev(v) for v in node.values]
        if isinstance(node.op, ast.And):  # a record is true: it is not the value
            return each[-1]
        return NOTHING.union(*each)

    def ev_IfExp(self, node):
        self.ev(node.test)
        return self.ev(node.body) | self.ev(node.orelse)

    def ev_BinOp(self, node):
        both = self.ev(node.left) | self.ev(node.right)
        return frozenset(Box(v.of) for v in both if isinstance(v, Box))

    def ev_List(self, node):
        return frozenset({Box(NOTHING.union(*map(self.member, node.elts)))})

    ev_Set = ev_List

    def ev_Tuple(self, node):
        return frozenset({Tup(tuple(self.member(e) for e in node.elts))})

    def member(self, node) -> frozenset:
        """What an element of a list or tuple literal adds to it."""
        starred = isinstance(node, ast.Starred)
        return self.elements(self.ev(node.value)) if starred else self.ev(node)

    def ev_Dict(self, node):
        items: dict[str, frozenset] = {}
        for key, value in zip(node.keys, node.values):
            values = self.ev(value)
            if key is None:
                for v in values:
                    if isinstance(v, Struct):
                        items.update(v.items)
                self.whole(values, node)
            else:
                self.ev(key)
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    kept = frozenset(v for v in values if not isinstance(v, Imported))
                    if kept:
                        items[key.value] = items.get(key.value, NOTHING) | kept
        return frozenset({Struct(tuple(sorted(items.items())))}) if items else NOTHING

    def _comp(self, node, element):
        own = {
            each.id
            for gen in node.generators
            for each in ast.walk(gen.target)
            if isinstance(each, ast.Name)
        }
        self.ev(node.generators[0].iter)  # outside the comprehension's scope
        outside = {name: self.env.pop(name) for name in own & self.env.keys()}
        for gen in node.generators:
            self.assign(gen.target, self.elements(self.ev(gen.iter)))
            for test in gen.ifs:
                self.ev(test)
        if isinstance(node, ast.DictComp):
            self.ev(node.key)
        out = frozenset({Box(self.ev(element))})
        for name in own:
            self.env.pop(name, None)
        self.env.update(outside)
        return out

    def ev_ListComp(self, node):
        return self._comp(node, node.elt)

    ev_SetComp = ev_GeneratorExp = ev_ListComp

    def ev_DictComp(self, node):
        return self._comp(node, node.value)

    def ev_Lambda(self, node):
        return frozenset({Closure(node, self, id(node))})

    def ev_FormattedValue(self, node):
        self.whole(self.ev(node.value), node)
        return NOTHING

    def ev_Subscript(self, node):
        values = self.ev_plain(node.value)
        index = self.ev(node.slice)
        if isinstance(node.slice, ast.Slice):
            return frozenset(Box(v.of) if isinstance(v, Box) else v for v in values)
        return self.pick(values, index, node)

    def ev_plain(self, node):
        """A value about to be indexed: ``x.model_dump()["f"]`` reads one
        field, not the record."""
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "model_dump"
        ):
            return self.ev(node.func.value)
        return self.ev(node)

    def pick(self, values, index, node) -> frozenset:
        names = [c.value for c in index if isinstance(c, Const)]
        out = NOTHING
        for value in values:
            if isinstance(value, Box):
                out |= value.of or (frozenset({value}) if value.origin else NOTHING)
            elif isinstance(value, Tup):
                out |= NOTHING.union(*value.each)
            elif isinstance(value, Struct):
                held = dict(value.items)
                out |= NOTHING.union(*(held.get(n, NOTHING) for n in names))
            elif isinstance(value, Rec):
                out |= NOTHING.union(*(self.read(value, n, node) for n in names))
            elif value == Marker("context"):
                known = self.scanner.context
                self.found.context.update(names)
                out |= NOTHING.union(*(known.get(n, NOTHING) for n in names))
        return out

    def ev_Attribute(self, node):
        out = NOTHING
        for value in self.ev(node.value):
            out |= self.attribute(value, node.attr, node)
        return out or self.scanner.names.get(node.attr, NOTHING)

    def attribute(self, value, name, node) -> frozenset:
        if isinstance(value, Rec):
            if name in ("__dict__", "model_fields_set"):
                self.whole(frozenset({value}), node)
            derived = inspect.getattr_static(value.cls, name, None)
            if isinstance(derived, property) and _is_ours(derived.fget):
                return self.enter(derived.fget, [frozenset({value})], {})
            return self.read(value, name, node)
        if isinstance(value, Made):
            derived = inspect.getattr_static(value.cls, name, None)
            if isinstance(derived, property) and _is_ours(derived.fget):
                return self.enter(derived.fget, [frozenset({value})], {})
            return dict(value.items).get(name, NOTHING)
        if value == Marker("step"):
            known = {"context": "context", "effects": "effects"}
            return frozenset({Marker(known[name])}) if name in known else NOTHING
        if value == Marker("effects"):
            return frozenset({Marker(f"effects.{name}")})
        if isinstance(value, Imported):
            obj = getattr(value.obj, name, None)
            if inspect.ismodule(obj) or inspect.isclass(obj) or callable(obj):
                return frozenset({_live(obj)})
        return NOTHING

    def put(self, rec: Rec, name: str, given: ast.AST | None, node) -> None:
        """``rec.name = given``."""
        if name in rec.cls.model_fields:
            path = field_path(rec.cls, name)
            kind = _kind_of(self.spelled(given), name, is_container(path))
            self.write(rec, name, kind, node)

    def spelled(self, given: ast.AST | None) -> ast.AST | None:
        """The expression with what its names stand for put in their place."""
        if given is None or isinstance(given, ast.Constant) or not self.said:
            return given
        return _spelled(given, self.node)

    def read(self, rec: Rec, name: str, node) -> frozenset:
        if name not in rec.cls.model_fields:
            return NOTHING
        path = field_path(rec.cls, name)
        if rec.fresh:
            self.found.built.add(path)
        else:
            self.found.read(path, self.at(node))
        note = rec.cls.model_fields[name].annotation
        return _of_annotation(note, path, rec.fresh)

    def write(self, rec: Rec, name: str, kind: str, node) -> None:
        if name in rec.cls.model_fields:
            self.wrote(field_path(rec.cls, name), kind, node, rec.fresh)

    def wrote(
        self, path: str, kind: str, node, fresh: bool = False, op: bool = False
    ) -> None:
        self.found.writes.add(Write(path, kind, self.at(node), self.name, fresh, op))

    def mutate(self, values: frozenset, kind: str, node) -> None:
        for value in values:
            if isinstance(value, Box) and value.origin:
                self.wrote(value.origin, kind, node, value.fresh)

    def whole(self, values: frozenset, node) -> None:
        """The record is turned into text or a dict: every field is read."""
        for rec, _ in _flat(values):
            path = f"{record_paths()[rec.cls]}.*"
            if rec.fresh:
                self.found.built.add(path)
            else:
                self.found.read(path, self.at(node))

    def at(self, node) -> str:
        return f"{_place(self.file)}:{getattr(node, 'lineno', 0)}"

    def elements(self, values: frozenset) -> frozenset:
        out = NOTHING
        for value in values:
            if isinstance(value, Box):
                out |= value.of
            elif isinstance(value, Tup):
                out |= NOTHING.union(*value.each)
        return out

    # calls

    def ev_Call(self, node):
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr == "load_mission":
            return frozenset({Rec(MissionState)})  # the effects' or the store's
        if isinstance(func, ast.Attribute):
            handled = self.method(node, func)
            if handled is not None:
                return handled
        args = [self.ev(a) for a in node.args]
        kwargs = {k.arg: self.ev(k.value) for k in node.keywords}
        out = NOTHING
        for target in self.ev(func):
            out |= self.invoke(target, args, kwargs, node)
        return out

    def method(self, node, func) -> frozenset | None:
        """A method of a value the walk follows; None for any other call."""
        name = func.attr
        base = self.ev_receiver(func, name)
        if Marker("step") in base and name in ("adding", "model_copy"):
            return frozenset({Marker("step")})  # for a part of the action
        boxes = [v for v in base if isinstance(v, Box)]
        recs = [v for v in base if isinstance(v, Rec)]
        plain = [v for v in base if isinstance(v, (Struct, Tup))]
        made = [v for v in base if isinstance(v, Made)]
        if name == "split" and any(map(_is_const, base)):  # "config.fleet"
            parts = {p for v in base if _is_const(v) for p in v.value.split(".")}
            return frozenset({Box(frozenset(map(Const, parts)))})
        if not (boxes or recs or plain or made or Marker("context") in base):
            return None
        args = [self.ev(a) for a in node.args]
        kwargs = {k.arg: self.ev(k.value) for k in node.keywords}
        out = NOTHING
        if name == "get":
            out |= self.pick(base, args[0] if args else NOTHING, node)
            return out | (args[1] if len(args) > 1 else NOTHING)
        for box in boxes:
            if name in _MUTATORS and box.origin:
                self.wrote(box.origin, _MUTATORS[name], node, box.fresh)
            if name in ("values", "copy"):
                out |= frozenset({Box(box.of)})
            elif name == "items":
                out |= frozenset({Box(frozenset({Tup((NOTHING, box.of))}))})
            elif name in ("pop", "setdefault"):
                out |= box.of
            if name in _APPENDS and not box.origin:
                held = args[0] if args else NOTHING
                self.hold(func.value, self.elements(held) if name == "extend" else held)
        for one in made:
            fn = inspect.getattr_static(one.cls, name, None)
            if _is_ours(fn):
                out |= self.invoke(_live(fn), [frozenset({one}), *args], kwargs, node)
        for rec in recs:
            if name in ("model_dump", "model_dump_json", "dict", "json"):
                self.whole(frozenset({rec}), node)
            elif name in ("model_copy", "copy"):
                out |= frozenset({Rec(rec.cls, True)})
                for value in kwargs.get("update", NOTHING):
                    if isinstance(value, Struct):
                        for key, _ in value.items:
                            self.write(Rec(rec.cls, True), key, "make", node)
            else:
                fn = inspect.getattr_static(rec.cls, name, None)
                fn = getattr(fn, "__func__", fn)
                if _is_ours(fn):
                    out |= self.invoke(
                        _live(fn), [frozenset({rec}), *args], kwargs, node
                    )
        return out

    def ev_receiver(self, func, name) -> frozenset:
        """``x.f.append(...)`` writes ``f`` and does not read it."""
        inner = func.value
        if name not in _MUTATORS or not isinstance(inner, ast.Attribute):
            return self.ev_plain(inner)
        before = {k: set(v) for k, v in self.found.read_at.items()}
        out = self.ev(inner)
        for value in self.ev(inner.value):
            if isinstance(value, Rec) and inner.attr in value.cls.model_fields:
                path = field_path(value.cls, inner.attr)
                if path in before:
                    self.found.read_at[path] = before[path]
                else:
                    self.found.read_at.pop(path, None)
        return out

    def invoke(self, target, args, kwargs, node) -> frozenset:
        if isinstance(target, Marker):
            return self.effect(target.name, args, kwargs, node)
        if isinstance(target, Closure):
            return self.enter_local(target, args, kwargs)
        if not isinstance(target, Imported):
            return NOTHING
        obj = target.obj
        name = getattr(obj, "__name__", "")
        if inspect.isclass(obj):
            return self.construct(obj, args, kwargs, node)
        if name == "getattr" and obj is getattr:
            return self.computed(args, node)
        if obj is setattr:
            return self.computed_set(args, node)
        if (
            name == "model_validate"
            and getattr(obj, "__self__", None) in record_paths()
        ):
            given = frozenset(v for a in args for v in a if isinstance(v, Rec))
            return given or frozenset({Rec(obj.__self__, True)})
        if callable(obj) and _is_ours(inspect.unwrap(obj)):
            return self.enter(inspect.unwrap(obj), args, kwargs)
        given = [*args, *kwargs.values()]
        self.callbacks(given, args)
        if name in _PICK:
            out = NOTHING.union(*args) if name != "next" else NOTHING
            return self.elements(args[0] if args else NOTHING) | frozenset(
                v for v in (*out, *(args[1] if len(args) > 1 else ())) if _held(v)
            )
        if name in _PASS or name == "chain":
            return self.copied(args)
        if name in ("deepcopy", "copy"):
            return frozenset(Rec(r.cls, True) for a in args for r, _ in _flat(a))
        if name in _WHOLE:
            self.whole(NOTHING.union(*given), node)
            return self.copied(args) if name == "dict" else NOTHING
        if name not in _HARMLESS and name != "hasattr":
            for rec, _ in _flat(NOTHING.union(*given)):
                if not rec.fresh:
                    who = f"{getattr(obj, '__module__', '')}.{name}"
                    self.lost(f"{rec.cls.__name__} passed to {who}", node)
        return NOTHING

    def copied(self, args) -> frozenset:
        out = NOTHING
        for value in args[-1] if args else NOTHING:
            if isinstance(value, Box):
                out |= {Box(value.of)}
            elif isinstance(value, (Struct, Marker, Tup)):
                out |= {value}
        return out

    def callbacks(self, given, args) -> None:
        """A function handed to sorted(key=...), gather(...) and the like."""
        items = NOTHING.union(*(self.elements(a) for a in args), NOTHING)
        for values in given:
            for value in values:
                if isinstance(value, Closure):
                    self.enter_local(value, [items], {})

    def enter(self, fn, args, kwargs) -> frozenset:
        code = fn.__code__
        node = _functions_of(code.co_filename).get(code.co_firstlineno)
        if node is None:
            return NOTHING
        if inspect.ismethod(fn):  # a classmethod: its class is the first argument
            args = [frozenset({_live(fn.__self__)}), *args]
        bound = self.bound(node, args, kwargs)
        out, found = self.scanner.call(fn, bound, self.depth + 1)
        self.found.add(found)
        return out or _made_by(fn)

    def enter_local(self, target: Closure, args, kwargs) -> frozenset:
        if self.depth > _MAX_DEPTH:
            return NOTHING
        home = target.frame
        frame = _Frame(
            self.scanner, target.node, home.module, home.file, self.depth + 1, home
        )
        out, found = self.scanner.run(frame, self.bound(target.node, args, kwargs))
        self.found.add(found)
        return out

    def bound(self, node, args, kwargs) -> dict[str, frozenset]:
        named = [a.arg for a in (*node.args.posonlyargs, *node.args.args)]
        given = {}
        defaults = node.args.defaults
        for name, default in zip(named[len(named) - len(defaults) :], defaults):
            if isinstance(default, ast.Name):  # def f(x, _goal=goal)
                given[name] = self.ev(default)
        given.update(zip(named, args))
        for key, values in kwargs.items():
            if key is not None:
                given[key] = values
        keep_names = _uses_computed_names(node)
        out = {}
        for name, values in given.items():
            kept = frozenset(
                v for v in values if keep_names or not isinstance(v, Const)
            )
            if kept:
                out[name] = kept
        return out

    def construct(self, cls, args, kwargs, node) -> frozenset:
        name = cls.__name__
        if cls in record_paths():
            rec = Rec(cls, True)
            for key in kwargs:
                if key:
                    self.write(rec, key, "make", node)
                else:  # GoalRecord(**reply)
                    self.wrote(f"{record_paths()[cls]}.*", "make", node, True)
            return frozenset({rec})
        if name in _OPS and cls.__module__ == records.__name__:
            changed, kind = _OPS[name]
            self.wrote(f"mission.{changed}", kind, node, op=True)
        elif name in _NAMED_OPS and cls.__module__ == records.__name__:
            keyword, kind = _NAMED_OPS[name]
            value = next((k.value for k in node.keywords if k.arg == "value"), None)
            keys = [v for v in kwargs.get(keyword, NOTHING)]
            for key in keys:
                if isinstance(key, Const):
                    path = f"mission.{key.value}"
                    does = kind or _kind_of(value, key.value, is_container(path))
                    self.wrote(path, does, node, op=True)
            if not keys:
                self.lost(f"{name} on a computed field", node)
        elif cls is StepInput:  # an action that runs others itself
            return frozenset({Marker("step")})
        elif name == "StepOutput":
            for value in kwargs.get("context_updates", NOTHING):
                if isinstance(value, Struct):
                    self.publish(value)
        elif name in _WHOLE:
            self.whole(NOTHING.union(*args), node)
            return self.copied(args)
        elif name in _PASS or name in _PICK:
            self.callbacks([*args, *kwargs.values()], args)
            return self.copied(args)
        elif name == "enumerate":
            items = self.elements(args[0] if args else NOTHING)
            return frozenset({Box(frozenset({Tup((NOTHING, items))}))})
        elif name == "zip":
            pair = Tup(tuple(self.elements(a) for a in args))
            return frozenset({Box(frozenset({pair}))})
        elif _is_our_class(cls):
            names = [*getattr(cls, "__dataclass_fields__", ())]
            given = {**dict(zip(names, args)), **kwargs}
            held = {k: frozenset(filter(_held, v)) for k, v in given.items() if k}
            items = tuple(sorted((k, v) for k, v in held.items() if v))
            return frozenset({Made(cls, items)})
        return NOTHING

    def publish(self, updates: Struct) -> None:
        known = self.scanner.context
        for key, values in updates.items:
            kept = frozenset(v for v in values if _held(v))
            if kept:
                known[key] = known.get(key, NOTHING) | kept

    def computed(self, args, node) -> frozenset:
        """``getattr(x, name, default)``."""
        if len(args) < 2:
            return NOTHING
        names = [v.value for v in args[1] if isinstance(v, Const)]
        out = args[2] if len(args) > 2 else NOTHING
        for value in args[0]:
            for name in names:
                out |= self.attribute(value, name, node)
                if isinstance(value, Rec) and len(args) > 2:
                    self.found.soft_at.add(self.at(node))
            if isinstance(value, Rec) and not names:
                self.lost(f"getattr({value.cls.__name__}, a computed name)", node)
        return out

    def computed_set(self, args, node) -> frozenset:
        names = [v.value for v in args[1] if isinstance(v, Const)]
        given = node.args[2] if len(node.args) > 2 else None
        for value in args[0]:
            if isinstance(value, Rec):
                for name in names:
                    self.put(value, name, given, node)
                if not names:
                    self.lost(f"setattr({value.cls.__name__}, a computed name)", node)
        return NOTHING

    def effect(self, name, args, kwargs, node) -> frozenset:
        method = name.partition(".")[2]
        if method == "load_mission":
            return frozenset({Rec(MissionState)})
        if method == "save_mission":
            self.found.save_at.add(self.at(node))
        elif method == "push_note":
            self.wrote("mission.notes", "append", node, op=True)
        elif method == "archive_overflow":
            return self.enter(archive_mission_overflow, [NOTHING, *args], kwargs)
        elif method == "mission_apply":
            return frozenset({Rec(MissionState)})
        return NOTHING

    def lost(self, why: str, node) -> None:
        self.found.unseen.add(f"{self.at(node)} {why}")


def _held(value: Any) -> bool:
    """Whether a value may lead to a record."""
    if isinstance(value, Box):
        return bool(value.origin) or any(map(_held, value.of))
    if isinstance(value, Tup):
        return any(_held(v) for each in value.each for v in each)
    if isinstance(value, (Struct, Made)):
        return any(_held(v) for _, each in value.items for v in each)
    return isinstance(value, Rec)


def _made_by(fn: Any) -> frozenset:
    """What a function that hands on no record says it returns, when that is a
    class of ours."""
    note = fn.__annotations__.get("return")
    cls = fn.__globals__.get(note) if isinstance(note, str) else note
    return frozenset({Made(cls)}) if _is_our_class(cls) else NOTHING


def _is_our_class(cls: Any) -> bool:
    """A class of this repository that is no mission record."""
    if not inspect.isclass(cls) or cls in record_paths():
        return False
    return _is_own_file(getattr(sys.modules.get(cls.__module__), "__file__", "") or "/")


def _is_const(value: Any) -> bool:
    return isinstance(value, Const)


# ── What a write does ─────────────────────────────────────────────────


def _last_name(node: ast.AST) -> str:
    """The field ``goal.reports`` or ``getattr(goal, "reports")`` names."""
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "getattr" and len(node.args) > 1:
            return str(getattr(node.args[1], "value", ""))
    return ""


@functools.cache
def _said_once(node: Any) -> dict[str, ast.AST]:
    """The local names a function gives a value to once, and the value; not one
    that starts empty and is filled."""
    said: dict[str, list[ast.AST]] = {}
    for each in ast.walk(node):
        if isinstance(each, ast.Assign) and len(each.targets) == 1:
            if isinstance(each.targets[0], ast.Name):
                said.setdefault(each.targets[0].id, []).append(each.value)
        elif isinstance(each, (ast.AugAssign, ast.For)):
            for name in ast.walk(each.target):
                if isinstance(name, ast.Name):
                    said.setdefault(name.id, []).extend([each, each])
    return {
        name: values[0]
        for name, values in said.items()
        if len(values) == 1 and not _is_empty(values[0])
    }


@functools.cache
def _spelled(given: ast.AST, function: Any) -> ast.AST:
    return _Spelling(_said_once(function)).visit(copy.deepcopy(given))


class _Spelling(ast.NodeTransformer):
    def __init__(self, said: dict[str, ast.AST]) -> None:
        self.said = said

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return self.said.get(node.id, node)


def _mentions(node: ast.AST, name: str) -> bool:
    return any(_last_name(each) == name for each in ast.walk(node))


def _count_of(given: ast.AST | None, name: str) -> str:
    """Whether an expression is the field plus or minus something."""
    for each in ast.walk(given) if given is not None else ():
        if isinstance(each, ast.BinOp) and _mentions(each.left, name):
            if isinstance(each.op, ast.Add) and not _is_list(each.right):
                return "raise"
            if isinstance(each.op, ast.Sub):
                return "lower"
    return ""


def _is_list(node: ast.AST) -> bool:
    return isinstance(node, (ast.List, ast.ListComp, ast.Tuple))


def _is_empty(node: ast.AST | None) -> bool:
    if isinstance(node, ast.Constant):
        return not node.value
    if isinstance(node, (ast.List, ast.Tuple)):
        return not node.elts
    if isinstance(node, ast.Dict):
        return not node.keys
    called = isinstance(node, ast.Call) and not node.args and not node.keywords
    return called and ast.unparse(node.func) in ("list", "dict", "set")


def _kind_of(given: ast.AST | None, name: str, container: bool) -> str:
    """One of KINDS, for a field ``name`` that is given this expression."""
    if _is_empty(given):
        return "clear"
    if not container:
        return _count_of(given, name) or "set"
    if given is None or not _mentions(given, name):
        return "replace"
    first = given.elts[0] if _is_list(given) and getattr(given, "elts", 0) else None
    if isinstance(first, ast.Starred) and _mentions(first, name):
        return "append"
    if isinstance(given, ast.BinOp) and isinstance(given.op, ast.Add):
        return "append" if _mentions(given.left, name) else "replace"
    taken = isinstance(given, ast.Subscript) and isinstance(given.slice, ast.Slice)
    if isinstance(given, ast.ListComp):  # [c for c in goal.checks if ...]
        over = given.generators[0]
        kept = ast.unparse(given.elt) == ast.unparse(over.target)
        taken = kept and bool(over.ifs) and _mentions(over.iter, name)
    return "remove" if taken else "replace"


@functools.cache
def _uses_computed_names(node: Any) -> bool:
    """Whether the function reads or sets a field whose name it is given."""
    for each in ast.walk(node):
        if isinstance(each, ast.Call) and isinstance(each.func, ast.Name):
            if each.func.id in ("getattr", "setattr") and len(each.args) > 1:
                if not isinstance(each.args[1], ast.Constant):
                    return True
    return False
