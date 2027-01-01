"""What context updates an action can return, read from its source.

An abstract walk of one action function: dict and StepOutput values are
tracked through assignments, branches, loops, `**` merges, in-place writes
and calls into other functions of agent/ (a helper that builds the output, or
one that adds a key to a dict it is handed). The answer is one ``Output`` per
return path the walk can tell apart, each with the keys that path always
returns, those it may return, and the expressions it could not read
(``opaque``). Loose where it must be: `may` can only be too wide where a
branch is infeasible, and `must` too narrow.

A key is returned when its value is there: ``None`` is an absent key
(agent/runtime.py holds a step to that). The walk knows a value that may be
None from a literal, a ``.get`` without a default, an ``X | None`` annotation or
record field, and from the tests the code makes on it. What the runtime
guarantees rules branches out: the effects are there, and so is a context key
the step lists as required.
"""

from __future__ import annotations

import ast
import builtins
import functools
import importlib
import inspect
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import NoneType
from typing import Any, Callable, get_args

from agent.persistence.models import ArchitectureState, MissionState

AGENT_DIR = Path(__file__).resolve().parent
_MAX_DEPTH = 9
_MAX_ALTERNATIVES = 60


class _Unknown:
    """A value the walk does not track."""

    def __repr__(self) -> str:
        return "?"


UNKNOWN = _Unknown()


@dataclass(frozen=True)
class Known:
    """What is known of a value the walk does not track: that it may be None
    (``there`` False), that it is not, or that it is also true. ``record``: the
    class of a record of the mission, whose fields say which may be None."""

    there: bool
    true: bool = False
    record: Any = None


NULLABLE = Known(False)
THERE = Known(True)


@dataclass(frozen=True)
class Keys:
    """A dict: the keys it always has, may have, and what hid the rest.
    ``values`` holds the constant values known for a key."""

    must: frozenset[str] = frozenset()
    may: frozenset[str] = frozenset()
    opaque: frozenset[str] = frozenset()
    values: tuple[tuple[str, Any], ...] = ()

    def with_key(self, key: str, value: Any = UNKNOWN, sure: bool = True) -> "Keys":
        values = {k: v for k, v in self.values if k != key}
        if sure and _is_constant(value):
            values[key] = value
        here = sure and value is not None and not _may_be_none(value)
        return Keys(
            self.must | {key} if here else self.must - {key},
            self.may | {key},
            self.opaque,
            tuple(sorted(values.items())),
        )

    def without(self, key: str) -> "Keys":
        return Keys(
            self.must - {key},
            self.may - {key},
            self.opaque,
            tuple((k, v) for k, v in self.values if k != key),
        )

    def hidden(self, why: str) -> "Keys":
        return replace(self, opaque=self.opaque | {why})

    def merged(self, other: "Keys") -> "Keys":
        """``{**self, **other}``."""
        values = {k: v for k, v in self.values if k not in other.may}
        values.update(other.values)
        return Keys(
            self.must | other.must,
            self.may | other.may,
            self.opaque | other.opaque,
            tuple(sorted(values.items())),
        )

    def joined(self, other: "Keys") -> "Keys":
        """Either of the two."""
        return Keys(
            self.must & other.must,
            self.may | other.may,
            self.opaque | other.opaque,
            tuple(kv for kv in self.values if kv in other.values),
        )


@dataclass(frozen=True)
class Output:
    """One StepOutput: where it is built, its context updates, its result."""

    where: str
    updates: Keys = field(default_factory=Keys)
    result: Keys = field(default_factory=Keys)
    failed: bool = False  # it states a ``failure``

    @property
    def cleared(self) -> frozenset[str]:
        """Keys it returns as None: an earlier value does not survive it."""
        return frozenset(k for k, v in self.updates.values if v is None)


@dataclass(frozen=True)
class OneReturn:
    """A StepOutput that is one of several."""

    each: tuple[Output, ...]


@dataclass(frozen=True)
class Items:
    """A tuple/list literal: one value per element."""

    each: tuple[Any, ...]


@dataclass(frozen=True)
class OneOf:
    """One of these constants (a loop variable over a literal)."""

    each: tuple[Any, ...]


@dataclass(frozen=True)
class Local:
    """A function defined inside the function being walked."""

    node: Any
    fn: Any = field(compare=False)


@dataclass(frozen=True)
class Live:
    """A Python object held by a local name (a function-level import)."""

    obj: Any


@dataclass(frozen=True)
class Partial:
    """``functools.partial(target, ...)``, kept as the call it will be."""

    call: Any


@dataclass(frozen=True)
class StepGiven:
    """The action's ``step_input``: its params, the keys the step lists
    (``step_input.publishes(key)``; None when no step is given), and the context
    keys it requires."""

    params: Keys
    listed: frozenset[str] | None = None
    required: frozenset[str] = frozenset()
    context: frozenset[str] | None = None  # every context key the step lists


@dataclass(frozen=True)
class ContextKeys:
    """``step_input.context``."""

    required: frozenset[str]

    def get(self, key: Any) -> Any:
        if key not in self.required:
            return NULLABLE
        record = _RECORDS.get(key)
        return Known(True, record is not None, record)


#: The context keys that hold a record of the mission, never an empty one.
_RECORDS = {"mission": MissionState, "architecture": ArchitectureState}


def _may_be_none(value: Any) -> bool:
    return isinstance(value, Known) and not value.there


def _is_constant(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool, int, float))


def _join(a: Any, b: Any) -> Any:
    if a is b or (type(a) is type(b) and a == b):
        return a
    if isinstance(a, Keys) and isinstance(b, Keys):
        return a.joined(b)
    if isinstance(a, OneReturn) and isinstance(b, OneReturn):
        return _outputs(a.each + b.each)
    # `out = None` before the branch that fills it.
    for x, y in ((a, b), (b, a)):
        if x is None and isinstance(y, (OneReturn, Keys)):
            return y
    if a is None or b is None or _may_be_none(a) or _may_be_none(b):
        return NULLABLE
    if isinstance(a, Items) and isinstance(b, Items) and len(a.each) == len(b.each):
        return Items(tuple(_join(x, y) for x, y in zip(a.each, b.each)))
    return UNKNOWN


def _outputs(each: tuple[Output, ...]) -> OneReturn:
    unique = tuple(dict.fromkeys(each))
    if len(unique) > _MAX_ALTERNATIVES:
        raise RecursionError("too many return paths to tell apart")
    return OneReturn(unique)


def _join_env(a: dict | None, b: dict | None) -> dict | None:
    """None is an environment nothing reaches (after return/raise)."""
    if a is None or b is None:
        return b if a is None else a
    out = {}
    for name in a.keys() | b.keys():
        if name in a and name in b:
            out[name] = _join(a[name], b[name])
        else:
            out[name] = a.get(name, b.get(name))
    return out


@functools.lru_cache(maxsize=None)
def _tree(path: str) -> ast.Module:
    return ast.parse(Path(path).read_text())


def _function_node(fn: Callable) -> Any:
    code = fn.__code__
    for node in ast.walk(_tree(code.co_filename)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            if node.name == code.co_name and first <= code.co_firstlineno <= (
                node.end_lineno or node.lineno
            ):
                return node
    return None


def _in_agent(fn: Any) -> bool:
    code = getattr(fn, "__code__", None)
    if code is None:
        return False
    path = Path(code.co_filename)
    return path.is_absolute() and path.is_relative_to(AGENT_DIR)


class _ReturnWalk:
    """One function body. ``env`` maps local names to abstract values."""

    def __init__(self, fn: Any, node: Any, trail: tuple, seen: dict):
        self.fn = fn
        self.node = node
        self.trail = trail
        self.seen = seen
        self.returns: list[tuple[Any, dict]] = []
        # For each open loop, where its breaks and its continues leave from.
        self.loops: list[tuple[list[dict], list[dict]]] = []
        self.file = Path(fn.__code__.co_filename)

    # ── names ────────────────────────────────────────────────────────

    def _outer(self, name: str) -> Any:
        """A name that is not local: closure cell, module global, builtin."""
        fn = self.fn
        if fn.__closure__ and name in fn.__code__.co_freevars:
            try:
                return fn.__closure__[fn.__code__.co_freevars.index(name)].cell_contents
            except ValueError:
                return UNKNOWN
        if name in fn.__globals__:
            return fn.__globals__[name]
        return getattr(builtins, name, UNKNOWN)

    @staticmethod
    def _abstract(value: Any) -> Any:
        """A live Python object as an abstract value."""
        if _is_constant(value) or isinstance(
            value,
            (Keys, OneReturn, Items, OneOf, Local, Live, Partial, StepGiven, Known),
        ):
            return value
        if isinstance(value, dict):
            keys = Keys()
            for k, v in value.items():
                keys = (
                    keys.with_key(k, v) if isinstance(k, str) else keys.hidden(repr(k))
                )
            return keys
        if isinstance(value, (tuple, list, set, frozenset)) and all(
            _is_constant(v) for v in value
        ):
            return Items(tuple(value))
        if inspect.isfunction(value) or inspect.ismodule(value):
            return Live(value)
        return UNKNOWN

    def _live(self, expr: ast.expr, env: dict) -> Any:
        """The Python object a dotted name denotes, or UNKNOWN."""
        if isinstance(expr, ast.Name):
            if expr.id in env:
                held = env[expr.id]
                if isinstance(held, Live):
                    return held.obj
                return held if isinstance(held, (Local, Partial)) else UNKNOWN
            return self._outer(expr.id)
        if isinstance(expr, ast.Attribute):
            base = self._live(expr.value, env)
            return UNKNOWN if base is UNKNOWN else getattr(base, expr.attr, UNKNOWN)
        return UNKNOWN

    # ── expressions ──────────────────────────────────────────────────

    def value(self, expr: ast.expr | None, env: dict) -> Any:
        if expr is None:
            return None
        method = getattr(self, f"_x_{type(expr).__name__}", None)
        return method(expr, env) if method else self._other(expr, env)

    def _other(self, expr: ast.expr, env: dict) -> Any:
        return UNKNOWN

    def _x_Constant(self, expr, env):
        return expr.value

    def _x_Await(self, expr, env):
        return self.value(expr.value, env)

    def _x_Name(self, expr, env):
        if expr.id in env:
            return env[expr.id]
        return self._abstract(self._outer(expr.id))

    def _x_Tuple(self, expr, env):
        return Items(tuple(self.value(e, env) for e in expr.elts))

    _x_List = _x_Tuple
    _x_Set = _x_Tuple

    def _keys(self, expr: ast.expr, env: dict) -> Keys:
        """``expr`` read as a dict; opaque when it cannot be."""
        value = self.value(expr, env)
        if isinstance(value, Keys):
            return value
        if value is None:
            return Keys()
        return Keys(opaque=frozenset({f"{self.file.name}: {ast.unparse(expr)[:90]}"}))

    def _put(self, keys: Keys, key: ast.expr, value: Any, env: dict) -> Keys:
        """``keys[key] = value``."""
        k = self.value(key, env)
        if isinstance(k, str):
            return keys.with_key(k, value)
        if isinstance(k, OneOf):
            # A loop over a literal sets every one of them, one per turn.
            for name in k.each:
                keys = keys.with_key(str(name))
            return keys
        return keys.hidden(f"{self.file.name}: key {ast.unparse(key)[:60]}")

    def _x_Dict(self, expr, env):
        keys = Keys()
        for k, v in zip(expr.keys, expr.values):
            if k is None:
                keys = keys.merged(self._keys(v, env))
            else:
                keys = self._put(keys, k, self.value(v, env), env)
        return keys

    def _x_DictComp(self, expr, env):
        gen = expr.generators[0]
        if len(gen.ifs) == 1:
            # {k: v for ... if step_input.publishes(k)}: what the step lists.
            listed = self._listed(gen.ifs[0], env)
            if isinstance(listed, frozenset):
                keys = Keys()
                for name in sorted(listed):
                    keys = keys.with_key(name, sure=False)
                return keys
        source = self.value(gen.iter, env)
        if len(expr.generators) == 1 and isinstance(source, Items):
            if isinstance(gen.target, ast.Name) and all(
                isinstance(v, str) for v in source.each
            ):
                inner = {**env, gen.target.id: OneOf(source.each)}
                keys = self._put(Keys(), expr.key, UNKNOWN, inner)
                return replace(keys, must=frozenset()) if gen.ifs else keys
        # {k: v for k, v in d.items() if ...}: some of d's keys.
        if (
            isinstance(gen.iter, ast.Call)
            and isinstance(gen.iter.func, ast.Attribute)
            and gen.iter.func.attr == "items"
        ):
            base = self.value(gen.iter.func.value, env)
            if isinstance(base, Keys) and isinstance(gen.target, ast.Tuple):
                if ast.dump(expr.key) == ast.dump(gen.target.elts[0]).replace(
                    "Store()", "Load()"
                ):
                    return replace(base, must=frozenset()) if gen.ifs else base
        return Keys(opaque=frozenset({f"{self.file.name}: {ast.unparse(expr)[:90]}"}))

    def _listed(self, test: ast.expr, env: dict) -> Any:
        """``step_input.publishes("key")`` or ``declares("key")``: whether the
        step lists the key; None when ``test`` is neither."""
        if not (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Attribute)
            and test.func.attr in ("publishes", "declares")
        ):
            return None
        step, key = self.value(test.func.value, env), self.value(test.args[0], env)
        if test.func.attr == "declares":
            if not isinstance(step, StepGiven) or step.context is None:
                return None
            return key in step.context if isinstance(key, str) else None
        if not isinstance(step, StepGiven) or step.listed is None:
            return None
        return key in step.listed if isinstance(key, str) else step.listed

    def _x_IfExp(self, expr, env):
        listed = self._listed(expr.test, env)
        decided = listed if isinstance(listed, bool) else self._decided(expr.test, env)
        if decided is not None:
            return self.value(expr.body if decided else expr.orelse, env)
        return _join(
            self.value(expr.body, self._assumed(expr.test, True, env)),
            self.value(expr.orelse, self._assumed(expr.test, False, env)),
        )

    def _x_BoolOp(self, expr, env):
        values = [self.value(v, env) for v in expr.values]
        if isinstance(expr.op, ast.Or) and values[-1] == Keys():
            values = values[:-1]  # `x or {}`: x, or as empty as x
        if isinstance(expr.op, ast.Or):
            while len(values) > 1 and _is_constant(values[0]) and not values[0]:
                values = values[1:]
            if _is_constant(values[0]) and values[0]:
                return values[0]
            # Every operand but the last is taken only when it is true.
            values = [THERE if _may_be_none(v) else v for v in values[:-1]] + [
                values[-1]
            ]
        out = values[0]
        for v in values[1:]:
            out = _join(out, v)
        return out

    def _x_BinOp(self, expr, env):
        if isinstance(expr.op, ast.BitOr):
            left, right = self.value(expr.left, env), self.value(expr.right, env)
            if isinstance(left, Keys) and isinstance(right, Keys):
                return left.merged(right)
        return UNKNOWN

    def _x_NamedExpr(self, expr, env):
        env[expr.target.id] = self.value(expr.value, env)
        return env[expr.target.id]

    def _x_Subscript(self, expr, env):
        base = self.value(expr.value, env)
        index = self.value(expr.slice, env)
        if isinstance(base, ContextKeys):
            held = base.get(index)
            return held if held.there else THERE  # a missing one raises
        if isinstance(base, Items) and isinstance(index, int):
            if -len(base.each) <= index < len(base.each):
                return base.each[index]
        return UNKNOWN

    def _x_Attribute(self, expr, env):
        base = self.value(expr.value, env)
        if isinstance(base, OneReturn) and expr.attr in ("context_updates", "result"):
            attr = "updates" if expr.attr == "context_updates" else "result"
            each = [getattr(o, attr) for o in base.each]
            return functools.reduce(Keys.joined, each)
        if isinstance(base, StepGiven):
            if expr.attr == "context":
                return ContextKeys(base.required)
            if expr.attr == "effects":
                return Known(True, True)
            return base.params if expr.attr == "params" else UNKNOWN
        if isinstance(base, Known) and base.record is not None:
            return _field(base.record, expr.attr)
        return self._abstract(self._live(expr, env))

    def _x_Call(self, expr, env):
        func = expr.func
        kwargs = {k.arg: k.value for k in expr.keywords if k.arg}
        if isinstance(func, ast.Name) and func.id == "StepOutput":
            return self._step_output(expr, kwargs, env)
        if ast.unparse(func) == "StepOutput.failed":
            return self._step_output(
                expr, {**kwargs, "failure": ast.Constant("a failure")}, env
            )
        if isinstance(func, ast.Name) and func.id == "dict":
            keys = self._keys(expr.args[0], env) if expr.args else Keys()
            for k in expr.keywords:
                if k.arg is None:
                    keys = keys.merged(self._keys(k.value, env))
                else:
                    keys = keys.with_key(k.arg, self.value(k.value, env))
            return keys
        if isinstance(func, ast.Name) and func.id == "str" and len(expr.args) == 1:
            held = self.value(expr.args[0], env)
            return held if isinstance(held, str) else UNKNOWN
        if isinstance(func, ast.Attribute):
            done, value = self._method(expr, func, kwargs, env)
            if done:
                return value
        target = self._live(func, env)
        if target is UNKNOWN:
            return UNKNOWN
        if target is functools.partial and expr.args:
            return Partial(expr)
        if isinstance(target, Partial):
            bound = target.call
            given = {k.arg for k in expr.keywords}
            full = ast.Call(
                bound.args[0],
                bound.args[1:] + expr.args,
                [k for k in bound.keywords if k.arg not in given] + expr.keywords,
            )
            return self._x_Call(ast.copy_location(full, expr), env)
        if getattr(target, "__name__", "") in ("deepcopy", "copy") and expr.args:
            return self.value(expr.args[0], env)
        return self._call(target, expr, env)

    def _step_output(self, expr, kwargs, env) -> OneReturn:
        def part(name: str) -> Keys:
            return self._keys(kwargs[name], env) if name in kwargs else Keys()

        updates = part("context_updates")
        result = part("result")
        for k in expr.keywords:
            if k.arg is None:
                updates = updates.hidden(f"{self.file.name}: **{ast.unparse(k.value)}")
        where = f"{self.file.name}:{expr.lineno}"
        why = self.value(kwargs.get("failure"), env)
        each = []
        if why is None or _may_be_none(why):
            each.append(Output(where, updates, result))
        if why is not None:
            each.append(Output(where, updates, result, failed=True))
        return OneReturn(tuple(each))

    def _method(self, expr, func, kwargs, env) -> tuple[bool, Any]:
        """A method of a tracked value: (handled, its value)."""
        base = self.value(func.value, env)
        if isinstance(base, OneReturn) and func.attr == "model_copy":
            update = kwargs.get("update")
            changed = {}
            if isinstance(update, ast.Dict):
                for k, v in zip(update.keys, update.values):
                    if isinstance(k, ast.Constant):
                        changed[k.value] = self._keys(v, env)
            each = tuple(
                replace(
                    o,
                    updates=changed.get("context_updates", o.updates),
                    result=changed.get("result", o.result),
                )
                for o in base.each
            )
            return True, _outputs(each)
        if isinstance(base, str) and func.attr in ("strip", "lower") and not expr.args:
            return True, getattr(base, func.attr)()
        if func.attr == "get" and expr.args and not isinstance(base, Keys):
            # A dict the walk does not track, or the step's context.
            key = self.value(expr.args[0], env)
            held = base.get(key) if isinstance(base, ContextKeys) else NULLABLE
            if held.there or not expr.args[1:]:
                return True, held
            return True, _join(THERE, self.value(expr.args[1], env))
        if not isinstance(base, Keys):
            return False, UNKNOWN
        if func.attr == "copy":
            return True, base
        if func.attr == "get" and expr.args:
            key = self.value(expr.args[0], env)
            if not isinstance(key, str) or key in base.may or base.opaque:
                return True, dict(base.values).get(key, UNKNOWN)
            return True, self.value(expr.args[1], env) if expr.args[1:] else None
        if func.attr == "update":
            for a in expr.args:
                base = base.merged(self._keys(a, env))
            for k in expr.keywords:
                if k.arg is None:
                    base = base.merged(self._keys(k.value, env))
                else:
                    base = base.with_key(k.arg, self.value(k.value, env))
        elif func.attr == "setdefault" and expr.args:
            base = self._put(base, expr.args[0], UNKNOWN, env)
        elif func.attr == "pop" and expr.args:
            key = self.value(expr.args[0], env)
            if isinstance(key, str):
                base = base.without(key)
        else:
            return False, UNKNOWN
        self._mutate(func.value, base, env)
        return True, UNKNOWN

    # ── calls into agent/ ────────────────────────────────────────────

    def _call(self, target: Any, expr: ast.Call, env: dict) -> Any:
        while isinstance(target, functools.partial):
            target = target.func
        target = inspect.unwrap(target) if callable(target) else target
        if isinstance(target, Local):
            node, fn, closure = target.node, target.fn, dict(env)
        elif _in_agent(target) and inspect.isfunction(target):
            node, fn, closure = _function_node(target), target, {}
        else:
            return UNKNOWN
        if node is None:
            return UNKNOWN
        bound, given = self._bind(node, expr, env)
        tracked = [
            v
            for v in bound.values()
            if isinstance(
                v, (Keys, OneReturn, Items, Local, Partial, StepGiven, ContextKeys)
            )
        ]
        source = ast.unparse(node)
        unread = NULLABLE if _returns_none(node) else UNKNOWN
        if not (
            tracked
            or isinstance(target, Local)
            or "StepOutput" in source
            or "return {" in source
            or "dict[" in source
        ):
            return unread
        if len(self.trail) >= _MAX_DEPTH or node in self.trail:
            return unread
        memo = (fn.__code__, node.lineno, repr(sorted(bound.items(), key=str)))
        if isinstance(target, Local) or memo not in self.seen:
            walk = _ReturnWalk(fn, node, self.trail + (node,), self.seen)
            walk.run({**closure, **bound})
            self.seen[memo] = walk.returns
        returns = self.seen[memo]
        if not returns:
            return unread
        value, after = returns[0]
        for v, e in returns[1:]:
            value, after = _join(value, v), _join_env(after, e)
        # A dict handed over is the caller's own: keep what the callee added.
        for param, arg in given.items():
            if isinstance(bound[param], (Keys, OneReturn)) and param in after:
                self._mutate(arg, after[param], env)
        if isinstance(target, Local):
            for name in env.keys() & after.keys() - bound.keys():
                env[name] = after[name]
        return value

    def _bind(self, node, expr, env) -> tuple[dict, dict[str, ast.expr]]:
        """(parameter -> value, parameter -> the argument expression)."""
        args = node.args
        names = [a.arg for a in args.posonlyargs + args.args]
        bound: dict[str, Any] = {}
        for name, default in zip(
            names[len(names) - len(args.defaults) :], args.defaults
        ):
            bound[name] = self.value(default, {})
        for a, default in zip(args.kwonlyargs, args.kw_defaults):
            bound[a.arg] = self.value(default, {}) if default else UNKNOWN
        for name in names:
            bound.setdefault(name, UNKNOWN)
        given = {
            n: a for n, a in zip(names, expr.args) if not isinstance(a, ast.Starred)
        }
        extra = Keys()
        for k in expr.keywords:
            if k.arg in bound:
                given[k.arg] = k.value
            elif k.arg:
                extra = extra.with_key(k.arg, self.value(k.value, env))
            else:
                spread = self._keys(k.value, env)
                for name in spread.may & bound.keys():
                    bound[name] = dict(spread.values).get(name, UNKNOWN)
                    spread = spread.without(name)
                extra = extra.merged(spread)
        if args.kwarg:
            bound[args.kwarg.arg] = extra
        for name, arg in given.items():
            bound[name] = self.value(arg, env)
        return bound, given

    # ── statements ───────────────────────────────────────────────────

    def run(self, env: dict) -> None:
        end = self.block(self.node.body, env)
        if end is not None:
            self.returns.append((None, end))

    def block(self, body: list[ast.stmt], env: dict | None) -> dict | None:
        for stmt in body:
            if env is None:
                return None
            method = getattr(self, f"_s_{type(stmt).__name__}", None)
            if method:
                env = method(stmt, env)
        return env

    def _mutate(self, target: ast.expr, value: Any, env: dict) -> None:
        """An in-place write: a name for an output's updates writes into it."""
        self._store(target, value, env)
        if isinstance(target, ast.Name):
            named = env.get(f"@{target.id}")
            if isinstance(named, ast.expr):
                self._store(named, value, env)

    @staticmethod
    def _alias(target: ast.expr, expr: ast.expr, env: dict) -> None:
        """Remember ``name = out.context_updates`` (or ``... or {}``)."""
        if not isinstance(target, ast.Name):
            return
        if isinstance(expr, ast.BoolOp):
            expr = expr.values[0]
        env.pop(f"@{target.id}", None)
        if isinstance(expr, ast.Attribute) and expr.attr == "context_updates":
            env[f"@{target.id}"] = expr

    def _store(self, target: ast.expr, value: Any, env: dict) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            each = value.each if isinstance(value, Items) else ()
            for i, t in enumerate(target.elts):
                self._store(t, each[i] if i < len(each) else UNKNOWN, env)
        elif isinstance(target, ast.Subscript):
            base = self.value(target.value, env)
            if isinstance(base, Keys):
                self._mutate(
                    target.value, self._put(base, target.slice, value, env), env
                )
        elif isinstance(target, ast.Attribute):
            base = self.value(target.value, env)
            if isinstance(base, OneReturn) and isinstance(value, Keys):
                part = {"context_updates": "updates", "result": "result"}.get(
                    target.attr
                )
                if part:
                    each = tuple(replace(o, **{part: value}) for o in base.each)
                    self._store(target.value, _outputs(each), env)

    def _s_Return(self, stmt, env):
        self.returns.append((self.value(stmt.value, env), env))
        return None

    def _s_Raise(self, stmt, env):
        return None

    def _s_Assign(self, stmt, env):
        value = self.value(stmt.value, env)
        for target in stmt.targets:
            self._store(target, value, env)
            self._alias(target, stmt.value, env)
        return env

    def _s_AnnAssign(self, stmt, env):
        if stmt.value is not None:
            self._store(stmt.target, self.value(stmt.value, env), env)
        return env

    def _s_AugAssign(self, stmt, env):
        value = UNKNOWN
        if isinstance(stmt.op, ast.BitOr):
            left, right = self.value(stmt.target, env), self.value(stmt.value, env)
            if isinstance(left, Keys) and isinstance(right, Keys):
                value = left.merged(right)
        self._store(stmt.target, value, env)
        return env

    def _s_Expr(self, stmt, env):
        self.value(stmt.value, env)
        return env

    def _decided(self, test: ast.expr, env: dict) -> bool | None:
        """Whether ``test`` is true, where what is known decides it: a string or
        a flag the step's params chose, a value the runtime guarantees."""
        if isinstance(test, ast.BoolOp):
            stop = isinstance(test.op, ast.Or)
            each = [self._decided(v, env) for v in test.values]
            if stop in each:
                return stop
            return None if None in each else not stop
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            held = self._decided(test.operand, env)
            return None if held is None else not held
        if isinstance(test, (ast.Name, ast.Attribute, ast.Call)):
            held = self.value(test, env)
            if isinstance(held, Known):
                return True if held.true else None
            if isinstance(test, ast.Name) and isinstance(held, (str, bool, type(None))):
                return bool(held)
            return (
                held if isinstance(held, bool) and isinstance(test, ast.Call) else None
            )
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return None
        op, other = test.ops[0], test.comparators[0]
        if not isinstance(other, ast.Constant):
            return None
        held = self.value(test.left, env)
        if other.value is None and isinstance(op, (ast.Is, ast.IsNot)):
            if held is None:
                return isinstance(op, ast.Is)
            if isinstance(held, Known) and held.there:
                return isinstance(op, ast.IsNot)
            return None
        if (
            isinstance(test.left, ast.Name)
            and isinstance(held, str)
            and isinstance(op, (ast.Eq, ast.NotEq))
        ):
            return (held == other.value) is isinstance(op, ast.Eq)
        return None

    def _assumed(self, test: ast.expr, holds: bool, env: dict) -> dict:
        """``env`` where ``test`` came out as ``holds``: a name tested for a
        value has one."""
        env = dict(env)
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return self._assumed(test.operand, not holds, env)
        if isinstance(test, ast.BoolOp):
            if holds is isinstance(test.op, ast.And):
                for v in test.values:
                    env = self._assumed(v, holds, env)
            return env
        name, there = test, holds
        if isinstance(test, ast.Compare) and len(test.ops) == 1:
            other = test.comparators[0]
            if not (isinstance(other, ast.Constant) and other.value is None):
                return env
            name = test.left
            there = holds is isinstance(test.ops[0], ast.IsNot)
        if isinstance(name, ast.NamedExpr):
            name = name.target
        if there and isinstance(name, ast.Name) and _may_be_none(env.get(name.id)):
            env[name.id] = THERE
        return env

    def _s_If(self, stmt, env):
        self.value(stmt.test, env)
        listed = self._listed(stmt.test, env)
        decided = listed if isinstance(listed, bool) else self._decided(stmt.test, env)
        if decided is not None:
            return self.block(stmt.body if decided else stmt.orelse, env)
        return _join_env(
            self.block(stmt.body, self._assumed(stmt.test, True, env)),
            self.block(stmt.orelse, self._assumed(stmt.test, False, env)),
        )

    def _s_For(self, stmt, env):
        source = self.value(stmt.iter, env)
        literal = (
            isinstance(source, Items)
            and source.each
            and isinstance(stmt.target, ast.Name)
            and all(isinstance(v, str) for v in source.each)
        )
        inner = dict(env)
        self._store(stmt.target, OneOf(source.each) if literal else UNKNOWN, inner)
        after, left = self._loop(stmt.body, inner)
        if not literal:
            after = _join_env(dict(env), after)
        return _join_env(self.block(stmt.orelse, after), left)

    def _loop(self, body: list[ast.stmt], env: dict) -> tuple[dict | None, dict | None]:
        """The environment after the loop's turns (a second turn sees what the
        first left), and the one a ``break`` leaves with."""
        self.loops.append(([], []))
        after = self._turn(body, env)
        if after is not None:
            after = _join_env(after, self._turn(body, dict(after)))
        breaks, _ = self.loops.pop()
        return after, functools.reduce(_join_env, breaks, None)

    def _turn(self, body: list[ast.stmt], env: dict) -> dict | None:
        after = self.block(body, env)
        _, skips = self.loops[-1]
        after = functools.reduce(_join_env, skips, after)
        skips.clear()
        return after

    def _s_Break(self, stmt, env):
        self.loops[-1][0].append(env)
        return None

    def _s_Continue(self, stmt, env):
        self.loops[-1][1].append(env)
        return None

    _s_AsyncFor = _s_For

    def _s_While(self, stmt, env):
        self.value(stmt.test, env)
        endless = isinstance(stmt.test, ast.Constant) and bool(stmt.test.value)
        after, left = self._loop(stmt.body, self._assumed(stmt.test, True, env))
        if endless:
            return left
        return _join_env(self.block(stmt.orelse, _join_env(dict(env), after)), left)

    def _s_With(self, stmt, env):
        for item in stmt.items:
            if item.optional_vars is not None:
                self._store(item.optional_vars, UNKNOWN, env)
        return self.block(stmt.body, env)

    _s_AsyncWith = _s_With

    def _s_Try(self, stmt, env):
        before = dict(env)
        after = self.block(stmt.body, dict(env))
        caught = _join_env(before, dict(after) if after is not None else None)
        if after is not None:
            after = self.block(stmt.orelse, after)
        for handler in stmt.handlers:
            after = _join_env(after, self.block(handler.body, dict(caught or {})))
        return self.block(stmt.finalbody, after) if after is not None else None

    def _s_Match(self, stmt, env):
        after: dict | None = dict(env)
        for case in stmt.cases:
            after = _join_env(after, self.block(case.body, dict(env)))
        return after

    def _s_ImportFrom(self, stmt, env):
        module = importlib.import_module(stmt.module)
        for alias in stmt.names:
            obj = getattr(module, alias.name, UNKNOWN)
            env[alias.asname or alias.name] = self._abstract(obj)
        return env

    def _s_FunctionDef(self, stmt, env):
        env[stmt.name] = Local(stmt, self.fn)
        return env

    _s_AsyncFunctionDef = _s_FunctionDef


def params_of(step_params: dict) -> Keys:
    """A step's declared params: literals by value, a $ref as unknown."""
    keys = Keys()
    for name, value in step_params.items():
        keys = keys.with_key(name, value if _is_constant(value) else UNKNOWN)
    return keys


def _returns_none(node: Any) -> bool:
    """Whether a function's annotation says it may return None."""
    return node.returns is not None and "None" in ast.unparse(node.returns)


def _field(record: Any, name: str) -> Any:
    """A record's field: whether it may be None, by its annotation."""
    spec = record.model_fields.get(name)
    if spec is None:
        return UNKNOWN
    return NULLABLE if NoneType in get_args(spec.annotation) else THERE


def action_outputs(
    fn: Callable,
    step_params: dict | None = None,
    listed: frozenset[str] | None = None,
    required: frozenset[str] = frozenset(),
    context: frozenset[str] | None = None,
) -> list[Output]:
    """Every output ``fn`` (an action) can return on a step with these params,
    these listed output keys and these required context keys; one whose updates
    are opaque stands for a return the walk could not follow. Without params,
    every read of one is unknown."""
    fn = inspect.unwrap(fn)
    node = _function_node(fn)
    params = [a.arg for a in node.args.args]
    walk = _ReturnWalk(fn, node, (node,), {})
    given = (
        Keys(opaque=frozenset({"params"}))
        if step_params is None
        else params_of(step_params)
    )
    walk.run({params[0]: StepGiven(given, listed, required, context)})
    found: list[Output] = []
    for value, _ in walk.returns:
        if isinstance(value, OneReturn):
            found.extend(value.each)
        else:
            lost = Keys(opaque=frozenset({f"{walk.file.name}: return not followed"}))
            found.append(Output(f"{walk.file.name}:{node.lineno}", lost, lost))
    return list(dict.fromkeys(found))
