"""What context updates an action can return, read from its source.

An abstract walk of one action function: dict and StepOutput values are
tracked through assignments, branches, loops, `**` merges, in-place writes
and calls into other functions of agent/ (a helper that builds the output, or
one that adds a key to a dict it is handed). The answer is one ``Output`` per
return path the walk can tell apart, each with the keys that path always
returns, those it may return, and the expressions it could not read
(``opaque``). Loose where it must be: `may` can only be too wide where a
branch is infeasible, and `must` too narrow.
"""

from __future__ import annotations

import ast
import builtins
import functools
import importlib
import inspect
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

AGENT_DIR = Path(__file__).resolve().parents[2] / "agent"
_MAX_DEPTH = 9
_MAX_ALTERNATIVES = 60


class _Unknown:
    """A value the walk does not track."""

    def __repr__(self) -> str:
        return "?"


UNKNOWN = _Unknown()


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
        return Keys(
            self.must | {key} if sure else self.must,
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


@dataclass(frozen=True)
class Outputs:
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
class StepParams:
    """The action's ``step_input``: its params, and the keys the step lists
    (``step_input.publishes(key)``); None when no step is given."""

    params: Keys
    listed: frozenset[str] | None = None


def _is_constant(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool, int, float))


def _join(a: Any, b: Any) -> Any:
    if a is b or (type(a) is type(b) and a == b):
        return a
    if isinstance(a, Keys) and isinstance(b, Keys):
        return a.joined(b)
    if isinstance(a, Outputs) and isinstance(b, Outputs):
        return _outputs(a.each + b.each)
    # `out = None` before the branch that fills it.
    for x, y in ((a, b), (b, a)):
        if x is None and isinstance(y, (Outputs, Keys)):
            return y
    if isinstance(a, Items) and isinstance(b, Items) and len(a.each) == len(b.each):
        return Items(tuple(_join(x, y) for x, y in zip(a.each, b.each)))
    return UNKNOWN


def _outputs(each: tuple[Output, ...]) -> Outputs:
    unique = tuple(dict.fromkeys(each))
    if len(unique) > _MAX_ALTERNATIVES:
        raise RecursionError("too many return paths to tell apart")
    return Outputs(unique)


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


class _Walk:
    """One function body. ``env`` maps local names to abstract values."""

    def __init__(self, fn: Any, node: Any, trail: tuple, seen: dict):
        self.fn = fn
        self.node = node
        self.trail = trail
        self.seen = seen
        self.returns: list[tuple[Any, dict]] = []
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
            value, (Keys, Outputs, Items, OneOf, Local, Live, Partial, StepParams)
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
        """``step_input.publishes("key")``: whether the step lists the key;
        None when ``test`` is not that."""
        if not (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Attribute)
            and test.func.attr == "publishes"
        ):
            return None
        step, key = self.value(test.func.value, env), self.value(test.args[0], env)
        if not isinstance(step, StepParams) or step.listed is None:
            return None
        return key in step.listed if isinstance(key, str) else step.listed

    def _x_IfExp(self, expr, env):
        listed = self._listed(expr.test, env)
        decided = listed if isinstance(listed, bool) else self._decided(expr.test, env)
        if decided is not None:
            return self.value(expr.body if decided else expr.orelse, env)
        return _join(self.value(expr.body, env), self.value(expr.orelse, env))

    def _x_BoolOp(self, expr, env):
        values = [self.value(v, env) for v in expr.values]
        if isinstance(expr.op, ast.Or) and values[-1] == Keys():
            values = values[:-1]  # `x or {}`: x, or as empty as x
        if isinstance(expr.op, ast.Or):
            while len(values) > 1 and _is_constant(values[0]) and not values[0]:
                values = values[1:]
            if _is_constant(values[0]) and values[0]:
                return values[0]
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
        if isinstance(base, Items) and isinstance(index, int):
            if -len(base.each) <= index < len(base.each):
                return base.each[index]
        return UNKNOWN

    def _x_Attribute(self, expr, env):
        base = self.value(expr.value, env)
        if isinstance(base, Outputs) and expr.attr in ("context_updates", "result"):
            attr = "updates" if expr.attr == "context_updates" else "result"
            each = [getattr(o, attr) for o in base.each]
            return functools.reduce(Keys.joined, each)
        if isinstance(base, StepParams):
            return base.params if expr.attr == "params" else UNKNOWN
        return self._abstract(self._live(expr, env))

    def _x_Call(self, expr, env):
        func = expr.func
        kwargs = {k.arg: k.value for k in expr.keywords if k.arg}
        if isinstance(func, ast.Name) and func.id == "StepOutput":
            return self._step_output(expr, kwargs, env)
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

    def _step_output(self, expr, kwargs, env) -> Outputs:
        def part(name: str) -> Keys:
            return self._keys(kwargs[name], env) if name in kwargs else Keys()

        updates = part("context_updates")
        result = part("result")
        for k in expr.keywords:
            if k.arg is None:
                updates = updates.hidden(f"{self.file.name}: **{ast.unparse(k.value)}")
        return Outputs((Output(f"{self.file.name}:{expr.lineno}", updates, result),))

    def _method(self, expr, func, kwargs, env) -> tuple[bool, Any]:
        """A method of a tracked value: (handled, its value)."""
        base = self.value(func.value, env)
        if isinstance(base, Outputs) and func.attr == "model_copy":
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
            if isinstance(v, (Keys, Outputs, Items, Local, Partial, StepParams))
        ]
        source = ast.unparse(node)
        if not (
            tracked
            or isinstance(target, Local)
            or "StepOutput" in source
            or "return {" in source
            or "dict[" in source
        ):
            return UNKNOWN
        if len(self.trail) >= _MAX_DEPTH or node in self.trail:
            return UNKNOWN
        memo = (fn.__code__, node.lineno, repr(sorted(bound.items(), key=str)))
        if isinstance(target, Local) or memo not in self.seen:
            walk = _Walk(fn, node, self.trail + (node,), self.seen)
            walk.run({**closure, **bound})
            self.seen[memo] = walk.returns
        returns = self.seen[memo]
        if not returns:
            return UNKNOWN
        value, after = returns[0]
        for v, e in returns[1:]:
            value, after = _join(value, v), _join_env(after, e)
        # A dict handed over is the caller's own: keep what the callee added.
        for param, arg in given.items():
            if isinstance(bound[param], (Keys, Outputs)) and param in after:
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
            if isinstance(base, Outputs) and isinstance(value, Keys):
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
        """``name == "literal"``, or ``name`` alone, where the local name holds
        a known string (a mode the step's params chose), and a flag among the
        params; None when it is not decided."""
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            return (
                False
                if any(self._decided(v, env) is False for v in test.values)
                else None
            )
        if isinstance(test, ast.Name) and isinstance(env.get(test.id), str):
            return bool(env[test.id])
        if isinstance(test, ast.Call):
            held = self.value(test, env)
            return held if isinstance(held, bool) else None
        if not (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and isinstance(env.get(test.left.id), str)
            and isinstance(test.ops[0], (ast.Eq, ast.NotEq))
            and isinstance(test.comparators[0], ast.Constant)
        ):
            return None
        same = env[test.left.id] == test.comparators[0].value
        return same if isinstance(test.ops[0], ast.Eq) else not same

    def _s_If(self, stmt, env):
        self.value(stmt.test, env)
        decided = self._decided(stmt.test, env)
        if decided is not None:
            return self.block(stmt.body if decided else stmt.orelse, env)
        return _join_env(
            self.block(stmt.body, dict(env)), self.block(stmt.orelse, dict(env))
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
        after = self.block(stmt.body, inner)
        if after is not None:  # a second turn sees what the first left
            after = _join_env(after, self.block(stmt.body, dict(after)))
        if not literal:
            after = _join_env(dict(env), after)
        return self.block(stmt.orelse, after)

    _s_AsyncFor = _s_For

    def _s_While(self, stmt, env):
        self.value(stmt.test, env)
        after = self.block(stmt.body, dict(env))
        if after is not None:
            after = _join_env(after, self.block(stmt.body, dict(after)))
        return self.block(stmt.orelse, _join_env(dict(env), after))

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


def action_outputs(
    fn: Callable,
    step_params: dict | None = None,
    listed: frozenset[str] | None = None,
) -> list[Output]:
    """Every output ``fn`` (an action) can return on a step with these params
    and these listed output keys;
    one whose updates are opaque stands for a return the walk could not
    follow. Without params, every read of one is unknown."""
    fn = inspect.unwrap(fn)
    node = _function_node(fn)
    params = [a.arg for a in node.args.args]
    walk = _Walk(fn, node, (node,), {})
    given = (
        Keys(opaque=frozenset({"params"}))
        if step_params is None
        else params_of(step_params)
    )
    walk.run({params[0]: StepParams(given, listed)})
    found: list[Output] = []
    for value, _ in walk.returns:
        if isinstance(value, Outputs):
            found.extend(value.each)
        else:
            lost = Keys(opaque=frozenset({f"{walk.file.name}: return not followed"}))
            found.append(Output(f"{walk.file.name}:{node.lineno}", lost, lost))
    return list(dict.fromkeys(found))
