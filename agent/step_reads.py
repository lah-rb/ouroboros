"""What an action's code asks its step for, read from the source.

A step's context refuses a key the step does not declare, and its params
refuse one the step does not state and the code does not default; the inputs
refuse one the flow does not declare (agent/step_view.py). That refusal comes when the line runs. This walk finds
the same lines before anything runs, for every step that uses the action:
``ouroboros.py lint-flows`` reports them (agent/flow_lint.py
check_step_reads).

The walk follows the step input, its context, params and inputs through names,
helpers and nested functions, and settles a key held in a name, in a literal
loop or in a step param. A read behind ``step_input.declares("key")``, or
behind ``step_input.takes("key")`` for an input, is asked for, not assumed, and
is left out. So is a branch a step's own literal params
rule out. What it cannot settle (a key taken from data at run time) it does
not report: the refusal at run time still stands.
"""

from __future__ import annotations

import ast
import functools
import importlib
import inspect
import textwrap
from dataclasses import dataclass, field
from types import FunctionType, ModuleType
from typing import Any, Iterator

CONTEXT = "context"
PARAM = "param"
INPUT = "input"

_STEP = object()  # the StepInput itself
_RECONTEXTED = object()  # a copy of it with a context of its own
_REINPUTTED = object()  # a copy of it with more inputs
_CONTEXT = object()
_PARAMS = object()
_INPUTS = object()
_UNKNOWN = object()
_PARTS = {"context": _CONTEXT, "params": _PARAMS, "inputs": _INPUTS}
_COPIES = ("model_copy", "adding", "adding_inputs")
_KINDS = {_CONTEXT: CONTEXT, _PARAMS: PARAM, _INPUTS: INPUT}
# What a copy has of its own is not asked of the step.
_OWN = {_RECONTEXTED: "context", _REINPUTTED: "inputs"}
_ASKS = {"declares": CONTEXT, "takes": INPUT}


@dataclass(frozen=True)
class Read:
    kind: str  # CONTEXT | PARAM | INPUT
    key: str
    where: str  # file:line


@dataclass
class _Scope:
    module: ModuleType
    names: dict[str, Any]
    line: int  # of the function's first line in its file
    # (kind, key) pairs declares() and takes() have confirmed here
    asked: frozenset[tuple[str, str]] = frozenset()

    def inner(self, **names: Any) -> "_Scope":
        return _Scope(self.module, {**self.names, **names}, self.line, self.asked)

    def confirmed(self, keys: set[tuple[str, str]]) -> "_Scope":
        return _Scope(self.module, self.names, self.line, self.asked | keys)


@functools.lru_cache(maxsize=None)
def _source(fn: FunctionType) -> tuple[ast.AST, int]:
    lines, first = inspect.getsourcelines(fn)
    return ast.parse(textwrap.dedent("".join(lines))).body[0], first


@dataclass
class _Walk:
    """One action under one step's params."""

    params: dict[str, Any]
    reads: set[Read] = field(default_factory=set)
    _done: set = field(default_factory=set)

    # ── values ────────────────────────────────────────────────────────

    def value(self, node: ast.AST | None, scope: _Scope) -> Any:
        """What an expression is, as far as the source says: one of the
        step's own objects, a constant, a function, or _UNKNOWN."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            items = [self.value(e, scope) for e in node.elts]
            return _UNKNOWN if any(i is _UNKNOWN for i in items) else tuple(items)
        if isinstance(node, ast.Name):
            if node.id in scope.names:
                return scope.names[node.id]
            return getattr(scope.module, node.id, _UNKNOWN)
        if isinstance(node, ast.Attribute):
            owner = self.value(node.value, scope)
            if owner is _STEP:
                return _PARTS.get(node.attr, _UNKNOWN)
            if _is_copy(owner):
                own = _OWN[owner] == node.attr
                return _UNKNOWN if own else _PARTS.get(node.attr, _UNKNOWN)
            if isinstance(owner, ModuleType):
                return getattr(owner, node.attr, _UNKNOWN)
            return _UNKNOWN
        if isinstance(node, ast.BoolOp):
            values = [self.value(v, scope) for v in node.values]
            if isinstance(node.op, ast.Or) and _is_part(values[0]):
                return values[0]  # `step_input.params or {}`
            if any(v is _UNKNOWN or _is_part(v) for v in values):
                return self._decided(node.op, values)
            out = values[0]
            for v in values[1:]:
                out = (out or v) if isinstance(node.op, ast.Or) else (out and v)
            return out
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            held = self.value(node.operand, scope)
            return _UNKNOWN if held is _UNKNOWN or _is_part(held) else not held
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left = self.value(node.left, scope)
            right = self.value(node.comparators[0], scope)
            if any(v is _UNKNOWN or _is_part(v) for v in (left, right)):
                return _UNKNOWN
            if isinstance(node.ops[0], (ast.Eq, ast.Is)):
                return left == right
            if isinstance(node.ops[0], (ast.NotEq, ast.IsNot)):
                return left != right
            return _UNKNOWN
        if isinstance(node, ast.Call):
            return self._call_value(node, scope)
        return _UNKNOWN

    @staticmethod
    def _decided(op: ast.boolop, values: list[Any]) -> Any:
        """`False and ?` is False and `True or ?` is True."""
        known = [v for v in values if v is not _UNKNOWN and not _is_part(v)]
        if isinstance(op, ast.And) and any(not v for v in known):
            return False
        if isinstance(op, ast.Or) and any(v for v in known):
            return True
        return _UNKNOWN

    def _call_value(self, node: ast.Call, scope: _Scope) -> Any:
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "get" and node.args:
            if self.value(f.value, scope) is _PARAMS:
                key = self.value(node.args[0], scope)
                if not isinstance(key, str):
                    return _UNKNOWN
                if key in self.params:
                    held = self.params[key]
                    return _UNKNOWN if _computed(held) else held
                if len(node.args) > 1:
                    return self.value(node.args[1], scope)
                return None
        if isinstance(f, ast.Attribute) and f.attr in _COPIES:
            # A copy of the step input, or its context with keys added.
            owner = self.value(f.value, scope)
            if owner is _STEP and f.attr == "adding_inputs":
                return _REINPUTTED
            given = {
                k.value
                for word in node.keywords
                if isinstance(word.value, ast.Dict)
                for k in word.value.keys
                if isinstance(k, ast.Constant)
            }
            if owner is _STEP and f.attr == "model_copy" and "context" in given:
                return _RECONTEXTED
            return owner if _is_part(owner) else _UNKNOWN
        if isinstance(f, ast.Name) and f.id == "getattr" and len(node.args) > 1:
            if self.value(node.args[0], scope) is _STEP:
                return _PARTS.get(self.value(node.args[1], scope), _UNKNOWN)
            return _UNKNOWN
        if isinstance(f, ast.Name) and f.id in ("bool", "str", "dict") and node.args:
            held = self.value(node.args[0], scope)
            if held is _UNKNOWN or _is_part(held):
                return held if f.id == "dict" and _is_part(held) else _UNKNOWN
            return bool(held) if f.id == "bool" else _UNKNOWN
        return _UNKNOWN

    # ── reads ─────────────────────────────────────────────────────────

    def _book(self, part: Any, key: Any, line: int, scope: _Scope) -> None:
        keys = key if isinstance(key, tuple) else (key,)
        for k in keys:
            kind = _KINDS[part]
            if isinstance(k, str) and (kind, k) not in scope.asked:
                file = (scope.module.__name__).replace(".", "/") + ".py"
                self.reads.add(Read(kind, k, f"{file}:{scope.line + line - 1}"))

    def expr(self, node: ast.AST | None, scope: _Scope) -> None:
        """Book the reads in an expression."""
        if node is None:
            return
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
            for v in node.values:
                self.expr(v, scope)
                if self.value(v, scope) is not _UNKNOWN and not self.value(v, scope):
                    return
                scope = scope.confirmed(self._asks(v, scope))
            return
        if isinstance(node, ast.IfExp):
            self.expr(node.test, scope)
            held = self.value(node.test, scope)
            if held is _UNKNOWN or _is_part(held) or held:
                self.expr(node.body, scope.confirmed(self._asks(node.test, scope)))
            if held is _UNKNOWN or not held:
                self.expr(node.orelse, scope)
            return
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            for gen in node.generators:
                self.expr(gen.iter, scope)
                scope = self._looped(gen.target, gen.iter, scope)
                for test in gen.ifs:
                    self.expr(test, scope)
                    scope = scope.confirmed(self._asks(test, scope))
            if isinstance(node, ast.DictComp):
                self.expr(node.key, scope)
                self.expr(node.value, scope)
            else:
                self.expr(node.elt, scope)
            return
        if isinstance(node, ast.Lambda):
            names = {a.arg: _UNKNOWN for a in node.args.args}
            self.expr(node.body, scope.inner(**names))
            return
        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
            part = self.value(node.value, scope)
            if _holds_keys(part):
                self._book(part, self.value(node.slice, scope), node.lineno, scope)
        if isinstance(node, ast.Compare) and isinstance(
            node.ops[0], (ast.In, ast.NotIn)
        ):
            part = self.value(node.comparators[0], scope)
            if part is _CONTEXT or part is _INPUTS:
                self._book(part, self.value(node.left, scope), node.lineno, scope)
        if isinstance(node, ast.Call):
            self._call(node, scope)
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.expr, ast.keyword)):
                self.expr(child, scope)

    def _call(self, node: ast.Call, scope: _Scope) -> None:
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "get" and node.args:
            part = self.value(f.value, scope)
            if _holds_keys(part) and (part is not _PARAMS or len(node.args) == 1):
                self._book(part, self.value(node.args[0], scope), node.lineno, scope)
            return
        held = self.value(f, scope)
        for target in held if isinstance(held, tuple) else (held,):
            if not isinstance(target, FunctionType):
                continue
            if not target.__module__.startswith("agent."):
                continue
            given = [self.value(a, scope) for a in node.args]
            named = {k.arg: self.value(k.value, scope) for k in node.keywords if k.arg}
            if any(_is_part(v) for v in (*given, *named.values())):
                self.function(target, given, named, scope.asked)

    def _asks(self, test: ast.AST, scope: _Scope) -> set[tuple[str, str]]:
        """What ``step_input.declares(...)`` and ``takes(...)`` confirm when
        ``test`` is true."""
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            return set().union(*(self._asks(v, scope) for v in test.values))
        if (
            isinstance(test, ast.Call)
            and isinstance(test.func, ast.Attribute)
            and test.func.attr in _ASKS
            and self.value(test.func.value, scope) is _STEP
        ):
            key = self.value(test.args[0], scope)
            keys = key if isinstance(key, tuple) else (key,)
            return {(_ASKS[test.func.attr], k) for k in keys if isinstance(k, str)}
        return set()

    # ── statements ────────────────────────────────────────────────────

    def _looped(self, target: ast.AST, over: ast.AST, scope: _Scope) -> _Scope:
        held = self.value(over, scope)
        if isinstance(target, ast.Name):
            return scope.inner(
                **{target.id: held if isinstance(held, tuple) else _UNKNOWN}
            )
        names = {n.id: _UNKNOWN for n in ast.walk(target) if isinstance(n, ast.Name)}
        if isinstance(target, ast.Tuple) and isinstance(held, tuple):
            for i, part in enumerate(target.elts):
                if isinstance(part, ast.Name) and all(
                    isinstance(row, tuple) and len(row) > i for row in held
                ):
                    names[part.id] = tuple(row[i] for row in held)
        return scope.inner(**names)

    def body(self, stmts: list[ast.stmt], scope: _Scope) -> tuple[_Scope, bool]:
        """Walk statements; returns the scope after them, and whether they
        leave the function or the loop."""
        for s in stmts:
            if isinstance(s, (ast.Import, ast.ImportFrom)):
                scope = scope.inner(**_imported(s, scope.module))
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names = {a.arg: _UNKNOWN for a in _arguments(s)}
                self.body(s.body, scope.inner(**names))
                scope = scope.inner(**{s.name: _UNKNOWN})
            elif isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                self.expr(s.value, scope)
                targets = s.targets if isinstance(s, ast.Assign) else [s.target]
                held = self.value(s.value, scope) if s.value else _UNKNOWN
                if isinstance(s, ast.AugAssign):
                    held = _UNKNOWN
                for t in targets:
                    if isinstance(t, ast.Name):
                        scope = scope.inner(**{t.id: held})
                    else:
                        names = [
                            n.id
                            for n in ast.walk(t)
                            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                        ]
                        scope = scope.inner(**dict.fromkeys(names, _UNKNOWN))
                        self.expr(t, scope)
            elif isinstance(s, ast.If):
                self.expr(s.test, scope)
                held = self.value(s.test, scope)
                open_ = held is _UNKNOWN or _is_part(held)
                left = right = False
                inside = outside = scope
                if open_ or held:
                    asked = self._asks(s.test, scope)
                    inside, left = self.body(s.body, scope.confirmed(asked))
                if open_ or not held:
                    denied = set()
                    if isinstance(s.test, ast.UnaryOp) and isinstance(
                        s.test.op, ast.Not
                    ):
                        denied = self._asks(s.test.operand, scope)
                    outside, right = self.body(s.orelse, scope.confirmed(denied))
                if not open_:
                    scope, gone = (inside, left) if held else (outside, right)
                    if gone:
                        return scope, True
                elif left and right:
                    return scope, True
                elif left:
                    scope = outside
                elif right:
                    scope = inside
                else:
                    scope = _merged(inside, outside, scope)
            elif isinstance(s, (ast.For, ast.AsyncFor)):
                self.expr(s.iter, scope)
                after, _ = self.body(s.body, self._looped(s.target, s.iter, scope))
                scope = _merged(after, scope, scope)
                scope, _ = self.body(s.orelse, scope)
            elif isinstance(s, ast.While):
                self.expr(s.test, scope)
                after, _ = self.body(s.body, scope)
                scope = _merged(after, scope, scope)
            elif isinstance(s, (ast.With, ast.AsyncWith)):
                for item in s.items:
                    self.expr(item.context_expr, scope)
                scope, gone = self.body(s.body, scope)
                if gone:
                    return scope, True
            elif isinstance(s, ast.Try):
                before = scope
                scope, gone = self.body(s.body, scope)
                for h in s.handlers:
                    self.body(h.body, before)
                if not gone:
                    scope, gone = self.body(s.orelse, scope)
                self.body(s.finalbody, before)
                scope = _merged(scope, before, before)
            else:
                for child in ast.iter_child_nodes(s):
                    if isinstance(child, ast.expr):
                        self.expr(child, scope)
                if isinstance(s, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
                    return scope, True
        return scope, False

    def function(
        self,
        fn: FunctionType,
        given: list,
        named: dict,
        asked: frozenset[tuple[str, str]],
    ) -> None:
        at = (
            fn,
            tuple(map(_hashable, given)),
            tuple(sorted((k, _hashable(v)) for k, v in named.items())),
            asked,
        )
        if at in self._done:
            return
        self._done.add(at)
        try:
            node, first = _source(fn)
        except (OSError, TypeError, SyntaxError):
            return
        module = importlib.import_module(fn.__module__)
        names = [a.arg for a in _arguments(node)]
        bound: dict[str, Any] = dict.fromkeys(names, _UNKNOWN)
        for name, default in _defaults(node):
            if isinstance(default, ast.Constant):
                bound[name] = default.value
        bound.update(zip(names, given))
        bound.update(named)
        self.body(node.body, _Scope(module, bound, first, asked))


def _is_part(value: Any) -> bool:
    return value is _STEP or _is_copy(value) or _holds_keys(value)


def _is_copy(value: Any) -> bool:
    return any(value is copy for copy in _OWN)


def _holds_keys(value: Any) -> bool:
    return any(value is part for part in _KINDS)


def _computed(value: Any) -> bool:
    """A step param whose value is known only when the step runs."""
    return isinstance(value, dict) or isinstance(value, list)


def _hashable(value: Any) -> Any:
    try:
        hash(value)
    except TypeError:
        return id(value)
    return value


def _merged(a: _Scope, b: _Scope, base: _Scope) -> _Scope:
    """After a branch: a name both sides agree on keeps its value."""
    names = {}
    for n in {*a.names, *b.names}:
        one, other = a.names.get(n, _UNKNOWN), b.names.get(n, _UNKNOWN)
        names[n] = one if one is other else _UNKNOWN
    for n in names:
        # A part of the step stays one if either side left it so.
        for side in (a, b):
            if _is_part(side.names.get(n)):
                names[n] = side.names[n]
    return _Scope(base.module, names, base.line, a.asked & b.asked)


def _arguments(node: Any) -> list[ast.arg]:
    a = node.args
    return [*a.posonlyargs, *a.args, *a.kwonlyargs]


def _defaults(node: Any) -> Iterator[tuple[str, ast.expr]]:
    a = node.args
    plain = [*a.posonlyargs, *a.args]
    yield from (
        (p.arg, d) for p, d in zip(plain[-len(a.defaults) :], a.defaults) if a.defaults
    )
    yield from ((p.arg, d) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d)


def _imported(node: ast.Import | ast.ImportFrom, module: ModuleType) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for alias in node.names:
        name = alias.asname or alias.name.split(".")[0]
        out[name] = _UNKNOWN
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            if node.module.split(".")[0] == "agent":
                source = importlib.import_module(node.module)
                held = getattr(source, alias.name, None)
                if held is None:
                    held = importlib.import_module(f"{node.module}.{alias.name}")
                out[name] = held
    return out


def reads_of(action: FunctionType, params: dict[str, Any]) -> set[Read]:
    """The context keys and flow inputs ``action`` asks for, and the params it
    asks for without a default, when a step states ``params`` (a compiled
    step's)."""
    walk = _Walk(params)
    walk.function(action, [_STEP], {}, frozenset())
    return walk.reads
