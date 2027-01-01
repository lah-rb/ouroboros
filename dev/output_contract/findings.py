"""What enforcing `publishes` would refuse, step by step, and who would care.

Two kinds of finding over the compiled flows:

  undeclared   a key an action can return that the step's `publishes` does not
               name (the runtime merges it into the flow's context all the same)
  missing      a declared key some return path of the action does not carry
  never        a declared key no return path carries

Each finding names who could read the key afterwards, found by walking the
steps reachable from that return: the resolver's rules are evaluated against
the constants the return's `result` is known to hold, so a failure return that
routes to the flow's failure exit is not charged with the success path's reads.
"""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from agent.flow_lint import (
    _PY_CONTEXT_READ_RE,
    _condition_keys,
    _flow_input_keys,
    _iter_flows,
    _publish_selection,
    _reads_by_action,
    _step_publishes,
    _walk_refs,
    step_transitions,
)
from agent.models import AMBIENT_CONTEXT_KEYS, RUNTIME_ACTIONS
from dev.output_contract.returns import AGENT_DIR, Keys, Output, action_outputs

_ACTION_CONTEXT_GET = re.compile(r"step_input\.context\.get\([\"'](\w+)[\"']")
FAILED_STATUSES = {"failed", "error", "blocked", "aborted", "abandoned", "timeout"}


@dataclass(frozen=True)
class Reader:
    step: str  # "" when the reader is outside the flow
    how: str  # required | optional | condition | ref | declared-only | return | parent


@dataclass
class Finding:
    kind: str
    flow: str
    step: str
    action: str
    key: str
    where: list[str]
    readers: list[str] = field(default_factory=list)
    declared_by: list[str] = field(default_factory=list)
    is_input: bool = False
    held: str = ""  # already in the context when the step starts: surely | maybe | no
    verdict: str = ""
    why: str = ""


# ── the resolver, three-valued ───────────────────────────────────────


class _Raises(Exception):
    """The condition reads a field of None: the resolver raises, the flow ends."""


_MAYBE = object()
_ORDER = {
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
}
_NAMES = {"true": True, "false": False, "null": None}


def _evaluate(node: ast.AST, spaces: dict[str, Keys], absent: str = "") -> Any:
    """The value of a resolver condition, or _MAYBE. ``absent``: a context key
    known not to be there."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, spaces, absent)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return _NAMES.get(node.id, _MAYBE)
    if isinstance(node, ast.BoolOp):
        values = [_evaluate(v, spaces, absent) for v in node.values]
        stop = isinstance(node.op, ast.Or)
        for v in values:
            if v is not _MAYBE and bool(v) is stop:
                return stop
        return _MAYBE if _MAYBE in values else not stop
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = _evaluate(node.operand, spaces, absent)
        return _MAYBE if value is _MAYBE else not value
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left = _evaluate(node.left, spaces, absent)
        right = _evaluate(node.comparators[0], spaces, absent)
        if left is _MAYBE or right is _MAYBE:
            return _MAYBE
        op = node.ops[0]
        if isinstance(op, (ast.Eq, ast.Is)):
            return left == right
        if isinstance(op, (ast.NotEq, ast.IsNot)):
            return left != right
        order = _ORDER.get(type(op))
        if order and all(isinstance(v, (int, float)) for v in (left, right)):
            return order(left, right)
        return _MAYBE
    if isinstance(node, ast.Attribute) and not isinstance(node.value, ast.Name):
        if _evaluate(node.value, spaces, absent) is None:
            raise _Raises
        return _MAYBE
    space, key, default = None, None, None
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        space, key = node.value.id, node.attr
    elif (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and isinstance(node.func.value, ast.Name)
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ):
        space, key = node.func.value.id, node.args[0].value
        if len(node.args) > 1:
            default = _evaluate(node.args[1], spaces, absent)
    if space == "result" and space in spaces:
        keys = spaces["result"]
        known = dict(keys.values)
        if key in known:
            return known[key]
        if key not in keys.may and not keys.opaque:
            return default
    if space == "context" and key == absent:
        return default
    return _MAYBE


def targets_of(step: dict, result: Keys | None, absent: str = "") -> list[str]:
    """The steps this step can go to after a return with ``result`` (None:
    nothing known of it)."""
    spaces = {} if result is None else {"result": result}
    out = []
    for rule in (step.get("resolver") or {}).get("rules") or []:
        try:
            condition = ast.parse(rule["condition"].strip(), mode="eval")
            value = _evaluate(condition, spaces, absent)
        except SyntaxError:
            value = _MAYBE
        except _Raises:
            return list(dict.fromkeys(out))
        if value is _MAYBE or value:
            out.append(rule["transition"])
        if value is not _MAYBE and value:
            break
    out += [t for f, t in step_transitions(step) if not f.startswith("resolver.rules")]
    return list(dict.fromkeys(out))


# ── one flow ─────────────────────────────────────────────────────────


def is_failure(output: Output) -> bool:
    """A return that reports a failure or a step that could not run."""
    result = output.result
    for key, value in result.values:
        if key == "status" and str(value) in FAILED_STATUSES:
            return True
        if key in ("success", "ok", "action_ok") and value is False:
            return True
        if key in ("error", "failed", "failure") and value:
            return True
    return "error" in result.must and "error" not in dict(result.values)


class World:
    """The compiled flows with what their actions can return."""

    def __init__(self, flows: dict, actions: dict[str, Callable]):
        self.flows = {n: d for n, d in _iter_flows(flows)}
        self.actions = actions
        self._outputs: dict[str, list[Output]] = {}
        self._held: dict[str, tuple[dict, dict]] = {}
        source = AGENT_DIR / "actions"
        self.reads = _reads_by_action(source, _PY_CONTEXT_READ_RE)
        for name, keys in _reads_by_action(source, _ACTION_CONTEXT_GET).items():
            self.reads.setdefault(name, set()).update(keys)
        self.callers: dict[str, list[tuple[str, str, dict]]] = {}
        for flow, d in self.flows.items():
            for step, s in d["steps"].items():
                names = [s.get("flow")] + [
                    b.get("flow") for b in s.get("branches") or []
                ]
                for child in names:
                    if isinstance(child, str) and child:
                        self.callers.setdefault(child, []).append((flow, step, s))

    def outputs(self, step: dict) -> list[Output]:
        """The returns of a registered action on this step."""
        params = step.get("params") or {}
        listed = frozenset(_step_publishes(step))
        memo = json.dumps(
            [step["action"], params, sorted(listed)], sort_keys=True, default=str
        )
        if memo not in self._outputs:
            fn = self.actions[step["action"]]
            self._outputs[memo] = action_outputs(fn, params, listed)
        return self._outputs[memo]

    def surely(self, step: dict) -> set[str]:
        """Keys the step writes on every return."""
        if step["action"] in RUNTIME_ACTIONS:
            return set() if step["action"] != "inference" else _step_publishes(step)
        each = [o.updates.must for o in self.outputs(step)]
        return set(frozenset.intersection(*each)) if each else set()

    def possibly(self, step: dict) -> set[str]:
        """Keys the step may write, declared or not."""
        if step["action"] in RUNTIME_ACTIONS:
            return _step_publishes(step)
        return set().union(*(o.updates.may for o in self.outputs(step)))

    def unseen(self, step: dict) -> bool:
        """Whether an action returns keys its source does not show."""
        if step["action"] in RUNTIME_ACTIONS:
            return False
        return any(o.updates.opaque for o in self.outputs(step))

    def _reads_here(self, step: dict, key: str) -> str:
        """How the step itself reads ``key`` when it runs ('' : it does not)."""
        ctx = step.get("context") or {}
        if key in (ctx.get("required") or []):
            return "required"
        if key not in (ctx.get("optional") or []):
            body = {k: v for k, v in step.items() if k != "tail_call"}
            return "ref" if key in _walk_refs(body, "context") else ""
        fn = self.actions.get(step["action"])
        tpl = step.get("prompt_template") or {}
        if (
            key in _walk_refs(step, "context")
            or key in (tpl.get("context_keys") or [])
            or (fn is not None and key in self.reads.get(fn.__name__, ()))
        ):
            return "optional"
        return "declared-only"

    @staticmethod
    def _after_merge(step: dict, key: str) -> bool:
        """The step's own routing or tail call reads ``key`` after the merge."""
        rules = (step.get("resolver") or {}).get("rules") or []
        return any(
            key in _condition_keys(str(r.get("condition", "")), "context")
            for r in rules
        ) or key in _walk_refs(step.get("tail_call") or {}, "context")

    def readers(
        self,
        flow: str,
        step: str,
        key: str,
        results: Iterable[Keys | None],
        absent: bool = False,
    ) -> list[Reader]:
        """Who can read ``key`` after ``step`` returns, before another step
        surely writes it again; ``absent``: on the paths where it is not in
        the context at all."""
        gone = key if absent else ""
        flow_def = self.flows[flow]
        steps = flow_def["steps"]
        found: list[Reader] = []
        ends = False
        if self._after_merge(steps[step], key):
            found.append(Reader(step, "condition"))
        todo = [t for r in results for t in targets_of(steps[step], r, gone)]
        ends = bool(steps[step].get("terminal") or steps[step].get("tail_call"))
        seen: set[str] = set()
        while todo:
            name = todo.pop()
            if name in seen or name not in steps:
                continue
            seen.add(name)
            here = steps[name]
            how = self._reads_here(here, key)
            if how:
                found.append(Reader(name, how))
            if key in self.surely(here):
                continue
            if self._after_merge(here, key):
                found.append(Reader(name, "condition"))
            if here.get("terminal") or here.get("tail_call"):
                ends = True
            todo += targets_of(here, None, gone)
        if ends:
            for name, spec in (flow_def.get("returns") or {}).items():
                source = spec.get("from", "") if isinstance(spec, dict) else ""
                if source.split(".")[:2] == ["context", key]:
                    found.append(Reader("", f"return {name}"))
            for parent, at, s in self.callers.get(flow, []):
                if key in (s.get("publishes") or []):
                    found.append(Reader("", f"parent {parent}.{at}"))
        return found

    # ── findings ─────────────────────────────────────────────────────

    def findings(self) -> list[Finding]:
        out: list[Finding] = []
        for flow, d in self.flows.items():
            for name, step in d["steps"].items():
                if step["action"] == "flow":
                    out += self._child_findings(flow, name, step)
                elif step["action"] == "parallel":
                    out += self._parallel_findings(flow, name, step)
                elif step["action"] == "inference":
                    key = _publish_selection(step)
                    if key:  # the runtime writes it only when an option was picked
                        where = ["agent/runtime.py: no valid pick"]
                        out.append(
                            self._finding("missing", flow, name, key, where, [None])
                        )
                else:
                    out += self._action_findings(flow, name, step)
        for f in out:
            self._judge(f)
        return out

    def _finding(self, kind, flow, name, key, where, results) -> Finding:
        d = self.flows[flow]
        must, may = self.held(flow)
        held = (
            "surely"
            if key in must.get(name, ())
            else "maybe" if key in may.get(name, ()) else "no"
        )
        gone = kind != "undeclared" and held == "no"
        readers = self.readers(flow, name, key, results, absent=gone)
        return Finding(
            kind=kind,
            flow=flow,
            step=name,
            action=d["steps"][name]["action"],
            key=key,
            where=sorted(set(where)),
            readers=[f"{r.step}:{r.how}" if r.step else r.how for r in readers],
            declared_by=[
                s for s, sd in d["steps"].items() if key in _step_publishes(sd)
            ],
            is_input=key in _flow_input_keys(d),
            held=held,
        )

    def _action_findings(self, flow: str, name: str, step: dict) -> list[Finding]:
        declared = _step_publishes(step)
        outputs = self.outputs(step)
        out = []
        extra = self.possibly(step) - declared - AMBIENT_CONTEXT_KEYS
        for key in sorted(extra):
            at = [o for o in outputs if key in o.updates.may]
            out.append(
                self._finding(
                    "undeclared",
                    flow,
                    name,
                    key,
                    [o.where for o in at],
                    [o.result for o in at],
                )
            )
        for o in outputs:
            for why in sorted(o.updates.opaque):
                out.append(
                    Finding(
                        "dynamic", flow, name, step["action"], f"({why})", [o.where]
                    )
                )
        for key in sorted(declared):
            carried = [o for o in outputs if key in o.updates.may]
            if not carried and not any(o.updates.opaque for o in outputs):
                kind, short = "never", outputs
            else:
                kind = "missing"
                short = [
                    o
                    for o in outputs
                    if key not in o.updates.must and not is_failure(o)
                ]
            if short:
                out.append(
                    self._finding(
                        kind,
                        flow,
                        name,
                        key,
                        [o.where for o in short],
                        [o.result for o in short],
                    )
                )
        return out

    def held(self, flow: str) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        """(keys surely in the context when a step starts, keys possibly in it),
        each by step; a step nothing reaches is in neither."""
        if flow not in self._held:
            self._held[flow] = self._walk_held(flow)
        return self._held[flow]

    def _walk_held(self, flow: str) -> tuple[dict, dict]:
        d = self.flows[flow]
        steps = d["steps"]
        inputs = d.get("input") or {}
        seed = set(inputs.get("required") or [])
        may_seed = seed | set(inputs.get("optional") or [])
        must: dict[str, set[str]] = {d["entry"]: seed}
        may: dict[str, set[str]] = {d["entry"]: may_seed}
        todo = [d["entry"]]
        while todo:
            name = todo.pop()
            step = steps[name]
            sure = must[name] | self.surely(step)
            maybe = may[name] | self.possibly(step)
            for t in targets_of(step, None):
                if t not in steps:
                    continue
                new_must = must[t] & sure if t in must else set(sure)
                new_may = may.get(t, set()) | maybe
                if new_must != must.get(t) or new_may != may.get(t):
                    must[t], may[t] = new_must, new_may
                    todo.append(t)
        return must, may

    def ends(self, flow: str) -> dict[str, tuple[set[str], set[str]]]:
        """terminal or tail-call step -> (keys a parent surely finds in the
        context or the result when the flow ends there, keys it may find)."""
        must, may = self.held(flow)
        out = {}
        for name, step in self.flows[flow]["steps"].items():
            if name not in must or not (step.get("terminal") or step.get("tail_call")):
                continue
            sure, maybe = must[name] | self.surely(step), may[name] | self.possibly(
                step
            )
            if step["action"] not in RUNTIME_ACTIONS:
                results = [o.result for o in self.outputs(step)]
                sure |= frozenset.intersection(*(r.must for r in results))
                maybe |= frozenset().union(*(r.may for r in results))
            out[name] = (sure, maybe)
        return out

    def _child_findings(self, flow: str, name: str, step: dict) -> list[Finding]:
        child = step.get("flow")
        if not isinstance(child, str) or child not in self.flows:
            return []
        ends = self.ends(child)
        out = []
        for key in sorted(set(step.get("publishes") or [])):
            if not any(key in maybe for _, maybe in ends.values()):
                kind, at = "never", list(ends)
            else:
                kind = "missing"
                at = [
                    e
                    for e, (sure, _) in ends.items()
                    if key not in sure
                    and self.flows[child]["steps"][e].get("status")
                    not in FAILED_STATUSES
                ]
            if at:
                where = [f"{child}.{e}" for e in at]
                results = [
                    Keys().with_key(
                        "status",
                        self.flows[child]["steps"][e].get("status") or "completed",
                    )
                    for e in at
                ]
                results = [r.hidden("child result") for r in results]
                out.append(self._finding(kind, flow, name, key, where, results))
        return out

    def _parallel_findings(self, flow: str, name: str, step: dict) -> list[Finding]:
        given = {f"{b['flow']}_result" for b in step.get("branches") or []}
        declared = set(step.get("publishes") or [])
        return [
            self._finding("undeclared", flow, name, key, ["agent/runtime.py"], [None])
            for key in sorted(given - declared)
        ]

    # ── the classes ──────────────────────────────────────────────────

    def _judge(self, f: Finding) -> None:
        """(a) declare it, (b) stop returning it / drop the declaration, (c) a
        likely defect, (d) needs a reading. A first pass: README.md says which
        rows were then read by hand."""
        real = [r for r in f.readers if not r.endswith(":declared-only")]
        if f.kind == "dynamic":
            f.verdict, f.why = "d", "the keys are not in the source"
        elif f.kind == "undeclared":
            self._judge_undeclared(f, real)
        elif f.kind == "never":
            if not real or f.held == "surely":
                f.verdict = "b"
                f.why = "drop the declaration: the action never returns it"
            else:
                f.verdict = "c" if f.held == "no" else "d"
                f.why = "declared, never returned, read; in the context: " + f.held
        else:
            self._judge_missing(f, real)

    def _judge_undeclared(self, f: Finding, real: list[str]) -> None:
        others = [s for s in f.declared_by if s != f.step]
        if not real:
            f.verdict, f.why = "b", "no step reads it after this one"
        elif not others and not f.is_input:
            f.verdict, f.why = "c", "read, and no step of the flow declares it"
        elif f.is_input or others:
            f.verdict = "a"
            f.why = "read later; also written by " + (
                ", ".join(others) if others else "the flow's input"
            )

    def _judge_missing(self, f: Finding, real: list[str]) -> None:
        hard = [r for r in real if r.endswith(":required")]
        if f.held == "surely":
            f.verdict, f.why = "a", "an earlier value stands: declare it as `may`"
        elif not real:
            f.verdict, f.why = "a", "nothing reads it on that path: declare it as `may`"
        elif hard and f.held == "no":
            f.verdict, f.why = "c", "a step that requires it is reachable without it"
        else:
            f.verdict = "d"
            f.why = f"read as optional or routed on; in the context: {f.held}"


def load_world(compiled: str | Path | None = None) -> World:
    from agent.actions.registry import build_action_registry
    from agent.paths import compiled_flows_path

    registry = build_action_registry()
    flows = json.loads(Path(compiled or compiled_flows_path()).read_text())
    return World(flows, {name: registry.get(name) for name in registry.name_map()})


def as_rows(findings: list[Finding]) -> list[dict]:
    return [asdict(f) for f in findings]
