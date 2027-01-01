"""Which context keys are there when a step starts, on every path to it.

For each flow: the returns of every step (an action's read from its source,
agent/step_returns.py; the runtime's own actions from what they are), the steps
each return can go to, and the keys certain and possible at each step. An
action's `publishes` is taken at its word, because the runtime refuses a return
that lacks one; a `may_publish` key is there only where the source shows it.

A step that reports a failure promises nothing, so the paths through one are
kept apart: what a step requires must be there on every path on which nothing
failed. After a failure it may be missing, and then the step refuses to start.

agent/flow_lint.py reports what follows from this (check_presence).
"""

from __future__ import annotations

import ast
import functools
import operator
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

from agent.models import (
    AMBIENT_CONTEXT_KEYS,
    CATCH_ALL,
    FAILED_STATUS,
    INFERENCE_RUNTIME_KEYS,
    RUNTIME_ACTIONS,
    TURN_RUNTIME_KEYS,
)
from agent.step_returns import Keys, Output, action_outputs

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


@dataclass(frozen=True)
class _Seen:
    """What a condition can read: the step's result, and which context keys may
    be there at all."""

    result: Keys
    some: frozenset[str]


def _evaluate(node: ast.AST, seen: _Seen) -> Any:
    """The value of a resolver condition, or _MAYBE."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, seen)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return _NAMES.get(node.id, _MAYBE)
    if isinstance(node, ast.BoolOp):
        stop = isinstance(node.op, ast.Or)
        maybe = False
        for v in node.values:
            held = _evaluate(v, seen)
            if held is _MAYBE:
                maybe = True
            elif bool(held) is stop:
                return stop
        return _MAYBE if maybe else not stop
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = _evaluate(node.operand, seen)
        return _MAYBE if value is _MAYBE else not value
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left = _evaluate(node.left, seen)
        right = _evaluate(node.comparators[0], seen)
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
        if _evaluate(node.value, seen) is None:
            raise _Raises
        return _MAYBE
    space, key, default = _read(node)
    if space == "result":
        known = dict(seen.result.values)
        if key in known:
            return known[key]
        if key not in seen.result.may and not seen.result.opaque:
            return None if default is None else _evaluate(default, seen)
    if space == "context" and key not in seen.some:
        return None if default is None else _evaluate(default, seen)
    return _MAYBE


def _read(node: ast.AST) -> tuple[str, str, ast.AST | None]:
    """(namespace, key, default) of `space.key` or `space.get('key', default)`."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return node.value.id, node.attr, None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get"
        and isinstance(node.func.value, ast.Name)
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ):
        default = node.args[1] if len(node.args) > 1 else None
        return node.func.value.id, str(node.args[0].value), default
    return "", "", None


def _proves(node: ast.AST, holds: bool) -> set[str]:
    """Context keys that are there when the condition came out as ``holds``."""
    if isinstance(node, ast.Expression):
        return _proves(node.body, holds)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _proves(node.operand, not holds)
    if isinstance(node, ast.BoolOp):
        if holds is not isinstance(node.op, ast.And):
            return set()
        return set().union(*(_proves(v, holds) for v in node.values))
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        space, key, default = _read(node.left)
        other = node.comparators[0]
        told = _constant(other)
        if space != "context" or told is _MAYBE:
            return set()
        # What the comparison would be without the key.
        absent = None if default is None else _constant(default)
        if absent is _MAYBE:
            return set()
        if isinstance(node.ops[0], (ast.Eq, ast.Is)):
            return {key} if (absent == told) is not holds else set()
        if isinstance(node.ops[0], (ast.NotEq, ast.IsNot)):
            return {key} if (absent != told) is not holds else set()
        return set()
    space, key, default = _read(node)
    if space == "context" and holds and default is None:
        return {key}
    return set()


def _constant(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    return _NAMES.get(node.id, _MAYBE) if isinstance(node, ast.Name) else _MAYBE


@functools.lru_cache(maxsize=None)
def _parsed(condition: str) -> ast.Expression:
    return ast.parse(condition.strip(), mode="eval")


def _routes(
    step: dict, seen: _Seen, failed: bool = False
) -> Iterator[tuple[str, set[str]]]:
    """(next step, the context keys taking that route proves). A failure is not
    the catch-all's: it goes where ``on_failed`` says, or ends the flow."""
    proved: set[str] = set()
    for rule in (step.get("resolver") or {}).get("rules") or []:
        if failed and rule["condition"] == CATCH_ALL:
            continue
        condition = _parsed(rule["condition"])
        try:
            value = _evaluate(condition, seen)
        except _Raises:
            break
        if value is _MAYBE or value:
            kept = {rule["cause"]} if failed and rule.get("cause") else set()
            yield rule["transition"], proved | _proves(condition, True) | kept
        if value is not _MAYBE and value:
            return
        proved |= _proves(condition, False)
    if failed and step.get("on_failed"):
        on = step["on_failed"]
        yield on["to"], proved | ({on["cause"]} if on.get("cause") else set())


def cause_keys(step: dict) -> frozenset[str]:
    """The context keys a failure of the step is kept under."""
    rules = (step.get("resolver") or {}).get("rules") or []
    kept = {(r or {}).get("cause") for r in (*rules, step.get("on_failed"))}
    return frozenset(kept - {None, ""})


def _routed_on(steps: dict) -> frozenset[str]:
    """The context keys some condition of the flow reads."""
    found = set()
    for step in steps.values():
        for rule in (step.get("resolver") or {}).get("rules") or []:
            for node in ast.walk(_parsed(rule["condition"])):
                space, key, _ = _read(node)
                if space == "context":
                    found.add(key)
    return frozenset(found)


# ── what a step returns, and where it goes ───────────────────────────


@dataclass(frozen=True)
class Way:
    """One way a step can end: the keys it gives for certain, may give and takes
    away, whether it reports a failure, and the next steps (None: the resolver
    decides from ``result``)."""

    gives: frozenset[str]
    may: frozenset[str]
    takes: frozenset[str] = frozenset()
    failed: bool = False
    result: Keys = Keys(opaque=frozenset({"?"}))
    to: tuple[str, ...] | None = None


@dataclass
class Reach:
    """The keys certain and possible where a step starts."""

    sure: set[str]
    some: set[str]

    def meet(self, sure: Iterable[str], some: Iterable[str]) -> None:
        self.sure &= set(sure)
        self.some |= set(some)


@dataclass
class FlowPresence:
    """One flow: for every step, the state on the paths where nothing failed
    (``clean``) and on all of them (``any``); a step absent from one is not
    reached that way."""

    clean: dict[str, Reach] = field(default_factory=dict)
    any: dict[str, Reach] = field(default_factory=dict)
    ends: list[tuple[str, str, bool, frozenset[str], frozenset[str], Keys]] = field(
        default_factory=list
    )  # (step, status, after a failure, keys certain, keys possible, its result)


class Presence:
    """Every flow of a compiled export."""

    def __init__(self, flows: dict, actions: dict[str, Callable]):
        self.flows = flows
        self.actions = actions
        self._done: dict[str, FlowPresence] = {}
        self._memo: dict[tuple, list[Output]] = {}

    def outputs(self, step: dict) -> list[Output]:
        """The returns of a registered action on this step."""
        params = step.get("params") or {}
        required = frozenset((step.get("context") or {}).get("required") or [])
        optional = tuple((step.get("context") or {}).get("optional") or [])
        memo = (
            step["action"],
            repr(params),
            declared_outputs(step),
            required,
            optional,
        )
        if memo not in self._memo:
            self._memo[memo] = action_outputs(
                self.actions[step["action"]],
                params,
                declared_outputs(step),
                required,
                required
                | frozenset((step.get("context") or {}).get("optional") or [])
                | AMBIENT_CONTEXT_KEYS,
            )
        return self._memo[memo]

    def ways(self, flow: str, name: str) -> list[Way]:
        step = self.flows[flow]["steps"][name]
        action = step["action"]
        if action == "inference":
            return self._inference_ways(step)
        if action == "flow":
            return self._child_ways(step)
        if action == "parallel":
            slots = {f"{b['flow']}_result" for b in step.get("branches") or []}
            listed = frozenset(step.get("publishes") or [])
            return [Way(listed | slots, listed | slots | may_publish(step))]
        out = []
        listed = frozenset(step.get("publishes") or [])
        for o in self.outputs(step):
            gives = o.updates.must | (frozenset() if o.failed else listed)
            may = o.updates.may | (
                may_publish(step) if o.updates.opaque else frozenset()
            )
            result = o.result
            if o.failed:
                result = result.with_key("failed", True).with_key("failure")
            out.append(Way(gives, gives | may - o.cleared, o.cleared, o.failed, result))
        return list(dict.fromkeys(out))

    @staticmethod
    def _inference_ways(step: dict) -> list[Way]:
        turn = step.get("turn")
        runtime = TURN_RUNTIME_KEYS if turn else INFERENCE_RUNTIME_KEYS
        gives = runtime | frozenset(step.get("publishes") or [])
        if not turn:
            served = Way(gives - {"inference_error"}, gives)
            return [served]
        # The session's id for the turn is there only in a session.
        gives -= {"inference_session_turn_id"}
        may = gives | {"inference_session_turn_id"}
        transitions = turn["transitions"]
        selection = (turn.get("response") or {}).get("publish_selection")
        picked = frozenset({selection} if selection else ())
        compound = bool(selection) and turn["response_shape"] == "menu_compound"
        out = [Way(gives, may, to=(transitions["no_answer"],))]
        routes = transitions.get("options") or {}
        shown = (turn.get("response") or {}).get("options") or {}
        for option in {*shown, *routes, ""}:  # "": one a projection offers
            spec = (shown.get(option) or {}).get("arg") or {}
            args = {f"{selection}_arg"} if compound else set()
            asked = args if spec and not spec.get("optional") else set()
            out.append(
                Way(
                    gives | picked | asked,
                    may | picked | args,
                    to=(routes.get(option, transitions["default"]),),
                )
            )
        return list(dict.fromkeys(out))

    def _child_ways(self, step: dict) -> list[Way]:
        listed = frozenset(step.get("publishes") or [])
        may = may_publish(step)
        none: frozenset[str] = frozenset()
        raised = Keys().with_key("status", FAILED_STATUS).with_key("failed", True)
        out = [Way(none, none, failed=True, result=raised.with_key("failure"))]
        for status, (sure, some) in self.brings(step["flow"]).items():
            failed = status == FAILED_STATUS
            gives = (listed | may) & sure if failed else listed | (may & sure)
            seen = Keys().with_key("status", status)
            if failed:
                seen = seen.with_key("failed", True).with_key("failure")
            out.append(
                Way(gives, gives | (listed | may) & some, failed=failed, result=seen)
            )
        return list(dict.fromkeys(out))

    def brings(self, flow: str) -> dict[str, tuple[frozenset[str], frozenset[str]]]:
        """For each status the flow ends with: what it returns, and that with
        what it may return (flow.cue #Ending)."""
        ends = self.flows[flow].get("ends") or {}
        found = {}
        for _, status, *_ in self.flow(flow).ends:
            ending = ends.get(status) or {}
            sure = frozenset(ending.get("returns") or [])
            found[status] = (sure, sure | frozenset(ending.get("may_return") or {}))
        return found

    # ── what is declared and not so ──────────────────────────────────

    def _returns(self, step: dict) -> list[tuple[str, frozenset[str], bool]]:
        """(where, the keys it has for certain, whether it is fully read) for
        every return on which the step did not fail."""
        if step["action"] == "flow":
            return [
                (f"{step['flow']} ({status})", sure, True)
                for status, (sure, _) in self.brings(step["flow"]).items()
                if status != FAILED_STATUS
            ]
        if step["action"] in RUNTIME_ACTIONS:
            return []
        return [
            (o.where, o.updates.must, not o.updates.opaque)
            for o in self.outputs(step)
            if not o.failed
        ]

    def faults(self, flow: str, name: str) -> Iterator[tuple[str, str]]:
        """(check, message) for what the step declares and the source or the
        paths contradict."""
        step = self.flows[flow]["steps"][name]
        returns = self._returns(step)
        for key in step.get("publishes") or []:
            lack = sorted({w for w, has, read in returns if read and key not in has})
            if lack:
                yield "output_may_be_absent", (
                    f"publishes '{key}', which {', '.join(lack[:4])} may end without: "
                    f"return it, report a failure there, or list it in may_publish "
                    f"with the reason"
                )
        for key in step.get("may_publish") or {}:
            if returns and all(read and key in has for _, has, read in returns):
                yield "output_always_there", (
                    f"may_publish '{key}', which every return has: list it in "
                    f"publishes"
                )
        if step["action"] not in RUNTIME_ACTIONS and any(
            "result.failed" in str(rule["condition"])
            for rule in (step.get("resolver") or {}).get("rules") or []
        ):
            own = [o.where for o in self.outputs(step) if "failed" in o.result.may]
            if own:
                yield "failed_is_a_count", (
                    f"routes on result.failed, and {own[0]} returns a value of its "
                    f"own under that name"
                )
        reach = self.flow(flow)
        held = reach.any.get(name)
        if held is None:
            return
        clean = reach.clean.get(name, held)
        context = step.get("context") or {}
        for key in context.get("required") or []:
            if key not in clean.sure and key not in AMBIENT_CONTEXT_KEYS:
                yield "required_unproved", (
                    f"requires '{key}', which is not there on "
                    f"{' -> '.join(self.gap(flow, name, key))}"
                )
        for key in context.get("optional") or []:
            if key in AMBIENT_CONTEXT_KEYS:
                continue
            if key in held.sure:
                yield "optional_always_there", (
                    f"calls '{key}' optional, and every path delivers it: require it"
                )
            elif key not in held.some:
                yield "optional_never_there", (
                    f"calls '{key}' optional, and no path delivers it: drop it, and "
                    f"let a shared action ask step_input.declares({key!r})"
                )

    def lost_inputs(self, flow: str, name: str) -> Iterator[tuple[str, str]]:
        """(target flow, input) for every input a call must hand and may not:
        it is not in the map, or its ref has no value on some path and no
        default."""
        step, reach = self.flows[flow]["steps"][name], self.flow(flow)
        held = reach.clean.get(name) or reach.any.get(name)
        if held is None:
            return
        inputs = self._given(flow)
        for target, handed, at_the_end in calls_of(step):
            wanted = (self.flows[target].get("input") or {}).get("required") or []
            for key in wanted:
                value = handed.get(key)
                # A tail call reads `input.` in what the flow holds at its end.
                own = held.sure if at_the_end else inputs
                if not _has_value(value, held.sure, own):
                    yield target, key

    def handed_always(self) -> Iterator[tuple[str, str, list[str]]]:
        """(flow, input, its callers) for every optional input that each call of
        the flow hands a value for. A flow no step calls is not judged."""
        handed: dict[str, list[tuple[str, set[str]]]] = {}
        for flow, flow_def in self.flows.items():
            reach = self.flow(flow)
            for name, step in flow_def["steps"].items():
                held = reach.clean.get(name) or reach.any.get(name)
                if held is None:
                    continue
                for target, values, at_the_end in calls_of(step):
                    own = held.sure if at_the_end else self._given(flow)
                    has = {
                        k for k, v in values.items() if _has_value(v, held.sure, own)
                    }
                    handed.setdefault(target, []).append((f"{flow}.{name}", has))
        for target, calls in handed.items():
            for key in (self.flows[target].get("input") or {}).get("optional") or []:
                if all(key in has for _, has in calls):
                    yield target, key, [caller for caller, _ in calls]

    def _given(self, flow: str) -> set[str]:
        """What the flow is handed or builds itself, for certain."""
        views = self.flows[flow].get("projections") or {}
        required = (self.flows[flow].get("input") or {}).get("required") or []
        return {*required, *(v for v, spec in views.items() if spec["required"])}

    def placeholders(self, flow: str, name: str) -> tuple[set[str], set[str]]:
        """What a prompt of the step can show, as (references proved on every
        path on which nothing failed, those proved on all of them)."""
        step, reach = self.flows[flow]["steps"][name], self.flow(flow)
        held = reach.any.get(name) or Reach(set(), set())
        made = {item["output_key"] for item in step.get("pre_compute") or []}
        given = {f"input.{key}" for key in self._given(flow)}

        def shown(sure: set[str]) -> set[str]:
            return given | {f"context.{key}" for key in sure | made}

        return shown(reach.clean.get(name, held).sure), shown(held.sure)

    def ending_faults(self, flow: str) -> Iterator[tuple[str, str, str]]:
        """(step, check, message) where the flow's ``ends`` and the paths to its
        endings disagree."""
        returns = self.flows[flow].get("returns") or {}
        ends = self.flows[flow].get("ends") or {}
        ways: dict[str, list[tuple[str, frozenset[str], frozenset[str]]]] = {}
        for end, status, _, sure, some, _ in self.flow(flow).ends:
            ways.setdefault(status, []).append((end, sure, some))
        for status in ways:
            if status not in ends and status != FAILED_STATUS:
                yield ways[status][0][0], "ending_undeclared", (
                    f"ends '{status}', which the flow's `ends` does not list"
                )
        named = set()
        for status, ending in ends.items():
            always, maybe = ending.get("returns") or [], ending.get("may_return") or {}
            named |= {*always, *maybe}
            if status not in ways:
                yield "", "ending_unused", f"no step ends the flow '{status}'"
            for name in (*always, *maybe):
                if name not in returns:
                    yield "", "return_undeclared", (
                        f"the ending '{status}' brings '{name}', which `returns` "
                        f"does not define"
                    )
                    continue
                key, _, within = returns[name]["from"].split(".", 1)[1].partition(".")
                here = ways.get(status, [])
                lack = sorted({end for end, sure, _ in here if key not in sure})
                if name in always and lack:
                    yield lack[0], "return_unproved", (
                        f"the ending '{status}' returns '{name}', and it has no "
                        f"value on every path that ends here, so the flow would "
                        f"fail at its end"
                    )
                elif name in maybe and here and not lack and not within:
                    yield here[0][0], "return_always_there", (
                        f"may_return '{name}' for '{status}', which every path has: "
                        f"list it in returns"
                    )
                elif name in maybe and not any(key in some for *_, some in here):
                    yield "", "return_never_there", (
                        f"may_return '{name}' for '{status}', which no path has"
                    )
        for name in sorted(returns.keys() - named):
            yield "", "return_unlisted", f"no ending brings the return '{name}'"

    def gap(self, flow: str, name: str, key: str) -> list[str]:
        """A path to the step on which nothing failed and ``key`` is not there."""
        steps, reach = self.flows[flow]["steps"], self.flow(flow)
        entry = self.flows[flow]["entry"]
        todo, seen = [[entry]], {entry}
        while todo:
            path = todo.pop(0)
            at = path[-1]
            if at == name:
                return path
            some = frozenset(reach.any[at].some)
            for way in self.ways(flow, at):
                if way.failed or key in way.gives:
                    continue
                routes = (
                    [(t, set()) for t in way.to]
                    if way.to is not None
                    else _routes(
                        steps[at], _Seen(way.result, some | way.may), way.failed
                    )
                )
                for target, proved in routes:
                    if target in steps and target not in seen and key not in proved:
                        seen.add(target)
                        todo.append([*path, target])
        return [name]

    def flow(self, name: str) -> FlowPresence:
        if name not in self._done:
            self._done[name] = self._walk(name)
        return self._done[name]

    def _walk(self, name: str) -> FlowPresence:
        flow = self.flows[name]
        steps = flow["steps"]
        sure = self._given(name) | AMBIENT_CONTEXT_KEYS
        optional = (flow.get("input") or {}).get("optional") or []
        some = sure | {*optional, *(flow.get("projections") or {})}
        found = FlowPresence()
        entry = flow["entry"]
        # A step is followed once for each way the keys its flow routes on can
        # be, so a route that asks for one is taken only where it is there.
        routed = _routed_on(steps)
        states: dict[tuple[str, bool], dict[tuple, tuple]] = {}
        todo: list[tuple] = []

        def arrive(node: tuple[str, bool], sure: set[str], some: set[str]) -> None:
            way = (frozenset(sure & routed), frozenset(some & routed))
            held = states.setdefault(node, {}).get(way)
            new = (frozenset(sure), frozenset(some))
            if held is not None:
                new = (held[0] & new[0], held[1] | new[1])
            if new != held:
                states[node][way] = new
                todo.append((node, way))

        arrive((entry, False), sure, some)
        ends: dict[tuple, None] = {}
        while todo:
            node, way_in = todo.pop()
            (step_name, after_failure), (held, maybe) = node, states[node][way_in]
            step = steps[step_name]
            causes = cause_keys(step)
            for way in self.ways(name, step_name):
                failed = after_failure or way.failed
                takes = way.takes | causes
                new_sure = (held - takes) | way.gives
                new_some = (maybe - takes) | way.gives | way.may
                if way.failed:
                    new_some |= causes
                if step.get("terminal") or step.get("tail_call"):
                    ends[
                        step_name,
                        step["status"],
                        failed,
                        new_sure,
                        new_some,
                        way.result,
                    ] = None
                    continue
                if way.to is not None:
                    routes = [(t, set()) for t in way.to]
                else:
                    routes = _routes(step, _Seen(way.result, new_some), way.failed)
                for target, proved in routes:
                    if target in steps and proved <= new_some:
                        arrive((target, failed), new_sure | proved, new_some)
        found.ends = list(ends)
        for (step_name, after_failure), each in states.items():
            for into in (found.any, *([] if after_failure else [found.clean])):
                for a, b in each.values():
                    if step_name in into:
                        into[step_name].meet(a, b)
                    else:
                        into[step_name] = Reach(set(a), set(b))
        return found


def calls_of(step: dict) -> list[tuple[str, dict, bool]]:
    """(flow, what it is handed, whether it is a tail call) for every call the
    step makes. A sub-flow step's params are inputs too; a computed tail call
    is one call to each of its ``targets``."""
    calls = []
    if step.get("action") == "flow":
        handed = {**(step.get("input_map") or {}), **(step.get("params") or {})}
        calls.append((step["flow"], handed, False))
    for branch in step.get("branches") or []:
        calls.append((branch["flow"], branch.get("input_map") or {}, False))
    if tail := step.get("tail_call"):
        common = tail.get("input_map") or {}
        if isinstance(tail["flow"], str):
            calls.append((tail["flow"], common, True))
        for target, more in (tail.get("targets") or {}).items():
            calls.append((target, {**common, **more}, True))
    return calls


def _has_value(value: Any, held: set[str], given: set[str]) -> bool:
    """Whether a mapped value is one on every path."""
    if not isinstance(value, dict) or "$ref" not in value:
        return value is not None
    if value.get("default") is not None:
        return True
    space, _, path = value["$ref"].partition(".")
    if path.split(".")[0] in (held if space == "context" else given):
        return True
    return any(_has_value(v, held, given) for v in value.get("fallback") or [])


def may_publish(step: dict) -> frozenset[str]:
    return frozenset(step.get("may_publish") or {})


def declared_outputs(step: dict) -> frozenset[str]:
    """What the step says it returns, always or not."""
    return frozenset(step.get("publishes") or []) | may_publish(step)


def load_presence(flows: dict) -> Presence:
    from agent.actions.registry import build_action_registry

    registry = build_action_registry()
    from agent.models import is_flow

    real = {name: f for name, f in flows.items() if is_flow(f)}
    return Presence(real, {n: registry.get(n) for n in registry.name_map()})
