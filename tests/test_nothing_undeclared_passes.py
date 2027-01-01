"""Stage S1a of the flow contract: nothing undeclared passes.

A step asks for the context keys it lists and the params it states, returns
the keys it lists, and a flow is handed the inputs it declares. Until now an
undeclared key was filtered out on the way in and merged on the way out, so a
missing declaration read as an empty value and nobody was told.
"""

from __future__ import annotations

import asyncio

import pytest

import agent.loop as loop
from agent.effects.mock import MockEffects
from agent.errors import (
    ContractError,
    FlowRuntimeError,
    UndeclaredInputError,
    UndeclaredOutputError,
    UndeclaredParamError,
    UndeclaredReadError,
    UndeclaredTargetError,
)
from agent.flow_lint import check_flow_inputs, check_step_reads
from agent.models import FlowDefinition, FlowResult, StepInput, StepOutput
from agent.runtime import execute_flow


def _rule(target: str) -> dict:
    return {"type": "rule", "rules": [{"condition": "true", "transition": target}]}


def _flow(step: dict, **over) -> dict:
    """``dig`` runs ``step`` (action ``act``) and ends."""
    return {
        "flow": "dig",
        "context_tier": "session_task",
        "entry": "act",
        "steps": {
            "act": {"action": "act", "resolver": _rule("done"), **step},
            "done": {"action": "noop", "terminal": True, "status": "done"},
        },
        **over,
    }


async def _noop(step_input):
    return StepOutput()


def _run(flow: dict, act, inputs: dict | None = None, **actions):
    return asyncio.run(
        execute_flow(
            FlowDefinition.model_validate(flow),
            inputs or {},
            {"noop": _noop, "act": act, **actions},
            effects=MockEffects(),
        )
    )


# ── what a shared action asks ────────────────────────────────────────


def test_a_shared_action_asks_what_its_step_lists():
    asked = {}

    async def act(step_input):
        for key in ("depth", "made", "session_injections", "soil"):
            asked[key] = (step_input.declares(key), step_input.publishes(key))
        return StepOutput()

    _run(
        _flow(
            {
                "context": {"optional": ["depth"]},
                "pre_compute": [
                    {
                        "formatter": "value_text",
                        "output_key": "made",
                        "params": {"source": "x"},
                    }
                ],
                "publishes": ["soil"],
            }
        ),
        act,
    )
    assert asked == {
        "depth": (True, False),
        "made": (True, False),
        "session_injections": (True, True),
        "soil": (False, True),
    }


def test_an_input_built_by_hand_lists_nothing_and_refuses_nothing():
    made = StepInput(context={"depth": 1})
    assert made.declares("anything") and made.publishes("anything")


# ── what an action asks for ──────────────────────────────────────────


@pytest.mark.parametrize(
    "ask",
    [
        lambda context: context.get("soil"),
        lambda context: context.get("soil", "dry"),
        lambda context: context["soil"],
        lambda context: "soil" in context,
    ],
    ids=["get", "get with a default", "index", "in"],
)
def test_asking_for_an_undeclared_context_key_raises(ask):
    async def act(step_input):
        ask(step_input.context)
        return StepOutput()

    flow = _flow({"context": {"optional": ["depth"]}}, input={"optional": ["soil"]})
    with pytest.raises(UndeclaredReadError) as e:
        _run(flow, act, {"soil": "clay"})
    assert e.value.identity == ("UndeclaredReadError", "dig", "act", "soil")
    assert isinstance(e.value, ContractError) and isinstance(e.value, FlowRuntimeError)
    for named in ("dig", "act", "soil", "declares"):
        assert named in str(e.value)


def test_a_declared_key_that_is_absent_reads_as_before():
    async def act(step_input):
        context = step_input.context
        assert context.get("depth") is None and context.get("depth", 3) == 3
        assert "depth" not in context and dict(context) == {}
        return StepOutput()

    flow = _flow({"context": {"optional": ["depth"]}})
    assert _run(flow, act).status == "done"


def test_a_param_needs_the_step_to_state_it_or_the_code_to_default_it():
    async def fine(step_input):
        assert step_input.params.get("depth") == 2
        assert step_input.params.get("width", None) is None
        return StepOutput()

    assert _run(_flow({"params": {"depth": 2}}), fine).status == "done"

    for ask in (lambda p: p.get("width"), lambda p: p["width"]):

        async def act(step_input, ask=ask):
            ask(step_input.params)
            return StepOutput()

        with pytest.raises(UndeclaredParamError, match="'width'"):
            _run(_flow({"params": {"depth": 2}}), act)


@pytest.mark.parametrize("then", ["goes on", "fails otherwise"])
def test_an_action_that_catches_the_refusal_still_fails(then):
    """Many actions guard a call with ``except Exception``."""

    async def act(step_input):
        try:
            step_input.context["soil"]
        except Exception:
            if then == "fails otherwise":
                raise ValueError("no soil") from None
        return StepOutput()

    with pytest.raises(UndeclaredReadError):
        _run(_flow({}), act)


def test_a_part_of_an_action_gets_the_same_view():
    async def act(step_input):
        part = step_input.adding(made=1)
        assert part.context["made"] == 1 and "made" not in dict(step_input.context)
        with pytest.raises(UndeclaredReadError):
            part.context.get("soil")
        return StepOutput()

    with pytest.raises(UndeclaredReadError):
        _run(_flow({}), act)


# ── what a step returns ──────────────────────────────────────────────


def test_returning_a_key_the_step_does_not_list_raises():
    async def act(step_input):
        return StepOutput(context_updates={"soil": "clay", "bed": 2, "depth": 1})

    flow = _flow({"publishes": ["depth"]})
    with pytest.raises(UndeclaredOutputError) as e:
        _run(flow, act)
    assert e.value.identity == ("UndeclaredOutputError", "dig", "act", "bed, soil")
    assert "publishes" in str(e.value)


def test_a_refused_return_still_gives_up_the_session_it_opened():
    seen = {}

    async def act(step_input):
        return StepOutput(
            context_updates={"inference_session_id": "s1", "soil": "clay"}
        )

    class Effects(MockEffects):
        async def end_inference_session(self, session_id):
            seen["ended"] = session_id

    with pytest.raises(UndeclaredOutputError):
        asyncio.run(
            execute_flow(
                FlowDefinition.model_validate(_flow({})),
                {},
                {"noop": _noop, "act": act},
                effects=Effects(),
            )
        )
    assert seen == {"ended": "s1"}


# ── the same, before anything runs ───────────────────────────────────


def _lint_step(action: str, **step) -> list[str]:
    flow = _flow({"action": action, **step}) | {"input": step.pop("input", {})}
    return [r.message for r in check_step_reads({"dig": flow}) if r.level == "ERROR"]


def test_lint_names_the_line_that_asks():
    (soil,) = _lint_step("handle_events", context={"required": ["mission"]})
    assert "'events'" in soil and "agent/actions/mission_actions.py:" in soil
    both = {"required": ["mission", "events"]}
    assert _lint_step("handle_events", context=both) == []


def _probe(source: str, params: dict | None = None) -> set[tuple[str, str]]:
    """The reads of an action written here, as a module of agent/ would be."""
    import linecache
    import sys
    import types

    from agent.step_reads import reads_of

    name = "agent.probe_reads"
    module = types.ModuleType(name)
    file = f"<{name}>"
    linecache.cache[file] = (len(source), None, source.splitlines(True), file)
    module.__file__ = file
    sys.modules[name] = module
    try:
        exec(compile(source, file, "exec"), module.__dict__)
        return {(r.kind, r.key) for r in reads_of(module.act, params or {})}
    finally:
        del sys.modules[name]


@pytest.mark.parametrize(
    "body, params, found",
    [
        ("step_input.context.get('a')", {}, {("context", "a")}),
        ("ctx = step_input.context or {}; ctx['a']", {}, {("context", "a")}),
        ("[step_input.context.get(k) for k in ('a', 'b')]", {}, {("context", "a"), ("context", "b")}),
        ("step_input.context.get(step_input.params.get('k', 'a'))", {"k": "b"}, {("context", "b")}),
        ("held(step_input, 'a')", {}, {("context", "a")}),
        ("step_input.params.get('a', 1)", {}, set()),
        ("step_input.params.get('a')", {}, {("param", "a")}),
        ("step_input.declares('a') and step_input.context.get('a')", {}, set()),
        ("step_input.context.get('a') if step_input.declares('a') else 1", {}, set()),
        ("step_input.params.get('on', False) and step_input.context.get('a')", {}, set()),
        ("step_input.params.get('on', False) and step_input.context.get('a')", {"on": True}, {("context", "a")}),
    ],
)  # fmt: skip
def test_the_scan_follows_what_the_code_asks(body, params, found):
    source = (
        "def held(step_input, key):\n    return step_input.context.get(key)\n\n"
        f"async def act(step_input):\n    {body}\n"
    )
    assert _probe(source, params) == found


def test_the_scan_goes_past_a_step_that_returned_for_want_of_the_key():
    source = (
        "async def act(step_input):\n"
        "    if not step_input.declares('a'):\n        return None\n"
        "    return step_input.context['a']\n"
    )
    assert _probe(source) == set()


# ── what a flow is handed ────────────────────────────────────────────


def test_a_flow_refuses_an_input_it_does_not_declare():
    flow = _flow({}, input={"required": ["site"], "optional": ["depth"]})
    inputs = {"site": "a", "depth": 1, "soil": "clay", "bed": 2}
    with pytest.raises(UndeclaredInputError) as e:
        _run(flow, _noop, inputs)
    assert e.value.identity == ("UndeclaredInputError", "dig", "", "bed, soil")
    # What the loop adds to every flow's inputs is not the caller's.
    declared = {"site": "a", "depth": 1, "_trace_cycle": 3}
    assert _run(flow, _noop, declared).status == "done"


def _tail(call: dict, context: dict, returns: dict | None = None):
    """The tail call of a step of ``dig``, with two flows it can reach."""
    caller = _flow({}, returns=returns or {})
    flows = {
        "sieve": {"required": ["site"], "optional": ["mesh"]},
        "chart": {"required": ["site"], "optional": ["last_result"]},
    }
    return loop._resolve_tail_call(
        FlowResult(status="x", context=context, steps_executed=["act"], tail_call=call),
        FlowDefinition.model_validate(caller),
        {},
        {
            name: FlowDefinition.model_validate({**_flow({}), "flow": name, "input": i})
            for name, i in flows.items()
        },
    )


COMPUTED = {
    "flow": {"$ref": "context.next"},
    "input_map": {"site": {"$ref": "context.site"}},
    "targets": {"sieve": {"mesh": {"$ref": "context.mesh"}}, "chart": {}},
}


@pytest.mark.parametrize(
    "target, handed", [("sieve", {"site": "a", "mesh": 4}), ("chart", {"site": "a"})]
)
def test_a_computed_tail_call_hands_each_flow_what_that_flow_takes(target, handed):
    outcome = _tail(COMPUTED, {"next": target, "site": "a", "mesh": 4})
    assert (outcome.target_flow, outcome.inputs) == (target, handed)


@pytest.mark.parametrize("target", ["bake", "", None])
def test_a_computed_tail_call_to_a_flow_it_does_not_list_raises(target):
    with pytest.raises(UndeclaredTargetError) as e:
        _tail(COMPUTED, {"next": target, "site": "a"})
    assert e.value.identity == (
        "UndeclaredTargetError",
        "dig",
        "act",
        str(target or ""),
    )


@pytest.mark.parametrize("target, given", [("sieve", False), ("chart", True)])
def test_the_returns_go_to_a_flow_that_takes_them(target, given):
    outcome = _tail(
        {"flow": target, "input_map": {"site": "a"}},
        {"found": 3},
        returns={"found": {"type": "number", "from": "context.found"}},
    )
    assert outcome.inputs.get("last_result") == ({"found": 3} if given else None)


def _lint_inputs(*flows: dict) -> list[str]:
    return [r.message for r in check_flow_inputs({f["flow"]: f for f in flows})]


@pytest.mark.parametrize(
    "call, named",
    [
        ({"action": "flow", "flow": "sieve", "input_map": {"site": 1, "x": 1}}, "['x']"),
        ({"action": "flow", "flow": "sieve", "params": {"y": 1}}, "['y']"),
        ({"action": "parallel", "branches": [{"flow": "sieve", "input_map": {"z": 1}}]}, "['z']"),
        ({"tail_call": {"flow": "sieve", "input_map": {"w": 1}}}, "['w']"),
        ({"tail_call": {"flow": {"$ref": "context.n"}, "input_map": {}}}, "targets"),
        ({"tail_call": {"flow": {"$ref": "context.n"}, "input_map": {"site": 1}, "targets": {"sieve": {"v": 1}}}}, "['v']"),
        ({"params": {"a": {"$ref": "input.depth"}}}, "'depth'"),
        ({"resolver": {"type": "rule", "rules": [{"condition": "input.get('bed')", "transition": "done"}]}}, "'bed'"),
    ],
)  # fmt: skip
def test_lint_names_an_input_a_flow_does_not_declare(call, named):
    sieve = {**_flow({}, input={"required": ["site"]}), "flow": "sieve"}
    (message,) = _lint_inputs(_flow(call), sieve)
    assert named in message


def test_lint_passes_what_is_declared():
    sieve = {**_flow({}, input={"required": ["site"]}), "flow": "sieve"}
    step = {
        "params": {"a": {"$ref": "input.depth"}, "b": {"$ref": "input.view"}},
        "tail_call": {
            "flow": {"$ref": "context.n"},
            "input_map": {"site": 1},
            "targets": {"sieve": {}},
        },
    }
    dig = _flow(
        step,
        input={"optional": ["depth"]},
        projections={"view": {"materializer": "x", "params": {}}},
    )
    assert _lint_inputs(dig, sieve) == []


# ── the smoke ────────────────────────────────────────────────────────


def test_the_smoke_hears_a_contract_error_inside_a_sub_flow():
    import logging

    from agent.flow_smoke import ContractWatch

    watch = ContractWatch()
    logger = logging.getLogger("agent.runtime")
    error = UndeclaredReadError(flow="dig", step="act", key="soil")
    logger.addHandler(watch)
    try:
        logger.warning("Sub-flow %s failed: %s", "dig", error)
        logger.warning("Flow %r aborted at step %r: %s", "dig", "act", error)
        logger.warning("Sub-flow %s failed: %s", "dig", ValueError("x"))
    finally:
        logger.removeHandler(watch)
    assert list(watch.errors) == [error.identity]
