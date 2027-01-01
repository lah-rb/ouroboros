"""What the linter proves of the context keys a step lists: a required one is
there on every path on which nothing failed, an optional one on some
(agent/flow_presence.py, agent/flow_lint.py check_presence)."""

from __future__ import annotations

import pytest

from agent.flow_presence import Presence
from agent.models import StepOutput


async def noop(step_input):
    return StepOutput()


async def dig(step_input):
    """Finds soil, or finds rock, or breaks the spade."""
    if step_input.context.get("x"):
        return StepOutput.failed("action", "the spade broke")
    if step_input.context.get("y"):
        return StepOutput(result={"rock": True}, context_updates={"depth": 1})
    return StepOutput(result={"rock": False}, context_updates={"depth": 1, "soil": 2})


async def count(step_input):
    return StepOutput(result={"failed": 2})


ACTIONS = {"noop": noop, "dig": dig, "count": count}
DIG = {"publishes": ["depth"], "may_publish": {"soil": "the ground is rock"}}


def _to(*rules) -> dict:
    """Rules from (condition, step) pairs; a bare step is the catch-all."""
    pairs = [("true", r) if isinstance(r, str) else r for r in rules]
    each = [{"condition": c, "transition": t} for c, t in pairs]
    return {"resolver": {"type": "rule", "rules": each}}


def _step(action="noop", required=(), optional=(), **more) -> dict:
    context = {"required": list(required), "optional": list(optional)}
    return {"action": action, "context": context, **more}


END = {"terminal": True, "status": "success"}


def _flow(steps: dict, name="yard", given=(), maybe=(), **more) -> dict:
    return {
        "flow": name,
        "entry": next(iter(steps)),
        "input": {"required": list(given), "optional": list(maybe)},
        "steps": steps,
        **more,
    }


def _faults(*flows) -> dict[tuple[str, str], str]:
    """(step, check) -> message, over the first flow."""
    presence = Presence({f["flow"]: f for f in flows}, ACTIONS)
    first = flows[0]
    return {
        (step, check): message
        for step in first["steps"]
        for check, message in presence.faults(first["flow"], step)
    }


def _reader(**lists) -> dict:
    return _step(**lists, **END)


# ── what a step returns ──────────────────────────────────────────────


@pytest.mark.parametrize(
    "lists, fault",
    [
        (DIG, None),
        ({"publishes": ["depth", "soil"]}, "output_may_be_absent"),
        ({"may_publish": {"depth": "-", "soil": "-"}}, "output_always_there"),
    ],
)
def test_the_lists_say_what_the_source_shows(lists, fault):
    found = _faults(_flow({"act": _step("dig", **lists, **END)}))
    assert list(found) == ([("act", fault)] if fault else [])


def test_a_rule_on_a_failure_does_not_read_a_count():
    step = _step("count", **_to(("result.failed == true", "done"), "done"))
    found = _faults(_flow({"act": step, "done": _reader()}))
    assert ("act", "failed_is_a_count") in found


# ── the three presence rules ─────────────────────────────────────────


def _after_dig(rules, **lists) -> dict:
    # A broken spade goes where whatever else is left goes.
    to = rules["resolver"]["rules"][-1]["transition"]
    act = _step("dig", **DIG, **rules, on_failed={"to": to, "because": "so"})
    return _flow({"act": act, "read": _reader(**lists)})


@pytest.mark.parametrize(
    "lists, fault",
    [
        ({"required": ["depth"]}, None),
        ({"optional": ["depth"]}, None),  # a broken spade gives no depth
        ({"optional": ["soil"]}, None),
        ({"required": ["soil"]}, "required_unproved"),
        ({"optional": ["bones"]}, "optional_never_there"),
        ({"required": ["bones"]}, "required_unproved"),
        ({"required": ["inference_session_id"]}, None),
    ],
)
def test_a_list_agrees_with_the_paths(lists, fault):
    found = _faults(_after_dig(_to("read"), **lists))
    assert list(found) == ([("read", fault)] if fault else [])


def test_an_optional_key_every_path_delivers_is_required():
    flow = _flow({"read": _reader(optional=["site"])}, given=["site"])
    assert list(_faults(flow)) == [("read", "optional_always_there")]
    flow = _flow({"read": _reader(optional=["site"])}, maybe=["site"])
    assert _faults(flow) == {}


def test_an_unproved_key_names_a_path_without_it():
    steps = {
        "ask": _step(**_to(("result.x", "act"), "read")),
        "act": _step("dig", **DIG, **_to("read")),
        "read": _reader(required=["depth"]),
    }
    found = _faults(_flow(steps))
    assert "ask -> read" in found["read", "required_unproved"]


def test_a_failure_does_not_unprove_what_comes_after():
    """The step refuses to start without it, and the flow fails there."""
    assert _faults(_after_dig(_to("read"), required=["depth"])) == {}


# ── routes ───────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "condition",
    [
        "result.rock == false",
        "context.get('soil')",
        "context.get('soil') is not None",
        "context.get('soil', 0) == 2",
        "not (not context.get('soil'))",
        "result.rock == false and context.get('depth') == 1",
    ],
)
def test_a_route_proves_what_its_condition_needs(condition):
    flow = _after_dig(_to((condition, "read"), "done"), required=["soil"])
    flow["steps"]["done"] = _reader()
    assert _faults(flow) == {}


def test_a_later_rule_knows_the_earlier_one_did_not_hold():
    flow = _after_dig(
        _to(("not context.get('soil')", "done"), "read"), required=["soil"]
    )
    flow["steps"]["done"] = _reader()
    assert _faults(flow) == {}


def test_a_route_on_a_key_no_path_provides_is_not_taken():
    flow = _after_dig(_to(("context.get('bones')", "read"), "done"), required=["bones"])
    flow["steps"]["done"] = _reader()
    assert _faults(flow) == {}


def test_two_keys_that_come_together_are_known_to():
    """What one path alone provides is there wherever a route asks for a part
    of it, however many steps later."""
    steps = {
        "ask": _step(**_to(("result.x", "act"), "wait")),
        "act": _step("dig", **DIG, **_to("wait")),
        "wait": _step(**_to(("context.get('soil')", "read"), "done")),
        "read": _reader(required=["depth"]),
        "done": _reader(),
    }
    assert _faults(_flow(steps)) == {}


def test_a_key_returned_as_none_is_gone():
    async def clears(step_input):
        return StepOutput(context_updates={"site": None})

    step = _step("clears", may_publish={"site": "it was sold"}, **_to("read"))
    flow = _flow({"act": step, "read": _reader(required=["site"])}, given=["site"])
    presence = Presence({"yard": flow}, {**ACTIONS, "clears": clears})
    assert [c for c, _ in presence.faults("yard", "read")] == ["required_unproved"]


# ── a menu, a sub-flow ───────────────────────────────────────────────


def _menu(**transitions) -> dict:
    turn = {
        "response_shape": "menu_compound",
        "response": {
            "publish_selection": "pick",
            "options": {"dig": {"arg": {"name": "where"}}, "rest": {}},
        },
        "transitions": {"default": "done", "no_answer": "done", **transitions},
    }
    return _step("inference", turn=turn)


def test_a_menu_gives_its_choice_and_the_argument_of_the_option_taken():
    steps = {
        "ask": _menu(options={"dig": "read", "rest": "idle"}),
        "read": _reader(required=["pick", "pick_arg", "inference_response"]),
        "idle": _reader(required=["pick", "pick_arg"]),
        "done": _reader(required=["pick"]),
    }
    found = _faults(_flow(steps))
    assert sorted(found) == [
        ("done", "required_unproved"),
        ("idle", "required_unproved"),
    ]


async def fill(step_input):
    if step_input.context.get("x"):
        return StepOutput(context_updates={"depth": 1})
    return StepOutput(context_updates={"depth": 1, "soil": 2})


def _brings(*names, **ends) -> dict:
    """A flow's ``returns`` and ``ends``, each value under its own name."""
    return {"returns": {n: {"from": f"context.{n}"} for n in names}, "ends": ends}


CHILD = _flow(
    {"act": _step("fill", **DIG, **END)},
    name="hole",
    **_brings("depth", "soil", success={"returns": ["depth"]}),
)


@pytest.mark.parametrize(
    "lists, fault",
    [
        (DIG, None),
        ({"publishes": ["depth", "soil"]}, "output_may_be_absent"),
        ({"may_publish": {"depth": "-"}}, "output_always_there"),
    ],
)
def test_a_sub_flow_step_lists_what_the_childs_endings_have(lists, fault):
    step = _step("flow", flow="hole", input_map={}, **lists, **END)
    flows = {"yard": _flow({"act": step}), "hole": CHILD}
    presence = Presence(flows, {**ACTIONS, "fill": fill})
    found = [check for check, _ in presence.faults("yard", "act")]
    assert found == ([fault] if fault else [])


def _calls(value) -> list[tuple[str, str]]:
    child = _flow({"end": _reader()}, name="hole", given=["site"])
    step = _step("flow", flow="hole", input_map=value, **END)
    flow = _flow({"act": step}, maybe=["site"], given=["yard"])
    return list(
        Presence({"yard": flow, "hole": child}, ACTIONS).lost_inputs("yard", "act")
    )


@pytest.mark.parametrize(
    "value, lost",
    [
        ({"site": "a"}, False),
        ({"site": {"$ref": "input.yard"}}, False),
        ({"site": {"$ref": "input.site", "default": ""}}, False),
        ({"site": {"$ref": "input.site", "fallback": [{"$ref": "input.yard"}]}}, False),
        ({"site": {"$ref": "input.site"}}, True),
        ({"site": None}, True),
        ({}, True),
    ],
)
def test_a_call_hands_every_input_the_flow_requires(value, lost):
    assert _calls(value) == ([("hole", "site")] if lost else [])


@pytest.mark.parametrize(
    "calls, found",
    [
        ([{"site": "a"}, {"site": {"$ref": "input.yard"}}], ["site"]),
        ([{"site": {"$ref": "input.site", "default": ""}}], ["site"]),
        ([{"site": "a"}, {"site": {"$ref": "input.site"}}], []),
        ([{"site": "a"}, {}], []),
        ([], []),
    ],
)
def test_an_optional_input_that_every_call_hands_is_required(calls, found):
    hole = _flow({"end": _reader()}, name="hole", maybe=["site", "light"])
    steps = {
        f"act{i}": _step("flow", flow="hole", input_map=handed, **END)
        for i, handed in enumerate(calls)
    }
    yards = {
        f"yard{i}": {**_flow({at: step}, maybe=["site"], given=["yard"]), "entry": at}
        for i, (at, step) in enumerate(steps.items())
    }
    told = list(Presence({**yards, "hole": hole}, ACTIONS).handed_always())
    assert [key for _, key, _ in told] == found
    assert all(flow == "hole" and len(by) == len(calls) for flow, _, by in told)


@pytest.mark.parametrize(
    "ends, faults",
    [
        # The flow's end asks for them after a failure too.
        ({"success": {"returns": ["soil"]}}, {"return_unproved"}),
        ({"success": {"may_return": {"soil": "it broke"}}}, set()),
        ({"success": {"may_return": {"clay": "it broke"}}}, {"return_never_there"}),
        ({"success": {"may_return": {"depth": "it broke"}}}, set()),
        ({"success": {"returns": ["site"]}}, set()),
        ({"success": {"may_return": {"site": "-"}}}, {"return_always_there"}),
        ({}, {"ending_undeclared"}),
        ({"success": {}, "lost": {}}, {"ending_unused"}),
        ({"success": {"returns": ["rock"]}}, {"return_undeclared"}),
    ],
)
def test_an_ending_brings_what_the_paths_to_it_have(ends, faults):
    named = {
        n
        for e in ends.values()
        for n in (*e.get("returns", []), *e.get("may_return", {}))
    }
    flow = _flow(
        {"act": _step("dig", **DIG, **END)},
        given=["site"],
        **_brings(*(named - {"rock"}), **ends),
    )
    found = Presence({"yard": flow}, ACTIONS).ending_faults("yard")
    assert {check for _, check, _ in found} == faults


def test_a_return_no_ending_brings_is_one_nobody_gets():
    flow = _flow({"act": _step("dig", **DIG, **END)}, **_brings("depth", success={}))
    found = list(Presence({"yard": flow}, ACTIONS).ending_faults("yard"))
    assert [check for _, check, _ in found] == ["return_unlisted"]


def test_a_failed_ending_needs_no_mention():
    stop = {**_step("dig", **DIG), "terminal": True, "status": "failed"}
    flow = _flow({"act": stop})
    assert list(Presence({"yard": flow}, ACTIONS).ending_faults("yard")) == []
