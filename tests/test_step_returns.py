"""What an action can return, read from its source (agent/step_returns.py)."""

import json

import pytest

from agent import step_returns
from agent.models import Failure, StepOutput
from agent.step_returns import Keys, action_outputs

# ── actions the source walk reads ────────────────────────────────────


def _helper(step_input, extra):
    updates = {"turn": 1}
    updates.update(extra)
    _queue(updates)
    return StepOutput(result={"ok": True}, context_updates=updates)


def _queue(updates):
    updates["queued"] = True


async def branches(step_input):
    updates = {"always": 1}
    if step_input.context.get("x"):
        updates["sometimes"] = 2
    for key in ("p", "q"):
        updates[key] = key
    return StepOutput(result={"done": True}, context_updates=updates)


async def two_returns(step_input):
    if step_input.context.get("x"):
        return StepOutput.failed("action", "it broke", result={"n": 1})
    return StepOutput(result={"status": "done"}, context_updates={**{"a": 1}, "b": 2})


async def through_a_helper(step_input):
    return _helper(step_input, {"note": "n"})


async def through_an_alias(step_input):
    out = _helper(step_input, {})
    updates = out.context_updates or {}
    updates["late"] = 1
    return out


async def by_param(step_input):
    name = step_input.params.get("output_key", "collected")
    return StepOutput(context_updates={name: []})


async def by_mode(step_input):
    mode = str(step_input.params.get("mode", "route") or "route").strip().lower()
    updates = {}
    if mode == "facts":
        updates["facts"] = 1
    return StepOutput(context_updates=updates)


async def by_flag(step_input):
    launch = str(step_input.params.get("launch", "") or "").strip()
    updates = {"log": []} if step_input.params.get("keep", True) else {}
    if launch and step_input.effects:
        updates["launched"] = launch
    return StepOutput(context_updates=updates)


async def from_the_model(step_input):
    data = json.loads(step_input.context["raw"])
    return StepOutput(context_updates={k: v for k, v in data.items()})


@pytest.fixture(autouse=True)
def _this_file_is_source(monkeypatch):
    """The walk follows calls inside agent/ only; here, inside this file too."""
    monkeypatch.setattr(step_returns, "AGENT_DIR", step_returns.AGENT_DIR.parent)


class TestReturns:
    def test_branch_keys_are_possible_and_literal_loops_are_sure(self):
        (out,) = action_outputs(branches)
        assert out.updates.must == {"always", "p", "q"}
        assert out.updates.may == {"always", "sometimes", "p", "q"}
        assert not out.updates.opaque

    def test_each_return_path_is_its_own_output(self):
        failed, done = action_outputs(two_returns)
        assert failed.updates == Keys() and failed.failed
        assert done.updates.must == {"a", "b"} and not done.failed

    def test_a_helper_that_builds_the_output_and_one_that_adds_a_key(self):
        (out,) = action_outputs(through_a_helper)
        assert out.updates.must == {"turn", "note", "queued"}

    def test_a_name_for_the_updates_writes_into_the_output(self):
        (out,) = action_outputs(through_an_alias)
        assert "late" in out.updates.must

    def test_a_key_named_by_a_param_is_read_from_the_step(self):
        (out,) = action_outputs(by_param, {"output_key": "commands"})
        assert out.updates.must == {"commands"}
        (out,) = action_outputs(by_param, {})
        assert out.updates.must == {"collected"}

    @pytest.mark.parametrize(
        "params, keys", [({}, set()), ({"mode": "facts"}, {"facts"})]
    )
    def test_a_branch_the_steps_param_rules_out_is_not_walked(self, params, keys):
        (out,) = action_outputs(by_mode, params)
        assert out.updates.must == out.updates.may == keys

    @pytest.mark.parametrize(
        "params, keys",
        [
            ({}, {"log"}),
            ({"keep": False}, set()),
            ({"keep": False, "launch": "run"}, {"launched"}),
            ({"launch": {"$ref": "input.launch"}}, {"log", "launched"}),
        ],
    )
    def test_a_flag_or_an_empty_param_rules_its_branch_out(self, params, keys):
        assert (
            set().union(*(o.updates.may for o in action_outputs(by_flag, params)))
            == keys
        )

    def test_keys_that_are_not_in_the_source_are_named_as_unseen(self):
        (out,) = action_outputs(from_the_model)
        assert out.updates.opaque


# ── a value that may be None ─────────────────────────────────────────


def _found(name: str) -> str | None:
    return name or None


async def may_be_none(step_input):
    context = step_input.context
    return StepOutput(
        context_updates={
            "none": None,
            "got": context.get("x"),
            "defaulted": context.get("x", ""),
            "or_else": context.get("x") or "",
            "looked_up": _found("x"),
            "design": context.get("mission").architecture,
            "given": context.get("mission"),
        }
    )


def test_a_value_that_may_be_none_is_not_returned_for_certain():
    (out,) = action_outputs(may_be_none, {}, required=frozenset({"mission"}))
    assert out.updates.must == {"defaulted", "or_else", "given"}
    assert out.cleared == {"none"}


async def looks_first(step_input):
    found = step_input.context.get("x")
    if found is None:
        return StepOutput()
    return StepOutput(context_updates={"x": found})


def test_a_value_tested_for_none_is_there_after_the_test():
    bare, full = action_outputs(looks_first)
    assert (bare.updates.must, full.updates.must) == (frozenset(), {"x"})


async def guards(step_input):
    if not step_input.effects or not step_input.context.get("mission"):
        return StepOutput()
    return StepOutput(context_updates={"x": 1})


def test_what_the_runtime_guarantees_rules_a_guard_out():
    """The effects are there, and so is a context key the step requires."""
    (out,) = action_outputs(guards, {}, required=frozenset({"mission"}))
    assert out.updates.must == {"x"}
    assert len(action_outputs(guards, {})) == 2


async def at_times_failed(step_input):
    why = None if step_input.context.get("x") else Failure(kind="limit", message="m")
    return StepOutput(context_updates={"x": 1}, failure=why)


def test_a_return_that_may_be_a_failure_is_two_returns():
    assert sorted(o.failed for o in action_outputs(at_times_failed)) == [False, True]


# ── loops ────────────────────────────────────────────────────────────


async def leaves_the_loop(step_input):
    while (found := step_input.context.get("x")) is not None:
        if found:
            break
    else:
        return StepOutput(result={"found": False})
    return StepOutput(result={"found": True}, context_updates={"x": found})


def test_a_break_leaves_the_loop_past_its_else():
    found = {dict(o.result.values)["found"] for o in action_outputs(leaves_the_loop)}
    assert found == {True, False}


async def skips_a_turn(step_input):
    updates = {}
    for name in step_input.context.get("names") or []:
        if not name:
            continue
        updates["named"] = name
    return StepOutput(context_updates=updates)


def test_a_key_set_in_a_turn_that_may_be_skipped_is_only_possible():
    (out,) = action_outputs(skips_a_turn)
    assert (out.updates.must, out.updates.may) == (frozenset(), {"named"})


# ── the shipped actions ──────────────────────────────────────────────


def test_every_registered_action_can_be_read():
    """An action the walk cannot follow would prove nothing about its step: one
    that builds its keys at run time is named here."""
    from agent.actions.registry import build_action_registry

    registry = build_action_registry()
    lost = sorted(
        name
        for name in registry.name_map()
        if any(o.updates.opaque for o in action_outputs(registry.get(name), {}))
    )
    assert lost == ["parse_inference_json"]
