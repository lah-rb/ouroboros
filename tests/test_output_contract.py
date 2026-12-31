"""The dry run that prices enforcing a step's `publishes`
(dev/output_contract): what an action can return, read from its source; the
findings over a flow; and the runtime's merge observer, off by default.
"""

import ast
import json

import pytest

from agent import runtime
from agent.actions.registry import ActionRegistry
from agent.effects.mock import MockEffects
from agent.models import FlowDefinition, StepOutput
from dev.output_contract import findings as fnd
from dev.output_contract.observer import Recorder
from dev.output_contract.returns import Keys, action_outputs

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
    if not step_input.effects:
        return StepOutput(result={"status": "failed"})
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
    mode = (step_input.params.get("mode") or "route").strip().lower()
    updates = {}
    if mode == "facts":
        updates["facts"] = 1
    return StepOutput(context_updates=updates)


async def from_the_model(step_input):
    data = json.loads(step_input.context["raw"])
    return StepOutput(context_updates={k: v for k, v in data.items()})


@pytest.fixture(autouse=True)
def _this_file_is_source(monkeypatch):
    """The walk follows calls inside agent/ only; here, inside this file too."""
    from dev.output_contract import returns

    monkeypatch.setattr(returns, "AGENT_DIR", returns.AGENT_DIR.parent)


class TestReturns:
    def test_branch_keys_are_possible_and_literal_loops_are_sure(self):
        (out,) = action_outputs(branches)
        assert out.updates.must == {"always", "p", "q"}
        assert out.updates.may == {"always", "sometimes", "p", "q"}
        assert not out.updates.opaque

    def test_each_return_path_is_its_own_output(self):
        failed, done = action_outputs(two_returns)
        assert failed.updates == Keys() and fnd.is_failure(failed)
        assert done.updates.must == {"a", "b"} and not fnd.is_failure(done)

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

    def test_keys_that_are_not_in_the_source_are_named_as_unseen(self):
        (out,) = action_outputs(from_the_model)
        assert out.updates.opaque


# ── findings over a flow ─────────────────────────────────────────────


def _step(action, publishes=(), to=None, required=(), optional=(), rules=None, **more):
    step = {
        "action": action,
        "description": "",
        "publishes": list(publishes),
        "context": {"required": list(required), "optional": list(optional)},
        **more,
    }
    if to:
        rules = [{"condition": "true", "transition": to}]
    if rules:
        step["resolver"] = {"type": "rule", "rules": rules}
    else:
        step.update(terminal=True, status="success")
    return step


def _flow(name, steps, returns=None):
    return {
        "flow": name,
        "version": 1,
        "description": "",
        "input": {"required": [], "optional": []},
        "entry": next(iter(steps)),
        "steps": steps,
        "returns": returns or {},
    }


async def noop(step_input):
    return StepOutput()


ACTIONS = {
    "branches": branches,
    "two_returns": two_returns,
    "by_param": by_param,
    "noop": noop,
}


def _findings(*flows):
    world = fnd.World({f["flow"]: f for f in flows}, ACTIONS)
    return {(f.kind, f.step, f.key): f for f in world.findings()}


class TestFindings:
    def test_undeclared_key_is_a_declaration_a_removal_or_a_defect(self):
        found = _findings(
            _flow(
                "f",
                {
                    "one": _step("branches", ["always"], to="two"),
                    "two": _step("noop", ["q"], optional=["p"], rules=None),
                },
                returns={"q": {"from": "context.q", "optional": True}},
            )
        )
        assert found[("undeclared", "one", "sometimes")].verdict == "b"
        p = found[("undeclared", "one", "p")]
        assert p.verdict == "b" and p.readers == ["two:declared-only"]
        q = found[("undeclared", "one", "q")]
        assert q.verdict == "a" and "two" in q.why
        assert ("undeclared", "one", "always") not in found

    def test_a_key_read_and_declared_by_no_step_is_a_defect(self):
        found = _findings(
            _flow(
                "f",
                {"one": _step("by_param", params={"output_key": "k"})},
                returns={"k": {"from": "context.k", "optional": True}},
            )
        )
        assert found[("undeclared", "one", "k")].verdict == "c"

    def test_missing_output_is_charged_only_where_its_return_can_route(self):
        rules = [
            {"condition": "result.status == 'failed'", "transition": "end"},
            {"condition": "true", "transition": "use"},
        ]
        found = _findings(
            _flow(
                "f",
                {
                    "one": _step("two_returns", ["a", "b"], rules=rules),
                    "use": _step("noop", required=["a"], to="end"),
                    "end": _step("noop"),
                },
            )
        )
        # The only return without `a` is a failure, and it never reaches `use`.
        assert not [k for k in found if k[0] == "missing"]

    def test_a_required_key_some_success_path_lacks_is_a_defect(self):
        found = _findings(
            _flow(
                "f",
                {
                    "one": _step("branches", ["always", "sometimes", "p", "q"], to="u"),
                    "u": _step("noop", required=["sometimes"]),
                },
            )
        )
        assert [(k, f.verdict) for k, f in found.items()] == [
            (("missing", "one", "sometimes"), "c")
        ]

    def test_a_declaration_the_action_never_fulfils(self):
        found = _findings(_flow("f", {"one": _step("noop", ["ghost"])}))
        assert found[("never", "one", "ghost")].verdict == "b"

    def test_a_parent_reads_a_key_its_child_never_declared(self):
        child = _flow("child", {"one": _step("by_param", params={"output_key": "k"})})
        parent = _flow("parent", {"call": _step("flow", ["k"], flow="child")})
        found = _findings(child, parent)
        assert found[("undeclared", "one", "k")].readers == ["parent parent.call"]
        assert ("never", "call", "k") not in found

    @pytest.mark.parametrize(
        "condition, result, expected",
        [
            ("result.n > 0", {"n": 0}, ["b"]),
            ("result.s == 'x'", {"s": "x"}, ["a"]),
            ("result.s == 'x' and context.y", {"s": "z"}, ["b"]),
            ("result.gone", {}, ["b"]),
            ("result.m.status == 'x'", {"m": None}, []),
            ("context.y", {}, ["a", "b"]),
        ],
    )
    def test_routes_follow_what_the_result_is_known_to_hold(
        self, condition, result, expected
    ):
        keys = Keys()
        for k, v in result.items():
            keys = keys.with_key(k, v)
        step = _step(
            "noop",
            rules=[
                {"condition": condition, "transition": "a"},
                {"condition": "true", "transition": "b"},
            ],
        )
        assert fnd.targets_of(step, keys) == expected


# ── the runtime's observer ───────────────────────────────────────────


@pytest.fixture
def observed():
    seen = []
    runtime.observe_merges(lambda *a: seen.append(a))
    yield seen
    runtime.observe_merges(None)


def _registry():
    registry = ActionRegistry()
    for name, fn in ACTIONS.items():
        registry.register(name, fn)
    return registry


async def _run(flow):
    return await runtime.execute_flow(
        FlowDefinition.model_validate(flow), {}, _registry(), effects=MockEffects()
    )


class TestObserver:
    @pytest.mark.asyncio
    async def test_sees_each_merge_before_it_happens(self, observed):
        flow = _flow("f", {"one": _step("branches", to="two"), "two": _step("noop")})
        await _run(flow)
        assert [(f.flow, step) for f, step, _, _ in observed] == [
            ("f", "one"),
            ("f", "two"),
        ]
        assert observed[0][2].context_updates["always"] == 1

    @pytest.mark.asyncio
    async def test_off_by_default_and_changes_nothing(self):
        assert runtime._merge_observer is None
        flow = _flow("f", {"one": _step("branches")})
        plain = await _run(flow)
        recorder = Recorder({})
        with recorder.installed():
            watched = await _run(flow)
        assert runtime._merge_observer is None
        # projection_ms is a clock reading, the one field two runs differ in.
        assert watched.model_dump(exclude={"projection_ms"}) == plain.model_dump(
            exclude={"projection_ms"}
        )

    @pytest.mark.asyncio
    async def test_records_undeclared_and_missing_by_step(self):
        flow = _flow("f", {"one": _step("branches", ["always", "sometimes"])})
        recorder = Recorder({"f": flow})
        with recorder.installed():
            await _run(flow)
            await _run(flow)
        rows = {(r["kind"], r["key"]): r for r in recorder.rows()}
        assert set(rows) == {
            ("undeclared", "p"),
            ("undeclared", "q"),
            ("missing", "sometimes"),
        }
        assert all(r["count"] == 2 and r["shipped"] for r in rows.values())

    @pytest.mark.asyncio
    async def test_a_flow_a_test_wrote_is_told_from_the_shipped_one(self):
        flow = _flow("f", {"one": _step("branches")})
        recorder = Recorder({"f": _flow("f", {"one": _step("noop")})})
        with recorder.installed():
            await _run(flow)
        assert recorder.rows() and not any(r["shipped"] for r in recorder.rows())


# ── the shipped flows ────────────────────────────────────────────────


def test_every_registered_action_can_be_read():
    """An action the walk cannot follow would make the price silently low:
    one that builds its keys at run time is named here."""
    from dev.output_contract.findings import load_world

    world = load_world()
    lost = sorted(
        {
            name
            for name, fn in world.actions.items()
            for out in action_outputs(fn, {})
            if out.updates.opaque
        }
    )
    assert lost == ["parse_inference_json"]


def test_lint_flows_does_not_run_the_dry_run():
    from agent import flow_lint

    tree = ast.parse(open(flow_lint.__file__).read())
    names = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [n for n in names if n and n.startswith("dev")]
