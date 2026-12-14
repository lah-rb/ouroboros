"""In-graph task router (the `classify` flow) — full-local autonomy.

Pins the routing plumbing: `auto` resolves to the classify entry flow;
persist_routing writes the menu choices onto the mission (defaulting to
ops/plain, seeding pending_directive for code_core) and hands off on the picked
flow_set; the compiled classify flow has the two menu turns + tail-call handoffs
wired to the right targets; and the config validators accept `auto`.
"""

from __future__ import annotations

import json
import os

import pytest

from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import MissionConfig, MissionState

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _mission(**cfg) -> MissionState:
    return MissionState(
        objective="the scripts fail; debug and fix them across the repo",
        status="active",
        config=MissionConfig(working_directory="/w", flow_set="auto", **cfg),
    )


def _si(mission, effects, **ctx) -> StepInput:
    return StepInput(
        context={"mission": mission, **ctx},
        inputs={},
        params={},
        meta=FlowMeta(flow_name="classify", step_id="persist_routing"),
        effects=effects,
    )


# ── auto → classify entry ─────────────────────────────────────────────


def test_auto_flow_set_registered_and_entry_is_classify():
    from agent.flow_sets import FLOW_SETS, get_flow_set

    assert "auto" in FLOW_SETS
    assert get_flow_set("auto").entry_flow == "classify"
    # concrete sets are unchanged (explicit config still routes directly)
    assert get_flow_set("code_core").entry_flow == "mission_control"
    assert get_flow_set("ops").entry_flow == "ops_control"


def test_yaml_config_accepts_auto():
    from agent.mission_config import MissionYAMLConfig

    cfg = MissionYAMLConfig(objective="do the thing", flow_set="auto")  # must not raise
    assert cfg.flow_set == "auto"


# ── persist_routing ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_persist_routing_writes_choices_findings_and_seeds_directive():
    from agent.actions.mission_actions import action_persist_routing

    m = _mission()
    fx = MockEffects(mission=m)
    out = await action_persist_routing(
        _si(
            m,
            fx,
            routed_flow_set="code_core",
            routed_profile="repair",
            router_findings="Diffuse fix across sql/compiler.py and query.py.",
        )
    )
    assert m.config.flow_set == "code_core"
    assert m.config.task_profile == "repair"
    # code_core adopts the workspace → pending_directive seeded from objective
    assert m.pending_directive == m.objective
    # the router's findings persist for the routed flow's prompts (warm start)
    assert "Diffuse fix" in m.router_findings
    assert out.result["flow_set"] == "code_core"  # handoff resolver reads this


@pytest.mark.asyncio
async def test_persist_routing_ops_does_not_seed_directive():
    from agent.actions.mission_actions import action_persist_routing

    m = _mission()
    fx = MockEffects(mission=m)
    out = await action_persist_routing(
        _si(m, fx, routed_flow_set="ops", routed_profile="answer")
    )
    assert m.config.flow_set == "ops"
    assert m.config.task_profile == "answer"
    assert not m.pending_directive
    assert out.result["flow_set"] == "ops"


@pytest.mark.asyncio
async def test_no_repair_floor_ops_repair_stays_ops():
    # The deterministic repair floor is REMOVED — the exploratory conclude_route
    # already decided informed. A repair the router judged localized → ops stays
    # ops (langcodes: ops 3/3 vs code_core 1/3). No post-hoc override.
    from agent.actions.mission_actions import action_persist_routing

    m = _mission()
    fx = MockEffects(mission=m)
    out = await action_persist_routing(
        _si(m, fx, routed_flow_set="ops", routed_profile="repair")
    )
    assert m.config.flow_set == "ops"  # NOT forced to code_core
    assert m.config.task_profile == "repair"
    assert out.result["method"] == "llm"  # the router's own choice, no floor


@pytest.mark.asyncio
async def test_persist_routing_defaults_ops_plain_on_no_selection():
    # no_answer path: neither choice published → safe (ops, plain) default.
    from agent.actions.mission_actions import action_persist_routing

    m = _mission()
    fx = MockEffects(mission=m)
    out = await action_persist_routing(_si(m, fx))
    assert m.config.flow_set == "ops"
    assert m.config.task_profile == "plain"
    assert out.result["method"] == "default"


@pytest.mark.asyncio
async def test_persist_routing_rejects_invalid_labels():
    from agent.actions.mission_actions import action_persist_routing

    m = _mission()
    fx = MockEffects(mission=m)
    await action_persist_routing(
        _si(m, fx, routed_flow_set="banana", routed_profile="nonsense")
    )
    assert m.config.flow_set == "ops"
    assert m.config.task_profile == "plain"


# ── router session open / conclude retries (transient-busy + malformed) ─


class _SessionEffects(MockEffects):
    """Controls start_inference_session failures + session_inference texts."""

    def __init__(self, *, open_fails=0, conclude_texts=None, **kw):
        super().__init__(**kw)
        self._open_fails = open_fails
        self._open_calls = 0
        self._conclude_texts = list(conclude_texts or [])
        self.ended: list = []

    async def start_inference_session(self, *a, **k):
        self._open_calls += 1
        if self._open_calls <= self._open_fails:
            raise RuntimeError(
                "Start session failed: All inference instances are busy — "
                "try again later (active=1, limit=1)"
            )
        return "router-sess-1"

    async def session_inference(self, session_id, prompt, config=None, **k):
        text = (
            self._conclude_texts.pop(0)
            if self._conclude_texts
            else '```json\n{"flow_set":"ops","profile":"plain","findings":""}\n```'
        )

        class _R:
            pass

        r = _R()
        r.text = text
        return r

    async def end_inference_session(self, *a, **k):
        self.ended.append(a)


@pytest.mark.asyncio
async def test_open_router_session_no_client_retry_defaults_on_busy():
    # start_inference_session already WAITS backend_timeout server-side, so a
    # client retry just re-waits — NO client retry here. A busy open (leaked
    # session on the pool) falls to the (ops, plain) default; the leak itself is
    # fixed at the source by draining open sessions on mission exit.
    import agent.actions.router_actions as ra

    m = _mission()
    fx = _SessionEffects(open_fails=1, mission=m)  # one failure, no retry
    out = await ra.action_open_router_session(_si(m, fx))
    assert out.result["session_started"] is False
    assert fx._open_calls == 1  # single attempt — did NOT re-wait/re-try


@pytest.mark.asyncio
async def test_conclude_route_retries_malformed_then_parses():
    from agent.actions.router_actions import action_conclude_route

    m = _mission()
    fx = _SessionEffects(
        conclude_texts=[
            "sorry, thinking out loud, no json here",  # attempt 1: unparseable
            '```json\n{"flow_set":"code_core","profile":"repair","findings":"diffuse fix"}\n```',
        ],
        mission=m,
    )
    out = await action_conclude_route(_si(m, fx, router_session_id="s1"))
    assert out.context_updates["routed_flow_set"] == "code_core"  # recovered on retry
    assert out.context_updates["routed_profile"] == "repair"
    assert out.result["method"] == "llm"


# ── compiled classify flow wiring ─────────────────────────────────────


def _classify():
    steps = json.load(open(os.path.join(_ROOT, "flows", "compiled.json")))
    assert "classify" in steps, "classify flow missing from compiled.json"
    return steps["classify"]["steps"]


# The classify flow run whole, its model turns scripted: the scout reads or
# runs, concludes, and the route is persisted and handed off. The two handoffs
# are terminal stubs whose status names the step (their tail calls are
# checked against the compiled step after the run).
_ROUTES = {
    "a repo with a red test goes to code_core": (
        ('{"choice": "read_file", "path": "README.md"}', "do_read"),
        '{"flow_set": "code_core", "profile": "repair", "findings": "a red test"}',
        "handoff_code_core",
        "ingest_workspace",
    ),
    "a one-off question goes to ops": (
        ('{"choice": "run_command", "command": "ls"}', "do_run"),
        '{"flow_set": "ops", "profile": "plain", "findings": "no code here"}',
        "handoff_ops",
        "ops_control",
    ),
}


@pytest.mark.parametrize("case", list(_ROUTES))
def test_classify_scouts_routes_releases_its_session_and_hands_off(case):
    import asyncio

    from agent.actions.registry import build_action_registry
    from agent.models import FlowDefinition
    from agent.runtime import execute_flow
    from tests.conftest import compiled_flow

    (scout, scout_step), conclusion, handoff, controller = _ROUTES[case]
    m = _mission()
    fx = MockEffects(
        mission=m,
        files={"README.md": "# parser\nrun pytest\n"},
        inference_responses=[
            f"```json\n{reply}\n```"
            for reply in (scout, '{"choice": "conclude"}', conclusion)
        ],
    )
    flow = compiled_flow("classify")
    # The scout menu offers no way to write.
    options = flow["steps"]["explore"]["turn"]["response"]["options"]
    assert set(options) == {"run_command", "read_file", "conclude"}
    end = {"action": "noop", "description": "end", "terminal": True}
    for name in ("handoff_code_core", "handoff_ops"):
        flow["steps"][name] = {**end, "status": name}
    result = asyncio.run(
        execute_flow(
            flow_def=FlowDefinition.model_validate(flow),
            inputs={"mission_id": "m"},
            action_registry=build_action_registry(),
            effects=fx,
            max_steps=40,
        )
    )
    steps = result.steps_executed
    assert result.status == handoff, steps
    assert scout_step in steps
    # The router frees its memoryful session before the handoff, or the
    # single-instance LLMVP pool leaks and later missions default without
    # exploring (swe-tb-router-3).
    assert steps.index("end_router_session") < steps.index("persist_routing")
    assert fx.call_count("end_inference_session") == 1
    routed = json.loads(conclusion)
    assert (result.context["routed_flow_set"], result.context["router_findings"]) == (
        routed["flow_set"],
        routed["findings"],
    )
    assert (
        compiled_flow("classify")["steps"][handoff]["tail_call"]["flow"] == controller
    )


def test_classify_budget_gate_bounds_the_scout():
    from agent.resolvers.rule import resolve_rule

    s = _classify()
    budget = s["open_router_session"]["params"]["tool_budget"]

    class _Out:
        result: dict = {}

    def _route(ctx):
        return resolve_rule(
            s["check_budget"]["resolver"], step_output=_Out(), context=ctx, meta={}
        )

    assert _route({"router_turn": budget - 1}) == "explore"
    assert _route({"router_turn": budget}) == "conclude_route"
    assert _route({"router_turn": 0, "router_corrections": 4}) == "conclude_route"
    assert _route({}) == "explore"  # a fresh loop
    # every scout lap passes the gate
    for step in ("do_run", "do_read"):
        assert s[step]["resolver"]["rules"] == [
            {"condition": "true", "transition": "check_budget"}
        ]


def test_router_findings_threaded_into_downstream_prompts():
    # the warm-start hand-off: replan (both decompose) + ops charter surface it
    flows = json.load(open(os.path.join(_ROOT, "flows", "compiled.json")))
    for flow, step in (
        ("replan", "decompose_directive"),
        ("replan", "decompose_repair"),
        ("ops_task", "plan_charter"),
    ):
        ck = flows[flow]["steps"][step]["prompt_template"]["context_keys"]
        assert "router_findings" in ck, f"{flow}.{step} missing router_findings"


# ── answer-profile override (the chess-best-move trap) ────────────────


@pytest.mark.asyncio
async def test_conclude_route_answer_profile_downgrades_code_core_to_ops():
    # Canary 2026-07-21 (reproduced on rerun): an ANSWER end state routed to
    # code_core decomposes a one-answer task into a general pipeline, burns
    # the task budget mid-build, and forfeits the ops completion gates. The
    # override flips answer+code_core to ops and says so in the findings.
    from agent.actions.router_actions import action_conclude_route

    m = _mission()
    fx = _SessionEffects(
        conclude_texts=[
            '```json\n{"flow_set":"code_core","profile":"answer",'
            '"findings":"parse the board image, compute the mate"}\n```',
        ],
        mission=m,
    )
    out = await action_conclude_route(_si(m, fx, router_session_id="s1"))
    assert out.context_updates["routed_flow_set"] == "ops"
    assert out.context_updates["routed_profile"] == "answer"
    assert out.result["method"] == "llm+answer-override"
    assert "router override" in out.context_updates["router_findings"]
    assert "parse the board image" in out.context_updates["router_findings"]


@pytest.mark.asyncio
async def test_conclude_route_answer_profile_ops_untouched():
    from agent.actions.router_actions import action_conclude_route

    m = _mission()
    fx = _SessionEffects(
        conclude_texts=[
            '```json\n{"flow_set":"ops","profile":"answer","findings":"grep it"}\n```',
        ],
        mission=m,
    )
    out = await action_conclude_route(_si(m, fx, router_session_id="s1"))
    assert out.context_updates["routed_flow_set"] == "ops"
    assert out.result["method"] == "llm"  # no override fired
    assert "router override" not in out.context_updates["router_findings"]


@pytest.mark.asyncio
async def test_conclude_route_non_answer_code_core_untouched():
    # repair/diffuse work keeps its code_core routing — the override is
    # narrow by design.
    from agent.actions.router_actions import action_conclude_route

    m = _mission()
    fx = _SessionEffects(
        conclude_texts=[
            '```json\n{"flow_set":"code_core","profile":"repair","findings":"x"}\n```',
        ],
        mission=m,
    )
    out = await action_conclude_route(_si(m, fx, router_session_id="s1"))
    assert out.context_updates["routed_flow_set"] == "code_core"
    assert out.result["method"] == "llm"
