"""Contract-swarm wiring pins (compiled.json + registries).

The controller copy's contract: mission_control_swarm differs from
mission_control ONLY in its identity and the batch-create tail-call
target — every other dispatch must stay byte-identical so the swarm
set A/Bs the structural phase and nothing else."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.flow_sets import FLOW_SETS

CODE_CORE_PHASES = FLOW_SETS["code_core"].phases


_REPO = Path(__file__).parent.parent


def _compiled():
    return json.loads((_REPO / "flows" / "compiled.json").read_text())


def test_director_return_routing():
    """Sub-flows 'return' to mission_control by name (shared templates);
    the loop must route that to the mission's own controller — found by
    the toy smoke when one return silently handed a swarm mission back
    to plain mission_control (which dispatched build_structure)."""
    import asyncio
    from types import SimpleNamespace

    from agent.loop import _route_director_return
    from agent.tail_call import FlowTailCall

    class _Effects:
        def __init__(self, flow_set):
            self._m = SimpleNamespace(config=SimpleNamespace(flow_set=flow_set))

        async def load_mission(self):
            return self._m

    # Swarm mission: mission_control → mission_control_swarm.
    out = asyncio.run(
        _route_director_return(
            FlowTailCall(target_flow="mission_control"), _Effects("contract_swarm")
        )
    )
    assert out.target_flow == "mission_control_swarm"

    # code_core mission: identity.
    out = asyncio.run(
        _route_director_return(
            FlowTailCall(target_flow="mission_control"), _Effects("code_core")
        )
    )
    assert out.target_flow == "mission_control"

    # Non-director targets never touched.
    out = asyncio.run(
        _route_director_return(
            FlowTailCall(target_flow="file_ops"), _Effects("contract_swarm")
        )
    )
    assert out.target_flow == "file_ops"


def test_flow_set_registered():
    spec = FLOW_SETS["contract_swarm"]
    assert spec.entry_flow == "mission_control_swarm"
    assert spec.phases == CODE_CORE_PHASES


def test_actions_registered():
    from agent.actions.registry import build_action_registry

    names = build_action_registry().registered_actions
    for a in (
        "parse_contracts",
        "apply_contract_review",
        "swarm_generate_symbols",
        "assemble_contract_files",
        "run_contract_doctests",
        "store_data_registry",  # round 5
    ):
        assert a in names


def test_formatter_registered():
    from agent.renderers import RENDERER_REGISTRY

    assert "render_contract_digest" in RENDERER_REGISTRY
    assert "render_data_registry_brief" in RENDERER_REGISTRY  # round 5


def test_data_entity_registry_schema_loads_with_example():
    # The json_document envelope render requires a non-empty x-example.
    from pathlib import Path

    from agent.schema_registry import SchemaRegistry

    schema = SchemaRegistry.from_dir(Path(__file__).parent.parent / "schemas").get(
        "data_entity_registry"
    )
    assert schema["x-example"]["files"]


# structural_mode "session" (2026-08-10) dispatches build_structure_session,
# which lives in flows/code_core/ and is therefore unreachable from a swarm
# controller. The step is code_core-only BY CONSTRUCTION, and the sweep guards
# it on flow_set so a swarm mission set to session mode falls back to that flow
# set's own structural entry rather than raising a flag no rule matches.
_CODE_CORE_ONLY_STEPS = {"dispatch_session_create"}


def test_controller_delta_is_exactly_the_batch_target():
    c = _compiled()
    base = c["mission_control"]["steps"]
    swarm = c["mission_control_swarm"]["steps"]
    assert set(base) - set(swarm) == _CODE_CORE_ONLY_STEPS
    assert set(swarm) - set(base) == set(), "the swarm controller gained a step"
    for name in set(base) & set(swarm):
        b, s = base[name], swarm[name]
        if name == "dispatch_batch_create":
            assert s["tail_call"]["flow"] == "build_contracts"
            assert b["tail_call"]["flow"] == "build_structure"
        elif name == "idle":
            continue  # _self differs by design (controller identity)
        elif name == "structural_sweep_next":
            # The ONE rule routing to the code_core-only session step cannot
            # exist in a controller that has no such step. Asserted precisely
            # rather than exempting the step: everything else about it must
            # still match, so real drift here is still caught.
            extra = [
                r for r in b["resolver"]["rules"] if r not in s["resolver"]["rules"]
            ]
            assert [r["transition"] for r in extra] == [
                "dispatch_session_create"
            ], f"unexpected drift in {name!r}: {extra}"
            assert {k: v for k, v in b.items() if k != "resolver"} == {
                k: v for k, v in s.items() if k != "resolver"
            }
        else:
            assert b == s, f"unexpected controller drift in step {name!r}"


_CODE_PIPELINE_CONTROLLERS = (
    "mission_control",
    "mission_control_swarm",
    "mission_control_contracted",
    "mission_control_integrated",
)


@pytest.mark.parametrize("controller", _CODE_PIPELINE_CONTROLLERS)
def test_every_structural_sweep_flag_is_routed(controller):
    """Every needs_* flag action_structural_sweep_next can raise has a rule in
    the controller's structural_sweep_next that leads to a step. An unrouted
    flag falls to `true -> check_phase`, which re-derives the structural phase
    and runs the same sweep again (the check_phase<->sweep spin)."""
    import inspect
    import re

    from agent.actions import mission_actions

    src = inspect.getsource(mission_actions.action_structural_sweep_next)
    flags = set(re.findall(r'"(needs_\w+)"', src))
    assert {"needs_replan", "needs_content_batch", "needs_diagnose_batch"} <= flags
    if controller != "mission_control":
        # Raised only for flow_set code_core (the sweep's session-mode guard).
        flags.discard("needs_session_create")
    steps = _compiled()[controller]["steps"]
    routes = {
        r["condition"]: r["transition"]
        for r in steps["structural_sweep_next"]["resolver"]["rules"]
    }
    for flag in sorted(flags):
        target = routes.get(f"result.{flag} == true")
        assert target, f"{controller}: no route for {flag}"
        assert target in steps, f"{controller}: {flag} -> missing step {target}"


def test_build_contracts_graph():
    steps = _compiled()["build_contracts"]["steps"]
    assert _compiled()["build_contracts"]["entry"] == "load_state"

    # Every transition target exists.
    names = set(steps)
    for name, step in steps.items():
        rules = (step.get("resolver") or {}).get("rules") or []
        for r in rules:
            assert r["transition"] in names, f"{name} → {r['transition']} missing"
        turn = step.get("turn") or {}
        for target in (turn.get("transitions") or {}).get("options", {}).values():
            assert target in names
        for key in ("default", "no_answer"):
            t = (turn.get("transitions") or {}).get(key)
            if t:
                assert t in names

    # The revision loop and the no_answer convergence edges.
    parse_rules = {
        r["transition"] for r in steps["parse_contracts"]["resolver"]["rules"]
    }
    assert {"apply_results", "review_contracts", "author_contracts"} <= parse_rules
    review_t = steps["review_contracts"]["turn"]["transitions"]
    assert review_t["no_answer"] == "fan_out_workers"
    apply_review_rules = {
        r["transition"] for r in steps["apply_review"]["resolver"]["rules"]
    }
    assert {"author_contracts", "fan_out_workers"} <= apply_review_rules

    # Reuse pins: bookkeeping and gates are the shared batch machinery.
    assert steps["apply_results"]["action"] == "apply_batch_results"
    assert steps["apply_results"]["params"]["flow_label"] == "build_contracts"
    assert steps["run_batch_checks"]["action"] == "run_batch_file_checks"
    assert (
        steps["run_batch_checks"]["resolver"]["rules"][0]["transition"]
        == "run_doctests"
    )
    # Round-2 gate: doctests -> cross-module type check -> apply_results.
    assert (
        steps["run_doctests"]["resolver"]["rules"][0]["transition"] == "run_type_check"
    )
    assert steps["run_type_check"]["action"] == "run_contract_typecheck"
    assert (
        steps["run_type_check"]["resolver"]["rules"][0]["transition"] == "apply_results"
    )

    # Boss-swappable turns expose config.model (default local).
    assert steps["author_contracts"]["turn"]["config"]["model"] == ""
    assert steps["review_contracts"]["turn"]["config"]["model"] == ""

    # Round-5 entity-id registry: load_state gates ≥2-data-file → registry,
    # else straight to author; the registry step degrades on no_answer.
    ls_rules = steps["load_state"]["resolver"]["rules"]
    assert ls_rules[0]["transition"] == "author_data_registry"
    assert "data_shapes" in ls_rules[0]["condition"]
    assert ls_rules[-1]["transition"] == "author_contracts"
    adr = steps["author_data_registry"]
    assert adr["turn"]["response"]["schema_id"] == "data_entity_registry"
    assert adr["turn"]["transitions"]["default"] == "store_data_registry"
    assert adr["turn"]["transitions"]["no_answer"] == "author_contracts"  # degrade
    assert adr["turn"]["config"]["model"] == ""  # boss-swappable
    assert steps["store_data_registry"]["action"] == "store_data_registry"
    assert (
        steps["store_data_registry"]["resolver"]["rules"][0]["transition"]
        == "author_contracts"
    )
    assert "data_registry" in steps["store_data_registry"]["publishes"]
    assert "data_registry" in steps["parse_contracts"]["context"]["optional"]
