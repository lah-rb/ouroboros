"""The quality gate's behavioral/UX phase gate must actually open.

For the entire life of the quality gate, the UX-verification phase
(plan_ux_charter -> run_ux_verification -> evaluate_ux_session) was dead:
``run_startup_check`` gated it on ``result.status == 'success' and
result.all_passed == true``, but ``all_passed`` arrives from the
``run_commands`` sub-flow's ``returns`` block, which the runtime stores under
``result["_returns"]`` — and ``_DotDict`` refuses to dot-access underscore
keys, so ``result.all_passed`` was ALWAYS ``None`` and the gate ALWAYS fell
through to ``summarize``. The first model to ever complete the challenge
(qwen3.5-122b) sailed through with a shipped dialogue-repeat bug and an
unreachable room precisely because this phase never ran.

The fix publishes ``all_passed`` into context and gates on
``context.all_passed``. These tests evaluate the COMPILED resolver so they'd
fail against the old ``result.all_passed`` wiring and stay honest about what
the runtime actually executes.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent.resolvers.rule import resolve_rule
from tests.conftest import StubStepOutput as _Out


def _startup_resolver() -> dict:
    compiled = json.loads(
        (Path(__file__).resolve().parent.parent / "flows" / "compiled.json").read_text()
    )
    return compiled["quality_gate"]["steps"]["run_startup_check"]["resolver"]


def test_successful_startup_routes_through_boot_liveness_floor():
    """The startup sub-flow completing (status success) hits the deterministic
    boot-liveness floor before the explorer — an exit-0 boot that printed a
    traceback must not reach the UX session (ops sanity-rung port). The gate
    keys off result.status: result.all_passed sits under `_returns`, which
    _DotDict will not dot-access, and that is what kept the UX phase dead."""
    target = resolve_rule(
        _startup_resolver(),
        step_output=_Out({"status": "success"}),
        context={},
        meta={},
    )
    assert target == "check_boot_liveness"


def test_boot_liveness_routes_clean_to_ux_dirty_to_summarize():
    compiled = json.loads(
        (Path(__file__).resolve().parent.parent / "flows" / "compiled.json").read_text()
    )
    resolver = compiled["quality_gate"]["steps"]["check_boot_liveness"]["resolver"]
    assert (
        resolve_rule(
            resolver, step_output=_Out({"boot_clean": True}), context={}, meta={}
        )
        == "plan_ux_charter"
    )
    assert (
        resolve_rule(
            resolver, step_output=_Out({"boot_clean": False}), context={}, meta={}
        )
        == "summarize"
    )


def test_failed_terminal_skips_ux_phase():
    """If the terminal couldn't even start (status != success), skip to summarize —
    no point exploring something that never launched."""
    target = resolve_rule(
        _startup_resolver(),
        step_output=_Out({"status": "failed"}),
        context={},
        meta={},
    )
    assert target == "summarize"


# ── Quality-fix routing (mission_control.check_phase) ─────────────────
#
# Every check_phase rule is `result.phase == '<name>'`; a gate failure routes
# to harvest_quality_findings (tests/test_quality_fix_loop.py).


def _check_phase_resolver() -> dict:
    compiled = json.loads(
        (Path(__file__).resolve().parent.parent / "flows" / "compiled.json").read_text()
    )
    return compiled["mission_control"]["steps"]["check_phase"]["resolver"]


def test_quality_fix_phase_routes_to_sweep():
    """Incomplete quality goals -> phase 'quality_fix' -> the quality sweep."""
    target = resolve_rule(
        _check_phase_resolver(),
        step_output=_Out({"phase": "quality_fix"}),
        context={},
        meta={},
    )
    assert target == "quality_sweep_next"


def test_all_complete_dispatches_gate():
    """phase 'quality' (all goals complete) -> run the gate."""
    target = resolve_rule(
        _check_phase_resolver(),
        step_output=_Out({"phase": "quality"}),
        context={},
        meta={},
    )
    assert target == "dispatch_quality_gate"


def test_regression_routes_to_functional_sweep():
    """A real regression flips a goal incomplete -> phase 'functional' -> the
    functional sweep."""
    target = resolve_rule(
        _check_phase_resolver(),
        step_output=_Out({"phase": "functional"}),
        context={},
        meta={},
    )
    assert target == "functional_sweep_next"


# ══════════════════════════════════════════════════════════════════════
# Zero checks is not a pass
#
# `action_run_validation_checks` returned all_required_passing=True when
# no checks parsed out of the strategy — six lines below the `not effects`
# branch that answers the same question correctly and says so out loud
# ("NOT assumed pass"). Same function, opposite verdicts on the same
# evidence: none.
#
# Measured on the 2026-08-11 quality gate. plan_checks proposed py_compile
# and pytest; the strategy did not parse; this branch returned an empty
# PASS; and summarize, reading an empty validation_results, reasoned
# verbatim "No validation results given ... Assume exists. So pass."
# gate_pass fired on an artifact whose own suite was 4/12 RED, whose win
# screen did not terminate, and whose save/load commands did not exist.
# Three blind judges later found all of it. The model reported accurately
# at every step; this branch manufactured the pass.
# ══════════════════════════════════════════════════════════════════════

import pytest  # noqa: E402

from agent.actions.refinement_actions import (  # noqa: E402
    action_run_validation_checks,
)
from agent.effects.mock import MockEffects  # noqa: E402
from agent.models import FlowMeta, StepInput  # noqa: E402


def _vsi(effects, **ctx) -> StepInput:
    return StepInput(
        context=dict(ctx),
        params={},
        meta=FlowMeta(flow_name="quality_gate", step_id="execute_checks"),
        effects=effects,
    )


@pytest.mark.asyncio
async def test_zero_parsed_checks_is_unverified_not_a_pass():
    out = await action_run_validation_checks(
        _vsi(MockEffects(), validation_strategy="not json at all, no checks here")
    )
    assert out.result["checks_run"] == 0
    assert out.result["all_required_passing"] is False, (
        "zero checks run must never report a pass — that is the branch that "
        "let gate_pass fire on a 4/12-red artifact"
    )
    assert (
        out.result.get("status") == "unverified"
    ), "a caller must be able to tell 'could not look' from 'looked and failed'"


@pytest.mark.asyncio
async def test_no_effects_still_refuses_to_assume_a_pass():
    """The neighbouring branch, pinned so the two cannot drift apart again."""
    out = await action_run_validation_checks(
        StepInput(
            context={"validation_strategy": "[]"},
            params={},
            meta=FlowMeta(flow_name="quality_gate", step_id="execute_checks"),
            effects=None,
        )
    )
    assert out.result["all_required_passing"] is False
    assert out.result["checks_run"] == 0
