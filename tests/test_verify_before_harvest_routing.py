"""Compiled routing for the quality gate's Phase-4 verification loop.

These tests evaluate the COMPILED resolvers (flows/compiled.json), so they
pin what the runtime actually executes: findings enter verification in
completion mode regardless of the model's verdict (the verdict/findings
coupling seam), checkpoint mode keeps the direct pass/fail routing (smoke
runs the gate in checkpoint), and every probe outcome loops or exits
through the flush steps.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.resolvers.rule import resolve_rule
from tests.conftest import StubStepOutput as _Out
from tests.conftest import gives, reads

_COMPILED = json.loads(
    (Path(__file__).resolve().parent.parent / "flows" / "compiled.json").read_text()
)


def _resolver(step: str) -> dict:
    return _COMPILED["quality_gate"]["steps"][step]["resolver"]


def _route(step: str, result: dict, context: dict | None = None) -> str:
    return resolve_rule(
        _resolver(step), step_output=_Out(result), context=context or {}, meta={}
    )


# (step, result, context) -> next step.
_ROUTES = {
    # ── evaluate_results: verification entry ──
    "findings enter verification": (
        "evaluate_results",
        {"all_passing": False, "has_findings": True},
        {"mode": "completion"},
        "prepare_finding_verification",
    ),
    # The a21a8c finale: verdict "pass" alongside non-empty blocking_issues.
    # Verification decouples that: claims get checked either way.
    "a model pass with findings still verifies": (
        "evaluate_results",
        {"all_passing": True, "has_findings": True},
        {"mode": "completion"},
        "prepare_finding_verification",
    ),
    # Checkpoint mode (smoke runs the gate in it) keeps the direct routing.
    "checkpoint fail": (
        "evaluate_results",
        {"all_passing": False, "has_findings": True},
        {"mode": "checkpoint"},
        "gate_fail",
    ),
    "checkpoint pass": (
        "evaluate_results",
        {"all_passing": True, "has_findings": False},
        {"mode": "checkpoint"},
        "gate_pass",
    ),
    "no findings": (
        "evaluate_results",
        {"all_passing": True, "has_findings": False},
        {"mode": "completion"},
        "gate_pass",
    ),
    # ── the probe loop ──
    "a finding to probe": (
        "prepare_finding_verification",
        {"has_next": True},
        {},
        "run_probe",
    ),
    "nothing to probe": (
        "prepare_finding_verification",
        {"has_next": False},
        {},
        "apply_verification_results",
    ),
    "probe ran": ("run_probe", {"status": "success"}, {}, "judge_finding"),
    "probe failed": ("run_probe", {"status": "failed"}, {}, "record_probe_error"),
    "judged": ("judge_finding", {"tokens_generated": 42}, {}, "record_and_advance"),
    "empty judgement": (
        "judge_finding",
        {"tokens_generated": 0},
        {},
        "record_probe_error",
    ),
    "recorded, more": (
        "record_and_advance",
        {"has_next": True},
        {},
        "flush_transient_probe",
    ),
    "recorded, last": (
        "record_and_advance",
        {"has_next": False},
        {},
        "flush_transient_final",
    ),
    "error recorded, more": (
        "record_probe_error",
        {"has_next": True},
        {},
        "flush_transient_probe",
    ),
    "error recorded, last": (
        "record_probe_error",
        {"has_next": False},
        {},
        "flush_transient_final",
    ),
    "flushed mid-loop": ("flush_transient_probe", {}, {}, "run_probe"),
    "flushed at the end": (
        "flush_transient_final",
        {},
        {},
        "apply_verification_results",
    ),
    "verified pass": (
        "apply_verification_results",
        {"all_passing": True},
        {},
        "gate_pass",
    ),
    "verified fail": (
        "apply_verification_results",
        {"all_passing": False},
        {},
        "gate_fail",
    ),
}


@pytest.mark.parametrize("case", list(_ROUTES))
def test_the_verification_loop_routes(case):
    step, result, context, expected = _ROUTES[case]
    assert _route(step, result, context) == expected


# ── wiring sanity ─────────────────────────────────────────────────────


def test_probe_step_uses_run_commands_with_probe_keys():
    step = _COMPILED["quality_gate"]["steps"]["run_probe"]
    assert step["flow"] == "run_commands"
    assert step["input_map"]["commands"] == {"$ref": "context.probe_commands"}
    assert step["input_map"]["stop_on_error"] is False
    assert step["publishes"] == ["terminal_output"]


def test_record_probe_error_sets_probe_failed():
    step = _COMPILED["quality_gate"]["steps"]["record_probe_error"]
    assert step["params"]["probe_failed"] is True


def test_launch_command_declared_wherever_its_param_ref_lives():
    # Action params resolve against the FILTERED context
    # (runtime._build_step_input) — an undeclared key makes the
    # ux_launch_command $ref silently default and probes fall back to
    # the self-terminating startup command (observed live: every repro
    # line answered to bare bash).
    steps = _COMPILED["quality_gate"]["steps"]
    assert "launch_command" in gives(steps["run_ux_verification"])
    for name in (
        "prepare_finding_verification",
        "record_and_advance",
        "record_probe_error",
    ):
        step = steps[name]
        assert (
            step["params"]["ux_launch_command"]["$ref"] == "context.launch_command"
        ), name
        assert "launch_command" in reads(step), name
