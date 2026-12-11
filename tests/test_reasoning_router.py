"""Unit tests for agent.reasoning_router (adaptive_thinking Phase F wiring).

Covers the resolution ladder (explicit config > high-steps > None), the
dormant-flag gate, the kill switch, and the high-steps list on the stateless
path. Rule 3, the learned router, was retired on 2026-12-10 (its tests went
with it): a step outside rules 1-2 resolves to None.

Since 2026-12-04 (dev/effort_line) every rung answers an EFFORT on the 0-100
line: explicit `effort` as authored, the high-steps list 75.
"""

import pytest

import agent.reasoning_router as rr


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in (
        "OURO_ADAPTIVE_REASONING",
        "OURO_REASONING_HIGH_STEPS",
        "OURO_REASONING_OFF",
    ):
        monkeypatch.delenv(var, raising=False)
    yield


def _on(monkeypatch, **env):
    monkeypatch.setenv("OURO_ADAPTIVE_REASONING", "1")
    for k, v in env.items():
        monkeypatch.setenv(k, v)


def test_dormant_without_flag(monkeypatch):
    # the ADAPTIVE machinery (the high-steps list) is flag-gated...
    monkeypatch.setenv("OURO_REASONING_HIGH_STEPS", "judge_step")
    assert rr.resolve_effort("plan_interaction", {}, "omega omega", True) is None
    assert rr.resolve_effort("judge_step", {}, "x", True) is None


def test_kill_switch_overrides_everything(monkeypatch):
    _on(monkeypatch, OURO_REASONING_HIGH_STEPS="judge_step")
    monkeypatch.setenv("OURO_REASONING_OFF", "1")
    assert rr.resolve_effort("verify_completion", {"effort": 75}, "x", True) is None
    assert rr.resolve_effort("judge_step", {}, "x", True) is None


def test_explicit_config_works_without_flag(monkeypatch):
    # ...but explicit cue-authored effort is static config, honored always —
    # on sessions AND stateless completions (server carries the field on both)
    assert rr.resolve_effort("verify_completion", {"effort": 75}, "x", True) == 75
    assert rr.resolve_effort("verify_completion", {"effort": 75}, "x", False) == 75


def test_high_steps_work_stateless(monkeypatch):
    _on(monkeypatch, OURO_REASONING_HIGH_STEPS="design_gate")
    # explicit + high-steps rungs work stateless (completion head-swap)
    assert rr.resolve_effort("design_gate", {}, "anything", False) == 75


def test_explicit_step_config_wins(monkeypatch):
    _on(monkeypatch, OURO_REASONING_HIGH_STEPS="plan_interaction")
    # explicit config outranks even the high-steps list
    assert rr.resolve_effort("plan_interaction", {"effort": 10}, "x", True) == 10
    # an unreadable value is ignored (loudly) and the ladder carries on
    assert (
        rr.resolve_effort(
            "plan_interaction", {"effort": 150}, "omega omega omega", True
        )
        == 75
    )


def test_explicit_zero_is_a_request_not_an_absence(monkeypatch):
    """0 = "no thinking" (2026-12-04). A truth test would read it as "nothing
    authored" and let the high-steps list replace the author's choice — the
    mechanical steps that ask 0 would then think."""
    _on(monkeypatch, OURO_REASONING_HIGH_STEPS="plan_interaction")
    assert rr.resolve_effort("plan_interaction", {"effort": 0}, "omega", True) == 0
    assert rr.resolve_effort("plan_interaction", {"effort": 0}, "x", False) == 0


def test_a_leftover_level_name_is_read_through_the_fixed_table(monkeypatch, caplog):
    """CUE refuses `reasoning` since 2026-12-04, but a Python-built config can
    still carry one: it is read by LLMVP's fixed table (low 10 ... xhigh 100)
    with a warning, never silently dropped to the server default."""
    import logging

    with caplog.at_level(logging.WARNING):
        assert rr.resolve_effort("s", {"reasoning": "LOW"}, "x", True) == 10
        assert rr.resolve_effort("s", {"reasoning": "xhigh"}, "x", False) == 100
        assert rr.resolve_effort("s", {"reasoning": "bogus"}, "x", True) is None
    assert any("migrate it to `effort`" in r.message for r in caplog.records)
    # effort wins when both are present
    assert rr.resolve_effort("s", {"effort": 50, "reasoning": "high"}, "x", True) == 50


def test_high_steps_sprinkle(monkeypatch):
    _on(monkeypatch, OURO_REASONING_HIGH_STEPS="write_charter,design_gate")
    assert rr.resolve_effort("write_charter", {}, "trivial text", True) == 75
    assert rr.resolve_effort("design_gate", None, "trivial text", True) == 75


def test_a_step_outside_rules_1_and_2_gets_none(monkeypatch):
    """Rule 3 is retired (2026-12-10): with the adaptive flag on, a step that
    authors no effort and is not on the high-steps list gets None (the
    server's resting setting) on both paths — plan_interaction, the step the
    learned router used to answer for, included."""
    _on(monkeypatch, OURO_REASONING_HIGH_STEPS="design_gate")
    for step in ("plan_interaction", "execute_interaction"):
        for session in (True, False):
            assert rr.resolve_effort(step, {}, "omega omega", session) is None
            assert rr.resolve_effort(step, None, "omega omega", session) is None
