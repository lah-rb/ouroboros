"""Regression tests for action_start_diagnosis_session string coercion.

Motivating incident: a live run crashed with the cryptic error
``sequence item 7: expected str instance, list found``. Root cause:
``flows/code_core/file_ops.cue`` routed ``context.validation_results`` (a
list of check dicts) into ``error_output`` when escalating to
diagnose_issue. The diagnosis seed builder then did ``"\\n".join(parts)``
with a list buried in parts, and str.join crashed the whole flow.

The upstream fix (publishing a new ``validation_output`` string and
rerouting the CUE input_map) eliminates that specific leak. But the
diagnosis action also got a defensive layer: any context field it
interpolates as a text block is now normalized through ``_as_text()``
before append. These tests lock that behaviour in so a future upstream
mistake surfaces as "thinner prompt" rather than "flow crashes".
"""

from __future__ import annotations

import pytest

from agent.actions.diagnosis_session_actions import action_start_diagnosis_session
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput


def _build_step_input(effects: MockEffects, **context_overrides) -> StepInput:
    """Minimal StepInput suitable for this action."""
    return StepInput(
        context=dict(context_overrides),
        params={},
        meta=FlowMeta(
            flow_name="diagnose_issue",
            step_id="start_session",
            attempt=1,
        ),
        effects=effects,
    )


# (flow_directive, error_output, text the queued seed must carry)
_SEEDS = {
    # The exact shape that crashed the flow in production: a list of check
    # dicts from run_validation_checks_from_env.
    "a list of check dicts": (
        "Diagnose why validation keeps failing",
        [
            {
                "name": "syntax: parser.py",
                "passed": False,
                "stdout": "",
                "stderr": "SyntaxError: invalid syntax on line 42",
            },
            {
                "name": "lint: parser.py",
                "passed": False,
                "stdout": "",
                "stderr": "E501 line too long",
            },
        ],
        ["SyntaxError", "E501"],
    ),
    # A publish that returned without setting the field: empty, not a crash.
    "None": (None, None, []),
    # Unexpected, but defensive: str()'d into a readable form.
    "a dict": (
        "test",
        {"error": "something went wrong", "code": 42},
        ["something went wrong"],
    ),
    # Baseline: the normal case.
    "a string": (
        "Investigate failing test",
        "Traceback: ImportError on line 3",
        ["Investigate failing test", "ImportError"],
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", list(_SEEDS))
async def test_start_diagnosis_session_coerces_every_error_output_shape(case):
    """Whatever shape error_output arrives in, the seed builder normalizes it
    to text and the session starts.

    Also locks in the deferred-injection contract: the action makes NO
    session_inference call (the old "Acknowledge with 'ready'" turn with
    max_tokens=20 was removed because it was catastrophic for reasoning-model
    families: Nemotron-3-super got cut mid-reasoning). The seed is queued in
    session_injections for the next real inference to consume (see
    agent/session_injections.py)."""
    directive, error_output, carried = _SEEDS[case]
    effects = MockEffects()
    output = await action_start_diagnosis_session(
        _build_step_input(effects, flow_directive=directive, error_output=error_output)
    )
    assert output.result.get("session_started") is True
    assert effects.call_count("start_inference_session") == 1
    assert effects.call_count("session_inference") == 0
    (seed,) = output.context_updates["session_injections"]
    assert [c for c in carried if c not in seed] == []
    assert output.context_updates["diagnosis_session_id"]
    assert output.context_updates["inference_session_id"]


@pytest.mark.asyncio
async def test_start_diagnosis_session_preserves_existing_injections():
    """If upstream already queued an injection in context, the seed
    must APPEND (not overwrite) so the consumer sees both."""
    effects = MockEffects()
    step_input = _build_step_input(
        effects,
        flow_directive="test",
        error_output="test",
        # Upstream already has something queued (rare but possible)
        session_injections=["upstream notice"],
    )

    output = await action_start_diagnosis_session(step_input)

    queued = output.context_updates.get("session_injections", [])
    assert len(queued) == 2
    assert queued[0] == "upstream notice"
    # Our seed is the second item
    assert "test" in queued[1]


# ── Cross-round evidence ledger ──────────────────────────────────────
#
# 71% of the 10h muse arm's investigate turns were REPEAT diagnosis rounds,
# and 69% of the worst charter's repeat traces re-traced symbols an earlier
# round had already pulled (equip: 7 rounds, the same combat/game symbols
# over and over). The ledger (goal.diagnosis_traced → `prior_traced` on
# each failed-attempt dict) makes round N+1 start from what rounds 1..N saw.


# The traced-symbols heading, shared by the test that finds it and the test
# that does not, so a reword cannot leave the absence check vacuous.
_TRACED_HEADING = "Symbols already traced in earlier rounds"


@pytest.mark.asyncio
async def test_seed_renders_the_cross_round_trace_ledger():
    effects = MockEffects()
    output = await action_start_diagnosis_session(
        _build_step_input(
            effects,
            goal_description="User can equip weapon",
            error_headline="equip fails",
            failed_attempts_context=[
                {
                    "target_file": "game.py",
                    "target_symbol": "Game._handle_equip",
                    "flow": "file_ops",
                    "reason": "fix did not hold",
                    "diagnosis_summary": "equip handler drops the slot",
                    "pre_headline": "equip fails",
                    "prior_traced": [
                        "combat.py:CombatEngine",
                        "game.py:Game._handle_equip",
                    ],
                }
            ],
        )
    )
    queued = output.context_updates.get("session_injections", [])
    seed_text = "".join(str(q) for q in queued)
    assert _TRACED_HEADING in seed_text
    assert "combat.py:CombatEngine" in seed_text
    assert "Spend your traces on what earlier rounds have NOT seen" in seed_text


@pytest.mark.asyncio
async def test_seed_omits_ledger_section_when_no_prior_traces():
    effects = MockEffects()
    output = await action_start_diagnosis_session(
        _build_step_input(
            effects,
            goal_description="User can equip weapon",
            error_headline="equip fails",
            failed_attempts_context=[
                {
                    "target_file": "game.py",
                    "target_symbol": "",
                    "flow": "file_ops",
                    "reason": "fix did not hold",
                    "diagnosis_summary": "",
                    "pre_headline": "",
                }
            ],
        )
    )
    queued = output.context_updates.get("session_injections", [])
    seed_text = "".join(str(q) for q in queued)
    assert _TRACED_HEADING not in seed_text
