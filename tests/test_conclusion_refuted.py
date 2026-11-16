"""A diagnosis conclusion the project itself contradicts is re-asked, not
dispatched.

THE INCIDENTS (tier_20260924-191710 — FIX_LIST §16.6, §20.2).
Conclusion 83727 (goal 40ab721a) targeted `GameEngine._dispatch_command` as
a `code_fix`; engine.py never defined it, file_ops routed to add_symbol, and
a method nobody needed was written on a false premise. Conclusion 104251
(goal e042a55b) rewrote both NPCs' dialogue because
`test_npc_dialogue_hints_that_the_hollow_bishop_is_esp` "fails" — the test
passed, in every regression sweep. Both facts were one lookup away.

Now, before anything dispatches on a conclusion: a `fix` whose target symbol
its file does not define is refuted with the file's own symbol list; a test
the conclusion presents as failing is run, and refuted when it passes (or
does not exist). The first refutation is injected into the session and the
model concludes again; a second conclusion the project contradicts ends the
round failed with the reason, and the sweep (§11.3) starts the next from the
play-test. What cannot be judged — a file with nothing extractable, a project
whose tests cannot be listed — is left alone.
"""

from __future__ import annotations

import json

import pytest

from agent.actions.diagnosis_session_actions import (
    _LIST_TESTS_CMD,
    _cited_failing_tests,
    action_conclude_diagnosis,
)
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult
from agent.models import FlowMeta, StepInput
from tests.conftest import compiled_flows

ENGINE = (
    "class GameEngine:\n"
    "    def _handle_combat_command(self, cmd):\n"
    "        return self.combat.handle_command(cmd)\n"
    "\n"
    "    def _look(self):\n"
    "        return 'room'\n"
)
REAL_TEST = "test_npc_dialogue_hints_that_the_hollow_bishop_is_especially_vulnerable"
CITED_TEST = "test_npc_dialogue_hints_that_the_hollow_bishop_is_esp"
LIST_SH = f"/bin/sh -c {_LIST_TESTS_CMD}"
LIST_OUT = (
    f"./tests/test_hint.py:3:def {REAL_TEST}\n./tests/test_hint.py:9:def test_other\n"
)
RUN_CMD = f"python -m pytest -q --no-header -p no:cacheprovider tests/test_hint.py -k {REAL_TEST}"
RUN_SH = f"/bin/sh -c {RUN_CMD}"


def _conclusion(**fields) -> str:
    body = {
        "target_file": "engine.py",
        "target_symbol": "GameEngine._handle_combat_command",
        "root_cause": "combat commands never reach the combat engine",
        "change_spec": "route use/attack to combat_engine.handle_command",
        "kind": "fix",
        "confidence": "HIGH",
        "recommended_flow": "file_ops",
    }
    body.update(fields)
    return "```json\n" + json.dumps(body) + "\n```"


def _effects(
    conclusion: str,
    *,
    test_rc: int = 0,
    test_out: str = "1 passed in 0.02s",
    list_out: str = LIST_OUT,
) -> MockEffects:
    return MockEffects(
        inference_responses=[conclusion],
        files={"engine.py": ENGINE},
        commands={
            LIST_SH: CommandResult(
                return_code=0, stdout=list_out, stderr="", command=LIST_SH
            ),
            RUN_SH: CommandResult(
                return_code=test_rc, stdout=test_out, stderr="", command=RUN_SH
            ),
        },
    )


def _step(effects, **context) -> StepInput:
    base = {
        "diagnosis_session_id": "sess1",
        "investigation_turn": 3,
        "traced_symbols": [],
    }
    base.update(context)
    return StepInput(
        context=base,
        params={},
        meta=FlowMeta(flow_name="diagnose_issue", step_id="conclude", attempt=1),
        effects=effects,
    )


def _injections(out) -> str:
    return "\n".join(
        str(x) for x in (out.context_updates or {}).get("session_injections") or []
    )


# ── 20.2: a fix on a symbol the file does not define ────────────────────


@pytest.mark.asyncio
async def test_a_fix_on_a_symbol_the_file_does_not_define_is_re_asked():
    fx = _effects(_conclusion(target_symbol="GameEngine._dispatch_command"))

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("payload_incomplete") is True
    text = _injections(out)
    assert "contradicted by the project" in text
    assert "`GameEngine._dispatch_command` is not defined in `engine.py`" in text
    assert "GameEngine._handle_combat_command" in text  # the file's own list
    assert out.context_updates["conclusion_corrections"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {},  # the symbol exists
        {"target_symbol": "GameEngine._dispatch_command", "kind": "enhancement"},
        {
            "target_symbol": "GameEngine._dispatch_command",
            "recommended_flow": "retest",
            "test_guidance": "1. go east",
        },
    ],
    ids=["defined", "enhancement-may-create", "retest-edits-nothing"],
)
async def test_a_conclusion_the_file_supports_is_accepted(fields):
    fx = _effects(_conclusion(**fields))

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("concluded") is True
    assert out.context_updates["target_file"] == "engine.py"


@pytest.mark.asyncio
async def test_a_symbol_a_resolved_trace_showed_is_not_looked_up_again():
    fx = MockEffects(inference_responses=[_conclusion()])  # no files at all

    out = await action_conclude_diagnosis(
        _step(fx, traced_symbols=["engine.py:GameEngine._handle_combat_command"])
    )

    assert out.result.get("concluded") is True
    assert fx.calls_to("read_file") == []


@pytest.mark.asyncio
async def test_a_fix_on_a_file_that_does_not_exist_is_re_asked():
    fx = _effects(_conclusion(target_file="dispatcher.py", target_symbol="dispatch"))

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("payload_incomplete") is True
    assert "`dispatcher.py` does not exist" in _injections(out)


# ── 16.6: a cited failing test that passes ──────────────────────────────


@pytest.mark.asyncio
async def test_a_cited_failing_test_that_passes_is_re_asked_by_its_full_name():
    fx = _effects(
        _conclusion(
            root_cause=f"the NPC hint nodes must name the Bishop because {CITED_TEST} fails"
        )
    )

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("payload_incomplete") is True
    text = _injections(out)
    assert f"`{REAL_TEST}` is not failing — it passes" in text
    assert "1 passed" in text  # the run's own output, whole


@pytest.mark.asyncio
async def test_a_cited_test_that_really_fails_is_accepted():
    fx = _effects(
        _conclusion(root_cause=f"{CITED_TEST} fails on the hint text"),
        test_rc=1,
        test_out=f"FAILED tests/test_hint.py::{REAL_TEST} - AssertionError\n1 failed in 0.03s",
    )

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("concluded") is True


@pytest.mark.asyncio
async def test_a_cited_test_that_does_not_exist_is_re_asked():
    fx = _effects(_conclusion(root_cause="test_bishop_phase_two fails every time"))

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("payload_incomplete") is True
    assert "no test named `test_bishop_phase_two` exists" in _injections(out)


@pytest.mark.asyncio
async def test_a_test_named_without_a_failure_claim_is_not_run():
    fx = _effects(
        _conclusion(root_cause=f"{REAL_TEST} covers the hint text; the route is wrong")
    )

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("concluded") is True
    assert all(c.args["command"][-1] != RUN_CMD for c in fx.calls_to("run_command"))


@pytest.mark.asyncio
async def test_a_project_whose_tests_cannot_be_listed_is_left_unjudged():
    fx = MockEffects(
        inference_responses=[_conclusion(root_cause=f"{CITED_TEST} fails")],
        files={"engine.py": ENGINE},
    )  # no grep configured → rc 127

    out = await action_conclude_diagnosis(_step(fx))

    assert out.result.get("concluded") is True


def test_cited_failing_tests_need_a_failure_word_nearby():
    assert _cited_failing_tests("test_a passes and test_b is green") == []
    assert _cited_failing_tests("because test_a fails at the assert") == ["test_a"]
    assert _cited_failing_tests(
        "test_a is red; test_a is red again; test_b errors"
    ) == ["test_a", "test_b"]


# ── the second refuted conclusion ends the round ────────────────────────


@pytest.mark.asyncio
async def test_a_second_contradicted_conclusion_is_rejected_with_the_reason():
    fx = _effects(_conclusion(target_symbol="GameEngine._dispatch_command"))

    out = await action_conclude_diagnosis(_step(fx, conclusion_corrections=1))

    assert out.result.get("conclusion_rejected") is True
    assert out.context_updates["bail_reason"].startswith(
        "the conclusion was contradicted by the project twice"
    )
    assert "GameEngine._dispatch_command" in out.context_updates["bail_reason"]


# ── compiled flow graph ─────────────────────────────────────────────────


def test_the_flow_routes_a_rejected_conclusion_to_the_failure_close():
    steps = compiled_flows()["diagnose_issue"]["steps"]
    conclude = steps["conclude"]
    rules = conclude["resolver"]["rules"]
    rejected = next(r for r in rules if "conclusion_rejected" in r["condition"])
    assert rejected["transition"] == "end_session_failure"
    assert rules.index(rejected) < next(
        i for i, r in enumerate(rules) if "payload_incomplete" in r["condition"]
    )
    optional = conclude["context"]["optional"]
    assert "conclusion_corrections" in optional and "unresolved_symbols" in optional
    assert "conclusion_corrections" in conclude["publishes"]
    assert "bail_reason" in conclude["publishes"]
    assert "bail_reason" in steps["compile_report_failure"]["context"]["optional"]
