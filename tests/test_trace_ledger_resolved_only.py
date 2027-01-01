"""The cross-round trace ledger records only symbols that resolved; names the
project does not define are kept apart and shown as such.

THE INCIDENT (tier_20260924-191710 — FIX_LIST §20.1). Diagnosis 90cffc8f's
seed listed `engine.py:GameEngine._dispatch_command`, `_handle_use`,
`_handle_use_item`, `_handle_go`, `_handle_room_entry` and
`combat.py:CombatEngine._handle_use_item` under "Symbols already traced in
earlier rounds". None of them existed. Earlier rounds had guessed them; each
guess hit the trace step's full-file fallback (the name was not in the
symbol table, so the file was shown instead) and was recorded as traced all
the same. The seed then told the next round to "start from this ledger", and
it did: "the ledger says already traced _handle_use_item, so it exists."
Conclusion 83727 targeted one of the six.

Now a trace that resolved enters `traced_symbols`; one the file does not
define enters `unresolved_symbols`, is refused on a repeat, is persisted on
the goal as `diagnosis_unresolved`, and the next round's seed lists it under
"NOT in this project".
"""

from __future__ import annotations

import json

import pytest

from agent.actions.diagnosis_session_actions import (
    action_conclude_diagnosis,
    action_execute_symbol_trace,
    action_start_diagnosis_session,
)
from agent.actions.mission_actions import (
    _failed_attempts_context,
    action_functional_sweep_next,
)
from agent.effects.mock import MockEffects
from agent.models import FlowMeta, StepInput
from agent.persistence.models import (
    DirectiveReport,
    FailedAttempt,
    GoalRecord,
    MissionConfig,
    MissionState,
)
from tests.conftest import compiled_flows
from tests.conftest import reads

ENGINE = "class GameEngine:\n    def run(self):\n        return 1\n"
GHOST = "engine.py:GameEngine._dispatch_command"
REAL = "engine.py:GameEngine.run"


def _step(effects, step_id: str, inputs=None, **context) -> StepInput:
    return StepInput(
        context=dict(context),
        inputs=dict(inputs or {}),
        params={},
        meta=FlowMeta(flow_name="diagnose_issue", step_id=step_id, attempt=1),
        effects=effects,
    )


def _injections(out) -> str:
    return "\n".join(
        str(x) for x in (out.context_updates or {}).get("session_injections") or []
    )


# ── the trace step ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_name_the_file_does_not_define_is_not_recorded_as_traced():
    fx = MockEffects(files={"engine.py": ENGINE})

    out = await action_execute_symbol_trace(
        _step(
            fx,
            "execute_trace",
            diagnosis_session_id="s1",
            investigation_choice_arg=GHOST,
            investigation_turn=0,
            traced_symbols=[],
            unresolved_symbols=[],
        )
    )

    assert out.result["trace_ok"] is True  # the file was shown in its place
    assert out.result["resolved"] is False
    assert out.context_updates["traced_symbols"] == []
    assert out.context_updates["unresolved_symbols"] == [GHOST]
    assert "class GameEngine" in _injections(out)


@pytest.mark.asyncio
async def test_a_resolved_symbol_enters_the_ledger():
    fx = MockEffects(files={"engine.py": ENGINE})

    out = await action_execute_symbol_trace(
        _step(
            fx,
            "execute_trace",
            diagnosis_session_id="s1",
            investigation_choice_arg=REAL,
            investigation_turn=0,
            traced_symbols=[],
            unresolved_symbols=[],
        )
    )

    assert out.result["resolved"] is True
    assert out.context_updates["traced_symbols"] == [REAL]
    assert out.context_updates["unresolved_symbols"] == []


@pytest.mark.asyncio
async def test_asking_again_for_an_unresolved_name_is_refused():
    fx = MockEffects(files={"engine.py": ENGINE})

    out = await action_execute_symbol_trace(
        _step(
            fx,
            "execute_trace",
            diagnosis_session_id="s1",
            investigation_choice_arg=GHOST,
            investigation_turn=1,
            traced_symbols=[],
            unresolved_symbols=[GHOST],
        )
    )

    assert out.result["trace_ok"] is False
    assert GHOST.split(":", 1)[1] in _injections(out)  # the refused name, named
    assert out.context_updates["trace_corrections"] == 1


PARSER = (
    "LIMIT = 3\n\n\ndef helper():\n    return LIMIT\n\n\n"
    "class Parser:\n    depth = 0\n\n    def parse(self):\n        return helper()\n"
)


@pytest.mark.asyncio
async def test_a_symbol_with_no_body_is_answered_with_every_name_the_file_defines(
    monkeypatch,
):
    """The one way into the correction after the trace: a name that resolves
    to an entry with an empty body. The list it shows is the symbol table's
    own names, already qualified, of every kind: a method once qualified (it
    read `Parser.Parser.parse`), and the class attribute and the module
    constant, which can be traced (they were left out)."""
    import agent.actions.ast_actions as ast_actions

    real = ast_actions._build_symbol_table

    def _parse_without_body(path, content):
        table = real(path, content)
        for entry in table:
            if entry["name"] == "Parser.parse":
                entry["body"] = ""
        return table

    monkeypatch.setattr(ast_actions, "_build_symbol_table", _parse_without_body)
    fx = MockEffects(files={"parser.py": PARSER})

    out = await action_execute_symbol_trace(
        _step(
            fx,
            "execute_trace",
            diagnosis_session_id="s1",
            investigation_choice_arg="parser.py:Parser.parse",
            investigation_turn=1,
            traced_symbols=[],
        )
    )

    assert out.result["trace_ok"] is False
    assert out.context_updates["trace_corrections"] == 1
    text = _injections(out)
    assert "LIMIT, Parser, Parser.depth, Parser.parse, helper" in text
    assert "Parser.Parser" not in text


# ── the seed ────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_seed_lists_unresolved_names_as_not_in_this_project():
    out = await action_start_diagnosis_session(
        _step(
            MockEffects(),
            "start_session",
            goal_description="Hollow Bishop is vulnerable to the chalice",
            error_headline="chalice does nothing",
            failed_attempts_context=[
                {
                    "target_file": "engine.py",
                    "target_symbol": "GameEngine.run",
                    "flow": "file_ops",
                    "reason": "fix did not hold",
                    "diagnosis_summary": "",
                    "pre_headline": "",
                    "prior_traced": [REAL],
                    "prior_unresolved": [GHOST],
                }
            ],
        )
    )

    seed = _injections(out)
    traced_block = seed.split("Symbols already traced in earlier rounds:")[1].split(
        "Names earlier rounds"
    )[0]
    assert REAL in traced_block and GHOST not in traced_block
    assert "NOT in this project" in seed
    assert GHOST in seed.split("NOT in this project")[1]
    assert out.context_updates["unresolved_symbols"] == []


# ── the goal ────────────────────────────────────────────────────────────


def _goal() -> GoalRecord:
    return GoalRecord(
        id="g1",
        description="Hollow Bishop is vulnerable to the chalice",
        type="functional",
        status="incomplete",
        origin="design",
        interaction_mode="exploratory",
        diagnosis_traced=[REAL],
        diagnosis_unresolved=["combat.py:CombatEngine._handle_use_item"],
        failed_attempts=[
            FailedAttempt(
                target_file="engine.py",
                target_symbol="GameEngine.run",
                flow="file_ops",
                reason="fix did not hold",
                diagnosis_summary="",
            )
        ],
        reports=[
            DirectiveReport(
                flow="interact", status="failed", summary="chalice did nothing"
            )
        ],
    )


def _mission(goal: GoalRecord) -> MissionState:
    return MissionState(
        objective="t",
        status="active",
        goals=[goal],
        config=MissionConfig(working_directory="/tmp/x"),
    )


@pytest.mark.asyncio
async def test_conclude_persists_the_unresolved_names_on_the_goal():
    g = _goal()
    m = _mission(g)
    conclusion = (
        "```json\n"
        + json.dumps(
            {
                "target_file": "engine.py",
                "target_symbol": "GameEngine.run",
                "root_cause": "run never consults the weakness",
                "change_spec": "consult it",
                "kind": "fix",
                "recommended_flow": "file_ops",
            }
        )
        + "\n```"
    )
    fx = MockEffects(
        mission=m, inference_responses=[conclusion], files={"engine.py": ENGINE}
    )

    out = await action_conclude_diagnosis(
        _step(
            fx,
            "conclude",
            inputs={"goal_id": "g1"},
            diagnosis_session_id="s1",
            investigation_turn=4,
            traced_symbols=[REAL],
            unresolved_symbols=[GHOST],
        )
    )

    assert out.result.get("concluded") is True
    assert g.diagnosis_unresolved == sorted(
        {GHOST, "combat.py:CombatEngine._handle_use_item"}
    )
    assert g.diagnosis_traced == [REAL]


@pytest.mark.asyncio
async def test_the_sweep_hands_the_next_diagnosis_both_ledgers():
    g = _goal()
    m = _mission(g)

    out = await action_functional_sweep_next(
        StepInput(
            context={"mission": m},
            params={},
            meta=FlowMeta(flow_name="mission_control", step_id="functional_sweep_next"),
            effects=MockEffects(mission=m),
        )
    )

    dc = out.context_updates["dispatch_config"]
    assert dc["flow"] == "diagnose_issue"
    att = dc["failed_attempts_context"][-1]
    assert att["prior_traced"] == [REAL]
    assert att["prior_unresolved"] == ["combat.py:CombatEngine._handle_use_item"]


def test_failed_attempts_context_carries_both_ledgers_on_every_attempt():
    g = _goal()
    dicts = _failed_attempts_context(g)
    assert len(dicts) == 1
    assert dicts[0]["prior_traced"] == [REAL]
    assert dicts[0]["prior_unresolved"] == ["combat.py:CombatEngine._handle_use_item"]


# ── compiled flow graph ─────────────────────────────────────────────────


def test_the_flow_carries_unresolved_symbols_through_the_session():
    steps = compiled_flows()["diagnose_issue"]["steps"]
    assert "unresolved_symbols" in reads(steps["execute_trace"])
    assert "unresolved_symbols" in reads(steps["conclude"])
