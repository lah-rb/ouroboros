"""Escalation layer v1 — the shared mid-flow recovery primitive.

Pins: the session opens with a fact-only seed; tool executors queue
observations and spend the turn budget while corrections (missing file,
refused proposal) spend only the corrections counter; escalation is
read-only (propose_fix records, nothing reaches disk) and every prompt says
so; propose_fix is a pick that names the file and the next turn, in the same
session, gives its text (operator, 2026-12-14: "split the menu and the
file"); conclude is fail-safe (unparseable → deferred) and defers a
"resolved" the loop cannot back; a rejected menu choice is taken back and
re-asked with a note, never re-sent identically; escalate's compiled loop;
and file_ops' nested diagnosis reaching the goal as a diagnosis.
"""

from __future__ import annotations

import json
import os
import re

import pytest

from agent.actions.escalation_actions import (
    action_conclude_escalation,
    action_escalation_fold_search,
    action_escalation_read,
    action_escalation_run,
    action_escalation_propose,
    action_open_escalation_session,
)
from agent.effects.mock import MockEffects
from agent.effects.protocol import CommandResult, InferenceResult
from agent.languages import fence_for_ext
from agent.loader import load_prompt_text
from agent.models import FlowMeta, StepInput

VALID_TOML = '[project]\nname = "x"\nversion = "0.1"\n'


def _si(fx=None, inputs=None, **ctx) -> StepInput:
    return StepInput(
        context=ctx,
        inputs=inputs or {},
        params={},
        meta=FlowMeta(flow_name="escalate", step_id="x"),
        effects=fx if fx is not None else MockEffects(),
    )


def _queued(out) -> str:
    """The session-injection queue an action left in context_updates."""
    return "\n\n".join(out.context_updates.get("session_injections", []) or [])


# ── open session ──────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_open_session_seeds_facts():
    out = await action_open_escalation_session(
        _si(
            inputs={
                "invoking_flow": "file_ops",
                "failure_evidence": "[FAIL] syntax: x.py — SyntaxError line 3",
                "expected_outcome": "The validation checks pass.",
                "target_file_path": "x.py",
            }
        )
    )
    assert out.result["session_started"] is True
    assert out.context_updates["escalation_turn"] == 0
    assert out.context_updates["inference_session_id"]
    seed = _queued(out)
    assert "file_ops" in seed and "SyntaxError line 3" in seed
    assert "The validation checks pass." in seed and "x.py" in seed


# ── tool executors: observations spend turns, corrections don't ───────


@pytest.mark.asyncio
async def test_read_observes_and_spends_turn():
    fx = MockEffects(files={"x.py": "def f():\n    return 1\n"})
    out = await action_escalation_read(
        _si(fx, escalation_choice_arg="x.py", escalation_turn=0)
    )
    assert out.result["action_ok"] is True
    assert out.context_updates["escalation_turn"] == 1
    assert "def f()" in _queued(out)


@pytest.mark.asyncio
async def test_read_missing_file_is_correction_not_turn():
    out = await action_escalation_read(
        _si(MockEffects(), escalation_choice_arg="nope.py", escalation_turn=2)
    )
    assert out.result["action_ok"] is False
    assert out.context_updates["escalation_corrections"] == 1
    assert "escalation_turn" not in out.context_updates  # budget untouched
    assert "nope.py" in _queued(out)


@pytest.mark.asyncio
async def test_run_observes_exit_and_output():
    fx = MockEffects(
        commands={
            "/bin/sh": CommandResult(
                return_code=1, stdout="1 failed", stderr="boom", command="pytest"
            )
        }
    )
    out = await action_escalation_run(
        _si(fx, escalation_choice_arg="pytest -q", escalation_turn=0)
    )
    assert out.result["action_ok"] is True
    q = _queued(out)
    assert "$ pytest -q" in q and "[exit 1]" in q and "boom" in q


@pytest.mark.asyncio
async def test_a_correction_bumps_the_counter_the_gate_reads():
    # The limit lives in the flow's tool_loop_gate now; the action only
    # counts (agent/session_loop.py).
    out = await action_escalation_read(
        _si(MockEffects(), escalation_choice_arg="nope.py", escalation_corrections=3)
    )
    assert out.result["action_ok"] is False and "exhausted" not in out.result
    assert out.context_updates["escalation_corrections"] == 4


# ── write: fenced body through the guarded path ───────────────────────


# ══════════════════════════════════════════════════════════════════════
# ESCALATION IS READ-ONLY (operator ruling, 2026-08-11)
#
# These replace the write_file tests. Escalation used to write via
# guarded_write_file, and that is how a working 17-method engine.py became a
# 2-method stub: an escalation write emitted a body ending "(rest of file
# unchanged)" and the guard accepted it at 24.2% retention — four points above
# its anti-gut floor, because that floor is a PER-WRITE ratio with no memory of
# the file's original shape. Later writes measured against the wreck and looked
# healthy at 59%. The threshold was not the defect: a recovery loop that can
# write is a second authoring path around the flows that own file edits, with
# none of their review. It now proposes; the owning flow decides.
# ══════════════════════════════════════════════════════════════════════


# draft_proposal's reply: the proposed file, after the propose_fix pick.
@pytest.mark.asyncio
async def test_propose_records_an_advisory_and_writes_nothing():
    fx = MockEffects(files={})
    raw = "```python\n# === FILE: src/x.py ===\ndef f():\n    return 2\n```\n"
    out = await action_escalation_propose(
        _si(
            fx,
            inference_response=raw,
            escalation_choice_arg="src/x.py",
            escalation_turn=0,
        )
    )
    props = out.context_updates["escalation_proposals"]
    assert [x["path"] for x in props] == ["src/x.py"]
    assert "def f()" in props[0]["content"]
    assert fx._files == {}, "escalation must not touch disk"


@pytest.mark.asyncio
async def test_propose_refuses_an_abbreviated_body():
    """The exact shape that destroyed a file — a body standing in for what it
    omits. Worse than no proposal: whoever applies it cannot tell."""
    fx = MockEffects(files={})
    raw = (
        "```python\n# === FILE: engine.py ===\nclass GameEngine:\n"
        "    def _handle_move(self, d):\n        ...\n\n"
        "        (rest of file unchanged)\n```\n"
    )
    out = await action_escalation_propose(
        _si(fx, inference_response=raw, escalation_choice_arg="engine.py")
    )
    q = _queued(out)
    assert "rest of file unchanged" in q
    assert fx._files == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply",
    ["", "I would move the import above the class.", "Use the new path:\nimport y"],
    ids=["empty", "prose", "prose-lines"],
)
async def test_a_reply_with_no_block_is_a_correction_never_the_file(reply):
    """The pick names the file, so a reply without a fenced block is not taken
    for it: parse_file_blocks' bare-text fallback would have recorded the
    prose as x.py's whole content."""
    out = await action_escalation_propose(
        _si(MockEffects(), inference_response=reply, escalation_choice_arg="x.py")
    )
    assert out.result["action_ok"] is False
    assert out.context_updates["escalation_corrections"] == 1
    assert "escalation_proposals" not in out.context_updates
    assert "x.py" in _queued(out)


@pytest.mark.asyncio
async def test_a_cut_proposal_is_a_correction_not_a_record():
    """A text cut at the server's window is never recorded: its unclosed fence
    parses as a shorter file that reads as complete (AGENT.md: truncated
    output is not parsed)."""
    raw = "```python\n# === FILE: x.py ===\ndef f():\n    return 2\n"
    out = await action_escalation_propose(
        _si(
            MockEffects(),
            inference_response=raw,
            inference_truncated=True,
            escalation_choice_arg="x.py",
            escalation_turn=1,
        )
    )
    assert out.result["action_ok"] is False
    assert out.context_updates["escalation_corrections"] == 1
    assert "escalation_proposals" not in out.context_updates
    assert "escalation_turn" not in out.context_updates  # a correction, not a turn


@pytest.mark.asyncio
async def test_only_the_picked_files_block_is_recorded_and_the_rest_named():
    """The pick names the file: a block for another file is not recorded
    under the proposal, and the observation says which were left out."""
    raw = (
        "```python\n# === FILE: x.py ===\nX = 1\n```\n"
        "```python\n# === FILE: y.py ===\nY = 1\n```\n"
    )
    out = await action_escalation_propose(
        _si(MockEffects(files={}), inference_response=raw, escalation_choice_arg="x.py")
    )
    props = out.context_updates["escalation_proposals"]
    assert props == [{"path": "x.py", "content": "X = 1\n"}]
    assert out.result["proposed"] == ["x.py"]
    assert "y.py" in _queued(out)


@pytest.mark.asyncio
async def test_a_block_only_for_another_file_is_a_correction():
    raw = "```python\n# === FILE: y.py ===\nY = 1\n```\n"
    out = await action_escalation_propose(
        _si(MockEffects(), inference_response=raw, escalation_choice_arg="x.py")
    )
    assert out.result["action_ok"] is False
    assert "escalation_proposals" not in out.context_updates
    assert "y.py" in _queued(out)


@pytest.mark.asyncio
async def test_conclude_resolved():
    fx = MockEffects(
        inference_responses=[
            '```json\n{"outcome": "resolved", "summary": "fixed the import", "key_change": "x.py"}\n```'
        ]
    )
    out = await action_conclude_escalation(
        _si(fx, escalation_session_id="s1", escalation_last_exit=0)
    )
    assert out.result["outcome"] == "resolved"
    assert "files_changed" not in out.context_updates  # the invoker's list stands
    assert "fixed the import" in out.context_updates["escalation_summary"]


@pytest.mark.asyncio
async def test_conclude_unparseable_defers():
    fx = MockEffects(inference_responses=["I think it's probably fine now?"])
    out = await action_conclude_escalation(_si(fx, escalation_session_id="s1"))
    assert out.result["outcome"] == "deferred"


# ── compiled wiring ───────────────────────────────────────────────────


def _compiled():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "flows", "compiled.json")) as f:
        return json.load(f)


def test_escalate_flow_wiring():
    c = _compiled()["escalate"]
    steps = c["steps"]
    assert c["entry"] == "start_session"
    # menu options route to their executors; fallbacks conclude
    opts = steps["work"]["turn"]["transitions"]["options"]
    assert opts == {
        "read_file": "do_read",
        "run_command": "do_run",
        "propose_fix": "draft_proposal",
        "web_search": "do_web_search",
        "consult_boss": "do_consult",
        "conclude": "conclude",
    }
    assert steps["work"]["turn"]["transitions"]["no_answer"] == "conclude"
    # propose_fix's text comes from a code turn, and every outcome of it
    # reaches do_propose, which records or corrects
    draft = steps["draft_proposal"]["turn"]
    assert draft["response_shape"] == "code"
    assert draft["transitions"] == {"default": "do_propose", "no_answer": "do_propose"}
    # ONE gate holds both limits, and it is the number the seed states
    # (no 8-vs-10 drift): tool_loop_gate in templates.cue.
    budget = steps["start_session"]["params"]["tool_budget"]
    budget_cond = steps["check_budget"]["resolver"]["rules"][0]["condition"]
    assert f"context.get('escalation_turn', 0) >= {budget}" in budget_cond
    assert "context.get('escalation_corrections', 0) >= " in budget_cond
    # every lap — action or correction — passes the gate
    for s in ("do_read", "do_run", "do_propose", "fold_search", "fold_consult"):
        rules = steps[s]["resolver"]["rules"]
        assert rules == [{"condition": "true", "transition": "check_budget"}]
    # typed terminals
    assert steps["resolved"]["status"] == "resolved"
    assert steps["deferred"]["status"] == "deferred"
    cr = {
        r["condition"]: r["transition"] for r in steps["conclude"]["resolver"]["rules"]
    }
    assert cr["result.outcome == 'resolved'"] == "end_session_resolved"


@pytest.mark.asyncio
async def test_fold_search_injects_summary_and_spends_a_turn():
    out = await action_escalation_fold_search(
        _si(research_summary="X raises ValueError (https://docs/x).", escalation_turn=1)
    )
    assert out.result["action_ok"] is True
    assert out.context_updates["escalation_turn"] == 2  # one web_search = one turn
    assert "ValueError" in _queued(out)


@pytest.mark.asyncio
async def test_fold_search_empty_summary_still_spends_a_turn():
    out = await action_escalation_fold_search(
        _si(research_summary="", escalation_turn=0)
    )
    assert out.result["action_ok"] is True
    assert out.context_updates["escalation_turn"] == 1


def test_a_finished_nested_diagnosis_reaches_the_goal_as_a_diagnosis():
    """file_ops' escalate_diagnose runs diagnose_issue as a sub-flow, and a
    diagnosis that completed must take report_diagnosed, carrying the
    diagnosis's own report for mission_control to attach to the goal. Runs
    file_ops' real escalate_diagnose and report_diagnosed over diagnose_issue's
    real compile_report_done and done steps."""
    import asyncio

    from agent.actions.registry import build_action_registry
    from agent.models import FlowDefinition
    from agent.runtime import execute_flow
    from tests.conftest import bare_mission, entered_with

    compiled = _compiled()
    diag = json.loads(json.dumps(compiled["diagnose_issue"]))
    diag["steps"] = {
        name: diag["steps"][name]
        for name in ("compile_report_done", "done", "compile_report_failure", "failed")
    }
    diag["entry"] = "compile_report_done"
    # Entered here, the steps that make the diagnosis did not run.
    diag["steps"]["compile_report_done"]["context"] = {
        "optional": ["diagnosis", "fix_task_created"]
    }
    fo_steps = compiled["file_ops"]["steps"]
    parent = FlowDefinition.model_validate(
        {
            "flow": "escalate_diagnose_probe",
            "version": 1,
            "description": "file_ops' escalate_diagnose, alone",
            "input": {
                "required": [],
                "optional": [
                    "mission_id",
                    "goal_id",
                    "target_file_path",
                    "working_directory",
                ],
            },
            "steps": {
                "escalate_diagnose": fo_steps["escalate_diagnose"],
                "note_failed_edit": fo_steps["note_failed_edit"],
                "report_diagnosed": fo_steps["report_diagnosed"],
                "compile_report_failure": {
                    "action": "noop",
                    "description": "the failure path",
                    "terminal": True,
                    "status": "reported_failed",
                },
            },
            "entry": "escalate_diagnose",
        }
    )
    result = asyncio.run(
        execute_flow(
            flow_def=entered_with(parent, "validation_output", "validation_results"),
            inputs={
                "mission_id": "m1",
                "goal_id": "g1",
                "target_file_path": "parser.py",
                "working_directory": ".",
                "validation_output": "parser.py:9: E402",
                "validation_results": [],
            },
            action_registry=build_action_registry(),
            effects=MockEffects(mission=bare_mission()),
            flow_registry={"diagnose_issue": FlowDefinition.model_validate(diag)},
        )
    )
    assert result.steps_executed == [
        "escalate_diagnose",
        "note_failed_edit",
        "report_diagnosed",
    ]
    assert result.status == "diagnosed"
    report = result.context["directive_report"]
    assert (report["flow"], report["status"]) == ("diagnose_issue", "diagnosed")


# ══════════════════════════════════════════════════════════════════════
# THE ESCALATE REPETITION (tier_20261204-233840, cycle 6)
#
# The work instruction still offered `write_file`, retired 2026-08-11, so the
# menu rejected the model's correct fix. The runtime re-sent the IDENTICAL
# prompt, with no feedback, into a session that kept every rejected reply; at
# temperature 0.21 the same 3,461-char answer came back four times in each of
# two sessions. Conclude then reported "resolved" twice for a file nothing
# had touched. One pin per link of that chain.
# ══════════════════════════════════════════════════════════════════════

# ── 1. the instruction offers exactly what the menu accepts ───────────

_CHOICE_EXAMPLE = re.compile(r'"choice"\s*:\s*"([^"<>{}]+)"')


def _section_texts(turn: dict) -> list[tuple[str, str]]:
    out = []
    for sec in turn.get("sections", []):
        if sec.get("template"):
            out.append((sec["template"], load_prompt_text(sec["template"])))
        elif sec.get("literal"):
            out.append((f"literal {sec.get('type')}", sec["literal"]))
    return out


def test_every_menu_prompt_shows_only_choices_its_menu_accepts():
    """Every `{"choice": "<key>"}` example a menu turn's prompt shows must be a
    key its menu accepts, and a prompt that shows examples shows them all.
    Covers every static menu in compiled.json, not only escalate's. Dynamic
    menus (options_from) are skipped: their keys exist only at render time."""
    checked = []
    for flow_name, flow in _compiled().items():
        if not isinstance(flow, dict):
            continue
        for step_name, step in (flow.get("steps") or {}).items():
            turn = step.get("turn") or {}
            if turn.get("response_shape") not in ("menu_single", "menu_compound"):
                continue
            response = turn.get("response") or {}
            if response.get("options_from"):
                continue
            keys = set(response.get("options") or {}) | {
                o["key"] for o in response.get("stock") or []
            }
            for source, text in _section_texts(turn):
                shown = set(_CHOICE_EXAMPLE.findall(text))
                if not shown:
                    continue
                where = f"{flow_name}.{step_name} ({source})"
                checked.append(f"{flow_name}.{step_name}")
                assert shown <= keys, (
                    f"{where} offers {sorted(shown - keys)}, which its menu "
                    f"does not accept (valid: {sorted(keys)})"
                )
                assert keys <= shown, f"{where} never shows {sorted(keys - shown)}"
    assert "escalate.work" in checked


def test_no_escalate_prompt_offers_a_write():
    """Escalation is read-only. The persona pair, the work instruction and the
    conclude prompt all said otherwise until 2026-12-05: the retired
    write_file key is named nowhere, and the work instruction offers
    propose_fix. (Their read-only wording is an earned rule in
    tests/test_earned_prompt_rules.py.)"""
    for tid in (
        "escalate/work_instruction",
        "escalate/conclude",
        "personas/escalation",
        "personas/escalation_seed",
    ):
        assert "write_file" not in load_prompt_text(tid), tid
    assert "propose_fix" in load_prompt_text("escalate/work_instruction")


# ── 2. a rejected menu choice: taken back, re-asked with a note ───────


class _SessionFx:
    """Session effects that record every prompt and every rewind, and give
    each turn a committed id as LLMVP does."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = list(texts)
        self.calls: list[tuple] = []
        self.prompts: list[str] = []
        self._turn = 0

    async def session_inference(self, session_id, prompt, config_overrides=None):
        self._turn += 1
        self.calls.append(("turn", self._turn))
        self.prompts.append(prompt)
        return InferenceResult(
            text=self.texts.pop(0),
            tokens_generated=10,
            session_turn_id=self._turn,
        )

    async def rewind_inference_session_turn(self, session_id, turn_id):
        self.calls.append(("rewind", turn_id))
        return {"ok": True, "reason": "rolled_back"}

    async def emit_trace(self, ev):
        pass


_WRITE = (
    '{"choice": "write_file", "path": "ui.py"}\n'
    '```python\n# === FILE: ui.py ===\nprint("ok")\n```\n'
)
_PROPOSE = '{"choice": "propose_fix", "path": "ui.py"}'
_VALID = "read_file, run_command, propose_fix, web_search, consult_boss, conclude"


async def _run_work(fx, prompts_root):
    """The REAL compiled escalate work step, rendered from the real prompts
    (copied into the runtime's prompts root, tests/conftest.py's
    runtime_prompts_root fixture)."""
    import shutil

    from agent import paths
    from agent.runtime import _execute_turn_inference
    from tests.conftest import load_compiled_flow

    shutil.copytree(paths.prompts_dir(), prompts_root, dirs_exist_ok=True)
    flow = load_compiled_flow("escalate")
    step = flow.steps["work"]
    si = StepInput(
        task="t",
        context={
            "inference_session_id": "s1",
            "escalation_session_id": "s1",
            "escalation_turn": 1,
        },
        config={},
        params={},
        meta=FlowMeta(flow_name="escalate", step_id="work"),
        effects=None,
        turn=step.turn,
    )
    return await _execute_turn_inference(
        step_def=step, step_input=si, flow_def=flow, inputs={}, effects=fx
    )


@pytest.mark.asyncio
async def test_a_rejected_choice_is_rewound_and_re_asked_with_feedback(
    runtime_prompts_root,
):
    fx = _SessionFx([_WRITE, _PROPOSE])
    out = await _run_work(fx, runtime_prompts_root)
    # the rejected turn is taken back before the retry
    assert fx.calls == [("turn", 1), ("rewind", 1), ("turn", 2)]
    first, retry = fx.prompts
    assert "write_file" not in first, "the instruction must not offer it"
    assert retry != first, "a rejected choice must never be re-sent identically"
    assert "'write_file'" in retry
    assert _VALID in retry
    # the note sits just above the envelope's ready-for-input terminator
    assert retry.startswith(first.rstrip()[:-1].rstrip())
    assert retry.rstrip().endswith(">")
    assert out.result["turn_outcome"] == "option:propose_fix"
    assert out.context_updates["escalation_choice"] == "propose_fix"


@pytest.mark.asyncio
async def test_exhausted_rejections_never_repeat_a_prompt_and_tell_the_next_turn(
    runtime_prompts_root,
):
    fx = _SessionFx([_WRITE] * 4)  # the run's shape: retries: 3 → 4 attempts
    out = await _run_work(fx, runtime_prompts_root)
    assert out.result["turn_outcome"] == "no_answer"
    # every rejected attempt is taken back before the next one ...
    assert [c for c in fx.calls if c[0] == "rewind"] == [
        ("rewind", 1),
        ("rewind", 2),
        ("rewind", 3),
    ]
    # ... and no prompt is sent twice (the run sent one prompt four times)
    assert len(set(fx.prompts)) == len(fx.prompts) == 4
    # the last rejected reply stays in the session, so the next turn
    # (conclude) is told it was rejected and nothing was done
    queued = out.context_updates["session_injections"]
    assert any("'write_file'" in q for q in queued)


@pytest.mark.asyncio
async def test_an_older_server_still_gets_the_note():
    """No rewind support: the retry stacks on the rejected reply as before,
    but it is no longer the identical prompt — the note says why."""
    from agent.models import FlowDefinition, TurnDefinition
    from agent.runtime import _execute_turn_inference

    class _NoRewind(_SessionFx):
        rewind_inference_session_turn = None

    turn = TurnDefinition.model_validate(
        {
            "response_shape": "menu_single",
            "sections": [
                {"type": "instruction", "literal": "Pick one.", "required": True},
                {"type": "options", "required": True},
                {"type": "envelope", "required": True},
            ],
            "transitions": {"default": "done", "no_answer": "done"},
            "response": {
                "options": {
                    "go": {"key": "go", "description": "go"},
                    "stop": {"key": "stop", "description": "stop"},
                }
            },
            "retries": 1,
        }
    )
    flow = FlowDefinition.model_validate(
        {
            "flow": "t",
            "steps": {
                "s": {
                    "action": "inference",
                    "description": "t",
                    "turn": turn.model_dump(),
                },
                "done": {
                    "action": "noop",
                    "description": "",
                    "terminal": True,
                    "status": "success",
                },
            },
            "entry": "s",
        }
    )
    fx = _NoRewind(["I would go, I think.", '{"choice": "go"}'])
    si = StepInput(
        task="t",
        context={"inference_session_id": "s1"},
        config={},
        params={},
        meta=FlowMeta(flow_name="t", step_id="s"),
        effects=None,
        turn=turn,
    )
    out = await _execute_turn_inference(
        step_def=flow.steps["s"], step_input=si, flow_def=flow, inputs={}, effects=fx
    )
    assert [c[0] for c in fx.calls] == ["turn", "turn"]
    assert fx.prompts[0] != fx.prompts[1]
    assert "go, stop" in fx.prompts[1]
    assert out.result["turn_outcome"] == "option:go"


# ── 3. conclude: "resolved" needs evidence from the loop ──────────────

_RESOLVED = (
    '```json\n{"outcome": "resolved", "summary": "I fixed them by removing the '
    'extra ). The file now should compile.", "key_change": "ui.py"}\n```'
)


@pytest.mark.asyncio
async def test_conclude_resolved_with_nothing_applied_is_deferred():
    """t21 / t27: a "resolved" for a file nothing touched."""
    fx = MockEffects(inference_responses=[_RESOLVED])
    out = await action_conclude_escalation(
        _si(
            fx,
            escalation_session_id="s1",
            escalation_proposals=[{"path": "ui.py", "content": 'print("ok")\n'}],
        )
    )
    assert out.result["outcome"] == "deferred"
    assert out.result["guarded"] is True
    summary = out.context_updates["escalation_summary"]
    assert "I fixed them" in summary  # the model's words are kept ...
    assert "ui.py" in summary  # ... and the unapplied proposal named


@pytest.mark.asyncio
async def test_conclude_resolved_after_a_failing_last_command_is_deferred():
    fx = MockEffects(inference_responses=[_RESOLVED])
    out = await action_conclude_escalation(
        _si(fx, escalation_session_id="s1", escalation_last_exit=1)
    )
    assert out.result["outcome"] == "deferred" and out.result["guarded"] is True


@pytest.mark.asyncio
async def test_conclude_resolved_with_a_passing_last_command_stands():
    fx = MockEffects(inference_responses=[_RESOLVED])
    out = await action_conclude_escalation(
        _si(fx, escalation_session_id="s1", escalation_last_exit=0)
    )
    assert out.result["outcome"] == "resolved" and out.result["guarded"] is False


@pytest.mark.asyncio
async def test_conclude_deferred_is_left_alone():
    fx = MockEffects(
        inference_responses=[
            '```json\n{"outcome": "deferred", "summary": "proposed the fix", '
            '"key_change": "ui.py"}\n```'
        ]
    )
    out = await action_conclude_escalation(_si(fx, escalation_session_id="s1"))
    assert out.result == {"outcome": "deferred", "guarded": False}
    assert out.context_updates["escalation_summary"] == "proposed the fix"


@pytest.mark.asyncio
async def test_conclude_hears_what_is_still_queued():
    """The rejected-reply note (and a last observation the budget cut off)
    reach the conclude turn instead of being dropped with the session."""
    fx = MockEffects(
        inference_responses=[
            '```json\n{"outcome": "deferred", "summary": "s", "key_change": ""}\n```'
        ]
    )
    note = "[Your last reply to this menu was rejected: it chose 'write_file']"
    out = await action_conclude_escalation(
        _si(fx, escalation_session_id="s1", session_injections=[note])
    )
    sent = fx.calls_to("session_inference")[0].args["prompt"]
    assert sent.startswith(note[:60])
    assert out.context_updates["session_injections"] == []


@pytest.mark.asyncio
async def test_run_records_the_latest_exit_code_for_the_guard():
    for rc in (0, 2):
        fx = MockEffects(
            commands={
                "/bin/sh": CommandResult(
                    return_code=rc,
                    stdout="",
                    stderr="",
                    command="python -m py_compile ui.py",
                )
            }
        )
        out = await action_escalation_run(
            _si(fx, escalation_choice_arg="python -m py_compile ui.py")
        )
        assert out.context_updates["escalation_last_exit"] == rc

    class _Boom(MockEffects):
        async def run_command(self, command, **kw):
            raise TimeoutError("30s")

    out = await action_escalation_run(_si(_Boom(), escalation_choice_arg="sleep 99"))
    assert out.result["action_ok"] is False
    assert out.context_updates["escalation_last_exit"] is None


@pytest.mark.asyncio
async def test_propose_tells_the_session_nothing_was_written():
    """The proposal's observation reaches the next turn (it used to be a log
    line only, beside the runtime's "accepted and executed"), and the
    corrections counter survives a proposal made after a correction."""
    raw = '```python\n# === FILE: ui.py ===\nprint("ok")\n```\n'
    out = await action_escalation_propose(
        _si(
            MockEffects(files={}),
            inference_response=raw,
            escalation_choice_arg="ui.py",
            escalation_turn=2,
            escalation_corrections=2,
        )
    )
    assert out.result["action_ok"] is True and out.result["proposed"] == ["ui.py"]
    assert out.context_updates["escalation_turn"] == 3
    assert "escalation_corrections" not in out.context_updates
    assert "ui.py" in _queued(out)


# ── 4. propose_fix: the pick names the file, the next turn gives its text ──
#
# Operator, 2026-12-14: "I would split the menu and the file." The work menu's
# reply is a pick with a short argument (and has a reply limit); the proposal's
# text comes from draft_proposal, a code turn in the same session.


class _Numbered(MockEffects):
    """MockEffects whose session turns carry ids, as LLMVP's do (so a turn can
    be taken back), and whose turn number ``cut_turn`` ends at the token
    limit, as the server reports a reply cut at its window."""

    def __init__(self, cut_turn: int = 0, **kw) -> None:
        super().__init__(**kw)
        self._cut_turn = cut_turn
        self._turns = 0

    async def session_inference(self, session_id, prompt, config_overrides=None):
        result = await super().session_inference(session_id, prompt, config_overrides)
        self._turns += 1
        result.session_turn_id = self._turns
        if self._turns == self._cut_turn:
            result.truncated = True
            result.finished = False
        return result


async def _run_escalation(fx):
    from agent.actions.registry import build_action_registry
    from agent.runtime import execute_flow
    from tests.conftest import load_compiled_flow

    return await execute_flow(
        flow_def=load_compiled_flow("escalate"),
        inputs={
            "failure_evidence": "[FAIL] syntax: ui.py — SyntaxError line 3",
            "expected_outcome": "The validation checks pass for ui.py.",
            "invoking_flow": "",
        },
        action_registry=build_action_registry(),
        effects=fx,
        max_steps=40,
    )


_CONCLUDE_DEFERRED = '```json\n{"outcome": "deferred", "summary": "proposed", "key_change": "ui.py"}\n```'


_TOML = '[project]\nname = "ui"\nversion = "0.1"\n'


@pytest.mark.asyncio
async def test_a_propose_fix_pick_takes_its_text_from_the_next_turn_in_the_session():
    fx = _Numbered(
        files={"pyproject.toml": '[project\nname = "ui"\n'},
        inference_responses=[
            '{"choice": "propose_fix", "path": "pyproject.toml"}',
            f"```toml\n# === FILE: pyproject.toml ===\n{_TOML}```\n",
            '{"choice": "conclude"}',
            _CONCLUDE_DEFERRED,
        ],
    )
    result = await _run_escalation(fx)

    assert result.steps_executed[:6] == [
        "start_session",
        "work",
        "draft_proposal",
        "do_propose",
        "check_budget",
        "work",
    ]
    assert result.context["escalation_proposals"] == [
        {"path": "pyproject.toml", "content": _TOML}
    ]
    assert fx._files["pyproject.toml"] == '[project\nname = "ui"\n', "writes nothing"
    # every turn, the text's included, ran in the one escalation session
    sessions = {c.args["session_id"] for c in fx.calls_to("session_inference")}
    assert sessions == {result.context["escalation_session_id"]}
    work, draft = fx._mock_sessions[sessions.pop()][:2]
    # the menu states its reply limit; the file's text is never capped
    assert work["config"]["max_tokens"] == 32768
    assert "max_tokens" not in draft["config"]
    # the text turn is a code turn about the picked file, in its format
    assert "=== CODE EDITOR ===" in draft["prompt"]
    assert "`pyproject.toml`" in draft["prompt"]
    assert f"```{fence_for_ext('toml')}\n" in draft["prompt"]


@pytest.mark.asyncio
async def test_an_empty_proposal_turn_is_taken_back_and_made_a_correction():
    """No text after the pick (every attempt empty): each empty attempt is
    taken back before the retry, and the pick ends as a correction, as a
    propose_fix reply without its block did; the loop goes on."""
    fx = _Numbered(
        files={},
        inference_responses=[
            '{"choice": "propose_fix", "path": "ui.py"}',
            *[""] * 4,  # draft_proposal: retries 3
            '{"choice": "conclude"}',
            _CONCLUDE_DEFERRED,
        ],
    )
    result = await _run_escalation(fx)

    assert result.steps_executed[2:6] == [
        "draft_proposal",
        "do_propose",
        "check_budget",
        "work",
    ]
    assert result.context["escalation_corrections"] == 1
    assert not result.context.get("escalation_proposals")
    assert [
        c.args["turn_id"] for c in fx.calls_to("rewind_inference_session_turn")
    ] == [
        2,
        3,
        4,
    ]


@pytest.mark.asyncio
async def test_a_proposal_cut_at_the_window_is_a_correction_and_the_loop_goes_on():
    fx = _Numbered(
        cut_turn=2,
        files={},
        inference_responses=[
            '{"choice": "propose_fix", "path": "ui.py"}',
            '```python\n# === FILE: ui.py ===\nprint("ok")\n',
            '{"choice": "conclude"}',
            _CONCLUDE_DEFERRED,
        ],
    )
    result = await _run_escalation(fx)

    assert result.steps_executed[2:6] == [
        "draft_proposal",
        "do_propose",
        "check_budget",
        "work",
    ]
    assert not result.context.get("escalation_proposals")
    assert result.context["escalation_corrections"] == 1
