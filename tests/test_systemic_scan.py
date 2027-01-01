"""Tests for diagnose_issue v12 systemic_scan (``action_systemic_scan``).

systemic_scan is the optional post-conclude pass that widens a diagnosis by
PATTERN: it asks whether sibling symbols share the same defect class, then
appends existence-checked siblings to ``related_symbols`` so the multi-symbol
patch fixes the whole class at once. These lock in:

  - the model turn runs only when the structural pre-scan finds the
    diagnosis's access pattern at a site outside the target; with no
    candidates the step records "no candidates" and spends no inference,
  - confirmed (real, file-qualified) siblings are appended + change_spec
    generalized,
  - pre-scan candidates proceed even when the model says "local",
  - hallucinated siblings (qualified name absent from the file's AST) are
    dropped — even when another class defines a method of the same bare name,
  - local ops (no target symbol / new-file) skip the inference entirely.
"""

from __future__ import annotations

import asyncio

import pytest

from agent.actions.diagnosis_session_actions import SCAN_PROMPT, action_systemic_scan
from agent.effects.mock import MockEffects
from agent.models import FlowDefinition, FlowMeta, StepInput, StepOutput
from agent.runtime import execute_flow
from tests.conftest import compiled_flow, entered_with

COMMANDS_SRC = """
class TakeCommand:
    def execute(self, engine):
        if engine.paused:
            return None
        return engine.take_item(self.item_id)


class TalkCommand:
    def execute(self, engine):
        if engine.paused:
            return None
        engine.talk_to(self.npc_id)


class HelpCommand:
    def execute(self, engine):
        if engine.paused:
            return None
        engine.show_help()
"""

# The diagnosis names an access pattern every command repeats, so the
# structural pre-scan finds candidates and the model turn runs.
PATTERN_SPEC = "TakeCommand.execute reads engine.paused, which the engine never sets."
SIBLINGS = ["commands.py:TalkCommand.execute", "commands.py:HelpCommand.execute"]


def _step_input(effects: MockEffects, **context) -> StepInput:
    return StepInput(
        context=dict(context),
        params={},
        meta=FlowMeta(
            flow_name="diagnose_issue",
            step_id="systemic_scan",
            attempt=1,
        ),
        effects=effects,
    )


def _fence(body: str) -> str:
    return f"```json\n{body}\n```"


@pytest.mark.asyncio
async def test_scan_appends_confirmed_siblings_and_generalizes_spec():
    """Systemic verdict + real siblings → appended to related_symbols, and
    change_spec generalized to the pattern."""
    scan = _fence(
        '{"systemic": true, '
        '"siblings": ["commands.py:TalkCommand.execute", '
        '"commands.py:HelpCommand.execute"], '
        '"pattern_change_spec": "Each Command.execute must call the engine '
        'method that actually exists."}'
    )
    effects = MockEffects(
        files={"commands.py": COMMANDS_SRC}, inference_responses=[scan]
    )
    step_input = _step_input(
        effects,
        diagnosis_session_id="s",
        target_file="commands.py",
        target_symbol="TakeCommand.execute",
        related_symbols=[],
        change_spec=PATTERN_SPEC,
        diagnosis_kind="fix",
    )

    out = await action_systemic_scan(step_input)
    cu = out.context_updates
    assert cu["related_symbols"] == SIBLINGS
    assert "must call the engine method" in cu["change_spec"]
    assert PATTERN_SPEC in cu["change_spec"]  # original spec preserved
    assert out.result["siblings_added"] == 2


@pytest.mark.asyncio
async def test_no_candidates_means_no_model_turn():
    """The pre-scan finds the diagnosis's pattern nowhere outside the target:
    related_symbols and change_spec stay as they are, "no candidates" is
    recorded, and no inference is spent (the model-only turn said "not
    systemic" on 14 of 14 December runs)."""
    scan = _fence('{"systemic": false, "siblings": [], "pattern_change_spec": ""}')
    effects = MockEffects(
        files={"commands.py": COMMANDS_SRC}, inference_responses=[scan]
    )
    step_input = _step_input(
        effects,
        diagnosis_session_id="s",
        target_file="commands.py",
        target_symbol="TakeCommand.execute",
        related_symbols=["commands.py:Existing.sym"],
        change_spec="local fix",
        diagnosis_kind="fix",
    )

    out = await action_systemic_scan(step_input)
    assert out.context_updates["related_symbols"] == ["commands.py:Existing.sym"]
    assert out.context_updates["change_spec"] == "local fix"
    assert out.result["siblings_added"] == 0
    assert effects.call_count("session_inference") == 0
    assert "no candidates" in out.observations


@pytest.mark.asyncio
async def test_candidates_proceed_even_when_the_model_says_local():
    """Mechanical recall is not gated by the model's verdict."""
    scan = _fence('{"systemic": false, "siblings": [], "pattern_change_spec": ""}')
    effects = MockEffects(
        files={"commands.py": COMMANDS_SRC}, inference_responses=[scan]
    )
    step_input = _step_input(
        effects,
        diagnosis_session_id="s",
        target_file="commands.py",
        target_symbol="TakeCommand.execute",
        related_symbols=[],
        change_spec=PATTERN_SPEC,
        diagnosis_kind="fix",
    )

    out = await action_systemic_scan(step_input)
    assert effects.call_count("session_inference") == 1
    assert sorted(out.context_updates["related_symbols"]) == sorted(SIBLINGS)


@pytest.mark.asyncio
async def test_scan_drops_hallucinated_sibling():
    """A qualified sibling whose class isn't in the file is dropped — even
    though another class defines a method of the same bare name (`execute`)."""
    scan = _fence(
        '{"systemic": true, '
        '"siblings": ["commands.py:GhostCommand.execute"], '
        '"pattern_change_spec": "fix the class"}'
    )
    effects = MockEffects(
        files={"commands.py": COMMANDS_SRC}, inference_responses=[scan]
    )
    step_input = _step_input(
        effects,
        diagnosis_session_id="s",
        target_file="commands.py",
        target_symbol="TakeCommand.execute",
        related_symbols=[],
        change_spec=PATTERN_SPEC,
        diagnosis_kind="fix",
    )

    out = await action_systemic_scan(step_input)
    # The hallucination is dropped; only the pre-scan's real siblings ride.
    assert sorted(out.context_updates["related_symbols"]) == sorted(SIBLINGS)
    assert out.result["siblings_added"] == 2


@pytest.mark.asyncio
async def test_scan_skips_inference_for_local_ops():
    """new-file / no-target ops have no symbol-level siblings — skip the
    inference entirely (cheap pass-through)."""
    effects = MockEffects(files={}, inference_responses=["SHOULD_NOT_BE_USED"])
    step_input = _step_input(
        effects,
        diagnosis_session_id="s",
        target_file="newmod.py",
        target_symbol="",  # whole-file / new file
        related_symbols=[],
        change_spec="create newmod.py",
        diagnosis_kind="new_file",
    )

    out = await action_systemic_scan(step_input)
    assert out.result["scanned"] is False
    assert effects.call_count("session_inference") == 0  # no inference burned
    assert out.context_updates["change_spec"] == "create newmod.py"


# ── the root cause reaches the scan (the operator, 2026-12-31) ────────

GAUGES_SRC = """
class RainGauge:
    def read(self, probe):
        return probe.depth * 2


class SnowGauge:
    def read(self, probe):
        return probe.depth * 3


class FogGauge:
    def read(self, probe):
        return probe.haze
"""


def _scan_step(root_cause: str, change_spec: str) -> tuple[list[str], dict]:
    """diagnose_issue's own step after a conclusion, through the runtime: the
    prompts it sent and what it published."""
    real = compiled_flow("diagnose_issue")
    flow = FlowDefinition.model_validate(
        {
            "flow": "scan_probe",
            "entry": "systemic_scan",
            "steps": {
                "systemic_scan": real["steps"]["systemic_scan"],
                "author_test_gate": {
                    "action": "noop",
                    "terminal": True,
                    "status": "done",
                },
            },
        }
    )
    held = {
        "diagnosis_session_id": "s",
        "target_file": "gauges.py",
        "target_symbol": "RainGauge.read",
        "related_symbols": [],
        "change_spec": change_spec,
        "diagnosis_kind": "fix",
        "root_cause": root_cause,
        "working_directory": "/w",
    }
    sent = []

    class Model(MockEffects):
        async def session_inference(self, session_id, prompt, *args, **kw):
            sent.append(prompt)
            return await super().session_inference(session_id, prompt, *args, **kw)

    async def noop(step_input):
        return StepOutput()

    result = asyncio.run(
        execute_flow(
            entered_with(flow, *held),
            held,
            {"systemic_scan": action_systemic_scan, "noop": noop},
            effects=Model(
                files={"gauges.py": GAUGES_SRC},
                inference_responses=[_fence('{"systemic": false, "siblings": []}')],
            ),
        )
    )
    return sent, result.context


CAUSE = "RainGauge.read uses probe.depth in inches, and the probe reports it in mm."
CHANGE = "Convert the reading to inches before doubling it."

_EVIDENCE = """\
STRUCTURAL SCAN (tree-sitter) — the access pattern(s) from your diagnosis \
repeat across the codebase. If the root cause is a contract mismatch, EVERY \
site below shares the same defect and must change together:
  `probe.depth` — 2 access site(s) across 2 function(s):
    - gauges.py:4 in RainGauge.read
    - gauges.py:9 in SnowGauge.read"""


def test_a_pattern_only_the_root_cause_names_is_looked_for():
    """The change says what to do and the cause says what is wrong, so the
    faulty access often stands in the cause alone. Without it the scan found no
    pattern, sent nothing and added no sibling."""
    sent, context = _scan_step(CAUSE, CHANGE)
    assert sent == [f"{SCAN_PROMPT}\n\n{_EVIDENCE}"]
    assert context["related_symbols"] == ["gauges.py:SnowGauge.read"]


def test_without_a_pattern_in_either_the_scan_sends_nothing():
    sent, context = _scan_step("The reading is in the wrong unit.", CHANGE)
    assert sent == [] and context["related_symbols"] == []


def test_a_cause_that_names_what_the_change_names_changes_nothing():
    change = "Divide probe.depth by 25.4."
    named, without = _scan_step(CAUSE, change), _scan_step("", change)
    assert named[0] == without[0] == [f"{SCAN_PROMPT}\n\n{_EVIDENCE}"]
    assert named[1]["related_symbols"] == without[1]["related_symbols"]


def test_the_scan_shows_the_pattern_of_the_cause_before_that_of_the_change():
    sent, context = _scan_step(CAUSE, "Return probe.haze from RainGauge.read.")
    haze = (
        "  `probe.haze` — 1 access site(s) across 1 function(s):\n"
        "    - gauges.py:14 in FogGauge.read"
    )
    assert sent == [f"{SCAN_PROMPT}\n\n{_EVIDENCE}\n{haze}"]
    assert sorted(context["related_symbols"]) == [
        "gauges.py:FogGauge.read",
        "gauges.py:SnowGauge.read",
    ]
